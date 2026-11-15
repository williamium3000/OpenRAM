"""FastWAM network tests on a tiny config (CPU, float64 so equalities are exact up to rounding)."""

import dataclasses

import pytest
import torch

from actionkit.models.backbone.wan.dit import WanDiTConfig
from actionkit.models.backbone.wan.text_encoder import WanTextEncoderConfig
from actionkit.models.fast_wam.configuration_fast_wam import FastWAMConfig
from actionkit.models.fast_wam.modeling_fast_wam import (
    FastWAMCore,
    FastWAMPolicy,
    inference_schedule,
    mot_attention_mask,
    training_weight,
)

TINY = FastWAMConfig(
    video=WanDiTConfig(
        in_dim=48, out_dim=48, hidden_dim=32, ffn_dim=64, freq_dim=16, text_dim=24, num_heads=2, attn_head_dim=12,
        num_layers=2,
    ),
    action_hidden_dim=16, action_ffn_dim=32, action_dim=3, proprio_dim=2, action_horizon=8, video_stride=2,
    text_encoder=WanTextEncoderConfig(vocab=50, dim=24, dim_attn=16, dim_ffn=32, num_heads=2, num_layers=1),
    vae_dim=4, vae_dec_dim=4,
)  # fmt: skip
B, F, H, W, L = 2, 3, 4, 6, 5  # 3 latent frames = 1 + 4 frames / 4 (VAE)


@pytest.fixture
def core():
    torch.manual_seed(0)
    return FastWAMCore(TINY).double()


def _inputs(seed=0):
    g = torch.Generator().manual_seed(seed)
    latents = torch.randn(B, 48, F, H, W, generator=g, dtype=torch.float64)
    actions = torch.randn(B, TINY.action_horizon, TINY.action_dim, generator=g, dtype=torch.float64)
    text = torch.randn(B, L, TINY.video.text_dim, generator=g, dtype=torch.float64)
    proprio = torch.randn(B, TINY.proprio_dim, generator=g, dtype=torch.float64)
    return latents, actions, text, proprio


T_V, T_A = torch.tensor([300.0, 700.0], dtype=torch.float64), torch.tensor([500.0, 100.0], dtype=torch.float64)


def _noisy(latents):
    """Noisy video latents whose first frame is the clean one (as in the loss)."""
    noisy = latents + torch.randn(latents.shape, generator=torch.Generator().manual_seed(9), dtype=latents.dtype)
    noisy[:, :, :1] = latents[:, :, :1]
    return noisy


def test_first_frame_mode_action_velocity_equals_cached_inference_path(core):
    # Without IDM, actions see only the clean first frame, so the training forward and the inference path
    # (prefill the first frame once, then denoise actions on its cached K/V) must agree exactly.
    latents, actions, text, proprio = _inputs()
    ctx = core.context(text, proprio)
    _, joint = core.joint_forward(_noisy(latents), T_V, latents, actions, T_A, ctx, torch.tensor([False, False]))

    video_len = (H // 2) * (W // 2)
    mask = mot_attention_mask(video_len, actions.shape[1], video_len, "cpu")
    cache = core.prefill_video(latents[:, :, :1], ctx, mask[:video_len, :video_len])
    cached = core.action_velocity(actions, T_A, ctx, cache, mask[video_len:])
    torch.testing.assert_close(cached, joint, rtol=1e-10, atol=1e-10)


def test_idm_actions_see_the_whole_clean_video_and_nothing_else_does(core):
    latents, actions, text, proprio = _inputs()
    ctx, idm, noisy = core.context(text, proprio), torch.tensor([True, False]), _noisy(latents)
    v1, a1 = core.joint_forward(noisy, T_V, latents, actions, T_A, ctx, idm)
    later = latents.clone()
    later[:, :, 1:] += 1.0
    v2, a2 = core.joint_forward(noisy, T_V, later, actions, T_A, ctx, idm)
    assert not torch.allclose(a1[0], a2[0])  # IDM sample: actions see the later clean frames
    torch.testing.assert_close(a1[1], a2[1], rtol=0, atol=0)  # first-frame sample: they do not
    torch.testing.assert_close(v1, v2, rtol=0, atol=0)  # the noisy video never sees the clean copy
    _, a3 = core.joint_forward(noisy, T_V, latents, actions, T_A, ctx, ~idm)
    assert not torch.allclose(a1[1], a3[1])


def test_the_noisy_video_does_not_change_its_first_frame_or_the_actions(core):
    latents, actions, text, proprio = _inputs()
    ctx, idm, noisy = core.context(text, proprio), torch.tensor([True, False]), _noisy(latents)
    v1, a1 = core.joint_forward(noisy, T_V, latents, actions, T_A, ctx, idm)
    noisy[:, :, 1:] += 1.0
    v2, a2 = core.joint_forward(noisy, T_V + 100, latents, actions, T_A, ctx, idm)
    torch.testing.assert_close(a1, a2, rtol=0, atol=0)  # actions see only the clean copy
    torch.testing.assert_close(v1[:, :, :1], v2[:, :, :1], rtol=0, atol=0)
    assert not torch.allclose(v1[:, :, 1:], v2[:, :, 1:])


def test_idm_prob_changes_only_the_action_loss(core):
    latents, actions, text, proprio = _inputs()
    no_pad = torch.zeros(B, TINY.action_horizon, dtype=torch.bool), torch.zeros(B, 1 + 4 * (F - 1), dtype=torch.bool)
    parts = {}
    for p in (0.0, 1.0):
        core.config = dataclasses.replace(TINY, action_idm_prob=p)
        torch.manual_seed(1)
        parts[p] = core.loss(latents, core.context(text, proprio), actions, *no_pad)[1]
    assert parts[0.0]["video"].item() == parts[1.0]["video"].item()
    assert parts[0.0]["action"].item() != parts[1.0]["action"].item()


def test_gradient_checkpointing_gives_the_same_loss_and_gradients(core):
    latents, actions, text, proprio = _inputs()
    no_pad = torch.zeros(B, TINY.action_horizon, dtype=torch.bool), torch.zeros(B, 1 + 4 * (F - 1), dtype=torch.bool)
    results, calls = [], []
    core.video_expert.blocks[0].self_attn.q.register_forward_hook(lambda *_: calls.append(1))
    for checkpointing in (False, True):
        core.config = dataclasses.replace(TINY, gradient_checkpointing=checkpointing)
        core.zero_grad()
        torch.manual_seed(1)
        loss, _ = core.loss(latents, core.context(text, proprio), actions, *no_pad)
        loss.backward()
        results.append((loss.detach(), {n: p.grad.clone() for n, p in core.named_parameters()}))
    assert len(calls) == 1 + 2  # the checkpointed layer is recomputed in the backward
    (loss0, grads0), (loss1, grads1) = results
    assert torch.equal(loss0, loss1)
    assert all(torch.equal(grads0[n], grads1[n]) for n in grads0)


def test_loss_trains_both_experts(core):
    latents, actions, text, proprio = _inputs()
    no_pad = torch.zeros(B, TINY.action_horizon, dtype=torch.bool), torch.zeros(B, 1 + 4 * (F - 1), dtype=torch.bool)
    loss, parts = core.loss(latents, core.context(text, proprio), actions, *no_pad)
    loss.backward()
    for name in ("video_expert.blocks.0.self_attn.q.weight", "action_expert.head.weight", "proprio_encoder.weight"):
        assert core.get_parameter(name).grad.abs().sum() > 0, name
    assert set(parts) == {"video", "action"}


def test_padding_is_excluded_from_the_loss(core):
    latents, actions, text, proprio = _inputs()
    action_is_pad = torch.ones(B, TINY.action_horizon, dtype=torch.bool)
    frame_is_pad = torch.zeros(B, 1 + 4 * (F - 1), dtype=torch.bool)
    frame_is_pad[:, 1:] = True  # only the (clean, unpredicted) first frame is real
    _, parts = core.loss(latents, core.context(text, proprio), actions, action_is_pad, frame_is_pad)
    assert parts["video"].item() == 0 and parts["action"].item() == 0

    frame_is_pad[:, -1] = False  # one real frame keeps its whole latent step
    _, parts = core.loss(latents, core.context(text, proprio), actions, action_is_pad, frame_is_pad)
    assert parts["video"].item() > 0


def test_flow_schedule():
    t, dt = inference_schedule(10, 5.0, 1000, "cpu", torch.float32)
    assert t[0] == 1000 and dt.sum().item() == pytest.approx(-1.0)
    assert (t[1:] < t[:-1]).all()
    # The training weight is normalized to mean 1 over the shifted timestep grid.
    u = torch.linspace(1.0, 0.0, 1001, dtype=torch.float64)[:-1]
    grid = 5.0 * u / (1 + 4.0 * u) * 1000
    assert training_weight(grid, 5.0, 1000).mean().item() == pytest.approx(1.0, rel=1e-5)


def _policy_inputs(train: bool):
    g = torch.Generator().manual_seed(0)
    frames = 1 + TINY.action_horizon // TINY.video_stride
    ids = torch.randint(1, 50, (B, 6), generator=g)
    inputs = {
        "image": torch.rand(B, 3, 32, 64, generator=g) * 2 - 1,
        "proprio": torch.randn(B, TINY.proprio_dim, generator=g),
        "text_ids": ids,
        "text_mask": torch.tensor([[1] * 6, [1] * 4 + [0] * 2]),
    }
    if train:
        inputs["video"] = torch.rand(B, 3, frames, 32, 64, generator=g) * 2 - 1
        inputs["frame_is_pad"] = torch.zeros(B, frames, dtype=torch.bool)
        inputs["action"] = torch.randn(B, TINY.action_horizon, TINY.action_dim, generator=g)
        inputs["action_is_pad"] = torch.zeros(B, TINY.action_horizon, dtype=torch.bool)
    return inputs


def test_policy_predicts_reproducibly_and_trains_only_the_core():
    torch.manual_seed(0)
    policy = FastWAMPolicy(TINY)
    a1 = policy.predict_action(_policy_inputs(False), generator=torch.Generator().manual_seed(3)).actions
    a2 = policy.predict_action(_policy_inputs(False), generator=torch.Generator().manual_seed(3)).actions
    assert a1.shape == (B, TINY.action_horizon, TINY.action_dim)
    torch.testing.assert_close(a1, a2, rtol=0, atol=0)

    out = policy(**_policy_inputs(True))
    out.loss.backward()
    assert all(p.grad is None for p in policy.vae.parameters())
    assert all(p.grad is None for p in policy.text_encoder.parameters())
    assert policy.core.action_expert.head.weight.grad is not None


def test_padded_text_positions_are_zero():
    torch.manual_seed(0)
    policy = FastWAMPolicy(TINY)
    inputs = _policy_inputs(False)
    emb = policy.encode_text(inputs["text_ids"], inputs["text_mask"])
    assert (emb[1, 4:] == 0).all() and (emb[1, :4] != 0).any()
