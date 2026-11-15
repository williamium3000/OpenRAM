"""ImageWAM network tests on a tiny config (CPU, float64 so equalities are exact up to rounding)."""

import pytest
import torch

from actionkit.models.backbone.flux2.autoencoder import AutoEncoderConfig
from actionkit.models.backbone.flux2.model import Flux2Config
from actionkit.models.backbone.qwen3.text_encoder import Qwen3TextEncoderConfig
from actionkit.models.image_wam.configuration_image_wam import ImageWAMConfig
from actionkit.models.image_wam.convert_image_wam_checkpoint import convert_state_dict
from actionkit.models.image_wam.modeling_image_wam import (
    ActionExpert,
    ImageWAMCore,
    ImageWAMPolicy,
    mot_attention_mask,
    training_weight,
)

TINY = ImageWAMConfig(
    video=Flux2Config(
        in_channels=16, context_in_dim=24, hidden_size=32, num_heads=2, depth=2, depth_single_blocks=2,
        axes_dim=(4, 4, 4, 4), mlp_ratio=2.0,
    ),
    action_hidden_dim=16, action_mlp_ratio=2.0, action_dim=3, proprio_dim=2, action_horizon=4,
    text_encoder=Qwen3TextEncoderConfig(
        vocab_size=50, hidden_size=8, intermediate_size=16, num_heads=2, num_kv_heads=1, head_dim=4,
        output_layers=(1, 2, 3),
    ),
    ae=AutoEncoderConfig(ch=32, ch_mult=(1, 2), num_res_blocks=1, z_channels=4),
    text_len=6,
)  # fmt: skip
B, H, W, L = 2, 3, 4, 5  # latent grid h x w, text length
TEXT_MASK = torch.tensor([[1, 1, 1, 1, 1], [1, 1, 1, 0, 0]])


@pytest.fixture
def core():
    torch.manual_seed(0)
    return ImageWAMCore(TINY).double()


def _inputs(seed=0):
    g = torch.Generator().manual_seed(seed)
    ref, target = (torch.randn(B, 16, H, W, generator=g, dtype=torch.float64) for _ in range(2))
    actions = torch.randn(B, TINY.action_horizon, TINY.action_dim, generator=g, dtype=torch.float64)
    text = torch.randn(B, L, 24, generator=g, dtype=torch.float64)
    proprio = torch.randn(B, TINY.proprio_dim, generator=g, dtype=torch.float64)
    return ref, target, actions, text, proprio


T_V, T_A = torch.tensor([300.0, 700.0], dtype=torch.float64), torch.tensor([500.0, 100.0], dtype=torch.float64)


def test_proprio_token_follows_the_last_valid_text_token(core):
    _, _, _, text, proprio = _inputs()
    ctx, mask = core.context(text, TEXT_MASK, proprio)
    token = core.proprio_encoder(proprio)
    assert ctx.shape == (B, L + 1, 24)
    assert mask.tolist() == [[True] * 6, [True] * 4 + [False] * 2]
    torch.testing.assert_close(ctx[0], torch.cat([text[0], token[:1]]), rtol=0, atol=0)
    torch.testing.assert_close(ctx[1], torch.cat([text[1, :3], token[1:], text[1, 3:]]), rtol=0, atol=0)


def test_joint_action_velocity_equals_cached_prefix_path(core):
    # Actions never see the target image, so the joint training forward and the inference path (prefill the
    # [text; current image] prefix once, then denoise actions on its cached K/V) must agree exactly.
    ref, target, actions, text, proprio = _inputs()
    ctx, cmask = core.context(text, TEXT_MASK, proprio)
    _, joint = core.joint_forward(ref, target, T_V, actions, T_A, ctx, cmask)

    prefix = ctx.shape[1] + H * W
    cache = core.prefill(ref, T_V, ctx, mot_attention_mask(cmask, H * W, 0, 0))
    mask = mot_attention_mask(cmask, H * W, 0, actions.shape[1])[:, prefix:]
    torch.testing.assert_close(core.action_velocity(actions, T_A, cache, mask), joint, rtol=1e-10, atol=1e-10)


def test_actions_never_see_the_target_and_the_target_never_sees_actions(core):
    ref, target, actions, text, proprio = _inputs()
    ctx, cmask = core.context(text, TEXT_MASK, proprio)
    v1, a1 = core.joint_forward(ref, target, T_V, actions, T_A, ctx, cmask)
    v2, a2 = core.joint_forward(ref, target + 1.0, T_V, actions, T_A, ctx, cmask)
    torch.testing.assert_close(a1, a2, rtol=0, atol=0)
    assert not torch.allclose(v1, v2)
    v3, a3 = core.joint_forward(ref, target, T_V, actions + 1.0, T_A, ctx, cmask)
    torch.testing.assert_close(v1, v3, rtol=0, atol=0)
    assert not torch.allclose(a1, a3)


def test_padded_text_is_never_attended(core):
    ref, target, actions, text, proprio = _inputs()
    ctx, cmask = core.context(text, TEXT_MASK, proprio)
    out = core.joint_forward(ref, target, T_V, actions, T_A, ctx, cmask)
    ctx2 = torch.where(cmask[..., None], ctx, 100.0)
    for a, b in zip(out, core.joint_forward(ref, target, T_V, actions, T_A, ctx2, cmask), strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=0)


def test_loss_trains_both_experts(core):
    ref, target, actions, text, proprio = _inputs()
    no_pad = torch.zeros(B, TINY.action_horizon, dtype=torch.bool), torch.zeros(B, 3, dtype=torch.bool)
    loss, parts = core.loss(ref, target, *core.context(text, TEXT_MASK, proprio), actions, *no_pad)
    loss.backward()
    for name in (
        "video_expert.double_blocks.0.txt_attn.qkv.weight",
        "video_expert.single_blocks.1.linear2.weight",
        "action_expert.double_blocks.0.img_mlp.0.weight",
        "action_expert.head.linear.weight",
        "proprio_encoder.weight",
    ):
        assert core.get_parameter(name).grad.abs().sum() > 0, name
    assert set(parts) == {"video", "action"}


def test_padded_action_steps_and_dims_drop_out_of_the_loss(core):
    ref, target, actions, text, proprio = _inputs()
    ctx = core.context(text, TEXT_MASK, proprio)
    no_steps, no_dims = torch.zeros(B, TINY.action_horizon, dtype=torch.bool), torch.zeros(B, 3, dtype=torch.bool)
    for step_pad, dim_pad in ((~no_steps, no_dims), (no_steps, ~no_dims)):
        _, parts = core.loss(ref, target, *ctx, actions, step_pad, dim_pad)
        assert parts["action"].item() == 0 and parts["video"].item() > 0  # the video loss is never masked


def test_action_loss_averages_over_valid_dims_then_valid_steps(core, monkeypatch):
    ref, target, actions, text, proprio = _inputs()
    ctx = core.context(text, TEXT_MASK, proprio)
    pred_a = torch.randn(actions.shape, dtype=torch.float64)
    monkeypatch.setattr(core, "joint_forward", lambda *a: (torch.zeros(B, H * W, 16, dtype=torch.float64), pred_a))
    step_pad = torch.arange(TINY.action_horizon)[None] >= torch.tensor([[4], [2]])
    dim_pad = torch.tensor([[False, True, False], [False, False, False]])
    torch.manual_seed(0)
    _, parts = core.loss(ref, target, *ctx, actions, step_pad, dim_pad)
    torch.manual_seed(0)  # replay the draws: video noise, video t, action noise, action t
    torch.randn(B, H * W, 16, dtype=torch.float64)
    torch.rand(B)
    noise = torch.randn_like(actions)
    t = 5 * (u := torch.rand(B)) / (1 + 4 * u) * 1000
    err = (pred_a - (noise - actions)) ** 2
    per_sample = torch.stack([err[0, :4][:, [0, 2]].mean(), err[1, :2].mean()])
    want = (per_sample * training_weight(t.double(), 5.0, 1000)).mean()
    torch.testing.assert_close(parts["action"], want.to(parts["action"].dtype))


def _policy_inputs(train: bool):
    g = torch.Generator().manual_seed(0)
    inputs = {
        "image": torch.rand(B, 3, 16, 32, generator=g) * 2 - 1,
        "proprio": torch.randn(B, TINY.proprio_dim, generator=g),
        "text_ids": torch.randint(1, 50, (B, 6), generator=g),
        "text_mask": torch.tensor([[1] * 6, [1] * 4 + [0] * 2]),
    }
    if train:
        inputs["target_image"] = torch.rand(B, 3, 16, 32, generator=g) * 2 - 1
        inputs["action"] = torch.randn(B, TINY.action_horizon, TINY.action_dim, generator=g)
        inputs["action_is_pad"] = torch.zeros(B, TINY.action_horizon, dtype=torch.bool)
        inputs["action_dim_is_pad"] = torch.zeros(B, TINY.action_dim, dtype=torch.bool)
    return inputs


def test_policy_predicts_reproducibly_and_trains_only_the_core():
    torch.manual_seed(0)
    policy = ImageWAMPolicy(TINY)
    a1 = policy.predict_action(_policy_inputs(False), generator=torch.Generator().manual_seed(3)).actions
    a2 = policy.predict_action(_policy_inputs(False), generator=torch.Generator().manual_seed(3)).actions
    assert a1.shape == (B, TINY.action_horizon, TINY.action_dim) and a1.dtype == torch.float32
    torch.testing.assert_close(a1, a2, rtol=0, atol=0)

    policy.train()
    assert not policy.ae.bn.training  # frozen BatchNorm
    out = policy(**_policy_inputs(True))
    out.loss.backward()
    assert all(p.grad is None for p in policy.ae.parameters())
    assert all(p.grad is None for p in policy.text_encoder.parameters())
    assert all(p.grad is not None for p in policy.core.parameters())


def test_state_dict_matches_the_released_checkpoint():
    # yuyangalin/ImageWAM-FLUX.2-4B-LIBERO model.pt: 407 "mot" tensors = 149 FLUX.2 + 140 block aliases + 118 action.
    with torch.device("meta"):
        core = ImageWAMCore(ImageWAMConfig())
        action = ActionExpert(ImageWAMConfig()).state_dict()
    sd = core.state_dict()
    assert len(action) == 118 and len(sd) == 149 + 118 + 2
    assert sd["action_expert.single_blocks.0.linear1.weight"].shape == (17408, 1024)
    assert sd["action_expert.single_blocks.0.linear2.weight"].shape == (1024, 7168)
    assert sd["action_expert.double_blocks.4.img_attn.qkv.weight"].shape == (9216, 1024)
    assert sd["action_expert.double_blocks.4.img_mlp.0.weight"].shape == (8192, 1024)
    assert sd["action_expert.head.adaLN_modulation.1.weight"].shape == (2048, 1024)
    assert sd["proprio_encoder.weight"].shape == (7680, 8)

    x = torch.zeros(1)
    payload = {
        "mot": {
            "mixtures.video.transformer.double_blocks.0.img_attn.qkv.weight": x,
            "mixtures.video.double_blocks.0.img_attn.qkv.weight": x,
            "mixtures.video.single_blocks.3.linear1.weight": x,
            "mixtures.action.head.linear.weight": x,
        },
        "proprio_encoder": {"weight": x, "bias": x},
    }
    assert set(convert_state_dict(payload)) == {
        "video_expert.double_blocks.0.img_attn.qkv.weight",
        "action_expert.head.linear.weight",
        "proprio_encoder.weight",
        "proprio_encoder.bias",
    }
