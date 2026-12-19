"""Cosmos Policy on a tiny config (CPU). Bit parity with the reference is checked on the server
(scripts/parity/cosmos_policy_infer.py)."""

import dataclasses

import numpy as np
import pytest
import torch

from openram.models.backbone.cosmos_predict2.dit import CosmosPredict2DiT, CosmosPredict2DiTConfig
from openram.models.cosmos_policy import CosmosPolicy, CosmosPolicyConfig
from openram.models.cosmos_policy.modeling_cosmos_policy import res_x0_rk2_step, rev_sigmas, tile_into_frame

TINY_DIT = CosmosPredict2DiTConfig(
    model_channels=32, num_blocks=2, num_heads=2, crossattn_emb_channels=8, adaln_lora_dim=4, max_img_h=8,
    max_img_w=8, max_frames=16,
)  # fmt: skip
TINY = dataclasses.replace(
    CosmosPolicyConfig(), dit=TINY_DIT, image_size=16, chunk_size=2, action_dim=3, proprio_dim=5
)
B, L = 2, 3


@pytest.fixture
def policy():
    torch.manual_seed(0)
    return CosmosPolicy(TINY).eval()


def _inputs():
    g = torch.Generator().manual_seed(0)
    t = 1 + 4 * len(TINY.frames)
    return {
        "video": torch.randint(0, 256, (B, 3, t, 16, 16), generator=g, dtype=torch.uint8),
        "proprio": torch.rand(B, TINY.proprio_dim, generator=g).to(torch.bfloat16),
        "text_embeddings": torch.randn(B, L, 8, generator=g),
    }


def test_tile_into_frame_repeats_the_flat_vector():
    latent = torch.zeros(2, 3, 4, 2, 2)
    values = torch.arange(10.0).view(2, 5)
    tile_into_frame(latent, values, 2)
    assert latent[1, :, 2].flatten().tolist() == [5, 6, 7, 8, 9, 5, 6, 7, 8, 9, 5, 6]
    assert latent[:, :, [0, 1, 3]].abs().sum() == 0


def test_rev_sigmas_endpoints_and_order():
    s = rev_sigmas(4.0, 80.0, 4, 7.0)
    assert s.dtype == torch.float64 and len(s) == 5
    assert s[0].item() == pytest.approx(80.0) and s[-1].item() == pytest.approx(4.0)
    assert bool((s[1:] < s[:-1]).all())


def test_rk2_step_reduces_to_exact_solution_for_constant_x0():
    # With the same x0 prediction at every level, x_t = x0 + t / s * (x_s - x0) exactly (the ODE's solution).
    x0, xs = torch.randn(3, 4, dtype=torch.float64), torch.randn(3, 4, dtype=torch.float64)
    s, t, s1 = (torch.full((3,), v, dtype=torch.float64) for v in (20.0, 10.0, 40.0))
    out = res_x0_rk2_step(xs, t, s, x0, s1, x0)
    torch.testing.assert_close(out, x0 + 0.5 * (xs - x0))


def test_dit_output_shape_and_condition_channels():
    net = CosmosPredict2DiT(TINY_DIT)
    assert net.state_dict()["x_embedder.proj.1.weight"].shape[1] == (16 + 2) * 4
    x = torch.randn(B, 16, 3, 4, 6)
    out = net(x, torch.rand(B, 3), torch.randn(B, L, 8), torch.ones(B, 1, 3, 4, 6), torch.zeros(B, 1, 8, 12))
    assert out.shape == x.shape


def test_sample_actions_keeps_given_frames_and_is_seeded(policy):
    cfg = dataclasses.replace(TINY, noise_seed=195)
    policy.config = cfg
    enc = policy.encode_observation(_inputs())
    out1, out2 = policy.sample_actions(enc), policy.sample_actions(enc)
    assert torch.equal(out1.actions, out2.actions)
    assert out1.actions.shape == (B, cfg.chunk_size, cfg.action_dim)
    latent = out1.aux["latent"]
    torch.testing.assert_close(
        latent[:, :, : cfg.num_conditional_frames], enc["gt"][:, :, : cfg.num_conditional_frames]
    )
    assert bool(((out1.aux["value"] >= 0) & (out1.aux["value"] <= 1)).all())
    # the proprio is tiled over its latent frame
    p = enc["gt"][:, :, cfg.frame_index("proprio")].reshape(B, -1)[:, : cfg.proprio_dim]
    assert torch.equal(p, _inputs()["proprio"].float())


def test_actions_are_the_mean_of_the_tiled_chunks(policy):
    policy.config = dataclasses.replace(TINY, noise_seed=0)
    out = policy.sample_actions(policy.encode_observation(_inputs()))
    frame = out.aux["latent"][:, :, TINY.frame_index("action")].reshape(B, -1)
    n = TINY.chunk_size * TINY.action_dim
    expected = frame[:, : frame.shape[1] // n * n].reshape(B, -1, n).mean(1).view(B, TINY.chunk_size, -1)
    torch.testing.assert_close(out.actions, expected)


def test_numpy_noise_matches_the_reference_draw(policy):
    policy.config = dataclasses.replace(TINY, noise_seed=7, num_steps=1)
    captured = {}
    denoise = policy.denoise

    def spy(xt, sigma, *a):
        captured.setdefault("xt", xt)
        return denoise(xt, sigma, *a)

    policy.denoise = spy
    enc = policy.encode_observation(_inputs())
    policy.sample_actions(enc)
    noise = np.random.RandomState(7).standard_normal(enc["gt"].shape).astype(np.float32)
    assert torch.equal(captured["xt"], torch.from_numpy(noise) * 80.0)


def test_dit_gradient_checkpointing_is_exact():
    torch.manual_seed(0)
    cfg = dataclasses.replace(TINY_DIT, model_channels=2048, num_heads=16)  # the RMSNorm backward: widths 2048, 128
    net = CosmosPredict2DiT(cfg)
    args = (
        torch.randn(B, 16, 3, 4, 6),
        torch.rand(B, 3),
        torch.randn(B, L, 8),
        torch.ones(B, 1, 3, 4, 6),
        torch.zeros(B, 1, 8, 12),
    )
    grads = []
    for ckpt in (False, True):
        net.config = dataclasses.replace(cfg, gradient_checkpointing=ckpt)
        net.zero_grad()
        out = net(*args)
        out.square().sum().backward()
        grads.append((out.detach(), [p.grad.clone() for p in net.parameters() if p.grad is not None]))
    assert torch.equal(grads[0][0], grads[1][0])
    assert all(torch.equal(a, b) for a, b in zip(grads[0][1], grads[1][1], strict=True))


def test_dit_checkpointing_keeps_the_reference_matmuls(monkeypatch):
    """Its "predict2_2b_720": self-attention v / out, cross-attention q / k / v / out and MLP layer 1 are kept."""
    from openram.models.backbone.cosmos_predict2 import dit

    net = CosmosPredict2DiT(dataclasses.replace(TINY_DIT, model_channels=2048, num_heads=16))
    names = {p.data_ptr(): n for n, p in net.named_parameters()}
    saved = set()
    make = dit.create_selective_checkpoint_contexts

    def recording(policy):
        def wrapped(ctx, func, *args, **kwargs):
            out = policy(ctx, func, *args, **kwargs)
            if out == dit.CheckpointPolicy.MUST_SAVE and not ctx.is_recompute:
                saved.add(names[args[1].data_ptr()])
            return out

        return make(wrapped)

    monkeypatch.setattr(dit, "create_selective_checkpoint_contexts", recording)
    x = torch.randn(B, 16, 3, 4, 6)
    net(
        x, torch.rand(B, 3), torch.randn(B, L, 8), torch.ones(B, 1, 3, 4, 6), torch.zeros(B, 1, 8, 12)
    ).sum().backward()
    kept = ["self_attn.v_proj", "self_attn.output_proj", "cross_attn.q_proj", "cross_attn.k_proj", "cross_attn.v_proj",
            "cross_attn.output_proj", "mlp.layer1"]  # fmt: skip
    assert saved == {f"blocks.{i}.{m}.weight" for i in range(2) for m in kept}
