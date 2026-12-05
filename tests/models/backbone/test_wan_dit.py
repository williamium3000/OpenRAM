"""Wan2.2 DiT: diffusers' arithmetic (`WanDiTConfig.diffusers`) computes DiffSynth's function (tiny random weights,
CPU, float64); the bit-exact check against diffusers runs on the server (scripts/parity/starvla_wan.py)."""

import torch

from openram.models.backbone.wan.dit import (
    DiTBlock,
    WanDiTConfig,
    WanVideoDiT,
    rope_apply,
    rope_apply_real,
    rope_buffers,
    rope_freqs_3d,
    rope_grid,
)

HEAD_DIM, HEADS, GRID = 12, 2, (2, 3, 4)


def test_diffusers_rope_is_the_complex_rotation():
    """The real cos / sin tables (interleaved pairs, columns time / height / width) rotate as DiffSynth's complex
    RoPE."""
    s = GRID[0] * GRID[1] * GRID[2]
    x = torch.randn(2, s, HEADS, HEAD_DIM, dtype=torch.float64)
    cos, sin = (rope_grid(t.double(), HEAD_DIM, *GRID) for t in rope_buffers(HEAD_DIM, 8))
    want = rope_apply(x.flatten(2), rope_freqs_3d(HEAD_DIM, *GRID), HEADS).view_as(x)
    torch.testing.assert_close(rope_apply_real(x, cos, sin), want, rtol=0, atol=1e-6)  # (float32 tables)


def test_diffusers_block_computes_the_diffsynth_block():
    """Same weights, per-token modulation: the two arithmetics agree up to diffusers' float32 casts."""
    torch.manual_seed(0)
    dim = HEADS * HEAD_DIM
    a = DiTBlock(dim, HEAD_DIM, HEADS, 32, 1e-6).double()
    b = DiTBlock(dim, HEAD_DIM, HEADS, 32, 1e-6, diffusers=True).double()
    for p in a.parameters():  # (nonzero norm weights / biases: every term matters)
        p.data.normal_(0, 0.5)
    b.load_state_dict(a.state_dict())
    s = GRID[0] * GRID[1] * GRID[2]
    x, context, t_mod = (
        torch.randn(2, n, *d, dtype=torch.float64) for n, d in ((s, (dim,)), (5, (dim,)), (s, (6, dim)))
    )
    rope = torch.stack([rope_grid(t.double(), HEAD_DIM, *GRID) for t in rope_buffers(HEAD_DIM, 8)])
    want = a(x, context, t_mod, rope_freqs_3d(HEAD_DIM, *GRID))
    torch.testing.assert_close(b(x, context, t_mod, rope), want, rtol=1e-4, atol=1e-4)


def test_diffusers_prepare_matches_diffsynth():
    """Time embedding (float32 sinusoid), text embedding and tokens agree; the tokens stay a transposed view."""
    torch.manual_seed(0)

    def config(**kw) -> WanDiTConfig:
        return WanDiTConfig(in_dim=4, out_dim=4, hidden_dim=HEADS * HEAD_DIM, ffn_dim=32, freq_dim=16, text_dim=8,
                            num_heads=HEADS, attn_head_dim=HEAD_DIM, num_layers=1, **kw)  # fmt: skip

    a = WanVideoDiT(config()).double()
    b = WanVideoDiT(config(diffusers=True, rope_max_seq_len=8))
    b.load_state_dict(a.state_dict())
    b.double()
    latents, context = torch.randn(1, 4, 2, 6, 8, dtype=torch.float64), torch.randn(1, 5, 8, dtype=torch.float64)
    timestep = torch.tensor([300.0], dtype=torch.float64)
    ta, tb = a.prepare(latents, timestep, context), b.prepare(latents, timestep, context)
    for i in (0, 1, 2, 3):  # tokens, t, t_mod, context
        torch.testing.assert_close(tb[i], ta[i], rtol=1e-5, atol=1e-5)
    assert not tb[0].is_contiguous() and tb[5] == ta[5] == GRID
