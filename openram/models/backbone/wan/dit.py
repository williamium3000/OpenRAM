# Copied from FastWAM (github.com/yuantianyuan01/FastWAM @7faa711, MIT): src/fastwam/models/wan22/wan_video_dit.py
# Trimmed to the Wan2.2-TI2V path FastWAM uses (per-token timesteps, clean first latent frame fused into the
# input); dropped image/CLIP input, ref conv, control adapter and action conditioning. Blocks are split into
# `qkv` / `post` so a mixture-of-transformers can run joint attention across experts. einops replaced by torch ops.
"""Wan2.2 video DiT (TI2V-5B): blocks and the video expert."""

from __future__ import annotations

import dataclasses
import math

import torch
import torch.nn.functional as F
from torch import nn


@dataclasses.dataclass(frozen=True, kw_only=True)
class WanDiTConfig:
    """Defaults are Wan2.2-TI2V-5B."""

    in_dim: int = 48
    out_dim: int = 48
    hidden_dim: int = 3072
    ffn_dim: int = 14336
    freq_dim: int = 256
    text_dim: int = 4096
    num_heads: int = 24
    attn_head_dim: int = 128
    num_layers: int = 30
    patch_size: tuple[int, int, int] = (1, 2, 2)
    eps: float = 1e-6


def sinusoidal_embedding_1d(dim: int, position: torch.Tensor) -> torch.Tensor:
    sinusoid = torch.outer(
        position.type(torch.float64),
        torch.pow(10000, -torch.arange(dim // 2, dtype=torch.float64, device=position.device).div(dim // 2)),
    )
    return torch.cat([torch.cos(sinusoid), torch.sin(sinusoid)], dim=1).to(position.dtype)


def rope_freqs(dim: int, length: int, theta: float = 10000.0) -> torch.Tensor:
    """Complex128 RoPE rotations [length, dim // 2], computed on CPU in float64 (as the reference does)."""
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2)[: dim // 2].double() / dim))
    freqs = torch.outer(torch.arange(length), freqs)
    return torch.polar(torch.ones_like(freqs), freqs)


def rope_freqs_3d(head_dim: int, f: int, h: int, w: int) -> torch.Tensor:
    """Video RoPE [f*h*w, 1, head_dim // 2]: the head dim is split between time, height and width."""
    dim_hw = head_dim // 3
    ff, fh, fw = rope_freqs(head_dim - 2 * dim_hw, f), rope_freqs(dim_hw, h), rope_freqs(dim_hw, w)
    grid = [
        ff.view(f, 1, 1, -1).expand(f, h, w, -1),
        fh.view(1, h, 1, -1).expand(f, h, w, -1),
        fw.view(1, 1, w, -1).expand(f, h, w, -1),
    ]
    return torch.cat(grid, dim=-1).reshape(f * h * w, 1, -1)


def rope_apply(x: torch.Tensor, freqs: torch.Tensor, num_heads: int) -> torch.Tensor:
    b, s, _ = x.shape
    x_complex = torch.view_as_complex(x.view(b, s, num_heads, -1).to(torch.float64).reshape(b, s, num_heads, -1, 2))
    return torch.view_as_real(x_complex * freqs).flatten(2).to(x.dtype)


def attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, num_heads: int, mask: torch.Tensor | None = None):
    """q/k/v [B, S, H*D] -> [B, S, H*D]; `mask` is boolean (True = attend), broadcastable to [B, H, Sq, Sk]."""
    b, sq, _ = q.shape
    q, k, v = (t.view(b, t.shape[1], num_heads, -1).transpose(1, 2) for t in (q, k, v))
    x = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    return x.transpose(1, 2).reshape(b, sq, -1)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)).to(x.dtype) * self.weight


class Attention(nn.Module):
    """Projections of one attention layer (self or cross): q, k, v, o and q/k RMSNorm."""

    def __init__(self, hidden_dim: int, attn_head_dim: int, num_heads: int, eps: float):
        super().__init__()
        self.num_heads = num_heads
        inner = num_heads * attn_head_dim
        self.q, self.k, self.v = (nn.Linear(hidden_dim, inner) for _ in range(3))
        self.o = nn.Linear(inner, hidden_dim)
        self.norm_q, self.norm_k = RMSNorm(inner, eps=eps), RMSNorm(inner, eps=eps)

    def cross(self, x: torch.Tensor, context: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
        q, k = self.norm_q(self.q(x)), self.norm_k(self.k(context))
        return self.o(attention(q, k, self.v(context), self.num_heads, mask))


def modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return x * (1 + scale) + shift


class DiTBlock(nn.Module):
    """Self-attention, cross-attention to the context, FFN; adaLN modulation from `t_mod`.

    `t_mod` is [B, 6, D] (one timestep per sample) or [B, S, 6, D] (one per token).
    """

    def __init__(self, hidden_dim: int, attn_head_dim: int, num_heads: int, ffn_dim: int, eps: float):
        super().__init__()
        self.num_heads = num_heads
        self.self_attn = Attention(hidden_dim, attn_head_dim, num_heads, eps)
        self.cross_attn = Attention(hidden_dim, attn_head_dim, num_heads, eps)
        self.norm1 = nn.LayerNorm(hidden_dim, eps=eps, elementwise_affine=False)
        self.norm2 = nn.LayerNorm(hidden_dim, eps=eps, elementwise_affine=False)
        self.norm3 = nn.LayerNorm(hidden_dim, eps=eps)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, ffn_dim), nn.GELU(approximate="tanh"), nn.Linear(ffn_dim, hidden_dim)
        )
        self.modulation = nn.Parameter(torch.randn(1, 6, hidden_dim) / hidden_dim**0.5)

    def qkv(self, x: torch.Tensor, t_mod: torch.Tensor, freqs: torch.Tensor):
        """Pre-attention half: returns q, k, v (RoPE applied) and the modulation terms `post` needs."""
        if t_mod.ndim == 3:
            t_mod = t_mod.unsqueeze(1)
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            self.modulation.to(dtype=t_mod.dtype, device=t_mod.device) + t_mod
        ).unbind(dim=2)
        h = modulate(self.norm1(x), shift_msa, scale_msa)
        a = self.self_attn
        q = rope_apply(a.norm_q(a.q(h)), freqs, self.num_heads)
        k = rope_apply(a.norm_k(a.k(h)), freqs, self.num_heads)
        return q, k, a.v(h), (gate_msa, shift_mlp, scale_mlp, gate_mlp)

    def post(self, x, attn_out, mods, context, context_mask):
        """Post-attention half: self-attention residual, cross-attention, FFN."""
        gate_msa, shift_mlp, scale_mlp, gate_mlp = mods
        x = x + gate_msa * self.self_attn.o(attn_out)
        x = x + self.cross_attn.cross(self.norm3(x), context, context_mask)
        return x + gate_mlp * self.ffn(modulate(self.norm2(x), shift_mlp, scale_mlp))

    def forward(self, x, context, t_mod, freqs, context_mask=None, self_attn_mask=None):
        q, k, v, mods = self.qkv(x, t_mod, freqs)
        return self.post(x, attention(q, k, v, self.num_heads, self_attn_mask), mods, context, context_mask)


class Head(nn.Module):
    def __init__(self, dim: int, out_dim: int, patch_size: tuple[int, int, int], eps: float):
        super().__init__()
        self.norm = nn.LayerNorm(dim, eps=eps, elementwise_affine=False)
        self.head = nn.Linear(dim, out_dim * math.prod(patch_size))
        self.modulation = nn.Parameter(torch.randn(1, 2, dim) / dim**0.5)

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """`t` is the per-token time embedding [B, S, D]."""
        shift, scale = (self.modulation.unsqueeze(0).to(dtype=t.dtype, device=t.device) + t.unsqueeze(2)).chunk(
            2, dim=2
        )
        return self.head(self.norm(x) * (1 + scale.squeeze(2)) + shift.squeeze(2))


class WanVideoDiT(nn.Module):
    """Wan2.2-TI2V video DiT. The first latent frame is the clean conditioning frame (timestep 0)."""

    def __init__(self, config: WanDiTConfig):
        super().__init__()
        c = self.config = config
        self.patch_embedding = nn.Conv3d(c.in_dim, c.hidden_dim, kernel_size=c.patch_size, stride=c.patch_size)
        self.text_embedding = nn.Sequential(
            nn.Linear(c.text_dim, c.hidden_dim), nn.GELU(approximate="tanh"), nn.Linear(c.hidden_dim, c.hidden_dim)
        )
        self.time_embedding = nn.Sequential(
            nn.Linear(c.freq_dim, c.hidden_dim), nn.SiLU(), nn.Linear(c.hidden_dim, c.hidden_dim)
        )
        self.time_projection = nn.Sequential(nn.SiLU(), nn.Linear(c.hidden_dim, c.hidden_dim * 6))
        self.blocks = nn.ModuleList(
            DiTBlock(c.hidden_dim, c.attn_head_dim, c.num_heads, c.ffn_dim, c.eps) for _ in range(c.num_layers)
        )
        self.head = Head(c.hidden_dim, c.out_dim, c.patch_size, c.eps)

    def prepare(self, latents: torch.Tensor, timestep: torch.Tensor, context: torch.Tensor):
        """latents [B, C, F, H, W], timestep [B], context [B, L, text_dim] ->
        tokens [B, S, D], t [B, S, D], t_mod [B, S, 6, D], context [B, L, D], freqs [S, 1, head_dim // 2], (f, h, w).
        """
        c = self.config
        b = latents.shape[0]
        x = self.patch_embedding(latents)
        f, h, w = x.shape[2:]
        token_t = torch.ones((b, f, h * w), dtype=timestep.dtype, device=timestep.device) * timestep.view(b, 1, 1)
        token_t[:, 0] = 0  # the first latent frame is clean
        t = self.time_embedding(sinusoidal_embedding_1d(c.freq_dim, token_t.reshape(-1))).reshape(b, -1, c.hidden_dim)
        t_mod = self.time_projection(t).unflatten(2, (6, c.hidden_dim))
        tokens = x.flatten(2).transpose(1, 2).contiguous()
        freqs = rope_freqs_3d(c.attn_head_dim, f, h, w).to(latents.device)
        return tokens, t, t_mod, self.text_embedding(context), freqs, (f, h, w)

    def unpatchify(self, x: torch.Tensor, grid: tuple[int, int, int]) -> torch.Tensor:
        (f, h, w), (pf, ph, pw) = grid, self.config.patch_size
        x = x.view(x.shape[0], f, h, w, pf, ph, pw, -1)
        return x.permute(0, 7, 1, 4, 2, 5, 3, 6).reshape(x.shape[0], -1, f * pf, h * ph, w * pw)

    def post(self, tokens: torch.Tensor, t: torch.Tensor, grid: tuple[int, int, int]) -> torch.Tensor:
        return self.unpatchify(self.head(tokens, t), grid)
