# Copied from FastWAM (github.com/yuantianyuan01/FastWAM @7faa711, MIT): src/fastwam/models/wan22/wan_video_dit.py
# Trimmed to the Wan2.2-TI2V path FastWAM uses (per-token timesteps, clean first latent frame fused into the
# input); dropped image/CLIP input, ref conv, control adapter and action conditioning. Blocks are split into
# `qkv` / `post` so a mixture-of-transformers can run joint attention across experts. einops replaced by torch ops.
# `WanDiTConfig.diffusers`: the arithmetic of diffusers 0.37.1 (Apache-2.0) models/transformers/transformer_wan.py
# (WanTransformerBlock, WanAttnProcessor's apply_rotary_emb, WanRotaryPosEmbed, WanTimeTextImageEmbedding) and
# models/embeddings.py (get_timestep_embedding, get_1d_rotary_pos_embed), re-expressed on these modules.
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
    # diffusers' arithmetic (`WanTransformer3DModel`, as StarVLA runs it) instead of DiffSynth's (FastWAM): adaLN
    # modulation, LayerNorms and gated residuals in float32; RoPE from real cos / sin buffers (float32, so a model-wide
    # `.to(bfloat16)` rounds them, as it does diffusers') applied in the activations' dtype; float32 sinusoidal times
    diffusers: bool = False
    rope_max_seq_len: int = 1024  # (diffusers) positions of the RoPE buffers, per axis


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


def rope_buffers(head_dim: int, max_len: int) -> tuple[torch.Tensor, torch.Tensor]:
    """diffusers' WanRotaryPosEmbed buffers: cos / sin [max_len, head_dim] float32 (from float64), each frequency
    repeated twice (interleaved pairs); columns: time (head_dim - 2 * dim_hw), height, width (dim_hw = 2 * (head_dim // 6))."""
    dim_hw = 2 * (head_dim // 6)
    cos, sin = [], []
    for dim in (head_dim - 2 * dim_hw, dim_hw, dim_hw):
        freqs = 1.0 / (10000.0 ** (torch.arange(0, dim, 2, dtype=torch.float64) / dim))
        freqs = torch.outer(torch.arange(max_len), freqs)
        cos.append(freqs.cos().repeat_interleave(2, dim=1).float())
        sin.append(freqs.sin().repeat_interleave(2, dim=1).float())
    return torch.cat(cos, dim=1), torch.cat(sin, dim=1)


def rope_grid(table: torch.Tensor, head_dim: int, f: int, h: int, w: int) -> torch.Tensor:
    """[max_len, head_dim] -> [1, f*h*w, 1, head_dim]: the time / height / width columns at each token's position."""
    dim_hw = 2 * (head_dim // 6)
    tf, th, tw = table.split([head_dim - 2 * dim_hw, dim_hw, dim_hw], dim=1)
    grid = [
        tf[:f].view(f, 1, 1, -1).expand(f, h, w, -1),
        th[:h].view(1, h, 1, -1).expand(f, h, w, -1),
        tw[:w].view(1, 1, w, -1).expand(f, h, w, -1),
    ]
    return torch.cat(grid, dim=-1).reshape(1, f * h * w, 1, -1)


def rope_apply_real(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """diffusers' Wan RoPE on [B, S, H, D] in the operands' dtypes (pairs (x1, x2) rotated by cos / sin)."""
    x1, x2 = x.unflatten(-1, (-1, 2)).unbind(-1)
    cos, sin = cos[..., 0::2], sin[..., 1::2]
    out = torch.empty_like(x)
    out[..., 0::2] = x1 * cos - x2 * sin
    out[..., 1::2] = x1 * sin + x2 * cos
    return out.type_as(x)


def timestep_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    """diffusers' `Timesteps(dim, flip_sin_to_cos=True, downscale_freq_shift=0)`: [N] -> [N, dim] float32 (cos, sin)."""
    half = dim // 2
    exponent = -math.log(10000) * torch.arange(start=0, end=half, dtype=torch.float32, device=t.device) / half
    emb = t[:, None].float() * torch.exp(exponent)[None, :]
    emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)
    return torch.cat([emb[:, half:], emb[:, :half]], dim=-1)


def float32_layer_norm(norm: nn.LayerNorm, x: torch.Tensor) -> torch.Tensor:
    """diffusers' FP32LayerNorm on a float32 input (weights upcast)."""
    w = None if norm.weight is None else norm.weight.float()
    b = None if norm.bias is None else norm.bias.float()
    return F.layer_norm(x, norm.normalized_shape, w, b, norm.eps)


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

    def forward_diffusers(self, x: torch.Tensor, context: torch.Tensor | None, rope: torch.Tensor | None):
        """WanAttnProcessor: self-attention (`context` None, with RoPE) or cross-attention, no mask. The q / k norms are
        `torch.nn.RMSNorm`'s (torch 2.6 adds `eps` rounded to the input's dtype)."""
        kv = x if context is None else context
        nq, nk = self.norm_q, self.norm_k
        q = F.rms_norm(self.q(x), nq.weight.shape, nq.weight, nq.eps)
        k = F.rms_norm(self.k(kv), nk.weight.shape, nk.weight, nk.eps)
        q, k, v = (t.unflatten(2, (self.num_heads, -1)) for t in (q, k, self.v(kv)))
        if rope is not None:
            q, k = rope_apply_real(q, *rope), rope_apply_real(k, *rope)
        out = F.scaled_dot_product_attention(q.permute(0, 2, 1, 3), k.permute(0, 2, 1, 3), v.permute(0, 2, 1, 3))
        return self.o(out.permute(0, 2, 1, 3).flatten(2, 3).type_as(q))


def modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return x * (1 + scale) + shift


class DiTBlock(nn.Module):
    """Self-attention, cross-attention to the context, FFN; adaLN modulation from `t_mod`.

    `t_mod` is [B, 6, D] (one timestep per sample) or [B, S, 6, D] (one per token).
    """

    def __init__(
        self, hidden_dim: int, attn_head_dim: int, num_heads: int, ffn_dim: int, eps: float, diffusers: bool = False
    ):
        super().__init__()
        self.num_heads = num_heads
        self.diffusers = diffusers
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
        if self.diffusers:
            return self.forward_diffusers(x, context, t_mod, freqs)
        q, k, v, mods = self.qkv(x, t_mod, freqs)
        return self.post(x, attention(q, k, v, self.num_heads, self_attn_mask), mods, context, context_mask)

    def forward_diffusers(self, x, context, t_mod, rope):
        """WanTransformerBlock: per-token `t_mod` [B, S, 6, D], `rope` (cos, sin) [2, 1, S, 1, head_dim], no masks."""
        mods = (self.modulation.unsqueeze(0) + t_mod.float()).chunk(6, dim=2)
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (m.squeeze(2) for m in mods)
        h = (float32_layer_norm(self.norm1, x.float()) * (1 + scale_msa) + shift_msa).type_as(x)
        x = (x.float() + self.self_attn.forward_diffusers(h, None, rope) * gate_msa).type_as(x)
        x = x + self.cross_attn.forward_diffusers(float32_layer_norm(self.norm3, x.float()).type_as(x), context, None)
        h = (float32_layer_norm(self.norm2, x.float()) * (1 + scale_mlp) + shift_mlp).type_as(x)
        return (x.float() + self.ffn(h).float() * gate_mlp).type_as(x)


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

    rope_cos: torch.Tensor  # (diffusers)
    rope_sin: torch.Tensor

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
            DiTBlock(c.hidden_dim, c.attn_head_dim, c.num_heads, c.ffn_dim, c.eps, c.diffusers)
            for _ in range(c.num_layers)
        )
        self.head = Head(c.hidden_dim, c.out_dim, c.patch_size, c.eps)
        if c.diffusers:
            cos, sin = rope_buffers(c.attn_head_dim, c.rope_max_seq_len)
            self.register_buffer("rope_cos", cos, persistent=False)
            self.register_buffer("rope_sin", sin, persistent=False)

    def prepare(self, latents: torch.Tensor, timestep: torch.Tensor, context: torch.Tensor):
        """latents [B, C, F, H, W], timestep [B], context [B, L, text_dim] ->
        tokens [B, S, D], t [B, S, D], t_mod [B, S, 6, D], context [B, L, D], freqs [S, 1, head_dim // 2], (f, h, w).
        `diffusers`: freqs = (cos, sin) stacked [2, 1, S, 1, head_dim]; the tokens stay a transposed view of the patch
        embedding.
        """
        c = self.config
        b = latents.shape[0]
        x = self.patch_embedding(latents)
        f, h, w = x.shape[2:]
        token_t = torch.ones((b, f, h * w), dtype=timestep.dtype, device=timestep.device) * timestep.view(b, 1, 1)
        token_t[:, 0] = 0  # the first latent frame is clean
        if c.diffusers:
            sinusoid = timestep_embedding(token_t.reshape(-1), c.freq_dim).unflatten(0, (b, -1))
            t = self.time_embedding(sinusoid.to(next(self.time_embedding.parameters()).dtype)).type_as(context)
            freqs = torch.stack(
                [rope_grid(table, c.attn_head_dim, f, h, w) for table in (self.rope_cos, self.rope_sin)]
            )
            tokens = x.flatten(2).transpose(1, 2)
        else:
            t = self.time_embedding(sinusoidal_embedding_1d(c.freq_dim, token_t.reshape(-1))).reshape(
                b, -1, c.hidden_dim
            )
            freqs = rope_freqs_3d(c.attn_head_dim, f, h, w).to(latents.device)
            tokens = x.flatten(2).transpose(1, 2).contiguous()
        t_mod = self.time_projection(t).unflatten(2, (6, c.hidden_dim))
        return tokens, t, t_mod, self.text_embedding(context), freqs, (f, h, w)

    def unpatchify(self, x: torch.Tensor, grid: tuple[int, int, int]) -> torch.Tensor:
        (f, h, w), (pf, ph, pw) = grid, self.config.patch_size
        x = x.view(x.shape[0], f, h, w, pf, ph, pw, -1)
        return x.permute(0, 7, 1, 4, 2, 5, 3, 6).reshape(x.shape[0], -1, f * pf, h * ph, w * pw)

    def post(self, tokens: torch.Tensor, t: torch.Tensor, grid: tuple[int, int, int]) -> torch.Tensor:
        return self.unpatchify(self.head(tokens, t), grid)
