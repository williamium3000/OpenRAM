# Copied from black-forest-labs/flux2 @50fe516 (Apache-2.0): src/flux2/model.py
# Trimmed to what ImageWAM uses: the klein transformer without guidance embedding; dropped `Flux2.forward` and the
# reference-KV-cache paths (`forward_kv_extract` / `forward_kv_cached`, `causal_attn_fn`, modulation blending), since
# ImageWAM runs its own joint attention. Blocks are split into `qkv` / `post` (as ImageWAM's MoT calls them) so a
# mixture-of-transformers can attend jointly across experts; `qkv` also applies RoPE (one `pe` over [txt; img]) and
# returns heads flattened to [B, L, H * D]. Upstream signatures (`disable_bias`, `timestep_embedding` options) are kept; `SelfAttention` / `SingleStreamBlock` take an explicit
# `head_dim` so the ImageWAM action expert (hidden 1024, attention 24 x 128) can reuse them. einops replaced by torch
# ops. Numerics are unchanged, including RoPE computed in the dtype of the position ids.
"""FLUX.2 [klein] transformer. Weights: `black-forest-labs/FLUX.2-klein-base-4B/flux-2-klein-base-4b.safetensors`
(keys as-is)."""

from __future__ import annotations

import dataclasses
import math

import torch
from torch import Tensor, nn


@dataclasses.dataclass(frozen=True, kw_only=True)
class Flux2Config:
    """Defaults are FLUX.2 [klein] 4B (`Klein4BParams`)."""

    in_channels: int = 128
    context_in_dim: int = 7680
    hidden_size: int = 3072
    num_heads: int = 24
    depth: int = 5
    depth_single_blocks: int = 20
    axes_dim: tuple[int, ...] = (32, 32, 32, 32)
    theta: int = 2000
    mlp_ratio: float = 3.0


def timestep_embedding(t: Tensor, dim, max_period=10000, time_factor: float = 1000.0):
    """Sinusoidal embedding [N, dim] of `t` [N]. `time_factor * t` runs in the dtype of `t`."""
    t = time_factor * t
    half = dim // 2
    freqs = torch.exp(
        -math.log(max_period) * torch.arange(start=0, end=half, device=t.device, dtype=torch.float32) / half
    )

    args = t[:, None].float() * freqs[None]
    embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2:
        embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
    if torch.is_floating_point(t):
        embedding = embedding.to(t)
    return embedding


def rope(pos: Tensor, dim: int, theta: int) -> Tensor:
    """Rotation matrices [..., n, dim // 2, 2, 2], computed in the dtype of `pos` and returned as float32."""
    scale = torch.arange(0, dim, 2, dtype=pos.dtype, device=pos.device) / dim
    omega = 1.0 / (theta**scale)
    out = torch.einsum("...n,d->...nd", pos, omega)
    out = torch.stack([torch.cos(out), -torch.sin(out), torch.sin(out), torch.cos(out)], dim=-1)
    return out.unflatten(-1, (2, 2)).float()


def apply_rope(xq: Tensor, xk: Tensor, freqs_cis: Tensor) -> tuple[Tensor, Tensor]:
    xq_ = xq.float().reshape(*xq.shape[:-1], -1, 1, 2)
    xk_ = xk.float().reshape(*xk.shape[:-1], -1, 1, 2)
    xq_out = freqs_cis[..., 0] * xq_[..., 0] + freqs_cis[..., 1] * xq_[..., 1]
    xk_out = freqs_cis[..., 0] * xk_[..., 0] + freqs_cis[..., 1] * xk_[..., 1]
    return xq_out.reshape(*xq.shape).type_as(xq), xk_out.reshape(*xk.shape).type_as(xk)


class EmbedND(nn.Module):
    """Position ids [B, L, n_axes] -> RoPE [B, 1, L, head_dim // 2, 2, 2], one block of `axes_dim[i]` per axis."""

    def __init__(self, dim: int, theta: int, axes_dim: tuple[int, ...]):
        super().__init__()
        self.dim = dim
        self.theta = theta
        self.axes_dim = axes_dim

    def forward(self, ids: Tensor) -> Tensor:
        emb = torch.cat([rope(ids[..., i], self.axes_dim[i], self.theta) for i in range(len(self.axes_dim))], dim=-3)
        return emb.unsqueeze(1)


class MLPEmbedder(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, disable_bias: bool = False):
        super().__init__()
        self.in_layer = nn.Linear(in_dim, hidden_dim, bias=not disable_bias)
        self.silu = nn.SiLU()
        self.out_layer = nn.Linear(hidden_dim, hidden_dim, bias=not disable_bias)

    def forward(self, x: Tensor) -> Tensor:
        return self.out_layer(self.silu(self.in_layer(x)))


class RMSNorm(torch.nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(dim))

    def forward(self, x: Tensor):
        x_dtype = x.dtype
        x = x.float()
        rrms = torch.rsqrt(torch.mean(x**2, dim=-1, keepdim=True) + 1e-6)
        return (x * rrms).to(dtype=x_dtype) * self.scale


class QKNorm(torch.nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.query_norm = RMSNorm(dim)
        self.key_norm = RMSNorm(dim)

    def forward(self, q: Tensor, k: Tensor, v: Tensor) -> tuple[Tensor, Tensor]:
        q = self.query_norm(q)
        k = self.key_norm(k)
        return q.to(v), k.to(v)


class SelfAttention(nn.Module):
    """QKV / output projections and QK norm of one stream; the attention itself is computed by the caller."""

    def __init__(self, dim: int, num_heads: int, head_dim: int):
        super().__init__()
        self.num_heads = num_heads
        self.qkv = nn.Linear(dim, 3 * num_heads * head_dim, bias=False)
        self.norm = QKNorm(head_dim)
        self.proj = nn.Linear(num_heads * head_dim, dim, bias=False)


class SiLUActivation(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate_fn = nn.SiLU()

    def forward(self, x: Tensor) -> Tensor:
        x1, x2 = x.chunk(2, dim=-1)
        return self.gate_fn(x1) * x2


class Modulation(nn.Module):
    def __init__(self, dim: int, double: bool, disable_bias: bool = False):
        super().__init__()
        self.is_double = double
        self.multiplier = 6 if double else 3
        self.lin = nn.Linear(dim, self.multiplier * dim, bias=not disable_bias)

    def forward(self, vec: torch.Tensor):
        """vec [B, D] -> ((shift, scale, gate), (shift, scale, gate) | None), each [B, 1, D]."""
        out = self.lin(nn.functional.silu(vec))
        if out.ndim == 2:
            out = out[:, None, :]
        out = out.chunk(self.multiplier, dim=-1)
        return out[:3], out[3:] if self.is_double else None


class LastLayer(nn.Module):
    def __init__(self, hidden_size: int, out_channels: int):
        super().__init__()
        self.norm_final = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.linear = nn.Linear(hidden_size, out_channels, bias=False)
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(hidden_size, 2 * hidden_size, bias=False))

    def forward(self, x: torch.Tensor, vec: torch.Tensor) -> torch.Tensor:
        mod = self.adaLN_modulation(vec)
        shift, scale = mod.chunk(2, dim=-1)
        if shift.ndim == 2:
            shift = shift[:, None, :]
            scale = scale[:, None, :]
        x = (1 + scale) * self.norm_final(x) + shift
        x = self.linear(x)
        return x


def flatten_heads(x: Tensor) -> Tensor:
    """[B, H, L, D] -> [B, L, H * D]."""
    return x.transpose(1, 2).reshape(x.shape[0], x.shape[2], x.shape[1] * x.shape[3])


def stream_qkv(norm: nn.Module, attn: SelfAttention, x: Tensor, mod1) -> tuple[Tensor, Tensor, Tensor]:
    """Pre-attention half of one double-block stream: modulated norm, QKV, QK norm -> q, k, v [B, H, L, D]."""
    shift, scale, _ = mod1
    qkv = attn.qkv((1 + scale) * norm(x) + shift)
    q, k, v = qkv.unflatten(-1, (3, attn.num_heads, -1)).permute(2, 0, 3, 1, 4)
    q, k = attn.norm(q, k, v)
    return q, k, v


def stream_post(attn: SelfAttention, norm2: nn.Module, mlp: nn.Module, x: Tensor, attn_out: Tensor, mod1, mod2):
    """Post-attention half of one double-block stream: gated attention and MLP residuals."""
    x = x + mod1[2] * attn.proj(attn_out)
    return x + mod2[2] * mlp((1 + mod2[1]) * norm2(x) + mod2[0])


class DoubleStreamBlock(nn.Module):
    """Separate weights for the image and text streams; attention is joint over [txt; img]."""

    def __init__(self, hidden_size: int, num_heads: int, mlp_ratio: float):
        super().__init__()
        mlp_hidden_dim = int(hidden_size * mlp_ratio)
        head_dim = hidden_size // num_heads
        self.img_norm1 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.img_attn = SelfAttention(hidden_size, num_heads, head_dim)
        self.img_norm2 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.img_mlp = nn.Sequential(
            nn.Linear(hidden_size, mlp_hidden_dim * 2, bias=False),
            SiLUActivation(),
            nn.Linear(mlp_hidden_dim, hidden_size, bias=False),
        )
        self.txt_norm1 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.txt_attn = SelfAttention(hidden_size, num_heads, head_dim)
        self.txt_norm2 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.txt_mlp = nn.Sequential(
            nn.Linear(hidden_size, mlp_hidden_dim * 2, bias=False),
            SiLUActivation(),
            nn.Linear(mlp_hidden_dim, hidden_size, bias=False),
        )

    def qkv(self, img: Tensor, txt: Tensor, pe: Tensor, mod_img, mod_txt) -> tuple[Tensor, Tensor, Tensor]:
        """q, k, v [B, L_txt + L_img, H * D] over [txt; img], RoPE `pe` (over [txt; img]) applied."""
        img_q, img_k, img_v = stream_qkv(self.img_norm1, self.img_attn, img, mod_img[0])
        txt_q, txt_k, txt_v = stream_qkv(self.txt_norm1, self.txt_attn, txt, mod_txt[0])
        q, k = apply_rope(torch.cat((txt_q, img_q), dim=2), torch.cat((txt_k, img_k), dim=2), pe)
        return flatten_heads(q), flatten_heads(k), flatten_heads(torch.cat((txt_v, img_v), dim=2))

    def post(self, img: Tensor, txt: Tensor, attn_out: Tensor, mod_img, mod_txt) -> tuple[Tensor, Tensor]:
        txt_attn, img_attn = attn_out.split([txt.shape[1], img.shape[1]], dim=1)
        img = stream_post(self.img_attn, self.img_norm2, self.img_mlp, img, img_attn, *mod_img)
        txt = stream_post(self.txt_attn, self.txt_norm2, self.txt_mlp, txt, txt_attn, *mod_txt)
        return img, txt


class SingleStreamBlock(nn.Module):
    """Fused QKV + MLP input projection (`linear1`) and fused output projection (`linear2`)."""

    def __init__(self, hidden_size: int, num_heads: int, head_dim: int, mlp_ratio: float):
        super().__init__()
        self.num_heads = num_heads
        self.attn_dim = num_heads * head_dim
        self.mlp_hidden_dim = int(hidden_size * mlp_ratio)
        self.linear1 = nn.Linear(hidden_size, 3 * self.attn_dim + 2 * self.mlp_hidden_dim, bias=False)
        self.linear2 = nn.Linear(self.attn_dim + self.mlp_hidden_dim, hidden_size, bias=False)
        self.norm = QKNorm(head_dim)
        self.pre_norm = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.mlp_act = SiLUActivation()

    def qkv(self, x: Tensor, pe: Tensor, mod) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """q, k, v [B, L, H * D] (RoPE applied) and the MLP input."""
        shift, scale, _ = mod
        qkv, mlp = self.linear1((1 + scale) * self.pre_norm(x) + shift).split(
            [3 * self.attn_dim, 2 * self.mlp_hidden_dim], dim=-1
        )
        q, k, v = qkv.unflatten(-1, (3, self.num_heads, -1)).permute(2, 0, 3, 1, 4)
        q, k = self.norm(q, k, v)
        q, k = apply_rope(q, k, pe)
        return flatten_heads(q), flatten_heads(k), flatten_heads(v), mlp

    def post(self, x: Tensor, attn_out: Tensor, mlp: Tensor, mod) -> Tensor:
        return x + mod[2] * self.linear2(torch.cat((attn_out, self.mlp_act(mlp)), 2))


class Flux2(nn.Module):
    """FLUX.2 transformer weights. Callers run the blocks (see ImageWAM's mixture-of-transformers)."""

    def __init__(self, config: Flux2Config):
        super().__init__()
        c = self.config = config
        head_dim = c.hidden_size // c.num_heads
        if sum(c.axes_dim) != head_dim:
            raise ValueError(f"axes_dim {c.axes_dim} must sum to the head dim {head_dim}")
        self.pe_embedder = EmbedND(dim=head_dim, theta=c.theta, axes_dim=c.axes_dim)
        self.img_in = nn.Linear(c.in_channels, c.hidden_size, bias=False)
        self.time_in = MLPEmbedder(in_dim=256, hidden_dim=c.hidden_size, disable_bias=True)
        self.txt_in = nn.Linear(c.context_in_dim, c.hidden_size, bias=False)
        self.double_blocks = nn.ModuleList(
            DoubleStreamBlock(c.hidden_size, c.num_heads, c.mlp_ratio) for _ in range(c.depth)
        )
        self.single_blocks = nn.ModuleList(
            SingleStreamBlock(c.hidden_size, c.num_heads, head_dim, c.mlp_ratio) for _ in range(c.depth_single_blocks)
        )
        self.double_stream_modulation_img = Modulation(c.hidden_size, double=True, disable_bias=True)
        self.double_stream_modulation_txt = Modulation(c.hidden_size, double=True, disable_bias=True)
        self.single_stream_modulation = Modulation(c.hidden_size, double=False, disable_bias=True)
        self.final_layer = LastLayer(c.hidden_size, c.in_channels)
