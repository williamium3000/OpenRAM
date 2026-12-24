# Ported from Cosmos Policy (github.com/NVlabs/cosmos-policy @18a2acc, Apache-2.0), which vendors Cosmos-Predict2
# (imaginaire): cosmos_policy/_src/predict2/networks/{minimal_v4_dit.py, minimal_v1_lvg_dit.py}. Kept the path the 2B
# Video2World model runs: rope3d positions (no learnable / extra per-block embeddings), AdaLN-LoRA, padding-mask and
# condition-mask input channels, dense self-attention (torch SDPA, as `minimal_a2a` runs on A100), no context
# parallelism / checkpointing / NATTEN / KV cache. Transformer Engine's RMSNorm and fused RoPE are re-expressed in
# torch (`rms_norm`, `rope_apply`).
"""Cosmos-Predict2 DiT (`MinimalV1LVGDiT`): a video DiT on Wan2.1-VAE latents with AdaLN-LoRA modulation, T5
cross-attention and 3D RoPE; one timestep per latent frame."""

from __future__ import annotations

import dataclasses
import math

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import CheckpointPolicy, checkpoint, create_selective_checkpoint_contexts


@dataclasses.dataclass(frozen=True, kw_only=True)
class CosmosPredict2DiTConfig:
    """Defaults are Cosmos-Predict2-2B (Video2World, 480p 16 fps)."""

    in_channels: int = 16  # latent channels; a condition-mask and a padding-mask channel are appended
    out_channels: int = 16
    model_channels: int = 2048
    num_blocks: int = 28
    num_heads: int = 16
    mlp_ratio: float = 4.0
    crossattn_emb_channels: int = 1024
    patch_spatial: int = 2
    patch_temporal: int = 1
    adaln_lora_dim: int = 256
    max_img_h: int = 240  # RoPE position tables (latent pixels)
    max_img_w: int = 240
    max_frames: int = 128
    rope_h_extrapolation_ratio: float = 3.0
    rope_w_extrapolation_ratio: float = 3.0
    rope_t_extrapolation_ratio: float = 1.0
    rope_enable_fps_modulation: bool = False
    base_fps: int = 24
    timestep_scale: float = 1.0  # `MinimalV1LVGDiT`: timesteps are scaled before the embedding
    # The released 2B nets ran in bf16 with their RoPE position / frequency-range buffers cast to bf16 too.
    rope_buffers_dtype: str = "bfloat16"
    # The reference's selective activation checkpointing (LIBERO: mode "predict2_2b_720") per block and final layer.
    gradient_checkpointing: bool = True
    # diffusers 0.37.1's arithmetic (Apache-2.0, models/transformers/transformer_cosmos.py: `CosmosTransformer3DModel`,
    # as StarVLA's WM4A runs it under bf16 autocast): plain-torch RMSNorm, float32 RoPE tables applied unfused
    # (`forward_diffusers`; the TE-kernel re-expressions above are the official checkpoint's path).
    diffusers: bool = False


# Its `predict2_2B_720_context_fn` keeps, of a block's 16 matmuls, the outputs of self-attention v / out,
# cross-attention q / k / v / out and the MLP's first layer (its 9th-15th: it runs the 6 AdaLN matmuls first) and
# recomputes everything else (attention too: it saves only ops named "flash_attn", not torch's SDPA). Ours run each
# AdaLN pair before its sublayer: the same matmuls are these (1-based) positions. In the final layer: nothing.
_SAVED_MM = {5, 6, 9, 10, 11, 12, 15}


def _predict2_2b_720():
    count = {False: 0, True: 0}  # forward, recomputation

    def policy(ctx, func, *args, **kwargs):
        if func == torch.ops.aten.mm.default:
            count[ctx.is_recompute] = count[ctx.is_recompute] % 16 + 1
            if count[ctx.is_recompute] in _SAVED_MM:
                return CheckpointPolicy.MUST_SAVE
        return CheckpointPolicy.PREFER_RECOMPUTE

    return create_selective_checkpoint_contexts(policy)


def _fma(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    """float32 fused multiply-add (a * b + c rounded once), via float64."""
    return (a.double() * b.double() + c.double()).float()


def _te_layout(x: torch.Tensor, elts: int, threads: int) -> torch.Tensor:
    """[..., d] -> [..., threads, d / threads]: each thread's elements in its load order (`elts` consecutive columns
    per load, loads `threads` vectors apart); columns past d (padding) are zeros."""
    x = F.pad(x, (0, -x.shape[-1] % (threads * elts)))
    return x.view(*x.shape[:-1], -1, threads, elts).transpose(-3, -2).flatten(-2)


def _butterfly(s: torch.Tensor) -> torch.Tensor:  # warp all-reduce by XOR shuffles: a pairwise tree over 32 lanes
    while s.shape[-1] > 1:
        s = s[..., 0::2] + s[..., 1::2]
    return s[..., 0]


def _down_tree(s: torch.Tensor) -> torch.Tensor:  # warp reduce by shuffle-down: lane l += lane l + 16, 8, 4, 2, 1
    while s.shape[-1] > 1:
        s = s[..., : s.shape[-1] // 2] + s[..., s.shape[-1] // 2 :]
    return s[..., 0]


# Transformer Engine 2.2's RMSNorm kernels for bf16 (`rmsnorm_fwd_general_kernel`, `rmsnorm_bwd_general_kernel` and its
# finalize kernel) per hidden size: elements per load, warps per row (WARPS_N), rows per CTA (backward WARPS_M).
_TE_FWD_ELTS = {128: 4, 2048: 8}
_TE_BWD = {128: (4, 1, 4), 2048: (8, 4, 1)}
# Occupancy (CTAs per SM) of TE's 128-column RMSNorm backward kernel on A100 (SM80): with the SM count it sets that
# kernel's grid, i.e. the order of the weight-gradient sums. Found on a real training step (bit-exact only with 12).
TE_RMSNORM_BWD_CTAS_PER_SM = 12


class _TERMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, eps: float):  # pyright: ignore[reportIncompatibleMethodOverride]
        d = x.shape[-1]
        xf = x.float().reshape(-1, d)
        sq = _te_layout(xf * xf, _TE_FWD_ELTS.get(d, 8), 32)
        s = sq[..., 0]
        for i in range(1, sq.shape[-1]):
            s = s + sq[..., i]
        rs = torch.rsqrt(_butterfly(s) * (1.0 / d) + eps)
        ctx.save_for_backward(x, weight, rs)
        return (xf * rs[:, None] * weight.float()).to(x.dtype).view(x.shape)

    @staticmethod
    def backward(ctx, dz: torch.Tensor):  # pyright: ignore[reportIncompatibleMethodOverride]
        x, weight, rs = ctx.saved_tensors
        d = x.shape[-1]
        elts, warps_n, warps_m = _TE_BWD[d]
        y = rs[:, None] * x.float().reshape(-1, d)
        dzf = dz.float().reshape(-1, d)
        dy = weight.float() * dzf
        # dx = rs (dy - mean(dy y) y): per-thread FMA chain, then the row reduction
        pdy, py = _te_layout(dy, elts, 32 * warps_n), _te_layout(y, elts, 32 * warps_n)
        acc = torch.zeros(pdy.shape[:-1], device=dy.device)
        for i in range(pdy.shape[-1]):
            acc = _fma(pdy[..., i], py[..., i], acc)
        if warps_n == 1:
            mdyy = _butterfly(acc)
        else:  # each warp reduces down to lane 0, then the warps are summed in order
            warps = _down_tree(acc.view(acc.shape[0], warps_n, 32))
            mdyy = torch.zeros_like(warps[:, 0])
            for w in range(warps_n):
                mdyy = mdyy + warps[:, w]
        dx = rs[:, None] * _fma(-(mdyy * (1.0 / d))[:, None], y, dy)
        # dgamma = sum over rows of dz y: per-thread FMA chains over the rows of a CTA's warp, the CTA's warps summed,
        # then the finalize kernel (4 warps, CTA partials strided by 4, then a tree)
        rows = dzf.shape[0]
        sms = torch.cuda.get_device_properties(dz.device).multi_processor_count if dz.is_cuda else 1
        ctas = min(-(-rows // warps_m), sms * (TE_RMSNORM_BWD_CTAS_PER_SM if warps_m == 4 else 1 << 30))
        per_iter = warps_m * ctas
        pad = -rows % per_iter
        zdz, zy = (F.pad(t, (0, 0, 0, pad)).view(-1, ctas, warps_m, d) for t in (dzf, y))
        part = torch.zeros((ctas, warps_m, d), device=dz.device)
        for k in range(zdz.shape[0]):
            part = _fma(zdz[k], zy[k], part)
        cta = part[:, 0]
        for w in range(1, warps_m):
            cta = cta + part[:, w]
        pad = -ctas % 4
        cta = F.pad(cta, (0, 0, 0, pad)).view(-1, 4, d)
        s = torch.zeros((4, d), device=dz.device)
        for k in range(cta.shape[0]):
            s = s + cta[k]
        dgamma = (s[0] + s[2]) + (s[1] + s[3])
        return dx.to(x.dtype).view(x.shape), dgamma.to(weight.dtype), None


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Transformer Engine 2.2's RMSNorm for bf16 rows of 128 or 2048, op for op, forward and backward (its "general"
    kernels: float32 math, each warp lane sums its elements in load order, lanes reduced by shuffles; the weight
    gradient reduced over the backward kernel's CTA grid). TE takes other ("tuned") kernels for 2048 columns when the
    row count is a multiple of 4: not reproduced."""
    return _TERMSNorm.apply(x, weight, eps)  # pyright: ignore[reportReturnType]


class _TERoPE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, freqs: torch.Tensor):  # pyright: ignore[reportIncompatibleMethodOverride]
        f = freqs.view(1, x.shape[1], 1, -1)
        ctx.save_for_backward(f)
        xf = x.float()
        x1, x2 = xf.chunk(2, dim=-1)
        return _fma(xf, f.cos(), torch.cat([-x2, x1], dim=-1) * f.sin()).to(x.dtype)

    @staticmethod
    def backward(ctx, g: torch.Tensor):  # pyright: ignore[reportIncompatibleMethodOverride]
        (f,) = ctx.saved_tensors
        gf = g.float()
        g1, g2 = gf.chunk(2, dim=-1)
        return _fma(gf, f.cos(), torch.cat([g2, -g1], dim=-1) * f.sin()).to(g.dtype), None


def rope_apply(x: torch.Tensor, freqs: torch.Tensor) -> torch.Tensor:
    """Transformer Engine 2.2's fused RoPE (`bshd`, non-interleaved halves) on x [B, S, H, D] with angles [S, 1, 1, D]:
    float32 `x * cos + rotate_half(x) * sin` with the first product fused (FMA), rounded to x's dtype; its backward
    kernel likewise (rotation by -angle)."""
    return _TERoPE.apply(x, freqs)  # pyright: ignore[reportReturnType]


def rope_angles(c: CosmosPredict2DiTConfig, t: int, h: int, w: int, fps: torch.Tensor | None, device) -> torch.Tensor:
    """`VideoRopePosition3DEmb`: angles [t*h*w, 1, 1, head_dim] (float32); the head dim is split between time,
    height and width, each half repeated twice."""
    head_dim = c.model_channels // c.num_heads
    dim_h = head_dim // 6 * 2
    dim_t = head_dim - 2 * dim_h
    n = max(c.max_img_h // c.patch_spatial, c.max_img_w // c.patch_spatial, c.max_frames // c.patch_temporal)
    buf = getattr(torch, c.rope_buffers_dtype)
    seq = torch.arange(n, dtype=torch.float, device=device).to(buf).float()
    spatial_range = (torch.arange(0, dim_h, 2, device=device)[: dim_h // 2].float() / dim_h).to(buf).float()
    temporal_range = (torch.arange(0, dim_t, 2, device=device)[: dim_t // 2].float() / dim_t).to(buf).float()
    h_theta = 10000.0 * c.rope_h_extrapolation_ratio ** (dim_h / (dim_h - 2))
    w_theta = 10000.0 * c.rope_w_extrapolation_ratio ** (dim_h / (dim_h - 2))
    t_theta = 10000.0 * c.rope_t_extrapolation_ratio ** (dim_t / (dim_t - 2))
    emb_h = torch.outer(seq[:h], 1.0 / (h_theta**spatial_range))
    emb_w = torch.outer(seq[:w], 1.0 / (w_theta**spatial_range))
    pos_t = seq[:t].to(buf) / fps[:1] * c.base_fps if c.rope_enable_fps_modulation and fps is not None else seq[:t]
    emb_t = torch.outer(pos_t.float(), 1.0 / (t_theta**temporal_range))
    emb = torch.cat(
        [
            emb_t[:, None, None].expand(t, h, w, -1),
            emb_h[None, :, None].expand(t, h, w, -1),
            emb_w[None, None, :].expand(t, h, w, -1),
        ]
        * 2,
        dim=-1,
    )
    return emb.reshape(t * h * w, 1, 1, head_dim).float()


def rope_cos_sin(c: CosmosPredict2DiTConfig, t: int, h: int, w: int, device) -> tuple[torch.Tensor, torch.Tensor]:
    """diffusers' `CosmosRotaryPosEmbed` without fps modulation (StarVLA passes no fps): cos / sin [t*h*w, head_dim]
    float32, the head dim split (time, height, width), the three halves repeated twice."""
    head_dim = c.model_channels // c.num_heads
    dim_h = head_dim // 6 * 2
    dim_t = head_dim - 2 * dim_h
    n = max(c.max_frames // c.patch_temporal, c.max_img_h // c.patch_spatial, c.max_img_w // c.patch_spatial)
    seq = torch.arange(n, dtype=torch.float32, device=device)
    h_theta = 10000.0 * c.rope_h_extrapolation_ratio ** (dim_h / (dim_h - 2))
    w_theta = 10000.0 * c.rope_w_extrapolation_ratio ** (dim_h / (dim_h - 2))
    t_theta = 10000.0 * c.rope_t_extrapolation_ratio ** (dim_t / (dim_t - 2))
    spatial = torch.arange(0, dim_h, 2, dtype=torch.float32, device=device)[: dim_h // 2] / dim_h
    temporal = torch.arange(0, dim_t, 2, dtype=torch.float32, device=device)[: dim_t // 2] / dim_t
    emb_t = torch.outer(seq[:t], 1.0 / t_theta**temporal)[:, None, None, :].expand(t, h, w, -1)
    emb_h = torch.outer(seq[:h], 1.0 / h_theta**spatial)[None, :, None, :].expand(t, h, w, -1)
    emb_w = torch.outer(seq[:w], 1.0 / w_theta**spatial)[None, None, :, :].expand(t, h, w, -1)
    freqs = torch.cat([emb_t, emb_h, emb_w] * 2, dim=-1).flatten(0, 2).float()
    return torch.cos(freqs), torch.sin(freqs)


def rope_apply_diffusers(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """diffusers' `apply_rotary_emb(use_real=True, use_real_unbind_dim=-2)` on x [B, H, S, D] (halves, not pairs):
    float32 products, rounded to x's dtype."""
    x1, x2 = x.reshape(*x.shape[:-1], 2, -1).unbind(-2)
    rotated = torch.cat([-x2, x1], dim=-1)
    return (x.float() * cos + rotated.float() * sin).to(x.dtype)


def rms_norm_diffusers(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """diffusers' `RMSNorm` (elementwise affine): float32 statistics, the normalized values cast to the (bf16)
    weight's dtype before the product."""
    y = x * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + eps)
    return y.to(weight.dtype) * weight


def timestep_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    """`Timesteps`: [B, T] -> [B, T, dim] (cos, sin), computed in float32, returned in t's dtype."""
    half = dim // 2
    exponent = -math.log(10000) * torch.arange(half, dtype=torch.float32, device=t.device) / (half - 0.0)
    emb = t.flatten().float()[:, None] * torch.exp(exponent)[None, :]
    return torch.cat([torch.cos(emb), torch.sin(emb)], dim=-1).to(t.dtype).view(*t.shape, dim)


class NormWeight(nn.Module):
    """A Transformer Engine RMSNorm's parameter (the norm itself is `rms_norm`)."""

    def __init__(self, dim: int):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))


class Attention(nn.Module):
    def __init__(self, dim: int, context_dim: int | None, num_heads: int):
        super().__init__()
        self.num_heads, self.head_dim = num_heads, dim // num_heads
        ctx = dim if context_dim is None else context_dim
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(ctx, dim, bias=False)
        self.v_proj = nn.Linear(ctx, dim, bias=False)
        self.output_proj = nn.Linear(dim, dim, bias=False)
        self.q_norm, self.k_norm = NormWeight(self.head_dim), NormWeight(self.head_dim)

    def forward(self, x: torch.Tensor, context: torch.Tensor | None = None, rope: torch.Tensor | None = None):
        ctx = x if context is None else context
        q, k, v = (p(i).unflatten(-1, (self.num_heads, self.head_dim)) for p, i in
                   ((self.q_proj, x), (self.k_proj, ctx), (self.v_proj, ctx)))  # fmt: skip
        q, k = rms_norm(q, self.q_norm.weight), rms_norm(k, self.k_norm.weight)
        if rope is not None:
            q, k = rope_apply(q, rope), rope_apply(k, rope)
        out = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
        return self.output_proj(out.transpose(1, 2).flatten(2))

    def forward_diffusers(self, x, context=None, rope=None):
        """`CosmosAttnProcessor2_0` on x [B, S, D] (its GQA repeats are no-ops: as many k / v heads as q's)."""
        ctx = x if context is None else context
        q, k, v = (p(i).unflatten(2, (self.num_heads, -1)).transpose(1, 2) for p, i in
                   ((self.q_proj, x), (self.k_proj, ctx), (self.v_proj, ctx)))  # fmt: skip
        # diffusers' `Attention` default eps (the blocks pass none), unlike the time embedding norm's 1e-6
        q, k = rms_norm_diffusers(q, self.q_norm.weight, eps=1e-5), rms_norm_diffusers(k, self.k_norm.weight, eps=1e-5)
        if rope is not None:
            q, k = rope_apply_diffusers(q, *rope), rope_apply_diffusers(k, *rope)
        out = F.scaled_dot_product_attention(q, k, v)
        return self.output_proj(out.transpose(1, 2).flatten(2, 3).type_as(q))


def _adaln(dim: int, lora_dim: int, chunks: int) -> nn.Sequential:
    return nn.Sequential(
        nn.SiLU(), nn.Linear(dim, lora_dim, bias=False), nn.Linear(lora_dim, chunks * dim, bias=False)
    )


class FeedForward(nn.Module):
    def __init__(self, dim: int, hidden: int):
        super().__init__()
        self.layer1 = nn.Linear(dim, hidden, bias=False)
        self.layer2 = nn.Linear(hidden, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layer2(F.gelu(self.layer1(x)))


class Block(nn.Module):
    """Self-attention, cross-attention and MLP, each with AdaLN-LoRA shift / scale / gate per latent frame."""

    def __init__(self, c: CosmosPredict2DiTConfig):
        super().__init__()
        d = c.model_channels
        self.layer_norm_self_attn = nn.LayerNorm(d, elementwise_affine=False, eps=1e-6)
        self.self_attn = Attention(d, None, c.num_heads)
        self.layer_norm_cross_attn = nn.LayerNorm(d, elementwise_affine=False, eps=1e-6)
        self.cross_attn = Attention(d, c.crossattn_emb_channels, c.num_heads)
        self.layer_norm_mlp = nn.LayerNorm(d, elementwise_affine=False, eps=1e-6)
        self.mlp = FeedForward(d, int(d * c.mlp_ratio))
        self.adaln_modulation_self_attn = _adaln(d, c.adaln_lora_dim, 3)
        self.adaln_modulation_cross_attn = _adaln(d, c.adaln_lora_dim, 3)
        self.adaln_modulation_mlp = _adaln(d, c.adaln_lora_dim, 3)

    def forward(self, x, emb, context, rope, adaln_lora):
        """x [B, T, H, W, D], emb [B, T, D], adaln_lora [B, T, 3D]."""
        b, t, h, w, d = x.shape

        def mod(adaln):  # -> shift, scale, gate [B, T, 1, 1, D] in x's dtype
            return (m[:, :, None, None].type_as(x) for m in (adaln(emb) + adaln_lora).chunk(3, dim=-1))

        def norm(ln, scale, shift):
            return ln(x) * (1 + scale) + shift

        shift, scale, gate = mod(self.adaln_modulation_self_attn)
        y = self.self_attn(norm(self.layer_norm_self_attn, scale, shift).view(b, -1, d), None, rope)
        x = x + gate * y.view(b, t, h, w, d)
        shift, scale, gate = mod(self.adaln_modulation_cross_attn)
        y = self.cross_attn(norm(self.layer_norm_cross_attn, scale, shift).view(b, -1, d), context)
        x = y.view(b, t, h, w, d) * gate + x
        shift, scale, gate = mod(self.adaln_modulation_mlp)
        y = self.mlp(norm(self.layer_norm_mlp, scale, shift))
        return x + gate * y

    def forward_diffusers(self, x, emb, lora, context, rope):
        """diffusers' `CosmosTransformerBlock` under the reference's bf16 autocast: x [B, S, D], emb [B, D] (the
        normalized sinusoid), lora [B, 3D] (the shared AdaLN-LoRA term); shift / scale / gate per sub-layer."""

        def mod(adaln, ln):  # -> the modulated norm [B, S, D] (float32 under autocast) and the gate [B, 1, D]
            shift, scale, gate = ((m[:, None]) for m in (adaln(emb) + lora).chunk(3, dim=-1))
            return ln(x) * (1 + scale) + shift, gate

        y, gate = mod(self.adaln_modulation_self_attn, self.layer_norm_self_attn)
        x = x + gate * self.self_attn.forward_diffusers(y, None, rope)
        y, gate = mod(self.adaln_modulation_cross_attn, self.layer_norm_cross_attn)
        x = x + gate * self.cross_attn.forward_diffusers(y, context)
        y, gate = mod(self.adaln_modulation_mlp, self.layer_norm_mlp)
        return x + gate * self.mlp(y)


class PatchEmbed(nn.Module):
    def __init__(self, dim_in: int, dim: int):
        super().__init__()
        self.proj = nn.Sequential(nn.Identity(), nn.Linear(dim_in, dim, bias=False))  # (rearrange, linear)


class TimestepEmbedding(nn.Module):
    """AdaLN-LoRA: [B, T, D] sinusoidal embedding -> [B, T, 3D] (added to every block's modulation)."""

    def __init__(self, dim: int):
        super().__init__()
        self.linear_1 = nn.Linear(dim, dim, bias=False)
        self.linear_2 = nn.Linear(dim, 3 * dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear_2(F.silu(self.linear_1(x)))


class FinalLayer(nn.Module):
    def __init__(self, dim: int, dim_out: int, lora_dim: int):
        super().__init__()
        self.layer_norm = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.linear = nn.Linear(dim, dim_out, bias=False)
        self.adaln_modulation = _adaln(dim, lora_dim, 2)

    def forward(self, x, emb, adaln_lora):
        shift, scale = (self.adaln_modulation(emb) + adaln_lora[..., : 2 * x.shape[-1]]).chunk(2, dim=-1)
        return self.linear(self.layer_norm(x) * (1 + scale[:, :, None, None]) + shift[:, :, None, None])


class CosmosPredict2DiT(nn.Module):
    """`MinimalV1LVGDiT`: x [B, C, T, H, W] + condition mask [B, 1, T, H, W] + padding mask [B, 1, H, W] ->
    [B, out_channels, T, H, W]."""

    def __init__(self, config: CosmosPredict2DiTConfig):
        super().__init__()
        c = self.config = config
        d, p, pt = c.model_channels, c.patch_spatial, c.patch_temporal
        self.x_embedder = PatchEmbed((c.in_channels + 2) * p * p * pt, d)
        self.t_embedder = nn.Sequential(nn.Identity(), TimestepEmbedding(d))  # (sinusoids, MLP)
        self.t_embedding_norm = NormWeight(d)
        self.blocks = nn.ModuleList(Block(c) for _ in range(c.num_blocks))
        self.final_layer = FinalLayer(d, p * p * pt * c.out_channels, c.adaln_lora_dim)

    def forward(self, x, timesteps, crossattn_emb, condition_mask, padding_mask, fps=None):
        """timesteps [B, T] (or [B, 1] shared by all frames), crossattn_emb [B, L, crossattn_emb_channels]."""
        c = self.config
        x = torch.cat([x, condition_mask.type_as(x)], dim=1)
        pad = F.interpolate(padding_mask, size=x.shape[-2:], mode="nearest")  # torchvision NEAREST on tensors
        x = torch.cat([x, pad.unsqueeze(1).repeat(1, 1, x.shape[2], 1, 1)], dim=1)
        b, ch, t, h, w = x.shape
        p, pt = c.patch_spatial, c.patch_temporal
        x = x.view(b, ch, t // pt, pt, h // p, p, w // p, p).permute(0, 2, 4, 6, 1, 3, 5, 7)
        x = self.x_embedder.proj[1](x.reshape(b, t // pt, h // p, w // p, -1))
        rope = rope_angles(c, t // pt, h // p, w // p, fps, x.device)

        t_emb = timestep_embedding(timesteps * c.timestep_scale, c.model_channels)
        lora = self.t_embedder(t_emb)
        emb = rms_norm(t_emb, self.t_embedding_norm.weight)

        def run(module, *args):
            if c.gradient_checkpointing and torch.is_grad_enabled():
                return checkpoint(
                    module, *args, use_reentrant=False, context_fn=_predict2_2b_720, preserve_rng_state=False
                )
            return module(*args)

        for block in self.blocks:
            x = run(block, x, emb, crossattn_emb, rope, lora)
        x = run(self.final_layer, x, emb, lora)
        x = x.view(b, t // pt, h // p, w // p, p, p, pt, -1).permute(0, 7, 1, 6, 2, 4, 3, 5)
        return x.reshape(b, -1, t, h, w)

    def forward_diffusers(self, x, timesteps, crossattn_emb, condition_mask, padding_mask, layers=False):
        """diffusers' `CosmosTransformer3DModel` through the last block, as StarVLA's feature hooks read it (`norm_out`
        and `proj_out` compute nothing the features see): x [B, C, T, H, W], timesteps [B] (zeros), the padding mask
        [1, 1, H, W] -> [B, T*H/p*W/p, model_channels], every block's with `layers` (CosmoPredict2PI). Run it under
        the reference's bf16 autocast."""
        c = self.config
        x = torch.cat([x, condition_mask], dim=1)
        pad = F.interpolate(padding_mask, size=x.shape[-2:], mode="nearest")  # torchvision NEAREST on tensors
        x = torch.cat([x, pad[:, :, None].repeat(x.shape[0], 1, x.shape[2], 1, 1)], dim=1)
        b, ch, t, h, w = x.shape
        p, pt = c.patch_spatial, c.patch_temporal
        rope = rope_cos_sin(c, t // pt, h // p, w // p, x.device)
        x = x.view(b, ch, t // pt, pt, h // p, p, w // p, p).permute(0, 2, 4, 6, 1, 3, 5, 7)
        x = self.x_embedder.proj[1](x.reshape(b, t // pt, h // p, w // p, -1)).flatten(1, 3)
        sinusoid = timestep_embedding(timesteps.float(), c.model_channels).type_as(x)  # [B, D], cast before the MLP
        lora = self.t_embedder(sinusoid)  # (Identity, then the MLP)
        emb = rms_norm_diffusers(sinusoid, self.t_embedding_norm.weight)
        outputs = []
        for block in self.blocks:
            assert isinstance(block, Block)
            x = block.forward_diffusers(x, emb, lora, crossattn_emb, rope)
            outputs.append(x)
        return tuple(outputs) if layers else x
