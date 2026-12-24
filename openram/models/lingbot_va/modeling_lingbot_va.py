# Ported from LingBot-VA (github.com/Robbyant/lingbot-va @7c6ffa9, Apache-2.0): wan_va/modules/model.py (the
# transformer, its KV cache and FlexAttention masks), wan_va/wan_va_server.py (inference), wan_va/train.py (loss),
# wan_va/utils/{scheduler.py, utils.py}. The diffusers building blocks it uses (diffusers 0.36.0, Apache-2.0:
# Timesteps, TimestepEmbedding, PixArtAlphaTextProjection, FeedForward, FP32LayerNorm) are re-expressed here.
"""LingBot-VA: one Wan2.2-5B DiT shared by video and action tokens, run autoregressively chunk by chunk.

Per chunk: denoise the chunk's video latents (text CFG), then its actions, both attending to a KV cache of the past
chunks; a final t = 0 pass of each writes the chunk's predicted K/V to the cache. After the actions are executed, the
predicted K/V are dropped and the observed frames (VAE-encoded) and the executed actions are written instead.
Training: teacher forcing on [noisy video, clean video, noisy actions, clean actions] with a block-causal mask.
"""

from __future__ import annotations

import dataclasses
import math
from functools import partial
from typing import Any, ClassVar

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch._inductor import config as inductor_config
from torch.utils.checkpoint import checkpoint

from openram.modeling_utils import PreTrainedPolicy
from openram.models.backbone.wan.text_encoder import WanTextEncoder
from openram.models.backbone.wan.vae import LATENT_MEAN, LATENT_STD, WanVAE, _num_causal_convs, _patchify
from openram.models.lingbot_va.configuration_lingbot_va import LingBotVAConfig, LingBotVATransformerConfig
from openram.outputs import ActionOutput, PolicyCapabilities, PolicyOutput


# ---- flow matching (wan_va/utils/scheduler.py FlowMatchScheduler with sigma_min = 0, extra_one_step) ----------------
class FlowMatchScheduler:
    """Shifted linear sigmas; timestep = 1000 sigma; Euler steps. The arithmetic is the reference's, op for op."""

    def __init__(self, shift: float, num_train_timesteps: int = 1000):
        self.shift, self.num_train_timesteps = shift, num_train_timesteps
        self.set_timesteps(num_train_timesteps, training=True)

    def set_timesteps(self, num_inference_steps: int, training: bool = False) -> None:
        sigmas = torch.linspace(1.0, 0.0, num_inference_steps + 1, device="cpu")[:-1]
        self.sigmas = self.shift * sigmas / (1 + (self.shift - 1) * sigmas)
        self.timesteps = self.sigmas * self.num_train_timesteps
        if training:  # bsmntw: a Gaussian bump over the timesteps, min 0, mean 1
            y = torch.exp(-2 * ((self.timesteps - num_inference_steps / 2) / num_inference_steps) ** 2)
            y_shifted = y - y.min()
            self.linear_timesteps_weights = y_shifted * (num_inference_steps / y_shifted.sum())

    def step(self, model_output: torch.Tensor, timestep: torch.Tensor, sample: torch.Tensor) -> torch.Tensor:
        timestep_id = torch.argmin((self.timesteps - timestep.cpu()).abs())
        sigma = self.sigmas[timestep_id]
        sigma_ = 0 if timestep_id + 1 >= len(self.timesteps) else self.sigmas[timestep_id + 1]
        return sample + model_output * (sigma_ - sigma)

    def add_noise(self, x: torch.Tensor, noise: torch.Tensor, timestep: torch.Tensor, t_dim: int = 2) -> torch.Tensor:
        """`timestep` [F]: one per index of dim `t_dim`."""
        timestep_id = torch.argmin((self.timesteps[:, None] - timestep.cpu()[None]).abs(), dim=0)
        shape = [1] * noise.ndim
        shape[t_dim] = timestep_id.shape[0]
        sigma = self.sigmas[timestep_id].to(x).view(shape)
        return (1 - sigma) * x + sigma * noise

    def training_weight(self, timestep: torch.Tensor) -> torch.Tensor:
        timestep_id = torch.argmin((self.timesteps[:, None].to(timestep.device) - timestep[None]).abs(), dim=0)
        return self.linear_timesteps_weights.to(timestep.device)[timestep_id]


def mesh_id(f: int, h: int, w: int, f_shift: int = 0, action: bool = False) -> torch.Tensor:
    """RoPE positions (time, height, width) [3, f*h*w] of a block of latent patches (int64), or of actions (float32):
    action k of n in latent frame t sits at time t + (k + 1) / (n + 1), height = width = -1 (`get_mesh_id`)."""
    ff, hh, ww = torch.meshgrid(torch.arange(f_shift, f + f_shift), torch.arange(h), torch.arange(w), indexing="ij")
    if action:
        ff = ff + (torch.ones([h]).cumsum(0) / (h + 1)).view(1, -1, 1)
        hh, ww = torch.ones_like(hh) * -1, torch.ones_like(ww) * -1
    return torch.cat([ff[None], hh[None], ww[None]]).flatten(1)


# ---- transformer (wan_va/modules/model.py WanTransformer3DModel; parameter names as in the release) -----------------
def timestep_sinusoid(t: torch.Tensor, dim: int) -> torch.Tensor:
    """diffusers' `Timesteps(dim, flip_sin_to_cos=True, downscale_freq_shift=0)`: [N] -> [N, dim] float32 (cos, sin)."""
    half = dim // 2
    exponent = -math.log(10000) * torch.arange(start=0, end=half, dtype=torch.float32, device=t.device) / half
    emb = t[:, None].float() * torch.exp(exponent)[None, :]
    emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)
    return torch.cat([emb[:, half:], emb[:, :half]], dim=-1)


def fp32_layer_norm(x: torch.Tensor, weight: torch.Tensor | None, bias: torch.Tensor | None, eps: float):
    """diffusers' FP32LayerNorm on a float32 input."""
    w = None if weight is None else weight.float()
    b = None if bias is None else bias.float()
    return F.layer_norm(x.float(), (x.shape[-1],), w, b, eps)


class MLP2(nn.Module):
    """linear_1 -> activation -> linear_2 (diffusers' TimestepEmbedding / PixArtAlphaTextProjection)."""

    def __init__(self, in_dim: int, dim: int, act: nn.Module):
        super().__init__()
        self.linear_1, self.act, self.linear_2 = nn.Linear(in_dim, dim), act, nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear_2(self.act(self.linear_1(x)))


class ConditionEmbedder(nn.Module):
    """Timestep (and text) embeddings: `WanTimeTextImageEmbedding`."""

    def __init__(self, c: LingBotVATransformerConfig):
        super().__init__()
        self.freq_dim = c.freq_dim
        self.time_embedder = MLP2(c.freq_dim, c.hidden_dim, nn.SiLU())
        self.time_proj = nn.Linear(c.hidden_dim, 6 * c.hidden_dim)
        self.text_embedder = MLP2(c.text_dim, c.hidden_dim, nn.GELU(approximate="tanh"))

    def forward(self, timestep: torch.Tensor, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        """timestep [B, L] float32 -> temb [B, L, D], adaLN projection [B, L, 6, D]."""
        b, n = timestep.shape
        t = timestep_sinusoid(timestep.reshape(-1), self.freq_dim)
        temb = self.time_embedder(t.to(self.time_embedder.linear_1.weight.dtype)).to(dtype)
        proj = self.time_proj(F.silu(temb))
        return temb.reshape(b, n, -1), proj.reshape(b, n, 6, -1)


def rope_frequencies(head_dim: int) -> list[torch.Tensor]:
    """float64 inverse frequencies of the time / height / width parts of the head dim (44 / 42 / 42 for 128)."""
    dims = (head_dim - 2 * (head_dim // 3), head_dim // 3, head_dim // 3)
    return [1.0 / (10000.0 ** (torch.arange(0, d, 2, device="cpu")[: d // 2].double() / d)) for d in dims]


def rope(grid: torch.Tensor, bases: list[torch.Tensor]) -> torch.Tensor:
    """Positions [B, 3, L] -> complex64 rotations [B, L, 1, head_dim / 2] (angles in float64, rounded to float32)."""
    freqs = torch.cat([grid[:, i, :].unsqueeze(-1) * b.to(grid.device) for i, b in enumerate(bases)], dim=-1).float()
    return torch.polar(torch.ones_like(freqs), freqs)[:, :, None]


def apply_rope(x: torch.Tensor, freqs: torch.Tensor) -> torch.Tensor:
    """[B, L, H, D] rotated in complex128 (float64 pairs x complex64 rotations), rounded back."""
    out = torch.view_as_complex(x.to(torch.float64).reshape(x.shape[0], x.shape[1], x.shape[2], -1, 2))
    return torch.view_as_real(out * freqs).flatten(3).to(x.dtype)


def sdpa(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """[B, L, H, D] in and out (`custom_sdpa`)."""
    return F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)).transpose(1, 2)


# Copied from LingBot-VA wan_va/modules/model.py (WanAttention's cache methods), as one object per layer.
class LayerKVCache:
    """A fixed pool of K/V slots. Every write takes free slots in index order (evicting the oldest writes when full)
    and gets a new id; attention reads the valid slots in slot order. `is_pred` marks predicted (imagined) entries."""

    def __init__(self, size: int, batch: int, heads: int, head_dim: int, device, dtype):
        self.k = torch.empty([batch, size, heads, head_dim], device=device, dtype=dtype)
        self.v = torch.empty([batch, size, heads, head_dim], device=device, dtype=dtype)
        self.id = torch.full((size,), -1, device=device)
        self.mask = torch.zeros((size,), dtype=torch.bool, device=device)
        self.is_pred = torch.zeros((size,), dtype=torch.bool, device=device)

    def _allocate(self, n: int) -> torch.Tensor:
        free = (~self.mask).nonzero(as_tuple=False).squeeze(-1)
        if free.numel() < n:
            used = self.mask.nonzero(as_tuple=False).squeeze(-1)
            order = torch.argsort(self.id[used])
            to_free = used[order[: n - free.numel()]]
            self.mask[to_free] = False
            self.id[to_free] = -1
            free = (~self.mask).nonzero(as_tuple=False).squeeze(-1)
        assert free.numel() >= n
        return free[:n]

    def write(
        self, k: torch.Tensor, v: torch.Tensor, is_pred: bool
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Store k / v [B, n, H, D] -> (slots, all valid keys, all valid values)."""
        slots = self._allocate(k.shape[1])
        new_id = self.id[self.mask].max() + 1 if self.mask.any() else torch.tensor(0, device=self.id.device)
        self.k[:, slots], self.v[:, slots] = k, v
        self.mask[slots], self.id[slots], self.is_pred[slots] = True, new_id, is_pred
        valid = self.mask.nonzero(as_tuple=False).squeeze(-1)
        return slots, self.k[:, valid], self.v[:, valid]

    def clear_pred(self) -> None:
        self.mask[self.is_pred] = False


class Attention(nn.Module):
    """`WanAttention`: q / k / v / out projections, q / k RMS norms across heads."""

    def __init__(self, dim: int, heads: int, eps: float):
        super().__init__()
        self.heads = heads
        self.to_q, self.to_k, self.to_v = (nn.Linear(dim, dim) for _ in range(3))
        self.to_out = nn.ModuleList([nn.Linear(dim, dim)])
        self.norm_q, self.norm_k = nn.RMSNorm(dim, eps=eps), nn.RMSNorm(dim, eps=eps)

    def forward(self, q, k, v, freqs=None, cache: LayerKVCache | None = None, update_cache: int = 0, attn=sdpa):
        """`cache` (self-attention at inference): the new K/V are written to it and attention runs over all its valid
        entries; `update_cache` 0 frees them again, 1 keeps them as predicted, 2 as observed. q / k / v are separate
        inputs (the same tensor in self-attention), as the reference: as an FSDP unit's inputs, their gradients are
        summed in argument order (bf16: the order decides the rounding)."""
        q, k, v = self.to_q(q), self.to_k(k), self.to_v(v)
        q = self.norm_q(q).unflatten(2, (self.heads, -1))
        k = self.norm_k(k).unflatten(2, (self.heads, -1))
        v = v.unflatten(2, (self.heads, -1))
        if freqs is not None:
            q, k = apply_rope(q, freqs), apply_rope(k, freqs)
        slots = None
        if cache is not None:
            slots, k, v = cache.write(k, v, is_pred=update_cache == 1)
        out = attn(q, k, v)
        if cache is not None and update_cache == 0:
            cache.mask[slots] = False
        return self.to_out[0](out.flatten(2, 3).type_as(q))


class GELUProj(nn.Module):
    def __init__(self, dim: int, inner: int):
        super().__init__()
        self.proj = nn.Linear(dim, inner)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.gelu(self.proj(x), approximate="tanh")


class FeedForward(nn.Module):
    def __init__(self, dim: int, inner: int):
        super().__init__()
        self.net = nn.ModuleList([GELUProj(dim, inner), nn.Identity(), nn.Linear(inner, dim)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net[2](self.net[0](x))


class Block(nn.Module):
    """`WanTransformerBlock`: adaLN self-attention, cross-attention to the text (affine pre-norm), adaLN FFN."""

    def __init__(self, c: LingBotVATransformerConfig):
        super().__init__()
        self.eps = c.eps
        self.attn1 = Attention(c.hidden_dim, c.num_heads, c.eps)
        self.attn2 = Attention(c.hidden_dim, c.num_heads, c.eps)
        self.norm2 = nn.LayerNorm(c.hidden_dim, eps=c.eps)
        self.ffn = FeedForward(c.hidden_dim, c.ffn_dim)
        self.scale_shift_table = nn.Parameter(torch.randn(1, 6, c.hidden_dim) / c.hidden_dim**0.5)

    def forward(self, x, text, t_proj, freqs, cache=None, update_cache=0, self_attn=sdpa, cross_attn=sdpa):
        mods = (self.scale_shift_table[None] + t_proj.float()).permute(0, 2, 1, 3).chunk(6, dim=1)
        shift_msa, scale_msa, gate_msa, c_shift, c_scale, c_gate = (m.squeeze(1) for m in mods)
        h = (fp32_layer_norm(x, None, None, self.eps) * (1.0 + scale_msa) + shift_msa).type_as(x)
        x = (x.float() + self.attn1(h, h, h, freqs, cache, update_cache, self_attn) * gate_msa).type_as(x)
        h = fp32_layer_norm(x, self.norm2.weight, self.norm2.bias, self.eps).type_as(x)
        x = x + self.attn2(h, text, text, attn=cross_attn)
        h = (fp32_layer_norm(x, None, None, self.eps) * (1.0 + c_scale) + c_shift).type_as(x)
        return (x.float() + self.ffn(h).float() * c_gate).type_as(x)


class LingBotVATransformer(nn.Module):
    """The release's `WanTransformer3DModel`: Wan2.2-5B blocks with a linear patch embedding, plus an action embedder,
    an action time embedder and an action head; video and action tokens share every block."""

    def __init__(self, c: LingBotVATransformerConfig):
        super().__init__()
        self.config = c
        d = c.hidden_dim
        self.patch_embedding_mlp = nn.Linear(c.in_channels * math.prod(c.patch_size), d)
        self.action_embedder = nn.Linear(c.action_dim, d)
        self.condition_embedder = ConditionEmbedder(c)
        self.condition_embedder_action = ConditionEmbedder(c)  # (its text embedder is unused)
        self.blocks = nn.ModuleList(Block(c) for _ in range(c.num_layers))
        self.proj_out = nn.Linear(d, c.in_channels * math.prod(c.patch_size))
        self.action_proj_out = nn.Linear(d, c.action_dim)
        self.scale_shift_table = nn.Parameter(torch.randn(1, 2, d) / d**0.5)
        self.rope_bases = rope_frequencies(c.head_dim)

    def embed(self, x: torch.Tensor, action: bool) -> torch.Tensor:
        """Video latents [B, C, F, H, W] -> patch tokens [B, F*H/2*W/2, D]; actions [B, A, F, N, 1] -> [B, F*N, D]."""
        if action:
            return self.action_embedder(x.flatten(2).transpose(1, 2))  # a strided view, as einops' (the GEMM differs)
        b, ch, f, h, w = x.shape
        pf, ph, pw = self.config.patch_size
        x = x.view(b, ch, f // pf, pf, h // ph, ph, w // pw, pw).permute(0, 2, 4, 6, 1, 3, 5, 7)
        return self.patch_embedding_mlp(x.reshape(b, (f // pf) * (h // ph) * (w // pw), -1))

    def time_embed(self, timesteps: torch.Tensor, tokens_per_frame: int, action: bool, dtype: torch.dtype):
        """Per-frame timesteps [B, F] -> per-token temb [B, L, D] and adaLN projection [B, L, 6, D]."""
        embedder = self.condition_embedder_action if action else self.condition_embedder
        return embedder(torch.repeat_interleave(timesteps, tokens_per_frame, dim=1), dtype=dtype)

    def head(self, x: torch.Tensor, temb: torch.Tensor) -> torch.Tensor:
        shift, scale = (self.scale_shift_table[None] + temb[:, :, None]).permute(0, 2, 1, 3).chunk(2, dim=1)
        return (fp32_layer_norm(x, None, None, self.config.eps) * (1.0 + scale.squeeze(1)) + shift.squeeze(1)).type_as(
            x
        )

    def forward(self, x, timesteps, grid, text, action: bool, caches=None, update_cache: int = 0) -> torch.Tensor:
        """Inference on one block of video latents [B, C, F, H, W] or actions [B, A, F, N, 1] at per-frame
        `timesteps` [B, F], RoPE positions `grid` [B, 3, L], text embeddings [B, L_text, text_dim]; `caches` (one
        `LayerKVCache` per block) hold the past. -> video velocity [B, L * 4, C] (patch-major) or actions [B, L, A]."""
        h = self.embed(x, action)
        text = self.condition_embedder.text_embedder(text)
        freqs = rope(grid, self.rope_bases)
        tokens_per_frame = x.shape[-2] * x.shape[-1] // (1 if action else math.prod(self.config.patch_size[1:]))
        temb, t_proj = self.time_embed(timesteps, tokens_per_frame, action, h.dtype)
        for i, block in enumerate(self.blocks):
            h = block(h, text, t_proj, freqs, None if caches is None else caches[i], update_cache)
        h = self.head(h, temb)
        if action:
            return self.action_proj_out(h)
        h = self.proj_out(h)
        return h.reshape(h.shape[0], -1, self.config.in_channels)  # 'b l (n c) -> b (l n) c'

    def unpatchify(self, x: torch.Tensor, f: int, h: int, w: int) -> torch.Tensor:
        """Velocity [B, L * 4, C] (patch-major per token) -> [B, C, F, H, W] (`data_seq_to_patch`)."""
        pf, ph, pw = self.config.patch_size
        x = x.reshape(x.shape[0], f // pf, h // ph, w // pw, pf, ph, pw, -1).permute(0, 7, 1, 4, 2, 5, 3, 6)
        return x.flatten(6, 7).flatten(4, 5).flatten(2, 3)

    # ---- training: one packed sequence over the batch, FlexAttention (`forward_train`) ------------------------------
    def forward_train(self, video: dict[str, torch.Tensor], actions: dict[str, torch.Tensor], text, chunk_size: int,
                      window_size: int) -> tuple[torch.Tensor, torch.Tensor]:  # fmt: skip
        """`video` / `actions`: noisy, clean (the clean copies, possibly noised), timesteps / cond_timesteps [B, F] and
        grid [B, 3, L] (`_add_noise`); text [B, 512, text_dim]. -> video velocity [B, L * 4, C], actions [B, L_a, A]."""
        b, dtype = (
            video["noisy"].shape[0],
            self.patch_embedding_mlp.weight.dtype,
        )  # (bf16 in training, as the reference)
        nv, cv, na, ca = (
            self.embed(d[k].to(dtype), d is actions).flatten(0, 1)[None]
            for d, k in ((video, "noisy"), (video, "clean"), (actions, "noisy"), (actions, "clean"))
        )
        text = self.condition_embedder.text_embedder(text).flatten(0, 1)[None]
        h = torch.cat([nv, cv, na, ca], dim=1)
        vg, ag = (d["grid"].permute(1, 0, 2).flatten(1)[None] for d in (video, actions))
        freqs = rope(torch.cat([vg] * 2 + [ag] * 2, dim=2), self.rope_bases)
        tpf = video["noisy"].shape[-2] * video["noisy"].shape[-1] // math.prod(self.config.patch_size[1:])
        temb_v, proj_v = self.time_embed(
            torch.cat([video["timesteps"].flatten(0, 1), video["cond_timesteps"].flatten(0, 1)])[None], tpf, False,
            h.dtype,
        )  # fmt: skip
        temb_a, proj_a = self.time_embed(
            torch.cat([actions["timesteps"].flatten(0, 1), actions["cond_timesteps"].flatten(0, 1)])[None],
            actions["noisy"].shape[-2] * actions["noisy"].shape[-1], True, h.dtype,
        )  # fmt: skip
        temb, t_proj = torch.cat([temb_v, temb_a], dim=1), torch.cat([proj_v, proj_a], dim=1)
        pad = (128 - h.shape[1] % 128) % 128
        h, freqs = F.pad(h, (0, 0, 0, pad)), F.pad(freqs, (0, 0, 0, 0, 0, pad))
        temb, t_proj = F.pad(temb, (0, 0, 0, pad)), F.pad(t_proj, (0, 0, 0, 0, 0, pad))
        self_mask, cross_mask = flex_masks(
            video["noisy"].shape, actions["noisy"].shape, pad, chunk_size, window_size, self.config.patch_size,
            text.shape[1] // b, device=h.device,
        )  # fmt: skip
        attn = {
            "self_attn": partial(flex_attn, block_mask=self_mask),
            "cross_attn": partial(flex_attn, block_mask=cross_mask),
        }
        for block in self.blocks:
            if torch.is_grad_enabled() and self.gradient_checkpointing:
                h = checkpoint(partial(block, **attn), h, text, t_proj, freqs, use_reentrant=False)
            else:
                h = block(h, text, t_proj, freqs, **attn)
        h = self.head(h, temb)
        hv, _, ha, _, _ = torch.split(h, [nv.shape[1], cv.shape[1], na.shape[1], ca.shape[1], pad], dim=1)
        hv = self.proj_out(hv)
        return hv.reshape(b, -1, self.config.in_channels), self.action_proj_out(ha).reshape(
            b, -1, self.config.action_dim
        )

    gradient_checkpointing: bool = False


_FLEX: dict[str, Any] = {}


def flex_attn(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, *, block_mask) -> torch.Tensor:
    """`FlexAttnFunc`: [1, S, H, D] (bf16) -> [1, S, H, D], the reference's compiled kernel and tile sizes."""
    if "attn" not in _FLEX:
        from torch.nn.attention.flex_attention import flex_attention

        _FLEX["attn"] = torch.compile(flex_attention, dynamic=True)
    q, k, v = (t[0].permute(1, 0, 2)[None] for t in (q, k, v))
    opts: Any = {"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_M1": 32, "BLOCK_N1": 64, "BLOCK_M2": 64, "BLOCK_N2": 32}
    return _FLEX["attn"](q, k, v, block_mask=block_mask, kernel_options=opts).permute(0, 2, 1, 3)


# Ported from LingBot-VA wan_va/modules/model.py (FlexAttnFunc.init_mask, _get_mask_mod, _get_cross_mask_mod).
def mask_mods(latent_shape, action_shape, pad: int, chunk_size: int, window_size: int, patch_size, text_len, device):
    """Mask functions over the packed [noisy video | clean video | noisy actions | clean actions | padding] sequence.
    Chunk c of video has frame id 2c, of actions 2c + 1; clean tokens see clean ones of the same or earlier ids, noisy
    tokens see clean ones of earlier ids and noisy ones of the same id; all within one sample and |id difference| <=
    `window_size`. Cross-attention: each sample's tokens see its own `text_len` text tokens.
    -> (self mask_mod, cross mask_mod, sequence length, text length)."""
    from torch.nn.attention.flex_attention import and_masks, or_masks

    b, _, lf, lh, lw = latent_shape
    _, _, af, ah, aw = action_shape
    pf, ph, pw = patch_size
    v_seq = torch.arange(b)[:, None, None, None].expand(-1, lf // pf, lh // ph, lw // pw).flatten()
    a_seq = torch.arange(b)[:, None, None, None].expand(-1, af, ah, aw).flatten()
    v_frame = torch.arange(lf)[None, :, None, None].expand(b, -1, lh // ph, lw // pw)[None].flatten()
    a_frame = torch.arange(af)[None, :, None, None].expand(b, -1, ah, aw)[None].flatten()
    seq = torch.cat([v_seq] * 2 + [a_seq] * 2)
    frame = torch.cat([v_frame // chunk_size * 2] * 2 + [a_frame // chunk_size * 2 + 1] * 2)
    noise = torch.cat([torch.zeros_like(v_frame), torch.ones_like(v_frame), torch.zeros_like(a_frame),
                       torch.ones_like(a_frame)])  # fmt: skip
    seq, frame, noise = (F.pad(t, (0, pad), value=-1).long().to(device) for t in (seq, frame, noise))
    text_seq = torch.arange(b)[:, None].expand(-1, text_len).flatten().long().to(device)

    def same_seq(b, h, q, kv):
        return (seq[q] == seq[kv]) & (seq[q] >= 0) & (seq[kv] >= 0)

    def clean2clean(b, h, q, kv):
        return (noise[q] == 1) & (noise[kv] == 1) & (frame[kv] <= frame[q])

    def noise2clean(b, h, q, kv):
        return (noise[q] == 0) & (noise[kv] == 1) & (frame[kv] < frame[q])

    def noise2noise(b, h, q, kv):
        return (noise[q] == 0) & (noise[kv] == 0) & (frame[kv] == frame[q])

    def window(b, h, q, kv):
        return (frame[q] - frame[kv]).abs() <= window_size

    def cross(b, h, q, kv):
        return (seq[q] == text_seq[kv]) & (seq[q] >= 0) & (text_seq[kv] >= 0)

    self_mod = and_masks(and_masks(or_masks(clean2clean, noise2clean, noise2noise), same_seq), window)
    return self_mod, cross, len(seq), len(text_seq)


@torch.no_grad()
def flex_masks(*args, device) -> tuple[Any, Any]:
    """`mask_mods` as FlexAttention block masks (the reference's compiled `create_block_mask`, default 128 blocks)."""
    from torch.nn.attention.flex_attention import create_block_mask

    if "mask" not in _FLEX:
        _FLEX["mask"] = torch.compile(create_block_mask)
    inductor_config.realize_opcount_threshold = 100
    self_mod, cross_mod, n, n_text = mask_mods(*args, device=device)
    return (_FLEX["mask"](self_mod, 1, 1, n, n, device=device, _compile=True),
            _FLEX["mask"](cross_mod, 1, 1, n, n_text, device=device, _compile=True))  # fmt: skip


# ---- policy -----------------------------------------------------------------------------------------------------------
@dataclasses.dataclass
class EpisodeState:
    """What the policy carries between the calls of one episode."""

    caches: list[LayerKVCache]
    vae_cache: list  # the streaming VAE encoder's causal-conv cache
    prompt: torch.Tensor  # [1 or 2, text_len, text_dim]: the prompt (and with CFG the empty prompt) embeddings
    frame_st_id: int = 0  # latent frames written to the cache so far
    init_latent: torch.Tensor | None = None  # the first observation's latent frame
    actions: np.ndarray | None = None  # the last chunk's actions [n_used, F, N] (env units), written with its frames


class LingBotVAPolicy(PreTrainedPolicy):
    """`LingBotVATransformer` with its frozen Wan2.2 VAE and UMT5 text encoder.

    Inference is stateful (`EpisodeState`). Each call gets the frames observed since the previous call (the episode's
    first frame on the first call) and returns the next chunk of actions. Model inputs (`LingBotVAProcessor`): `frames`
    [B=1, n_cameras, 3, T, H, W] in [-1, 1] float32, `text_ids` / `text_mask` and `null_text_ids` / `null_text_mask`
    [1, text_len]."""

    config_class = LingBotVAConfig
    config: LingBotVAConfig
    default_capabilities: ClassVar[PolicyCapabilities] = PolicyCapabilities(stateful=True, supports_language=True)
    _fsdp_modules = ("Attention", "FeedForward", "Block")  # the reference's units: attn1 / attn2 / ffn, each block

    def __init__(self, config: LingBotVAConfig):
        super().__init__(config)
        self.transformer = LingBotVATransformer(config.transformer)
        self.transformer.gradient_checkpointing = config.gradient_checkpointing
        self.vae = WanVAE(config.vae_dim, config.vae_dec_dim)
        self.text_encoder = WanTextEncoder(config.text_encoder)
        self.video_scheduler = FlowMatchScheduler(config.snr_shift, config.num_train_timesteps)
        self.action_scheduler = FlowMatchScheduler(config.action_snr_shift, config.num_train_timesteps)
        self.post_init()

    def frozen_modules(self) -> list[str]:
        return ["vae", "text_encoder"]

    @property
    def use_cfg(self) -> bool:
        return self.config.guidance_scale > 1 or self.config.action_guidance_scale > 1

    def _dtype(self) -> torch.dtype:
        return self.transformer.patch_embedding_mlp.weight.dtype

    # ---- encoders -----------------------------------------------------------------------------------------------------
    @torch.no_grad()
    def encode_text(self, ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """T5 embeddings in the model dtype, padded positions zeroed (`_get_t5_prompt_embeds`)."""
        out = self.text_encoder(ids, mask).to(self._dtype())
        return torch.where(mask.bool()[..., None], out, 0)

    @torch.no_grad()
    def encode_frames(self, frames: torch.Tensor, vae_cache: list) -> torch.Tensor:
        """Streaming VAE encode (`WanVAEStreamingWrapper.encode_chunk`) of frames [n_cameras, 3, T, H, W] (cameras as
        the batch, the cache carried over between calls) -> normalized latents [1, C, T', h, n_cameras * w]."""
        x = frames.to(self._dtype())
        mu = self.vae.conv1(self.vae.encoder(_patchify(x), vae_cache, [0])).chunk(2, dim=1)[0]
        mean = torch.tensor(LATENT_MEAN).view(1, -1, 1, 1, 1).to(mu.device)
        inv_std = (1.0 / torch.tensor(LATENT_STD)).view(1, -1, 1, 1, 1).to(mu.device)
        mu = ((mu.float() - mean) * inv_std).to(mu)
        return torch.cat(mu.split(1, dim=0), dim=-1)

    # ---- action normalization (the server's `preprocess_action` / `postprocess_action`) ---------------------------------
    def _quantiles(self) -> tuple[torch.Tensor, torch.Tensor]:
        """q01 / q99 over the 30 channels [A, 1, 1] (0 on unused channels)."""
        c = self.config
        q01, q99 = torch.zeros(c.transformer.action_dim), torch.zeros(c.transformer.action_dim)
        q01[list(c.used_action_channels)] = torch.tensor(c.action_q01)
        q99[list(c.used_action_channels)] = torch.tensor(c.action_q99)
        return q01.reshape(-1, 1, 1), q99.reshape(-1, 1, 1)

    def normalize_actions(self, actions: np.ndarray) -> torch.Tensor:
        """Env actions of the used channels [n_used, F, N] -> [1, A, F, N, 1] float32 in the 30-channel layout (unused
        channels -> -1, as the reference; the model zeroes them)."""
        c = self.config
        inverse = [len(c.used_action_channels)] * c.transformer.action_dim
        for i, j in enumerate(c.used_action_channels):
            inverse[j] = i
        x = F.pad(torch.from_numpy(actions), [0, 0, 0, 0, 0, 1], mode="constant", value=0)[inverse]
        q01, q99 = self._quantiles()
        return ((x - q01) / (q99 - q01 + 1e-6) * 2.0 - 1.0).unsqueeze(0).unsqueeze(-1)

    def denormalize_actions(self, actions: torch.Tensor) -> np.ndarray:
        """[1, A, F, N, 1] -> env actions of the used channels [n_used, F, N] float32."""
        q01, q99 = self._quantiles()
        a = (actions.cpu()[0, ..., 0] + 1) / 2 * (q99 - q01 + 1e-6) + q01
        return a.detach().cpu().numpy()[list(self.config.used_action_channels)]

    # ---- inference ------------------------------------------------------------------------------------------------------
    def _action_mask(self) -> torch.Tensor:
        mask = torch.zeros([self.config.transformer.action_dim]).bool()
        mask[list(self.config.used_action_channels)] = True
        return mask

    def new_state(self, inputs: dict[str, torch.Tensor]) -> EpisodeState:
        """Empty caches and the prompt embeddings (`_reset`)."""
        c, tc = self.config, self.config.transformer
        dev, dtype = inputs["text_ids"].device, self._dtype()
        h, w = c.image_size[0] // 16, c.image_size[1] // 16 * len(c.cameras)
        tokens = (c.frame_chunk_size * h * w) // math.prod(tc.patch_size) + c.frame_chunk_size * c.action_per_frame
        size = (c.attn_window // 2) * tokens
        caches = [
            LayerKVCache(size, 2 if self.use_cfg else 1, tc.num_heads, tc.head_dim, dev, dtype)
            for _ in range(tc.num_layers)
        ]
        prompt = self.encode_text(inputs["text_ids"], inputs["text_mask"])
        if self.use_cfg:  # the empty prompt, as the reference: only when the video guidance is on
            null = self.encode_text(inputs["null_text_ids"], inputs["null_text_mask"])
            prompt = torch.cat([prompt, null]) if c.guidance_scale > 1 else prompt
        return EpisodeState(caches=caches, vae_cache=[None] * _num_causal_convs(self.vae.encoder), prompt=prompt)

    def _cfg_inputs(self, state: EpisodeState, x: torch.Tensor, t: torch.Tensor, grid: torch.Tensor):
        if self.use_cfg:
            return x.repeat(2, 1, 1, 1, 1), t[None].repeat(2, 1), grid[None].repeat(2, 1, 1), state.prompt
        return x, t[None], grid[None], state.prompt

    @torch.no_grad()
    def write_observation(self, state: EpisodeState, frames: torch.Tensor) -> None:
        """Replace the last chunk's predicted K/V by the observed `frames` [n_cameras, 3, T, H, W] and the executed
        actions (`_compute_kv_cache`)."""
        for cache in state.caches:
            cache.clear_pred()
        latents = self.encode_frames(frames, state.vae_cache)
        if state.frame_st_id == 0:
            assert state.init_latent is not None
            latents = torch.cat([state.init_latent, latents], dim=2)
        assert state.actions is not None
        actions = self.normalize_actions(state.actions).to(latents)
        p = self.config.transformer.patch_size
        f, h, w = latents.shape[2:]
        t = torch.zeros([f], dtype=torch.float32, device=latents.device)
        grid = mesh_id(f // p[0], h // p[1], w // p[2], state.frame_st_id).to(latents.device)
        self.transformer(*self._cfg_inputs(state, latents, t, grid), action=False, caches=state.caches, update_cache=2)
        actions[:, ~self._action_mask()] *= 0
        fa, n = actions.shape[2:4]
        t = torch.zeros([fa], dtype=torch.float32, device=latents.device)
        grid = mesh_id(fa, n, 1, state.frame_st_id, action=True).to(latents.device)
        self.transformer(*self._cfg_inputs(state, actions, t, grid), action=True, caches=state.caches, update_cache=2)
        state.frame_st_id += f

    @torch.no_grad()
    def denoise_chunk(self, state: EpisodeState, video_noise: torch.Tensor, action_noise: torch.Tensor):
        """One chunk (`_infer`): video latents [1, C, F, h, w] then actions [1, A, F, N, 1] from the given noise ->
        (latents, normalized actions). The chunk's predicted K/V stay in the cache."""
        c, p = self.config, self.config.transformer.patch_size
        latents, actions = video_noise, action_noise
        f, h, w = latents.shape[2:]
        first = state.frame_st_id == 0
        cond = state.init_latent[:, :, 0:1].to(latents.dtype) if state.init_latent is not None and first else 0
        self.video_scheduler.set_timesteps(c.num_inference_steps)
        self.action_scheduler.set_timesteps(c.action_num_inference_steps)
        timesteps = F.pad(self.video_scheduler.timesteps, (0, 1), mode="constant", value=0)
        if c.video_exec_step != -1:
            timesteps = timesteps[: c.video_exec_step]
        action_timesteps = F.pad(self.action_scheduler.timesteps, (0, 1), mode="constant", value=0)
        grid = mesh_id(f // p[0], h // p[1], w // p[2], state.frame_st_id).to(latents.device)
        for i, t in enumerate(timesteps):
            last = i == len(timesteps) - 1
            ts = torch.ones([f], dtype=torch.float32, device=latents.device) * t
            if first:
                latents[:, :, 0:1] = cond
                ts[0:1] *= 0
            pred = self.transformer(*self._cfg_inputs(state, latents, ts, grid), action=False, caches=state.caches,
                                    update_cache=1 if last else 0)  # fmt: skip
            if not last or c.video_exec_step != -1:
                pred = self.transformer.unpatchify(pred, f, h, w)
                g = c.guidance_scale
                pred = pred[1:] + g * (pred[:1] - pred[1:]) if g > 1 else pred[:1]
                latents = self.video_scheduler.step(pred, t, latents)
            if first:
                latents[:, :, 0:1] = cond
        mask = self._action_mask()
        fa, n = actions.shape[2:4]
        grid = mesh_id(fa, n, 1, state.frame_st_id, action=True).to(actions.device)
        for i, t in enumerate(action_timesteps):
            last = i == len(action_timesteps) - 1
            ts = torch.ones([fa], dtype=torch.float32, device=actions.device) * t
            if first:
                actions[:, :, 0:1] = 0
                ts[0:1] *= 0
            actions[:, ~mask] *= 0
            pred = self.transformer(*self._cfg_inputs(state, actions, ts, grid), action=True, caches=state.caches,
                                    update_cache=1 if last else 0)  # fmt: skip
            if not last:
                pred = pred.reshape(pred.shape[0], fa, n, -1).permute(0, 3, 1, 2)[
                    ..., None
                ]  # 'b (f n) c -> b c f n 1'
                g = c.action_guidance_scale
                pred = pred[1:] + g * (pred[:1] - pred[1:]) if g > 1 else pred[:1]
                actions = self.action_scheduler.step(pred, t, actions)
            if first:
                actions[:, :, 0:1] = 0
        actions[:, ~mask] *= 0
        return latents, actions

    def init_state(self, batch_size: int, *, device: Any = None, dtype: torch.dtype | None = None) -> Any:
        return None

    def reset_state(self, state: Any, done: torch.Tensor) -> Any:
        return None

    def encode_observation(self, inputs: dict[str, torch.Tensor], *, state: EpisodeState | None = None):
        """First call of an episode (`state` None): a new state, the first frame encoded. Later calls: the frames
        observed since the last call are written to the cache with the actions executed meanwhile."""
        frames = inputs["frames"][0]
        if state is None:
            state = self.new_state(inputs)
            state.init_latent = self.encode_frames(frames, state.vae_cache)
        else:
            self.write_observation(state, frames)
        return state

    @torch.no_grad()
    def sample_actions(self, obs_enc: EpisodeState, *, state=None, generator=None, trace=False, **kw) -> ActionOutput:
        """The next chunk -> `actions` [1, n, n_used] in env units, the steps to execute (the first chunk skips its
        first latent frame's actions, which stand for the initial observation). Noise: drawn on the device in the
        model dtype from the default generator (the reference's `torch.randn`); `generator` is not supported."""
        if generator is not None:
            raise ValueError("LingBot-VA draws its noise from the device's default generator (device_noise)")
        c, st = self.config, obs_enc
        dev, dtype = st.prompt.device, self._dtype()
        h, w = c.image_size[0] // 16, c.image_size[1] // 16 * len(c.cameras)
        video = torch.randn(1, c.transformer.in_channels, c.frame_chunk_size, h, w, device=dev, dtype=dtype)
        action = torch.randn(1, c.transformer.action_dim, c.frame_chunk_size, c.action_per_frame, 1, device=dev,
                             dtype=dtype)  # fmt: skip
        first = st.frame_st_id == 0
        latents, actions = self.denoise_chunk(st, video, action)
        st.actions = self.denormalize_actions(actions)  # [n_used, F, N]
        out = torch.from_numpy(st.actions).flatten(1).T  # [F * N, n_used], time-major
        out = out[c.action_per_frame :] if first else out
        return ActionOutput(actions=out[None], state=st, aux={"video": latents})

    # ---- training ---------------------------------------------------------------------------------------------------------
    def _add_noise(self, x: torch.Tensor, scheduler: FlowMatchScheduler, mask, action: bool, noisy_cond_prob: float):
        """`Trainer._add_noise`: one timestep per latent frame (shared over the batch), the noisy copy and its target,
        and the clean copy, itself noised (from timestep ids in [500, 1000)) with probability `noisy_cond_prob`. The
        random draws are the reference's, in its order (CPU: timestep ids and the coin; device: the noise)."""
        b, f = x.shape[0], x.shape[2]
        n = scheduler.num_train_timesteps
        timesteps = scheduler.timesteps[_timestep_ids(f, 0.0, 1.0, n)].to(x.device)
        noise = torch.zeros_like(x).normal_()
        noisy, target = scheduler.add_noise(x, noise, timesteps), noise - x
        p = (1, 1, 1) if action else self.config.transformer.patch_size
        grid = mesh_id(x.shape[2] // p[0], x.shape[3] // p[1], x.shape[4] // p[2], action=action).to(x.device)
        if torch.rand(1).item() < noisy_cond_prob:
            cond_timesteps = scheduler.timesteps[_timestep_ids(f, 0.5, 1.0, n)].to(x.device)
            x = scheduler.add_noise(x, torch.zeros_like(x).normal_(), cond_timesteps)
        else:
            cond_timesteps = torch.zeros_like(timesteps)
        if mask is not None:
            noisy, target, x = noisy * mask.float(), target * mask.float(), x * mask.float()
        return {"noisy": noisy, "clean": x, "target": target, "timesteps": timesteps[None].repeat(b, 1),
                "cond_timesteps": cond_timesteps[None].repeat(b, 1), "grid": grid[None].repeat(b, 1, 1)}  # fmt: skip

    def forward(self, **inputs: torch.Tensor) -> PolicyOutput:
        """Teacher-forced flow-matching loss (`Trainer._train_step` / `compute_loss`, before the division by the
        gradient-accumulation steps) on the reference's latent-dataset batch: `latents` [B, C, F, h, w] (VAE latents of
        the cameras side by side), `text_emb` [B, text_len, text_dim], `actions` / `actions_mask` [B, A, F, N, 1]
        (normalized, 30-channel layout). Chunk and window sizes are drawn per step."""
        c = self.config
        sched_v, sched_a = FlowMatchScheduler(c.snr_shift), FlowMatchScheduler(c.action_snr_shift)
        video = self._add_noise(inputs["latents"], sched_v, None, False, c.noisy_cond_prob)
        action = self._add_noise(inputs["actions"], sched_a, inputs["actions_mask"], True, 0.0)
        chunk_size, window_size = int(torch.randint(1, 5, (1,)).item()), int(torch.randint(4, 65, (1,)).item())
        pred_v, pred_a = self.transformer.forward_train(video, action, inputs["text_emb"], chunk_size, window_size)
        b, _, f, h, w = video["target"].shape
        pred_v = self.transformer.unpatchify(pred_v, f, h, w)
        pred_a = pred_a.reshape(b, f, -1, pred_a.shape[-1]).permute(0, 3, 1, 2)[..., None]  # 'b (f n) c -> b c f n 1'
        mask = inputs["actions_mask"].float()

        def per_frame_mean(err, weight, valid=None):
            err = err * weight[:, None, :, None, None]
            err = (err if valid is None else err * valid).permute(0, 2, 3, 4, 1).flatten(0, 1).flatten(1)
            valid = torch.ones_like(err) if valid is None else valid.permute(0, 2, 3, 4, 1).flatten(0, 1).flatten(1)
            return (err.sum(dim=1) / (valid.sum(dim=1) + 1e-6)).mean()

        w_v = sched_v.training_weight(video["timesteps"].flatten()).reshape(b, f)
        w_a = sched_a.training_weight(action["timesteps"].flatten()).reshape(b, f)
        err_v = F.mse_loss(pred_v.float(), video["target"].float(), reduction="none")
        err_a = F.mse_loss(pred_a.float(), action["target"].float(), reduction="none")
        loss_v, loss_a = per_frame_mean(err_v, w_v), per_frame_mean(err_a, w_a, mask)
        return PolicyOutput(loss=loss_v + loss_a, loss_dict={"video": loss_v.detach(), "action": loss_a.detach()})


def _timestep_ids(n: int, lo: float, hi: float, num_train_timesteps: int) -> torch.Tensor:
    """`sample_timestep_id`: n ids floor(1000 u), u ~ U[lo, hi) from the default CPU generator."""
    u = torch.rand(size=[n]) * (hi - lo) + lo
    return (u * num_train_timesteps).clamp(min=0, max=num_train_timesteps - 1).to(torch.int64)
