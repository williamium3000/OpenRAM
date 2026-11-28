# Ported from openpi (github.com/Physical-Intelligence/openpi @215abfb, Apache-2.0): src/openpi/models_pytorch/
# {pi0_pytorch.py, gemma_pytorch.py} and its patch of transformers 4.53.2 (models_pytorch/transformers_replace/models/
# {siglip,gemma,paligemma}), which in turn follow transformers 4.53.2 (Apache-2.0).
"""π0.5: PaliGemma (SigLIP So400m/14 + Gemma-2B) and a Gemma-300M action expert with joint attention per layer
(mixture of transformers), flow matching on 10-step action chunks.

Ported op for op from openpi's PyTorch port so that inference is bit-identical to its eager policy given the same
weights in the same dtypes (`Pi05Policy.to_dtype`: bfloat16, but SigLIP's patch / position embeddings, every RMSNorm
(incl. the expert's adaRMS `dense`) and the action / time projections stay float32, as openpi's
`to_bfloat16_for_selected_params`). Like openpi's `PI0Pytorch.__init__`, constructing the policy enables TF32 for
float32 CUDA matmuls process-wide (`torch.set_float32_matmul_precision("high")`): the float32 projections run in TF32.

Time convention as openpi: t = 1 is noise, t = 0 the data; x_t = t * noise + (1 - t) * actions, velocity target
noise - actions; inference integrates from t = 1 with Euler steps of -1 / num_inference_steps.
"""

from __future__ import annotations

import dataclasses
import math
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

from openram.modeling_utils import PreTrainedPolicy, randn_tensor
from openram.models.pi05.configuration_pi05 import GemmaConfig, Pi05Config, SiglipConfig
from openram.outputs import ActionOutput, PolicyCapabilities, PolicyOutput

MASK_VALUE = -2.3819763e38  # openpi's (and big_vision's) masked logit
# Parameters openpi keeps in float32 in its bfloat16 model (`to_bfloat16_for_selected_params`), by name fragment.
FP32_PARAMS = (
    "patch_embedding",
    "position_embedding",
    "input_layernorm",
    "post_attention_layernorm",
    "vlm.norm.",
    "expert.norm.",
)

KVCache = list[tuple[torch.Tensor, torch.Tensor]]


def _fp32(name: str) -> bool:
    return any(f in name for f in FP32_PARAMS)


# ---- SigLIP (transformers 4.53.2 models/siglip/modeling_siglip.py, SDPA attention, no head) --------------------------
class SiglipAttention(nn.Module):
    def __init__(self, c: SiglipConfig):
        super().__init__()
        self.num_heads, self.head_dim = c.num_heads, c.hidden_size // c.num_heads
        self.q_proj, self.k_proj, self.v_proj, self.out_proj = (
            nn.Linear(c.hidden_size, c.hidden_size) for _ in "qkvo"
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, d = x.shape
        q, k, v = (
            p(x).view(b, n, self.num_heads, self.head_dim).transpose(1, 2)
            for p in (self.q_proj, self.k_proj, self.v_proj)
        )
        out = F.scaled_dot_product_attention(q.contiguous(), k.contiguous(), v.contiguous(), scale=self.head_dim**-0.5)
        return self.out_proj(out.transpose(1, 2).contiguous().reshape(b, n, d).contiguous())


class SiglipMLP(nn.Module):
    def __init__(self, c: SiglipConfig):
        super().__init__()
        self.fc1, self.fc2 = (
            nn.Linear(c.hidden_size, c.intermediate_size),
            nn.Linear(c.intermediate_size, c.hidden_size),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(x), approximate="tanh"))


class SiglipLayer(nn.Module):
    def __init__(self, c: SiglipConfig):
        super().__init__()
        self.layer_norm1 = nn.LayerNorm(c.hidden_size, eps=c.layer_norm_eps)
        self.self_attn = SiglipAttention(c)
        self.layer_norm2 = nn.LayerNorm(c.hidden_size, eps=c.layer_norm_eps)
        self.mlp = SiglipMLP(c)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.self_attn(self.layer_norm1(x))
        return x + self.mlp(self.layer_norm2(x))


class SiglipVision(nn.Module):
    def __init__(self, c: SiglipConfig):
        super().__init__()
        n = (c.image_size // c.patch_size) ** 2
        self.patch_embedding = nn.Conv2d(3, c.hidden_size, c.patch_size, stride=c.patch_size, padding="valid")
        self.position_embedding = nn.Embedding(n, c.hidden_size)
        self.layers: list[SiglipLayer] = nn.ModuleList(SiglipLayer(c) for _ in range(c.num_layers))  # type: ignore[assignment]
        self.post_layernorm = nn.LayerNorm(c.hidden_size, eps=c.layer_norm_eps)

    def forward(self, pixels: torch.Tensor, recompute: bool = False) -> torch.Tensor:
        """[B, 3, H, W] float in [-1, 1] -> [B, n_patches, hidden]; `recompute`: each layer recomputed in the backward
        (same numbers, as openpi's JAX remat)."""
        x = self.patch_embedding(pixels.to(self.patch_embedding.weight.dtype)).flatten(2).transpose(1, 2)
        x = x + self.position_embedding(torch.arange(x.shape[1], device=x.device))
        x = x.to(self.layers[0].self_attn.q_proj.weight.dtype)  # openpi: to bf16
        for layer in self.layers:
            x = checkpoint(layer, x, use_reentrant=False) if recompute else layer(x)
        return self.post_layernorm(x)


# ---- Gemma with adaRMS (openpi's patch of transformers 4.53.2 models/gemma/modeling_gemma.py) ------------------------
class RMSNorm(nn.Module):
    """Gemma RMSNorm `x / rms(x) * (1 + weight)`; with `cond_dim`, adaptive: a Dense(cond) gives scale, shift and a
    gate for the residual it feeds (zero-initialized: identity, gate 0)."""

    def __init__(self, dim: int, eps: float, cond_dim: int | None = None):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.zeros(dim)) if cond_dim is None else None
        self.dense = nn.Linear(cond_dim, 3 * dim) if cond_dim is not None else None
        if self.dense is not None:
            nn.init.zeros_(self.dense.weight)
            nn.init.zeros_(self.dense.bias)

    def forward(self, x: torch.Tensor, cond: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor | None]:
        dtype = x.dtype
        normed = x * torch.rsqrt(torch.mean(torch.square(x.float()), dim=-1, keepdim=True) + self.eps)
        if self.dense is None:
            assert self.weight is not None
            return (normed * (1.0 + self.weight.float())).to(dtype), None
        assert cond is not None
        scale, shift, gate = torch.chunk(self.dense(cond).unsqueeze(1), 3, dim=-1)
        return (normed * (1 + scale.to(torch.float32)) + shift.to(torch.float32)).to(dtype), gate.to(dtype)


class GemmaMLP(nn.Module):
    def __init__(self, c: GemmaConfig):
        super().__init__()
        self.gate_proj = nn.Linear(c.hidden_size, c.intermediate_size, bias=False)
        self.up_proj = nn.Linear(c.hidden_size, c.intermediate_size, bias=False)
        self.down_proj = nn.Linear(c.intermediate_size, c.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.gelu(self.gate_proj(x), approximate="tanh") * self.up_proj(x))


class GemmaAttention(nn.Module):
    def __init__(self, c: GemmaConfig):
        super().__init__()
        self.head_dim = c.head_dim
        self.q_proj = nn.Linear(c.hidden_size, c.num_heads * c.head_dim, bias=False)
        self.k_proj = nn.Linear(c.hidden_size, c.num_kv_heads * c.head_dim, bias=False)
        self.v_proj = nn.Linear(c.hidden_size, c.num_kv_heads * c.head_dim, bias=False)
        self.o_proj = nn.Linear(c.num_heads * c.head_dim, c.hidden_size, bias=False)

    def qkv(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        shape = (*x.shape[:-1], -1, self.head_dim)
        return tuple(p(x).view(shape).transpose(1, 2) for p in (self.q_proj, self.k_proj, self.v_proj))  # type: ignore[return-value]


class GemmaLayer(nn.Module):
    def __init__(self, c: GemmaConfig, cond_dim: int | None):
        super().__init__()
        self.input_layernorm = RMSNorm(c.hidden_size, c.rms_norm_eps, cond_dim)
        self.self_attn = GemmaAttention(c)
        self.post_attention_layernorm = RMSNorm(c.hidden_size, c.rms_norm_eps, cond_dim)
        self.mlp = GemmaMLP(c)


def rope_inv_freq(c: GemmaConfig) -> torch.Tensor:
    """transformers' default RoPE frequencies, float32 on CPU."""
    return 1.0 / (
        c.rope_theta ** (torch.arange(0, c.head_dim, 2, dtype=torch.int64, device="cpu").float() / c.head_dim)
    )


class Gemma(nn.Module):
    inv_freq: torch.Tensor

    def __init__(self, c: GemmaConfig, cond_dim: int | None):
        super().__init__()
        self.layers: list[GemmaLayer] = nn.ModuleList(GemmaLayer(c, cond_dim) for _ in range(c.num_layers))  # type: ignore[assignment]
        self.norm = RMSNorm(c.hidden_size, c.rms_norm_eps, cond_dim)
        self.register_buffer("inv_freq", rope_inv_freq(c), persistent=False)  # cast with the model (openpi: to bf16)

    def rope(self, positions: torch.Tensor, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        """`GemmaRotaryEmbedding.forward`: cos / sin [B, L, head_dim] in `dtype`."""
        freqs = self.inv_freq[None, :, None].float().expand(positions.shape[0], -1, 1) @ positions[:, None, :].float()
        emb = torch.cat((freqs.transpose(1, 2),) * 2, dim=-1)
        return emb.cos().to(dtype), emb.sin().to(dtype)


def rotate(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """`apply_rotary_pos_emb` for one of q / k: x [B, H, L, D], cos / sin [B, L, D]."""
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]  # this order of ops: gradients accumulate as openpi's (rotate_half)
    return x * cos[:, None] + torch.cat((-x2, x1), dim=-1) * sin[:, None]


def attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """transformers' `eager_attention_forward` (scaled QK^T in the input dtype + additive float32 mask, float32 softmax)
    -> [B, L, H * D]."""
    b, h, length, d = q.shape
    k, v = (
        t[:, :, None].expand(b, t.shape[1], h // t.shape[1], *t.shape[2:]).reshape(b, h, *t.shape[2:]) for t in (k, v)
    )
    w = torch.matmul(q, k.transpose(2, 3)) * d**-0.5 + mask[:, :, :, : k.shape[-2]]
    out = torch.matmul(F.softmax(w, dim=-1, dtype=torch.float32).to(q.dtype), v).transpose(1, 2).contiguous()
    return out.reshape(b, length, h * d)


def mot_layer(
    layers: list[GemmaLayer],
    xs: list[torch.Tensor | None],
    conds: list[torch.Tensor | None],
    rope: tuple[torch.Tensor, torch.Tensor],
    mask: torch.Tensor,
    cache: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> tuple[list[torch.Tensor | None], tuple[torch.Tensor, torch.Tensor]]:
    """One layer of every expert over the concatenated tokens of the experts given (`None`: absent), attending to the
    cached prefix K / V first if `cache`. Returns the new hidden states and this call's K / V (post-RoPE)."""
    gates, qkv = [], []
    for layer, x, cond in zip(layers, xs, conds, strict=True):
        if x is not None:
            h, gate = layer.input_layernorm(x, cond)
            gates.append(gate)
            qkv.append(layer.self_attn.qkv(h))
    q, k, v = (torch.cat(t, dim=2) for t in zip(*qkv, strict=True))
    cos, sin = rope
    q, k = rotate(q, cos, sin), rotate(k, cos, sin)
    new_kv = (k, v)
    if cache is not None:
        k, v = torch.cat([cache[0], k], dim=2), torch.cat([cache[1], v], dim=2)
    att = attention(q, k, v, mask)
    out: list[torch.Tensor | None] = []
    start, g = 0, iter(gates)
    for layer, x, cond in zip(layers, xs, conds, strict=True):
        if x is None:
            out.append(None)
            continue
        gate, end = next(g), start + x.shape[1]
        y = layer.self_attn.o_proj(att[:, start:end].to(layer.self_attn.o_proj.weight.dtype))
        x = x + y if gate is None else x + y * gate
        residual = x.clone()  # as openpi's joint layer: gradients accumulate in its order
        h, gate = layer.post_attention_layernorm(x, cond)
        y = layer.mlp(h.to(layer.mlp.up_proj.weight.dtype))
        out.append(residual + y if gate is None else residual + y * gate)
        start = end
    return out, new_kv


def attention_mask_4d(pad: torch.Tensor, block_start: torch.Tensor) -> torch.Tensor:
    """big_vision's `make_attn_mask` as openpi's `make_att_2d_masks` + `_prepare_attention_masks_4d`: a token attends
    to valid tokens whose block (cumsum of `block_start`) is not after its own -> additive float32 [B, 1, L, L]."""
    blocks = torch.cumsum(block_start, dim=1)
    allowed = (blocks[:, None, :] <= blocks[:, :, None]) & (pad[:, None, :] * pad[:, :, None])
    return torch.where(allowed[:, None], 0.0, MASK_VALUE)


def time_embedding(t: torch.Tensor, dim: int, min_period: float = 4e-3, max_period: float = 4.0) -> torch.Tensor:
    """`create_sinusoidal_pos_embedding`: sin / cos of t / period, computed in float64 (float32 on MPS), cast to t's
    dtype."""
    dtype = torch.float32 if t.device.type == "mps" else torch.float64
    fraction = torch.linspace(0.0, 1.0, dim // 2, dtype=dtype, device=t.device)
    period = min_period * (max_period / min_period) ** fraction
    x = (1.0 / period * 2 * math.pi)[None, :] * t[:, None]
    return torch.cat([torch.sin(x), torch.cos(x)], dim=1).to(t.dtype)


@dataclasses.dataclass
class AugmentParams:
    """Per-sample draws of openpi's training augmentation (augmax 0.4.1, `Pi0.compute_loss` ->
    `preprocess_observation(train=True)`): for slot 0 (openpi: every camera without "wrist" in its name)
    `RandomCrop(95%)` -> `Resize` back -> `Rotate(+-5 deg)`, for every camera `ColorJitter(brightness 0.3, contrast
    0.4, saturation 0.5)` with augmax's defaults hue 0.1 and p 0.5. augmax's saturation jitter is a no-op (its result
    is discarded), so it is not drawn. [B] tensors; `crop` [B, 2] (y, x) and `theta` None without the geometric part."""

    crop: torch.Tensor | None  # crop center offset in pixels, uniform in +-(H - int(0.95 H)) / 2
    theta: torch.Tensor | None  # rotation in radians, uniform in +-5 deg
    brightness: torch.Tensor  # uniform in +-0.3
    contrast: torch.Tensor  # uniform in +-0.4
    hue: torch.Tensor  # uniform in +-0.1
    apply: torch.Tensor  # bool: color jitter applied (p 0.5)

    @staticmethod
    def sample(b: int, *, geometric: bool, device: torch.device, size: int) -> AugmentParams:
        u = lambda lim, *shape: (torch.rand(b, *shape, device=device) * 2 - 1) * lim  # noqa: E731
        limit = (size - int(size * 0.95)) / 2
        return AugmentParams(crop=u(limit, 2) if geometric else None, theta=u(math.radians(5)) if geometric else None,
                             brightness=u(0.3), contrast=u(0.4), hue=u(0.1),
                             apply=torch.rand(b, device=device) < 0.5)  # fmt: skip


def augment(images: torch.Tensor, p: AugmentParams) -> torch.Tensor:
    """augmax's chain on [B, 3, H, W] images in [-1, 1] (augmax works on [0, 1]), float32 like JAX's default."""
    x = images.permute(0, 2, 3, 1) / 2.0 + 0.5  # [B, H, W, 3]
    _, h, w, _ = x.shape
    if p.crop is not None and p.theta is not None:  # one bilinear resampling for crop, resize and rotation (augmax)
        crop_h, crop_w = int(w * 0.95), int(h * 0.95)  # augmax.RandomCrop(int(width * 0.95), int(height * 0.95))
        ys, xs = torch.meshgrid(torch.arange(h, device=x.device), torch.arange(w, device=x.device), indexing="ij")
        y, x_ = ys.float() - (h / 2 - 0.5), xs.float() - (w / 2 - 0.5)
        cos, sin = p.theta.cos()[:, None, None], p.theta.sin()[:, None, None]
        y, x_ = cos * y + sin * x_, -sin * y + cos * x_  # Rotate
        y, x_ = y * (crop_h / h), x_ * (crop_w / w)  # Resize from the crop back to (h, w)
        y = y + p.crop[:, 0, None, None] + (h / 2 - 0.5)  # RandomCrop: center offset, then input pixel coordinates
        x_ = x_ + p.crop[:, 1, None, None] + (w / 2 - 0.5)
        x = _bilinear_zero_padded(x, y, x_)
    v, s, hue = _rgb_to_hsv(x)
    br, ct = p.brightness[:, None, None], p.contrast[:, None, None]
    v = torch.where(br < 0, v * (1.0 + br), v * (1.0 - br) + br)
    slant = torch.tan((ct + 1.0) * (math.pi / 4))
    p1 = (slant - slant.square()) / (2 * (1 - slant.square()))
    v = torch.where(v < p1, v / slant, torch.where(v > 1 - p1, v / slant + 1 - 1 / slant, slant * (v - 0.5) + 0.5))
    k = torch.remainder(
        torch.tensor([5.0, 3.0, 1.0], device=x.device) + (hue + p.hue[:, None, None])[..., None] * 6, 6
    )
    rgb = v[..., None] - v[..., None] * s[..., None] * torch.clamp(torch.minimum(k, 4 - k), 0, 1)
    x = torch.where(p.apply[:, None, None, None], rgb, x)
    return (x * 2.0 - 1.0).permute(0, 3, 1, 2)


def _bilinear_zero_padded(img: torch.Tensor, y: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """`jax.scipy.ndimage.map_coordinates(order=1, mode="constant", cval=0)` per channel: img [B, H, W, C], y / x
    [B, H', W'] input coordinates -> [B, H', W', C]."""
    b, h, w, _ = img.shape
    y0, x0 = torch.floor(y), torch.floor(x)
    wy1, wx1 = y - y0, x - x0
    out = torch.zeros(*y.shape, img.shape[-1], device=img.device)
    batch = torch.arange(b, device=img.device)[:, None, None]
    for iy, wy in ((y0, 1 - wy1), (y0 + 1, wy1)):
        for ix, wx in ((x0, 1 - wx1), (x0 + 1, wx1)):
            valid = (iy >= 0) & (iy < h) & (ix >= 0) & (ix < w)
            v = img[batch, iy.long().clamp(0, h - 1), ix.long().clamp(0, w - 1)]
            out = out + (wy * wx)[..., None] * torch.where(valid[..., None], v, 0.0)
    return out


def _rgb_to_hsv(rgb: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """augmax's per-pixel `rgb_to_hsv` -> value, saturation, hue (hue in turns)."""
    value, argmax = rgb.max(dim=-1)
    span = value - rgb.min(dim=-1).values
    second = torch.gather(rgb, -1, ((argmax + 1) % 3)[..., None])[..., 0]
    third = torch.gather(rgb, -1, ((argmax + 2) % 3)[..., None])[..., 0]
    hue = torch.where(span == 0, 0.0, (2 * argmax + (second - third) / span) / 6)
    return value, torch.where(value == 0, 0.0, span / value), hue


class Pi05Policy(PreTrainedPolicy):
    config_class = Pi05Config
    config: Pi05Config
    default_capabilities = PolicyCapabilities(supports_prefix_cache=True, supports_language=True)
    # Outside openpi's bf16 cast (`PaliGemmaWithExpertModel.to_bfloat16_for_selected_params`): stay float32.
    _keep_in_fp32_modules = ("action_in_proj", "action_out_proj", "time_mlp_in", "time_mlp_out")

    def __init__(self, config: Pi05Config):
        super().__init__(config)
        c = config
        self.vision = SiglipVision(c.vision)
        self.projector = nn.Linear(c.vision.hidden_size, c.vlm.hidden_size)
        self.embed_tokens = nn.Embedding(c.vocab_size, c.vlm.hidden_size)
        self.vlm = Gemma(c.vlm, cond_dim=None)
        self.expert = Gemma(c.expert, cond_dim=c.expert.hidden_size)
        self.action_in_proj = nn.Linear(c.action_dim, c.expert.hidden_size)
        self.time_mlp_in = nn.Linear(c.expert.hidden_size, c.expert.hidden_size)
        self.time_mlp_out = nn.Linear(c.expert.hidden_size, c.expert.hidden_size)
        self.action_out_proj = nn.Linear(c.expert.hidden_size, c.action_dim)
        torch.set_float32_matmul_precision("high")  # as openpi's PI0Pytorch.__init__ (TF32 float32 matmuls)
        self.post_init()

    def to_dtype(self, dtype: torch.dtype) -> Pi05Policy:
        """`dtype`, but openpi's float32 set (module docstring) stays float32, unrounded (as openpi's `PI0Pytorch` built
        in bfloat16 and then loaded from a float32 file; its released bfloat16 conversion holds bfloat16 values)."""
        keep = {n: p.data.float() for n, p in self.named_parameters() if _fp32(n)}
        super().to_dtype(dtype)
        for n, p in self.named_parameters():
            if n in keep:
                p.data = keep[n]
        return self

    # ---- embeddings ------------------------------------------------------------------------------------------------
    def pixels(self, inputs: dict[str, torch.Tensor]) -> list[torch.Tensor]:
        """uint8 slots [B, H, W, 3] -> float32 [B, 3, H, W] in [-1, 1], computed as openpi's `Observation.from_dict`
        on the model's device: an NCHW view of HWC memory, which is the layout openpi's patch conv sees."""
        n = self.config.num_image_slots
        return [inputs[f"image_{s}"].to(torch.float32).permute(0, 3, 1, 2) / 255.0 * 2.0 - 1.0 for s in range(n)]

    def embed_prefix(
        self, images: list[torch.Tensor], inputs: dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Image slots [B, 3, H, W] + prompt -> embeddings [B, P, D] and the valid-token mask [B, P]."""
        embs, pads = [], []
        recompute = self.config.gradient_checkpointing and self.training
        for s, image in enumerate(images):
            emb = self.projector(self.vision(image, recompute))
            embs.append(emb)
            pads.append(inputs["image_masks"][:, s, None].expand(emb.shape[0], emb.shape[1]))
        embs.append(self.embed_tokens(inputs["tokens"]) * math.sqrt(self.config.vlm.hidden_size))
        pads.append(inputs["token_mask"])
        return torch.cat(embs, dim=1), torch.cat(pads, dim=1)

    def embed_suffix(self, x_t: torch.Tensor, t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Noisy actions [B, H, A] (float32) and times [B] -> action tokens [B, H, D] and the adaRMS condition."""
        cond = time_embedding(t, self.config.expert.hidden_size)
        cond = F.silu(self.time_mlp_out(F.silu(self.time_mlp_in(cond))))
        return self.action_in_proj(x_t), cond

    # ---- inference -------------------------------------------------------------------------------------------------
    def encode_observation(self, inputs: dict[str, Any], *, state: Any = None) -> tuple[KVCache, torch.Tensor]:
        """Prefix forward through the VLM -> per-layer K / V (post-RoPE) and the prefix mask."""
        return self.prefill(*self.embed_prefix(self.pixels(inputs), inputs))

    def prefill(self, embs: torch.Tensor, pad: torch.Tensor) -> tuple[KVCache, torch.Tensor]:
        mask = attention_mask_4d(pad, torch.zeros_like(pad))
        rope = self.vlm.rope(torch.cumsum(pad, dim=1) - 1, embs.dtype)
        x: torch.Tensor | None = embs
        cache = []
        for layer in self.vlm.layers:
            (x,), kv = mot_layer([layer], [x], [None], rope, mask)
            cache.append(kv)
        return cache, pad

    def velocity(self, obs_enc: tuple[KVCache, torch.Tensor], x_t: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """`denoise_step`: the action expert on [cached prefix; suffix] -> v [B, H, A] float32."""
        cache, prefix_pad = obs_enc
        tokens, cond = self.embed_suffix(x_t, t)
        b, h = tokens.shape[:2]
        suffix_pad = torch.ones(b, h, dtype=torch.bool, device=tokens.device)
        block_start = torch.zeros(b, h, dtype=tokens.dtype, device=tokens.device)
        block_start[:, 0] = 1
        suffix_mask = (torch.cumsum(block_start, 1)[:, None, :] <= torch.cumsum(block_start, 1)[:, :, None]) & (
            suffix_pad[:, None, :] * suffix_pad[:, :, None]
        )
        allowed = torch.cat([prefix_pad[:, None, :].expand(b, h, prefix_pad.shape[1]), suffix_mask], dim=2)
        mask = torch.where(allowed[:, None], 0.0, MASK_VALUE)
        positions = torch.sum(prefix_pad, dim=-1)[:, None] + torch.cumsum(suffix_pad, dim=1) - 1
        x: torch.Tensor | None = tokens.to(self.expert.layers[0].self_attn.q_proj.weight.dtype)
        rope = self.expert.rope(positions, x.dtype)
        for layer, kv in zip(self.expert.layers, cache, strict=True):
            (x,), _ = mot_layer([layer], [x], [cond], rope, mask, cache=kv)
        assert x is not None
        out, _ = self.expert.norm(x, cond)
        return self.action_out_proj(out[:, -self.config.action_horizon :].to(torch.float32))

    def sample_actions(
        self,
        obs_enc: tuple[KVCache, torch.Tensor],
        *,
        state: Any = None,
        generator: torch.Generator | None = None,
        trace: bool = False,
        **kw: Any,
    ) -> ActionOutput:
        """Euler from t = 1 (noise, float32 [B, H, A] from `generator` on CPU) to t = 0 -> normalized actions."""
        c = self.config
        prefix_pad = obs_enc[1]
        b, device = prefix_pad.shape[0], prefix_pad.device
        x = randn_tensor((b, c.action_horizon, c.action_dim), generator=generator, device=device)
        dt = torch.tensor(-1.0 / c.num_inference_steps, dtype=torch.float32, device=device)
        t = torch.tensor(1.0, dtype=torch.float32, device=device)
        while t >= -dt / 2:
            x = x + dt * self.velocity(obs_enc, x, t.expand(b))
            t += dt
        return ActionOutput(actions=x)

    # ---- training --------------------------------------------------------------------------------------------------
    def forward(  # type: ignore[override]
        self,
        *,
        action: torch.Tensor,
        noise: torch.Tensor | None = None,
        time: torch.Tensor | None = None,
        **inputs: torch.Tensor,
    ) -> PolicyOutput:
        """Flow-matching loss over every step and dim (openpi: padded dims and episode-end steps included). `noise` /
        `time` override the draws (from the global RNG on the actions' device), for tests and openpi comparisons."""
        c = self.config
        b, device = action.shape[0], action.device
        if noise is None:
            noise = torch.normal(0.0, 1.0, size=action.shape, dtype=torch.float32, device=device)
        if time is None:
            beta = torch.distributions.Beta(
                torch.tensor(c.time_beta[0], device=device), torch.tensor(c.time_beta[1], device=device)
            )
            time = (beta.sample((b,)) * 0.999 + 0.001).to(torch.float32)
        t = time[:, None, None]
        x_t = t * noise + (1 - t) * action
        u_t = noise - action

        images = self.pixels(inputs)
        if c.augment and self.training:
            images = [
                augment(x, AugmentParams.sample(b, geometric=s == 0, device=device, size=x.shape[-1]))
                for s, x in enumerate(images)
            ]
        prefix, prefix_pad = self.embed_prefix(images, inputs)
        suffix, cond = self.embed_suffix(x_t, time)
        dtype = self.vlm.layers[0].self_attn.q_proj.weight.dtype
        prefix, suffix = prefix.to(dtype), suffix.to(dtype)
        pad = torch.cat([prefix_pad, torch.ones(b, c.action_horizon, dtype=torch.bool, device=device)], dim=1)
        block_start = torch.zeros(pad.shape, dtype=suffix.dtype, device=device)
        block_start[:, prefix.shape[1]] = 1
        mask = attention_mask_4d(pad, block_start)
        rope = self.vlm.rope(torch.cumsum(pad, dim=1) - 1, dtype)
        xs: list[torch.Tensor | None] = [prefix, suffix]
        for vlm_layer, expert_layer in zip(self.vlm.layers, self.expert.layers, strict=True):
            layers, conds = [vlm_layer, expert_layer], [None, cond]
            if c.gradient_checkpointing and self.training:
                xs = checkpoint(lambda *xs, layers=layers, conds=conds: mot_layer(layers, list(xs), conds, rope, mask)[0],
                                *xs, use_reentrant=False)  # fmt: skip
            else:
                xs = mot_layer(layers, xs, conds, rope, mask)[0]
        out, _ = self.expert.norm(xs[1], cond)  # type: ignore[arg-type]
        v_t = self.action_out_proj(out[:, -c.action_horizon :].to(torch.float32))
        loss = F.mse_loss(u_t, v_t, reduction="none").mean()
        return PolicyOutput(loss=loss)
