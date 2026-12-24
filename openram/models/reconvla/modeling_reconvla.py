# Copied from transformers 4.43.1 (Apache-2.0): models/siglip/modeling_siglip.py (SiglipVisionEmbeddings ->
# SiglipEmbeddings, SiglipSdpaAttention -> SiglipAttention, SiglipMLP, SiglipEncoderLayer), models/qwen2/modeling_qwen2.py (Qwen2RMSNorm,
# Qwen2RotaryEmbedding, apply_rotary_pos_emb, Qwen2MLP, repeat_kv, Qwen2Attention, Qwen2SdpaAttention,
# Qwen2DecoderLayer, Qwen2Model._update_causal_mask), generation/{utils.py (`_sample`, greedy), logits_process.py
# (RepetitionPenaltyLogitsProcessor)}. Trimmed to what ReconVLA runs: the vision tower stops at the layer it reads (no
# post-layernorm / pooling head), one RoPE table shared by the layers instead of one per layer (same values), the KV
# cache is a list of tensors (`DynamicCache.update` = torch.cat), no flash attention / sliding window / output flags.
# Ported from ReconVLA (github.com/OpenHelix-Team/ReconVLA @047ccd9, MIT): recon/model/{recon_arch.py
# (prepare_inputs_labels_for_multimodal, compute_vm_loss), language_model/recon_qwen.py (inner_forward),
# multimodal_projector/builder.py}, serve/flask_server.py (get_action). The denoiser
# (multimodal_denoiser/denoiser_dit.py, adapted from facebookresearch/DiT, CC-BY-NC) is reimplemented here from its
# description (same computation, not copied); the diffusion schedule follows guided-diffusion (MIT) as vendored there.
"""ReconVLA: SigLIP -> MLP projector -> Qwen2 decoder over [prompt text, 729 image tokens, prompt text]; actions are
generated greedily as value tokens. Training adds a reconstruction loss: a small DiT, conditioned per token on the
LLM's final hidden states at the image positions, denoises the VAE latents of the gaze target (docs/models/reconvla.md).

Inference reproduces the eval server: float32, eager attention (its `output_attentions=True`), pixels and SigLIP
features rounded to float16 (its `images.to(torch.float16)` and `feature_select(...).to(images.dtype)`), embeddings
and lm_head cut to `inference_vocab_size` (its `resize_token_embeddings`), the logits of every prompt position computed
at once, greedy decoding with a repetition penalty, one sample at a time. Training reproduces `train_vla.py` (sdpa).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint as checkpoint_layer

from openram.modeling_utils import PreTrainedPolicy
from openram.models.backbone.flux1.autoencoder import AutoEncoder
from openram.models.reconvla.configuration_reconvla import LLMConfig, ReconVLAConfig, VisionConfig
from openram.models.reconvla.processing_reconvla import IGNORE_INDEX, IMAGE_TOKEN
from openram.outputs import ActionOutput, PolicyCapabilities, PolicyOutput

# ---- SigLIP vision tower ---------------------------------------------------------------------------------------------


class SiglipEmbeddings(nn.Module):
    def __init__(self, c: VisionConfig):
        super().__init__()
        self.patch_embedding = nn.Conv2d(
            3, c.hidden_size, kernel_size=c.patch_size, stride=c.patch_size, padding="valid"
        )
        n = (c.image_size // c.patch_size) ** 2
        self.position_embedding = nn.Embedding(n, c.hidden_size)
        # not in the state dict: built on the CPU, so a policy constructed on the meta device still has it
        self.register_buffer("position_ids", torch.arange(n, device="cpu").expand((1, -1)), persistent=False)

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        # Without TF32: the reference's cuDNN 8.9 (torch 2.1.2) runs this float32 conv exactly, cuDNN 9 would use TF32.
        cudnn = torch.backends.cudnn
        with cudnn.flags(enabled=cudnn.enabled, benchmark=cudnn.benchmark, deterministic=cudnn.deterministic,
                         allow_tf32=False):  # fmt: skip
            embeddings = self.patch_embedding(pixel_values)
        return embeddings.flatten(2).transpose(1, 2) + self.position_embedding(self.position_ids)


class SiglipAttention(nn.Module):
    def __init__(self, c: VisionConfig):
        super().__init__()
        self.num_heads, self.head_dim = c.num_heads, c.hidden_size // c.num_heads
        self.q_proj, self.k_proj, self.v_proj, self.out_proj = (
            nn.Linear(c.hidden_size, c.hidden_size) for _ in range(4)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, d = x.shape
        q, k, v = (
            p(x).view(b, n, self.num_heads, self.head_dim).transpose(1, 2)
            for p in (self.q_proj, self.k_proj, self.v_proj)
        )
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False)
        return self.out_proj(out.transpose(1, 2).contiguous().view(b, n, d))


class SiglipMLP(nn.Module):
    def __init__(self, c: VisionConfig):
        super().__init__()
        self.fc1 = nn.Linear(c.hidden_size, c.intermediate_size)
        self.fc2 = nn.Linear(c.intermediate_size, c.hidden_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(x), approximate="tanh"))  # gelu_pytorch_tanh


class SiglipEncoderLayer(nn.Module):
    def __init__(self, c: VisionConfig):
        super().__init__()
        self.self_attn = SiglipAttention(c)
        self.layer_norm1 = nn.LayerNorm(c.hidden_size, eps=c.layer_norm_eps)
        self.mlp = SiglipMLP(c)
        self.layer_norm2 = nn.LayerNorm(c.hidden_size, eps=c.layer_norm_eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.self_attn(self.layer_norm1(x))
        return x + self.mlp(self.layer_norm2(x))


class SiglipEncoder(nn.Module):
    def __init__(self, c: VisionConfig):
        super().__init__()
        self.layers = nn.ModuleList(SiglipEncoderLayer(c) for _ in range(c.num_layers))


class SiglipVisionTower(nn.Module):
    """Pixels -> the hidden states after `num_layers` encoder layers (the reference's `hidden_states[-2]`)."""

    def __init__(self, c: VisionConfig):
        super().__init__()
        self.embeddings = SiglipEmbeddings(c)
        self.encoder = SiglipEncoder(c)

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        x = self.embeddings(pixel_values)
        for layer in self.encoder.layers:
            x = layer(x)
        return x


# ---- Qwen2 decoder ---------------------------------------------------------------------------------------------------


class Qwen2RMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * hidden_states.to(input_dtype)


def rope_table(head_dim: int, base: float, max_positions: int) -> tuple[torch.Tensor, torch.Tensor]:
    """`Qwen2RotaryEmbedding` cos / sin caches: built on the CPU in float32, as the reference builds them at init."""
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.int64, device="cpu").float() / head_dim))
    t = torch.arange(max_positions, device="cpu", dtype=torch.int64).type_as(inv_freq)
    emb = torch.cat((torch.outer(t, inv_freq),) * 2, dim=-1)
    return emb.cos(), emb.sin()


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    batch, num_key_value_heads, slen, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
    return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)


class Qwen2Attention(nn.Module):
    def __init__(self, c: LLMConfig):
        super().__init__()
        self.num_heads, self.num_kv_heads = c.num_heads, c.num_kv_heads
        self.head_dim = c.hidden_size // c.num_heads
        self.q_proj = nn.Linear(c.hidden_size, c.num_heads * self.head_dim, bias=True)
        self.k_proj = nn.Linear(c.hidden_size, c.num_kv_heads * self.head_dim, bias=True)
        self.v_proj = nn.Linear(c.hidden_size, c.num_kv_heads * self.head_dim, bias=True)
        self.o_proj = nn.Linear(c.num_heads * self.head_dim, c.hidden_size, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        position_ids: torch.Tensor,
        mask: torch.Tensor | None,
        cache: list | None,
        eager: bool,
    ) -> torch.Tensor:
        """`cache`: [k, v] of this layer (None before the first call), extended in place. `eager`: the manual attention
        (inference: the server's output_attentions fallback), else SDPA (training); `mask` is additive (or None:
        causal for SDPA, unmasked for eager)."""
        bsz, q_len, _ = x.shape
        q = self.q_proj(x).view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, q_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, q_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        cos, sin = cos.to(x.dtype)[position_ids].unsqueeze(1), sin.to(x.dtype)[position_ids].unsqueeze(1)
        q, k = (q * cos) + (rotate_half(q) * sin), (k * cos) + (rotate_half(k) * sin)
        if cache is not None:
            if cache:
                cache[0], cache[1] = torch.cat([cache[0], k], dim=-2), torch.cat([cache[1], v], dim=-2)
            else:
                cache += [k, v]
            k, v = cache
        groups = self.num_heads // self.num_kv_heads
        k, v = repeat_kv(k, groups), repeat_kv(v, groups)
        if eager:
            attn_weights = torch.matmul(q, k.transpose(2, 3)) / math.sqrt(self.head_dim)
            if mask is not None:
                attn_weights = attn_weights + mask[:, :, :, : k.shape[-2]]
            attn_weights = F.softmax(attn_weights, dim=-1, dtype=torch.float32).to(q.dtype)
            out = torch.matmul(attn_weights, v)
        else:
            if q.device.type == "cuda" and mask is not None:
                q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
            out = F.scaled_dot_product_attention(
                q, k, v, attn_mask=mask, dropout_p=0.0, is_causal=mask is None and q_len > 1
            )
        return self.o_proj(out.transpose(1, 2).contiguous().reshape(bsz, q_len, -1))


class Qwen2MLP(nn.Module):
    def __init__(self, c: LLMConfig):
        super().__init__()
        self.gate_proj = nn.Linear(c.hidden_size, c.intermediate_size, bias=False)
        self.up_proj = nn.Linear(c.hidden_size, c.intermediate_size, bias=False)
        self.down_proj = nn.Linear(c.intermediate_size, c.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Qwen2DecoderLayer(nn.Module):
    def __init__(self, c: LLMConfig):
        super().__init__()
        self.self_attn = Qwen2Attention(c)
        self.mlp = Qwen2MLP(c)
        self.input_layernorm = Qwen2RMSNorm(c.hidden_size, c.rms_norm_eps)
        self.post_attention_layernorm = Qwen2RMSNorm(c.hidden_size, c.rms_norm_eps)

    def forward(self, x, cos, sin, position_ids, mask, cache, eager):
        x = x + self.self_attn(self.input_layernorm(x), cos, sin, position_ids, mask, cache, eager)
        return x + self.mlp(self.post_attention_layernorm(x))


class Qwen2Model(nn.Module):
    """Embeddings, decoder layers and the final norm; `forward` returns the normed last hidden states."""

    def __init__(self, c: LLMConfig):
        super().__init__()
        self.embed_tokens = nn.Embedding(c.vocab_size, c.hidden_size)
        self.layers = nn.ModuleList(Qwen2DecoderLayer(c) for _ in range(c.num_layers))
        self.norm = Qwen2RMSNorm(c.hidden_size, c.rms_norm_eps)
        cos, sin = rope_table(c.hidden_size // c.num_heads, c.rope_theta, c.max_position_embeddings)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    def forward(self, embeds, position_ids, mask, caches, eager, checkpoint=False):
        x = embeds
        for i, layer in enumerate(self.layers):
            args = (x, self.rope_cos, self.rope_sin, position_ids, mask, None if caches is None else caches[i], eager)
            x = checkpoint_layer(layer, *args, use_reentrant=False) if checkpoint else layer(*args)
        return self.norm(x)


def causal_mask(attention_mask: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """`Qwen2Model._update_causal_mask` for a padded batch without cache: additive [B, 1, L, L] (0 / finfo.min)."""
    b, n = attention_mask.shape
    min_dtype = torch.finfo(dtype).min
    mask = torch.triu(torch.full((n, n), fill_value=min_dtype, dtype=dtype, device=attention_mask.device), diagonal=1)
    mask *= torch.arange(n, device=mask.device) > torch.arange(n, device=mask.device).reshape(-1, 1)
    mask = mask[None, None, :, :].expand(b, 1, -1, -1).clone()
    padding = (mask + attention_mask[:, None, None, :]) == 0
    return mask.masked_fill(padding, min_dtype)


# ---- reconstruction head ---------------------------------------------------------------------------------------------


def sincos_2d(dim: int, grid: int) -> np.ndarray:
    """Fixed 2-D sin-cos position embedding [grid * grid, dim] (MAE-style, float64): half the dims encode the
    column, half the row."""
    coords = np.meshgrid(np.arange(grid, dtype=np.float32), np.arange(grid, dtype=np.float32))  # (w, h) order

    def one_axis(pos: np.ndarray) -> np.ndarray:
        omega = 1.0 / 10000 ** (np.arange(dim // 4, dtype=np.float64) / (dim / 4.0))
        out = np.einsum("m,d->md", pos.reshape(-1), omega)
        return np.concatenate([np.sin(out), np.cos(out)], axis=1)

    return np.concatenate([one_axis(coords[0]), one_axis(coords[1])], axis=1)


def timestep_embedding(t: torch.Tensor, dim: int, max_period: int = 10000) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(-math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32) / half).to(t.device)
    args = t[:, None].float() * freqs[None]
    return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)


class TimestepEmbedder(nn.Module):
    def __init__(self, width: int, freq_dim: int = 256):
        super().__init__()
        self.freq_dim = freq_dim
        self.mlp = nn.Sequential(nn.Linear(freq_dim, width), nn.SiLU(), nn.Linear(width, width))

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        return self.mlp(timestep_embedding(t, self.freq_dim))


class PatchEmbed(nn.Module):
    def __init__(self, in_channels: int, width: int):
        super().__init__()
        self.proj = nn.Conv2d(in_channels, width, kernel_size=1, stride=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x).flatten(2).transpose(1, 2)


class SelfAttention(nn.Module):
    def __init__(self, width: int, num_heads: int):
        super().__init__()
        self.num_heads = num_heads
        self.scale = (width // num_heads) ** -0.5
        self.qkv = nn.Linear(width, 3 * width)
        self.proj = nn.Linear(width, width)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, d = x.shape
        q, k, v = self.qkv(x).reshape(b, n, 3, self.num_heads, d // self.num_heads).permute(2, 0, 3, 1, 4).unbind(0)
        attn = ((q @ k.transpose(-2, -1)) * self.scale).softmax(dim=-1)
        return self.proj((attn @ v).transpose(1, 2).reshape(b, n, d))


class Mlp(nn.Module):
    def __init__(self, width: int, hidden: int):
        super().__init__()
        self.fc1 = nn.Linear(width, hidden)
        self.fc2 = nn.Linear(hidden, width)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(x), approximate="tanh"))


def modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return x * (1 + scale) + shift


class DenoiserBlock(nn.Module):
    """Transformer block whose two LayerNorms are modulated, and whose two residual branches are gated, by the
    per-token condition (adaLN-Zero)."""

    def __init__(self, width: int, num_heads: int):
        super().__init__()
        self.norm1 = nn.LayerNorm(width, elementwise_affine=False, eps=1e-6)
        self.attn = SelfAttention(width, num_heads)
        self.norm2 = nn.LayerNorm(width, elementwise_affine=False, eps=1e-6)
        self.mlp = Mlp(width, 4 * width)
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(width, 6 * width))

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        shift_a, scale_a, gate_a, shift_m, scale_m, gate_m = self.adaLN_modulation(c).chunk(6, dim=-1)
        x = x + gate_a * self.attn(modulate(self.norm1(x), shift_a, scale_a))
        return x + gate_m * self.mlp(modulate(self.norm2(x), shift_m, scale_m))


class FinalLayer(nn.Module):
    def __init__(self, width: int, out_channels: int):
        super().__init__()
        self.norm_final = nn.LayerNorm(width, elementwise_affine=False, eps=1e-6)
        self.linear = nn.Linear(width, out_channels)
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(width, 2 * width))

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        shift, scale = self.adaLN_modulation(c).chunk(2, dim=-1)
        return self.linear(modulate(self.norm_final(x), shift, scale))


class DenoiserNet(nn.Module):
    """ε-prediction on a grid of latent tokens; condition = timestep embedding + projected per-token context."""

    def __init__(self, channels: int, context_dim: int, width: int, depth: int, num_heads: int, grid: int):
        super().__init__()
        self.channels = channels
        self.x_embedder = PatchEmbed(channels, width)
        self.t_embedder = TimestepEmbedder(width)
        self.z_embedder = nn.Sequential(nn.SiLU(), nn.Linear(context_dim, width))
        self.register_buffer("pos_embed", torch.from_numpy(sincos_2d(width, grid)).float().unsqueeze(0))
        self.blocks = nn.ModuleList(DenoiserBlock(width, num_heads) for _ in range(depth))
        self.final_layer = FinalLayer(width, channels)
        self.initialize_weights()

    def initialize_weights(self) -> None:
        """The reference's init (xavier linears / patch conv, N(0, 0.02) for the condition and time MLPs, zero
        adaLN and output layers)."""

        def basic_init(m: nn.Module) -> None:
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.constant_(m.bias, 0)

        self.apply(basic_init)  # post-order, as the reference (the RNG draws follow the module order)
        proj = self.x_embedder.proj
        nn.init.xavier_uniform_(proj.weight.data.view([proj.weight.shape[0], -1]))
        nn.init.constant_(proj.bias, 0)  # pyright: ignore[reportArgumentType]
        for seq, i in ((self.z_embedder, 1), (self.t_embedder.mlp, 0), (self.t_embedder.mlp, 2)):
            nn.init.normal_(seq[i].weight, std=0.02)  # pyright: ignore[reportArgumentType]
        for seq in [*(b.adaLN_modulation for b in self.blocks), self.final_layer.adaLN_modulation]:
            nn.init.constant_(seq[-1].weight, 0)  # pyright: ignore[reportArgumentType]
            nn.init.constant_(seq[-1].bias, 0)  # pyright: ignore[reportArgumentType]
        nn.init.constant_(self.final_layer.linear.weight, 0)
        nn.init.constant_(self.final_layer.linear.bias, 0)

    def forward(self, x: torch.Tensor, t: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        x = self.x_embedder(x) + self.pos_embed
        cond = self.t_embedder(t).unsqueeze(1) + self.z_embedder(context.flatten(2).transpose(1, 2).contiguous())
        for block in self.blocks:
            x = block(x, cond)
        x = self.final_layer(x, cond)  # [B, h * w, c] (patch size 1)
        return torch.einsum("nhwpqc->nchpwq", x.reshape(b, h, w, 1, 1, c)).reshape(b, c, h, w)


def cosine_schedule(num_timesteps: int) -> tuple[np.ndarray, np.ndarray]:
    """sqrt(ᾱ_t) and sqrt(1 - ᾱ_t) of guided-diffusion's cosine schedule as `create_diffusion(timestep_respacing="")`
    builds them (float64): betas from ᾱ, then rebuilt from the cumulative product (`SpacedDiffusion`, all steps)."""

    def alpha_bar(t):
        return math.cos((t + 0.008) / 1.008 * math.pi / 2) ** 2

    n = num_timesteps
    betas = np.array([min(1 - alpha_bar((i + 1) / n) / alpha_bar(i / n), 0.999) for i in range(n)])
    cumprod = np.cumprod(1.0 - np.array(betas, dtype=np.float64), axis=0)
    new_betas, last = [], 1.0
    for a in cumprod:
        new_betas.append(1 - a / last)
        last = a
    cumprod = np.cumprod(1.0 - np.array(new_betas, dtype=np.float64), axis=0)
    return np.sqrt(cumprod), np.sqrt(1.0 - cumprod)


class ReconDenoiser(nn.Module):
    """`mm_inv_projector`: LayerNorm (no affine) on the LLM's image-position states, then the DiT ε-MSE loss."""

    def __init__(self, config: ReconVLAConfig):
        super().__init__()
        d, latent = config.denoiser, 4 * config.vae.latent_channels
        grid = config.grid
        self.ln_pre = nn.LayerNorm(config.llm.hidden_size, elementwise_affine=False)
        self.net = DenoiserNet(latent, config.llm.hidden_size, d.width, d.depth, d.num_heads, grid)
        self.num_timesteps = d.num_timesteps
        self.sqrt_alpha, self.sqrt_one_minus_alpha = cosine_schedule(d.num_timesteps)

    def loss(self, context: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Per-sample ε-MSE [N] at t ~ U{0..T-1} (guided-diffusion `training_losses`, global RNG: t then ε)."""
        t = torch.randint(self.num_timesteps, size=(target.shape[0],), device=target.device).long()
        noise = torch.randn_like(target)

        def extract(arr: np.ndarray) -> torch.Tensor:
            res = torch.from_numpy(arr).to(device=t.device)[t].float()[:, None, None, None]
            return res + torch.zeros(target.shape, device=t.device)

        x_t = extract(self.sqrt_alpha) * target + extract(self.sqrt_one_minus_alpha) * noise
        out = self.net(x_t, t, context)
        return ((noise - out) ** 2).mean(dim=list(range(1, out.ndim)))


# ---- policy ------------------------------------------------------------------------------------------------------------


class ReconVLAPolicy(PreTrainedPolicy):
    config_class = ReconVLAConfig
    config: ReconVLAConfig
    _fsdp_modules = ("Qwen2DecoderLayer",)
    default_capabilities = PolicyCapabilities(supports_language=True)

    def __init__(self, config: ReconVLAConfig):
        super().__init__(config)
        h = config.llm.hidden_size
        self.vision = SiglipVisionTower(config.vision)
        self.mm_projector = nn.Sequential(nn.Linear(config.vision.hidden_size, h), nn.GELU(), nn.Linear(h, h))
        self.llm = Qwen2Model(config.llm)
        self.lm_head = nn.Linear(h, config.llm.vocab_size, bias=False)
        self.mm_inv_projector = ReconDenoiser(config)
        self.vae = AutoEncoder(config.vae)
        self.post_init()

    def frozen_modules(self) -> list[str]:
        return ["vision", "vae"]

    def image_features(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """`encode_images`: SigLIP in its own dtype, the features cast back to the pixels' dtype (the eval server feeds
        float16 pixels, so its features are rounded to float16), then the projector. Without gradient (the
        reference's `no_grad`) unless SigLIP is trained (`train_modules`, LoRA)."""
        vision_dtype = self.vision.embeddings.patch_embedding.weight.dtype
        with torch.set_grad_enabled(
            torch.is_grad_enabled() and any(p.requires_grad for p in self.vision.parameters())
        ):
            feats = self.vision(pixel_values.to(vision_dtype)).to(pixel_values.dtype)
        return self.mm_projector(feats.to(self.mm_projector[0].weight.dtype))

    def embed(self, ids: torch.Tensor, image: torch.Tensor) -> tuple[torch.Tensor, int]:
        """One unpadded prompt with one IMAGE_TOKEN -> embeddings with the image tokens in its place, image start."""
        p = int((ids == IMAGE_TOKEN).nonzero()[0])
        text = self.llm.embed_tokens(torch.cat([ids[:p], ids[p + 1 :]]))
        return torch.cat([text[:p], image, text[p:]]), p

    # ---- inference ---------------------------------------------------------------------------
    def encode_observation(self, inputs: dict[str, Any], *, state: Any = None) -> list[torch.Tensor]:
        """Per sample, the embedded prompt [1, L, D] (the server's `prepare_inputs_labels_for_multimodal`)."""
        image = self.image_features(inputs["pixel_values"].to(torch.float16))
        return [
            self.embed(ids[mask], img)[0][None]
            for ids, mask, img in zip(inputs["input_ids"], inputs["attention_mask"], image, strict=True)
        ]

    def generate(self, embeds: torch.Tensor) -> list[int]:
        """Greedy decoding of one prompt as the server's `generate` (eager attention, KV cache, all prompt logits,
        repetition penalty on the generated ids, stop at an eos id or after `max_new_tokens`)."""
        c = self.config
        lm_head = self.lm_head.weight[: c.inference_vocab_size]
        n = embeds.shape[1]
        caches: list[list] = [[] for _ in self.llm.layers]
        mask = causal_mask(torch.ones(1, n, dtype=torch.bool, device=embeds.device), embeds.dtype)
        positions = torch.arange(n, device=embeds.device)[None]
        hidden = self.llm(embeds, positions, mask, caches, eager=True)
        logits = F.linear(hidden, lm_head).float()[:, -1, :].clone()
        tokens = torch.zeros((1, 0), dtype=torch.long, device=embeds.device)
        while True:
            score = torch.gather(logits, 1, tokens)
            score = torch.where(score < 0, score * c.repetition_penalty, score / c.repetition_penalty)
            token = torch.argmax(logits.scatter(1, tokens, score), dim=-1)
            tokens = torch.cat([tokens, token[:, None]], dim=-1)
            if int(token) in c.eos_token_ids or tokens.shape[1] >= c.max_new_tokens:
                return tokens[0].tolist()
            position = torch.tensor([[n + tokens.shape[1] - 1]], device=embeds.device)
            hidden = self.llm(self.llm.embed_tokens(token[:, None]), position, None, caches, eager=True)
            logits = F.linear(hidden, lm_head).float()[:, -1, :].clone()

    def sample_actions(self, obs_enc, *, state=None, generator=None, trace=False, **kw) -> ActionOutput:
        """Model-space actions: bin indices [B, H, action_dim] of the generated value tokens (all generated ids but
        the last, the first H * action_dim of them, -1 where fewer were generated); aux["tokens"]: generated ids."""
        c = self.config
        n = c.action_horizon * c.action_dim
        tokens = [self.generate(embeds) for embeds in obs_enc]
        bins = []
        for ids in tokens:
            values = [int(np.clip(c.tokenizer_vocab_size - i - 1, 0, c.n_bins - 2)) for i in ids[:-1][:n]]
            bins.append(values + [-1] * (n - len(values)))
        actions = torch.tensor(bins, dtype=torch.float32).view(len(tokens), c.action_horizon, c.action_dim)
        return ActionOutput(actions=actions, aux={"tokens": tokens})

    # ---- training ----------------------------------------------------------------------------
    def forward(self, input_ids, attention_mask, labels, pixel_values, target_pixel_values) -> PolicyOutput:
        """`ReconQwen2ForCausalLM.forward` in training: next-token CE + the reconstruction loss (weight 1)."""
        c = self.config
        dtype = self.mm_projector[0].weight.dtype
        image = self.image_features(pixel_values.to(dtype))
        embeds, labs, starts = [], [], []
        for ids, mask, lab, img in zip(input_ids, attention_mask, labels, image, strict=True):
            e, p = self.embed(ids[mask], img)
            lab = lab[mask]
            embeds.append(e)
            labs.append(
                torch.cat([lab[:p], torch.full((img.shape[0],), IGNORE_INDEX, device=lab.device), lab[p + 1 :]])
            )
            starts.append(p)
        n = max(len(e) for e in embeds)
        x = torch.stack([F.pad(e, (0, 0, 0, n - len(e))) for e in embeds])
        valid = torch.stack([torch.arange(n, device=x.device) < len(e) for e in embeds])
        positions = torch.where(valid, torch.arange(n, device=x.device)[None], 0)
        # sdpa with `is_causal` when nothing is padded (`AttentionMaskConverter._ignore_causal_mask_sdpa`), else the mask
        mask = None if bool(valid.all()) else causal_mask(valid, x.dtype)
        hidden = self.llm(x, positions, mask, None, eager=False, checkpoint=c.gradient_checkpointing and self.training)
        logits = self.lm_head(hidden).float()
        targets = torch.stack([F.pad(lab, (0, n - len(lab)), value=IGNORE_INDEX) for lab in labs])
        lm_loss = F.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]), targets[:, 1:].reshape(-1))
        tokens = c.image_tokens
        image_hidden = torch.stack([h[p : p + tokens] for h, p in zip(hidden, starts, strict=True)])
        vm_loss = self.reconstruction_loss(image_hidden, target_pixel_values.to(dtype))
        loss = lm_loss + vm_loss
        return PolicyOutput(loss=loss, loss_dict={"lm": lm_loss.detach(), "vm": vm_loss.detach()})

    def reconstruction_loss(self, image_hidden: torch.Tensor, images: torch.Tensor) -> torch.Tensor:
        """`compute_vm_loss`: the target composite (SigLIP-normalized) -> [-1, 1] -> bilinear to the VAE size -> VAE
        posterior sample -> (z - shift) * scale -> 2x2 patchify; the denoiser loss on 4 noise draws per sample."""
        c, b, grid = self.config, image_hidden.shape[0], self.config.grid
        size = grid * 2 * 2 ** (len(c.vae.block_out_channels) - 1)
        half = torch.tensor([0.5] * 3, device=images.device, dtype=images.dtype).view(1, -1, 1, 1)
        x = ((images * half + half - 0.5) / 0.5).clamp(-1.0, 1.0)
        x = F.interpolate(x, size=(size, size), mode="bilinear")
        with torch.no_grad():
            mean, std = self.vae.encode(x)
            z = mean + std * torch.randn(mean.shape, device=mean.device, dtype=mean.dtype)
            z = (z - c.vae.shift_factor) * c.vae.scaling_factor
            z = z.unfold(2, 2, 2).unfold(3, 2, 2)  # b c h w p1 p2 -> b (c p1 p2) h w
            z = z.permute(0, 1, 4, 5, 2, 3).reshape(z.shape[0], -1, grid, grid).contiguous()
        with torch.autocast("cuda", dtype=torch.float32, enabled=images.is_cuda):
            h = self.mm_inv_projector.ln_pre(image_hidden)
            h = h.view(b, grid, grid, -1).permute(0, 3, 1, 2).contiguous()
            r = c.denoiser.repeats
            loss = self.mm_inv_projector.loss(
                h.repeat(r, 1, 1, 1).contiguous().float(), z.repeat(r, 1, 1, 1).contiguous().float()
            )
        loss = loss.float()
        valid = torch.ones(b * r, dtype=torch.bool, device=loss.device)
        return (loss.mean() * valid).sum() / (valid.sum() + 1e-6)
