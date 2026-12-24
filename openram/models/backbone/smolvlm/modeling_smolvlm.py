# Copied from transformers 4.57.6 (Apache-2.0): src/transformers/models/smolvlm/modeling_smolvlm.py (vision tower,
# connector; = models/idefics3/modeling_idefics3.py), models/llama/modeling_llama.py (the text model), the SDPA call of
# integrations/sdpa_attention.py and the 4D mask of modeling_attn_mask_utils.py `_prepare_4d_attention_mask`.
# Trimmed to what SmolVLA (lerobot v0.4.0, transformers 4.57.1: the same code) and SimVLA (transformers 4.57.6) run:
# square images without a patch mask, a text prefill without padding. Dropped: image splitting, the merge of image
# tokens into a chat prompt, KV cache, generation, the LM head, eager / flash attention.
"""SmolVLM vision-language network (`SmolVLMModel` / `Idefics3Model` without the LM head).

`embed_image(pixel_values)` = the references' `connector(vision_model(pixel_values).last_hidden_state)`: [N, 3, H, W]
in [-1, 1] (or any normalization the caller chose) -> [N, (H / 16)^2 / 16, 960]. `text_model(inputs_embeds)` = the
references' `text_model(inputs_embeds=...).last_hidden_state`: causal self-attention over the whole (unpadded) sequence,
then the final RMSNorm. SmolVLA uses the layers' weights with its own attention (models/smolvla).

Arithmetic notes (as the references): the vision attention goes through SDPA with an explicit all-zero float mask
[N, 1, L, L] (transformers builds one for any non-flash attention), which selects other kernels than no mask; the
patch position ids are computed in the pixel dtype; the text attention through SDPA with `is_causal=True` and
`enable_gqa=True` (no mask: transformers skips an all-ones mask), keys and values made contiguous as the (unused)
`DynamicCache.update` returns them. RoPE `inv_freq` is float32 as `from_pretrained` leaves it.
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from torch import nn

from openram.models.backbone.smolvlm.configuration_smolvlm import (
    SmolVLMConfig,
    SmolVLMTextConfig,
    SmolVLMVisionConfig,
)


# ---- vision tower -----------------------------------------------------------------------------------------------------
# Copied from transformers 4.57.6 models/smolvlm/modeling_smolvlm.py SmolVLMVisionEmbeddings (patch mask: all ones)
class VisionEmbeddings(nn.Module):
    def __init__(self, c: SmolVLMVisionConfig):
        super().__init__()
        self.patch_size = c.patch_size
        self.patch_embedding = nn.Conv2d(
            3, c.hidden_size, kernel_size=c.patch_size, stride=c.patch_size, padding="valid"
        )
        self.num_patches_per_side = c.image_size // c.patch_size
        self.position_embedding = nn.Embedding(self.num_patches_per_side**2, c.hidden_size)

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        batch_size, _, max_im_h, max_im_w = pixel_values.shape
        embeddings = self.patch_embedding(pixel_values).flatten(2).transpose(1, 2)
        max_nb_patches_h, max_nb_patches_w = max_im_h // self.patch_size, max_im_w // self.patch_size
        # SmolVLMVisionTransformer.forward's default mask
        patch_attention_mask = torch.ones(
            (batch_size, max_nb_patches_h, max_nb_patches_w), dtype=torch.bool, device=pixel_values.device
        )
        n = self.num_patches_per_side
        boundaries = torch.arange(1 / n, 1.0, 1 / n, device=pixel_values.device)
        position_ids = torch.full(
            size=(batch_size, max_nb_patches_h * max_nb_patches_w), fill_value=0, device=pixel_values.device
        )
        for batch_idx, p_attn_mask in enumerate(patch_attention_mask):
            nb_patches_h = p_attn_mask[:, 0].sum()
            nb_patches_w = p_attn_mask[0].sum()
            h_indices = torch.arange(int(nb_patches_h), device=position_ids.device, dtype=pixel_values.dtype)
            w_indices = torch.arange(int(nb_patches_w), device=position_ids.device, dtype=pixel_values.dtype)
            fractional_coords_h = h_indices / nb_patches_h * (1 - 1e-6)
            fractional_coords_w = w_indices / nb_patches_w * (1 - 1e-6)
            bucket_coords_h = torch.bucketize(fractional_coords_h, boundaries, right=True)
            bucket_coords_w = torch.bucketize(fractional_coords_w, boundaries, right=True)
            pos_ids = (bucket_coords_h[:, None] * n + bucket_coords_w).flatten()
            position_ids[batch_idx][p_attn_mask.view(-1)] = pos_ids
        return embeddings + self.position_embedding(position_ids)


# Copied from transformers 4.57.6 models/smolvlm/modeling_smolvlm.py SmolVLMVisionAttention (sdpa)
class VisionAttention(nn.Module):
    def __init__(self, c: SmolVLMVisionConfig):
        super().__init__()
        self.num_heads = c.num_heads
        self.head_dim = c.hidden_size // c.num_heads
        self.scale = self.head_dim**-0.5
        self.k_proj = nn.Linear(c.hidden_size, c.hidden_size)
        self.v_proj = nn.Linear(c.hidden_size, c.hidden_size)
        self.q_proj = nn.Linear(c.hidden_size, c.hidden_size)
        self.out_proj = nn.Linear(c.hidden_size, c.hidden_size)

    def forward(self, hidden_states: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        batch_size, seq_length, embed_dim = hidden_states.shape
        queries, keys, values = (
            proj(hidden_states).view(batch_size, seq_length, self.num_heads, self.head_dim).transpose(1, 2)
            for proj in (self.q_proj, self.k_proj, self.v_proj)
        )
        out = F.scaled_dot_product_attention(queries, keys, values, attn_mask=attention_mask, scale=self.scale)
        out = out.transpose(1, 2).contiguous().reshape(batch_size, seq_length, embed_dim).contiguous()
        return self.out_proj(out)


class VisionMLP(nn.Module):
    def __init__(self, c: SmolVLMVisionConfig):
        super().__init__()
        self.fc1 = nn.Linear(c.hidden_size, c.intermediate_size)
        self.fc2 = nn.Linear(c.intermediate_size, c.hidden_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(x), approximate="tanh"))  # gelu_pytorch_tanh


# Copied from transformers 4.57.6 models/smolvlm/modeling_smolvlm.py SmolVLMEncoderLayer
class VisionEncoderLayer(nn.Module):
    def __init__(self, c: SmolVLMVisionConfig):
        super().__init__()
        self.self_attn = VisionAttention(c)
        self.layer_norm1 = nn.LayerNorm(c.hidden_size, eps=c.layer_norm_eps)
        self.mlp = VisionMLP(c)
        self.layer_norm2 = nn.LayerNorm(c.hidden_size, eps=c.layer_norm_eps)

    def forward(self, hidden_states: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        hidden_states = hidden_states + self.self_attn(self.layer_norm1(hidden_states), attention_mask)
        return hidden_states + self.mlp(self.layer_norm2(hidden_states))


class VisionEncoder(nn.Module):
    def __init__(self, c: SmolVLMVisionConfig):
        super().__init__()
        self.layers = nn.ModuleList([VisionEncoderLayer(c) for _ in range(c.num_layers)])


# Copied from transformers 4.57.6 models/smolvlm/modeling_smolvlm.py SmolVLMVisionTransformer (no patch mask)
class VisionTransformer(nn.Module):
    def __init__(self, c: SmolVLMVisionConfig):
        super().__init__()
        self.embeddings = VisionEmbeddings(c)
        self.encoder = VisionEncoder(c)
        self.post_layernorm = nn.LayerNorm(c.hidden_size, eps=c.layer_norm_eps)

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        hidden_states = self.embeddings(pixel_values)
        # _prepare_4d_attention_mask of the all-ones patch mask: zeros [N, 1, L, L] in the hidden states' dtype
        n, length = hidden_states.shape[:2]
        mask = torch.zeros(n, 1, length, length, dtype=hidden_states.dtype, device=hidden_states.device)
        for layer in self.encoder.layers:
            hidden_states = layer(hidden_states, mask)
        return self.post_layernorm(hidden_states)


# Copied from transformers 4.57.6 models/smolvlm/modeling_smolvlm.py SmolVLMSimpleMLP
class ModalityProjection(nn.Module):
    def __init__(self, c: SmolVLMConfig):
        super().__init__()
        self.proj = nn.Linear(c.vision.hidden_size * c.scale_factor**2, c.text.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)


# Copied from transformers 4.57.6 models/smolvlm/modeling_smolvlm.py SmolVLMConnector
class Connector(nn.Module):
    def __init__(self, c: SmolVLMConfig):
        super().__init__()
        self.scale_factor = c.scale_factor
        self.modality_projection = ModalityProjection(c)

    def pixel_shuffle(self, x: torch.Tensor, scale_factor: int) -> torch.Tensor:
        bsz, seq, embed_dim = x.size()
        height = width = int(seq**0.5)
        x = x.view(bsz, height, width, embed_dim)
        x = x.view(bsz, height, int(width / scale_factor), embed_dim * scale_factor)
        x = x.permute(0, 2, 1, 3)
        x = x.reshape(bsz, int(width / scale_factor), int(height / scale_factor), embed_dim * (scale_factor**2))
        x = x.permute(0, 2, 1, 3)
        return x.reshape(bsz, int(seq / (scale_factor**2)), embed_dim * (scale_factor**2))

    def forward(self, image_hidden_states: torch.Tensor) -> torch.Tensor:
        return self.modality_projection(self.pixel_shuffle(image_hidden_states, self.scale_factor))


# ---- text model (Llama) -------------------------------------------------------------------------------------------------
# Copied from transformers 4.57.6 models/llama/modeling_llama.py LlamaRMSNorm
class RMSNorm(nn.Module):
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


# Copied from transformers 4.57.6 models/llama/modeling_llama.py LlamaRotaryEmbedding (default rope, scaling 1.0;
# inv_freq from modeling_rope_utils.py _compute_default_rope_parameters)
class RotaryEmbedding(nn.Module):
    inv_freq: torch.Tensor

    def __init__(self, c: SmolVLMTextConfig):
        super().__init__()
        dim = c.head_dim
        inv_freq = 1.0 / (c.rope_theta ** (torch.arange(0, dim, 2, dtype=torch.int64).to(dtype=torch.float) / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    @torch.no_grad()
    def forward(self, x: torch.Tensor, position_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        inv_freq_expanded = self.inv_freq[None, :, None].float().expand(position_ids.shape[0], -1, 1).to(x.device)
        position_ids_expanded = position_ids[:, None, :].float()
        device_type = x.device.type if x.device.type != "mps" else "cpu"
        with torch.autocast(device_type=device_type, enabled=False):  # Force float32
            freqs = (inv_freq_expanded.float() @ position_ids_expanded.float()).transpose(1, 2)
            emb = torch.cat((freqs, freqs), dim=-1)
            cos, sin = emb.cos(), emb.sin()
        return cos.to(dtype=x.dtype), sin.to(dtype=x.dtype)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


# Copied from transformers 4.57.6 models/llama/modeling_llama.py LlamaAttention (sdpa). `mask` [B, 1, Q, K] bool
# (True = attend, `create_causal_mask`: None when nothing is padded, then SDPA's is_causal for Q > 1 as transformers);
# `cache` a per-layer [k, v] list appended as DynamicCache.update does.
class TextAttention(nn.Module):
    def __init__(self, c: SmolVLMTextConfig):
        super().__init__()
        self.head_dim = c.head_dim
        self.scaling = self.head_dim**-0.5
        self.groups = c.num_heads // c.num_kv_heads
        self.q_proj = nn.Linear(c.hidden_size, c.num_heads * c.head_dim, bias=False)
        self.k_proj = nn.Linear(c.hidden_size, c.num_kv_heads * c.head_dim, bias=False)
        self.v_proj = nn.Linear(c.hidden_size, c.num_kv_heads * c.head_dim, bias=False)
        self.o_proj = nn.Linear(c.num_heads * c.head_dim, c.hidden_size, bias=False)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        mask: torch.Tensor | None = None,
        cache: list[torch.Tensor] | None = None,
    ):
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)
        q = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        k = self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        v = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        cos, sin = (t.unsqueeze(1) for t in position_embeddings)
        q, k = (q * cos) + (rotate_half(q) * sin), (k * cos) + (rotate_half(k) * sin)
        if cache is not None and cache:
            k, v = torch.cat([cache[0], k], dim=-2), torch.cat([cache[1], v], dim=-2)
        k, v = k.contiguous(), v.contiguous()  # what DynamicCache.update returns (torch.cat onto an empty cache)
        if cache is not None:
            cache[:] = [k, v]
        causal = mask is None and q.shape[2] > 1
        if mask is None:  # transformers' `use_gqa_in_sdpa`: enable_gqa without a mask, `repeat_kv` with one
            out = F.scaled_dot_product_attention(q, k, v, scale=self.scaling, is_causal=causal, enable_gqa=True)
        else:
            b, kv, n, d = k.shape
            k = k[:, :, None].expand(b, kv, self.groups, n, d).reshape(b, kv * self.groups, n, d)
            v = v[:, :, None].expand(b, kv, self.groups, n, d).reshape(b, kv * self.groups, n, d)
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=self.scaling, is_causal=False)
        return self.o_proj(out.transpose(1, 2).contiguous().reshape(*input_shape, -1).contiguous())


# Copied from transformers 4.57.6 models/llama/modeling_llama.py LlamaMLP (silu)
class TextMLP(nn.Module):
    def __init__(self, c: SmolVLMTextConfig):
        super().__init__()
        self.gate_proj = nn.Linear(c.hidden_size, c.intermediate_size, bias=False)
        self.up_proj = nn.Linear(c.hidden_size, c.intermediate_size, bias=False)
        self.down_proj = nn.Linear(c.intermediate_size, c.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


# Copied from transformers 4.57.6 models/llama/modeling_llama.py LlamaDecoderLayer
class DecoderLayer(nn.Module):
    def __init__(self, c: SmolVLMTextConfig):
        super().__init__()
        self.self_attn = TextAttention(c)
        self.mlp = TextMLP(c)
        self.input_layernorm = RMSNorm(c.hidden_size, eps=c.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(c.hidden_size, eps=c.rms_norm_eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        mask: torch.Tensor | None = None,
        cache: list[torch.Tensor] | None = None,
    ):
        residual = hidden_states
        hidden_states = residual + self.self_attn(
            self.input_layernorm(hidden_states), position_embeddings, mask, cache
        )
        residual = hidden_states
        return residual + self.mlp(self.post_attention_layernorm(hidden_states))


# Copied from transformers 4.57.6 models/llama/modeling_llama.py LlamaModel
class TextModel(nn.Module):
    def __init__(self, c: SmolVLMTextConfig):
        super().__init__()
        self.embed_tokens = nn.Embedding(c.vocab_size, c.hidden_size, c.pad_token_id)
        self.layers = nn.ModuleList([DecoderLayer(c) for _ in range(c.num_layers)])
        self.norm = RMSNorm(c.hidden_size, eps=c.rms_norm_eps)
        self.rotary_emb = RotaryEmbedding(c)

    def forward(
        self,
        inputs_embeds: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        cache: list[list[torch.Tensor]] | None = None,
        offset: int = 0,
        position_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """[B, L, hidden] -> the last hidden state after the final norm (causal). No `attention_mask`: no padding,
        positions 0..L-1 (SmolVLA). With one ([B, offset + L], 0 = padding): transformers' `create_causal_mask` — a
        [B, 1, L, offset + L] bool SDPA mask, skipped (None) when nothing is padded; positions follow `offset` (the
        tokens already in `cache`, one [k, v] list per layer). `position_ids` [B, L] overrides the offset positions
        (left-padded batched decoding: each row's positions count its real tokens)."""
        q = inputs_embeds.shape[1]
        if position_ids is None:
            position_ids = torch.arange(offset, offset + q, device=inputs_embeds.device).unsqueeze(0)
        position_embeddings = self.rotary_emb(inputs_embeds, position_ids)
        mask = None
        if attention_mask is not None and not bool(attention_mask.all()):
            kv = torch.arange(attention_mask.shape[1], device=inputs_embeds.device)
            causal = kv[None, :] <= (offset + torch.arange(q, device=inputs_embeds.device))[:, None]
            mask = causal[None, None] & attention_mask[:, None, None, :].bool()
            # transformers' `unmask_unattended`: a row with no attendable key (a left-padding query, whose output is
            # never read) attends everything instead of feeding SDPA an all-masked row, which would be NaN
            mask = mask | ~mask.any(dim=-1, keepdim=True)
        hidden_states = inputs_embeds
        for i, layer in enumerate(self.layers):
            hidden_states = layer(hidden_states, position_embeddings, mask, None if cache is None else cache[i])
        return self.norm(hidden_states)


class SmolVLMModel(nn.Module):
    """Tensor names = the checkpoint's without the leading `model.` (`vision_model.*`, `connector.*`, `text_model.*`)."""

    def __init__(self, config: SmolVLMConfig):
        super().__init__()
        self.config = config
        self.vision_model = VisionTransformer(config.vision)
        self.connector = Connector(config)
        self.text_model = TextModel(config.text)

    def embed_image(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """[N, 3, H, W] -> [N, (H / patch)^2 / scale_factor^2, text hidden]."""
        return self.connector(self.vision_model(pixel_values))


def load_smolvlm(model_dir: str | Path, config: SmolVLMConfig | None = None) -> SmolVLMModel:
    """An HF SmolVLM folder's `model.safetensors` (dtype as stored) in a `SmolVLMModel` built on the meta device (strict,
    `lm_head` dropped); RoPE `inv_freq` computed on the CPU in float32, as `from_pretrained` does."""
    config = config or SmolVLMConfig()
    sd = load_file(str(Path(model_dir) / "model.safetensors"))
    sd = {k.removeprefix("model."): v for k, v in sd.items() if k != "lm_head.weight"}
    with torch.device("meta"):
        model = SmolVLMModel(config)
    model.load_state_dict(sd, strict=True, assign=True)
    model.text_model.rotary_emb = RotaryEmbedding(config.text)
    return model.eval()
