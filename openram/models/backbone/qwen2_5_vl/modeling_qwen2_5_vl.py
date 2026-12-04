# Copied from transformers (Apache-2.0) models/qwen2_5_vl/modeling_qwen2_5_vl.py: the "sdpa" path is 4.51.3's (SDPA
# with a block mask in the vision tower, SDPA with the 4D causal mask and a dynamic KV cache in the decoder: VLA-0's
# reference), the "flash_attention_2" path 4.57.0's (integrations/flash_attention.py + modeling_flash_attention_utils.py:
# StarVLA's reference). Both are otherwise the same network (checked line by line: norms, rotary tables, window index,
# merger, mRoPE, rope index for images). Trimmed: video, sliding windows, eager attention, dropout, rope scaling.
"""Qwen2.5-VL vision-language network (VLA-0, StarVLA's Qwen2.5 frameworks).

`VisionTransformer` (the `visual` tower: patch embed, window / full attention blocks, 2x2 merger, outputs in the
image-token order) and `TextModel` (the Qwen2 decoder with mRoPE). `TextModel.forward` returns the normed last hidden
state, or with `output_hidden_states` what transformers 4.57.0's `hidden_states` is: `num_layers + 1` tensors, the
input embeddings, the outputs of layers 0..n-2 and the **normed** output of the last layer (Qwen2.5-VL records the
final norm's output; Qwen3-VL does not). `Qwen2_5VLModel` = both + the image-feature scatter + the 3D rope index, as
`Qwen2_5_VLModel.forward` runs a prefill.

Flash attention (4.57.0): the vision tower calls `flash_attn_varlen_func` over the images' `cu_seqlens` (windows or
whole images); the decoder unpads a padded batch and calls `flash_attn_varlen_func`, else `flash_attn_func` (Qwen2.5-VL
passes no text position ids, so no "packed" detection, unlike Qwen3-VL). RoPE `inv_freq` buffers are float32 as
`from_pretrained` leaves them (a later `.to(torch.bfloat16)` rounds them, as StarVLA's eval does).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from torch import nn

from openram.models.backbone.qwen2_5_vl.configuration_qwen2_5_vl import (
    Qwen2_5VLConfig,
    Qwen2_5VLTextConfig,
    Qwen2_5VLVisionConfig,
)


# Copied from transformers 4.51.3 models/qwen2_5_vl/modeling_qwen2_5_vl.py Qwen2RMSNorm
class RMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * hidden_states.to(input_dtype)


# Copied from transformers 4.51.3 models/qwen2_5_vl/modeling_qwen2_5_vl.py Qwen2_5_VLMLP (vision, bias) / Qwen2MLP
class MLP(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int, bias: bool):
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=bias)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=bias)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def flash_deterministic() -> bool:
    """flash-attn's deterministic backward, as transformers 4.57 `_flash_attention_forward` sets it by default."""
    return os.getenv("FLASH_ATTENTION_DETERMINISTIC", "0") == "1"


# ---- vision tower -----------------------------------------------------------------------------------------------------
# Copied from transformers 4.51.3 models/qwen2_5_vl/modeling_qwen2_5_vl.py Qwen2_5_VisionPatchEmbed
class PatchEmbed(nn.Module):
    def __init__(self, c: Qwen2_5VLVisionConfig):
        super().__init__()
        self.c = c
        k = (c.temporal_patch_size, c.patch_size, c.patch_size)
        self.proj = nn.Conv3d(3, c.hidden_size, kernel_size=k, stride=k, bias=False)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        c = self.c
        hidden_states = hidden_states.view(-1, 3, c.temporal_patch_size, c.patch_size, c.patch_size)
        return self.proj(hidden_states.to(dtype=self.proj.weight.dtype)).view(-1, c.hidden_size)


# Copied from transformers 4.51.3 models/qwen2_5_vl/modeling_qwen2_5_vl.py Qwen2_5_VisionRotaryEmbedding
class VisionRotaryEmbedding(nn.Module):
    inv_freq: torch.Tensor

    def __init__(self, dim: int, theta: float = 10000.0):
        super().__init__()
        inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float) / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, seqlen: int) -> torch.Tensor:
        seq = torch.arange(seqlen, device=self.inv_freq.device, dtype=self.inv_freq.dtype)
        return torch.outer(seq, self.inv_freq)


# Copied from transformers 4.51.3 models/qwen2_5_vl/modeling_qwen2_5_vl.py apply_rotary_pos_emb_vision
def apply_rotary_pos_emb_vision(q, k, cos, sin):
    orig_q_dtype, orig_k_dtype = q.dtype, k.dtype
    q, k = q.float(), k.float()
    cos, sin = cos.unsqueeze(-2).float(), sin.unsqueeze(-2).float()
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed.to(orig_q_dtype), k_embed.to(orig_k_dtype)


# Copied from transformers 4.51.3 models/qwen2_5_vl/modeling_qwen2_5_vl.py Qwen2_5_VLVisionSdpaAttention ("sdpa") and
# 4.57.0 Qwen2_5_VLVisionAttention's flash_attention_2 branch (varlen over cu_seqlens)
class VisionAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int, attn_implementation: str):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.attn_implementation = attn_implementation
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim)

    def forward(self, hidden_states, cu_seqlens, position_embeddings):
        seq_length = hidden_states.shape[0]
        q, k, v = self.qkv(hidden_states).reshape(seq_length, 3, self.num_heads, -1).permute(1, 0, 2, 3).unbind(0)
        cos, sin = position_embeddings
        q, k = apply_rotary_pos_emb_vision(q, k, cos, sin)
        if self.attn_implementation == "flash_attention_2":
            from flash_attn import flash_attn_varlen_func  # pyright: ignore[reportMissingImports]

            max_seqlen = int((cu_seqlens[1:] - cu_seqlens[:-1]).max())
            out = flash_attn_varlen_func(
                q, k, v, cu_seqlens, cu_seqlens, max_seqlen, max_seqlen, dropout_p=0.0,
                softmax_scale=self.head_dim**-0.5, deterministic=flash_deterministic(),
            )  # fmt: skip
            return self.proj(out.reshape(seq_length, -1).contiguous())
        attention_mask = torch.zeros([1, seq_length, seq_length], device=q.device, dtype=torch.bool)
        for i in range(1, len(cu_seqlens)):
            attention_mask[..., cu_seqlens[i - 1] : cu_seqlens[i], cu_seqlens[i - 1] : cu_seqlens[i]] = True
        q, k, v = q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1)
        attn_output = F.scaled_dot_product_attention(
            q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0), attention_mask, dropout_p=0.0
        )
        attn_output = attn_output.squeeze(0).transpose(0, 1).reshape(seq_length, -1)
        return self.proj(attn_output)


# Copied from transformers 4.51.3 models/qwen2_5_vl/modeling_qwen2_5_vl.py Qwen2_5_VLVisionBlock
class VisionBlock(nn.Module):
    def __init__(self, c: Qwen2_5VLVisionConfig, attn_implementation: str):
        super().__init__()
        self.norm1 = RMSNorm(c.hidden_size, eps=1e-6)
        self.norm2 = RMSNorm(c.hidden_size, eps=1e-6)
        self.attn = VisionAttention(c.hidden_size, c.num_heads, attn_implementation)
        self.mlp = MLP(c.hidden_size, c.intermediate_size, bias=True)

    def forward(self, hidden_states, cu_seqlens, position_embeddings):
        hidden_states = hidden_states + self.attn(self.norm1(hidden_states), cu_seqlens, position_embeddings)
        return hidden_states + self.mlp(self.norm2(hidden_states))


# Copied from transformers 4.51.3 models/qwen2_5_vl/modeling_qwen2_5_vl.py Qwen2_5_VLPatchMerger
class PatchMerger(nn.Module):
    def __init__(self, dim: int, context_dim: int, spatial_merge_size: int):
        super().__init__()
        self.hidden_size = context_dim * (spatial_merge_size**2)
        self.ln_q = RMSNorm(context_dim, eps=1e-6)
        self.mlp = nn.Sequential(
            nn.Linear(self.hidden_size, self.hidden_size), nn.GELU(), nn.Linear(self.hidden_size, dim)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mlp(self.ln_q(x).view(-1, self.hidden_size))


# Copied from transformers 4.51.3 models/qwen2_5_vl/modeling_qwen2_5_vl.py Qwen2_5_VisionTransformerPretrainedModel
class VisionTransformer(nn.Module):
    def __init__(self, c: Qwen2_5VLVisionConfig, attn_implementation: str):
        super().__init__()
        self.c = c
        self.spatial_merge_unit = c.spatial_merge_size * c.spatial_merge_size
        self.patch_embed = PatchEmbed(c)
        self.rotary_pos_emb = VisionRotaryEmbedding(c.hidden_size // c.num_heads // 2)
        self.blocks = nn.ModuleList([VisionBlock(c, attn_implementation) for _ in range(c.depth)])
        self.merger = PatchMerger(c.out_hidden_size, c.hidden_size, c.spatial_merge_size)

    def rot_pos_emb(self, grid_thw: torch.Tensor) -> torch.Tensor:
        m = self.c.spatial_merge_size
        pos_ids = []
        for t, h, w in grid_thw.tolist():  # (python ints: the same index arithmetic as the 0-dim tensors)
            hpos_ids = torch.arange(h).unsqueeze(1).expand(-1, w)
            hpos_ids = hpos_ids.reshape(h // m, m, w // m, m).permute(0, 2, 1, 3).flatten()
            wpos_ids = torch.arange(w).unsqueeze(0).expand(h, -1)
            wpos_ids = wpos_ids.reshape(h // m, m, w // m, m).permute(0, 2, 1, 3).flatten()
            pos_ids.append(torch.stack([hpos_ids, wpos_ids], dim=-1).repeat(t, 1))
        pos_ids = torch.cat(pos_ids, dim=0)
        rotary_pos_emb_full = self.rotary_pos_emb(int(grid_thw[:, 1:].max()))
        return rotary_pos_emb_full[pos_ids].flatten(1)

    def get_window_index(self, grid_thw: torch.Tensor) -> tuple[torch.Tensor, list[int]]:
        window_index: list = []
        cu_window_seqlens: list = [0]
        window_index_id = 0
        ws = self.c.window_size // self.c.spatial_merge_size // self.c.patch_size
        for grid_t, grid_h, grid_w in grid_thw.tolist():
            llm_grid_h, llm_grid_w = grid_h // self.c.spatial_merge_size, grid_w // self.c.spatial_merge_size
            index = torch.arange(grid_t * llm_grid_h * llm_grid_w).reshape(grid_t, llm_grid_h, llm_grid_w)
            pad_h = ws - llm_grid_h % ws
            pad_w = ws - llm_grid_w % ws
            num_windows_h = (llm_grid_h + pad_h) // ws
            num_windows_w = (llm_grid_w + pad_w) // ws
            index_padded = F.pad(index, (0, pad_w, 0, pad_h), "constant", -100)
            index_padded = index_padded.reshape(grid_t, num_windows_h, ws, num_windows_w, ws)
            index_padded = index_padded.permute(0, 1, 3, 2, 4).reshape(grid_t, num_windows_h * num_windows_w, ws, ws)
            seqlens = (index_padded != -100).sum([2, 3]).reshape(-1)
            index_padded = index_padded.reshape(-1)
            index_new = index_padded[index_padded != -100]
            window_index.append(index_new + window_index_id)
            cu_seqlens_tmp = seqlens.cumsum(0) * self.spatial_merge_unit + cu_window_seqlens[-1]
            cu_window_seqlens.extend(cu_seqlens_tmp.tolist())
            window_index_id += grid_t * llm_grid_h * llm_grid_w
        return torch.cat(window_index, dim=0), cu_window_seqlens

    def forward(self, hidden_states: torch.Tensor, grid_thw: torch.Tensor) -> torch.Tensor:
        hidden_states = self.patch_embed(hidden_states)
        rotary_pos_emb = self.rot_pos_emb(grid_thw)
        window_index, cu_window_seqlens_list = self.get_window_index(grid_thw)
        cu_window_seqlens = torch.tensor(cu_window_seqlens_list, device=hidden_states.device, dtype=torch.int32)
        cu_window_seqlens = torch.unique_consecutive(cu_window_seqlens)
        seq_len, _ = hidden_states.size()
        u = self.spatial_merge_unit
        hidden_states = hidden_states.reshape(seq_len // u, u, -1)[window_index, :, :].reshape(seq_len, -1)
        rotary_pos_emb = rotary_pos_emb.reshape(seq_len // u, u, -1)[window_index, :, :].reshape(seq_len, -1)
        emb = torch.cat((rotary_pos_emb, rotary_pos_emb), dim=-1)
        position_embeddings = (emb.cos(), emb.sin())
        cu_seqlens = torch.repeat_interleave(grid_thw[:, 1] * grid_thw[:, 2], grid_thw[:, 0]).cumsum(
            dim=0, dtype=torch.int32
        )
        cu_seqlens = F.pad(cu_seqlens, (1, 0), value=0)
        for layer_num, blk in enumerate(self.blocks):
            cu = cu_seqlens if layer_num in self.c.fullatt_blocks else cu_window_seqlens
            hidden_states = blk(hidden_states, cu, position_embeddings)
        hidden_states = self.merger(hidden_states)
        return hidden_states[torch.argsort(window_index), :]


# ---- language model ---------------------------------------------------------------------------------------------------
# Copied from transformers 4.51.3 models/qwen2_5_vl/modeling_qwen2_5_vl.py Qwen2_5_VLRotaryEmbedding (default rope)
class TextRotaryEmbedding(nn.Module):
    inv_freq: torch.Tensor

    def __init__(self, c: Qwen2_5VLTextConfig):
        super().__init__()
        dim = c.hidden_size // c.num_heads
        inv_freq = 1.0 / (c.rope_theta ** (torch.arange(0, dim, 2, dtype=torch.int64).float() / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    @torch.no_grad()
    def forward(self, x: torch.Tensor, position_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        inv_freq_expanded = self.inv_freq[None, None, :, None].float().expand(3, position_ids.shape[1], -1, 1)
        position_ids_expanded = position_ids[:, :, None, :].float()
        device_type = x.device.type if x.device.type != "mps" else "cpu"
        with torch.autocast(device_type=device_type, enabled=False):
            freqs = (inv_freq_expanded.float() @ position_ids_expanded.float()).transpose(2, 3)
            emb = torch.cat((freqs, freqs), dim=-1)
            cos, sin = emb.cos() * 1.0, emb.sin() * 1.0
        return cos.to(dtype=x.dtype), sin.to(dtype=x.dtype)


# Copied from transformers 4.51.3 models/qwen2_5_vl/modeling_qwen2_5_vl.py apply_multimodal_rotary_pos_emb
def apply_multimodal_rotary_pos_emb(q, k, cos, sin, mrope_section):
    mrope_section = list(mrope_section) * 2
    cos = torch.cat([m[i % 3] for i, m in enumerate(cos.split(mrope_section, dim=-1))], dim=-1).unsqueeze(1)
    sin = torch.cat([m[i % 3] for i, m in enumerate(sin.split(mrope_section, dim=-1))], dim=-1).unsqueeze(1)
    return (q * cos) + (rotate_half(q) * sin), (k * cos) + (rotate_half(k) * sin)


# Copied from transformers 4.51.3 models/qwen2_5_vl/modeling_qwen2_5_vl.py repeat_kv
def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    batch, num_key_value_heads, slen, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
    return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)


def flash_unpad_args(attention_mask: torch.Tensor | None) -> tuple | None:
    """How transformers 4.57.0 calls flash attention in the Qwen2.5-VL decoder (computed once instead of per layer):
    a padded batch -> (token indices, cu_seqlens, max_seqlen) for unpadding; otherwise None (`flash_attn_func`).
    Copied from transformers 4.57.0 modeling_flash_attention_utils.py _get_unpad_data."""
    if attention_mask is None or attention_mask.all():
        return None
    mask = attention_mask.bool()
    seqlens_in_batch = mask.sum(dim=-1, dtype=torch.int32)
    indices = torch.nonzero(mask.flatten(), as_tuple=False).flatten()
    cu_seqlens = F.pad(torch.cumsum(seqlens_in_batch, dim=0, dtype=torch.int32), (1, 0))
    return indices, cu_seqlens, int(seqlens_in_batch.max().item())


def flash_text_attention(q, k, v, varlen: tuple | None, scale: float) -> torch.Tensor:
    """[B, heads, L, head_dim] q / k / v -> [B, L, heads, head_dim]. Copied from transformers 4.57.0
    modeling_flash_attention_utils.py _flash_attention_forward (+ _upad_input, flash_attn.bert_padding.pad_input)."""
    from flash_attn import flash_attn_func, flash_attn_varlen_func  # pyright: ignore[reportMissingImports]

    q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
    kw: dict[str, Any] = {
        "dropout_p": 0.0,
        "softmax_scale": scale,
        "causal": True,
        "deterministic": flash_deterministic(),
    }
    if varlen is None:
        return flash_attn_func(q, k, v, **kw)
    indices, cu_seqlens, max_seqlen = varlen
    b, n = q.shape[:2]
    q, k, v = (t.reshape(-1, *t.shape[2:])[indices] for t in (q, k, v))
    out = flash_attn_varlen_func(q, k, v, cu_seqlens, cu_seqlens, max_seqlen, max_seqlen, **kw)
    padded = torch.zeros(b * n, *out.shape[1:], device=out.device, dtype=out.dtype)
    padded[indices] = out
    return padded.view(b, n, *out.shape[1:])


# Copied from transformers 4.51.3 models/qwen2_5_vl/modeling_qwen2_5_vl.py Qwen2_5_VLSdpaAttention (the KV cache is a
# list of [key, value] per layer, extended by concatenation like DynamicCache.update) and 4.57.0 Qwen2_5_VLAttention
# with flash_attention_2 (DynamicCache.update's concatenation, then flash attention over the whole cache)
class Attention(nn.Module):
    def __init__(self, c: Qwen2_5VLTextConfig, attn_implementation: str):
        super().__init__()
        self.c = c
        self.attn_implementation = attn_implementation
        self.head_dim = c.hidden_size // c.num_heads
        self.num_key_value_groups = c.num_heads // c.num_kv_heads
        self.q_proj = nn.Linear(c.hidden_size, c.num_heads * self.head_dim, bias=True)
        self.k_proj = nn.Linear(c.hidden_size, c.num_kv_heads * self.head_dim, bias=True)
        self.v_proj = nn.Linear(c.hidden_size, c.num_kv_heads * self.head_dim, bias=True)
        self.o_proj = nn.Linear(c.num_heads * self.head_dim, c.hidden_size, bias=False)

    def forward(self, hidden_states, attention_mask, position_embeddings, cache: list | None):
        """`attention_mask`: the 4D additive mask or None ("sdpa"), the unpadding arguments or None (flash)."""
        bsz, q_len, _ = hidden_states.size()
        query_states = self.q_proj(hidden_states).view(bsz, q_len, -1, self.head_dim).transpose(1, 2)
        key_states = self.k_proj(hidden_states).view(bsz, q_len, -1, self.head_dim).transpose(1, 2)
        value_states = self.v_proj(hidden_states).view(bsz, q_len, -1, self.head_dim).transpose(1, 2)
        cos, sin = position_embeddings
        query_states, key_states = apply_multimodal_rotary_pos_emb(
            query_states, key_states, cos, sin, self.c.mrope_section
        )
        if cache is not None:
            if cache:
                key_states = torch.cat([cache[0], key_states], dim=-2)
                value_states = torch.cat([cache[1], value_states], dim=-2)
            cache[:] = [key_states, value_states]
        if self.attn_implementation == "flash_attention_2":  # (a decode step: causal = bottom-right aligned)
            out = flash_text_attention(query_states, key_states, value_states, attention_mask, self.head_dim**-0.5)
            return self.o_proj(out.reshape(bsz, q_len, -1).contiguous())
        key_states = repeat_kv(key_states, self.num_key_value_groups)
        value_states = repeat_kv(value_states, self.num_key_value_groups)
        causal_mask = attention_mask
        if attention_mask is not None:
            causal_mask = attention_mask[:, :, :, : key_states.shape[-2]]
        if query_states.device.type == "cuda" and attention_mask is not None:
            query_states = query_states.contiguous()
            key_states = key_states.contiguous()
            value_states = value_states.contiguous()
        is_causal = bool(causal_mask is None and q_len > 1)
        attn_output = F.scaled_dot_product_attention(
            query_states, key_states, value_states, attn_mask=causal_mask, dropout_p=0.0, is_causal=is_causal
        )
        attn_output = attn_output.transpose(1, 2).contiguous().view(bsz, q_len, self.c.hidden_size)
        return self.o_proj(attn_output)


# Copied from transformers 4.51.3 models/qwen2_5_vl/modeling_qwen2_5_vl.py Qwen2_5_VLDecoderLayer
class DecoderLayer(nn.Module):
    def __init__(self, c: Qwen2_5VLTextConfig, attn_implementation: str):
        super().__init__()
        self.self_attn = Attention(c, attn_implementation)
        self.mlp = MLP(c.hidden_size, c.intermediate_size, bias=False)
        self.input_layernorm = RMSNorm(c.hidden_size, eps=c.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(c.hidden_size, eps=c.rms_norm_eps)

    def forward(self, hidden_states, attention_mask, position_embeddings, cache):
        residual = hidden_states
        hidden_states = self.self_attn(self.input_layernorm(hidden_states), attention_mask, position_embeddings, cache)
        hidden_states = residual + hidden_states
        residual = hidden_states
        return residual + self.mlp(self.post_attention_layernorm(hidden_states))


# Copied from transformers 4.51.3 models/qwen2_5_vl/modeling_qwen2_5_vl.py Qwen2_5_VLModel (SDPA, DynamicCache) and
# 4.57.0 Qwen2_5_VLTextModel (flash_attention_2, `output_hidden_states`)
class TextModel(nn.Module):
    def __init__(self, c: Qwen2_5VLTextConfig, attn_implementation: str):
        super().__init__()
        self.attn_implementation = attn_implementation
        self.embed_tokens = nn.Embedding(c.vocab_size, c.hidden_size)
        self.layers = nn.ModuleList([DecoderLayer(c, attn_implementation) for _ in range(c.num_layers)])
        self.norm = RMSNorm(c.hidden_size, eps=c.rms_norm_eps)
        self.rotary_emb = TextRotaryEmbedding(c)

    def forward(
        self,
        inputs_embeds: torch.Tensor,
        position_ids: torch.Tensor,
        attention_mask: torch.Tensor | None,
        cache: list | None = None,
        past: int = 0,
        output_hidden_states: bool = False,
    ) -> Any:
        """`attention_mask`: [B, past + L] (1 = keep) or None; `cache`: [[k, v] per layer] (filled in place; flash:
        unpadded batches only) or None. Returns the normed last hidden state, or the 4.57 `hidden_states` tuple (module
        docstring)."""
        if self.attn_implementation == "flash_attention_2":
            mask = flash_unpad_args(attention_mask)
            if mask is not None and cache is not None:
                raise ValueError("flash attention with a KV cache: padded batches are not implemented")
        else:
            mask = causal_mask(attention_mask, inputs_embeds, past, self.training)
        position_embeddings = self.rotary_emb(inputs_embeds, position_ids)
        hidden_states = inputs_embeds
        all_hidden_states = []
        for i, layer in enumerate(self.layers):
            all_hidden_states.append(hidden_states)
            hidden_states = layer(hidden_states, mask, position_embeddings, None if cache is None else cache[i])
        hidden_states = self.norm(hidden_states)
        return (*all_hidden_states, hidden_states) if output_hidden_states else hidden_states


def causal_mask(attention_mask, inputs_embeds, past: int, training: bool) -> torch.Tensor | None:
    """`Qwen2_5_VLModel._update_causal_mask` for SDPA with a dynamic cache (transformers 4.51.3; the config's sliding
    window, 32768, never applies at these lengths): None (SDPA's own causal flag) when nothing is masked, else the
    additive 4D mask."""
    q_len = inputs_embeds.shape[1]
    # Copied from transformers 4.51.3 modeling_attn_mask_utils.py AttentionMaskConverter._ignore_causal_mask_sdpa
    if (attention_mask is None or torch.all(attention_mask == 1)) and (q_len == 1 or past == 0):
        return None
    # Copied from transformers 4.51.3 models/qwen2_5_vl/modeling_qwen2_5_vl.py
    # Qwen2_5_VLModel._prepare_4d_causal_attention_mask_with_cache_position
    dtype, device = inputs_embeds.dtype, inputs_embeds.device
    min_dtype = torch.finfo(dtype).min
    target_length = attention_mask.shape[-1] if attention_mask is not None else past + q_len + 1
    cache_position = torch.arange(past, past + q_len, device=device)
    mask = torch.full((q_len, target_length), fill_value=min_dtype, dtype=dtype, device=device)
    mask *= torch.arange(target_length, device=device) > cache_position.reshape(-1, 1)
    mask = mask[None, None, :, :].expand(inputs_embeds.shape[0], 1, -1, -1)
    if attention_mask is not None:
        mask = mask.clone()
        mask_length = attention_mask.shape[-1]
        padding_mask = (mask[:, :, :, :mask_length] + attention_mask[:, None, None, :].to(device)) == 0
        mask[:, :, :, :mask_length] = mask[:, :, :, :mask_length].masked_fill(padding_mask, min_dtype)
        if device.type in ("cuda", "xpu"):  # AttentionMaskConverter._unmask_unattended
            mask = mask.mul(~torch.all(mask == min_dtype, dim=-1, keepdim=True))
    return mask


# Copied from transformers 4.51.3 models/qwen2_5_vl/modeling_qwen2_5_vl.py Qwen2_5_VLForConditionalGeneration
# .get_rope_index (images only, no video; = 4.57.0's for images)
def get_rope_index(
    input_ids: torch.Tensor,
    image_grid_thw: torch.Tensor,
    attention_mask: torch.Tensor,
    spatial_merge_size: int,
    image_token_id: int,
    vision_start_token_id: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """3D (time, height, width) position ids [3, B, L] and the per-sample offset of the next text position."""
    m = spatial_merge_size
    position_ids = torch.ones(3, *input_ids.shape, dtype=input_ids.dtype, device=input_ids.device)
    attention_mask = attention_mask.to(input_ids.device)
    deltas, image_index = [], 0
    for i, ids in enumerate(input_ids):
        ids = ids[attention_mask[i] == 1]
        vision_start_indices = torch.argwhere(ids == vision_start_token_id).squeeze(1)
        image_nums = (ids[vision_start_indices + 1] == image_token_id).sum()
        tokens = ids.tolist()
        llm_pos_ids_list: list = []
        st = 0
        for _ in range(image_nums):
            ed = tokens.index(image_token_id, st)
            t, h, w = image_grid_thw[image_index]
            image_index += 1
            llm_grid_t, llm_grid_h, llm_grid_w = int(t), int(h) // m, int(w) // m
            text_len = ed - st
            st_idx = llm_pos_ids_list[-1].max() + 1 if len(llm_pos_ids_list) > 0 else 0
            llm_pos_ids_list.append(torch.arange(text_len).view(1, -1).expand(3, -1) + st_idx)
            t_index = torch.zeros(
                llm_grid_t * llm_grid_h * llm_grid_w, dtype=torch.long
            )  # images: second_per_grid_t 0
            h_index = torch.arange(llm_grid_h).view(1, -1, 1).expand(llm_grid_t, -1, llm_grid_w).flatten()
            w_index = torch.arange(llm_grid_w).view(1, 1, -1).expand(llm_grid_t, llm_grid_h, -1).flatten()
            llm_pos_ids_list.append(torch.stack([t_index, h_index, w_index]) + text_len + st_idx)
            st = ed + llm_grid_t * llm_grid_h * llm_grid_w
        if st < len(tokens):
            st_idx = llm_pos_ids_list[-1].max() + 1 if len(llm_pos_ids_list) > 0 else 0
            llm_pos_ids_list.append(torch.arange(len(tokens) - st).view(1, -1).expand(3, -1) + st_idx)
        llm_positions = torch.cat(llm_pos_ids_list, dim=1).reshape(3, -1)
        position_ids[..., i, attention_mask[i] == 1] = llm_positions.to(position_ids.device)
        deltas.append(llm_positions.max() + 1 - len(input_ids[i]))
    return position_ids, torch.tensor(deltas, device=input_ids.device).unsqueeze(1)


# Copied from transformers 4.57.0 models/qwen2_5_vl/modeling_qwen2_5_vl.py Qwen2_5_VLModel (images, prefill)
class Qwen2_5VLModel(nn.Module):
    """Tensor names = the checkpoint's without the leading `model.` (`visual.*`, `language_model.*`)."""

    def __init__(self, config: Qwen2_5VLConfig):
        super().__init__()
        self.config = config
        self.visual = VisionTransformer(config.vision, config.attn_implementation)
        self.language_model = TextModel(config.text, config.attn_implementation)

    def reset_rotary(self) -> None:
        """RoPE `inv_freq` buffers computed on the CPU in float32, as `from_pretrained` leaves them (after a build on
        the meta device)."""
        v = self.config.vision
        self.visual.rotary_pos_emb = VisionRotaryEmbedding(v.hidden_size // v.num_heads // 2)
        self.language_model.rotary_emb = TextRotaryEmbedding(self.config.text)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        pixel_values: torch.Tensor,
        image_grid_thw: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        """The processor's outputs (left-padded ids [B, L], mask [B, L] with 0 = padding, patches, grids) -> the
        reference's `hidden_states`: `num_layers + 1` tensors [B, L, hidden] (module docstring)."""
        inputs_embeds = self.language_model.embed_tokens(input_ids)
        image_embeds = self.visual(pixel_values.type(self.visual.patch_embed.proj.weight.dtype), image_grid_thw)
        image_embeds = image_embeds.to(inputs_embeds.device, inputs_embeds.dtype)
        image_mask = input_ids == self.config.token_ids.image_pad
        if int(image_mask.sum()) != image_embeds.shape[0]:
            raise ValueError(f"{int(image_mask.sum())} image tokens but {image_embeds.shape[0]} image features")
        inputs_embeds = inputs_embeds.masked_scatter(image_mask.unsqueeze(-1).expand_as(inputs_embeds), image_embeds)
        c, t = self.config.vision, self.config.token_ids
        position_ids, _ = get_rope_index(
            input_ids, image_grid_thw, attention_mask, c.spatial_merge_size, t.image_pad, t.vision_start
        )
        return self.language_model(inputs_embeds, position_ids, attention_mask, output_hidden_states=True)


def check_hf_config(model_dir: str | Path, text: Qwen2_5VLTextConfig, vision: Qwen2_5VLVisionConfig,
                    image_pad: int, vision_start: int) -> None:  # fmt: skip
    """The checkpoint's config.json must describe the network (a silent mismatch would load into the wrong shapes)."""
    hf = json.loads((Path(model_dir) / "config.json").read_text())
    v, t, ht = hf["vision_config"], text, hf.get("text_config", hf)  # transformers >= 4.52 nests the text config
    got = (ht["vocab_size"], ht["hidden_size"], ht["intermediate_size"], ht["num_hidden_layers"],
           ht["num_attention_heads"], ht["num_key_value_heads"], ht["rope_theta"], tuple(ht["rope_scaling"]["mrope_section"]),
           ht["rms_norm_eps"], ht["tie_word_embeddings"], hf["image_token_id"], hf["vision_start_token_id"],
           v["depth"], v["hidden_size"], v["intermediate_size"], v["num_heads"], v["patch_size"],
           v["temporal_patch_size"], v["spatial_merge_size"], v["window_size"], tuple(v["fullatt_block_indexes"]),
           v["out_hidden_size"])  # fmt: skip
    c = vision
    want = (t.vocab_size, t.hidden_size, t.intermediate_size, t.num_layers, t.num_heads, t.num_kv_heads, t.rope_theta,
            t.mrope_section, t.rms_norm_eps, t.tie_word_embeddings, image_pad, vision_start, c.depth, c.hidden_size,
            c.intermediate_size, c.num_heads, c.patch_size, c.temporal_patch_size, c.spatial_merge_size,
            c.window_size, c.fullatt_blocks, c.out_hidden_size)  # fmt: skip
    if got != want:
        raise ValueError(f"{model_dir}/config.json does not match the config: {got} != {want}")


def load_hf_state_dict(model_dir: str | Path) -> dict[str, torch.Tensor]:
    """All tensors of an HF Qwen2.5-VL folder (sharded safetensors, as stored), under their stored names."""
    index = json.loads((Path(model_dir) / "model.safetensors.index.json").read_text())["weight_map"]
    sd: dict[str, torch.Tensor] = {}
    for shard in sorted(set(index.values())):
        sd |= load_file(str(Path(model_dir) / shard))
    return sd


def hf_name(key: str) -> str:
    """A stored tensor name -> ours: transformers < 4.52 saves `model.*` (the decoder) and `visual.*`, later versions
    `model.language_model.*` and `model.visual.*`."""
    for old, new in (
        ("model.language_model.", "language_model."),
        ("model.visual.", "visual."),
        ("model.", "language_model."),
    ):
        if key.startswith(old):
            return new + key.removeprefix(old)
    return key


def load_qwen2_5_vl(model_dir: str | Path, config: Qwen2_5VLConfig | None = None) -> Qwen2_5VLModel:
    """An HF Qwen2.5-VL folder (bf16 as stored; either weight layout, `hf_name`) in
    a `Qwen2_5VLModel` built on the meta device (strict); the RoPE `inv_freq` buffers are computed on the CPU in
    float32, as `from_pretrained` does. `lm_head` (tied to the embeddings) is not needed for the hidden states."""
    config = config or Qwen2_5VLConfig()
    check_hf_config(model_dir, config.text, config.vision, config.token_ids.image_pad, config.token_ids.vision_start)
    sd = {hf_name(k): v for k, v in load_hf_state_dict(model_dir).items() if k != "lm_head.weight"}
    with torch.device("meta"):
        model = Qwen2_5VLModel(config)
    model.load_state_dict(sd, strict=True, assign=True)
    model.reset_rotary()
    return model.eval()
