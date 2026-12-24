# Copied from transformers 4.57.0 (Apache-2.0): src/transformers/models/qwen3_vl/modeling_qwen3_vl.py, with the
# flash-attention dispatch of integrations/flash_attention.py + modeling_flash_attention_utils.py, the SDPA call of
# integrations/sdpa_attention.py and the `hidden_states` recording of utils/generic.py `check_model_inputs`.
# Trimmed to what StarVLA's QwenOFT / QwenGR00T / QwenPI (@ f18fbc2, starVLA/model/modules/vlm/QWen3.py) run: a
# prefill of images + text, `output_hidden_states=True`. Dropped: video, KV cache, generation, the LM head, rope
# deltas, dropout, eager / flex attention, sliding windows, the no-image branch of `get_rope_index`.
"""Qwen3-VL vision-language network (`Qwen3VLForConditionalGeneration` without the LM head).

`Qwen3VLModel.forward` returns what the reference's `model(**inputs, output_hidden_states=True).hidden_states` is in
transformers 4.57.0: `num_layers + 1` tensors [B, L, hidden], element 0 = the input embeddings (image features
scattered over <|image_pad|>), element i = the output of decoder layer i - 1 **including the deepstack addition** of
layers 0..2 (transformers records the layer output, then adds the visual features in place), and the last one = the
output of the last layer **before the final norm** (`check_model_inputs` only swaps in the normed `last_hidden_state`
for outputs that have that field; `Qwen3VLCausalLMOutputWithPast` does not). `language_model.norm` is loaded but unused.

Arithmetic notes (all as the reference): StarVLA runs the model under `torch.autocast("cuda", bfloat16)`, which only
changes the vision LayerNorms (computed in float32, then rounded to bf16 by the next Linear); `LayerNorm` below does
that explicitly, so the result is the same with or without autocast. RoPE `inv_freq` buffers are float32 as
`from_pretrained(dtype=bfloat16)` leaves them; StarVLA's eval casts the whole model `.to(torch.bfloat16)`, which rounds
them to bf16 (and makes the vision rotary table bf16): `.to(torch.bfloat16)` on this module does the same. Flash
attention: the vision tower calls `flash_attn_varlen_func` over the images' `cu_seqlens`; the decoder unpads a padded
batch and calls `flash_attn_varlen_func`, treats a batch of one as "packed" (its mRoPE time ids are not increasing)
and calls `flash_attn_varlen_func` too, and calls `flash_attn_func` for an unpadded batch > 1.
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

from openram.models.backbone.qwen3_vl.configuration_qwen3_vl import (
    Qwen3VLConfig,
    Qwen3VLTextConfig,
    Qwen3VLVisionConfig,
)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


class LayerNorm(nn.LayerNorm):
    """`nn.LayerNorm` as it runs under the reference's bf16 autocast: in float32, returned in the input dtype."""

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        w, b = self.weight.float(), self.bias.float()
        return F.layer_norm(input.float(), self.normalized_shape, w, b, self.eps).to(input.dtype)


# ---- vision tower -----------------------------------------------------------------------------------------------------
# Copied from transformers 4.57.0 models/qwen3_vl/modeling_qwen3_vl.py Qwen3VLVisionMLP (gelu_pytorch_tanh)
class VisionMLP(nn.Module):
    def __init__(self, c: Qwen3VLVisionConfig):
        super().__init__()
        self.linear_fc1 = nn.Linear(c.hidden_size, c.intermediate_size, bias=True)
        self.linear_fc2 = nn.Linear(c.intermediate_size, c.hidden_size, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear_fc2(F.gelu(self.linear_fc1(x), approximate="tanh"))


# Copied from transformers 4.57.0 models/qwen3_vl/modeling_qwen3_vl.py Qwen3VLVisionPatchEmbed
class VisionPatchEmbed(nn.Module):
    def __init__(self, c: Qwen3VLVisionConfig):
        super().__init__()
        self.c = c
        k = (c.temporal_patch_size, c.patch_size, c.patch_size)
        self.proj = nn.Conv3d(3, c.hidden_size, kernel_size=k, stride=k, bias=True)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        c = self.c
        hidden_states = hidden_states.view(-1, 3, c.temporal_patch_size, c.patch_size, c.patch_size)
        return self.proj(hidden_states.to(dtype=self.proj.weight.dtype)).view(-1, c.hidden_size)


# Copied from transformers 4.57.0 models/qwen3_vl/modeling_qwen3_vl.py Qwen3VLVisionRotaryEmbedding
class VisionRotaryEmbedding(nn.Module):
    inv_freq: torch.Tensor

    def __init__(self, dim: int, theta: float = 10000.0):
        super().__init__()
        inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float) / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, seqlen: int) -> torch.Tensor:
        seq = torch.arange(seqlen, device=self.inv_freq.device, dtype=self.inv_freq.dtype)
        return torch.outer(seq, self.inv_freq)


# Copied from transformers 4.57.0 models/qwen3_vl/modeling_qwen3_vl.py Qwen3VLVisionPatchMerger
class VisionPatchMerger(nn.Module):
    def __init__(self, c: Qwen3VLVisionConfig, use_postshuffle_norm: bool):
        super().__init__()
        self.hidden_size = c.hidden_size * (c.spatial_merge_size**2)
        self.use_postshuffle_norm = use_postshuffle_norm
        self.norm = LayerNorm(self.hidden_size if use_postshuffle_norm else c.hidden_size, eps=1e-6)
        self.linear_fc1 = nn.Linear(self.hidden_size, self.hidden_size)
        self.linear_fc2 = nn.Linear(self.hidden_size, c.out_hidden_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.norm(x.view(-1, self.hidden_size) if self.use_postshuffle_norm else x).view(-1, self.hidden_size)
        return self.linear_fc2(F.gelu(self.linear_fc1(x)))


# Copied from transformers 4.57.0 models/qwen3_vl/modeling_qwen3_vl.py apply_rotary_pos_emb_vision
def apply_rotary_pos_emb_vision(q, k, cos, sin):
    orig_q_dtype, orig_k_dtype = q.dtype, k.dtype
    q, k = q.float(), k.float()
    cos, sin = cos.unsqueeze(-2).float(), sin.unsqueeze(-2).float()
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed.to(orig_q_dtype), k_embed.to(orig_k_dtype)


def flash_deterministic() -> bool:
    """flash-attn's deterministic backward, as transformers 4.57 `_flash_attention_forward` sets it by default."""
    return os.getenv("FLASH_ATTENTION_DETERMINISTIC", "0") == "1"


# Copied from transformers 4.57.0 models/qwen3_vl/modeling_qwen3_vl.py Qwen3VLVisionAttention (flash_attention_2:
# integrations/flash_attention.py -> _flash_attention_forward's varlen-kwargs branch; sdpa: one call per image)
class VisionAttention(nn.Module):
    def __init__(self, c: Qwen3VLVisionConfig, attn_implementation: str):
        super().__init__()
        self.num_heads = c.num_heads
        self.head_dim = c.hidden_size // c.num_heads
        self.scaling = self.head_dim**-0.5
        self.attn_implementation = attn_implementation
        self.qkv = nn.Linear(c.hidden_size, c.hidden_size * 3, bias=True)
        self.proj = nn.Linear(c.hidden_size, c.hidden_size)

    def forward(self, hidden_states, cu_seqlens, position_embeddings):
        seq_length = hidden_states.shape[0]
        q, k, v = self.qkv(hidden_states).reshape(seq_length, 3, self.num_heads, -1).permute(1, 0, 2, 3).unbind(0)
        cos, sin = position_embeddings
        q, k = apply_rotary_pos_emb_vision(q, k, cos, sin)
        q, k, v = (t.transpose(0, 1).unsqueeze(0) for t in (q, k, v))  # [1, heads, L, head_dim]
        if self.attn_implementation == "flash_attention_2":
            from flash_attn import flash_attn_varlen_func  # pyright: ignore[reportMissingImports]

            max_seqlen = int((cu_seqlens[1:] - cu_seqlens[:-1]).max())
            q, k, v = (t.transpose(1, 2).reshape(-1, self.num_heads, self.head_dim) for t in (q, k, v))
            out = flash_attn_varlen_func(
                q, k, v, cu_seqlens, cu_seqlens, max_seqlen, max_seqlen, dropout_p=0.0, softmax_scale=self.scaling,
                deterministic=flash_deterministic(),
            )  # fmt: skip
        else:
            lengths = (cu_seqlens[1:] - cu_seqlens[:-1]).tolist()
            splits = [torch.split(t, lengths, dim=2) for t in (q, k, v)]
            out = torch.cat(
                [
                    F.scaled_dot_product_attention(q, k, v, scale=self.scaling, enable_gqa=True)
                    .transpose(1, 2)
                    .contiguous()
                    for q, k, v in zip(*splits, strict=True)
                ],
                dim=1,
            )
        return self.proj(out.reshape(seq_length, -1).contiguous())


# Copied from transformers 4.57.0 models/qwen3_vl/modeling_qwen3_vl.py Qwen3VLVisionBlock
class VisionBlock(nn.Module):
    def __init__(self, c: Qwen3VLVisionConfig, attn_implementation: str):
        super().__init__()
        self.norm1 = LayerNorm(c.hidden_size, eps=1e-6)
        self.norm2 = LayerNorm(c.hidden_size, eps=1e-6)
        self.attn = VisionAttention(c, attn_implementation)
        self.mlp = VisionMLP(c)

    def forward(self, hidden_states, cu_seqlens, position_embeddings):
        hidden_states = hidden_states + self.attn(self.norm1(hidden_states), cu_seqlens, position_embeddings)
        return hidden_states + self.mlp(self.norm2(hidden_states))


# Copied from transformers 4.57.0 models/qwen3_vl/modeling_qwen3_vl.py Qwen3VLVisionModel
class VisionModel(nn.Module):
    def __init__(self, c: Qwen3VLVisionConfig, attn_implementation: str):
        super().__init__()
        self.c = c
        self.patch_embed = VisionPatchEmbed(c)
        self.pos_embed = nn.Embedding(c.num_position_embeddings, c.hidden_size)
        self.num_grid_per_side = int(c.num_position_embeddings**0.5)
        self.rotary_pos_emb = VisionRotaryEmbedding(c.hidden_size // c.num_heads // 2)
        self.blocks = nn.ModuleList([VisionBlock(c, attn_implementation) for _ in range(c.depth)])
        self.merger = VisionPatchMerger(c, use_postshuffle_norm=False)
        self.deepstack_merger_list = nn.ModuleList(
            [VisionPatchMerger(c, use_postshuffle_norm=True) for _ in c.deepstack_layers]
        )

    def rot_pos_emb(self, grid_thw: torch.Tensor) -> torch.Tensor:
        m = self.c.spatial_merge_size
        freq_table = self.rotary_pos_emb(int(grid_thw[:, 1:].max().item()))  # (max_hw, dim // 2)
        device = freq_table.device
        pos_ids = []
        for num_frames, height, width in grid_thw.tolist():
            merged_h, merged_w = height // m, width // m
            block_rows = torch.arange(merged_h, device=device)
            block_cols = torch.arange(merged_w, device=device)
            intra = torch.arange(m, device=device)
            row_idx = block_rows[:, None, None, None] * m + intra[None, None, :, None]
            col_idx = block_cols[None, :, None, None] * m + intra[None, None, None, :]
            row_idx = row_idx.expand(merged_h, merged_w, m, m).reshape(-1)
            col_idx = col_idx.expand(merged_h, merged_w, m, m).reshape(-1)
            coords = torch.stack((row_idx, col_idx), dim=-1)
            pos_ids.append(coords.repeat(num_frames, 1) if num_frames > 1 else coords)
        return freq_table[torch.cat(pos_ids)].flatten(1)

    def fast_pos_embed_interpolate(self, grid_thw: torch.Tensor) -> torch.Tensor:
        """The learned square grid of position embeddings, bilinearly resampled to each image's patch grid (weights
        computed in float32 on the CPU, then cast to the embedding dtype), in the 2x2-merge patch order."""
        n = self.num_grid_per_side
        grid = grid_thw.tolist()
        idx_list: list[list[int]] = [[] for _ in range(4)]
        weight_list: list[list[float]] = [[] for _ in range(4)]
        for _, h, w in grid:
            h_idxs = torch.linspace(0, n - 1, h)
            w_idxs = torch.linspace(0, n - 1, w)
            h_idxs_floor, w_idxs_floor = h_idxs.int(), w_idxs.int()
            h_idxs_ceil = (h_idxs.int() + 1).clip(max=n - 1)
            w_idxs_ceil = (w_idxs.int() + 1).clip(max=n - 1)
            dh, dw = h_idxs - h_idxs_floor, w_idxs - w_idxs_floor
            base_h, base_h_ceil = h_idxs_floor * n, h_idxs_ceil * n
            indices = [
                (base_h[None].T + w_idxs_floor[None]).flatten(),
                (base_h[None].T + w_idxs_ceil[None]).flatten(),
                (base_h_ceil[None].T + w_idxs_floor[None]).flatten(),
                (base_h_ceil[None].T + w_idxs_ceil[None]).flatten(),
            ]
            weights = [
                ((1 - dh)[None].T * (1 - dw)[None]).flatten(),
                ((1 - dh)[None].T * dw[None]).flatten(),
                (dh[None].T * (1 - dw)[None]).flatten(),
                (dh[None].T * dw[None]).flatten(),
            ]
            for i in range(4):
                idx_list[i].extend(indices[i].tolist())
                weight_list[i].extend(weights[i].tolist())
        weight = self.pos_embed.weight
        idx_tensor = torch.tensor(idx_list, dtype=torch.long, device=weight.device)
        weight_tensor = torch.tensor(weight_list, dtype=weight.dtype, device=weight.device)
        pos_embeds = self.pos_embed(idx_tensor) * weight_tensor[:, :, None]
        patch_pos_embeds = pos_embeds[0] + pos_embeds[1] + pos_embeds[2] + pos_embeds[3]
        m = self.c.spatial_merge_size
        out = []
        for pos_embed, (t, h, w) in zip(patch_pos_embeds.split([h * w for _, h, w in grid]), grid, strict=True):
            pos_embed = pos_embed.repeat(t, 1)
            out.append(pos_embed.view(t, h // m, m, w // m, m, -1).permute(0, 1, 3, 2, 4, 5).flatten(0, 4))
        return torch.cat(out)

    def forward(self, hidden_states: torch.Tensor, grid_thw: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """Patches [N, 3 * T * p * p] and grid_thw [images, 3] -> merged features [N / 4, out] and the deepstack
        features (one [N / 4, out] per `deepstack_layers` entry)."""
        hidden_states = self.patch_embed(hidden_states)
        hidden_states = hidden_states + self.fast_pos_embed_interpolate(grid_thw)
        rotary_pos_emb = self.rot_pos_emb(grid_thw)
        emb = torch.cat((rotary_pos_emb, rotary_pos_emb), dim=-1)
        position_embeddings = (emb.cos(), emb.sin())
        cu_seqlens = torch.repeat_interleave(grid_thw[:, 1] * grid_thw[:, 2], grid_thw[:, 0]).cumsum(
            dim=0, dtype=torch.int32
        )
        cu_seqlens = F.pad(cu_seqlens, (1, 0), value=0)
        deepstack = []
        for layer_num, blk in enumerate(self.blocks):
            hidden_states = blk(hidden_states, cu_seqlens, position_embeddings)
            if layer_num in self.c.deepstack_layers:
                deepstack.append(self.deepstack_merger_list[self.c.deepstack_layers.index(layer_num)](hidden_states))
        return self.merger(hidden_states), deepstack


# ---- language model ---------------------------------------------------------------------------------------------------
# Copied from transformers 4.57.0 models/qwen3_vl/modeling_qwen3_vl.py Qwen3VLTextRotaryEmbedding (default rope,
# attention_scaling 1.0; inv_freq from modeling_rope_utils.py _compute_default_rope_parameters)
class TextRotaryEmbedding(nn.Module):
    inv_freq: torch.Tensor

    def __init__(self, c: Qwen3VLTextConfig):
        super().__init__()
        dim = c.head_dim
        inv_freq = 1.0 / (c.rope_theta ** (torch.arange(0, dim, 2, dtype=torch.int64).to(dtype=torch.float) / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.mrope_section = c.mrope_section

    def apply_interleaved_mrope(self, freqs: torch.Tensor) -> torch.Tensor:
        """[3, B, L, head_dim / 2] -> [B, L, head_dim / 2]: frequency j uses the time / height / width ids for
        j % 3 = 0 / 1 / 2 for j < 3 * the height / width section (60 for the 4B), the time ids after."""
        freqs_t = freqs[0]  # just overwrite the first dimension T
        for dim, offset in enumerate((1, 2), start=1):  # H, W
            length = self.mrope_section[dim] * 3
            idx = slice(offset, length, 3)
            freqs_t[..., idx] = freqs[dim, ..., idx]
        return freqs_t

    @torch.no_grad()
    def forward(self, x: torch.Tensor, position_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        inv_freq_expanded = self.inv_freq[None, None, :, None].float().expand(3, position_ids.shape[1], -1, 1)
        position_ids_expanded = position_ids[:, :, None, :].float()  # shape (3, bs, 1, positions)
        device_type = x.device.type if x.device.type != "mps" else "cpu"
        with torch.autocast(device_type=device_type, enabled=False):  # Force float32
            freqs = (inv_freq_expanded.float() @ position_ids_expanded.float()).transpose(2, 3)
            freqs = self.apply_interleaved_mrope(freqs)
            emb = torch.cat((freqs, freqs), dim=-1)
            cos, sin = emb.cos(), emb.sin()
        return cos.to(dtype=x.dtype), sin.to(dtype=x.dtype)


# Copied from transformers 4.57.0 models/qwen3_vl/modeling_qwen3_vl.py Qwen3VLTextRMSNorm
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


# Copied from transformers 4.57.0 models/qwen3_vl/modeling_qwen3_vl.py apply_rotary_pos_emb
def apply_rotary_pos_emb(q, k, cos, sin):
    cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)
    return (q * cos) + (rotate_half(q) * sin), (k * cos) + (rotate_half(k) * sin)


# Copied from transformers 4.57.0 models/qwen3_vl/modeling_qwen3_vl.py repeat_kv
def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    batch, num_key_value_heads, slen, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
    return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)


def flash_varlen_args(attention_mask: torch.Tensor, position_ids: torch.Tensor) -> tuple | None:
    """How transformers 4.57.0 calls flash attention in the decoder (computed once instead of per layer): a padded
    batch -> (token indices, cu_seqlens, max_seqlen) for unpadding; a batch of one whose (time) position ids are not
    increasing by one ("packed", which is every sequence with an image) -> (None, cu_seqlens split at position 0,
    max_seqlen); otherwise None (`flash_attn_func`)."""
    if not attention_mask.all():
        # Copied from transformers 4.57.0 modeling_flash_attention_utils.py _get_unpad_data
        mask = attention_mask.bool()
        seqlens_in_batch = mask.sum(dim=-1, dtype=torch.int32)
        indices = torch.nonzero(mask.flatten(), as_tuple=False).flatten()
        cu_seqlens = F.pad(torch.cumsum(seqlens_in_batch, dim=0, dtype=torch.int32), (1, 0))
        return indices, cu_seqlens, int(seqlens_in_batch.max().item())
    # Copied from transformers 4.57.0 modeling_flash_attention_utils.py _is_packed_sequence /
    # prepare_fa_kwargs_from_position_ids
    increasing = torch.arange(position_ids.shape[1], device=position_ids.device) + position_ids.min()
    if position_ids.shape[0] == 1 and (increasing - position_ids).abs().sum().bool():
        flat = position_ids.view(-1)
        kw: dict[str, Any] = {"dtype": torch.int32, "device": flat.device}
        cu_seqlens = torch.cat(((flat == 0).nonzero().view(-1).to(**kw), torch.tensor(flat.size(), **kw)))
        return None, cu_seqlens, int(cu_seqlens.diff().max().item())
    return None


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
    if indices is None:
        q, k, v = (t.contiguous().view(-1, t.size(-2), t.size(-1)) for t in (q, k, v))
        out = flash_attn_varlen_func(q, k, v, cu_seqlens, cu_seqlens, max_seqlen, max_seqlen, **kw)
        return out.view(b, -1, out.size(-2), out.size(-1))
    q, k, v = (t.reshape(-1, *t.shape[2:])[indices] for t in (q, k, v))
    out = flash_attn_varlen_func(q, k, v, cu_seqlens, cu_seqlens, max_seqlen, max_seqlen, **kw)
    padded = torch.zeros(b * n, *out.shape[1:], device=out.device, dtype=out.dtype)
    padded[indices] = out
    return padded.view(b, n, *out.shape[1:])


def sdpa_text_attention(q, k, v, mask: torch.Tensor | None, scale: float, n_rep: int) -> torch.Tensor:
    """Copied from transformers 4.57.0 integrations/sdpa_attention.py sdpa_attention_forward (GQA in SDPA without a
    mask, repeated KV heads with one)."""
    if mask is None:
        out = F.scaled_dot_product_attention(q, k, v, scale=scale, is_causal=q.shape[2] > 1, enable_gqa=True)
    else:
        out = F.scaled_dot_product_attention(q, repeat_kv(k, n_rep), repeat_kv(v, n_rep), attn_mask=mask, scale=scale)
    return out.transpose(1, 2).contiguous()


def sdpa_mask(attention_mask: torch.Tensor) -> torch.Tensor | None:
    """masking_utils.sdpa_mask for a prefill: None (SDPA's causal flag) without padding, else the boolean
    causal & key-padding mask [B, 1, L, L]."""
    if attention_mask.all():
        return None
    n = attention_mask.shape[1]
    causal = torch.ones(n, n, dtype=torch.bool, device=attention_mask.device).tril()
    return causal[None, None] & attention_mask.bool()[:, None, None, :]


# Copied from transformers 4.57.0 models/qwen3_vl/modeling_qwen3_vl.py Qwen3VLTextAttention
class TextAttention(nn.Module):
    def __init__(self, c: Qwen3VLTextConfig, attn_implementation: str):
        super().__init__()
        self.head_dim = c.head_dim
        self.num_key_value_groups = c.num_heads // c.num_kv_heads
        self.scaling = self.head_dim**-0.5
        self.attn_implementation = attn_implementation
        self.q_proj = nn.Linear(c.hidden_size, c.num_heads * c.head_dim, bias=False)
        self.k_proj = nn.Linear(c.hidden_size, c.num_kv_heads * c.head_dim, bias=False)
        self.v_proj = nn.Linear(c.hidden_size, c.num_kv_heads * c.head_dim, bias=False)
        self.o_proj = nn.Linear(c.num_heads * c.head_dim, c.hidden_size, bias=False)
        self.q_norm = RMSNorm(c.head_dim, eps=c.rms_norm_eps)  # on the head dim only
        self.k_norm = RMSNorm(c.head_dim, eps=c.rms_norm_eps)

    def forward(self, hidden_states, position_embeddings, mask):
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)
        q = self.q_norm(self.q_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        k = self.k_norm(self.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        v = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        cos, sin = position_embeddings
        q, k = apply_rotary_pos_emb(q, k, cos, sin)
        if self.attn_implementation == "flash_attention_2":
            out = flash_text_attention(q, k, v, mask, self.scaling)
        else:
            out = sdpa_text_attention(q, k, v, mask, self.scaling, self.num_key_value_groups)
        return self.o_proj(out.reshape(*input_shape, -1).contiguous())


# Copied from transformers 4.57.0 models/qwen3_vl/modeling_qwen3_vl.py Qwen3VLTextMLP (silu)
class TextMLP(nn.Module):
    def __init__(self, c: Qwen3VLTextConfig):
        super().__init__()
        self.gate_proj = nn.Linear(c.hidden_size, c.intermediate_size, bias=False)
        self.up_proj = nn.Linear(c.hidden_size, c.intermediate_size, bias=False)
        self.down_proj = nn.Linear(c.intermediate_size, c.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


# Copied from transformers 4.57.0 models/qwen3_vl/modeling_qwen3_vl.py Qwen3VLTextDecoderLayer
class TextDecoderLayer(nn.Module):
    def __init__(self, c: Qwen3VLTextConfig, attn_implementation: str):
        super().__init__()
        self.self_attn = TextAttention(c, attn_implementation)
        self.mlp = TextMLP(c)
        self.input_layernorm = RMSNorm(c.hidden_size, eps=c.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(c.hidden_size, eps=c.rms_norm_eps)

    def forward(self, hidden_states, position_embeddings, mask):
        residual = hidden_states
        hidden_states = residual + self.self_attn(self.input_layernorm(hidden_states), position_embeddings, mask)
        residual = hidden_states
        return residual + self.mlp(self.post_attention_layernorm(hidden_states))


# Copied from transformers 4.57.0 models/qwen3_vl/modeling_qwen3_vl.py Qwen3VLTextModel
class TextModel(nn.Module):
    def __init__(self, c: Qwen3VLTextConfig, attn_implementation: str):
        super().__init__()
        self.attn_implementation = attn_implementation
        self.embed_tokens = nn.Embedding(c.vocab_size, c.hidden_size)
        self.layers = nn.ModuleList([TextDecoderLayer(c, attn_implementation) for _ in range(c.num_layers)])
        self.norm = RMSNorm(c.hidden_size, eps=c.rms_norm_eps)  # not part of the returned hidden states
        self.rotary_emb = TextRotaryEmbedding(c)

    def forward(
        self,
        inputs_embeds: torch.Tensor,
        attention_mask: torch.Tensor,
        position_ids: torch.Tensor,
        visual_pos_masks: torch.Tensor,
        deepstack_visual_embeds: list[torch.Tensor],
    ) -> tuple[torch.Tensor, ...]:
        """The reference's `hidden_states` (module docstring). `position_ids` [3, B, L] (mRoPE)."""
        if self.attn_implementation == "flash_attention_2":
            mask = flash_varlen_args(attention_mask, position_ids[0])
        else:
            mask = sdpa_mask(attention_mask)
        position_embeddings = self.rotary_emb(inputs_embeds, position_ids)
        hidden_states = inputs_embeds
        all_hidden_states = [hidden_states]
        for layer_idx, decoder_layer in enumerate(self.layers):
            hidden_states = decoder_layer(hidden_states, position_embeddings, mask)
            if layer_idx < len(deepstack_visual_embeds):  # Qwen3VLTextModel._deepstack_process
                visual_embeds = deepstack_visual_embeds[layer_idx].to(hidden_states.device, hidden_states.dtype)
                local_this = hidden_states[visual_pos_masks, :].clone() + visual_embeds
                hidden_states[visual_pos_masks, :] = local_this
            all_hidden_states.append(hidden_states)  # (the reference records it before the in-place addition)
        return tuple(all_hidden_states)


# Copied from transformers 4.57.0 models/qwen3_vl/modeling_qwen3_vl.py Qwen3VLModel.get_rope_index (images only)
def get_rope_index(input_ids, image_grid_thw, attention_mask, config: Qwen3VLConfig) -> torch.Tensor:
    """3D (time, height, width) position ids [3, B, L]: text tokens count up on all three, the image tokens of a
    (t, h, w) merged grid get (offset + t, offset + row, offset + col); padding positions get 1."""
    spatial_merge_size = config.vision.spatial_merge_size
    image_token_id, vision_start_token_id = config.token_ids.image_pad, config.token_ids.vision_start
    position_ids = torch.ones(3, *input_ids.shape, dtype=input_ids.dtype, device=input_ids.device)
    attention_mask = attention_mask.to(input_ids.device)
    image_index = 0
    for i, ids in enumerate(input_ids):
        ids = ids[attention_mask[i] == 1]
        vision_start_indices = torch.argwhere(ids == vision_start_token_id).squeeze(1)
        image_nums = (ids[vision_start_indices + 1] == image_token_id).sum()
        input_tokens = ids.tolist()
        llm_pos_ids_list: list = []
        st = 0
        for _ in range(image_nums):
            ed = input_tokens.index(image_token_id, st)
            t, h, w = image_grid_thw[image_index]
            image_index += 1
            llm_grid_t, llm_grid_h, llm_grid_w = (
                t.item(),
                h.item() // spatial_merge_size,
                w.item() // spatial_merge_size,
            )
            text_len = ed - st
            st_idx = llm_pos_ids_list[-1].max() + 1 if len(llm_pos_ids_list) > 0 else 0
            llm_pos_ids_list.append(torch.arange(text_len).view(1, -1).expand(3, -1) + st_idx)
            t_index = torch.arange(llm_grid_t).view(-1, 1).expand(-1, llm_grid_h * llm_grid_w).flatten()
            h_index = torch.arange(llm_grid_h).view(1, -1, 1).expand(llm_grid_t, -1, llm_grid_w).flatten()
            w_index = torch.arange(llm_grid_w).view(1, 1, -1).expand(llm_grid_t, llm_grid_h, -1).flatten()
            llm_pos_ids_list.append(torch.stack([t_index, h_index, w_index]) + text_len + st_idx)
            st = ed + llm_grid_t * llm_grid_h * llm_grid_w
        if st < len(input_tokens):
            st_idx = llm_pos_ids_list[-1].max() + 1 if len(llm_pos_ids_list) > 0 else 0
            text_len = len(input_tokens) - st
            llm_pos_ids_list.append(torch.arange(text_len).view(1, -1).expand(3, -1) + st_idx)
        llm_positions = torch.cat(llm_pos_ids_list, dim=1).reshape(3, -1)
        position_ids[..., i, attention_mask[i] == 1] = llm_positions.to(position_ids.device)
    return position_ids


# Copied from transformers 4.57.0 models/qwen3_vl/modeling_qwen3_vl.py Qwen3VLModel (images, prefill)
class Qwen3VLModel(nn.Module):
    """Tensor names = the checkpoint's without the leading `model.` (`visual.*`, `language_model.*`)."""

    def __init__(self, config: Qwen3VLConfig):
        super().__init__()
        self.config = config
        self.visual = VisionModel(config.vision, config.attn_implementation)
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
        image_embeds, deepstack = self.visual(
            pixel_values.type(self.visual.patch_embed.proj.weight.dtype), image_grid_thw
        )
        image_embeds = image_embeds.to(inputs_embeds.device, inputs_embeds.dtype)
        image_mask = input_ids == self.config.token_ids.image_pad
        if int(image_mask.sum()) != image_embeds.shape[0]:
            raise ValueError(f"{int(image_mask.sum())} image tokens but {image_embeds.shape[0]} image features")
        inputs_embeds = inputs_embeds.masked_scatter(image_mask.unsqueeze(-1).expand_as(inputs_embeds), image_embeds)
        position_ids = get_rope_index(input_ids, image_grid_thw, attention_mask, self.config)
        return self.language_model(inputs_embeds, attention_mask, position_ids, image_mask, deepstack)


def check_hf_config(model_dir: str | Path, config: Qwen3VLConfig) -> None:
    """The checkpoint's config.json must describe `config`'s network: rope theta / sections, eps, activations,
    deepstack layers, token ids and the heads x head_dim split would not fail the strict load."""
    hf = json.loads((Path(model_dir) / "config.json").read_text())
    t, v, c = hf["text_config"], hf["vision_config"], config
    got = (t["vocab_size"], t["hidden_size"], t["intermediate_size"], t["num_hidden_layers"], t["num_attention_heads"],
           t["num_key_value_heads"], t["head_dim"], t["rope_theta"], tuple(t["rope_scaling"]["mrope_section"]),
           t["rope_scaling"].get("mrope_interleaved"), t["rms_norm_eps"], t["hidden_act"], v["depth"],
           v["hidden_size"], v["intermediate_size"], v["num_heads"], v["patch_size"], v["temporal_patch_size"],
           v["spatial_merge_size"], v["num_position_embeddings"], v["out_hidden_size"],
           tuple(v["deepstack_visual_indexes"]), v["hidden_act"], hf["image_token_id"], hf["vision_start_token_id"])  # fmt: skip
    tc, vc = c.text, c.vision
    want = (tc.vocab_size, tc.hidden_size, tc.intermediate_size, tc.num_layers, tc.num_heads, tc.num_kv_heads,
            tc.head_dim, tc.rope_theta, tc.mrope_section, True, tc.rms_norm_eps, "silu", vc.depth, vc.hidden_size,
            vc.intermediate_size, vc.num_heads, vc.patch_size, vc.temporal_patch_size, vc.spatial_merge_size,
            vc.num_position_embeddings, vc.out_hidden_size, vc.deepstack_layers, "gelu_pytorch_tanh",
            c.token_ids.image_pad, c.token_ids.vision_start)  # fmt: skip
    if got != want:
        raise ValueError(f"{model_dir}/config.json does not match the Qwen3VLConfig: {got} != {want}")


def load_qwen3_vl(model_dir: str | Path, config: Qwen3VLConfig | None = None) -> Qwen3VLModel:
    """All tensors of an HF Qwen3-VL folder (sharded safetensors, bf16 as stored) in a `Qwen3VLModel` built on the
    meta device (strict); the RoPE `inv_freq` buffers are computed on the CPU in float32, as `from_pretrained` does.
    The checkpoint has no `lm_head` (tied to the embeddings), and none is needed for the hidden states."""
    config = config or Qwen3VLConfig()
    check_hf_config(model_dir, config)
    index = json.loads((Path(model_dir) / "model.safetensors.index.json").read_text())["weight_map"]
    sd: dict[str, torch.Tensor] = {}
    for shard in sorted(set(index.values())):
        sd |= {k.removeprefix("model."): v for k, v in load_file(str(Path(model_dir) / shard)).items()}
    with torch.device("meta"):
        model = Qwen3VLModel(config)
    model.load_state_dict(sd, strict=True, assign=True)
    model.reset_rotary()
    return model.eval()
