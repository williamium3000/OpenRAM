# Network: copied from transformers 4.51.3 models/qwen2_5_vl/modeling_qwen2_5_vl.py (Apache-2.0), trimmed to what VLA-0
# runs (SDPA attention, no video, no sliding window, the default RoPE); greedy decoding as its `GenerationMixin._sample`
# with `RepetitionPenaltyLogitsProcessor` (generation/logits_process.py). The VLA-0 parts (prompt, action codec, masking,
# ensembling) are re-implemented from the paper and docs/models/vla0.md: the reference code is CC BY-NC 4.0.
"""VLA-0 (arXiv 2510.13054, docs/models/vla0.md): Qwen2.5-VL-3B used as is; actions are generated as text.

Inference (`sample_actions`, one observation at a time like the reference): greedy decoding with the checkpoint's
repetition penalty over digits / space / <|im_end|>, the text parsed into a [horizon, action_dim] chunk (float32);
with `ensemble` > 1 the policy is stateful and returns one action per call, the ensemble of the newest chunk's first
action with the matching actions of the previous chunks. Model-space actions are LIBERO env actions (the processor
binarizes the gripper). Training (`forward`): token cross entropy on the answer (float32 logits, mean over the
labelled tokens of the batch).
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from openram.modeling_utils import PreTrainedPolicy
from openram.models.vla0.configuration_vla0 import TextConfig, VisionConfig, VLA0Config
from openram.models.vla0.processing_vla0 import IGNORE_INDEX, parse_action_text
from openram.outputs import ActionOutput, PolicyCapabilities, PolicyOutput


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


# ---- vision tower -----------------------------------------------------------------------------------------------------
# Copied from transformers 4.51.3 models/qwen2_5_vl/modeling_qwen2_5_vl.py Qwen2_5_VisionPatchEmbed
class PatchEmbed(nn.Module):
    def __init__(self, c: VisionConfig):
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


# Copied from transformers 4.51.3 models/qwen2_5_vl/modeling_qwen2_5_vl.py Qwen2_5_VLVisionSdpaAttention
class VisionAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int):
        super().__init__()
        self.num_heads = num_heads
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim)

    def forward(self, hidden_states, cu_seqlens, position_embeddings):
        seq_length = hidden_states.shape[0]
        q, k, v = self.qkv(hidden_states).reshape(seq_length, 3, self.num_heads, -1).permute(1, 0, 2, 3).unbind(0)
        cos, sin = position_embeddings
        q, k = apply_rotary_pos_emb_vision(q, k, cos, sin)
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
    def __init__(self, c: VisionConfig):
        super().__init__()
        self.norm1 = RMSNorm(c.hidden_size, eps=1e-6)
        self.norm2 = RMSNorm(c.hidden_size, eps=1e-6)
        self.attn = VisionAttention(c.hidden_size, c.num_heads)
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
    def __init__(self, c: VisionConfig):
        super().__init__()
        self.c = c
        self.spatial_merge_unit = c.spatial_merge_size * c.spatial_merge_size
        self.patch_embed = PatchEmbed(c)
        self.rotary_pos_emb = VisionRotaryEmbedding(c.hidden_size // c.num_heads // 2)
        self.blocks = nn.ModuleList([VisionBlock(c) for _ in range(c.depth)])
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

    def __init__(self, c: TextConfig):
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


# Copied from transformers 4.51.3 models/qwen2_5_vl/modeling_qwen2_5_vl.py Qwen2_5_VLSdpaAttention (the KV cache is a
# list of [key, value] per layer, extended by concatenation like DynamicCache.update)
class Attention(nn.Module):
    def __init__(self, c: TextConfig):
        super().__init__()
        self.c = c
        self.head_dim = c.hidden_size // c.num_heads
        self.num_key_value_groups = c.num_heads // c.num_kv_heads
        self.q_proj = nn.Linear(c.hidden_size, c.num_heads * self.head_dim, bias=True)
        self.k_proj = nn.Linear(c.hidden_size, c.num_kv_heads * self.head_dim, bias=True)
        self.v_proj = nn.Linear(c.hidden_size, c.num_kv_heads * self.head_dim, bias=True)
        self.o_proj = nn.Linear(c.num_heads * self.head_dim, c.hidden_size, bias=False)

    def forward(self, hidden_states, attention_mask, position_embeddings, cache: list | None):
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
    def __init__(self, c: TextConfig):
        super().__init__()
        self.self_attn = Attention(c)
        self.mlp = MLP(c.hidden_size, c.intermediate_size, bias=False)
        self.input_layernorm = RMSNorm(c.hidden_size, eps=c.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(c.hidden_size, eps=c.rms_norm_eps)

    def forward(self, hidden_states, attention_mask, position_embeddings, cache):
        residual = hidden_states
        hidden_states = self.self_attn(self.input_layernorm(hidden_states), attention_mask, position_embeddings, cache)
        hidden_states = residual + hidden_states
        residual = hidden_states
        return residual + self.mlp(self.post_attention_layernorm(hidden_states))


# Copied from transformers 4.51.3 models/qwen2_5_vl/modeling_qwen2_5_vl.py Qwen2_5_VLModel (SDPA, DynamicCache)
class TextModel(nn.Module):
    def __init__(self, c: TextConfig):
        super().__init__()
        self.embed_tokens = nn.Embedding(c.vocab_size, c.hidden_size)
        self.layers = nn.ModuleList([DecoderLayer(c) for _ in range(c.num_layers)])
        self.norm = RMSNorm(c.hidden_size, eps=c.rms_norm_eps)
        self.rotary_emb = TextRotaryEmbedding(c)

    def forward(self, inputs_embeds, position_ids, attention_mask, cache: list | None, past: int) -> torch.Tensor:
        """`attention_mask`: [B, past + L] (1 = keep) or None; `cache`: [[k, v] per layer] (filled in place) or None."""
        mask = causal_mask(attention_mask, inputs_embeds, past, self.training)
        position_embeddings = self.rotary_emb(inputs_embeds, position_ids)
        hidden_states = inputs_embeds
        for i, layer in enumerate(self.layers):
            hidden_states = layer(hidden_states, mask, position_embeddings, None if cache is None else cache[i])
        return self.norm(hidden_states)


def causal_mask(attention_mask, inputs_embeds, past: int, training: bool) -> torch.Tensor | None:
    """`Qwen2_5_VLModel._update_causal_mask` for SDPA with a dynamic cache (transformers 4.51.3; the config's sliding
    window, 32768, never applies at VLA-0's lengths): None (SDPA's own causal flag) when nothing is masked, else the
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
# .get_rope_index (images only, no video)
def get_rope_index(input_ids, image_grid_thw, attention_mask, config: VLA0Config) -> tuple[torch.Tensor, torch.Tensor]:
    """3D (time, height, width) position ids [3, B, L] and the per-sample offset of the next text position."""
    m = config.vision.spatial_merge_size
    image_token_id, vision_start_token_id = config.token_ids.image_pad, config.token_ids.vision_start
    position_ids = torch.ones(3, *input_ids.shape, dtype=input_ids.dtype, device=input_ids.device)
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
            llm_grid_t, llm_grid_h, llm_grid_w = t.item(), h.item() // m, w.item() // m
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


# Copied from transformers 4.51.3 generation/logits_process.py RepetitionPenaltyLogitsProcessor.__call__
def repetition_penalty(input_ids: torch.Tensor, scores: torch.Tensor, penalty: float) -> torch.Tensor:
    """Scores of every id already in the sequence: / penalty if > 0, * penalty otherwise."""
    score = torch.gather(scores, 1, input_ids)
    score = torch.where(score < 0, score * penalty, score / penalty)
    return scores.scatter(1, input_ids, score)


# ---- policy -----------------------------------------------------------------------------------------------------------
class VLA0Policy(PreTrainedPolicy):
    config_class = VLA0Config
    config: VLA0Config
    _keep_in_fp32_modules = (
        "visual.rotary_pos_emb",
        "model.rotary_emb",
    )  # inv_freq stays float32 (as from_pretrained)
    _fsdp_modules = ("DecoderLayer", "VisionBlock")

    def __init__(self, config: VLA0Config):
        super().__init__(config)
        self.visual = VisionTransformer(config.vision)
        self.model = TextModel(config.text)
        self.lm_head = nn.Linear(config.text.hidden_size, config.text.vocab_size, bias=False)
        if config.text.tie_word_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight
        self.post_init()

    @property
    def capabilities(self) -> PolicyCapabilities:
        return PolicyCapabilities(stateful=self.config.ensemble > 1, supports_language=True)

    def embed(self, input_ids: torch.Tensor, pixel_values: torch.Tensor | None, image_grid_thw: torch.Tensor | None):
        """Token embeddings with the image features scattered over the <|image_pad|> tokens."""
        inputs_embeds = self.model.embed_tokens(input_ids)
        if pixel_values is not None:
            image_embeds = self.visual(pixel_values.type(self.visual.patch_embed.proj.weight.dtype), image_grid_thw)
            mask = (input_ids == self.config.token_ids.image_pad).unsqueeze(-1).expand_as(inputs_embeds)
            inputs_embeds = inputs_embeds.masked_scatter(
                mask, image_embeds.to(inputs_embeds.device, inputs_embeds.dtype)
            )
        return inputs_embeds

    def logits(self, input_ids, attention_mask, pixel_values, image_grid_thw) -> torch.Tensor:
        inputs_embeds = self.embed(input_ids, pixel_values, image_grid_thw)
        position_ids, _ = get_rope_index(input_ids, image_grid_thw, attention_mask, self.config)
        return self.lm_head(self.model(inputs_embeds, position_ids, attention_mask, None, 0))

    # ---- training ----------------------------------------------------------------------------------------------------
    def forward(self, input_ids, attention_mask, pixel_values, image_grid_thw, labels, **_: Any) -> PolicyOutput:
        logits = self.logits(input_ids, attention_mask, pixel_values, image_grid_thw).float()
        loss = F.cross_entropy(
            logits[..., :-1, :].reshape(-1, logits.shape[-1]),
            labels[..., 1:].reshape(-1).to(logits.device),
            ignore_index=IGNORE_INDEX,
        )
        return PolicyOutput(loss=loss, loss_dict={"ce": loss.detach()})

    # ---- inference ---------------------------------------------------------------------------------------------------
    def encode_observation(self, inputs: dict[str, Any], *, state: Any = None) -> dict[str, Any]:
        return inputs

    @torch.no_grad()
    def generate(
        self, input_ids: torch.Tensor, pixel_values: torch.Tensor, image_grid_thw: torch.Tensor
    ) -> torch.Tensor:
        """Greedy decoding of one prompt [1, L] (`GenerationMixin._sample` with the repetition penalty and the
        allow-list): the generated ids, <|im_end|> included."""
        tid, c = self.config.token_ids, self.config
        allowed = torch.tensor([*tid.digits, tid.space, tid.im_end], device=input_ids.device)
        attention_mask = torch.ones_like(input_ids)
        position_ids, rope_deltas = get_rope_index(input_ids, image_grid_thw, attention_mask, c)
        cache: list = [[] for _ in self.model.layers]
        hidden = self.model(
            self.embed(input_ids, pixel_values, image_grid_thw), position_ids, attention_mask, cache, 0
        )
        seq = input_ids
        for _ in range(c.max_new_tokens):
            scores = self.lm_head(hidden)[:, -1, :].to(copy=True, dtype=torch.float32)
            scores = repetition_penalty(seq, scores, c.repetition_penalty)
            mask = torch.full_like(scores, float("-inf"))
            mask[:, allowed] = 0
            next_token = torch.argmax(scores + mask, dim=-1)
            seq = torch.cat([seq, next_token[:, None]], dim=-1)
            if next_token.item() in (tid.im_end, tid.endoftext):
                break
            past = seq.shape[1] - 1
            attention_mask = torch.ones_like(seq)
            position_ids = (past + rope_deltas)[None].expand(3, -1, -1)  # [3, 1, 1]: the text position after `past`
            hidden = self.model(self.model.embed_tokens(seq[:, -1:]), position_ids, attention_mask, cache, past)
        return seq[0, input_ids.shape[1] :]

    def text(self, ids: torch.Tensor) -> str:
        """Generated ids -> text (only digits, spaces and the final <|im_end|>, which is dropped)."""
        tid = self.config.token_ids
        chars = {**{d: str(i) for i, d in enumerate(tid.digits)}, tid.space: " "}
        return "".join(chars[i] for i in ids.tolist() if i in chars)

    def init_state(self, batch_size: int, *, device: Any = None, dtype: torch.dtype | None = None) -> Any:
        return [[] for _ in range(batch_size)] if self.config.ensemble > 1 else None

    def reset_state(self, state: Any, done: torch.Tensor) -> Any:
        if state is not None:
            for i in done.nonzero().flatten().tolist():
                state[i] = []
        return state

    def ensemble(self, chunks: list[torch.Tensor], chunk: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """Temporal ensembling of the docs (eval_run's version 1 with action_horizon 1): the previous chunks, each
        advanced by one step, are averaged into the new chunk with `ensemble_weight` against 1; a chunk with one step
        left drops out. Elementwise float32, in the reference's order: older chunks first, the new one last."""
        acc, count = torch.zeros_like(chunk), torch.zeros_like(chunk)
        kept = []
        for old in chunks[-(self.config.ensemble - 1) :] if self.config.ensemble > 1 else []:
            if len(old) <= 1:
                continue
            old = old[1:]
            kept.append(old)
            acc[: len(old)] += self.config.ensemble_weight * old
            count[: len(old)] += self.config.ensemble_weight
        acc += chunk
        count += 1
        return acc / count, [*kept, chunk]

    def sample_actions(self, obs_enc: dict[str, Any], *, state: Any = None, generator=None, trace=False, **kw: Any):
        input_ids, attention_mask = obs_enc["input_ids"], obs_enc["attention_mask"]
        grid = obs_enc["image_grid_thw"]
        rows = torch.cat([grid.new_zeros(1), grid.prod(-1).cumsum(0)]).tolist()
        out, new_state = [], None if state is None else list(state)
        for b in range(len(input_ids)):
            ids = input_ids[b][attention_mask[b].bool()][None]
            generated = self.generate(ids, obs_enc["pixel_values"][rows[b] : rows[b + 1]], grid[b : b + 1])
            chunk = parse_action_text(self.text(generated.cpu()), self.config)
            if new_state is None:
                out.append(chunk)
            else:
                ensembled, new_state[b] = self.ensemble(new_state[b], chunk)
                out.append(ensembled[:1])
        return ActionOutput(actions=torch.stack(out).to(input_ids.device), state=new_state)
