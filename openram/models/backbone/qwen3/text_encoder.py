# Copied from transformers 4.51.3 (Apache-2.0): src/transformers/models/qwen3/modeling_qwen3.py
# Trimmed to the FLUX.2 `Qwen3Embedder` use (black-forest-labs/flux2 @50fe516: src/flux2/text_encoder.py): a
# right-padded prompt through the first `max(output_layers)` decoder layers, returning `hidden_states[i]` (index 0 =
# embeddings) for i in `output_layers`, concatenated. Dropped the KV cache, generation, LM head, final norm (only
# applied after the last layer), sliding window, dropout, flash / eager attention: attention is SDPA with the same
# additive float mask transformers builds for a padded batch. The rotary `inv_freq` is computed in forward (float32)
# instead of a buffer, so casting the module to bf16 cannot round it (transformers keeps it float32).
# The transformers tokenizer is replaced by the `tokenizers` package on the same tokenizer.json, with the chat
# template rendered as a fixed string (Qwen3 `apply_chat_template(add_generation_prompt=True, enable_thinking=False)`
# for one user turn).
"""Qwen3 text encoder for FLUX.2 [klein] and its tokenizer.

Weights: `Qwen/Qwen3-4B/model-*.safetensors` via `load_qwen3_state_dict`. Tokenizer: `Qwen/Qwen3-4B/tokenizer.json`.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from tokenizers import Tokenizer
from torch import nn

CHAT_TEMPLATE = "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
PAD_TOKEN = "<|endoftext|>"


@dataclasses.dataclass(frozen=True, kw_only=True)
class Qwen3TextEncoderConfig:
    """Defaults are Qwen3-4B with the FLUX.2 [klein] 4B output layers (`OUTPUT_LAYERS_QWEN3`): 3 x 2560 = 7680."""

    vocab_size: int = 151936
    hidden_size: int = 2560
    intermediate_size: int = 9728
    num_heads: int = 32
    num_kv_heads: int = 8
    head_dim: int = 128
    rope_theta: float = 1000000.0
    rms_norm_eps: float = 1e-6
    output_layers: tuple[int, ...] = (9, 18, 27)


class Qwen3RMSNorm(nn.Module):
    def __init__(self, hidden_size, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states):
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * hidden_states.to(input_dtype)


class Qwen3MLP(nn.Module):
    def __init__(self, c: Qwen3TextEncoderConfig):
        super().__init__()
        self.gate_proj = nn.Linear(c.hidden_size, c.intermediate_size, bias=False)
        self.up_proj = nn.Linear(c.hidden_size, c.intermediate_size, bias=False)
        self.down_proj = nn.Linear(c.intermediate_size, c.hidden_size, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


def rotate_half(x):
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    batch, num_key_value_heads, slen, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
    return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)


class Qwen3Attention(nn.Module):
    def __init__(self, c: Qwen3TextEncoderConfig):
        super().__init__()
        self.head_dim = c.head_dim
        self.num_key_value_groups = c.num_heads // c.num_kv_heads
        self.q_proj = nn.Linear(c.hidden_size, c.num_heads * c.head_dim, bias=False)
        self.k_proj = nn.Linear(c.hidden_size, c.num_kv_heads * c.head_dim, bias=False)
        self.v_proj = nn.Linear(c.hidden_size, c.num_kv_heads * c.head_dim, bias=False)
        self.o_proj = nn.Linear(c.num_heads * c.head_dim, c.hidden_size, bias=False)
        self.q_norm = Qwen3RMSNorm(c.head_dim, eps=c.rms_norm_eps)  # on the head dim only
        self.k_norm = Qwen3RMSNorm(c.head_dim, eps=c.rms_norm_eps)

    def forward(self, hidden_states, cos, sin, attention_mask):
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)
        q = self.q_norm(self.q_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        k = self.k_norm(self.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        v = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)
        q, k = (q * cos) + (rotate_half(q) * sin), (k * cos) + (rotate_half(k) * sin)
        k, v = repeat_kv(k, self.num_key_value_groups), repeat_kv(v, self.num_key_value_groups)
        out = F.scaled_dot_product_attention(
            q.contiguous(), k.contiguous(), v.contiguous(), attn_mask=attention_mask, scale=self.head_dim**-0.5
        )
        return self.o_proj(out.transpose(1, 2).contiguous().reshape(*input_shape, -1).contiguous())


class Qwen3DecoderLayer(nn.Module):
    def __init__(self, c: Qwen3TextEncoderConfig):
        super().__init__()
        self.self_attn = Qwen3Attention(c)
        self.mlp = Qwen3MLP(c)
        self.input_layernorm = Qwen3RMSNorm(c.hidden_size, eps=c.rms_norm_eps)
        self.post_attention_layernorm = Qwen3RMSNorm(c.hidden_size, eps=c.rms_norm_eps)

    def forward(self, hidden_states, cos, sin, attention_mask):
        hidden_states = hidden_states + self.self_attn(self.input_layernorm(hidden_states), cos, sin, attention_mask)
        return hidden_states + self.mlp(self.post_attention_layernorm(hidden_states))


class Qwen3TextEncoder(nn.Module):
    """Token ids [B, L] and mask [B, L] (0 = padding, right-padded) -> [B, L, len(output_layers) * hidden_size].

    Frozen. Padded positions get (unused) outputs too.
    """

    def __init__(self, config: Qwen3TextEncoderConfig):
        super().__init__()
        c = self.config = config
        self.embed_tokens = nn.Embedding(c.vocab_size, c.hidden_size)
        self.layers = nn.ModuleList(Qwen3DecoderLayer(c) for _ in range(max(c.output_layers)))

    def rotary(self, x: torch.Tensor, length: int) -> tuple[torch.Tensor, torch.Tensor]:
        """cos / sin [1, L, head_dim] in float32, cast to the dtype of `x`. `inv_freq` is computed on CPU, as
        transformers does at init."""
        c = self.config
        inv_freq = 1.0 / (c.rope_theta ** (torch.arange(0, c.head_dim, 2, dtype=torch.int64).float() / c.head_dim))
        inv_freq = inv_freq.to(x.device)
        position_ids = torch.arange(length, device=x.device)[None]
        freqs = (inv_freq[None, :, None].float() @ position_ids[:, None, :].float()).transpose(1, 2)
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos().to(x.dtype), emb.sin().to(x.dtype)

    def forward(self, ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        x = self.embed_tokens(ids)
        b, n = ids.shape
        allowed = torch.ones(n, n, dtype=torch.bool, device=x.device).tril()[None] & mask.bool()[:, None, :]
        bias = torch.zeros(b, 1, n, n, dtype=x.dtype, device=x.device)
        bias = bias.masked_fill(~allowed[:, None], torch.finfo(x.dtype).min)  # causal + padded keys
        cos, sin = self.rotary(x, n)
        hidden_states = [x]
        for layer in self.layers:
            x = layer(x, cos, sin, bias)
            hidden_states.append(x)
        return torch.cat([hidden_states[i] for i in self.config.output_layers], dim=-1)


def load_qwen3_state_dict(model_dir: str | Path, config: Qwen3TextEncoderConfig) -> dict[str, torch.Tensor]:
    """`Qwen3TextEncoder` weights from a transformers Qwen3 checkpoint (sharded safetensors): `model.` prefix
    removed; the final norm and the layers past `max(output_layers)` are dropped."""
    model_dir = Path(model_dir)
    files = sorted(set(json.loads((model_dir / "model.safetensors.index.json").read_text())["weight_map"].values()))
    num_layers = max(config.output_layers)
    out = {}
    for file in files:
        for key, value in load_file(model_dir / file).items():
            key = key.removeprefix("model.")
            if key == "norm.weight" or (key.startswith("layers.") and int(key.split(".")[1]) >= num_layers):
                continue
            out[key] = value
    return out


class Qwen3Tokenizer:
    """Tokenizes like FLUX.2 / ImageWAM: one user turn through the Qwen3 chat template (no thinking), then
    `padding="max_length"`, truncation to `max_len` (right side), right padding with `<|endoftext|>`."""

    def __init__(self, tokenizer_file, max_len):
        self.tokenizer = Tokenizer.from_file(str(tokenizer_file))
        self.tokenizer.enable_truncation(max_len)
        self.tokenizer.enable_padding(
            length=max_len, pad_id=self.tokenizer.token_to_id(PAD_TOKEN), pad_token=PAD_TOKEN
        )

    def __call__(self, texts: str | list[str]) -> tuple[torch.Tensor, torch.Tensor]:
        """-> ids [B, max_len] int64, mask [B, max_len] int64 (1 = token, 0 = padding)."""
        if isinstance(texts, str):
            texts = [texts]
        encodings = self.tokenizer.encode_batch([CHAT_TEMPLATE.format(t) for t in texts])
        return torch.tensor([e.ids for e in encodings]), torch.tensor([e.attention_mask for e in encodings])
