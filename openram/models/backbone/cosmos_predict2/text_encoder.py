"""Cosmos-Predict2's text encoder: the original T5-11B's encoder half, in transformers' `T5EncoderModel` arithmetic
(bf16 weights, no autocast: linears and the position bias in bf16, layer-norm statistics and softmax in float32).
StarVLA's WM4A runs it on the instruction padded to a fixed length; padded positions get (non-zero) outputs, masked
only inside the attention. Tokenizer: `WanTokenizer(clean=False)` on the model folder's tokenizer.json (= transformers'
`T5TokenizerFast(padding="max_length", truncation=True)`).

Weights: `nvidia/Cosmos-Predict2-2B-Video2World/text_encoder` (transformers naming; the converter renames).
"""

from __future__ import annotations

import dataclasses

import torch
import torch.nn.functional as F
from torch import nn

from openram.models.backbone.wan.text_encoder import T5LayerNorm, T5RelativeEmbedding


@dataclasses.dataclass(frozen=True, kw_only=True)
class CosmosTextEncoderConfig:
    """Defaults are the original T5-11B (relu feed-forward, the relative position bias in the first block only)."""

    vocab: int = 32128
    dim: int = 1024
    dim_attn: int = 16384  # num_heads * d_kv (T5-11B: 128 x 128)
    dim_ffn: int = 65536
    num_heads: int = 128
    num_layers: int = 24
    num_buckets: int = 32


class T5SelfAttention(nn.Module):
    """transformers' `T5Attention` (no logit scaling, softmax in float32), the mask folded into the bias."""

    def __init__(self, dim: int, dim_attn: int, num_heads: int):
        super().__init__()
        self.num_heads, self.head_dim = num_heads, dim_attn // num_heads
        self.q = nn.Linear(dim, dim_attn, bias=False)
        self.k = nn.Linear(dim, dim_attn, bias=False)
        self.v = nn.Linear(dim, dim_attn, bias=False)
        self.o = nn.Linear(dim_attn, dim, bias=False)

    def forward(self, x: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
        b, n, c = x.shape[0], self.num_heads, self.head_dim
        q, k, v = (p(x).view(b, -1, n, c).transpose(1, 2) for p in (self.q, self.k, self.v))
        scores = torch.matmul(q, k.transpose(3, 2)) + bias
        attn = F.softmax(scores.float(), dim=-1).type_as(scores)
        return self.o(torch.matmul(attn, v).transpose(1, 2).contiguous().view(b, -1, n * c))


class T5ReluFeedForward(nn.Module):
    """transformers' `T5DenseActDense` (relu, not gated)."""

    def __init__(self, dim: int, dim_ffn: int):
        super().__init__()
        self.fc1 = nn.Linear(dim, dim_ffn, bias=False)
        self.fc2 = nn.Linear(dim_ffn, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.relu(self.fc1(x)))


class CosmosT5Block(nn.Module):
    pos_embedding: T5RelativeEmbedding  # first block only

    def __init__(self, c: CosmosTextEncoderConfig, first: bool):
        super().__init__()
        self.norm1 = T5LayerNorm(c.dim)
        self.attn = T5SelfAttention(c.dim, c.dim_attn, c.num_heads)
        self.norm2 = T5LayerNorm(c.dim)
        self.ffn = T5ReluFeedForward(c.dim, c.dim_ffn)
        if first:  # T5 computes the relative position bias in the first block and shares it
            self.pos_embedding = T5RelativeEmbedding(c.num_buckets, c.num_heads)

    def forward(self, x: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), bias)
        return x + self.ffn(self.norm2(x))


class CosmosTextEncoder(nn.Module):
    """Token ids [B, L] and mask [B, L] (0 = padding) -> [B, L, dim]. Frozen; run in eval mode."""

    def __init__(self, config: CosmosTextEncoderConfig):
        super().__init__()
        c = config
        self.token_embedding = nn.Embedding(c.vocab, c.dim)
        self.blocks = nn.ModuleList(CosmosT5Block(c, first=i == 0) for i in range(c.num_layers))
        self.norm = T5LayerNorm(c.dim)

    def forward(self, ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        x = self.token_embedding(ids)
        first = self.blocks[0]
        assert isinstance(first, CosmosT5Block)
        # the (1 - mask) * min additive mask, added to the first block's position bias and shared by all blocks
        extended = (1.0 - mask[:, None, None, :].to(x.dtype)) * torch.finfo(x.dtype).min
        bias = first.pos_embedding(x.shape[1]) + extended
        for block in self.blocks:
            x = block(x, bias)
        return self.norm(x)
