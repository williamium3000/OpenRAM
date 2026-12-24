# Copied from FastWAM (github.com/yuantianyuan01/FastWAM @7faa711, MIT): src/fastwam/models/wan22/wan_video_text_encoder.py
# Trimmed: the shared-position-bias variant, cross-attention inputs, 3-D masks, dropout (FastWAM runs the encoder in
# eval mode), init_weights, and the `lower` / `canonicalize` cleaners. The transformers AutoTokenizer is replaced by
# the `tokenizers` package on the same tokenizer.json (identical ids/masks to transformers 4.49, FastWAM's pin);
# ftfy (optional in the reference, not in its dependencies) is not applied.
"""UMT5-XXL encoder (Wan text encoder) and its tokenizer.

Weights: `DiffSynth-Studio/Wan-Series-Converted-Safetensors/models_t5_umt5-xxl-enc-bf16.safetensors` (keys as-is).
Tokenizer: `Wan-AI/Wan2.1-T2V-1.3B/google/umt5-xxl/tokenizer.json`.
"""

import dataclasses
import html
import math

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer
from torch import nn


def fp16_clamp(x):
    if x.dtype == torch.float16 and torch.isinf(x).any():
        clamp = torch.finfo(x.dtype).max - 1000
        x = torch.clamp(x, min=-clamp, max=clamp)
    return x


class GELU(nn.Module):  # tanh approximation, written out as in the reference
    def forward(self, x):
        return 0.5 * x * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * torch.pow(x, 3.0))))


class T5LayerNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        x = x * torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps)  # float32 statistics
        if self.weight.dtype in [torch.float16, torch.bfloat16]:
            x = x.type_as(self.weight)
        return self.weight * x


class T5Attention(nn.Module):
    def __init__(self, dim, dim_attn, num_heads):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim_attn // num_heads
        self.q = nn.Linear(dim, dim_attn, bias=False)
        self.k = nn.Linear(dim, dim_attn, bias=False)
        self.v = nn.Linear(dim, dim_attn, bias=False)
        self.o = nn.Linear(dim_attn, dim, bias=False)

    def forward(self, x, mask, pos_bias):
        b, n, c = x.size(0), self.num_heads, self.head_dim
        q = self.q(x).view(b, -1, n, c)
        k = self.k(x).view(b, -1, n, c)
        v = self.v(x).view(b, -1, n, c)

        attn_bias = x.new_zeros(b, n, q.size(1), k.size(1))
        attn_bias += pos_bias
        attn_bias.masked_fill_(mask.view(b, 1, 1, -1) == 0, torch.finfo(x.dtype).min)

        # T5 does not scale the logits; softmax in float32
        attn = torch.einsum("binc,bjnc->bnij", q, k) + attn_bias
        attn = F.softmax(attn.float(), dim=-1).type_as(attn)
        x = torch.einsum("bnij,bjnc->binc", attn, v)
        return self.o(x.reshape(b, -1, n * c))


class T5FeedForward(nn.Module):
    def __init__(self, dim, dim_ffn):
        super().__init__()
        self.gate = nn.Sequential(nn.Linear(dim, dim_ffn, bias=False), GELU())
        self.fc1 = nn.Linear(dim, dim_ffn, bias=False)
        self.fc2 = nn.Linear(dim_ffn, dim, bias=False)

    def forward(self, x):
        return self.fc2(self.fc1(x) * self.gate(x))


class T5RelativeEmbedding(nn.Module):
    """Bidirectional bucketed relative-position bias [1, heads, L, L]."""

    def __init__(self, num_buckets, num_heads, max_dist=128):
        super().__init__()
        self.num_buckets = num_buckets
        self.max_dist = max_dist
        self.embedding = nn.Embedding(num_buckets, num_heads)

    def forward(self, length):
        pos = torch.arange(length, device=self.embedding.weight.device)
        rel_pos = self._relative_position_bucket(pos.unsqueeze(0) - pos.unsqueeze(1))
        return self.embedding(rel_pos).permute(2, 0, 1).unsqueeze(0).contiguous()

    def _relative_position_bucket(self, rel_pos):
        num_buckets = self.num_buckets // 2
        rel_buckets = (rel_pos > 0).long() * num_buckets
        rel_pos = torch.abs(rel_pos)
        max_exact = num_buckets // 2
        log_ratio = torch.log(rel_pos.float() / max_exact) / math.log(self.max_dist / max_exact)
        rel_pos_large = max_exact + (log_ratio * (num_buckets - max_exact)).long()
        rel_pos_large = torch.min(rel_pos_large, torch.full_like(rel_pos_large, num_buckets - 1))
        rel_buckets += torch.where(rel_pos < max_exact, rel_pos, rel_pos_large)
        return rel_buckets


class T5Block(nn.Module):
    def __init__(self, dim, dim_attn, dim_ffn, num_heads, num_buckets):
        super().__init__()
        self.norm1 = T5LayerNorm(dim)
        self.attn = T5Attention(dim, dim_attn, num_heads)
        self.norm2 = T5LayerNorm(dim)
        self.ffn = T5FeedForward(dim, dim_ffn)
        self.pos_embedding = T5RelativeEmbedding(num_buckets, num_heads)

    def forward(self, x, mask):
        pos_bias = self.pos_embedding(x.size(1))
        x = fp16_clamp(x + self.attn(self.norm1(x), mask, pos_bias))
        return fp16_clamp(x + self.ffn(self.norm2(x)))


@dataclasses.dataclass(frozen=True, kw_only=True)
class WanTextEncoderConfig:
    """Defaults are UMT5-XXL."""

    vocab: int = 256384
    dim: int = 4096
    dim_attn: int = 4096
    dim_ffn: int = 10240
    num_heads: int = 64
    num_layers: int = 24
    num_buckets: int = 32


class WanTextEncoder(nn.Module):
    """UMT5-XXL encoder: token ids [B, L] and mask [B, L] (0 = padding) -> [B, L, dim]. Frozen; run in eval mode.

    Padded positions get (non-zero) outputs too; zeroing them is the caller's choice.
    """

    def __init__(self, config: WanTextEncoderConfig):
        super().__init__()
        c = config
        self.dim = c.dim
        self.token_embedding = nn.Embedding(c.vocab, c.dim)
        self.blocks = nn.ModuleList(
            T5Block(c.dim, c.dim_attn, c.dim_ffn, c.num_heads, c.num_buckets) for _ in range(c.num_layers)
        )
        self.norm = T5LayerNorm(c.dim)

    def forward(self, ids, mask):
        x = self.token_embedding(ids)
        for block in self.blocks:
            x = block(x, mask)
        return self.norm(x)


class WanTokenizer:
    """Tokenizes like FastWAM's `HuggingfaceTokenizer(seq_len=max_len, clean="whitespace")` with special tokens:
    collapse whitespace, append `</s>`, truncate to `max_len` (keeping `</s>`), right-pad with `<pad>`. `clean=False`:
    the text as given (transformers' `T5TokenizerFast(padding="max_length", truncation=True)`, as StarVLA's Wan)."""

    def __init__(self, tokenizer_file, max_len, clean=True):
        self.clean = clean
        self.tokenizer = Tokenizer.from_file(str(tokenizer_file))
        self.tokenizer.enable_truncation(max_len)
        self.tokenizer.enable_padding(length=max_len, pad_id=self.tokenizer.token_to_id("<pad>"), pad_token="<pad>")

    def __call__(self, texts: str | list[str]) -> tuple[torch.Tensor, torch.Tensor]:
        """-> ids [B, max_len] int64, mask [B, max_len] int64 (1 = token, 0 = padding)."""
        if isinstance(texts, str):
            texts = [texts]
        if self.clean:
            texts = [" ".join(html.unescape(html.unescape(t)).split()) for t in texts]
        encodings = self.tokenizer.encode_batch(texts)
        return torch.tensor([e.ids for e in encodings]), torch.tensor([e.attention_mask for e in encodings])
