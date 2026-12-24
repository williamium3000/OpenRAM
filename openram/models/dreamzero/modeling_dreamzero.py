# Ported from DreamZero (github.com/dreamzero0/dreamzero @ab790c1, Apache-2.0): groot/vla/model/dreamzero/
# {modules/wan_video_dit_action_casual_chunk.py, modules/wan2_1_submodule.py, modules/wan2_1_attention.py,
# modules/flow_match_scheduler.py, modules/flow_unipc_multistep_scheduler.py, action_head/wan_flow_matching_action_tf.py}
# and groot/vla/model/n1_5/modules/action_encoder.py. Kept: the 14B DROID path (I2V, FlashAttention-2, polar RoPE, no
# TensorRT / LoRA / decoupled-noise variants). The reference's per-block attention loops are kept call for call, since
# FlashAttention's results depend on the shapes it is called with.
"""DreamZero: a Wan2.1-I2V-14B video DiT that also denoises action tokens, autoregressively in chunks.

Sequence per chunk: 2 latent video frames (880 tokens each for the 2x2-tiled DROID views), 24 action tokens and 1 state
token. Video and actions of a chunk share one diffusion timestep.

- Training (teacher forcing): [clean video; noisy video; actions; states] in one sequence. Clean frames attend causally
  by chunk (the first frame only to itself); a noisy chunk's video and actions attend to the clean frames before it
  and to its own noisy video, actions and state; states attend only to themselves.
- Inference: a KV cache of clean frames. Each call prefills the newly observed frames (real observations, not the
  predictions), then denoises the next chunk with 16 UniPC steps, half of which reuse the previous velocity, and text
  CFG on the video velocity. All new tokens attend to everything (unlike training: issue #61).
"""

from __future__ import annotations

import dataclasses
import functools
from typing import Any, ClassVar

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

from openram.modeling_utils import PreTrainedPolicy
from openram.models.backbone.wan.text_encoder import WanTextEncoder
from openram.models.dreamzero.configuration_dreamzero import DreamZeroConfig, DreamZeroDiTConfig
from openram.models.dreamzero.wan21 import CLIPVisionEncoder, WanVAEEncoder
from openram.outputs import ActionOutput, PolicyCapabilities, PolicyOutput


# ---- attention / embeddings -------------------------------------------------------------------------------------------
def attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """q [B, Lq, N, D], k / v [B, Lk, N, D] -> [B, Lq, N, D]. On CUDA the reference's FlashAttention-2 varlen call
    (batch flattened, every sequence full length); elsewhere SDPA (tests)."""
    b, lq, lk = q.shape[0], q.shape[1], k.shape[1]
    if not q.is_cuda:
        return F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)).transpose(1, 2)
    from flash_attn import flash_attn_varlen_func  # pyright: ignore[reportMissingImports]

    cu_q = torch.arange(0, (b + 1) * lq, lq, dtype=torch.int32, device=q.device)
    cu_k = torch.arange(0, (b + 1) * lk, lk, dtype=torch.int32, device=q.device)
    out = flash_attn_varlen_func(q.flatten(0, 1), k.flatten(0, 1), v.flatten(0, 1), cu_q, cu_k, lq, lk)
    return out.unflatten(0, (b, lq)).type(q.dtype)


def sinusoidal_embedding_1d(dim: int, position: torch.Tensor) -> torch.Tensor:
    half = dim // 2
    position = position.type(torch.float64)
    sinusoid = torch.outer(
        position, torch.pow(10000, -torch.arange(half, dtype=position.dtype, device=position.device).div(half))
    )
    return torch.cat([torch.cos(sinusoid), torch.sin(sinusoid)], dim=1)


def rope_params(max_seq_len: int, dim: int, theta: float = 10000) -> torch.Tensor:
    freqs = torch.outer(
        torch.arange(max_seq_len), 1.0 / torch.pow(theta, torch.arange(0, dim, 2).to(torch.float64).div(dim))
    )
    return torch.polar(torch.ones_like(freqs), freqs)


@functools.cache
def rope_tables(head_dim: int, device: torch.device) -> tuple[list[torch.Tensor], torch.Tensor, torch.Tensor]:
    """Complex128 RoPE tables, built on CPU as the reference: (frame / height / width), action, state."""
    d = head_dim
    video = [rope_params(1024, d - 4 * (d // 6)), rope_params(1024, 2 * (d // 6)), rope_params(1024, 2 * (d // 6))]
    return [t.to(device) for t in video], rope_params(1024 * 10, d).to(device), rope_params(1024, d).to(device)


def video_freqs(tables: list[torch.Tensor], f: int, h: int, w: int, start_frame: int) -> torch.Tensor:
    """[f * h * w, 1, head_dim / 2] complex: frame index from `start_frame`, then row, column."""
    return torch.cat(
        [
            tables[0][start_frame : start_frame + f].view(f, 1, 1, -1).expand(f, h, w, -1),
            tables[1][:h].view(1, h, 1, -1).expand(f, h, w, -1),
            tables[2][:w].view(1, 1, w, -1).expand(f, h, w, -1),
        ],
        dim=-1,
    ).reshape(f * h * w, 1, -1)


def rope_apply(x: torch.Tensor, freqs: torch.Tensor) -> torch.Tensor:
    """x [B, L, N, D] rotated by complex `freqs` [L, 1, D / 2] in float64 (returns float64)."""
    b, s, n, _ = x.shape
    x = torch.view_as_complex(x.to(torch.float64).reshape(b, s, n, -1, 2))
    return torch.view_as_real(x * freqs.unsqueeze(0)).flatten(3)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)).type_as(x) * self.weight


# ---- action / state encoders (GR00T N1.5's category-specific MLPs, one category) ---------------------------------------
class CategorySpecificLinear(nn.Module):
    def __init__(self, num_categories: int, input_dim: int, hidden_dim: int):
        super().__init__()
        self.W = nn.Parameter(0.02 * torch.randn(num_categories, input_dim, hidden_dim))
        self.b = nn.Parameter(torch.zeros(num_categories, hidden_dim))

    def forward(self, x: torch.Tensor, cat_ids: torch.Tensor) -> torch.Tensor:
        return torch.bmm(x, self.W[cat_ids]) + self.b[cat_ids].unsqueeze(1)


class CategorySpecificMLP(nn.Module):
    def __init__(self, num_categories: int, input_dim: int, hidden_dim: int, output_dim: int):
        super().__init__()
        self.layer1 = CategorySpecificLinear(num_categories, input_dim, hidden_dim)
        self.layer2 = CategorySpecificLinear(num_categories, hidden_dim, output_dim)

    def forward(self, x: torch.Tensor, cat_ids: torch.Tensor) -> torch.Tensor:
        return self.layer2(F.relu(self.layer1(x, cat_ids)), cat_ids)


class ActionEncoder(nn.Module):
    """`MultiEmbodimentActionEncoder`: W3(swish(W2([W1(a); sinusoid(t)]))) per action token."""

    def __init__(self, action_dim: int, hidden_size: int):
        super().__init__()
        self.hidden_size = hidden_size
        self.W1 = CategorySpecificLinear(1, action_dim, hidden_size)
        self.W2 = CategorySpecificLinear(1, 2 * hidden_size, hidden_size)
        self.W3 = CategorySpecificLinear(1, hidden_size, hidden_size)

    def forward(self, actions: torch.Tensor, timesteps: torch.Tensor, cat_ids: torch.Tensor) -> torch.Tensor:
        a_emb = self.W1(actions, cat_ids)
        half = self.hidden_size // 2
        exponent = -torch.arange(half, dtype=torch.float, device=timesteps.device) * (
            torch.log(torch.tensor(10000.0)) / half
        )  # the log on CPU, as the reference
        freqs = timesteps.float().unsqueeze(-1) * exponent.exp()
        tau = torch.cat([torch.sin(freqs), torch.cos(freqs)], dim=-1).to(dtype=a_emb.dtype)
        x = self.W2(torch.cat([a_emb, tau], dim=-1), cat_ids)
        return self.W3(x * torch.sigmoid(x), cat_ids)


# ---- DiT -------------------------------------------------------------------------------------------------------------
@dataclasses.dataclass
class Layout:
    """Token layout of one forward: `tokens_per_frame`, frames per chunk, actions / states per chunk."""

    tokens_per_frame: int
    frames_per_chunk: int
    actions_per_chunk: int
    states_per_chunk: int
    window_frames: int  # local attention window in frames (the inference KV cache is truncated to it)


class SelfAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int, eps: float):
        super().__init__()
        self.num_heads = num_heads
        self.q, self.k, self.v, self.o = (nn.Linear(dim, dim) for _ in range(4))
        self.norm_q, self.norm_k = RMSNorm(dim, eps), RMSNorm(dim, eps)

    def qkv(self, x: torch.Tensor):
        b, s = x.shape[:2]
        q = self.norm_q(self.q(x)).view(b, s, self.num_heads, -1)
        k = self.norm_k(self.k(x)).view(b, s, self.num_heads, -1)
        return q, k, self.v(x).view(b, s, self.num_heads, -1)

    def forward_train(self, x, freqs_video, freqs_register, n_register: int, lay: Layout):
        """Teacher forcing over [clean video; noisy video; actions; states] (`is_tf` with action tokens). The slices,
        concatenations and attention calls follow the reference one for one: they fix both the FlashAttention shapes
        and the order in which gradients of shared keys / values accumulate."""
        q, k, v = self.qkv(x)
        s = x.shape[1]
        half = (s - n_register) // 2
        rq_context = rope_apply(q[:, :half], freqs_video).type_as(v)
        rk_context = rope_apply(k[:, :half], freqs_video).type_as(v)
        rq_noisy = rope_apply(q[:, half:], freqs_register).type_as(v)
        rk_noisy = rope_apply(k[:, half:], freqs_register).type_as(v)
        roped_query = torch.cat([rq_context, rq_noisy], dim=1)
        roped_key = torch.cat([rk_context, rk_noisy], dim=1)
        fs = lay.tokens_per_frame
        n_blocks = (half // fs - 1) // lay.frames_per_chunk
        n_action = n_blocks * lay.actions_per_chunk
        clean_q, clean_k, clean_v = roped_query[:, :half], roped_key[:, :half], v[:, :half]
        noisy_q, noisy_k, noisy_v = (t[:, half : 2 * half] for t in (roped_query, roped_key, v))
        action_q, action_k, action_v = (t[:, 2 * half : 2 * half + n_action] for t in (roped_query, roped_key, v))
        state_q, state_k, state_v = (t[:, 2 * half + n_action :] for t in (roped_query, roped_key, v))
        x = torch.cat([
            self._clean(clean_q, clean_k, clean_v, n_blocks, lay),
            self._noisy_video(noisy_q, noisy_k, noisy_v, clean_k, clean_v, action_k, action_v, state_k, state_v,
                              n_blocks, lay),
            self._noisy_actions(action_q, action_k, action_v, clean_k, clean_v, noisy_k, noisy_v, state_k, state_v,
                                n_blocks, lay),
            self._states(state_q, state_k, state_v, n_blocks, lay),
        ], dim=1)  # fmt: skip
        return self.o(x.flatten(2))

    @staticmethod
    def _clean(q, k, v, n_blocks, lay):
        """`_process_clean_image_only`: the first frame sees itself; chunk i sees the first frame and the window."""
        fs, bs = lay.tokens_per_frame, lay.tokens_per_frame * lay.frames_per_chunk
        out = torch.empty_like(q)
        out[:, :fs] = attention(q[:, :fs], k[:, :fs], v[:, :fs])
        for i in range(n_blocks):
            start = fs + i * bs
            end = min(start + bs, q.shape[1])
            kv0 = max(fs, end - lay.window_frames * fs)
            ks = torch.cat([k[:, :fs], k[:, kv0:end]], dim=1)
            vs = torch.cat([v[:, :fs], v[:, kv0:end]], dim=1)
            out[:, start:end] = attention(q[:, start:end], ks, vs)
        return out

    @staticmethod
    def _noisy_video(q, k, v, clean_k, clean_v, action_k, action_v, state_k, state_v, n_blocks, lay):
        """`_process_noisy_image_blocks`: chunk i sees the clean frames before it, itself, its actions and state."""
        fs, bs = lay.tokens_per_frame, lay.tokens_per_frame * lay.frames_per_chunk
        na, ns = lay.actions_per_chunk, lay.states_per_chunk
        out = torch.empty_like(q)
        out[:, :fs] = attention(q[:, :fs], k[:, :fs], v[:, :fs])
        for i in range(n_blocks):
            start = fs + i * bs
            end = min(start + bs, q.shape[1])
            a, s = slice(i * na, (i + 1) * na), slice(i * ns, (i + 1) * ns)
            ks = torch.cat([clean_k[:, :start], k[:, start:end], action_k[:, a], state_k[:, s]], dim=1)
            vs = torch.cat([clean_v[:, :start], v[:, start:end], action_v[:, a], state_v[:, s]], dim=1)
            out[:, start:end] = attention(q[:, start:end], ks, vs)
        return out

    @staticmethod
    def _noisy_actions(q, k, v, clean_k, clean_v, noisy_k, noisy_v, state_k, state_v, n_blocks, lay):
        """`_process_noisy_action_blocks`: the same keys as the chunk's noisy video."""
        fs, bs = lay.tokens_per_frame, lay.tokens_per_frame * lay.frames_per_chunk
        na, ns = lay.actions_per_chunk, lay.states_per_chunk
        out = torch.empty_like(q)
        for i in range(n_blocks):
            a, s = slice(i * na, (i + 1) * na), slice(i * ns, (i + 1) * ns)
            start = fs + i * bs
            ks = torch.cat([clean_k[:, :start], noisy_k[:, start : start + bs], k[:, a], state_k[:, s]], dim=1)
            vs = torch.cat([clean_v[:, :start], noisy_v[:, start : start + bs], v[:, a], state_v[:, s]], dim=1)
            out[:, a] = attention(q[:, a], ks, vs)
        return out

    @staticmethod
    def _states(q, k, v, n_blocks, lay):
        """`_process_state_blocks`: each chunk's state sees only itself."""
        if n_blocks == 1:
            return attention(q, k, v)
        ns = lay.states_per_chunk
        out = torch.empty_like(q)
        for i in range(n_blocks):
            s = slice(i * ns, (i + 1) * ns)
            out[:, s] = attention(q[:, s], k[:, s], v[:, s])
        return out

    def forward_cached(self, x, freqs, n_register: int, cache: torch.Tensor, max_cache: int):
        """New tokens [video; actions; states] attend to the cached clean video and to all new tokens. Returns the
        output and the cache extended by the new video keys / values ([2, B, L, N, D], truncated to `max_cache`)."""
        q, k, v = self.qkv(x)
        rq, rk = rope_apply(q, freqs).type_as(v), rope_apply(k, freqs).type_as(v)
        n_video = x.shape[1] - n_register
        new_k = torch.cat([cache[0], rk[:, :n_video]], dim=1)[:, -max_cache:]
        new_v = torch.cat([cache[1], v[:, :n_video]], dim=1)[:, -max_cache:]
        if n_register:
            out = attention(
                torch.cat([rq[:, :n_video], rq[:, n_video:]], dim=1),
                torch.cat([new_k, rk[:, n_video:]], dim=1),
                torch.cat([new_v, v[:, n_video:]], dim=1),
            )
        else:
            out = attention(rq, new_k, new_v)
        return self.o(out.flatten(2)), torch.stack([new_k, new_v], dim=0)


class CrossAttention(nn.Module):
    """I2V cross-attention: text tokens and (separately projected) 257 CLIP tokens, outputs summed."""

    def __init__(self, dim: int, num_heads: int, eps: float):
        super().__init__()
        self.num_heads = num_heads
        self.q, self.k, self.v, self.o = (nn.Linear(dim, dim) for _ in range(4))
        self.k_img, self.v_img = nn.Linear(dim, dim), nn.Linear(dim, dim)
        self.norm_q, self.norm_k, self.norm_k_img = RMSNorm(dim, eps), RMSNorm(dim, eps), RMSNorm(dim, eps)

    def forward(self, x: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        b, n = x.shape[0], self.num_heads
        img, text = context[:, :257], context[:, 257:]
        q = self.norm_q(self.q(x)).view(b, -1, n, x.shape[-1] // n)
        k, v = self.norm_k(self.k(text)).view(*q.shape[:1], -1, *q.shape[2:]), self.v(text).view(b, -1, *q.shape[2:])
        out = attention(q, k, v)
        k_img = self.norm_k_img(self.k_img(img)).view(b, -1, *q.shape[2:])
        img_out = attention(q, k_img, self.v_img(img).view(b, -1, *q.shape[2:]))
        return self.o(out.flatten(2) + img_out.flatten(2))


class Block(nn.Module):
    def __init__(self, c: DreamZeroDiTConfig):
        super().__init__()
        self.norm1 = nn.LayerNorm(c.dim, eps=c.eps, elementwise_affine=False)
        self.self_attn = SelfAttention(c.dim, c.num_heads, c.eps)
        self.norm3 = nn.LayerNorm(c.dim, eps=c.eps, elementwise_affine=True)
        self.cross_attn = CrossAttention(c.dim, c.num_heads, c.eps)
        self.norm2 = nn.LayerNorm(c.dim, eps=c.eps, elementwise_affine=False)
        self.ffn = nn.Sequential(nn.Linear(c.dim, c.ffn_dim), nn.GELU(approximate="tanh"), nn.Linear(c.ffn_dim, c.dim))
        self.modulation = nn.Parameter(torch.randn(1, 6, c.dim) / c.dim**0.5)

    def forward(self, x, e, context, attn):
        """`attn(h)` -> (self-attention output, extra) runs the train or cached self-attention."""
        m = (self.modulation.unsqueeze(1) + e).chunk(6, dim=2)
        y, extra = attn(self.norm1(x) * (1 + m[1].squeeze(2)) + m[0].squeeze(2))
        x = x + y * m[2].squeeze(2)
        x = x + self.cross_attn(self.norm3(x), context)
        y = self.ffn(self.norm2(x) * (1 + m[4].squeeze(2)) + m[3].squeeze(2))
        return x + y * m[5].squeeze(2), extra


class Head(nn.Module):
    def __init__(self, c: DreamZeroDiTConfig):
        super().__init__()
        self.norm = nn.LayerNorm(c.dim, eps=c.eps, elementwise_affine=False)
        self.head = nn.Linear(c.dim, 4 * c.out_dim)
        self.modulation = nn.Parameter(torch.randn(1, 2, c.dim) / c.dim**0.5)

    def forward(self, x: torch.Tensor, e: torch.Tensor) -> torch.Tensor:
        m = (self.modulation.unsqueeze(1) + e.unsqueeze(2)).chunk(2, dim=2)
        return self.head(self.norm(x) * (1 + m[1].squeeze(2)) + m[0].squeeze(2))


class MLPProj(nn.Module):
    """CLIP tokens -> DiT width."""

    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.proj = nn.Sequential(nn.LayerNorm(in_dim), nn.Linear(in_dim, in_dim), nn.GELU(),
                                  nn.Linear(in_dim, out_dim), nn.LayerNorm(out_dim))  # fmt: skip

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)


class DreamZeroDiT(nn.Module):
    """`CausalWanModel`: Wan2.1-I2V DiT blocks over video tokens plus action and state tokens."""

    def __init__(self, c: DreamZeroDiTConfig):
        super().__init__()
        self.config = c
        self.state_encoder = CategorySpecificMLP(1, c.state_dim, c.hidden_size, c.dim)
        self.action_encoder = ActionEncoder(c.action_dim, c.dim)
        self.action_decoder = CategorySpecificMLP(1, c.dim, c.hidden_size, c.action_dim)
        self.patch_embedding = nn.Conv3d(c.in_dim, c.dim, kernel_size=(1, 2, 2), stride=(1, 2, 2))
        self.text_embedding = nn.Sequential(nn.Linear(c.text_dim, c.dim), nn.GELU(approximate="tanh"),
                                            nn.Linear(c.dim, c.dim))  # fmt: skip
        self.time_embedding = nn.Sequential(nn.Linear(c.freq_dim, c.dim), nn.SiLU(), nn.Linear(c.dim, c.dim))
        self.time_projection = nn.Sequential(nn.SiLU(), nn.Linear(c.dim, c.dim * 6))
        self.blocks = nn.ModuleList(Block(c) for _ in range(c.num_layers))
        self.head = Head(c)
        self.img_emb = MLPProj(c.clip_dim, c.dim)
        self.gradient_checkpointing = False

    def _tables(self, device):
        return rope_tables(self.config.dim // self.config.num_heads, device)

    def _time(self, timestep: torch.Tensor, dtype) -> tuple[torch.Tensor, torch.Tensor]:
        """Per-token timesteps [B, L] -> (time embedding e [B, L, dim], modulation e0 [B, L, 6, dim])."""
        b = timestep.shape[0]
        e = self.time_embedding(sinusoidal_embedding_1d(self.config.freq_dim, timestep.flatten()).type(dtype))
        e = e.unflatten(dim=0, sizes=(b, -1))
        return e, self.time_projection(e).unflatten(dim=2, sizes=(6, self.config.dim))

    def _context(self, text: torch.Tensor, clip: torch.Tensor) -> torch.Tensor:
        text = self.text_embedding(text)
        return torch.cat([self.img_emb(clip), text], dim=1)

    def _register(self, action, timestep_action, state):
        """Action + state tokens and their timesteps (a state token takes the timestep of its chunk's first action)."""
        cat_ids = torch.zeros(action.shape[0], dtype=torch.long, device=action.device)
        tokens = torch.cat([self.action_encoder(action, timestep_action, cat_ids),
                            self.state_encoder(state, cat_ids)], dim=1)  # fmt: skip
        timestep = torch.cat([timestep_action, timestep_action[:, :: timestep_action.shape[1] // state.shape[1]]], 1)
        return tokens, timestep, cat_ids

    def _out(self, x, e, seq_len, n_actions, cat_ids, grid):
        action = None if n_actions == 0 else self.action_decoder(x[:, seq_len : seq_len + n_actions], cat_ids)
        video = self.head(x[:, :seq_len], e[:, :seq_len])
        f, h, w = grid
        c = self.config.out_dim
        video = torch.einsum("bfhwpqrc->bcfphqwr", video.view(x.shape[0], f, h, w, 1, 2, 2, c))
        return video.reshape(x.shape[0], c, f, 2 * h, 2 * w), action

    def forward_train(self, x, timestep, context, clip, y, clean_x, action, timestep_action, state, lay: Layout):
        """Teacher-forcing forward: noisy latents `x` [B, 16, F, h, w] with per-frame `timestep` [B, F], clean latents
        `clean_x`, I2V conditioning `y` [B, 20, F, h, w], `action` [B, n_chunks * 24, A] with per-token timesteps,
        `state` [B, n_chunks, S]. Returns (video velocity [B, 16, F, h, w], action velocity [B, n_chunks * 24, A])."""
        x = self.patch_embedding(torch.cat([x, y.to(dtype=x.dtype)], dim=1))
        grid = tuple(x.shape[2:])
        tables, freqs_action, freqs_state = self._tables(x.device)
        freqs = video_freqs(tables, *grid, start_frame=0)
        x = x.flatten(start_dim=2).transpose(1, 2)
        b, seq_len, n_frames = x.shape[0], x.shape[1], timestep.shape[1]
        register, t_register, cat_ids = self._register(action, timestep_action, state)
        x = torch.cat([x, register], dim=1)
        timestep = timestep.unsqueeze(-1).expand(b, n_frames, seq_len // n_frames).reshape(b, -1)
        e, e0 = self._time(torch.cat([timestep, t_register], dim=1), x.dtype)
        context = self._context(context, clip)
        clean = self.patch_embedding(torch.cat([clean_x, y.to(dtype=clean_x.dtype)], dim=1))
        x = torch.cat([clean.flatten(start_dim=2).transpose(1, 2), x], dim=1)
        e0 = torch.cat([self._time(torch.zeros_like(timestep), x.dtype)[1], e0], dim=1)
        n_a, n_s = action.shape[1], state.shape[1]
        freqs_register = torch.cat(
            [freqs, freqs_action[:n_a].view(n_a, 1, -1), freqs_state[:n_s].view(n_s, 1, -1)], dim=0
        )

        def run(block, x):
            attn = functools.partial(self._train_attn, block.self_attn, freqs, freqs_register, n_a + n_s, lay)
            return block(x, e0, context, attn)[0]

        for block in self.blocks:
            if self.gradient_checkpointing and torch.is_grad_enabled():
                x = checkpoint(run, block, x, use_reentrant=False)
            else:
                x = run(block, x)
        return self._out(x[:, seq_len:], e, seq_len, n_a, cat_ids, grid)

    @staticmethod
    def _train_attn(attn: SelfAttention, freqs, freqs_register, n_register, lay, h):
        return attn.forward_train(h, freqs, freqs_register, n_register, lay), None

    def forward_cached(self, x, timestep, context, clip, y, caches, start_frame: int, lay: Layout,
                       action=None, timestep_action=None, state=None):  # fmt: skip
        """Cached forward over new latent frames `x` [B, 16, f, h, w] (first frame index `start_frame`) with
        `timestep` [B, f], plus the chunk's actions / state when denoising. Returns (video velocity, action velocity
        or None, the caches extended by these frames)."""
        x = self.patch_embedding(torch.cat([x, y.to(dtype=x.dtype)], dim=1))
        grid = tuple(x.shape[2:])
        tables, freqs_action, freqs_state = self._tables(x.device)
        freqs = video_freqs(tables, *grid, start_frame=start_frame)
        x = x.flatten(start_dim=2).transpose(1, 2)
        seq_len, n_frames = x.shape[1], timestep.shape[1]
        timestep = timestep.repeat_interleave((seq_len + n_frames - 1) // n_frames, dim=1)[:, :seq_len]
        n_a = n_register = 0
        cat_ids = None
        if action is not None:
            assert timestep_action is not None and state is not None
            register, t_register, cat_ids = self._register(action, timestep_action, state)
            x = torch.cat([x, register], dim=1)
            timestep = torch.cat([timestep, t_register], dim=1)
            n_a, n_register = action.shape[1], register.shape[1]
            idx, n_s = (start_frame - 1) // lay.frames_per_chunk, state.shape[1]
            freqs = torch.cat([freqs, freqs_action[idx * n_a : (idx + 1) * n_a].view(n_a, 1, -1),
                               freqs_state[idx * n_s : (idx + 1) * n_s].view(n_s, 1, -1)], dim=0)  # fmt: skip
        e, e0 = self._time(timestep, x.dtype)
        context = self._context(context, clip)
        max_cache = lay.window_frames * lay.tokens_per_frame
        new_caches = []
        for block, cache in zip(self.blocks, caches, strict=True):
            assert isinstance(block, Block)
            x, new = block(x, e0, context, functools.partial(block.self_attn.forward_cached, freqs=freqs,
                           n_register=n_register, cache=cache, max_cache=max_cache))  # fmt: skip
            new_caches.append(new)
        video, action_out = self._out(x, e, seq_len, n_a, cat_ids, grid)
        return video, action_out, new_caches


# ---- schedulers -------------------------------------------------------------------------------------------------------
class TrainSchedule:
    """`FlowMatchScheduler(shift, sigma_min=0, extra_one_step=True).set_timesteps(1000, training=True)`."""

    def __init__(self, shift: float, n: int = 1000):
        sigmas = torch.linspace(1.0, 0.0, n + 1)[:-1]
        self.sigmas = shift * sigmas / (1 + (shift - 1) * sigmas)
        self.timesteps = self.sigmas * n
        y = torch.exp(-2 * ((self.timesteps - n / 2) / n) ** 2)
        y_shifted = y - y.min()
        self.weights = y_shifted * (n / y_shifted.sum())

    def _index(self, timestep: torch.Tensor) -> torch.Tensor:
        return torch.argmin((self.timesteps.unsqueeze(1) - timestep.cpu().unsqueeze(0)).abs(), dim=0)

    def add_noise(self, x: torch.Tensor, noise: torch.Tensor, timestep: torch.Tensor) -> torch.Tensor:
        sigma = self.sigmas[self._index(timestep)].to(device=x.device, dtype=x.dtype)
        sigma = sigma.view(-1, *([1] * (x.ndim - 1)))
        return (1 - sigma) * x + sigma * noise

    def weight(self, timestep: torch.Tensor) -> torch.Tensor:
        return self.weights[self._index(timestep)]


def _alpha_sigma(sigma):
    return 1 - sigma, sigma


def _coefficients(h, rks):
    """The shared head of both updates: rks, hh, h * phi_1, B(h) = expm1(-h) (bh2), R, b."""
    hh = -h
    h_phi_1 = torch.expm1(hh)  # h\phi_1(h) = e^h - 1
    h_phi_k = h_phi_1 / hh - 1
    factorial_i = 1
    b_h = torch.expm1(hh)
    r, b = [], []
    for i in range(1, len(rks) + 1):
        r.append(torch.pow(rks, i - 1))
        b.append(h_phi_k * factorial_i / b_h)
        factorial_i *= i + 1
        h_phi_k = h_phi_k / hh - 1 / factorial_i
    return h_phi_1, b_h, torch.stack(r, dim=0), torch.stack(b, dim=0)


def _differences(sched, step_index: int, order: int, lambda_s0, h, m0, offset: int):
    rks, d1s = [], []
    for i in range(1, order):
        si = step_index - (i + offset)
        mi = sched.model_outputs[-(i + 1)]
        alpha_si, sigma_si = _alpha_sigma(sched.sigmas[si])
        lambda_si = torch.log(alpha_si) - torch.log(sigma_si)
        rk = (lambda_si - lambda_s0) / h
        rks.append(rk)
        d1s.append((mi - m0) / rk)
    rks.append(torch.ones((), dtype=sched.sigmas.dtype, device=sched.sigmas.device))
    return torch.stack(rks, dim=0), d1s


def uni_p(sched, model_output, sample, order: int, step_index: int):
    """`multistep_uni_p_bh_update` (bh2, x0 prediction), op for op: the reference torch.compiles it, so the op graph
    (not only the math) has to match for the same kernels."""
    m0 = sched.model_outputs[-1]
    x = sample
    alpha_t, sigma_t = _alpha_sigma(sched.sigmas[step_index + 1])
    alpha_s0, sigma_s0 = _alpha_sigma(sched.sigmas[step_index])
    lambda_t = torch.log(alpha_t) - torch.log(sigma_t)
    lambda_s0 = torch.log(alpha_s0) - torch.log(sigma_s0)
    h = lambda_t - lambda_s0
    rks, d1s = _differences(sched, step_index, order, lambda_s0, h, m0, offset=0)
    h_phi_1, b_h, _, _ = _coefficients(h, rks)
    if d1s:
        if order != 2:
            raise NotImplementedError("UniP order > 2")
        d1 = torch.stack(d1s, dim=1)
        rhos_p = torch.full((1,), 0.5, dtype=x.dtype, device=sched.sigmas.device)
    x_t_ = sigma_t / sigma_s0 * x - alpha_t * h_phi_1 * m0
    pred_res = torch.einsum("k,bkc...->bc...", rhos_p, d1) if d1s else 0
    x_t = x_t_ - alpha_t * b_h * pred_res
    return x_t.to(x.dtype)


def uni_c(sched, this_model_output, last_sample, this_sample, order: int, step_index: int):
    """`multistep_uni_c_bh_update` (bh2, x0 prediction), op for op (compiled in the reference too)."""
    m0 = sched.model_outputs[-1]
    x, model_t = last_sample, this_model_output
    alpha_t, sigma_t = _alpha_sigma(sched.sigmas[step_index])
    alpha_s0, sigma_s0 = _alpha_sigma(sched.sigmas[step_index - 1])
    lambda_t = torch.log(alpha_t) - torch.log(sigma_t)
    lambda_s0 = torch.log(alpha_s0) - torch.log(sigma_s0)
    h = lambda_t - lambda_s0
    rks, d1s = _differences(sched, step_index, order, lambda_s0, h, m0, offset=1)
    h_phi_1, b_h, r, b = _coefficients(h, rks)
    d1 = torch.stack(d1s, dim=1) if d1s else None
    if order == 1:
        rhos_c = torch.full((1,), 0.5, dtype=x.dtype, device=sched.sigmas.device)
    else:
        rhos_c = torch.linalg.solve_ex(r, b)[0].to(x.dtype)
    x_t_ = sigma_t / sigma_s0 * x - alpha_t * h_phi_1 * m0
    corr_res = torch.einsum("k,bkc...->bc...", rhos_c[:-1], d1) if d1 is not None else 0
    d1_t = model_t - m0
    x_t = x_t_ - alpha_t * b_h * (corr_res + rhos_c[-1] * d1_t)
    return x_t.to(x.dtype)


class UniPCScheduler:
    """`FlowUniPCMultistepScheduler` (order 2, bh2, x0 prediction, flow prediction, final sigma 0) as DreamZero sets
    it up: `num_train_timesteps=1000, shift=1` at construction, then `set_timesteps(steps, shift=sigma_shift)`.
    `uni_p` / `uni_c` are looked up at call time so `DreamZeroPolicy.compile_like_reference` can swap them."""

    def __init__(self, num_steps: int, shift: float, device, n: int = 1000):
        sigmas = 1.0 - np.linspace(1, 1 / n, n)[::-1].copy()
        sigmas = torch.from_numpy(sigmas).to(dtype=torch.float32, device=device)
        sigma_max, sigma_min = sigmas[0].item(), sigmas[-1].item()
        s = np.linspace(sigma_max, sigma_min, num_steps + 1).copy()[:-1]
        s = shift * s / (1 + (shift - 1) * s)
        self.timesteps = torch.from_numpy(s * n).to(device=device, dtype=torch.int64)
        self.sigmas = torch.from_numpy(np.concatenate([s, [0]]).astype(np.float32)).to(device=device)
        self.model_outputs: list[torch.Tensor | None] = [None, None]
        self.lower_order_nums = 0
        self.last_sample: torch.Tensor | None = None
        self.this_order = 1

    def step(self, model_output: torch.Tensor, sample: torch.Tensor, i: int) -> torch.Tensor:
        x0 = sample - self.sigmas[i] * model_output
        if i > 0 and self.last_sample is not None:
            sample = KERNELS["uni_c"](self, x0, self.last_sample, sample, self.this_order, i).clone()
        self.model_outputs = [self.model_outputs[1], x0]
        self.this_order = min(2, len(self.timesteps) - i, self.lower_order_nums + 1)
        self.last_sample = sample
        prev = KERNELS["uni_p"](self, model_output, sample, self.this_order, i).clone()
        self.lower_order_nums = min(self.lower_order_nums + 1, 2)
        return prev


KERNELS = {"uni_p": uni_p, "uni_c": uni_c}  # swapped for torch.compile'd versions by `compile_like_reference`


# ---- policy -----------------------------------------------------------------------------------------------------------
@dataclasses.dataclass
class EpisodeState:
    """What the policy carries between the calls of one episode (the reference keeps it on the action head)."""

    caches: list[list[torch.Tensor]]  # per prompt (cond, and the negative prompt under CFG), per layer [2, B, L, N, D]
    clip: torch.Tensor  # CLIP tokens of the episode's first frame [B, 257, 1280]
    y: torch.Tensor  # I2V conditioning [B, 20, 1 + max_chunks * frames_per_chunk, h, w]
    text_ids: torch.Tensor  # to restart the episode when the instruction changes
    start_frame: int = 0  # latent frames in the cache


class DreamZeroPolicy(PreTrainedPolicy):
    """`DreamZeroDiT` with its frozen UMT5 text encoder, CLIP image encoder and Wan2.1 VAE encoder.

    Model inputs (`DreamZeroProcessor`): `images` uint8 [B, T, H, W, 3] (the 2x2-tiled views), `state` [B, n, 64]
    normalized, `text_ids` / `text_mask` and `negative_ids` / `negative_mask` [B, 512]; for training `action`
    [B, n * 24, 32], `action_mask` [B, n * 24, 32], `has_real_action` [B].

    Inference is stateful (`EpisodeState`): the first call of an episode gets one frame, later calls the frames
    observed since (4: the reference duplicates each to fill a 2-latent-frame chunk).
    """

    config_class = DreamZeroConfig
    config: DreamZeroConfig
    default_capabilities: ClassVar[PolicyCapabilities] = PolicyCapabilities(
        stateful=True, outputs_video=True, supports_language=True
    )

    def __init__(self, config: DreamZeroConfig):
        super().__init__(config)
        self.dit = DreamZeroDiT(config.dit)
        self.dit.gradient_checkpointing = config.gradient_checkpointing
        self.text_encoder = WanTextEncoder(config.text_encoder)
        self.image_encoder = CLIPVisionEncoder(dim=config.dit.clip_dim, num_layers=config.clip_layers)
        self.vae = WanVAEEncoder(config.vae_dim, config.dit.out_dim)
        self.train_schedule = TrainSchedule(config.train_shift, config.num_train_timesteps)
        self.post_init()

    def frozen_modules(self) -> list[str]:
        return ["text_encoder", "image_encoder", "vae"]

    def compile_like_reference(self) -> None:
        """torch.compile what the reference compiles (`post_initialize`, `FlowUniPCMultistepScheduler`), with its
        settings: the inductor kernels round differently from eager, so per-bit parity needs the same compiled graphs
        (and, past dynamo's recompile limit, the same fallbacks to eager)."""

        def compile_(fn):
            return torch.compile(mode="reduce-overhead", fullgraph=True, dynamic=False)(fn)

        torch._dynamo.config.recompile_limit = 800  # the server's setting (process-wide): no eager fallbacks

        self.text_encoder.forward = compile_(self.text_encoder.forward)
        self.image_encoder.forward = compile_(self.image_encoder.forward)
        self.vae.encode_one = compile_(self.vae.encode_one)
        KERNELS["uni_p"], KERNELS["uni_c"] = compile_(uni_p), compile_(uni_c)

    def _dtype(self) -> torch.dtype:
        return self.dit.patch_embedding.weight.dtype

    def _layout(self, latent_hw: tuple[int, int]) -> Layout:
        c = self.config
        return Layout(latent_hw[0] // 2 * (latent_hw[1] // 2), c.frames_per_chunk, c.actions_per_chunk,
                      c.states_per_chunk, c.local_attn_frames)  # fmt: skip

    # ---- encoders ---------------------------------------------------------------------------------------------------
    @torch.no_grad()
    def encode_text(self, ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """`encode_prompt`: T5 embeddings in bf16, zeroed from each sample's length on (for every sample: the
        reference's batch quirk; a batch of one is exact)."""
        out = self.text_encoder(ids, mask).clone().to(dtype=torch.bfloat16)
        for n in mask.gt(0).sum(dim=1).long():
            out[:, n:] = 0
        return out

    def pixels(self, images: torch.Tensor, train: bool) -> torch.Tensor:
        """uint8 [B, T, H, W, 3] -> [B, 3, T, H, W] in [-1, 1] (`(x / 255 - 0.5) / 0.5`), in the model dtype: training
        normalizes in float32 then casts, inference casts then normalizes (as the reference's two code paths)."""
        x = images.permute(0, 4, 1, 2, 3).float() / 255.0
        if not train:
            x = x.to(self._dtype())
        b, c, t, h, w = x.shape
        x = x.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)
        # torchvision v2 `Normalize(0.5, 0.5)`: mean / std as [3, 1, 1] tensors
        half = torch.full((c, 1, 1), 0.5, dtype=x.dtype, device=x.device)
        x = x.sub(half).div_(half)
        return x.reshape(b, t, c, h, w).permute(0, 2, 1, 3, 4).to(self._dtype())

    @torch.no_grad()
    def encode_first_frame(self, image: torch.Tensor, num_frames: int):
        """`encode_image`: first frame [B, 3, 1, H, W] -> (CLIP tokens, I2V conditioning `y` [B, 20, F, h, w] = frame-0
        mask (4 channels) + VAE latents of the frame followed by zeros, the frame's latent [B, 16, 1, h, w])."""
        with torch.autocast(device_type=image.device.type, dtype=torch.bfloat16):
            b, _, _, h, w = image.shape
            clip = self.image_encoder(self.image_encoder.preprocess(image[:, :, 0])).clone()
            zeros = torch.zeros(b, 3, num_frames - 1, h, w, dtype=torch.bfloat16, device=image.device)
            y = self.vae(torch.cat([image, zeros], dim=2))
            mask = torch.zeros(b, 4, *y.shape[2:], dtype=y.dtype, device=image.device)
            mask[:, :, 0:1] = 1
            first = y[:, :, 0:1]
            y = torch.cat([mask, y], dim=1)
        return clip, y, first

    # ---- training ---------------------------------------------------------------------------------------------------
    def forward(self, **inputs: torch.Tensor) -> PolicyOutput:
        """Flow-matching loss (`WANPolicyHead.forward`): video MSE per frame + action MSE, each weighted by the
        Gaussian-bump training weight of its timestep. Random draws in the reference's order: video noise (CUDA),
        timesteps (CPU), action noise (CUDA)."""
        c, sched, n = self.config, self.train_schedule, self.config.num_train_timesteps
        dtype = self._dtype()
        actions, state = inputs["action"].to(dtype), inputs["state"].to(dtype)
        videos = self.pixels(inputs["images"], train=True)
        prompt = self.encode_text(inputs["text_ids"], inputs["text_mask"])
        with torch.no_grad():
            latents = self.vae(videos)
        clip, y, _ = self.encode_first_frame(videos[:, :, :1], videos.shape[2])
        noise = torch.randn_like(latents).transpose(1, 2)
        latents = latents.transpose(1, 2)  # [B, F, C, h, w]
        b, f = noise.shape[:2]
        t_id = torch.randint(0, n, (b, f))
        block = t_id[:, 1:].reshape(b, -1, c.frames_per_chunk)
        block[:, :, 1:] = block[:, :, 0:1]
        noise_action = torch.randn_like(actions)
        t_id_action = block.repeat(1, 1, actions.shape[1] // (f - 1)).reshape(b, -1)
        t_id = torch.cat([t_id[:, :1], block.reshape(b, -1)], dim=1)
        timestep = sched.timesteps[t_id].to(latents.device)
        noisy = sched.add_noise(latents.flatten(0, 1), noise.flatten(0, 1), timestep.flatten(0, 1)).unflatten(
            0, (b, f)
        )
        target = (noise - latents).transpose(1, 2)
        t_action = sched.timesteps[t_id_action].to(latents.device)
        noisy_action = sched.add_noise(actions.flatten(0, 1), noise_action.flatten(0, 1), t_action.flatten(0, 1))
        noisy_action = noisy_action.unflatten(0, actions.shape[:2])
        target_action = noise_action - actions

        with torch.autocast(device_type=latents.device.type, dtype=torch.bfloat16):
            pred, pred_action = self.dit.forward_train(
                noisy.transpose(1, 2), timestep, prompt, clip, y, latents.transpose(1, 2), noisy_action, t_action,
                state, self._layout(latents.shape[-2:]),
            )  # fmt: skip
            assert pred_action is not None
            loss_v = F.mse_loss(pred.float(), target.float(), reduction="none").mean(dim=(1, 3, 4))
            loss_v = (loss_v * sched.weight(timestep.flatten(0, 1)).unflatten(0, (b, f)).to(loss_v.device)).mean()
            loss_a = F.mse_loss(pred_action.float(), target_action.float(), reduction="none") * inputs["action_mask"]
            loss_a = inputs["has_real_action"][:, None].float() * loss_a
            w_a = sched.weight(t_action.flatten(0, 1)).unflatten(0, actions.shape[:2]).to(loss_a.device)
            loss_a = (loss_a.mean(dim=2) * w_a).mean()
            loss = loss_v + loss_a
        return PolicyOutput(loss=loss, loss_dict={"dynamics": loss_v.detach(), "action": loss_a.detach()})

    # ---- inference --------------------------------------------------------------------------------------------------
    def _prompts(self, inputs) -> list[torch.Tensor]:
        prompts = [self.encode_text(inputs["text_ids"], inputs["text_mask"])]
        if self.config.cfg_scale != 1.0:
            prompts.append(self.encode_text(inputs["negative_ids"], inputs["negative_mask"]))
        return prompts

    @torch.no_grad()
    def encode_observation(self, inputs: dict[str, torch.Tensor], *, state: EpisodeState | None = None) -> Any:
        """`lazy_joint_video_action` up to the denoising loop: (re)start the episode if needed, encode the prompts,
        write the newly observed frames to the KV cache. Returns (episode state, prompt embeddings, state input)."""
        c = self.config
        videos = self.pixels(inputs["images"], train=False)
        if (
            state is None
            or not torch.equal(state.text_ids, inputs["text_ids"])
            or videos.shape[2] == 1
            or state.start_frame >= c.local_attn_frames
        ):
            state = None
        prompts = self._prompts(inputs)
        h, w = videos.shape[-2:]
        lay = self._layout((h // 8, w // 8))
        if state is None:
            image = videos[:, :, -1:] if videos.shape[2] in (4, 9) else videos[:, :, :1]
            clip, y, first = self.encode_first_frame(image, c.num_frames)
            heads, head_dim = c.dit.num_heads, c.dit.dim // c.dit.num_heads
            empty = torch.zeros([2, first.shape[0], 0, heads, head_dim], dtype=first.dtype, device=first.device)
            state = EpisodeState(
                caches=[[empty] * c.dit.num_layers for _ in prompts],
                clip=clip.to(first.dtype), y=y.to(first.dtype), text_ids=inputs["text_ids"],
            )  # fmt: skip
            self._prefill(state, first, prompts, 0, lay)
            state.start_frame = 1
        else:
            if (videos.shape[2] - 1) // 4 != c.frames_per_chunk:
                if videos.shape[2] // 4 != c.frames_per_chunk:
                    videos = torch.repeat_interleave(videos, c.frames_per_chunk // (videos.shape[2] // 4), dim=2)
                videos = torch.cat([videos[:, :, 0:1], videos], dim=2)
            latents = self.vae(videos)[:, :, -c.frames_per_chunk :]
            self._prefill(state, latents, prompts, state.start_frame - c.frames_per_chunk, lay)
        return state, prompts, inputs["state"].to(torch.bfloat16), lay

    def _y(self, state: EpisodeState, start: int, n: int) -> torch.Tensor:
        return state.y[:, :, start : start + n] if start + n <= state.y.shape[2] else state.y[:, :, -n:]

    def _prefill(self, state: EpisodeState, latents, prompts, start: int, lay: Layout):
        """Write clean latent frames [B, 16, f, h, w] starting at frame `start` to every prompt's cache."""
        timestep = torch.zeros(latents.shape[0], latents.shape[2], dtype=torch.int64, device=latents.device)
        y = self._y(state, start, latents.shape[2])
        for i, prompt in enumerate(prompts):
            _, _, caches = self.dit.forward_cached(
                latents, timestep, prompt, state.clip, y, state.caches[i], start, lay
            )
            state.caches[i] = [cache.clone() for cache in caches]

    @torch.no_grad()
    def sample_actions(self, obs_enc, *, state=None, generator=None, trace=False, **kw) -> ActionOutput:
        """The denoising loop of `lazy_joint_video_action` -> normalized actions [B, 24, 32]; `aux["video"]` holds
        the chunk's denoised latents (with the first frame's on an episode's first call)."""
        c = self.config
        episode, prompts, proprio, lay = obs_enc
        b, (h, w) = proprio.shape[0], episode.y.shape[-2:]
        device = episode.y.device
        noise = torch.randn((b, c.dit.out_dim, c.frames_per_chunk, h, w), generator=torch.Generator(device).manual_seed(
            c.seed), device=device, dtype=torch.bfloat16)  # fmt: skip
        actions = torch.randn((b, c.actions_per_chunk, c.dit.action_dim), dtype=torch.bfloat16, device=device,
                              generator=torch.Generator(device).manual_seed(c.seed))  # fmt: skip
        video = noise.transpose(1, 2)  # [B, f, C, h, w], as the reference's scheduler sees it
        sched_v = UniPCScheduler(c.num_inference_steps, c.sigma_shift, device, c.num_train_timesteps)
        sched_a = UniPCScheduler(c.num_inference_steps, c.sigma_shift, device, c.num_train_timesteps)
        start = episode.start_frame
        y = self._y(episode, start, c.frames_per_chunk)
        history: list[tuple[torch.Tensor, torch.Tensor]] = []
        countdown = 0
        for i in range(c.num_inference_steps):
            t_video, t_action = sched_v.timesteps[i], sched_a.timesteps[i]
            run = c.dit_step_mask[i]
            if c.dynamic_step_skip:
                run, countdown = _dynamic_skip(history, countdown)
            if run:
                preds = []
                for prompt, caches in zip(prompts, episode.caches, strict=True):
                    v, a, _ = self.dit.forward_cached(
                        video.transpose(1, 2), torch.ones([b, c.frames_per_chunk], dtype=torch.int64,
                        device=device) * t_video, prompt, episode.clip, y, caches, start, lay, actions,
                        torch.ones([b, c.actions_per_chunk], dtype=torch.int64, device=device) * t_action, proprio,
                    )  # fmt: skip
                    assert a is not None
                    preds.append((v.clone(), a.clone()))
                flow, flow_action = preds[0]
                if len(preds) > 1:
                    flow = preds[1][0] + c.cfg_scale * (preds[0][0] - preds[1][0])
                history = [*history[-1:], (flow, flow_action)]
            flow, flow_action = history[-1]
            video = sched_v.step(flow.transpose(1, 2), video, i)
            actions = sched_a.step(flow_action, actions, i)
        out = video.transpose(1, 2)
        if start == 1:
            out = torch.cat([episode.y[:, 4:, :1], out], dim=2)
        episode.start_frame += c.frames_per_chunk
        return ActionOutput(actions=actions, state=episode, aux={"video": out})

    def reset_state(self, state: Any, done: torch.Tensor) -> Any:
        return None if bool(done.any()) else state


def _dynamic_skip(history, countdown: int) -> tuple[bool, int]:
    """`should_run_model` with DYNAMIC_CACHE_SCHEDULE: (run the DiT?, new countdown)."""
    if len(history) < 2:
        return True, countdown
    if countdown > 1:
        return False, countdown - 1
    if countdown == 1:
        return True, 0
    sim = F.cosine_similarity(history[-1][0].flatten(1).float(), history[-2][0].flatten(1).float(), dim=1).mean()
    for threshold, skip in ((0.95, 4), (0.93, 2)):
        if sim > threshold:
            return False, skip
    return True, countdown
