"""Qwen3-VL config. Defaults are `Qwen/Qwen3-VL-4B-Instruct` (config.json, preprocessor_config.json, tokenizer)."""

from __future__ import annotations

import dataclasses
from typing import Literal


@dataclasses.dataclass(frozen=True, kw_only=True)
class Qwen3VLTextConfig:
    """Qwen3 decoder with interleaved mRoPE (`mrope_section`: rotary pairs for the time / height / width ids)."""

    vocab_size: int = 151936
    hidden_size: int = 2560
    intermediate_size: int = 9728
    num_layers: int = 36
    num_heads: int = 32
    num_kv_heads: int = 8
    head_dim: int = 128
    rope_theta: float = 5000000.0
    mrope_section: tuple[int, int, int] = (24, 20, 20)
    rms_norm_eps: float = 1e-6


@dataclasses.dataclass(frozen=True, kw_only=True)
class Qwen3VLVisionConfig:
    """ViT on 16 px patches over 2 frames, learned 48x48 position grid (bilinearly interpolated), 2x2 patch merger;
    the outputs of blocks `deepstack_layers` are merged too and added to the first decoder layers' outputs."""

    depth: int = 24
    hidden_size: int = 1024
    intermediate_size: int = 4096
    num_heads: int = 16
    patch_size: int = 16
    temporal_patch_size: int = 2
    spatial_merge_size: int = 2
    num_position_embeddings: int = 2304
    out_hidden_size: int = 2560
    deepstack_layers: tuple[int, ...] = (5, 11, 17)


@dataclasses.dataclass(frozen=True, kw_only=True)
class Qwen3VLTokenIds:
    endoftext: int = 151643  # the tokenizer's pad token
    vision_start: int = 151652
    image_pad: int = 151655


@dataclasses.dataclass(frozen=True, kw_only=True)
class Qwen3VLConfig:
    text: Qwen3VLTextConfig = dataclasses.field(default_factory=Qwen3VLTextConfig)
    vision: Qwen3VLVisionConfig = dataclasses.field(default_factory=Qwen3VLVisionConfig)
    token_ids: Qwen3VLTokenIds = dataclasses.field(default_factory=Qwen3VLTokenIds)
    # "flash_attention_2" (the reference's, CUDA + flash-attn) or "sdpa" (CPU tests; not bit-equal to the former)
    attn_implementation: Literal["flash_attention_2", "sdpa"] = "flash_attention_2"
    # image processor (Qwen2VLImageProcessorFast with the checkpoint's preprocessor_config.json)
    min_pixels: int = 65536
    max_pixels: int = 16777216
    image_mean: tuple[float, float, float] = (0.5, 0.5, 0.5)
    image_std: tuple[float, float, float] = (0.5, 0.5, 0.5)
