"""Qwen2.5-VL config. Defaults are `Qwen/Qwen2.5-VL-3B-Instruct` (config.json, preprocessor_config.json, tokenizer)."""

from __future__ import annotations

import dataclasses
from typing import Literal


@dataclasses.dataclass(frozen=True, kw_only=True)
class Qwen2_5VLTextConfig:
    """Qwen2 decoder with mRoPE (`mrope_section`: rotary pairs for the time / height / width ids, in contiguous
    sections)."""

    vocab_size: int = 151936
    hidden_size: int = 2048
    intermediate_size: int = 11008
    num_layers: int = 36
    num_heads: int = 16
    num_kv_heads: int = 2
    rope_theta: float = 1000000.0
    mrope_section: tuple[int, ...] = (16, 24, 24)
    rms_norm_eps: float = 1e-6
    tie_word_embeddings: bool = True


@dataclasses.dataclass(frozen=True, kw_only=True)
class Qwen2_5VLVisionConfig:
    """ViT on 14 px patches over 2 frames, window attention but in `fullatt_blocks`, 2x2 patch merger."""

    depth: int = 32
    hidden_size: int = 1280
    intermediate_size: int = 3420
    num_heads: int = 16
    patch_size: int = 14
    temporal_patch_size: int = 2
    spatial_merge_size: int = 2
    window_size: int = 112
    fullatt_blocks: tuple[int, ...] = (7, 15, 23, 31)
    out_hidden_size: int = 2048


@dataclasses.dataclass(frozen=True, kw_only=True)
class Qwen2_5VLTokenIds:
    endoftext: int = 151643  # the tokenizer's pad token
    vision_start: int = 151652
    image_pad: int = 151655


@dataclasses.dataclass(frozen=True, kw_only=True)
class Qwen2_5VLConfig:
    text: Qwen2_5VLTextConfig = dataclasses.field(default_factory=Qwen2_5VLTextConfig)
    vision: Qwen2_5VLVisionConfig = dataclasses.field(default_factory=Qwen2_5VLVisionConfig)
    token_ids: Qwen2_5VLTokenIds = dataclasses.field(default_factory=Qwen2_5VLTokenIds)
    # "flash_attention_2": transformers 4.57.0's dispatch (StarVLA's reference; CUDA + flash-attn); "sdpa": 4.51.3's
    # SDPA path (VLA-0's reference; also the CPU tests). The two are not bit-equal to each other.
    attn_implementation: Literal["flash_attention_2", "sdpa"] = "flash_attention_2"
    # image processor (Qwen2VLImageProcessorFast with the checkpoint's preprocessor_config.json)
    min_pixels: int = 3136
    max_pixels: int = 12845056
    image_mean: tuple[float, float, float] = (0.48145466, 0.4578275, 0.40821073)
    image_std: tuple[float, float, float] = (0.26862954, 0.26130258, 0.27577711)
    system_prompt: str = "You are a helpful assistant."  # the chat template's default system turn
