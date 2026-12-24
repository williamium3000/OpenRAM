"""SmolVLM config. Defaults are `HuggingFaceTB/SmolVLM-500M-Instruct` and `SmolVLM2-500M-Video-Instruct` (config.json):
the two share the network (Idefics3 / SmolVLM in transformers 4.57, the same code)."""

from __future__ import annotations

import dataclasses


@dataclasses.dataclass(frozen=True, kw_only=True)
class SmolVLMVisionConfig:
    """SigLIP vision tower on `image_size` / `patch_size` patches per side (position embeddings of that grid)."""

    hidden_size: int = 768
    intermediate_size: int = 3072
    num_layers: int = 12
    num_heads: int = 12
    image_size: int = 512
    patch_size: int = 16
    layer_norm_eps: float = 1e-6


@dataclasses.dataclass(frozen=True, kw_only=True)
class SmolVLMTextConfig:
    """Llama decoder (SmolLM2)."""

    vocab_size: int = 49280
    hidden_size: int = 960
    intermediate_size: int = 2560
    num_layers: int = 32
    num_heads: int = 15
    num_kv_heads: int = 5
    head_dim: int = 64
    rope_theta: float = 100000.0
    rms_norm_eps: float = 1e-5
    pad_token_id: int = 2  # <|im_end|>: the embedding's padding_idx (its row gets no gradient)


@dataclasses.dataclass(frozen=True, kw_only=True)
class SmolVLMConfig:
    vision: SmolVLMVisionConfig = dataclasses.field(default_factory=SmolVLMVisionConfig)
    text: SmolVLMTextConfig = dataclasses.field(default_factory=SmolVLMTextConfig)
    scale_factor: int = 4  # connector pixel shuffle: scale_factor^2 patches -> one text token
