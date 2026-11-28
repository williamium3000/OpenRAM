"""VLA-0 config (docs/models/vla0.md). Defaults are the released LIBERO checkpoint (HF `ankgoyal/vla0-libero`) and its
eval settings. Re-implemented from the paper and the spec (the reference code is CC BY-NC 4.0 and is not copied)."""

from __future__ import annotations

import dataclasses
from typing import ClassVar

from openram.configuration_utils import PolicyConfig
from openram.data.requirements import DataRequirements

# `physical-intelligence/libero` meta/stats.json `actions` min / max (float32 values; = the checkpoint's
# dataset_stats.pkl): the action range mapped to the integers 0..num_bins.
LIBERO_ACTION_MIN = (-0.9375, -0.9375, -0.9375, -0.2582142949104309, -0.375, -0.3675000071525574, -1.0)
LIBERO_ACTION_MAX = (0.9375, 0.9375, 0.9375, 0.3557142913341522, 0.375, 0.375, 1.0)


@dataclasses.dataclass(frozen=True, kw_only=True)
class TextConfig:
    """Qwen2.5-VL-3B language model."""

    vocab_size: int = 151936
    hidden_size: int = 2048
    intermediate_size: int = 11008
    num_layers: int = 36
    num_heads: int = 16
    num_kv_heads: int = 2
    rope_theta: float = 1000000.0
    mrope_section: tuple[int, ...] = (16, 24, 24)  # rotary pairs for the temporal / height / width position ids
    rms_norm_eps: float = 1e-6
    tie_word_embeddings: bool = True


@dataclasses.dataclass(frozen=True, kw_only=True)
class VisionConfig:
    """Qwen2.5-VL ViT: 14 px patches over 2 frames, window attention but in `fullatt_blocks`, 2x2 patch merger."""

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
class TokenIds:
    """Special ids of the Qwen2.5-VL tokenizer the model relies on."""

    endoftext: int = 151643  # padding (labels ignored)
    im_end: int = 151645  # end of a turn = end of the action text
    vision_start: int = 151652
    image_pad: int = 151655
    question_mark: int = 30  # '?': replaces masked action characters in training inputs
    digits: tuple[int, ...] = (15, 16, 17, 18, 19, 20, 21, 22, 23, 24)  # '0'..'9'
    space: int = 220


@dataclasses.dataclass(kw_only=True, frozen=True)
class VLA0Config(PolicyConfig):
    model_type: ClassVar[str] = "vla0"

    text: TextConfig = dataclasses.field(default_factory=TextConfig)
    vision: VisionConfig = dataclasses.field(default_factory=VisionConfig)
    token_ids: TokenIds = dataclasses.field(default_factory=TokenIds)

    # actions: `horizon` steps of `action_dim` values, each written as an integer 0..num_bins of the range [min, max]
    horizon: int = 8
    action_dim: int = 7
    num_bins: int = 1000
    action_min: tuple[float, ...] = LIBERO_ACTION_MIN
    action_max: tuple[float, ...] = LIBERO_ACTION_MAX

    # images: each camera's (square) frame is cropped to `crop_size` (center at inference, random in training), the
    # crops are tiled side by side into one image
    cameras: tuple[str, ...] = ("image", "wrist_image")
    frame_size: int = 256
    crop_size: int = 224
    image_mean: tuple[float, ...] = (0.48145466, 0.4578275, 0.40821073)
    image_std: tuple[float, ...] = (0.26862954, 0.26130258, 0.27577711)

    # training augmentation (torchvision ColorJitter factors; masked action characters)
    brightness: float = 0.2
    contrast: float = 0.2
    saturation: float = 0.2
    hue: float = 0.05
    mask_max_fraction: float = 0.4  # per sample: fraction ~ U(0, max) of the action characters is masked ...
    mask_skip_prob: float = 0.1  # ... except with this probability (no masking)

    # inference: greedy decoding over digits / space / <|im_end|>, repetition penalty of the checkpoint's generation
    # config; `ensemble` > 1: one action per call, the newest chunk's first action averaged with the matching actions
    # of the previous `ensemble - 1` chunks (weight 1 for the newest, `ensemble_weight` for each older one)
    repetition_penalty: float = 1.05
    max_new_tokens: int = 1024
    ensemble: int = 8
    ensemble_weight: float = 0.5

    def validate(self) -> None:
        if not (len(self.action_min) == len(self.action_max) == self.action_dim):
            raise ValueError("action_min / action_max must have action_dim entries")
        if self.ensemble < 1 or self.ensemble > self.horizon:
            raise ValueError(f"ensemble must be in [1, horizon], got {self.ensemble}")
        merge = self.vision.patch_size * self.vision.spatial_merge_size
        if self.crop_size % merge or self.crop_size > self.frame_size:
            raise ValueError(f"crop_size must be a multiple of {merge} and <= frame_size")

    @property
    def system_prompt(self) -> str:
        return (
            f"Analyze the input image and predict robot actions for the next {self.horizon} timesteps. Each action has "
            f"{self.action_dim} dimensions. Output a single sequence of {self.horizon * self.action_dim} integers "
            f"(0-{self.num_bins} each), representing the {self.horizon} timesteps sequentially. Provide only space "
            "separated numbers. Nothing else."
        )

    @property
    def num_image_tokens(self) -> int:
        m = self.vision.patch_size * self.vision.spatial_merge_size
        return (self.crop_size // m) * (self.crop_size * len(self.cameras) // m)

    def data_requirements(self) -> DataRequirements:
        return DataRequirements(
            fps=None, obs_offsets=(0,), action_horizon=self.horizon, camera_roles=self.cameras, needs_language=True
        )
