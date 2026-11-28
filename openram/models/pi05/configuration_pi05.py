"""π0.5 config (docs/models/pi05.md). Defaults are openpi's `pi05_libero` (openpi @215abfb, `Pi0Config(pi05=True,
action_horizon=10, discrete_state_input=False)`): PaliGemma (SigLIP So400m/14 + Gemma-2B) + a Gemma-300M action expert."""

from __future__ import annotations

import dataclasses
from typing import ClassVar

from openram.configuration_utils import PolicyConfig
from openram.data.requirements import DataRequirements


@dataclasses.dataclass(kw_only=True, frozen=True)
class SiglipConfig:
    hidden_size: int = 1152
    intermediate_size: int = 4304
    num_layers: int = 27
    num_heads: int = 16
    patch_size: int = 14
    image_size: int = 224
    layer_norm_eps: float = 1e-6


@dataclasses.dataclass(kw_only=True, frozen=True)
class GemmaConfig:
    hidden_size: int = 2048
    intermediate_size: int = 16384
    num_layers: int = 18
    num_heads: int = 8
    num_kv_heads: int = 1
    head_dim: int = 256
    rms_norm_eps: float = 1e-6
    rope_theta: float = 10000.0


@dataclasses.dataclass(kw_only=True, frozen=True)
class Pi05Config(PolicyConfig):
    model_type: ClassVar[str] = "pi05"

    vision: SiglipConfig = dataclasses.field(default_factory=SiglipConfig)
    vlm: GemmaConfig = dataclasses.field(default_factory=GemmaConfig)  # Gemma-2B, also embeds the prompt
    expert: GemmaConfig = dataclasses.field(
        default_factory=lambda: GemmaConfig(hidden_size=1024, intermediate_size=4096)
    )  # adaRMS-conditioned on the flow time; heads, head dim and depth must equal the VLM's (joint attention)
    vocab_size: int = 257152

    # Image slots in openpi's order (base_0_rgb, left_wrist_0_rgb, right_wrist_0_rgb). Slots past `cameras` are zero
    # images with a False mask: they are embedded all the same (LIBERO: the third one), as the reference does.
    cameras: tuple[str, ...] = ("image", "wrist_image")
    num_image_slots: int = 3
    max_token_len: int = 200  # prompt tokens, right-padded (openpi's max_token_len for pi05)
    bos_token_id: int = 2

    env_action_dim: int = 7  # the dataset's action dims; the model space is padded to action_dim with zeros
    action_dim: int = 32
    # Quantile statistics of the actions (float64, as openpi parses norm_stats.json): pi05_libero's
    # assets/physical-intelligence/libero/norm_stats.json. The state (normalized by openpi) is unused by pi05_libero.
    action_q01: tuple[float, ...] = (
        -0.747375, -0.796125, -0.9375, -0.11580300460159779, -0.16942972007393836, -0.194502209174633, -1.0,
    )  # fmt: skip
    action_q99: tuple[float, ...] = (
        0.937125, 0.8594999999999999, 0.937125, 0.1402260055720806, 0.18103543001413347, 0.3115457148551941, 0.9996,
    )  # fmt: skip
    action_horizon: int = 10
    num_inference_steps: int = 10

    # Training (JAX `Pi0.compute_loss` / `preprocess_observation`): t = Beta(1.5, 1) * 0.999 + 0.001; per-sample
    # image augmentation (non-wrist: crop 95% + resize back + rotate +-5 deg; all: color jitter).
    time_beta: tuple[float, float] = (1.5, 1.0)
    augment: bool = True
    gradient_checkpointing: bool = False

    def validate(self) -> None:
        if (self.expert.num_heads, self.expert.num_kv_heads, self.expert.head_dim, self.expert.num_layers) != (
            self.vlm.num_heads,
            self.vlm.num_kv_heads,
            self.vlm.head_dim,
            self.vlm.num_layers,
        ):
            raise ValueError("the action expert must have the VLM's heads, KV heads, head dim and depth")
        if len(self.cameras) > self.num_image_slots:
            raise ValueError(f"{len(self.cameras)} cameras do not fit {self.num_image_slots} image slots")
        if not len(self.action_q01) == len(self.action_q99) == self.env_action_dim <= self.action_dim:
            raise ValueError("action_q01 / action_q99 must have env_action_dim <= action_dim entries")

    @property
    def num_image_tokens(self) -> int:
        return (self.vision.image_size // self.vision.patch_size) ** 2

    def data_requirements(self) -> DataRequirements:
        return DataRequirements(
            fps=None,
            obs_offsets=(0,),
            action_horizon=self.action_horizon,
            camera_roles=self.cameras,
            needs_language=True,
        )
