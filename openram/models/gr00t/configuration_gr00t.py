"""GR00T N1.7 config (docs/models/gr00t.md). Defaults are the released `nvidia/GR00T-N1.7-LIBERO` checkpoints (their
config.json / processor_config.json; the normalization statistics are per suite and come from the converter) and
NVIDIA/Isaac-GR00T @708617f (Apache-2.0)."""

from __future__ import annotations

import dataclasses
from typing import ClassVar

from openram.configuration_utils import PolicyConfig
from openram.data.requirements import DataRequirements
from openram.models.backbone.qwen3_vl import Qwen3VLConfig, Qwen3VLTextConfig, Qwen3VLVisionConfig


def cosmos_reason2_2b(num_layers: int = 16) -> Qwen3VLConfig:
    """Cosmos-Reason2-2B (= Qwen3-VL-2B-Instruct's config.json / preprocessor_config.json), cut to its first
    `num_layers` decoder layers (GR00T's `select_layer`: the layers above are dropped)."""
    return Qwen3VLConfig(
        text=Qwen3VLTextConfig(hidden_size=2048, intermediate_size=6144, num_layers=num_layers, num_heads=16),
        vision=Qwen3VLVisionConfig(out_hidden_size=2048),
    )


@dataclasses.dataclass(frozen=True, kw_only=True)
class Gr00tHeadConfig:
    """GR00T N1.7's action head. The VLM's last hidden state goes through a LayerNorm (`vlln`) and a 4-layer
    self-attention transformer; a DiT (AdaLayerNorm on the flow time, every other block self-attention, the others
    cross-attending the VL tokens, alternately the text and the image tokens: `attend_text_every_n_blocks`) runs over
    [the state token, the noisy action tokens + learned positions]; the decoder reads the velocity off the action
    tokens. State / action encoders and the decoder have one weight set per embodiment (`max_num_embodiments`).
    Flow matching: t = (1 - Beta(alpha, beta)) * s; inference: `num_inference_steps` Euler steps from noise."""

    input_embedding_dim: int = 1536  # = num_heads x attention_head_dim
    hidden_size: int = 1024  # the DiT's output width (= the decoder's) and the state encoder's hidden width
    num_heads: int = 32
    attention_head_dim: int = 48
    num_layers: int = 32
    attend_text_every_n_blocks: int = 2
    vl_num_layers: int = 4
    vl_num_heads: int = 32
    vl_attention_head_dim: int = 64
    dropout: float = 0.2
    max_seq_len: int = 1024  # learned positions of the action tokens
    max_state_dim: int = 132
    max_action_dim: int = 132
    action_horizon: int = 40  # tokens the head denoises (the embodiment uses the first `Gr00tConfig.chunk`)
    max_num_embodiments: int = 32
    state_dropout_prob: float = 0.2  # training: a sample's state token zeroed
    noise_beta_alpha: float = 1.5
    noise_beta_beta: float = 1.0
    noise_s: float = 0.999
    num_timestep_buckets: int = 1000
    num_inference_steps: int = 4


@dataclasses.dataclass(kw_only=True, frozen=True)
class Gr00tConfig(PolicyConfig):
    model_type: ClassVar[str] = "gr00t"

    backbone: Qwen3VLConfig = dataclasses.field(default_factory=cosmos_reason2_2b)
    head: Gr00tHeadConfig = dataclasses.field(default_factory=Gr00tHeadConfig)

    # LIBERO_PANDA (`libero_sim`): projector 2; states x y z roll pitch yaw gripper(2), actions x .. yaw gripper
    embodiment_id: int = 2
    chunk: int = 16
    state_dim: int = 8
    action_dim: int = 7
    # min / max normalization to [-1, 1] (then clipped) with the checkpoint's statistics.json q01 / q99 (per suite)
    state_min: tuple[float, ...] = (0.0,) * 8
    state_max: tuple[float, ...] = (1.0,) * 8
    action_min: tuple[float, ...] = (0.0,) * 7
    action_max: tuple[float, ...] = (1.0,) * 7
    state_dropout_prob: float = 0.2  # training: the processor feeds zeros instead of the normalized state

    # images (eval): shortest edge to `image_size`, centre crop `crop_fraction`, shortest edge to `image_size` again
    # (cv2 INTER_AREA, albumentations' SmallestMaxSize / FractionalCenterCrop)
    cameras: tuple[str, ...] = ("image", "wrist_image")
    image_size: int = 256
    crop_fraction: float = 0.95
    # training: random crop instead of the centre one, then albumentations' ColorJitter(brightness, contrast,
    # saturation, hue) in a random order
    color_jitter: tuple[float, float, float, float] = (0.3, 0.4, 0.5, 0.08)
    formalize_language: bool = True  # lower case, punctuation removed

    def validate(self) -> None:
        if len(self.state_min) != self.state_dim or len(self.state_max) != self.state_dim:
            raise ValueError("state_min / state_max must have state_dim entries")
        if len(self.action_min) != self.action_dim or len(self.action_max) != self.action_dim:
            raise ValueError("action_min / action_max must have action_dim entries")
        if self.head.input_embedding_dim != self.head.num_heads * self.head.attention_head_dim:
            raise ValueError("head.input_embedding_dim must be num_heads x attention_head_dim")

    def data_requirements(self) -> DataRequirements:
        return DataRequirements(
            fps=None, obs_offsets=(0,), action_horizon=self.chunk, camera_roles=self.cameras, needs_language=True
        )
