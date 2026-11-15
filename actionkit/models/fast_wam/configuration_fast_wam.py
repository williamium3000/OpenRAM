"""FastWAM config (docs/models/fast_wam.md). Defaults are the LIBERO 2-camera 224 recipe."""

from __future__ import annotations

import dataclasses
from typing import ClassVar

from actionkit.configuration_utils import PolicyConfig
from actionkit.data.requirements import DataRequirements
from actionkit.models.backbone.wan.dit import WanDiTConfig
from actionkit.models.backbone.wan.text_encoder import WanTextEncoderConfig


@dataclasses.dataclass(kw_only=True, frozen=True)
class FastWAMConfig(PolicyConfig):
    model_type: ClassVar[str] = "fast_wam"

    video: WanDiTConfig = dataclasses.field(default_factory=WanDiTConfig)
    # The action expert shares heads / head dim / depth / text and time dims with `video` (joint attention per layer).
    action_hidden_dim: int = 1024
    action_ffn_dim: int = 4096
    action_dim: int = 7
    delta_action_mask: tuple[bool, ...] = (True,) * 6 + (False,)  # delta action dims: zeroed at padded steps
    proprio_dim: int = 8
    text_encoder: WanTextEncoderConfig = dataclasses.field(default_factory=WanTextEncoderConfig)
    vae_dim: int = 160
    vae_dec_dim: int = 256

    cameras: tuple[str, ...] = ("image", "wrist_image")  # each resized to `image_size`, concatenated along width
    image_size: tuple[int, int] = (224, 224)
    action_horizon: int = 32
    video_stride: int = 4  # action steps per video frame: video frames t, t+4, ..., t+action_horizon
    text_len: int = 128
    prompt: str = "A video recorded from a robot's point of view executing the following instruction: {task}"

    num_train_timesteps: int = 1000
    video_shift: float = 5.0
    action_shift: float = 1.0
    action_infer_shift: float | None = None  # None = action_shift; the uncond release ckpt is evaluated with 5.0
    num_inference_steps: int = 10
    loss_lambda_video: float = 1.0
    loss_lambda_action: float = 1.0
    # Training only: per sample, actions attend to the whole clean video (IDM) with this probability, else to its first
    # frame, as at inference (optional-IDM recipe; 0 trains the uncond model up to float rounding and random draws).
    action_idm_prob: float = 0.5
    # Training: recompute each MoT layer in the backward instead of keeping its activations (same numbers). Lets a pass
    # of 16 samples fit on an 80 GB A100, which is faster than passes of 4 without it (docs/models/fast_wam.md).
    gradient_checkpointing: bool = True

    def validate(self) -> None:
        frames = self.action_horizon // self.video_stride
        if self.action_horizon % self.video_stride or frames % 4:
            raise ValueError("action_horizon / video_stride must be a multiple of 4 (VAE temporal compression)")

    def data_requirements(self) -> DataRequirements:
        return DataRequirements(
            fps=None,
            obs_offsets=(0,),
            future_offsets=tuple(range(self.video_stride, self.action_horizon + 1, self.video_stride)),
            action_horizon=self.action_horizon,
            camera_roles=self.cameras,
            needs_language=True,
        )
