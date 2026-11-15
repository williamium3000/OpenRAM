"""ImageWAM config (docs/models/image_wam.md). Defaults are the LIBERO FLUX.2 [klein] 4B recipe
(`configs/task/libero_flux2_klein_4b_base_imagewam.yaml`)."""

from __future__ import annotations

import dataclasses
from typing import ClassVar

from actionkit.configuration_utils import PolicyConfig
from actionkit.data.requirements import DataRequirements
from actionkit.models.backbone.flux2.autoencoder import AutoEncoderConfig
from actionkit.models.backbone.flux2.model import Flux2Config
from actionkit.models.backbone.qwen3.text_encoder import Qwen3TextEncoderConfig


@dataclasses.dataclass(kw_only=True, frozen=True)
class ImageWAMConfig(PolicyConfig):
    model_type: ClassVar[str] = "image_wam"

    video: Flux2Config = dataclasses.field(default_factory=Flux2Config)
    # The action expert shares heads / head dim / depth with `video` (joint attention per layer).
    action_hidden_dim: int = 1024
    action_mlp_ratio: float = 4.0
    action_dim: int = 7
    delta_action_mask: tuple[bool, ...] = (True,) * 6 + (False,)  # delta action dims: zeroed at padded steps
    proprio_dim: int = 8
    text_encoder: Qwen3TextEncoderConfig = dataclasses.field(default_factory=Qwen3TextEncoderConfig)
    ae: AutoEncoderConfig = dataclasses.field(default_factory=AutoEncoderConfig)

    cameras: tuple[str, ...] = ("image", "wrist_image")  # each resized to `image_size`, concatenated along width
    image_size: tuple[int, int] = (224, 224)
    action_horizon: int = 16  # actions t ... t + H - 1; the predicted image is frame t + H
    text_len: int = 512
    # Training: probability that a sample's images get the reference's `VideoAugmentation` (0 = never)
    augment_p: float = 0.65
    prompt: str = "A video recorded from a robot's point of view executing the following instruction: {task}"

    num_train_timesteps: int = 1000
    video_shift: float = 5.0
    action_shift: float = 5.0  # training and inference
    num_inference_steps: int = 10
    loss_lambda_video: float = 0.5
    loss_lambda_action: float = 1.0

    def data_requirements(self) -> DataRequirements:
        return DataRequirements(
            fps=None,
            obs_offsets=(0,),
            future_offsets=(self.action_horizon,),
            action_horizon=self.action_horizon,
            camera_roles=self.cameras,
            needs_language=True,
        )
