"""DreamZero config (docs/models/dreamzero.md). Defaults are the released DreamZero-DROID checkpoint (14B, Wan2.1-I2V)."""

from __future__ import annotations

import dataclasses
from typing import ClassVar

from openram.configuration_utils import PolicyConfig
from openram.data.requirements import DataRequirements
from openram.models.backbone.wan.text_encoder import WanTextEncoderConfig


@dataclasses.dataclass(kw_only=True, frozen=True)
class DreamZeroDiTConfig:
    """`CausalWanModel` (Wan2.1-I2V-14B with action / state tokens). Defaults: 14B."""

    in_dim: int = 36  # 16 noisy latent channels + 4 first-frame mask + 16 first-frame (I2V `y`)
    out_dim: int = 16
    dim: int = 5120
    ffn_dim: int = 13824
    freq_dim: int = 256
    text_dim: int = 4096
    clip_dim: int = 1280
    num_heads: int = 40
    num_layers: int = 40
    eps: float = 1e-6
    action_dim: int = 32  # padded action width (DROID uses 8)
    state_dim: int = 64  # padded state width (DROID uses 8)
    hidden_size: int = 1024  # state encoder / action decoder MLP width (the head config's 64 is not passed on)


@dataclasses.dataclass(kw_only=True, frozen=True)
class DreamZeroConfig(PolicyConfig):
    model_type: ClassVar[str] = "dreamzero"

    dit: DreamZeroDiTConfig = dataclasses.field(default_factory=DreamZeroDiTConfig)
    text_encoder: WanTextEncoderConfig = dataclasses.field(default_factory=WanTextEncoderConfig)
    clip_layers: int = 32  # ViT-H/14 depth; the penultimate block's tokens are the image context
    vae_dim: int = 96

    # Chunks: a chunk is `frames_per_chunk` latent frames + `actions_per_chunk` actions + `states_per_chunk` states.
    frames_per_chunk: int = 2
    actions_per_chunk: int = 24
    states_per_chunk: int = 1
    max_chunks: int = 4  # training clip = 1 + max_chunks * frames_per_chunk latent frames; inference KV window
    num_frames: int = 33  # pixel frames of a training clip (1 + 4 * 8)
    text_len: int = 512
    image_size: tuple[int, int] = (176, 320)  # per view; views are tiled 2x2 (wrist on top, stretched to full width)
    prompt: str = (
        "A multi-view video shows that a robot {task} The video is split into three views: The top view shows the "
        "camera view from the robot's wrist, the bottom-left view shows the camera view from the left exterior "
        "camera, and the bottom-right view shows the camera view from the right exterior camera. During training, one "
        "of the two bottom exterior views may be a black screen (dropped view). The robot {task}"
    )
    negative_prompt: str = (
        "Vibrant colors, overexposed, static, blurry details, text, subtitles, style, artwork, painting, image, still, "
        "grayscale, dull, worst quality, low quality, JPEG artifacts, ugly, mutilated, extra fingers, bad hands, bad "
        "face, deformed, disfigured, mutated limbs, fused fingers, stagnant image, cluttered background, three legs, "
        "many people in the background, walking backwards."
    )

    # Training (flow matching on a 1000-step grid shifted by `train_shift`; chunk-shared timesteps).
    num_train_timesteps: int = 1000
    train_shift: float = 5.0
    gradient_checkpointing: bool = True

    # Inference (the reference's defaults; `lazy_joint_video_action`).
    num_inference_steps: int = 16
    sigma_shift: float = 5.0
    cfg_scale: float = 5.0  # text CFG on the video velocity only; actions use the conditional velocity
    seed: int = 1140  # a fresh CUDA generator per call (video then action noise, both from this seed)
    # Which of the steps run the DiT; the others reuse the last velocity (the reference's NUM_DIT_STEPS=8 schedule).
    dit_step_mask: tuple[bool, ...] = (
        True, True, True, False, False, False, True, False, False, False, True, False, False, True, True, True,
    )  # fmt: skip
    # The reference's DYNAMIC_CACHE_SCHEDULE alternative (off there by default): skip 4 / 2 steps after the last two
    # video velocities reach cosine similarity > 0.95 / 0.93.
    dynamic_step_skip: bool = False

    @property
    def local_attn_frames(self) -> int:
        """Latent frames in the KV window; the episode restarts from the current frame once it is full."""
        return self.max_chunks * self.frames_per_chunk + 1

    def validate(self) -> None:
        if len(self.dit_step_mask) != self.num_inference_steps or not self.dit_step_mask[0]:
            raise ValueError("dit_step_mask needs num_inference_steps entries and must run the first step")
        if self.num_frames != 1 + 4 * self.max_chunks * self.frames_per_chunk:
            raise ValueError("num_frames must be 1 + 4 * max_chunks * frames_per_chunk (VAE temporal stride 4)")

    def data_requirements(self) -> DataRequirements:
        return DataRequirements(
            fps=None,
            obs_offsets=(0,),
            action_horizon=self.actions_per_chunk,
            camera_roles=("exterior_image_1_left", "exterior_image_2_left", "wrist_image_left"),
            needs_language=True,
        )
