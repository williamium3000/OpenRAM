"""LingBot-VA config (docs/models/lingbot_va.md). Defaults are the released LIBERO-Long recipe
(lingbot-va @7c6ffa9 wan_va/configs/va_libero_cfg.py, va_libero_train_cfg.py)."""

from __future__ import annotations

import dataclasses
from typing import ClassVar

from openram.configuration_utils import PolicyConfig
from openram.data.requirements import DataRequirements
from openram.models.backbone.wan.text_encoder import WanTextEncoderConfig

# LIBERO action quantiles of the release (va_libero_cfg.norm_stat; only the first 7 of the 30 channels are used)
LIBERO_Q01 = (
    -0.6589285731315613,
    -0.84375,
    -0.9375,
    -0.12107142806053162,
    -0.15964286029338837,
    -0.26571428775787354,
    -1.0,
)
LIBERO_Q99 = (0.8999999761581421, 0.8544642925262451, 0.9375, 0.17142857611179352, 0.1842857152223587, 0.34392857551574707, 1.0)  # fmt: skip


@dataclasses.dataclass(frozen=True, kw_only=True)
class LingBotVATransformerConfig:
    """The shared video / action DiT (`WanTransformer3DModel` of the release). Defaults are Wan2.2-TI2V-5B."""

    in_channels: int = 48
    hidden_dim: int = 3072
    ffn_dim: int = 14336
    freq_dim: int = 256
    text_dim: int = 4096
    num_heads: int = 24
    head_dim: int = 128
    num_layers: int = 30
    patch_size: tuple[int, int, int] = (1, 2, 2)
    action_dim: int = 30  # the multi-embodiment action layout; `used_action_channels` picks the robot's
    eps: float = 1e-6


@dataclasses.dataclass(kw_only=True, frozen=True)
class LingBotVAConfig(PolicyConfig):
    model_type: ClassVar[str] = "lingbot_va"

    transformer: LingBotVATransformerConfig = dataclasses.field(default_factory=LingBotVATransformerConfig)
    text_encoder: WanTextEncoderConfig = dataclasses.field(default_factory=WanTextEncoderConfig)
    vae_dim: int = 160
    vae_dec_dim: int = 256
    text_len: int = 512

    # Cameras, each rendered at `image_size`, VAE-encoded separately, latents side by side along width.
    cameras: tuple[str, ...] = ("agentview_rgb", "eye_in_hand_rgb")
    image_size: tuple[int, int] = (128, 128)
    used_action_channels: tuple[int, ...] = tuple(range(7))  # robot action dims within the 30-dim layout
    action_q01: tuple[float, ...] = LIBERO_Q01  # quantile normalization of the used channels to [-1, 1]
    action_q99: tuple[float, ...] = LIBERO_Q99

    frame_chunk_size: int = 4  # latent frames per chunk (one denoising call)
    action_per_frame: int = 4  # actions per latent frame (= env steps per latent frame: 4 frames per latent)
    attn_window: int = 30  # KV-cache capacity, in chunks x 2 (a video and an action block per chunk)

    # Inference (the release's LIBERO server): video steps (+ a t = 0 pass that writes the chunk's K/V), action steps
    num_inference_steps: int = 20
    action_num_inference_steps: int = 50
    video_exec_step: int = -1  # -1: the whole video schedule; k: only its first k steps (partial denoising)
    guidance_scale: float = 5.0  # text CFG on the video (uncond = the empty prompt)
    action_guidance_scale: float = 1.0
    snr_shift: float = 5.0  # video schedule shift
    action_snr_shift: float = 0.05
    num_train_timesteps: int = 1000

    # Training (wan_va/train.py)
    noisy_cond_prob: float = 0.5  # per batch: the clean video copy is noised (t ids in [500, 1000))
    cfg_prob: float = 0.1  # per sample: the text embedding is replaced by the empty prompt's
    gradient_checkpointing: bool = True

    def validate(self) -> None:
        if len(self.action_q01) != len(self.used_action_channels) or len(self.action_q99) != len(self.action_q01):
            raise ValueError("action_q01 / action_q99 need one value per used action channel")

    @property
    def action_horizon(self) -> int:
        return self.frame_chunk_size * self.action_per_frame

    def data_requirements(self) -> DataRequirements:
        return DataRequirements(
            fps=None,
            obs_offsets=(0,),
            action_horizon=self.action_horizon,
            camera_roles=self.cameras,
            needs_language=True,
        )
