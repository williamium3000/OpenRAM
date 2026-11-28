"""ReconVLA config (docs/models/reconvla.md). Defaults are the released CALVIN ABC->D checkpoint and its eval server."""

from __future__ import annotations

import dataclasses
from typing import ClassVar

from openram.configuration_utils import PolicyConfig
from openram.data.requirements import DataRequirements
from openram.models.backbone.flux1.autoencoder import AutoEncoderConfig

# reconvla/statistics.yaml `robot_obs` (CALVIN's statistics.yaml), exactly as the reference parses it (float64)
CALVIN_STATE_MEAN = (0.039233, -0.118554, 0.507826, 1.079174, -0.083069, 1.579753, 0.054622, -0.736859, 1.017769,
                     1.792879, -2.099604, -0.993738, 1.790842, 0.586534, 0.095367)  # fmt: skip
CALVIN_STATE_STD = (0.150769, 0.1104, 0.06253, 2.883517, 0.126405, 0.377196, 0.030152, 0.334392, 0.172714, 0.240513,
                    0.3842, 0.198596, 0.158712, 0.346865, 0.995442)  # fmt: skip
SYSTEM = (
    "A chat between a curious human and an artificial intelligence robot. The robot provides actions to follow out the "
    "user's instructions."
)


@dataclasses.dataclass(frozen=True, kw_only=True)
class VisionConfig:
    """SigLIP so400m-patch14-384, run up to `num_layers` (the reference reads `hidden_states[-2]` of 27 layers)."""

    hidden_size: int = 1152
    intermediate_size: int = 4304
    num_layers: int = 26
    num_heads: int = 16
    patch_size: int = 14
    image_size: int = 384
    layer_norm_eps: float = 1e-6


@dataclasses.dataclass(frozen=True, kw_only=True)
class LLMConfig:
    """Qwen2-7B."""

    vocab_size: int = 152064
    hidden_size: int = 3584
    intermediate_size: int = 18944
    num_layers: int = 28
    num_heads: int = 28
    num_kv_heads: int = 4
    rope_theta: float = 1000000.0
    rms_norm_eps: float = 1e-6
    max_position_embeddings: int = 32768


@dataclasses.dataclass(frozen=True, kw_only=True)
class DenoiserConfig:
    """`denoiser_vit3x`: a 3-block DiT on the 27 x 27 grid of 2x2-patchified VAE latents (64 channels)."""

    width: int = 1024
    depth: int = 3
    num_heads: int = 16
    num_timesteps: int = 1000
    repeats: int = 4  # noise draws per sample (each sample's tokens are repeated 4 times)


@dataclasses.dataclass(kw_only=True, frozen=True)
class ReconVLAConfig(PolicyConfig):
    model_type: ClassVar[str] = "reconvla"

    vision: VisionConfig = dataclasses.field(default_factory=VisionConfig)
    llm: LLMConfig = dataclasses.field(default_factory=LLMConfig)
    denoiser: DenoiserConfig = dataclasses.field(default_factory=DenoiserConfig)
    vae: AutoEncoderConfig = dataclasses.field(default_factory=AutoEncoderConfig)

    # One composite image: `cameras[0]` (static) on top of `cameras[1]` (gripper), `composite_size` square. The rows each
    # camera gets differ: training images were built by calvin_json.py (334 * 14 // 27 = 173 / 161, saved as JPEG),
    # the eval server builds them itself (167 / 167, no JPEG). The gaze target replaces the top camera by the crop.
    cameras: tuple[str, str] = ("static", "gripper")
    gaze_camera: str = "gaze"
    composite_size: int = 334
    train_rows: tuple[int, int] = (173, 161)
    infer_rows: tuple[int, int] = (167, 167)

    action_dim: int = 7
    action_horizon: int = 5
    state_dim: int = 15
    state_mean: tuple[float, ...] = CALVIN_STATE_MEAN
    state_std: tuple[float, ...] = CALVIN_STATE_STD
    n_bins: int = 256  # uniform edges on [-1, 1]; value tokens are the last n_bins ids of the base vocabulary

    # Qwen2 tokenizer ids
    tokenizer_vocab_size: int = 151643  # base vocabulary (`tokenizer.vocab_size`); value id = this - bin
    inference_vocab_size: int = 151646  # len(tokenizer): the server shrinks embeddings and lm_head to it
    pad_token_id: int = 151643
    assistant_token_id: int = 35560  # "ĠASS", first piece of " ASSISTANT:"
    colon_token_id: int = 25
    im_end: str = "<|im_end|>"
    system: str = SYSTEM

    # Greedy decoding as the eval server (generation_config.json adds the repetition penalty)
    max_new_tokens: int = 128
    repetition_penalty: float = 1.05
    eos_token_ids: tuple[int, ...] = (151645, 151643)
    # Training: recompute each decoder layer in the backward (same numbers), as the reference trains
    gradient_checkpointing: bool = True

    def validate(self) -> None:
        if sum(self.train_rows) != self.composite_size or sum(self.infer_rows) != self.composite_size:
            raise ValueError("train_rows / infer_rows must add up to composite_size")

    @property
    def grid(self) -> int:
        """Image tokens per side (SigLIP patches; also the denoiser's latent grid)."""
        return self.vision.image_size // self.vision.patch_size

    @property
    def image_tokens(self) -> int:
        return self.grid**2

    def data_requirements(self) -> DataRequirements:
        return DataRequirements(
            fps=None,
            obs_offsets=(0,),
            action_horizon=self.action_horizon,
            camera_roles=(*self.cameras, self.gaze_camera),
            needs_language=True,
        )
