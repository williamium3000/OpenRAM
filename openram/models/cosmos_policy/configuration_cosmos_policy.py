"""Cosmos Policy config (docs/models/cosmos_policy.md). Defaults are the released LIBERO model
(`cosmos_predict2_2b_480p_libero__inference_only`)."""

from __future__ import annotations

import dataclasses
from typing import ClassVar

from openram.configuration_utils import PolicyConfig
from openram.data.requirements import DataRequirements
from openram.models.backbone.cosmos_predict2.dit import CosmosPredict2DiTConfig


@dataclasses.dataclass(kw_only=True, frozen=True)
class CosmosPolicyConfig(PolicyConfig):
    model_type: ClassVar[str] = "cosmos_policy"

    dit: CosmosPredict2DiTConfig = dataclasses.field(default_factory=CosmosPredict2DiTConfig)
    # One latent frame per entry, after a leading blank frame: images, or blank frames whose latent is replaced by a
    # vector (proprio, action chunk, value) tiled over the latent volume.
    frames: tuple[str, ...] = (
        "proprio", "wrist", "primary", "action", "future_proprio", "future_wrist", "future_primary", "value",
    )  # fmt: skip
    num_conditional_frames: int = 4  # blank + current proprio / wrist / primary: clean, given
    image_size: int = 224
    chunk_size: int = 16
    action_dim: int = 7
    proprio_dim: int = 9
    fps: int = 16

    # The VAE encodes the first frame alone, then chunks of this many frames (feature-cached between chunks).
    vae_temporal_window: int = 16
    # Rectified-flow preconditioning (`RectifiedFlowScaling`) on EDM noise levels sigma (t = sigma / (1 + sigma)) and
    # the reference's 2nd-order multistep (RES "2ab") sampler: `num_steps` network calls, the last one a clean x0
    # prediction at `sigma_min`.
    sigma_data: float = 1.0  # latents are scaled by it
    sigma_conditional: float = 0.0  # noise level the given frames are embedded with
    sigma_max: float = 80.0
    sigma_min: float = 4.0
    rho: float = 7.0
    num_steps: int = 5
    # Training (`HybridEDMSDE`, x sqrt(state_t)): sigma log-normal(p_mean, p_std) with probability `lognormal_prob`, else
    # uniform on `uniform_sigma`; the loss mean is scaled by `loss_scale`.
    p_mean: float = 1.3862943611198906  # ln 4
    p_std: float = 1.2
    lognormal_prob: float = 0.7
    uniform_sigma: tuple[float, float] = (1.0, 85.0)
    loss_scale: float = 10.0
    # Inference noise from numpy `RandomState(noise_seed)` (`misc.arch_invariant_rand`, the reference: the same noise
    # at every call of an episode); None: from the generator passed to `sample_actions`.
    noise_seed: int | None = None

    @property
    def state_t(self) -> int:
        return 1 + len(self.frames)

    def frame_index(self, role: str) -> int:
        return 1 + self.frames.index(role)

    def data_requirements(self) -> DataRequirements:
        return DataRequirements(
            fps=None,
            obs_offsets=(0,),
            future_offsets=(self.chunk_size,),
            action_horizon=self.chunk_size,
            camera_roles=("image", "wrist_image"),
            needs_language=True,
        )
