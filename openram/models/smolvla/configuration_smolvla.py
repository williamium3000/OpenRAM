"""SmolVLA config (docs/models/smolvla.md). Defaults are the released `HuggingFaceVLA/smolvla_libero` (all 32 layers of
SmolVLM2-500M, a 32-layer expert of half its width, cross-attention every other layer) and its LIBERO eval."""

from __future__ import annotations

import dataclasses
from typing import ClassVar

from openram.configuration_utils import PolicyConfig
from openram.data.requirements import DataRequirements
from openram.models.backbone.smolvlm import SmolVLMConfig

# the checkpoint's normalizer (policy_preprocessor_step_5_normalizer_processor.safetensors): HuggingFaceVLA/libero
LIBERO_STATE_MEAN = (-0.04651878401637077, 0.034409068524837494, 0.7645524740219116, 2.9722094535827637,
                     -0.22046978771686554, -0.12557940185070038, 0.02691425383090973, -0.027190783992409706)  # fmt: skip
LIBERO_STATE_STD = (0.10494395345449448, 0.15176619589328766, 0.37851670384407043, 0.3442734479904175,
                    0.9069468379020691, 0.32539188861846924, 0.014175903983414173, 0.014058894477784634)  # fmt: skip
LIBERO_ACTION_MEAN = (0.06278156489133835, 0.08684080839157104, -0.09037306159734726, 0.0005407430580817163,
                      0.005643379874527454, -0.0052290987223386765, -0.0496407225728035)  # fmt: skip
LIBERO_ACTION_STD = (0.33552372455596924, 0.3784469962120056, 0.4447286128997803, 0.03924354165792465,
                     0.06339296698570251, 0.07797027379274368, 0.9987671375274658)  # fmt: skip


def get_intermediate_size(hidden_dim: int, ffn_dim_multiplier: int = 4, multiple_of: int = 256) -> int:
    """Copied from lerobot v0.4.0 policies/smolvla/smolvlm_with_expert.py get_intermediate_size."""
    hidden_dim = int(2 * hidden_dim / 3)
    hidden_dim = int(ffn_dim_multiplier * hidden_dim)
    return multiple_of * ((hidden_dim + multiple_of - 1) // multiple_of)


@dataclasses.dataclass(kw_only=True, frozen=True)
class SmolVLAConfig(PolicyConfig):
    model_type: ClassVar[str] = "smolvla"

    # the VLM: its first `backbone.text.num_layers` text layers (smolvla_base: 16; the LIBERO checkpoint: all 32)
    backbone: SmolVLMConfig = dataclasses.field(default_factory=SmolVLMConfig)
    expert_width_multiplier: float = 0.5  # expert width = int(VLM width * this); as many layers as the VLM

    # flow matching (t = 1 noise): `num_steps` Euler steps; time embedding sine-cosine with these periods
    chunk_size: int = 50
    num_steps: int = 10
    min_period: float = 4e-3
    max_period: float = 4.0
    # state / actions zero-padded to `max_*_dim`; z-scored (x - mean) / (std + 1e-8) with these statistics
    state_dim: int = 8
    action_dim: int = 7
    max_state_dim: int = 32
    max_action_dim: int = 32
    state_mean: tuple[float, ...] = LIBERO_STATE_MEAN
    state_std: tuple[float, ...] = LIBERO_STATE_STD
    action_mean: tuple[float, ...] = LIBERO_ACTION_MEAN
    action_std: tuple[float, ...] = LIBERO_ACTION_STD

    # inputs: these cameras in this order (float [0, 1], resized with padding to `image_size` in the model), the task +
    # "\n" tokenized to at most `tokenizer_max_length` tokens (padded to the longest in the batch)
    cameras: tuple[str, ...] = ("image", "wrist_image")
    image_size: int = 512
    tokenizer_max_length: int = 48

    @property
    def expert_hidden_size(self) -> int:
        return int(self.backbone.text.hidden_size * self.expert_width_multiplier)

    def validate(self) -> None:
        if not (len(self.action_mean) == len(self.action_std) == self.action_dim):
            raise ValueError("action_mean / action_std must have action_dim entries")
        if not (len(self.state_mean) == len(self.state_std) == self.state_dim):
            raise ValueError("state_mean / state_std must have state_dim entries")

    def data_requirements(self) -> DataRequirements:
        return DataRequirements(
            fps=None, obs_offsets=(0,), action_horizon=self.chunk_size, camera_roles=self.cameras, needs_language=True
        )
