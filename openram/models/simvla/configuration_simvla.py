"""SimVLA config (docs/models/simvla.md). Defaults are the released `YuankaiLuo/SimVLA-LIBERO` (ckpt-150000: the "large"
action transformer, concat conditioning, SmolVLM-500M-Instruct) and its LIBERO eval."""

from __future__ import annotations

import dataclasses
from typing import ClassVar

from openram.configuration_utils import PolicyConfig
from openram.data.requirements import DataRequirements
from openram.models.backbone.smolvlm import SmolVLMConfig

# SimVLA's norm_stats/libero_norm.json (`norm_stats.state` / `.actions` mean and std; the 4 LIBERO suites + libero_90)
LIBERO_STATE_MEAN = (-0.07068316638469696, 0.018536901101469994, 0.8913209438323975, 2.9518160820007324,
                     -0.17911545932292938, -0.12059465050697327, 0.02673562802374363, -0.027061836794018745)  # fmt: skip
LIBERO_STATE_STD = (0.11321546137332916, 0.14622576534748077, 0.2981572151184082, 0.4244987368583679,
                    1.0269798040390015, 0.3394932448863983, 0.014265833422541618, 0.01417431328445673)  # fmt: skip
LIBERO_ACTION_MEAN = (0.047240227460861206, 0.0508635975420475, -0.09378840774297714, 0.0036939603742212057,
                      0.003270887304097414, -0.006564674433320761, -0.059840139001607895)  # fmt: skip
LIBERO_ACTION_STD = (0.3100294768810272, 0.3630746901035309, 0.4150514304637909, 0.04578809812664986,
                     0.0601838082075119, 0.08567292243242264, 0.9982079863548279)  # fmt: skip


@dataclasses.dataclass(kw_only=True, frozen=True)
class SimVLAConfig(PolicyConfig):
    model_type: ClassVar[str] = "simvla"

    backbone: SmolVLMConfig = dataclasses.field(default_factory=SmolVLMConfig)

    # action transformer (SmolVLMActionTransformer, concat mode): pre-LN blocks over [action tokens, projected VLM
    # features] with a learned position embedding of `max_len_seq`; the action tokens embed noisy action + state + time
    hidden_size: int = 1024
    depth: int = 24
    num_heads: int = 16
    mlp_ratio: float = 4.0
    dim_time: int = 32
    max_len_seq: int = 512
    dropout: float = 0.1  # attention-probability and MLP dropout (training)

    # flow matching: t ~ Beta(1.5, 1) * 0.999 + 0.001 (t = 1 noise), Euler steps at inference
    num_actions: int = 10
    num_inference_steps: int = 10
    action_dim: int = 7
    state_dim: int = 8
    # z-score normalization (x - mean) / (std + 1e-6) of the state and the actions
    state_mean: tuple[float, ...] = LIBERO_STATE_MEAN
    state_std: tuple[float, ...] = LIBERO_STATE_STD
    action_mean: tuple[float, ...] = LIBERO_ACTION_MEAN
    action_std: tuple[float, ...] = LIBERO_ACTION_STD

    # inputs: these cameras in this order, each resized to `image_size` and ImageNet-normalized, then the instruction
    # tokenized to exactly `max_text_len` tokens (right padding with <|im_end|>, attended: no mask)
    cameras: tuple[str, ...] = ("image", "wrist_image")
    image_size: int = 384
    max_text_len: int = 50

    def validate(self) -> None:
        if not (len(self.action_mean) == len(self.action_std) == self.action_dim):
            raise ValueError("action_mean / action_std must have action_dim entries")
        if not (len(self.state_mean) == len(self.state_std) == self.state_dim):
            raise ValueError("state_mean / state_std must have state_dim entries")

    def data_requirements(self) -> DataRequirements:
        # the chunk starts one step after the observation (their `action_slice`: abs_trajectory[1:])
        return DataRequirements(
            fps=None, obs_offsets=(0,), action_horizon=self.num_actions, action_offset=1, camera_roles=self.cameras,
            needs_language=True,
        )  # fmt: skip
