"""StarVLA config (docs/models/starvla.md). Every StarVLA framework is a preset of these axes (backbone, head, ...);
defaults are the released `StarVLA/Qwen3-VL-OFT-LIBERO-4in1` (framework QwenOFT) and its LIBERO eval. Re-implemented
from the spec: StarVLA's code (MIT + an extra attribution clause) is not copied (P9)."""

from __future__ import annotations

import dataclasses
from typing import ClassVar, Literal

from openram.configuration_utils import PolicyConfig
from openram.data.requirements import DataRequirements
from openram.models.backbone.qwen3_vl import Qwen3VLConfig

# The checkpoint's dataset_statistics.json `franka.action` min / max / mask (IPEC LIBERO 4 suites): actions are
# min_max-normalized to [-1, 1] where `mask`; the gripper (open = 1, closed = 0) is left as is.
LIBERO_ACTION_MIN = (-0.9375, -0.9375, -0.9375, -0.2582142949104309, -0.375, -0.3675000071525574, 0.0)
LIBERO_ACTION_MAX = (0.9375, 0.9375, 0.9375, 0.3557142913341522, 0.375, 0.375, 1.0)
LIBERO_ACTION_MASK = (True, True, True, True, True, True, False)
COT_PROMPT = "Your task is {instruction}. To identify the key objects for your task. Locate their bounding boxes in [x1,y1,x2,y2] format."


@dataclasses.dataclass(frozen=True, kw_only=True)
class OFTHeadConfig:
    """QwenOFT's head: OpenVLA-OFT's MLP-ResNet on each action-query hidden state (LayerNorm, Linear to `hidden_mult`
    x the backbone width, ReLU, `num_blocks` pre-LN residual blocks, LayerNorm, Linear to the action), L1 loss."""

    num_blocks: int = 2
    hidden_mult: int = 2


@dataclasses.dataclass(kw_only=True, frozen=True)
class StarVLAConfig(PolicyConfig):
    model_type: ClassVar[str] = "starvla"

    backbone: Qwen3VLConfig = dataclasses.field(default_factory=Qwen3VLConfig)
    head: Literal["oft"] = "oft"
    oft: OFTHeadConfig = dataclasses.field(default_factory=OFTHeadConfig)

    # actions: chunks of `chunk` steps (StarVLA past 0 + 1 + future `chunk - 1`) of `action_dim` values
    chunk: int = 8
    action_dim: int = 7
    action_min: tuple[float, ...] = LIBERO_ACTION_MIN
    action_max: tuple[float, ...] = LIBERO_ACTION_MAX
    action_mask: tuple[bool, ...] = LIBERO_ACTION_MASK

    # prompt: `cot_prompt` with {instruction} = the task + " Please predict the next {chunk} robot actions:
    # <action>{action_token * chunk}<action>."; the head reads the last hidden states at the last `chunk` positions of
    # the action token's (first) id
    cot_prompt: str = COT_PROMPT
    action_token: str = "🔍"

    # images: the cameras in this order, each resized to `image_size` (the LIBERO client: cv2 INTER_AREA)
    cameras: tuple[str, ...] = ("image", "wrist_image")
    image_size: int = 224

    def validate(self) -> None:
        if not (len(self.action_min) == len(self.action_max) == len(self.action_mask) == self.action_dim):
            raise ValueError("action_min / action_max / action_mask must have action_dim entries")
        if "{instruction}" not in self.cot_prompt:
            raise ValueError("cot_prompt must contain {instruction}")

    def prompt(self, task: str) -> str:
        suffix = (
            f" Please predict the next {self.chunk} robot actions: <action>{self.action_token * self.chunk}<action>."
        )
        return self.cot_prompt.replace("{instruction}", task + suffix)

    def data_requirements(self) -> DataRequirements:
        return DataRequirements(
            fps=None, obs_offsets=(0,), action_horizon=self.chunk, camera_roles=self.cameras, needs_language=True
        )
