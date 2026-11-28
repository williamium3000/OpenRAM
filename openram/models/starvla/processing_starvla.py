"""StarVLA processor (docs/models/starvla.md): LIBERO samples -> the Qwen3-VL inputs QwenOFT builds, and the model's
normalized chunks -> canonical LIBERO actions as StarVLA's LIBERO client computes them.

Images: each camera's frame (uint8, already rotated 180 degrees as the client does) resized to `image_size`: at
inference with cv2 INTER_AREA (the LIBERO client's `_resize_image`; cv2 4.11 in both the client env and ours), in
training with PIL's default (bicubic) `Image.resize` (the reference dataloader, gr00t_lerobot/datasets.py) - a train /
eval difference of the reference, kept. Then the Qwen3-VL processor. Prompt: `config.prompt(task)`. Training targets:
min_max-normalized actions where `action_mask` (in float64, as the reference), rounded to float16 (the dataloader's
`astype(np.float16)`) and back to float32 (QwenOFT's `torch.tensor(..., dtype=pred_actions.dtype)`); padded steps (past the episode end) are the last
valid step (= the reference's "first_last" padding of absolute actions).
Actions out (the client, in numpy): clip to [-1, 1], gripper to 0 / 1 at 0.5, un-normalize in float64 where the mask
is set, cast to float32 = canonical LIBERO actions (gripper 1 = open, as the IPEC data); the client's last step, gripper
1 -> -1 and 0 -> +1, is the env's `env_action` (openram/envs/libero.py).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
from PIL import Image

from openram.data.stats import NormStats
from openram.models.backbone.qwen3_vl import Qwen3VLProcessor
from openram.models.starvla.configuration_starvla import StarVLAConfig
from openram.processing_utils import PolicyProcessor

TOKENIZER_FILE = "tokenizer.json"


# Copied from openram/models/vla0/processing_vla0.py VLA0Processor.target_actions
def target_actions(sample: dict[str, Any]) -> torch.Tensor:
    a, pad = sample["action"].float(), sample["action.is_pad"]
    last = int((~pad).nonzero().max())
    return torch.where(pad[:, None], a[last], a)


class StarVLAProcessor(PolicyProcessor):
    config_class = StarVLAConfig
    config: StarVLAConfig

    def __init__(self, config: StarVLAConfig, stats: NormStats | None = None, *, tokenizer_file: str | Path):
        super().__init__(config, stats)
        self.tokenizer_file = Path(tokenizer_file)
        self.vlm = Qwen3VLProcessor(tokenizer_file, config.backbone)
        self.action_token_id = self.vlm.tokenizer.encode(config.action_token, add_special_tokens=False).ids[0]

    def save_extra(self, save_directory: Path) -> None:
        (save_directory / TOKENIZER_FILE).write_bytes(self.tokenizer_file.read_bytes())

    @classmethod
    def load_extra_kwargs(cls, path: Path) -> dict[str, Any]:
        return {"tokenizer_file": path / TOKENIZER_FILE}

    def resize(self, frame: torch.Tensor, train: bool = False) -> torch.Tensor:
        s = self.config.image_size
        if train:
            return torch.from_numpy(np.array(Image.fromarray(frame.numpy()).resize((s, s))))
        import cv2

        return torch.from_numpy(cv2.resize(frame.numpy(), (s, s), interpolation=cv2.INTER_AREA))

    def normalize(self, actions: torch.Tensor) -> torch.Tensor:
        """float64, as the reference's StateActionTransform: its statistics are float32 tensors cast to the data's
        float64."""
        lo, hi = (torch.tensor(v).double() for v in (self.config.action_min, self.config.action_max))
        mask, x = torch.tensor(self.config.action_mask), actions.double()
        return torch.where(mask, 2 * ((x - lo) / (hi - lo)) - 1, x)

    def __call__(self, samples: list[dict[str, Any]], mode: Literal["train", "infer"]) -> dict[str, Any]:
        train = mode == "train"
        images = [
            [self.resize(s[f"observation.images.{c}"][-1].cpu(), train) for c in self.config.cameras] for s in samples
        ]
        out: dict[str, Any] = self.vlm(images, [self.config.prompt(s["task"]) for s in samples])
        out["action_token_id"] = torch.full((len(samples),), self.action_token_id)  # per sample: batch-first
        if train:
            # numpy's float64 -> float16 rounds once (torch's goes through float32)
            half = [self.normalize(target_actions(s)).numpy().astype(np.float16) for s in samples]
            out["actions"] = torch.from_numpy(np.stack(half)).float()
        return out

    def postprocess_actions(self, actions: torch.Tensor, samples: list[dict[str, Any]]) -> torch.Tensor:
        a = np.clip(actions.detach().float().cpu().numpy(), -1, 1)
        g = len(self.config.action_mask) - 1
        a[..., g] = np.where(a[..., g] < 0.5, 0, 1)
        lo, hi = np.array(self.config.action_min), np.array(self.config.action_max)
        a = np.where(np.array(self.config.action_mask), 0.5 * (a + 1) * (hi - lo) + lo, a)
        return torch.from_numpy(a.astype(np.float32))
