"""LeWM processor (docs/models/lewm.md): canonical samples -> normalized pixels and action blocks, and planned actions
back to env actions, with the reference's arithmetic.

- Images (uint8 [T, H, W, 3] per role `pixels`): torchvision v2's `to_dtype(float32, scale=True)`, ImageNet
  `normalize`, `resize` (shorter side to the encoder size, bilinear, antialias) on the CPU, as stable-pretraining's
  `ToImage` + `Resize` (training) and le-wm's eval transform (planning) both do.
- Training actions [T * frameskip, action_dim]: the reference's z-score `((a - mean) / std).float()` in the dataset's
  dtype with the training statistics (computed in that dtype), padded (NaN in the reference data) steps set to 0 (its `nan_to_num`), grouped into
  [T, frameskip * action_dim] blocks.
- Planned actions [B, H, action_dim] (normalized) -> env actions with sklearn 1.8's `StandardScaler.inverse_transform` on
  float32 arrays: the float64 scale and mean are cast to float32 (its array-API `astype`), then `x * scale + mean` in
  float32.
"""

from __future__ import annotations

from typing import Any, Literal

import torch
from torchvision import tv_tensors
from torchvision.transforms.v2 import functional as TF

from openram.models.lewm.configuration_lewm import LeWMConfig
from openram.processing_utils import PolicyProcessor

ROLE = "pixels"


class LeWMProcessor(PolicyProcessor):
    config_class = LeWMConfig
    config: LeWMConfig

    def images(self, frames: torch.Tensor) -> torch.Tensor:
        """uint8 [T, H, W, 3] -> float32 [T, 3, S, S]."""
        c = self.config
        x = tv_tensors.Image(frames.permute(0, 3, 1, 2))
        x = TF.to_dtype(x, torch.float32, scale=True)
        x = TF.normalize(x, mean=list(c.image_mean), std=list(c.image_std))
        x = TF.resize(x, [c.encoder.image_size], antialias=True)
        return x.as_subclass(torch.Tensor)

    def __call__(self, samples: list[dict[str, Any]], mode: Literal["train", "infer"]) -> dict[str, Any]:
        c = self.config
        if mode == "infer":
            return {
                "pixels": torch.stack([self.images(s[f"observation.images.{ROLE}"]) for s in samples]),
                "goal": torch.stack([self.images(s[f"condition.goal.images.{ROLE}"]) for s in samples]),
            }
        pixels, actions = [], []
        for s in samples:
            frames = torch.cat([s[f"observation.images.{ROLE}"], s[f"future.images.{ROLE}"]])
            pixels.append(self.images(frames))
            a = s["action"]  # in the dataset's dtype, as its statistics (Reacher's actions are float64)
            mean, std = torch.tensor([c.action_mean], dtype=a.dtype), torch.tensor([c.action_std], dtype=a.dtype)
            a = ((a - mean) / std).float()
            a = torch.where(s["action.is_pad"][:, None], 0.0, a)
            actions.append(a.reshape(c.num_frames, c.block_dim))
        return {"pixels": torch.stack(pixels), "action": torch.stack(actions)}

    def postprocess_actions(self, actions: torch.Tensor, samples: list[dict[str, Any]]) -> torch.Tensor:
        c = self.config
        scale, mean = torch.tensor(c.plan_action_scale).float(), torch.tensor(c.plan_action_mean).float()
        return actions.cpu().float() * scale + mean
