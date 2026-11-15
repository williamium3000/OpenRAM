# Ported from FastWAM (github.com/yuantianyuan01/FastWAM @7faa711, MIT): src/fastwam/datasets/lerobot/
# {robot_video_dataset.py, processors/fastwam_processor.py, utils/normalizer.py, transforms/image.py}.
"""FastWAM processor: canonical samples -> FastWAM inputs, bit-identical to the reference training pipeline (train)
and to its LIBERO eval (infer).

- Images, per camera: uint8 -> float32 / 255 -> bilinear antialiased resize to `image_size` (torchvision `Resize`
  on tensors), cameras side by side, then (x - 0.5) / 0.5. Inference reproduces the reference *eval* instead, which
  differs by up to one bf16 rounding: cameras arrive at `image_size` (PIL-resized by the env adapter), then
  uint8 -> bf16 -> x * (2/255) - 1 in bf16.
- State / action: min/max to [-1, 1], clamped to +-5 (`LinearNormalizer`). Delta action dims are zeroed at padded
  steps before normalization: padded steps are still model inputs (they only drop out of the loss).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import torch
import torch.nn.functional as F

from actionkit.data.stats import NormStats
from actionkit.models.backbone.wan.text_encoder import WanTokenizer
from actionkit.models.fast_wam.configuration_fast_wam import FastWAMConfig
from actionkit.processing_utils import PolicyProcessor

TOKENIZER_NAME = "tokenizer.json"


def _minmax_scale_offset(stats: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    """`SingleFieldLinearNormalizer(mode="min/max")`, op for op: a dim with range < 1e-4 is only shifted by -min."""
    lo, hi = stats["min"], stats["max"]
    ignore = hi - lo < 1e-4
    scale = 2.0 / torch.where(ignore, 2.0, hi - lo)
    return scale, torch.where(ignore, 0.0 - lo, -1.0 - scale * lo)


def _normalize(x: torch.Tensor, stats: dict[str, torch.Tensor]) -> torch.Tensor:
    scale, offset = _minmax_scale_offset(stats)
    return torch.clamp(x * scale + offset, -5.0, 5.0)


class FastWAMProcessor(PolicyProcessor):
    config_class = FastWAMConfig
    config: FastWAMConfig

    def __init__(self, config: FastWAMConfig, stats: NormStats | None = None, *, tokenizer_file: str | Path):
        super().__init__(config, stats)
        self.tokenizer = WanTokenizer(tokenizer_file, config.text_len)

    def _pixels(self, frames: list[torch.Tensor]) -> torch.Tensor:
        """Per-camera uint8 frames [T, H, W, 3] -> [T, 3, image_size[0], n_cameras * image_size[1]] in [-1, 1]."""
        views = [
            F.interpolate(
                x.permute(0, 3, 1, 2).contiguous().to(torch.float32) / 255.0,  # NCHW memory, as the reference
                size=self.config.image_size,
                mode="bilinear",
                align_corners=False,
                antialias=True,
            )
            for x in frames
        ]
        return (torch.cat(views, dim=-1) - 0.5) / 0.5

    def _eval_image(self, s: dict[str, Any]) -> torch.Tensor:
        """The reference eval's model input (eval_libero_single.py `_obs_to_model_input`): current uint8 frames, already at
        `image_size`, side by side -> bf16 -> x * (2/255) - 1, rounded to bf16 after each op. [3, H, n * W]."""
        frames = [s[f"observation.images.{cam}"][-1] for cam in self.config.cameras]
        if any(tuple(f.shape[:2]) != self.config.image_size for f in frames):
            raise ValueError(f"inference cameras must be at image_size {self.config.image_size} (the env adapter "
                             f"resizes, as the reference eval), got {[tuple(f.shape[:2]) for f in frames]}")  # fmt: skip
        return torch.cat(frames, dim=1).permute(2, 0, 1).to(torch.bfloat16) * (2.0 / 255.0) - 1.0

    def __call__(self, samples: list[dict[str, Any]], mode: Literal["train", "infer"]) -> dict[str, torch.Tensor]:
        stats, c = self.stats, self.config
        assert stats is not None
        ids, mask = self.tokenizer([c.prompt.format(task=s["task"]) for s in samples])
        out = {
            "proprio": torch.stack(
                [_normalize(s["observation.state"][-1], stats[s["embodiment"]]["observation.state"]) for s in samples]
            ),
            "text_ids": ids,
            "text_mask": mask,
        }
        if mode == "infer":
            return out | {"image": torch.stack([self._eval_image(s) for s in samples])}

        pixels = torch.stack(
            [
                self._pixels(
                    [torch.cat([s[f"{p}.images.{cam}"] for p in ("observation", "future")]) for cam in c.cameras]
                )
                for s in samples
            ]
        )  # [B, T, 3, H, W]
        delta = torch.tensor(c.delta_action_mask)
        actions = [
            _normalize(
                torch.where(s["action.is_pad"][:, None] & delta, 0.0, s["action"]), stats[s["embodiment"]]["action"]
            )
            for s in samples
        ]
        return out | {
            "video": pixels.transpose(1, 2),
            "frame_is_pad": torch.stack([torch.cat([s["observation.is_pad"], s["future.is_pad"]]) for s in samples]),
            "action": torch.stack(actions),
            "action_is_pad": torch.stack([s["action.is_pad"] for s in samples]),
        }

    def postprocess_actions(self, actions: torch.Tensor, samples: list[dict[str, Any]]) -> torch.Tensor:
        """Normalized [B, H, D] -> the dataset's action convention (LIBERO: gripper 1 = open, 0 = close)."""
        stats = self.stats
        assert stats is not None
        out = []
        for a, s in zip(actions.float(), samples, strict=True):
            scale, offset = (v.to(a.device) for v in _minmax_scale_offset(stats[s["embodiment"]]["action"]))
            out.append((a - offset) / scale)
        return torch.stack(out)

    def save_extra(self, save_directory: Path) -> None:
        self.tokenizer.tokenizer.save(str(save_directory / TOKENIZER_NAME))

    @classmethod
    def load_extra_kwargs(cls, path: Path) -> dict[str, Any]:
        return {"tokenizer_file": path / TOKENIZER_NAME}
