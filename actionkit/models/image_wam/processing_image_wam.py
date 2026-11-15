# Ported from ImageWAM (github.com/yuyangalin/ImageWAM @5d4a341, MIT): src/imagewam/datasets/lerobot/
# {robot_video_dataset.py (endpoint_frames_only), processors/imagewam_processor.py, utils/normalizer.py,
# transforms/image.py (incl. `VideoAugmentation`)}, and the Qwen3 prompt encoding of
# models/backbones/imagewam.py:_encode_flux2_prompts.
"""ImageWAM processor: canonical samples -> ImageWAM inputs, matching the reference training pipeline (train) and its
LIBERO eval (infer).

- Images (current frame t and, for training, the target frame t + action_horizon), per camera: uint8 -> float32 /
  255 -> bilinear antialiased resize to `image_size`; for training, with probability `augment_p` per sample, every
  camera is augmented (`augment`); cameras side by side, then (x - 0.5) / 0.5. Inference reproduces the reference
  eval instead: cameras arrive at `image_size` (PIL-resized by the env adapter), then uint8 -> bf16 -> x * (2/255) - 1
  in bf16.
- State / action: min/max to [-1, 1], clamped to +-5. Delta action dims are zeroed at padded steps before
  normalization; masked (absent) state / action dims are zeroed after it.
- Text: the prompt through the Qwen3 chat template, padded / truncated to `text_len`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF

from actionkit.data.stats import NormStats
from actionkit.models.backbone.qwen3.text_encoder import Qwen3Tokenizer
from actionkit.models.image_wam.configuration_image_wam import ImageWAMConfig
from actionkit.processing_utils import PolicyProcessor

TOKENIZER_NAME = "tokenizer.json"


# Copied from actionkit.models.fast_wam.processing_fast_wam
def _minmax_scale_offset(stats: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    """`SingleFieldLinearNormalizer(mode="min/max")`, op for op: a dim with range < 1e-4 is only shifted by -min."""
    lo, hi = stats["min"], stats["max"]
    ignore = hi - lo < 1e-4
    scale = 2.0 / torch.where(ignore, 2.0, hi - lo)
    return scale, torch.where(ignore, 0.0 - lo, -1.0 - scale * lo)


# Copied from actionkit.models.fast_wam.processing_fast_wam
def _normalize(x: torch.Tensor, stats: dict[str, torch.Tensor]) -> torch.Tensor:
    scale, offset = _minmax_scale_offset(stats)
    return torch.clamp(x * scale + offset, -5.0, 5.0)


_AUGMENT_TYPES = ("corrupt_only", "color_only", "both", "both")


def _uniform(low: float, high: float) -> float:
    return float(torch.empty(()).uniform_(low, high).item())


def augment(frames: torch.Tensor) -> torch.Tensor:
    """One camera's frames [T, 3, H, W] in [0, 1] -> augmented, with the same random parameters for every frame.

    `VideoAugmentation._augment_frames` (transforms/image.py) with the LIBERO recipe's parameters (configs/data/
    libero_omnigen2_pair.yaml): the same torchvision ops in the same order on the same draws of the global torch RNG,
    so a seeded call reproduces the reference bit for bit."""
    kind = _AUGMENT_TYPES[int(torch.randint(0, len(_AUGMENT_TYPES), ()).item())]
    if kind != "corrupt_only":
        # color jitter (brightness 0.3, contrast 0.3, saturation 0.25, hue 0.04) in random order, gamma, exposure
        ops = (TF.adjust_brightness, TF.adjust_contrast, TF.adjust_saturation, TF.adjust_hue)
        factors = (
            _uniform(1 - 0.3, 1 + 0.3),
            _uniform(1 - 0.3, 1 + 0.3),
            _uniform(1 - 0.25, 1 + 0.25),
            _uniform(-0.04, 0.04),
        )
        for i in torch.randperm(len(ops)).tolist():
            frames = ops[i](frames, factors[i])
        frames = TF.adjust_gamma(frames.clamp(0.0, 1.0), gamma=_uniform(0.8, 1.25))
        frames = frames * (2.0 ** _uniform(-0.25, 0.25))
    if kind != "color_only":
        frames = frames + torch.randn((1, *frames.shape[1:]), dtype=frames.dtype) * 0.015
    # random crop of 92-100% of each side, resized back
    h, w = frames.shape[-2:]
    side = _uniform(0.92, 1.0)
    crop_h, crop_w = round(h * side), round(w * side)
    top = int(torch.randint(0, h - crop_h + 1, ()).item())
    left = int(torch.randint(0, w - crop_w + 1, ()).item())
    bilinear = TF.InterpolationMode.BILINEAR
    frames = TF.resized_crop(frames, top, left, crop_h, crop_w, [h, w], interpolation=bilinear, antialias=True)
    angle = _uniform(-8.0, 8.0)
    frames = TF.rotate(frames, angle, interpolation=bilinear, fill=[frames.mean().item()])
    return frames.clamp(0.0, 1.0)


class ImageWAMProcessor(PolicyProcessor):
    config_class = ImageWAMConfig
    config: ImageWAMConfig

    def __init__(self, config: ImageWAMConfig, stats: NormStats | None = None, *, tokenizer_file: str | Path):
        super().__init__(config, stats)
        self.tokenizer = Qwen3Tokenizer(tokenizer_file, config.text_len)

    # Copied from actionkit.models.fast_wam.processing_fast_wam.FastWAMProcessor._pixels, with the augmentation added
    def _pixels(self, frames: list[torch.Tensor]) -> torch.Tensor:
        """Per-camera uint8 frames [T, H, W, 3] -> [T, 3, image_size[0], n_cameras * image_size[1]] in [-1, 1],
        augmented with probability `augment_p`."""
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
        p = self.config.augment_p
        if p and torch.rand(()) < p:  # one draw per sample, then each camera: `VideoAugmentation.forward`
            views = [augment(v) for v in views]
        return (torch.cat(views, dim=-1) - 0.5) / 0.5

    # Copied from actionkit.models.fast_wam.processing_fast_wam.FastWAMProcessor._eval_image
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
        proprio = [
            torch.where(
                s["observation.state_dim_mask"],
                _normalize(s["observation.state"][-1], stats[s["embodiment"]]["observation.state"]),
                0.0,
            )
            for s in samples
        ]
        out = {"proprio": torch.stack(proprio), "text_ids": ids, "text_mask": mask}
        if mode == "infer":
            return out | {"image": torch.stack([self._eval_image(s) for s in samples])}

        pixels = torch.stack(
            [
                self._pixels(
                    [torch.cat([s[f"{p}.images.{cam}"] for p in ("observation", "future")]) for cam in c.cameras]
                )
                for s in samples
            ]
        )  # [B, 2, 3, H, W]: frames t and t + action_horizon

        delta = torch.tensor(c.delta_action_mask)
        actions = [
            torch.where(
                s["action.dim_mask"],
                _normalize(
                    torch.where(s["action.is_pad"][:, None] & delta, 0.0, s["action"]),
                    stats[s["embodiment"]]["action"],
                ),
                0.0,
            )
            for s in samples
        ]
        return out | {
            "image": pixels[:, 0],
            "target_image": pixels[:, 1],
            "action": torch.stack(actions),
            "action_is_pad": torch.stack([s["action.is_pad"] for s in samples]),
            "action_dim_is_pad": torch.stack([~s["action.dim_mask"] for s in samples]),
        }

    # Copied from actionkit.models.fast_wam.processing_fast_wam.FastWAMProcessor
    def postprocess_actions(self, actions: torch.Tensor, samples: list[dict[str, Any]]) -> torch.Tensor:
        """Normalized [B, H, D] -> the dataset's action convention (LIBERO: gripper 1 = open, 0 = close)."""
        stats = self.stats
        assert stats is not None
        out = []
        for a, s in zip(actions.float(), samples, strict=True):
            scale, offset = (v.to(a.device) for v in _minmax_scale_offset(stats[s["embodiment"]]["action"]))
            out.append((a - offset) / scale)
        return torch.stack(out)

    # Copied from actionkit.models.fast_wam.processing_fast_wam.FastWAMProcessor
    def save_extra(self, save_directory: Path) -> None:
        self.tokenizer.tokenizer.save(str(save_directory / TOKENIZER_NAME))

    # Copied from actionkit.models.fast_wam.processing_fast_wam.FastWAMProcessor
    @classmethod
    def load_extra_kwargs(cls, path: Path) -> dict[str, Any]:
        return {"tokenizer_file": path / TOKENIZER_NAME}
