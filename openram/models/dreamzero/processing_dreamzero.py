# Ported from DreamZero (github.com/dreamzero0/dreamzero @ab790c1, Apache-2.0): the DROID eval transforms of the
# released checkpoint's experiment_cfg/conf.yaml (groot/vla/data/transform/{video,state_action,concat}.py,
# groot/vla/model/dreamzero/transform/dreamzero_cotrain.py), groot/vla/model/n1_5/sim_policy.py (`unapply`, relative
# actions) and socket_test_optimized_AR.py (`ARDroidRoboarenaPolicy`: frame accumulation, action layout).
"""DreamZero processor: DROID samples -> DreamZero inputs, and normalized actions back to joint positions.

- Images, per camera (exterior 1, exterior 2, wrist; 180 x 320 uint8): float32 / 255, center crop 0.95 (171 x 304),
  bilinear antialiased resize to 176 x 320, back to uint8 (`* 255`, truncated), then tiled: the wrist view stretched to
  double width on top (each column repeated), exterior 1 bottom-left, exterior 2 bottom-right -> 352 x 640.
- State (joint position 7, gripper 1): q01 / q99 to [-1, 1] in float64 with float32 statistics, clamped, padded to 64.
- Text: "A multi-view video shows that a robot {task} ... The robot {task}" (task lower-cased), UMT5 tokens, 512.
  The reference cleans text with ftfy before collapsing whitespace; ftfy is not applied here.
- Actions: [B, 24, 32] -> first 8 dims, q99 inverse in float32; the 7 joints are relative to the current joint state
  (added back in float64); the gripper is absolute.

Training (`mode="train"`): samples already in the reference's training format (its dataset's output: `TRAIN_KEYS`,
tiled uint8 clip, UMT5 ids, `action` / `action_mask` chunked, relative joints, normalized), stacked, as
`scripts/parity/dreamzero_train*.py` build them; the reference's DROID sampling, random crop and color jitter are not
ported.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
import torch.nn.functional as F

from openram.data.stats import NormStats
from openram.models.backbone.wan.text_encoder import WanTokenizer
from openram.models.dreamzero.configuration_dreamzero import DreamZeroConfig
from openram.processing_utils import PolicyProcessor

TOKENIZER_NAME = "tokenizer.json"
CAMERAS = ("exterior_image_1_left", "exterior_image_2_left", "wrist_image_left")
EMBODIMENT = "oxe_droid"
TRAIN_KEYS = ("images", "text_ids", "text_mask", "state", "action", "action_mask", "has_real_action")


def q99_normalize(x: torch.Tensor, stats: dict[str, torch.Tensor]) -> torch.Tensor:
    """`Normalizer(mode="q99").forward`: 2 (x - q01) / (q99 - q01) - 1, clamped; dims with q01 == q99 pass through."""
    q01, q99 = stats["q01"].to(x.dtype), stats["q99"].to(x.dtype)
    mask = q01 != q99
    out = torch.zeros_like(x)
    out[..., mask] = (x[..., mask] - q01[..., mask]) / (q99[..., mask] - q01[..., mask])
    out[..., mask] = 2 * out[..., mask] - 1
    out[..., ~mask] = x[..., ~mask].to(x.dtype)
    return torch.clamp(out, -1, 1)


def q99_unnormalize(x: torch.Tensor, stats: dict[str, torch.Tensor]) -> torch.Tensor:
    q01, q99 = stats["q01"].to(dtype=x.dtype, device=x.device), stats["q99"].to(dtype=x.dtype, device=x.device)
    return (x + 1) / 2 * (q99 - q01) + q01


class DreamZeroProcessor(PolicyProcessor):
    config_class = DreamZeroConfig
    config: DreamZeroConfig

    def __init__(self, config: DreamZeroConfig, stats: NormStats | None = None, *, tokenizer_file: str | Path):
        super().__init__(config, stats)
        self.tokenizer = WanTokenizer(tokenizer_file, config.text_len)

    def tile_views(self, frames: dict[str, torch.Tensor]) -> torch.Tensor:
        """Per-camera uint8 frames [T, 180, 320, 3] -> the model's uint8 2x2 layout [T, 352, 640, 3]."""
        h, w = self.config.image_size
        t = frames[CAMERAS[0]].shape[0]
        # All cameras' frames go through each transform as one NCHW-contiguous batch (the reference concatenates the
        # views per transform, which also makes the channels-innermost `VideoToTensor` output contiguous).
        x = (torch.cat([frames[cam] for cam in CAMERAS]).to(torch.float32) / 255.0).permute(0, 3, 1, 2).contiguous()
        ch, cw = int(x.shape[-2] * 0.95), int(x.shape[-1] * 0.95)
        top, left = round((x.shape[-2] - ch) / 2.0), round((x.shape[-1] - cw) / 2.0)
        x = x[..., top : top + ch, left : left + cw]
        x = F.interpolate(x, size=(h, w), mode="bilinear", align_corners=False, antialias=True)
        views = (x.permute(0, 2, 3, 1) * 255).to(torch.uint8).split(t)
        # Channel-major memory ([T, 3, H, W] viewed as [T, H, W, 3]), as the reference's tiled numpy array
        # (`DreamTransform._prepare_video`): the memory layout decides which compiled CLIP graph runs on a restart call.
        out = torch.zeros((t, 3, 2 * h, 2 * w), dtype=torch.uint8).permute(0, 2, 3, 1)
        out[:, :h] = views[2].repeat_interleave(2, dim=2)
        out[:, h:, :w], out[:, h:, w:] = views[0], views[1]
        return out

    def _text(self, tasks: list[str]) -> dict[str, torch.Tensor]:
        ids, mask = self.tokenizer([self.config.prompt.format(task=t.lower()) for t in tasks])
        neg_ids, neg_mask = self.tokenizer([self.config.negative_prompt] * len(tasks))
        return {"text_ids": ids, "text_mask": mask, "negative_ids": neg_ids, "negative_mask": neg_mask}

    def __call__(self, samples: list[dict[str, Any]], mode: Literal["train", "infer"]) -> dict[str, torch.Tensor]:
        """Inference samples: `observation.images.<camera>` uint8 [T, 180, 320, 3] (T = 1 on an episode's first call,
        else 4), `observation.state` float64 [1, 8] (joints, gripper), `task`."""
        if mode == "train":  # samples in the reference's training format (see module doc), stacked
            return {k: torch.stack([s[k] for s in samples]) for k in TRAIN_KEYS}
        stats = self.stats
        assert stats is not None
        c = self.config
        states = []
        for s in samples:
            x = s["observation.state"].to(torch.float64)
            st = stats[EMBODIMENT]
            x = torch.cat([q99_normalize(x[..., :7], st["state.joint_position"]),
                           q99_normalize(x[..., 7:8], st["state.gripper_position"])], dim=-1)  # fmt: skip
            states.append(F.pad(x, (0, c.dit.state_dim - x.shape[-1])))
        images = torch.stack(
            [
                self.tile_views({cam: s[f"observation.images.{cam}"] for cam in CAMERAS}).permute(0, 3, 1, 2)
                for s in samples
            ]
        ).permute(0, 1, 3, 4, 2)  # [B, T, H, W, 3] with channel-major memory (see `tile_views`)
        return {"images": images, "state": torch.stack(states), **self._text([s["task"] for s in samples])}

    def postprocess_actions(self, actions: torch.Tensor, samples: list[dict[str, Any]]) -> torch.Tensor:
        """Normalized [B, 24, 32] -> [B, 24, 8] float32: absolute joint positions (relative + current joints, in
        float64) and gripper position, as the reference's `unapply` + `_convert_action`."""
        stats = self.stats
        assert stats is not None
        st = stats[EMBODIMENT]
        a = actions.float().cpu()
        joints = q99_unnormalize(a[..., :7], st["action.joint_position"]).numpy()
        gripper = q99_unnormalize(a[..., 7:8], st["action.gripper_position"]).numpy()
        current = np.stack([s["observation.state"][-1, :7].to(torch.float64).numpy() for s in samples])
        joints = joints + current[:, None, :]
        return torch.from_numpy(np.concatenate([joints, gripper], axis=-1).astype(np.float32))

    def save_extra(self, save_directory: Path) -> None:
        self.tokenizer.tokenizer.save(str(save_directory / TOKENIZER_NAME))

    @classmethod
    def load_extra_kwargs(cls, path: Path) -> dict[str, Any]:
        return {"tokenizer_file": path / TOKENIZER_NAME}


class RoboArenaFrames:
    """The reference server's frame accumulation (`ARDroidRoboarenaPolicy._convert_observation`): each call brings one
    frame per camera; the first call of a session uses it alone, later calls the last 4 frames (padded at the front
    with the session's first frame)."""

    frames_per_call = 4

    def __init__(self):
        self.buffers: dict[str, list[torch.Tensor]] = {cam: [] for cam in CAMERAS}
        self.first = True

    def __call__(self, frames: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        n = 1 if self.first else self.frames_per_call
        self.first = False
        out = {}
        for cam in CAMERAS:
            buf = self.buffers[cam]
            buf.append(frames[cam])
            use = buf[-n:] if len(buf) >= n else [buf[0]] * (n - len(buf)) + buf
            out[cam] = torch.stack(use)
        return out
