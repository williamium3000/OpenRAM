"""A CALVIN split (http://calvin.cs.uni-freiburg.de, MIT; `task_ABC_D/training`) -> canonical training samples, as
ReconVLA's data preparation enumerates them (github.com/OpenHelix-Team/ReconVLA @047ccd9, scripts/helper/
calvin_extract_task.py + calvin_json.py; docs/models/reconvla.md):
- one sample per frame of every language window (windows overlap, so frames repeat); windows in the order of their
  task folders' sorted names "{i}_{task}", frames ascending; frames without a gaze box are dropped (unstack_block);
- cameras: `static` (200 x 200) and `gripper` (84 x 84) renders, and `gaze`, the static frame cropped to the window's
  box for that frame (scripts/calvin_gaze_crops.py) and passed through a JPEG file as the reference stores its crops
  (`cv2.imwrite(".jpg")`: quality 95; Pillow's encoder at quality 95 writes the same bytes);
- state: the 15-d robot_obs, actions: the frame's and the next 4 frames' 7-d rel_actions, past the window's end padded
  (`action.is_pad`), task: the window's annotation. State and actions are float64 and go through `float(str(x))`, as the
  reference writes them to its JSON as text and parses them back.
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

EMBODIMENT = "calvin"


def _jpeg95(img: np.ndarray) -> np.ndarray:
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="JPEG", quality=95)
    return np.array(Image.open(buf).convert("RGB"))


def _as_text_floats(x: np.ndarray) -> torch.Tensor:
    return torch.tensor([float(str(v)) for v in x.reshape(-1)], dtype=torch.float64).view(x.shape)


class CalvinDataset(torch.utils.data.Dataset):
    def __init__(self, split: str | Path, boxes: dict[str, dict[str, list[int]]], action_horizon: int = 5):
        self.split, self.boxes, self.horizon = Path(split), boxes, action_horizon
        ann = np.load(self.split / "lang_annotations/auto_lang_ann.npy", allow_pickle=True).item()
        self.windows = [(tuple(int(f) for f in idx), text) for idx, text in zip(ann["info"]["indx"], ann["language"]["ann"], strict=True)]  # fmt: skip
        order = sorted(range(len(self.windows)), key=lambda i: f"{i}_{ann['language']['task'][i]}")
        self.items = [(i, f) for i in order for f in range(self.windows[i][0][0], self.windows[i][0][1] + 1)
                      if str(f) in boxes.get(str(i), {})]  # fmt: skip

    def __len__(self) -> int:
        return len(self.items)

    def _episode(self, frame: int):
        return np.load(self.split / f"episode_{frame:07d}.npz")

    def __getitem__(self, k: int) -> dict[str, Any]:
        i, f = self.items[k]
        (_, end), task = self.windows[i]
        ep = self._episode(f)
        x1, y1, x2, y2 = self.boxes[str(i)][str(f)]
        n = min(self.horizon, end - f + 1)
        actions = np.stack([self._episode(g)["rel_actions"] for g in range(f, f + n)])
        actions = np.concatenate([actions, np.repeat(actions[-1:], self.horizon - n, axis=0)])
        static = ep["rgb_static"]
        return {
            "observation.images.static": torch.from_numpy(static)[None],
            "observation.images.gripper": torch.from_numpy(ep["rgb_gripper"])[None],
            "observation.images.gaze": torch.from_numpy(_jpeg95(np.ascontiguousarray(static[y1:y2, x1:x2])))[None],
            "observation.state": _as_text_floats(ep["robot_obs"])[None],
            "observation.state_dim_mask": torch.ones(15, dtype=torch.bool),
            "observation.is_pad": torch.zeros(1, dtype=torch.bool),
            "action": _as_text_floats(actions),
            "action.is_pad": torch.arange(self.horizon) >= n,
            "action.dim_mask": torch.ones(7, dtype=torch.bool),
            "has_action": True,
            "task": str(task),
            "embodiment": EMBODIMENT,
            "meta.window": i,
            "meta.frame_index": f,
        }
