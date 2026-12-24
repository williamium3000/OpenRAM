"""LIBERO as openpi trains on it: HF `physical-intelligence/libero` at branch v2.0 (= 9dfa695: what openpi's lerobot
resolves; LeRobot v2.0, openpi's conversion of OpenVLA's `modified_libero_rlds`, the 4 suites, no-op steps and failed
demos removed) -> canonical samples. Read with `LeRobotDataset` from its LeRobot v3.0 copy with the images as lossless
FFV1 video (`scripts/convert_lerobot_v2_to_v30.py --codec ffv1`: every frame and column equal to the PNGs, DESIGN §3).

The data's conventions are kept (the π0.5 processor consumes them as they are):
- images: 256x256, the simulator renders rotated by 180 degrees (as `openram.envs.libero` delivers them);
- state (8): eef position, eef axis-angle, gripper joint positions (as the env adapter);
- action (7): delta eef position, delta axis-angle, gripper in LIBERO's env convention -1 = open, +1 = close (unlike
  `openram.data.libero`'s LIBERO-fastwam data: 1 = open, 0 = close), evaluated with raw env actions.
"""

from __future__ import annotations

from typing import Any

import torch

from openram.data.lerobot import LeRobotDataset
from openram.data.requirements import DataRequirements

EMBODIMENT = "libero"
CAMERAS = {"image": "image", "wrist_image": "wrist_image"}  # canonical role: dataset key


def delta_indices(req: DataRequirements) -> dict[str, list[int]]:
    cams = {CAMERAS[c]: list(req.obs_offsets) for c in req.camera_roles or CAMERAS}
    return cams | {"state": list(req.obs_offsets), "actions": list(req.action_offsets())}


def to_canonical(item: dict[str, Any], req: DataRequirements) -> dict[str, Any]:
    """A `LeRobotDataset(root, delta_indices(req))` item -> canonical training sample."""
    sample = {
        "observation.state": item["state"],
        "observation.state_dim_mask": torch.ones(8, dtype=torch.bool),
        "observation.is_pad": item["state.is_pad"],
        "action": item["actions"],
        "action.is_pad": item["actions.is_pad"],
        "action.dim_mask": torch.ones(7, dtype=torch.bool),
        "has_action": True,
        "task": item["task"],
        "embodiment": EMBODIMENT,
        "meta.episode_index": item["episode_index"],
        "meta.frame_index": item["frame_index"],
    }
    return sample | {f"observation.images.{c}": item[CAMERAS[c]] for c in req.camera_roles or CAMERAS}


class LiberoOpenpiDataset(torch.utils.data.Dataset):
    """`LeRobotDataset` + `to_canonical`: canonical samples of the whole dataset (frame index order)."""

    def __init__(self, root: str, req: DataRequirements):
        self.req, self.data = req, LeRobotDataset(root, delta_indices(req))

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, i: int) -> dict[str, Any]:
        return to_canonical(self.data[i], self.req)
