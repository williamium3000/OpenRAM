"""LIBERO in LeRobot format (`yuanty/LIBERO-fastwam`) -> canonical samples.

The data's conventions are kept; the LIBERO env adapter converts at the simulator boundary:
- images are the simulator renders rotated by 180 degrees (env: `obs["agentview_image"][::-1, ::-1]`, same for
  `robot0_eye_in_hand_image`);
- state (8): eef position (3), eef axis-angle (3, from `robot0_eef_quat`), gripper joint positions (2);
- action (7): delta eef position (3), delta eef axis-angle (3), gripper in [0, 1] with 1 = open, 0 = close. The
  simulator takes -1 = open, +1 = close, so env gripper = 1 - 2 * action gripper.
"""

from __future__ import annotations

from typing import Any

import torch

from actionkit.data.requirements import DataRequirements

EMBODIMENT = "libero"
CAMERAS = ("image", "wrist_image")


def delta_indices(req: DataRequirements) -> dict[str, list[int]]:
    """`LeRobotDataset` offsets for `req`: cameras at the observation then future offsets."""
    frames = [*req.obs_offsets, *req.future_offsets]
    out = {f"observation.images.{cam}": frames for cam in req.camera_roles or CAMERAS}
    return out | {"observation.state": list(req.obs_offsets), "action": list(req.action_offsets())}


def to_canonical(item: dict[str, Any], req: DataRequirements) -> dict[str, Any]:
    """A `LeRobotDataset(root, delta_indices(req))` item -> canonical training sample."""
    t = len(req.obs_offsets)
    sample = {
        "observation.state": item["observation.state"],
        "observation.state_dim_mask": torch.ones(8, dtype=torch.bool),
        "observation.is_pad": item["observation.state.is_pad"],
        "action": item["action"],
        "action.is_pad": item["action.is_pad"],
        "action.dim_mask": torch.ones(7, dtype=torch.bool),
        "has_action": True,
        "task": item["task"],
        "embodiment": EMBODIMENT,
        "meta.episode_index": item["episode_index"],
        "meta.frame_index": item["frame_index"],
    }
    cameras = req.camera_roles or CAMERAS
    for cam in cameras:
        key = f"observation.images.{cam}"
        sample[key] = item[key][:t]
        if req.future_offsets:
            sample[f"future.images.{cam}"] = item[key][t:]
    if req.future_offsets:
        sample["future.is_pad"] = item[f"observation.images.{cameras[0]}.is_pad"][t:]
    return sample
