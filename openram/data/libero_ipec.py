"""LIBERO as StarVLA trains on it: IPEC-COMMUNITY's LeRobot v2.1 conversion of OpenVLA's `modified_libero_rlds`
(`libero_{object,goal,spatial,10}_no_noops_1.0.0_lerobot`: no-op steps and failed demos removed) -> canonical samples,
mixed as StarVLA's `libero_all` (docs/models/starvla.md). Each suite is read with `LeRobotDataset` from its LeRobot
v3.0 copy with the images as lossless FFV1 video (`scripts/convert_lerobot_v2_to_v30.py --codec ffv1`, run in
envs/starvla_ref: every frame as StarVLA's `torchvision_av` reader decodes the AV1 originals).

The data's conventions are kept (the StarVLA processor consumes them as they are):
- images: 256x256, the simulator renders rotated by 180 degrees (as `openram.envs.libero` delivers them);
- state (8): eef position, eef roll / pitch / yaw, a pad, gripper (unused by QwenOFT);
- action (7): delta eef position, delta rotation, gripper 1 = open / 0 = close.

The mixture is StarVLA's `LeRobotMixtureDataset` (gr00t_lerobot/datasets.py at f18fbc2) as `get_vla_dataset` builds it:
mode "train", seed 42, weights 1 per suite normalized (no balancing), length = max(suite length / weight); item k of
epoch e is drawn afresh: `rng = default_rng(safe_hash((e, k, seed)))`, a suite `rng.choice(4, p=weights)`, a frame
`rng.choice(len(suite))` (frames in episode order: their cached `steps_data_index.pkl`). The epoch comes in the index
(`e * len + k`: the trainer's `shuffle=False` order), as accelerate's `set_epoch` hands it to the reference.
A draw on a frame their reader cannot decode (meta/unreadable_frames.json of the copy: libero_goal episode 82, wrist
frames 104-105) raises in the reference, which retries with another item of the epoch, `random.randint(0, len - 1)`
from its DataLoader worker's `random` (seeded from the main process' torch RNG: not reproducible); ours comes from a
generator seeded with the index (~1e-5 of the items).

The Qwen2.5-VL releases trained at starVLA 2318d9d, whose data differ in two ways (both options, off for f18fbc2):
- `delete_pause_frames` (`get_vla_dataset`'s default there): the suites hold only the frames that move
  (`moving_frames`; 272,104 of 273,465, the releases' `num_transitions`), the draws index those;
- `keyframe_images`: its reader, called with one timestamp, seeks to the keyframe at or before it and returns the
  first frame it decodes. Every AV1 original has its keyframes at exactly the even frames (all 3,386 videos checked),
  so the images of frame t are those of frame 2 * (t // 2). It reads every frame so (episode 82's wrist frames 104-105
  as frame 104, which the copy stores): nothing to redraw.
"""

from __future__ import annotations

import hashlib
import json
import random
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch

from openram.data.lerobot import LeRobotDataset
from openram.data.requirements import DataRequirements

EMBODIMENT = "libero"
SUITES = ("libero_object", "libero_goal", "libero_spatial", "libero_10")  # `libero_all`'s order
CAMERAS = {"image": "observation.images.image", "wrist_image": "observation.images.wrist_image"}
SEED = 42  # get_vla_dataset's default (the config's `seed` does not reach it)
EPSILON = 5e-4  # 2318d9d's pause threshold


def delta_indices(req: DataRequirements) -> dict[str, list[int]]:
    offsets = list(req.obs_offsets) + list(req.future_offsets)
    cams = {CAMERAS[c]: offsets for c in req.camera_roles or CAMERAS}
    return cams | {"observation.state": list(req.obs_offsets), "action": list(req.action_offsets())}


def to_canonical(item: dict[str, Any], req: DataRequirements) -> dict[str, Any]:
    """A `LeRobotDataset(root, delta_indices(req))` item -> canonical training sample."""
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
    t = len(req.obs_offsets)
    for c in req.camera_roles or CAMERAS:
        sample[f"observation.images.{c}"] = item[CAMERAS[c]][:t]
        if req.future_offsets:
            sample[f"future.images.{c}"] = item[CAMERAS[c]][t:]
            sample["future.is_pad"] = item[f"{CAMERAS[c]}.is_pad"][t:]
    return sample


# Copied from StarVLA starVLA/dataloader/gr00t_lerobot/datasets.py (f18fbc2) safe_hash
def safe_hash(input_tuple: tuple) -> int:
    seed = int(hashlib.sha256(repr(input_tuple).encode("utf-8")).hexdigest(), 16)
    return seed & 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFF


def draw(epoch: int, index: int, lengths: Sequence[int], seed: int = SEED) -> tuple[int, int]:
    """(suite, frame) of mixture item `index` in `epoch` (`LeRobotMixtureDataset.sample_step`, equal weights)."""
    rng = np.random.default_rng(safe_hash((epoch, index, seed)))
    suite = int(rng.choice(len(lengths), p=np.full(len(lengths), 1 / len(lengths))))
    return suite, int(rng.choice(lengths[suite]))


def moving_frames(action: torch.Tensor, starts: Sequence[int]) -> np.ndarray:
    """Frames 2318d9d's `delete_pause_frame` keeps (`_get_all_steps_single_process`): a delta position (action 0-2)
    above EPSILON, compared in float64 (its `.tolist()` floats), or a gripper (action 6) other than at the episode's
    previous frame (its first frame: compared with itself)."""
    a = action.double().numpy()
    grip = np.r_[False, a[1:, 6] != a[:-1, 6]]
    grip[list(starts)] = False
    return np.flatnonzero((np.abs(a[:, :3]) > EPSILON).any(1) | grip)


def unreadable_frames(data: LeRobotDataset) -> set[int]:
    """Frame indices of the rows listed in meta/unreadable_frames.json (scripts/convert_lerobot_v2_to_v30.py)."""
    path = data.root / "meta" / "unreadable_frames.json"
    start = dict(zip(data.episodes["episode_index"], data.episodes["dataset_from_index"], strict=True))
    return {start[e] + i for _, e, i in json.loads(path.read_text())} if path.is_file() else set()


class LiberoIpecMixture(torch.utils.data.Dataset):
    """Canonical samples of the four suites as StarVLA's mixture draws them; index `e * len(self) + k` = item k of
    epoch e."""

    def __init__(
        self,
        root: str | Path,
        req: DataRequirements,
        suffix: str = "_no_noops_1.0.0_lerobot_v30_ffv1",
        *,
        delete_pause_frames: bool = False,
        keyframe_images: bool = False,
    ):
        self.req = req
        paths = [Path(root) / f"{s}{suffix}" for s in SUITES]
        indices = delta_indices(req)
        self.cams = [k for k in indices if k in CAMERAS.values()] if keyframe_images else []
        self.suites = [LeRobotDataset(p, {k: v for k, v in indices.items() if k not in self.cams}) for p in paths]
        self.images = [LeRobotDataset(p, {k: indices[k] for k in self.cams}) for p in paths] if self.cams else []
        self.steps = [
            moving_frames(d.columns["action"], d.ep_from.tolist()) if delete_pause_frames else np.arange(len(d))
            for d in self.suites
        ]
        self.lengths = [len(s) for s in self.steps]
        self.n = len(SUITES) * max(self.lengths)  # max(length / weight), weights 1 / 4
        self.unreadable = [set() if keyframe_images else unreadable_frames(d) for d in self.suites]

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, index: int) -> dict[str, Any]:
        epoch, k = divmod(index, self.n)
        suite, j = draw(epoch, k, self.lengths)
        retry = random.Random(index)
        while (frame := int(self.steps[suite][j])) in self.unreadable[suite]:
            suite, j = draw(epoch, retry.randint(0, self.n - 1), self.lengths)
        item = self.suites[suite][frame]
        if self.cams:
            image = self.images[suite][frame - item["frame_index"] % 2]
            item |= {k: image[k] for k in self.cams}
        return to_canonical(item, self.req)


class LiberoIpecSuite(torch.utils.data.Dataset):
    """Canonical samples of one suite as GR00T N1.7 fine-tunes on it (Isaac-GR00T 708617f
    `ShardedSingleStepDataset`): only the frames whose whole action chunk lies inside the episode (its
    `get_effective_episode_length`: length - horizon + 1 per episode), in episode order. Their order (shards of 10 %
    of an episode's steps, a shard schedule, a shuffle buffer per DataLoader worker) is not reproduced: the trainer
    shuffles these frames uniformly per epoch."""

    def __init__(self, root: str | Path, req: DataRequirements):
        self.req, self.data = req, LeRobotDataset(root, delta_indices(req))
        h = req.action_horizon
        self.frames = np.concatenate([np.arange(a, b - h + 1) for a, b in zip(self.data.ep_from.tolist(),
                                                                              self.data.ep_to.tolist(), strict=True)])  # fmt: skip

    def __len__(self) -> int:
        return len(self.frames)

    def __getitem__(self, index: int) -> dict[str, Any]:
        return to_canonical(self.data[int(self.frames[index])], self.req)
