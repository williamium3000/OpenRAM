"""LIBERO as SimVLA trains on it: the original LIBERO hdf5 files (HF `yifengzhu-hf/LIBERO-datasets`: 128x128 renders,
no-op steps kept, every demo) -> canonical samples, and SimVLA's sampling order (docs/models/simvla.md).

Conventions (SimVLA's `LiberoHDF5Handler`, datasets/domain_handler/libero_hdf5.py @32700d0):
- images: `obs/agentview_rgb`, `obs/eye_in_hand_rgb` rotated 180 degrees (= the env adapter's renders);
- state (8): `obs/ee_pos`, `obs/ee_ori` (euler xyz) -> scipy quaternion -> robosuite's quat2axisangle (float32 per
  row), `obs/gripper_states`, as float32;
- action (7): `actions` (LIBERO's env convention: gripper -1 open / +1 close); the frames t < T - 10 of a demo are
  samples, the task is parsed from the file name.

`SimVLAStream` orders them as SimVLA's `SmolVLMDataReader` does: per rank, `workers` independent infinite streams (each
pass: the files shuffled, within a file the demos, within a demo the frames; a demo's frames come together), a batch is
`batch_size` consecutive items of one stream, batches round-robin over the streams. Their shuffles come from Python's
`random` seeded from torch in each worker, so the permutations are not reproducible: ours are seeded with (seed, rank,
worker, pass). Use with the trainer's `shuffle=False` (the global index decodes to the step, the rank and the slot).
"""

from __future__ import annotations

import math
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import torch

EMBODIMENT = "libero"
SUITES = ("libero_10", "libero_goal", "libero_object", "libero_spatial", "libero_90")  # their libero_train.json


def task_from_filename(path: Path) -> str:
    """Copied from SimVLA create_libero_meta.py parse_task_from_filename."""
    task = re.sub(r"_demo\.hdf5$", "", path.name)
    m = re.search(r"SCENE\d+_", task)
    return (task[m.end() :] if m else task).replace("_", " ")


# Copied from SimVLA datasets/domain_handler/libero_hdf5.py _quat2axisangle_single
def quat2axisangle(quat: np.ndarray) -> np.ndarray:
    quat = quat.copy()
    if quat[3] > 1.0:
        quat[3] = 1.0
    elif quat[3] < -1.0:
        quat[3] = -1.0
    den = np.sqrt(1.0 - quat[3] * quat[3])
    if math.isclose(den, 0.0):
        return np.zeros(3, dtype=np.float32)
    return ((quat[:3] * 2.0 * math.acos(quat[3])) / den).astype(np.float32)


class LiberoHdf5Dataset(torch.utils.data.Dataset):
    """Every sample frame of the suites' hdf5 files (file order sorted per suite, demos as stored, frames in order)."""

    def __init__(self, root: str | Path, num_actions: int = 10, suites: tuple[str, ...] = SUITES):
        import h5py

        self.num_actions = num_actions
        self.files = [f for s in suites for f in sorted((Path(root) / s).glob("*.hdf5"))]
        if missing := [s for s in suites if not any((Path(root) / s).glob("*.hdf5"))]:
            raise FileNotFoundError(f"no *.hdf5 under {root}/{missing}")
        self.demos: list[tuple[int, str, int]] = []  # (file, demo key, length)
        for i, f in enumerate(self.files):
            with h5py.File(f, "r") as h:
                data: Any = h["data"]
                self.demos += [(i, k, len(data[k]["actions"])) for k in data]
        lengths = np.array([max(0, t - num_actions) for _, _, t in self.demos])
        self.demo_start = np.concatenate([[0], np.cumsum(lengths)])
        self._h5: dict[int, Any] = {}

    def __len__(self) -> int:
        return int(self.demo_start[-1])

    def __getitem__(self, index: int) -> dict[str, Any]:
        from scipy.spatial.transform import Rotation

        d = int(np.searchsorted(self.demo_start, index, side="right")) - 1
        f, key, _ = self.demos[d]
        t = index - int(self.demo_start[d])
        if f not in self._h5:
            import h5py

            self._h5[f] = h5py.File(self.files[f], "r")
        demo = self._h5[f]["data"][key]
        quat = Rotation.from_euler("xyz", np.asarray(demo["obs/ee_ori"][t])).as_quat()
        state = np.concatenate([demo["obs/ee_pos"][t], quat2axisangle(quat), demo["obs/gripper_states"][t]])
        image = lambda k: torch.from_numpy(np.ascontiguousarray(demo[k][t][::-1, ::-1]))[None]  # noqa: E731
        return {
            "observation.images.image": image("obs/agentview_rgb"),
            "observation.images.wrist_image": image("obs/eye_in_hand_rgb"),
            "observation.state": torch.from_numpy(state.astype(np.float32))[None],
            "observation.state_dim_mask": torch.ones(8, dtype=torch.bool),
            "observation.is_pad": torch.zeros(1, dtype=torch.bool),
            "action": torch.from_numpy(np.asarray(demo["actions"][t + 1 : t + 1 + self.num_actions], np.float32)),
            "action.is_pad": torch.zeros(self.num_actions, dtype=torch.bool),
            "action.dim_mask": torch.ones(7, dtype=torch.bool),
            "has_action": True,
            "task": task_from_filename(self.files[f]),
            "embodiment": EMBODIMENT,
        }


class SimVLAStream(torch.utils.data.Dataset):
    """`base` in SimVLA's order for `world_size` ranks of `batch_size`, `workers` streams per rank (see the module
    docstring). Index k of the trainer's unshuffled order = slot k % batch_size of rank (k // batch_size) % world_size
    at global step k // (batch_size * world_size)."""

    def __init__(self, base: LiberoHdf5Dataset, *, batch_size: int, world_size: int, workers: int, seed: int):
        self.base, self.batch_size, self.world_size, self.workers, self.seed = (
            base,
            batch_size,
            world_size,
            workers,
            seed,
        )
        g = batch_size * world_size
        self.length = math.ceil(len(base) / g) * g  # whole steps: the sampler pads nothing

    def __len__(self) -> int:
        return self.length

    @lru_cache(maxsize=16)  # noqa: B019
    def _pass(self, rank: int, worker: int, n: int) -> np.ndarray:
        """Base indices of pass n of a stream: files, then their demos, then their frames, each shuffled."""
        rng = np.random.default_rng((self.seed, rank, worker, n))
        demos_of: dict[int, list[int]] = {}
        for d, (f, _, _) in enumerate(self.base.demos):
            demos_of.setdefault(f, []).append(d)
        out = []
        for f in rng.permutation(len(self.base.files)):
            for d in rng.permutation(demos_of.get(int(f), [])):
                start, end = self.base.demo_start[d], self.base.demo_start[d + 1]
                out.append(start + rng.permutation(end - start))
        return np.concatenate(out)

    def __getitem__(self, index: int) -> dict[str, Any]:
        step, rest = divmod(index, self.batch_size * self.world_size)  # (the epoch is in the index: shuffle=False)
        rank, slot = divmod(rest, self.batch_size)
        worker, q = step % self.workers, step // self.workers
        n, offset = divmod(q * self.batch_size + slot, len(self.base))
        return self.base[int(self._pass(rank, worker, n)[offset])]
