"""LeWM's datasets (HF `quentinll/lewm-*`): one HDF5 file per environment, as stable-worldmodel 0.0.6's `HDF5Dataset`
reads it -> canonical samples, plus the action statistics the reference computes from it.

File layout: `ep_len` / `ep_offset` per episode, then one row per env step: `pixels` uint8 [H, W, 3] (compressed with
an hdf5plugin filter), `action` float32 [A] (NaN rows mark steps without an action), `proprio`, `state`, ...

A sample is a window of `requirements.action_horizon` env steps starting at step `start` of an episode, for every start
with the whole window inside the episode (the reference's `clip_indices`, same order): the frames at the requirements'
offsets (`observation.images.pixels` at 0, `future.images.pixels` after it) and every action of the window
(`action.is_pad` where it is NaN; set to 0 here, the processor zeroes the normalized value as the reference's
`nan_to_num`). No state (LeWM is pixels only).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import h5py
import hdf5plugin  # noqa: F401  (registers the pixel compression filter)
import numpy as np
import torch

from openram.data.requirements import DataRequirements

EMBODIMENT = "lewm"


class LeWMDataset(torch.utils.data.Dataset):
    def __init__(self, path: str | Path, req: DataRequirements):
        self.path, self.req, self.file = Path(path), req, cast(Any, None)
        with h5py.File(self.path, "r") as h5:
            f = cast(Any, h5)
            lengths, self.offsets = f["ep_len"][:], f["ep_offset"][:]
            self.action = f["action"][:]  # cached in memory, as the reference
        nan = np.isnan(self.action)
        if (nan.any(1) & ~nan.all(1)).any():  # the reference zeroes NaN entries, we pad whole steps
            raise ValueError(f"{path}: actions with some but not all dims NaN")
        span = req.action_horizon
        self.clips = [(ep, s) for ep, n in enumerate(lengths) if n >= span for s in range(n - span + 1)]
        self.frames = np.array((*req.obs_offsets, *req.future_offsets))

    def __len__(self) -> int:
        return len(self.clips)

    def __getitem__(self, i: int) -> dict[str, Any]:
        if self.file is None:  # opened lazily: one handle per dataloader worker
            self.file = cast(Any, h5py.File(self.path, "r", swmr=True, rdcc_nbytes=256 * 1024 * 1024))
        ep, start = self.clips[i]
        g = int(self.offsets[ep]) + start
        pixels = torch.from_numpy(self.file["pixels"][g + self.frames])  # increasing rows
        action = torch.from_numpy(self.action[g : g + self.req.action_horizon])
        is_pad = action.isnan().any(-1)
        n_obs = len(self.req.obs_offsets)
        return {
            "observation.images.pixels": pixels[:n_obs],
            "future.images.pixels": pixels[n_obs:],
            "future.is_pad": torch.zeros(len(self.frames) - n_obs, dtype=torch.bool),
            "observation.state": torch.zeros(1, 0),  # LeWM is pixels only
            "observation.state_dim_mask": torch.zeros(0, dtype=torch.bool),
            "observation.is_pad": torch.zeros(1, dtype=torch.bool),
            "action": action.nan_to_num(0.0),
            "action.is_pad": is_pad,
            "action.dim_mask": torch.ones(action.shape[1], dtype=torch.bool),
            "has_action": True,
            "embodiment": EMBODIMENT,
            "meta.episode_index": ep,
            "meta.frame_index": start,
        }


def train_split(n: int, seed: int) -> list[int]:
    """The reference's training subset (`stable_pretraining.data.random_split(dataset, [0.9, 1 - 0.9], generator)` with
    a fresh generator seeded `seed`): the first floor(0.9 n) (+ round-robin remainder) of `randperm(n)`."""
    lengths = [int(np.floor(n * 0.9)), int(np.floor(n * (1 - 0.9)))]
    for i in range(n - sum(lengths)):
        lengths[i % 2] += 1
    return torch.randperm(n, generator=torch.Generator().manual_seed(seed)).tolist()[: lengths[0]]


def action_stats(path: str | Path) -> dict[str, Any]:
    """The reference's two normalizations of the actions (rows without NaN), as `LeWMConfig` fields:
    - training (le-wm `get_column_normalizer`): float32 torch mean and unbiased std;
    - planning (sklearn `StandardScaler.fit`, le-wm eval.py): float64 mean and population std, computed as sklearn's
      `_incremental_mean_and_var` does for a first fit (BSD-3-Clause, copied: two-pass with a correction term)."""
    with h5py.File(path, "r") as f:
        x = cast(Any, f)["action"][:]
    x = x[~np.isnan(x).any(axis=1)]
    t = torch.from_numpy(np.array(x))
    n = x.shape[0]
    new_sum = np.sum(x, axis=0, dtype=np.float64)
    temp = x - new_sum / n
    correction = np.sum(temp, axis=0, dtype=np.float64)
    temp **= 2
    var = (np.sum(temp, axis=0, dtype=np.float64) - correction**2 / n) / n
    return {
        "action_mean": tuple(t.mean(0).tolist()),
        "action_std": tuple(t.std(0).tolist()),
        "plan_action_mean": tuple((new_sum / n).tolist()),
        "plan_action_scale": tuple(np.sqrt(var).tolist()),
    }
