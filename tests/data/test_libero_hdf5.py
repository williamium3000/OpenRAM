"""SimVLA's LIBERO hdf5 data: the sampling order (fake base) and the reader (a fake hdf5 file, where h5py exists)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
import torch

from openram.data.libero_hdf5 import LiberoHdf5Dataset, SimVLAStream, task_from_filename


class FakeBase:
    """Two files of demos (lengths 30, 25 / 40): items are their own indices."""

    def __init__(self):
        self.files = [Path("a"), Path("b")]
        self.demos = [(0, "demo_0", 30), (0, "demo_1", 25), (1, "demo_0", 40)]
        self.demo_start = np.array([0, 20, 35, 65])  # 10 frames per demo are not samples

    def __len__(self):
        return 65

    def __getitem__(self, i):
        return i


def test_stream_batches_come_from_one_demo_and_cover_a_pass():
    base = FakeBase()
    stream = SimVLAStream(cast(LiberoHdf5Dataset, base), batch_size=5, world_size=2, workers=2, seed=0)
    assert len(stream) == math.ceil(65 / 10) * 10
    demo_of = lambda i: int(np.searchsorted(base.demo_start, i, side="right")) - 1  # noqa: E731
    items: list[Any] = [stream[k] for k in range(len(stream) * 6)]  # six epochs (the index carries the epoch)
    batches = [items[k : k + 5] for k in range(0, len(items), 5)]
    assert sum(len({demo_of(i) for i in b}) == 1 for b in batches) >= len(batches) // 2  # mostly one demo
    # rank 0, worker 0: steps 0, 2, 4, ...; its stream is one permutation of the 65 items, then another
    stream00 = [i for s in range(0, 42, 2) for i in batches[2 * s]]
    assert sorted(stream00[:65]) == list(range(65)) and stream00[:65] != list(range(65))
    assert batches[0] != batches[1]  # the two ranks differ


def test_task_from_filename():
    p = Path("KITCHEN_SCENE3_turn_on_the_stove_and_put_the_moka_pot_on_it_demo.hdf5")
    assert task_from_filename(p) == "turn on the stove and put the moka pot on it"


def test_reader(tmp_path):
    h5py = pytest.importorskip("h5py")
    pytest.importorskip("scipy")
    (tmp_path / "libero_goal").mkdir()
    rng = np.random.default_rng(0)
    with h5py.File(tmp_path / "libero_goal" / "SCENE1_open_it_demo.hdf5", "w") as f:
        d = f.create_group("data/demo_0")
        d["actions"] = rng.uniform(-1, 1, (14, 7))
        d["obs/agentview_rgb"] = rng.integers(0, 256, (14, 4, 4, 3), dtype=np.uint8)
        d["obs/eye_in_hand_rgb"] = rng.integers(0, 256, (14, 4, 4, 3), dtype=np.uint8)
        d["obs/ee_pos"] = rng.normal(size=(14, 3))
        d["obs/ee_ori"] = np.zeros((14, 3))
        d["obs/gripper_states"] = rng.normal(size=(14, 2))
    data = LiberoHdf5Dataset(tmp_path, num_actions=10, suites=("libero_goal",))
    assert len(data) == 4  # frames 0..3 of 14
    s = data[2]
    with h5py.File(tmp_path / "libero_goal" / "SCENE1_open_it_demo.hdf5") as f:
        d = f["data/demo_0"]
        assert torch.equal(
            s["observation.images.image"][0], torch.from_numpy(d["obs/agentview_rgb"][2][::-1, ::-1].copy())
        )
        assert torch.equal(s["action"], torch.from_numpy(d["actions"][3:13].astype(np.float32)))
        assert s["observation.state"][0, 3:6].tolist() == [0.0, 0.0, 0.0]  # identity rotation
    assert s["task"] == "open it"
