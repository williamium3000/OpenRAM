"""`CosmosLiberoDataset` on a tiny synthetic `LIBERO-Cosmos-Policy` layout (the reference's samples, bit for bit, are
checked by scripts/parity/cosmos_policy_data.py)."""

from __future__ import annotations

import io
import json
import pickle
import random

import h5py
import numpy as np
import pytest
import torch
from PIL import Image

from openram.models.cosmos_policy.dataset_cosmos_policy import (
    CosmosLiberoDataset,
    command_from_filename,
    epoch_structure,
    monte_carlo_returns,
)

SIZE = 16
CMD = "put the bowl on the plate"


def _jpegs(n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    out = np.empty(n, dtype=h5py.vlen_dtype(np.uint8))
    for i in range(n):
        buf = io.BytesIO()
        Image.fromarray(rng.integers(0, 256, (SIZE, SIZE, 3), dtype=np.uint8)).save(buf, format="JPEG")
        out[i] = np.frombuffer(buf.getvalue(), dtype=np.uint8)
    return out


@pytest.fixture(scope="module")
def root(tmp_path_factory):
    root = tmp_path_factory.mktemp("data")
    demos = root / "success_only/libero_goal_regen"
    demos.mkdir(parents=True)
    rng = np.random.default_rng(0)
    with h5py.File(demos / f"KITCHEN_SCENE3_{CMD.replace(' ', '_')}_demo.hdf5", "w") as f:
        for k, n in ((10, 5), (2, 20)):  # loaded in numeric order: demo_2, then demo_10
            g = f.create_group(f"data/demo_{k}")
            g["actions"] = rng.normal(size=(n, 7))
            g["robot_states"] = rng.normal(size=(n, 9))
            g["obs/agentview_rgb_jpeg"] = _jpegs(n, 10 + k)
            g["obs/eye_in_hand_rgb_jpeg"] = _jpegs(n, 20 + k)
    stats = {f"{k}_{s}": (rng.normal(size=d) + (2 if s == "max" else -2)).tolist()
             for k, d in (("actions", 7), ("proprio", 9)) for s in ("min", "max")}  # fmt: skip
    (root / "success_only/dataset_statistics.json").write_text(json.dumps(stats))
    with open(root / "success_only/t5_embeddings.pkl", "wb") as f:
        pickle.dump({CMD: torch.randn(1, 512, 1024).bfloat16(), "other": torch.zeros(1, 512, 1024).bfloat16()}, f)
    (root / "all_episodes").mkdir()
    for k, (n, success) in enumerate(((12, True), (7, False), (9, False))):
        with h5py.File(root / f"all_episodes/ep={k}--success={success}.hdf5", "w") as f:
            f["actions"], f["proprio"] = rng.normal(size=(n, 7)), rng.normal(size=(n, 9))
            f["primary_images_jpeg"], f["wrist_images_jpeg"] = _jpegs(n, 30 + k), _jpegs(n, 40 + k)
            f.attrs["success"], f.attrs["task_description"] = success, CMD
    return root


def test_command_from_filename():
    from pathlib import Path

    assert command_from_filename(Path("LIVING_ROOM_SCENE2_put_both_the_soup_in_the_basket_demo.hdf5")) == (
        "put both the soup in the basket"
    )
    assert command_from_filename(Path("pick_up_the_bowl_demo.hdf5")) == "pick up the bowl"


def test_returns_and_epoch_structure():
    r = monte_carlo_returns(3, 1.0, 0.5)
    assert r.dtype == np.float32 and r.tolist() == [2 * 0.25 - 1, 2 * 0.5 - 1, 1.0]
    assert monte_carlo_returns(3, 0.0, 0.5).tolist() == [-1.0] * 3
    # more rollout than demo steps: demos scaled up; successes scaled to match failures
    assert epoch_structure(25, 12, 16, 0.5, 0.5) == (32, 16, 16)
    # more demo steps: rollouts rescaled to the demos' count, half successful
    assert epoch_structure(100, 12, 16, 0.5, 0.5) == (100, 50, 50)


def test_structure(root):
    d = CosmosLiberoDataset(root, image_size=SIZE)
    assert [len(p) for p in d.parts.values()] == [25, 12, 16] and d.counts == (32, 16, 16) and len(d) == 64
    assert d.locate(0) == ("demo", 0, 0) and d.locate(24) == ("demo", 1, 4) and d.locate(25) == ("demo", 0, 0)
    # rollouts in os.walk order (the reference's get_hdf5_files): the file system decides which episode comes first
    (success,) = {e for e, _ in d.parts["success"]}
    assert d.locate(32) == ("success", success, 0) and d.locate(32 + 12) == ("success", success, 0)
    first, second = d.parts["failure"][0][0], d.parts["failure"][-1][0]
    n1 = len(d.episodes[first][3])
    assert {n1, len(d.episodes[second][3])} == {7, 9} and d.parts["failure"][n1] == (second, 0)
    assert d.locate(48) == ("failure", first, 0) and d.locate(63) == ("failure", second, 15 - n1)


def test_demo_sample(root):
    d = CosmosLiberoDataset(root, image_size=SIZE)
    path, group, command, actions, proprio, returns = d.episodes[0]
    assert group == "data/demo_2" and d.episodes[1][1] == "data/demo_10" and command == CMD
    with h5py.File(path) as f:
        raw = np.asarray(f["data/demo_2/actions"], dtype=np.float32)
    s = json.loads((root / "success_only/dataset_statistics.json").read_text())
    lo, hi = np.array(s["actions_min"]), np.array(s["actions_max"])
    np.testing.assert_array_equal(actions, 2 * ((raw - lo) / (hi - lo)) - 1)
    t = 10  # 10 + 16 > 19: the future frame is the last one, the chunk padded with the last action
    x = d[t]
    want = np.concatenate([actions[t:], np.repeat(actions[-1:], 6, axis=0)])
    assert x["actions"].dtype == torch.bfloat16 and torch.equal(x["actions"], torch.from_numpy(want).bfloat16())
    assert torch.equal(x["proprio"], torch.from_numpy(proprio[t]).bfloat16())
    assert torch.equal(x["future_proprio"], torch.from_numpy(proprio[19]).bfloat16())
    assert x["value"] == torch.tensor(returns[19]).bfloat16() == 1.0
    assert (x["world_model"], x["value_sample"]) == (0, 0)
    assert torch.equal(x["text_embeddings"], d.text[CMD]) and x["text_embeddings"].shape == (512, 1024)
    v = x["video"]
    assert v.dtype == torch.uint8 and v.shape == (3, 33, SIZE, SIZE)
    for blank in (0, *range(1, 5), *range(13, 21), *range(29, 33)):  # blank, proprio, action, future proprio, value
        assert not v[:, blank].any()
    for start in (5, 9, 21, 25):  # wrist, primary, future wrist, future primary: 4 identical copies, not blank
        assert v[:, start].any() and all(torch.equal(v[:, start], v[:, start + k]) for k in range(4))


def test_rollout_masks_and_determinism(root):
    d = CosmosLiberoDataset(root, image_size=SIZE)
    kinds = []
    for seed in range(40):
        random.seed(seed)
        torch.manual_seed(seed)
        x = d[50]
        assert x["world_model"] + x["value_sample"] == 1 and x["value"] == -1.0  # a failed rollout
        kinds.append(int(x["value_sample"]))
    assert 0 < sum(kinds) < 40
    random.seed(3)
    torch.manual_seed(3)
    a = d[40]
    random.seed(3)
    torch.manual_seed(3)
    b = d[40]
    assert all(torch.equal(a[k], b[k]) for k in a)


def test_resizes_to_image_size(root):
    x = CosmosLiberoDataset(root, image_size=24)[3]
    assert x["video"].shape == (3, 33, 24, 24)
