"""CALVIN split reader on a fake split: sample enumeration and conversions as ReconVLA's data preparation."""

import io

import numpy as np
import pytest
import torch
from PIL import Image

from openram.data.calvin import CalvinDataset
from openram.data.requirements import DataRequirements
from openram.data.schema import validate_sample


@pytest.fixture
def split(tmp_path):
    rng = np.random.default_rng(0)
    for f in range(20):
        np.savez(
            tmp_path / f"episode_{f:07d}.npz",
            rgb_static=rng.integers(0, 256, (200, 200, 3), dtype=np.uint8),
            rgb_gripper=rng.integers(0, 256, (84, 84, 3), dtype=np.uint8),
            robot_obs=rng.normal(size=15).astype(np.float32),
            rel_actions=np.full(7, f, dtype=np.float64),
        )
    (tmp_path / "lang_annotations").mkdir()
    ann = {
        "info": {"indx": [(0, 4), (3, 6), (10, 12)]},
        "language": {
            "ann": ["open it", "close it", "lift it"],
            "task": ["open_drawer", "close_drawer", "unstack_block"],
        },
    }
    for i in range(10, 12):  # windows 10 and 11 to check the folder-name sort ("10_..." < "2_...")
        ann["info"]["indx"].append((14, 15))
        ann["language"]["ann"].append(f"w{i}")
        ann["language"]["task"].append("open_drawer")
    ann["info"]["indx"][3:3] = [(16, 16)] * 7  # windows 3..9
    ann["language"]["ann"][3:3] = [f"w{i}" for i in range(3, 10)]
    ann["language"]["task"][3:3] = ["move_slider_left"] * 7
    np.save(tmp_path / "lang_annotations/auto_lang_ann.npy", ann)
    return tmp_path


def boxes_for(windows, ann_ranges):
    return {
        str(i): {str(f): [10, 20, 50, 60] for f in range(s, e + 1)}
        for i, (s, e) in zip(windows, ann_ranges, strict=True)
    }


def test_order_follows_sorted_folder_names_and_drops_frames_without_boxes(split):
    boxes = boxes_for([0, 1, 10, 11, 3], [(0, 4), (3, 6), (14, 15), (14, 15), (16, 16)])  # window 2 (unstack): none
    ds = CalvinDataset(split, boxes)
    windows = [ds.items[k][0] for k in range(len(ds))]
    assert sorted(set(windows), key=windows.index) == [0, 10, 11, 1, 3]  # "0_" < "10_" < "11_" < "1_" < "3_"
    assert [f for w, f in ds.items if w == 1] == [3, 4, 5, 6]  # frames repeat across overlapping windows


def test_sample_contents(split):
    ds = CalvinDataset(split, boxes_for([1], [(3, 6)]))
    s = ds[2]  # window 1, frame 5: actions of frames 5, 6, then padded with frame 6's
    assert s["meta.frame_index"] == 5 and s["task"] == "close it"
    assert s["action"][:, 0].tolist() == [5, 6, 6, 6, 6] and s["action.is_pad"].tolist() == [
        False,
        False,
        True,
        True,
        True,
    ]
    ep = np.load(split / "episode_0000005.npz")
    # the gaze crop as the reference stores it: cv2.imwrite(".jpg") = JPEG quality 95 (same bytes as Pillow's
    # encoder at quality 95, checked on its crops), decoded again
    buf = io.BytesIO()
    Image.fromarray(ep["rgb_static"][20:60, 10:50]).save(buf, format="JPEG", quality=95)
    assert torch.equal(s["observation.images.gaze"][0], torch.from_numpy(np.array(Image.open(buf).convert("RGB"))))
    assert not torch.equal(s["observation.images.gaze"][0], torch.from_numpy(ep["rgb_static"][20:60, 10:50]))
    # float32 robot_obs goes through text as the reference's JSON: float(str(x)), not an exact cast
    assert s["observation.state"].dtype == torch.float64
    assert s["observation.state"][0, 0].item() == float(str(ep["robot_obs"][0]))
    req = DataRequirements(fps=None, obs_offsets=(0,), action_horizon=5, camera_roles=("static", "gripper", "gaze"),
                           needs_language=True)  # fmt: skip
    validate_sample(s, requirements=req, state_dim=15, action_dim=7, mode="train")
