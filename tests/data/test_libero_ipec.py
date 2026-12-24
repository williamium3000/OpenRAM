"""StarVLA's LIBERO mixture: the draws equal the reference's (`LeRobotMixtureDataset.sample_step` at f18fbc2 over the four
IPEC suites, recorded on the server; the frame-level check on the real data: scripts/parity/starvla_data.py)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from openram.data import libero_ipec
from openram.data.libero_ipec import LiberoIpecMixture, draw, moving_frames, safe_hash, to_canonical
from openram.data.requirements import DataRequirements
from openram.data.schema import validate_sample

LENGTHS = (66984, 52042, 52970, 101469)  # object, goal, spatial, 10


def test_safe_hash_is_the_reference():
    assert safe_hash((0, 0, 42)) == 221704541054548913687401008236741131565


@pytest.mark.parametrize(
    ("epoch", "index", "want"),
    [(0, 0, (0, 7419)), (0, 1, (0, 38213)), (0, 2, (0, 12811)), (1, 0, (2, 43722)), (3, 12345, (3, 61075)),
     (24, 405875, (1, 27028))],
)  # fmt: skip
def test_draws_are_the_reference(epoch, index, want):
    assert draw(epoch, index, LENGTHS) == want


def test_items_are_canonical():
    req = DataRequirements(fps=None, obs_offsets=(0,), action_horizon=8, camera_roles=("image", "wrist_image"),
                           needs_language=True)  # fmt: skip
    pad = torch.arange(8) >= 6
    item = {
        "observation.images.image": torch.zeros(1, 256, 256, 3, dtype=torch.uint8),
        "observation.images.wrist_image": torch.ones(1, 256, 256, 3, dtype=torch.uint8),
        "observation.state": torch.zeros(1, 8), "observation.state.is_pad": torch.zeros(1, dtype=torch.bool),
        "action": torch.rand(8, 7), "action.is_pad": pad, "task": "put the bowl on the plate",
        "episode_index": torch.tensor(3), "frame_index": torch.tensor(10),
    }  # fmt: skip
    sample = to_canonical(item, req)
    validate_sample(sample, requirements=req, state_dim=8, action_dim=7, mode="train")
    assert torch.equal(sample["observation.images.wrist_image"], item["observation.images.wrist_image"])
    assert sample["action.is_pad"] is pad and sample["task"] == "put the bowl on the plate"


def test_unreadable_frames_are_redrawn(monkeypatch):
    """A draw on a frame the reference's reader cannot decode raises there and is replaced by another item of the same
    epoch (`random.randint(0, len - 1)`); here from a generator seeded by the index."""

    class Suite:
        def __init__(self, n: int, s: int):
            self.n, self.s = n, s

        def __len__(self) -> int:
            return self.n

        def __getitem__(self, i: int) -> dict:
            return {"suite": self.s, "frame": i}

    mix = LiberoIpecMixture.__new__(LiberoIpecMixture)
    mix.__dict__.update(suites=[Suite(5, 0), Suite(3, 1)], steps=[np.arange(5), np.arange(3)], lengths=[5, 3], n=10,
                        unreadable=[set(), set()], cams=[], req=None)  # fmt: skip
    monkeypatch.setattr(libero_ipec, "to_canonical", lambda item, req: item)
    clean = [mix[i] for i in range(30)]
    bad = clean[7]
    mix.unreadable[bad["suite"]].add(bad["frame"])
    again = [mix[i] for i in range(30)]
    assert [a for a, c in zip(again, clean, strict=True) if a != c] == [again[i] for i in range(30) if clean[i] == bad]
    assert bad not in again and again[7] == mix[7]


def test_pause_frames_are_deleted_as_the_reference():
    """starVLA 2318d9d's `delete_pause_frame`: a frame stays if a translation exceeds 5e-4 (compared in float64: its
    `.tolist()` floats) or the gripper differs from the episode's previous frame."""
    a = torch.zeros(7, 7)
    a[1, 0] = 5e-4  # float32(5e-4) = 5.0000002e-4 > 5e-4: kept (in float32 it would not be)
    a[2, 1] = -1e-3  # kept
    a[3:, 6] = 1.0  # gripper closes at 3: kept; 4 unchanged: dropped
    a[5:, 6] = 0.0  # episode 2 starts at 5: its first frame is compared with itself (dropped), 6 unchanged (dropped)
    assert moving_frames(a, [0, 5]).tolist() == [1, 2, 3]


def test_draws_index_the_kept_frames_and_images_are_keyframes(monkeypatch):
    """With `delete_pause_frames` the draws pick among the kept frames; with `keyframe_images` the cameras come from
    the episode's frame 2 * (t // 2) (2318d9d's single-timestamp reads return the keyframe at or before t)."""

    class Suite:
        def __init__(self, start: int):
            self.start = start

        def __getitem__(self, i: int) -> dict:
            return {"frame": i, "frame_index": i - self.start, "cam": f"image of {i}"}

    mix = LiberoIpecMixture.__new__(LiberoIpecMixture)
    steps, starts = [np.array([3, 4, 8]), np.array([1, 6])], [1, 0]
    mix.__dict__.update(suites=[Suite(1), Suite(0)], images=[Suite(1), Suite(0)], steps=steps, lengths=[3, 2], n=6,
                        unreadable=[set(), set()], cams=["cam"], req=None)  # fmt: skip
    monkeypatch.setattr(libero_ipec, "to_canonical", lambda item, req: item)
    for i in range(12):
        suite, j = draw(*divmod(i, 6), [3, 2])
        frame = int(steps[suite][j])
        start = starts[suite]
        key = start + 2 * ((frame - start) // 2)
        assert mix[i] == {"frame": frame, "frame_index": frame - start, "cam": f"image of {key}"}


def test_gr00t_suite_keeps_only_full_chunks(monkeypatch):
    """Isaac-GR00T's `get_effective_episode_length`: an episode of length L gives its first L - horizon + 1 frames."""

    class Data:
        def __init__(self, root, indices):
            self.ep_from, self.ep_to = torch.tensor([0, 20, 23]), torch.tensor([20, 23, 40])  # lengths 20, 3, 17

    monkeypatch.setattr(libero_ipec, "LeRobotDataset", Data)
    req = DataRequirements(fps=None, obs_offsets=(0,), action_horizon=16, camera_roles=("image",), needs_language=True)
    suite = libero_ipec.LiberoIpecSuite("x", req)
    assert suite.frames.tolist() == [0, 1, 2, 3, 4, 23, 24]
