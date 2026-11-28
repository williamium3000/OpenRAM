"""StarVLA's LIBERO mixture: the draws equal the reference's (`LeRobotMixtureDataset.sample_step` at f18fbc2 over the four
IPEC suites, recorded on the server; the frame-level check on the real data: scripts/parity/starvla_data.py)."""

from __future__ import annotations

import pytest
import torch

from openram.data import libero_ipec
from openram.data.libero_ipec import LiberoIpecMixture, draw, safe_hash, to_canonical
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
    mix.__dict__.update(suites=[Suite(5, 0), Suite(3, 1)], lengths=[5, 3], n=10, unreadable=[set(), set()], req=None)
    monkeypatch.setattr(libero_ipec, "to_canonical", lambda item, req: item)
    clean = [mix[i] for i in range(30)]
    bad = clean[7]
    mix.unreadable[bad["suite"]].add(bad["frame"])
    again = [mix[i] for i in range(30)]
    assert [a for a, c in zip(again, clean, strict=True) if a != c] == [again[i] for i in range(30) if clean[i] == bad]
    assert bad not in again and again[7] == mix[7]
