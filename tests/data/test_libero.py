"""LIBERO LeRobot item -> canonical sample."""

import torch

from actionkit.data import libero
from actionkit.data.requirements import DataRequirements
from actionkit.data.schema import validate_sample

REQ = DataRequirements(fps=None, obs_offsets=(0,), future_offsets=(2, 4), action_horizon=4, needs_language=True)


def test_delta_indices():
    assert libero.delta_indices(REQ) == {
        "observation.images.image": [0, 2, 4],
        "observation.images.wrist_image": [0, 2, 4],
        "observation.state": [0],
        "action": [0, 1, 2, 3],
    }


def test_to_canonical_splits_observation_and_future_frames():
    frames = torch.arange(3, dtype=torch.uint8)[:, None, None, None].expand(3, 4, 4, 3)
    item = {
        "observation.images.image": frames,
        "observation.images.image.is_pad": torch.tensor([False, False, True]),
        "observation.images.wrist_image": frames,
        "observation.images.wrist_image.is_pad": torch.tensor([False, False, True]),
        "observation.state": torch.zeros(1, 8),
        "observation.state.is_pad": torch.tensor([False]),
        "action": torch.zeros(4, 7),
        "action.is_pad": torch.tensor([False, False, True, True]),
        "task": "open the drawer",
        "episode_index": 3,
        "frame_index": 7,
    }
    s = libero.to_canonical(item, REQ)
    validate_sample(s, requirements=REQ, state_dim=8, action_dim=7, mode="train")
    assert s["observation.images.image"].unique().tolist() == [0]
    assert s["future.images.wrist_image"][:, 0, 0, 0].tolist() == [1, 2]
    assert s["future.is_pad"].tolist() == [False, True]
    assert (s["meta.episode_index"], s["meta.frame_index"]) == (3, 7)
