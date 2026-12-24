"""Tests for `openram.data.schema`: the canonical sample contract between left adapters and processors (§4.1)."""

import dataclasses
from typing import Any

import pytest
import torch

from openram.data.requirements import DataRequirements
from openram.data.schema import strip_targets, validate_sample

REQ = DataRequirements(
    fps=10.0,
    obs_offsets=(-1, 0),
    future_offsets=(4, 8),
    action_horizon=3,
    camera_roles=("front", "wrist"),
    needs_language=True,
)


def _sample() -> dict:
    return {
        "observation.images.front": torch.zeros(2, 8, 8, 3, dtype=torch.uint8),
        "observation.images.wrist": torch.zeros(2, 6, 6, 3, dtype=torch.uint8),
        "observation.state": torch.zeros(2, 4),
        "observation.state_dim_mask": torch.ones(4, dtype=torch.bool),
        "observation.is_pad": torch.tensor([True, False]),  # first frame of an episode: history is padding
        "future.images.front": torch.zeros(2, 8, 8, 3, dtype=torch.uint8),
        "future.images.wrist": torch.zeros(2, 6, 6, 3, dtype=torch.uint8),
        "future.is_pad": torch.zeros(2, dtype=torch.bool),
        "action": torch.zeros(3, 2),
        "action.is_pad": torch.zeros(3, dtype=torch.bool),
        "action.dim_mask": torch.ones(2, dtype=torch.bool),
        "has_action": True,
        "task": "open the drawer",
        "embodiment": "franka",
        "meta.episode_index": 3,
    }


def _check(sample, mode: Any = "train", req=REQ):
    validate_sample(sample, requirements=req, state_dim=4, action_dim=2, mode=mode)


def test_valid_samples_pass():
    _check(_sample())
    _check(strip_targets(_sample()), mode="infer")


def test_strip_targets_keeps_embodiment_masks():
    stripped = strip_targets(_sample())
    assert "action.dim_mask" in stripped and "observation.is_pad" in stripped
    for key in ("action", "action.is_pad", "has_action", "future.images.front", "future.is_pad"):
        assert key not in stripped


@pytest.mark.parametrize(
    "key",
    [
        "observation.state",
        "observation.state_dim_mask",
        "observation.is_pad",
        "action",
        "action.is_pad",
        "action.dim_mask",
        "has_action",
        "embodiment",
        "future.is_pad",
        "task",
    ],
)
def test_required_keys(key):
    s = _sample()
    del s[key]
    with pytest.raises(ValueError, match=key.replace(".", r"\.")):
        _check(s)


def test_missing_camera_means_camera_absent():
    # A mixture where some embodiments lack a camera: the processor masks the missing view.
    s = _sample()
    del s["observation.images.wrist"], s["future.images.wrist"]
    _check(s)


def test_cameras_outside_requirements_rejected():
    s = _sample()
    s["observation.images.side"] = torch.zeros(2, 8, 8, 3, dtype=torch.uint8)
    with pytest.raises(ValueError, match="side"):
        _check(s)


def test_any_camera_allowed_when_roles_unspecified():
    s = _sample()
    s["observation.images.side"] = torch.zeros(2, 8, 8, 3, dtype=torch.uint8)
    _check(s, req=dataclasses.replace(REQ, camera_roles=None))


@pytest.mark.parametrize("key", ["action", "action.is_pad", "has_action", "future.images.front", "future.is_pad"])
def test_targets_must_be_absent_in_infer_mode(key):
    s = strip_targets(_sample())
    s[key] = _sample()[key]
    with pytest.raises(ValueError, match="infer"):
        _check(s, mode="infer")


def test_unknown_keys_rejected():
    s = _sample()
    s["observation.stat"] = torch.zeros(2, 4)  # typo
    with pytest.raises(ValueError, match=r"observation\.stat\b"):
        _check(s)


def test_future_keys_rejected_when_not_requested():
    s = _sample()
    with pytest.raises(ValueError, match="future"):
        _check(s, req=dataclasses.replace(REQ, future_offsets=()))


@pytest.mark.parametrize(
    ("key", "bad"),
    [
        ("observation.images.front", torch.zeros(2, 8, 8, 3)),  # float instead of uint8
        ("observation.images.front", torch.zeros(3, 8, 8, 3, dtype=torch.uint8)),  # wrong T_obs
        ("observation.images.front", torch.zeros(2, 3, 8, 8, dtype=torch.uint8)),  # CHW instead of HWC
        ("observation.state", torch.zeros(2, 5)),  # wrong D_state
        ("observation.state", torch.zeros(2, 4, dtype=torch.float16)),  # float32 or float64 only
        ("observation.state_dim_mask", torch.ones(4)),  # not bool
        ("observation.is_pad", torch.zeros(3, dtype=torch.bool)),
        ("action", torch.zeros(4, 2)),  # wrong horizon
        ("action", torch.zeros(3, 3)),  # wrong D_action
        ("action.is_pad", torch.zeros(3)),
        ("action.dim_mask", torch.ones(3, dtype=torch.bool)),
        ("future.images.front", torch.zeros(3, 8, 8, 3, dtype=torch.uint8)),  # wrong T_fut
        ("future.is_pad", torch.zeros(2)),
        ("has_action", torch.tensor(True)),  # must be a python bool
        ("task", 3),
    ],
)
def test_wrong_types_and_shapes(key, bad):
    s = _sample()
    s[key] = bad
    with pytest.raises(ValueError, match=key.replace(".", r"\.")):
        _check(s)


def test_non_finite_values_rejected_even_when_padded():
    # Padding must be finite, so processors may mask with multiplication (NaN * 0 = NaN).
    s = _sample()
    s["action"] = torch.tensor([[0.0, 0.0], [0.0, 0.0], [float("nan"), 0.0]])
    s["action.is_pad"] = torch.tensor([False, False, True])
    with pytest.raises(ValueError, match="finite"):
        _check(s)


def test_action_sample_needs_a_valid_step_and_dim():
    s = _sample()
    s["action.is_pad"] = torch.ones(3, dtype=torch.bool)
    with pytest.raises(ValueError, match="has_action"):
        _check(s)
    s = _sample()
    s["action.dim_mask"] = torch.zeros(2, dtype=torch.bool)
    with pytest.raises(ValueError, match="has_action"):
        _check(s)


def test_no_action_sample_requires_allow_no_action():
    # Human video: no action dims and every step padded.
    s = _sample()
    s["has_action"] = False
    s["action.dim_mask"] = torch.zeros(2, dtype=torch.bool)
    s["action.is_pad"] = torch.ones(3, dtype=torch.bool)
    with pytest.raises(ValueError, match="allow_no_action"):
        _check(s)
    _check(s, req=dataclasses.replace(REQ, allow_no_action=True))


def test_state_mask_may_be_all_false():
    # Datasets without proprioception.
    s = _sample()
    s["observation.state_dim_mask"] = torch.zeros(4, dtype=torch.bool)
    _check(s)


def test_language_optional_when_not_needed():
    s = _sample()
    del s["task"]
    _check(s, req=dataclasses.replace(REQ, needs_language=False))


def test_float64_state_and_action_are_valid():
    # A simulator's float64 values may be kept (ReconVLA tokenizes CALVIN's float64 robot_obs as its reference does).
    s = _sample()
    s["observation.state"] = s["observation.state"].double()
    s["action"] = s["action"].double()
    _check(s)
