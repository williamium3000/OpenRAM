"""The canonical sample: the contract between left adapters (datasets, envs) and processors (plan §4.1).

A flat dict in physical units; state / action are named-slot vectors packed in a `SlotLayout`::

    observation.images.<role>   uint8   [T_obs, H, W, 3]   a missing role means the camera is absent
    observation.state           float   [T_obs, D_state]   float32, or float64 to keep a simulator's precision
    observation.state_dim_mask  bool    [D_state]
    observation.is_pad          bool    [T_obs]            history before the episode start
    action.dim_mask             bool    [D_action]         describes the embodiment, so also at inference
    embodiment                  str
    task                        str                        required iff requirements.needs_language
    meta.* / condition.*                                   optional provenance / conditioning
  training targets (never at inference):
    action                      float   [H, D_action]      float32 or float64, as observation.state
    action.is_pad               bool    [H]
    has_action                  bool                       False for human video
    future.images.<role>        uint8   [T_fut, H, W, 3]   iff requirements.future_offsets
    future.is_pad               bool    [T_fut]            iff requirements.future_offsets
    reward / done / success / sample_weight                optional (RL)

Masks are mandatory (P3). Float values must be finite even where padded, so processors may mask by
multiplication. Unknown keys are errors, so typos fail loudly (P1).
"""

from __future__ import annotations

from typing import Any, Literal

import torch

from openram.data.requirements import DataRequirements

_TARGETS = {"action", "action.is_pad", "has_action", "future.is_pad", "reward", "done", "success", "sample_weight"}
_KEYS = {
    "observation.state",
    "observation.state_dim_mask",
    "observation.is_pad",
    "action.dim_mask",
    "embodiment",
    "task",
}
_PREFIXES = ("observation.images.", "future.images.", "meta.", "condition.")
# float64 lets a policy reproduce a reference that computes on the simulator's float64 values (ReconVLA on CALVIN)
FLOATS = (torch.float32, torch.float64)


def is_target(key: str) -> bool:
    return key in _TARGETS or key.startswith("future.")


def strip_targets(sample: dict[str, Any]) -> dict[str, Any]:
    """What an environment provides at inference."""
    return {k: v for k, v in sample.items() if not is_target(k)}


def _check(
    sample: dict[str, Any], key: str, dtype: torch.dtype | tuple[torch.dtype, ...], shape: tuple[int | None, ...]
) -> torch.Tensor:
    v = sample[key]
    dtypes = dtype if isinstance(dtype, tuple) else (dtype,)
    ok = isinstance(v, torch.Tensor) and v.dtype in dtypes and v.ndim == len(shape)
    if not ok or any(s not in (None, d) for s, d in zip(shape, v.shape, strict=True)):
        got = f"{v.dtype} {list(v.shape)}" if isinstance(v, torch.Tensor) else type(v).__name__
        raise ValueError(f"{key!r}: expected {dtype} {[s or '*' for s in shape]}, got {got}")
    if v.is_floating_point() and not torch.isfinite(v).all():
        raise ValueError(f"{key!r}: contains non-finite values (padded entries must be finite too)")
    return v


def validate_sample(
    sample: dict[str, Any],
    *,
    requirements: DataRequirements,
    state_dim: int,
    action_dim: int,
    mode: Literal["train", "infer"],
) -> None:
    """Raise ValueError naming the offending key unless `sample` is a valid canonical sample."""
    req = requirements
    t_obs, t_fut, horizon = len(req.obs_offsets), len(req.future_offsets), req.action_horizon

    for key in sample:
        if key not in _KEYS and key not in _TARGETS and not key.startswith(_PREFIXES):
            raise ValueError(f"{key!r}: unknown key (see openram.data.schema)")
        if mode == "infer" and is_target(key):
            raise ValueError(f"{key!r}: training target present in infer mode")
        if key.startswith("future.") and not t_fut:
            raise ValueError(f"{key!r}: future keys need requirements.future_offsets")
        role = key.removeprefix("observation.images.").removeprefix("future.images.")
        if role != key and req.camera_roles is not None and role not in req.camera_roles:
            raise ValueError(f"{key!r}: camera not in requirements.camera_roles {req.camera_roles}")

    required = [
        "observation.state",
        "observation.state_dim_mask",
        "observation.is_pad",
        "action.dim_mask",
        "embodiment",
    ]
    required += ["task"] * req.needs_language
    if mode == "train":
        required += ["action", "action.is_pad", "has_action"] + ["future.is_pad"] * bool(t_fut)
    for key in required:
        if key not in sample:
            raise ValueError(f"{key!r}: missing required key")
    for key in ("task", "embodiment"):
        if key in sample and not isinstance(sample[key], str):
            raise ValueError(f"{key!r}: expected str, got {type(sample[key]).__name__}")

    _check(sample, "observation.state", FLOATS, (t_obs, state_dim))
    _check(sample, "observation.state_dim_mask", torch.bool, (state_dim,))
    _check(sample, "observation.is_pad", torch.bool, (t_obs,))
    dim_mask = _check(sample, "action.dim_mask", torch.bool, (action_dim,))
    for key in sample:
        if key.startswith("observation.images."):
            _check(sample, key, torch.uint8, (t_obs, None, None, 3))
        elif key.startswith("future.images."):
            _check(sample, key, torch.uint8, (t_fut, None, None, 3))
    if mode == "infer":
        return

    _check(sample, "action", FLOATS, (horizon, action_dim))
    is_pad = _check(sample, "action.is_pad", torch.bool, (horizon,))
    if t_fut:
        _check(sample, "future.is_pad", torch.bool, (t_fut,))
    if type(sample["has_action"]) is not bool:
        raise ValueError(f"'has_action': expected a python bool, got {type(sample['has_action']).__name__}")
    if sample["has_action"] and (is_pad.all() or not dim_mask.any()):
        raise ValueError("'has_action' is True but no action step or dimension is valid")
    if not sample["has_action"] and not req.allow_no_action:
        raise ValueError("'has_action' is False but requirements.allow_no_action is False")
