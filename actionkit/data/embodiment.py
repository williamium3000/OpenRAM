"""Named slots and embodiment specs (plan §4.3).

An embodiment declares its action and state vectors as ordered named slots. Dataset and env adapters
map their native formats onto slots, so models never see native formats.

Embodiments trained together use the `unified_layout` of their slots: slots with the same name share
columns. That is only correct if they mean the same thing, so a slot carries a free-form `convention`
(rotation format, gripper polarity, absolute vs delta: e.g. "quat_xyzw", "axis_angle_delta",
"open_high") and same-name slots must be identical. This catches e.g. quat_xyzw vs quat_wxyz (X-VLA #93).
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping, Sequence
from functools import cached_property
from typing import Any, Literal, Self

import torch

from actionkit.configuration_utils import dataclass_from_dict, to_jsonable


@dataclasses.dataclass(frozen=True)
class Slot:
    name: str
    dim: int
    convention: str = ""


@dataclasses.dataclass(frozen=True)
class SlotLayout:
    slots: tuple[Slot, ...]

    def __post_init__(self) -> None:
        names = [s.name for s in self.slots]
        if len(set(names)) != len(names):
            raise ValueError(f"duplicate slot names in {names}")

    @cached_property
    def _slices(self) -> dict[str, slice]:
        out, start = {}, 0
        for s in self.slots:
            out[s.name] = slice(start, start + s.dim)
            start += s.dim
        return out

    @property
    def dim(self) -> int:
        return sum(s.dim for s in self.slots)

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(s.name for s in self.slots)

    def pack(self, values: Mapping[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        """Named values [..., slot.dim] -> (float32 [..., dim], bool mask [dim]). Absent slots are zero and masked."""
        leading = {tuple(v.shape[:-1]) for v in values.values()}
        if len(leading) != 1:
            raise ValueError(f"slot values have different leading shapes {leading}")
        first = next(iter(values.values()))
        vec = torch.zeros((*leading.pop(), self.dim), device=first.device)
        mask = torch.zeros(self.dim, dtype=torch.bool)
        for name, v in values.items():
            if name not in self._slices:
                raise KeyError(f"slot {name!r} not in layout {self.names}")
            sl = self._slices[name]
            if v.shape[-1] != sl.stop - sl.start:
                raise ValueError(f"slot {name!r} has dim {sl.stop - sl.start}, got shape {tuple(v.shape)}")
            vec[..., sl] = v
            mask[sl] = True
        return vec, mask

    def unpack(self, vec: torch.Tensor) -> dict[str, torch.Tensor]:
        return {name: vec[..., sl] for name, sl in self._slices.items()}


@dataclasses.dataclass(frozen=True, kw_only=True)
class EmbodimentSpec:
    name: str
    control_hz: float
    action_slots: tuple[Slot, ...]
    state_slots: tuple[Slot, ...]
    cameras: tuple[str, ...]  # canonical camera roles in a fixed order

    @cached_property
    def action_layout(self) -> SlotLayout:
        return SlotLayout(self.action_slots)

    @cached_property
    def state_layout(self) -> SlotLayout:
        return SlotLayout(self.state_slots)

    def to_dict(self) -> dict[str, Any]:
        return to_jsonable(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Self:
        return dataclass_from_dict(cls, data)


def unified_layout(specs: Sequence[EmbodimentSpec], kind: Literal["action", "state"]) -> SlotLayout:
    """Ordered union of the slots of `specs`; same-name slots must be identical."""
    slots: dict[str, Slot] = {}
    for spec in specs:
        for s in getattr(spec, f"{kind}_slots"):
            if slots.setdefault(s.name, s) != s:
                raise ValueError(
                    f"{kind} slot {s.name!r} differs across embodiments: {slots[s.name]} vs {s} ({spec.name})"
                )
    return SlotLayout(tuple(slots.values()))
