"""`DataRequirements`: what a model needs from the data layer (plan §4.2)."""

from __future__ import annotations

import dataclasses
import itertools


@dataclasses.dataclass(frozen=True, kw_only=True)
class DataRequirements:
    """Frame windows as integer offsets from the current frame t=0, at `fps` (None: the dataset's rate).

    Integer offsets instead of float timestamps avoid timestamp drift (lerobot #5187).
    """

    fps: float | None
    obs_offsets: tuple[int, ...]  # e.g. (-1, 0); all <= 0
    future_offsets: tuple[int, ...] = ()  # future frames as prediction targets; all > 0
    action_horizon: int = 1
    action_offset: int = 0  # first action relative to t=0 (Diffusion Policy: -(n_obs - 1))
    camera_roles: tuple[str, ...] | None = None  # cameras the model may use; None: any
    needs_language: bool = False
    allow_no_action: bool = False  # whether has_action=False samples (human video) are usable

    def __post_init__(self) -> None:
        for name in ("obs_offsets", "future_offsets"):
            offsets = getattr(self, name)
            if any(b <= a for a, b in itertools.pairwise(offsets)):
                raise ValueError(f"{name} must be strictly increasing, got {offsets}")
        if not self.obs_offsets or self.obs_offsets[-1] > 0:
            raise ValueError(f"obs_offsets must be non-empty and <= 0, got {self.obs_offsets}")
        if self.future_offsets and self.future_offsets[0] <= 0:
            raise ValueError(f"future_offsets must be > 0, got {self.future_offsets}")
        if self.action_horizon < 1:
            raise ValueError(f"action_horizon must be >= 1, got {self.action_horizon}")

    def action_offsets(self) -> tuple[int, ...]:
        return tuple(range(self.action_offset, self.action_offset + self.action_horizon))

    @property
    def max_lookback(self) -> int:
        """How many frames before t=0 the window reaches."""
        return max(0, -self.obs_offsets[0], -self.action_offset)

    @property
    def max_lookahead(self) -> int:
        """How many frames after t=0 the window reaches."""
        return max(0, *self.future_offsets, self.action_offset + self.action_horizon - 1)
