"""Tests for `actionkit.data.requirements.DataRequirements` (plan §4.2)."""

import pytest

from actionkit.data.requirements import DataRequirements


def test_basic_fields_and_action_offsets():
    req = DataRequirements(fps=10.0, obs_offsets=(-1, 0), action_horizon=16, action_offset=-1)
    assert req.action_offsets() == tuple(range(-1, 15))
    assert req.future_offsets == ()
    assert req.needs_language is False


def test_window_bounds():
    req = DataRequirements(fps=None, obs_offsets=(-2, 0), future_offsets=(4, 8), action_horizon=10, action_offset=-1)
    assert req.max_lookback == 2  # min(-2, -1)
    assert req.max_lookahead == 8  # max(8, -1 + 10 - 1)
    req2 = DataRequirements(fps=None, obs_offsets=(0,), action_horizon=50)
    assert req2.max_lookback == 0
    assert req2.max_lookahead == 49


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"obs_offsets": ()}, "obs_offsets"),
        ({"obs_offsets": (0, -1)}, "obs_offsets"),  # not increasing
        ({"obs_offsets": (0, 0)}, "obs_offsets"),  # duplicate
        ({"obs_offsets": (0, 1)}, "obs_offsets"),  # observations cannot come from the future
        ({"obs_offsets": (0,), "future_offsets": (0,)}, "future_offsets"),
        ({"obs_offsets": (0,), "future_offsets": (8, 4)}, "future_offsets"),
        ({"obs_offsets": (0,), "action_horizon": 0}, "action_horizon"),
    ],
)
def test_invalid_values_raise(kwargs, match):
    kwargs.setdefault("fps", None)
    with pytest.raises(ValueError, match=match):
        DataRequirements(**kwargs)
