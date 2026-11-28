"""CALVIN env adapter: conversions and the subtask protocol, with a fake simulator and task oracle."""

import numpy as np
import pytest
import torch

from openram.data.requirements import DataRequirements
from openram.data.schema import validate_sample
from openram.envs import calvin


def raw_obs(x: float = 0.0) -> dict:
    rng = np.random.default_rng(0)
    return {
        "rgb_obs": {
            "rgb_static": rng.integers(0, 256, (200, 200, 3), dtype=np.uint8),
            "rgb_gripper": rng.integers(0, 256, (84, 84, 3), dtype=np.uint8),
        },
        "robot_obs": np.full(15, x, dtype=np.float64) + 0.1,
    }


class FakeSim:
    """Moves `x` by action[0] per step; logs the calls."""

    def __init__(self):
        self.calls, self.x = [], 0.0

    def reset(self, robot_obs, scene_obs):
        self.calls.append(("reset", robot_obs, scene_obs))
        self.x = 0.0

    def get_obs(self):
        self.calls.append("get_obs")
        return raw_obs(self.x)

    def get_info(self):
        self.calls.append("get_info")
        return {"x": self.x}

    def step(self, action):
        self.calls.append(action)
        self.x += action[0]
        return raw_obs(self.x), 0.0, False, {"x": self.x}


class FakeOracle:
    """A subtask succeeds once x moved by at least 1 since its start."""

    def get_task_info_for_set(self, start_info, info, tasks):
        return tasks if info["x"] - start_info["x"] >= 1.0 else set()


@pytest.fixture
def env(monkeypatch):
    sim = FakeSim()
    monkeypatch.setattr(calvin, "make_sim", lambda dataset: (sim, FakeOracle(), {"open_drawer": ["open the drawer"]}))
    return calvin.CalvinEnv("data", max_steps=5), sim


def test_canonical_obs_is_a_valid_inference_sample():
    out = calvin.canonical_obs(raw_obs())
    assert out["observation.state"].dtype == np.float64  # kept: the reference tokenizes the float64 robot_obs
    sample = {k: torch.from_numpy(v) if isinstance(v, np.ndarray) else v for k, v in out.items()}
    req = DataRequirements(fps=None, obs_offsets=(0,), camera_roles=("static", "gripper"), needs_language=True)
    validate_sample(sample | {"task": "open the drawer"}, requirements=req, state_dim=15, action_dim=7, mode="infer")


def test_env_action_binarizes_the_gripper_as_the_client():
    a = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.0])
    b = a.copy()
    b[-1] = 1e-9
    assert calvin.env_action(a)[-1] == -1.0 and calvin.env_action(b)[-1] == 1.0  # > 0: open (CALVIN: 1 open, -1 close)
    assert a[-1] == 0.0 and calvin.env_action(a).dtype == np.float64


def test_start_reads_obs_before_info_and_the_first_annotation(env):
    e, sim = env
    obs, instruction = e.start("open_drawer")
    assert sim.calls == ["get_obs", "get_info"] and instruction == "open the drawer"
    assert obs["observation.images.static"].shape == (1, 200, 200, 3)


def test_step_stops_on_success_and_at_max_steps(env):
    e, _ = env
    e.start("open_drawer")
    actions = np.zeros((5, 7))
    actions[:, 0] = 0.5
    assert e.step(actions)[1:] == (True, 2)  # 2 of the 5 rows executed
    e.start("open_drawer")
    assert e.step(np.zeros((3, 7)))[1:] == (False, 3)
    assert e.step(np.zeros((3, 7)))[1:] == (False, 5)  # cut at max_steps within the chunk
