"""LIBERO env adapter: conversions and the episode protocol, with a fake simulator."""

import math

import numpy as np
import pytest
import torch
from PIL import Image

from openram.data.requirements import DataRequirements
from openram.data.schema import validate_sample
from openram.envs import libero


def raw_obs(seed: int = 0, size: int = 8) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    return {
        "agentview_image": rng.integers(0, 256, (size, size, 3), dtype=np.uint8),
        "robot0_eye_in_hand_image": rng.integers(0, 256, (size, size, 3), dtype=np.uint8),
        "robot0_eef_pos": np.array([0.1, -0.2, 1.1]),
        "robot0_eef_quat": np.array([0.0, 0.0, math.sin(math.pi / 4), math.cos(math.pi / 4)]),  # xyzw, 90 deg about z
        "robot0_gripper_qpos": np.array([0.04, -0.04]),
    }


def test_quat2axisangle():
    np.testing.assert_allclose(libero.quat2axisangle(np.array([0.0, 0.0, 0.0, 1.0])), np.zeros(3))
    q = np.array([math.sin(0.3), 0.0, 0.0, math.cos(0.3)])  # 0.6 rad about x
    np.testing.assert_allclose(libero.quat2axisangle(q), [0.6, 0.0, 0.0], atol=1e-12)


def test_canonical_obs_rotates_images_and_builds_state():
    obs = raw_obs()
    out = libero.canonical_obs(obs, image_size=(8, 8))
    np.testing.assert_array_equal(out["observation.images.image"][0], obs["agentview_image"][::-1, ::-1])
    np.testing.assert_array_equal(
        out["observation.images.wrist_image"][0], obs["robot0_eye_in_hand_image"][::-1, ::-1]
    )
    np.testing.assert_allclose(
        out["observation.state"][0], [0.1, -0.2, 1.1, 0.0, 0.0, math.pi / 2, 0.04, -0.04], rtol=1e-6
    )
    assert out["observation.state"].dtype == np.float32


def test_canonical_obs_resizes_with_pil_bilinear():
    obs = raw_obs(size=16)
    out = libero.canonical_obs(obs, image_size=(8, 12))  # (H, W)
    flipped = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
    expected = np.asarray(Image.fromarray(flipped).resize((12, 8), resample=Image.Resampling.BILINEAR))
    np.testing.assert_array_equal(out["observation.images.image"][0], expected)


def test_canonical_obs_is_a_valid_inference_sample():
    out = libero.canonical_obs(raw_obs(), image_size=(8, 8))
    sample = {k: torch.from_numpy(v) if isinstance(v, np.ndarray) else v for k, v in out.items()}
    req = DataRequirements(fps=None, obs_offsets=(0,), camera_roles=("image", "wrist_image"), needs_language=True)
    validate_sample(sample | {"task": "open the drawer"}, requirements=req, state_dim=8, action_dim=7, mode="infer")


def test_env_action_converts_and_binarizes_the_gripper():
    action = np.array([[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 1.0], [0] * 6 + [0.0], [0] * 6 + [0.7], [0] * 6 + [0.3]])
    out = libero.env_action(action.astype(np.float32))
    assert out[:, -1].tolist() == [-1.0, 1.0, -1.0, 1.0]  # dataset 1 = open -> env -1 = open
    np.testing.assert_array_equal(out[0, :6], np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6], dtype=np.float32))
    assert action[0, -1] == 1.0  # input untouched


class FakeSim:
    """Stands in for `OffScreenRenderEnv`: done once the summed x action reaches 1."""

    def __init__(self):
        self.calls = []

    def reset(self):
        print("robosuite-style chatter on stdout")  # the worker must keep it off the reply pipe
        self.calls.append("reset")

    def set_init_state(self, state):
        self.calls.append(("init", float(state[0])))
        self.x = 0.0
        return raw_obs()

    def step(self, action):
        assert isinstance(action, list)
        self.calls.append(action)
        self.x += action[0]
        return raw_obs(), 0.0, self.x >= 1.0, {}

    def close(self):
        pass


@pytest.fixture
def env(monkeypatch):
    sim = FakeSim()
    monkeypatch.setattr(
        libero, "make_sim", lambda suite, task_id, seed: (sim, "open the drawer", np.arange(3.0)[:, None])
    )
    return libero.LiberoEnv("libero_goal", 0, seed=42, image_size=(8, 8), max_steps=5, num_steps_wait=2), sim


def test_reset_waits_with_noop_actions(env):
    e, sim = env
    obs = e.reset(trial=2)
    assert sim.calls == ["reset", ("init", 2.0), [0, 0, 0, 0, 0, 0, -1], [0, 0, 0, 0, 0, 0, -1]]
    assert set(obs) >= {"observation.images.image", "observation.state", "embodiment"}
    assert e.task == "open the drawer"


def test_step_stops_on_success(env):
    e, sim = env
    e.reset(trial=0)
    actions = np.zeros((4, 7), np.float32)
    actions[:, 0] = 0.5
    actions[:, -1] = 1.0  # open
    _, success, steps = e.step(actions)
    assert (success, steps) == (True, 2)
    assert sim.calls[4:] == [[0.5, 0, 0, 0, 0, 0, -1.0]] * 2  # after reset, init and 2 waits: 2 of the 4 actions


def test_step_truncates_at_max_steps_across_chunks(env):
    e, sim = env
    e.reset(trial=0)
    actions = np.zeros((3, 7), np.float32)
    assert e.step(actions)[1:] == (False, 3)
    assert e.step(actions)[1:] == (False, 5)
    assert len(sim.calls) == 4 + 5  # max_steps=5 policy steps in total


def test_success_on_the_last_allowed_step_counts(env):
    e, _ = env
    e.reset(trial=0)
    actions = np.zeros((5, 7), np.float32)
    actions[:, 0] = 0.2  # FakeSim succeeds at x >= 1: on step 5 = max_steps
    assert e.step(actions)[1:] == (True, 5)


def test_raw_actions_are_sent_unchanged(monkeypatch):
    """openpi's protocol: the policy's float64 env actions (continuous gripper) go to the simulator as they are."""
    sim = FakeSim()
    monkeypatch.setattr(libero, "make_sim", lambda suite, task_id, seed: (sim, "t", np.zeros((1, 1))))
    e = libero.LiberoEnv("libero_goal", 0, seed=7, image_size=(8, 8), max_steps=5, num_steps_wait=0, raw_actions=True)
    e.reset(trial=0)
    actions = [[0.3, 0.1, 0.2, 0.0, 0.0, 0.0, -0.3], [0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.9999]]
    assert e.step(actions)[1:] == (False, 2)
    assert sim.calls[2:] == actions


def test_lerobot_protocol(monkeypatch):
    """LeRobot v0.4.0's LiberoEnv: one reset on construction, then per episode seed + trial, init state 0 *before* the
    reset (so unused), float32 actions, success also from check_success(), and an unseeded reset on success."""

    class LeRobotSim(FakeSim):
        def seed(self, seed):
            self.calls.append(("seed", seed))

        def reset(self):
            super().reset()
            self.x = 0.0
            return raw_obs()

        def step(self, action):  # the no-op waits are lists (as LeRobot's), the policy's actions float32 arrays
            if not isinstance(action, list):
                assert isinstance(action, np.ndarray) and action.dtype == np.float32
                action = action.tolist()
            return super().step(action)

        def check_success(self):
            return self.x >= 0.5

    sim = LeRobotSim()
    monkeypatch.setattr(libero, "make_sim", lambda suite, task_id, seed: (sim, "t", np.arange(3.0)[:, None]))
    e = libero.LiberoEnv("libero_goal", 0, seed=1000, image_size=(8, 8), max_steps=5, num_steps_wait=1,
                         raw_actions=True, lerobot=True)  # fmt: skip
    assert sim.calls == ["reset"]
    e.reset(trial=2)
    assert sim.calls == ["reset", ("seed", 1002), ("init", 0.0), "reset", [0, 0, 0, 0, 0, 0, -1]]
    sim.calls.clear()
    assert e.step([[0.25] + [0.0] * 6] * 3)[1:] == (True, 2)
    assert sim.calls[2:] == [("seed", None), ("init", 0.0), "reset", [0, 0, 0, 0, 0, 0, -1]]


def test_lingbot_protocol(monkeypatch):
    """LingBot-VA's client: renders at the model's size, waits with [0] * 7, float32 actions, every step's frames
    flipped vertically only, and no stop at max_steps within a call (its client checks between chunks)."""

    class LingBotSim(FakeSim):
        def step(self, action):
            if not isinstance(action, list):
                assert isinstance(action, np.ndarray) and action.dtype == np.float32
                action = action.tolist()
            return super().step(action)

    sim, sizes = LingBotSim(), []

    def make_sim(suite, task_id, seed, resolution):
        sizes.append(resolution)
        return sim, "t", np.zeros((1, 1))

    monkeypatch.setattr(libero, "make_sim", make_sim)
    e = libero.LiberoEnv("libero_10", 0, seed=0, image_size=(8, 8), max_steps=2, num_steps_wait=1, raw_actions=True,
                         lingbot=True)  # fmt: skip
    assert sizes == [8]
    obs = e.reset(trial=0)
    assert sim.calls[2] == [0.0] * 7 and obs["observation.images.agentview_rgb"].shape == (1, 8, 8, 3)
    obs, success, steps = e.step([[0.1] + [0.0] * 6] * 3)
    assert (success, steps) == (False, 3)
    np.testing.assert_array_equal(
        obs["observation.images.eye_in_hand_rgb"][2], raw_obs()["robot0_eye_in_hand_image"][::-1]
    )
    assert obs["observation.images.agentview_rgb"].shape == (3, 8, 8, 3)
