"""LIBERO eval runner end to end: real worker processes and pipes, `FakeSim` instead of LIBERO, a scripted policy."""

import json
import sys
import time

import pytest
import torch
from torch import nn

from openram.eval import libero
from openram.outputs import ActionOutput


class ScriptedProcessor:
    """Tasks 0 and 2 move +0.25 in x per step (FakeSim succeeds after 4 steps); task 1 stands still."""

    def __call__(self, samples, mode):
        assert mode == "infer" and all(s["observation.images.image"].shape == (1, 8, 8, 3) for s in samples)
        assert [s["meta.episode"][1] for s in samples] == [int(s["task"][-1]) for s in samples]
        return {"go": torch.tensor([float(s["task"] != "task 1") for s in samples])}

    def postprocess_actions(self, actions, samples):
        return actions


class ScriptedPolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.p = nn.Parameter(torch.zeros(()))
        self.batch_sizes, self.seeds = [], []

    def init_state(self, batch_size):
        return None

    def predict_action(self, inputs, *, state=None, generator):
        self.batch_sizes.append(len(inputs["go"]))
        self.seeds.append(generator.initial_seed())
        actions = torch.zeros(len(inputs["go"]), 32, 7)
        actions[..., 0] = 0.25 * inputs["go"][:, None]
        return ActionOutput(actions=actions, state=None if state is None else state + 1)


class StatefulPolicy(ScriptedPolicy):
    """Counts its calls per episode in the state."""

    def init_state(self, batch_size):
        return 0

    def predict_action(self, inputs, *, state=None, generator):
        self.states = [*getattr(self, "states", []), state]
        return super().predict_action(inputs, state=state, generator=generator)


def test_evaluate(tmp_path, monkeypatch):
    monkeypatch.setattr(libero, "WORKER_MODULE", "tests.eval.fake_libero_worker")
    monkeypatch.setitem(libero.SUITES, "libero_goal", (10, 25))
    policy = ScriptedPolicy()
    tasks = [("libero_goal", 0), ("libero_goal", 1), ("libero_10", 2)]
    categories = {("libero_goal", 0): "Light", ("libero_goal", 1): "Light", ("libero_10", 2): "Camera"}
    result = libero.evaluate(
        policy, ScriptedProcessor(), tasks=tasks, num_trials=2, seed=42, replan_steps=10, image_size=(8, 8),
        num_workers=2, python=sys.executable, run_dir=tmp_path, params={"ckpt": "x.pt"}, categories=categories,
    )  # fmt: skip

    assert [(t["task"], t["successes"], t["episodes"]) for t in result["tasks"]] == [
        ("task 2", 2, 2),  # sorted by (suite, task_id)
        ("task 0", 2, 2),
        ("task 1", 0, 2),
    ]
    assert result["suites"] == {
        "libero_goal": {"successes": 2, "episodes": 4, "success_rate": 0.5},
        "libero_10": {"successes": 2, "episodes": 2, "success_rate": 1.0},
    }
    assert result["average"] == 0.75
    assert result["categories"] == {
        "Light": {"successes": 2, "episodes": 4, "success_rate": 0.5},
        "Camera": {"successes": 2, "episodes": 2, "success_rate": 1.0},
    }
    assert result["category_average"] == 0.75
    assert result["config"]["ckpt"] == "x.pt" and result["config"]["replan_steps"] == 10
    assert json.loads((tmp_path / "results.json").read_text()) == result
    assert json.loads((tmp_path / "config.yaml").read_text()) == result["config"]  # JSON is YAML
    lines = [json.loads(x) for x in (tmp_path / "metrics.jsonl").read_text().splitlines()]
    assert sorted((e["task_id"], e["trial"]) for e in lines) == [(t, i) for t in range(3) for i in range(2)]
    assert sorted((e["task_id"], e["category"], e["steps"]) for e in lines)[::2] == [
        (0, "Light", 4), (1, "Light", 25), (2, "Camera", 4),  # FakeSim succeeds after 4 steps; task 1 runs out
    ]  # fmt: skip
    assert json.loads((tmp_path / "status.json").read_text())["state"] == "done"
    assert set(policy.batch_sizes) == {1} and set(policy.seeds) == {42}  # one observation per call, as the reference
    # one chunk per successful episode; the stuck task runs its 25 policy steps in 3 chunks of up to 10
    assert len(policy.batch_sizes) == 2 * 1 + 2 * 3 + 2 * 1


def test_evaluate_env_and_policy_settings(tmp_path, monkeypatch):
    """Non-default settings (openpi's: 10 no-op steps, its max steps, raw actions sent as plain floats)."""
    monkeypatch.setattr(libero, "WORKER_MODULE", "tests.eval.fake_libero_worker")
    result = libero.evaluate(
        ScriptedPolicy(), ScriptedProcessor(), tasks=[("libero_goal", 1)], num_trials=1, seed=7, replan_steps=5,
        image_size=(8, 8), num_workers=1, python=sys.executable, run_dir=tmp_path, params={}, num_steps_wait=10,
        max_steps={"libero_goal": 12}, raw_actions=True,
    )  # fmt: skip
    assert result["config"]["num_steps_wait"] == 10 and result["config"]["max_steps"] == {"libero_goal": 12}
    lines = [json.loads(x) for x in (tmp_path / "metrics.jsonl").read_text().splitlines()]
    assert [(e["success"], e["steps"]) for e in lines] == [(False, 12)]  # task 1 stands still until max steps


def test_evaluate_policy_state_and_fresh_envs(tmp_path, monkeypatch):
    """A stateful policy starts every episode from `init_state`; `episodes_per_env` re-makes the env (here before every
    episode) without changing the episodes run."""
    monkeypatch.setattr(libero, "WORKER_MODULE", "tests.eval.fake_libero_worker")
    policy = StatefulPolicy()
    result = libero.evaluate(
        policy, ScriptedProcessor(), tasks=[("libero_goal", 0)], num_trials=3, seed=7, replan_steps=1,
        image_size=(8, 8), num_workers=1, python=sys.executable, run_dir=tmp_path, params={}, episodes_per_env=1,
    )  # fmt: skip
    assert result["config"]["episodes_per_env"] == 1
    assert [(t["successes"], t["episodes"]) for t in result["tasks"]] == [(3, 3)]
    assert policy.states == [0, 1, 2, 3] * 3  # 4 one-step calls per episode, the state reset at each episode


class ListStatePolicy(ScriptedPolicy):
    """Per-sample list states (as a batched stateful policy threads them) and a slow call, so replies queue up."""

    def init_state(self, batch_size):
        return [0] * batch_size

    def predict_action(self, inputs, *, state=None, generator):
        time.sleep(0.05)
        assert state is not None  # gathered per sample by the batched runner
        self.states_seen = [*getattr(self, "states_seen", []), list(state)]
        out = super().predict_action(inputs, state=None, generator=generator)
        return ActionOutput(actions=out.actions, state=[s + 1 for s in state])


def test_evaluate_batch_policy(tmp_path, monkeypatch):
    """`batch_policy`: every observation ready when the policy is free joins one batched call — the same episodes and
    results as the serial run, the per-worker states gathered and scattered per sample."""
    monkeypatch.setattr(libero, "WORKER_MODULE", "tests.eval.fake_libero_worker")
    monkeypatch.setitem(libero.SUITES, "libero_goal", (10, 25))
    policy = ListStatePolicy()
    tasks = [("libero_goal", 0), ("libero_goal", 1), ("libero_10", 2)]
    result = libero.evaluate(
        policy, ScriptedProcessor(), tasks=tasks, num_trials=2, seed=42, replan_steps=10, image_size=(8, 8),
        num_workers=3, python=sys.executable, run_dir=tmp_path, params={}, batch_policy=True,
    )  # fmt: skip
    assert result["suites"] == {  # exactly the serial run's
        "libero_goal": {"successes": 2, "episodes": 4, "success_rate": 0.5},
        "libero_10": {"successes": 2, "episodes": 2, "success_rate": 1.0},
    }
    assert result["config"]["batch_policy"] is True
    assert max(policy.batch_sizes) > 1  # while the policy runs, the other workers' observations queue up
    assert sum(policy.batch_sizes) == 2 * 1 + 2 * 3 + 2 * 1  # the serial run's calls, in fewer rounds
    assert set(policy.seeds) == {42}
    # task 1 stands still for 3 chunks: its later calls carry the incremented state back (scatter -> gather works)
    assert {s for batch in policy.states_seen for s in batch} == {0, 1, 2}
    with pytest.raises(ValueError, match="batch_policy"):
        libero.evaluate(
            policy, ScriptedProcessor(), tasks=tasks, num_trials=1, seed=42, replan_steps=10, image_size=(8, 8),
            num_workers=1, python=sys.executable, run_dir=tmp_path, params={}, batch_policy=True,
            noise_per_episode=True,
        )  # fmt: skip


class NoisePolicy(ScriptedPolicy):
    """Records each call's first noise draw."""

    def predict_action(self, inputs, *, state=None, generator):
        self.draws = [*getattr(self, "draws", []), torch.rand((), generator=generator).item()]
        return super().predict_action(inputs, state=state, generator=generator)


@pytest.mark.parametrize("per_episode", [False, True])
def test_evaluate_noise(tmp_path, monkeypatch, per_episode):
    """Default: a fresh generator per call (the WAM references); `noise_per_episode`: one per episode, seeded at its
    start and advancing over its calls (openpi draws fresh noise per call)."""
    monkeypatch.setattr(libero, "WORKER_MODULE", "tests.eval.fake_libero_worker")
    policy = NoisePolicy()
    libero.evaluate(
        policy, ScriptedProcessor(), tasks=[("libero_goal", 0)], num_trials=2, seed=7, replan_steps=1,
        image_size=(8, 8), num_workers=1, python=sys.executable, run_dir=tmp_path, params={},
        noise_per_episode=per_episode,
    )  # fmt: skip
    episode = policy.draws[:4]
    assert policy.draws == episode * 2  # 4 one-step calls per episode, the same in both
    assert len(set(episode)) == (4 if per_episode else 1)


def test_summarize_without_categories():
    episodes = [{"suite": "libero_goal", "task_id": 0, "task": "t", "success": True}]
    assert "categories" not in libero.summarize(episodes)


def test_libero_plus_tasks_sample_as_the_reference():
    """Golden: ImageWAM's run_libero_manager.create_task_file (ratio 0.2, seed 42) on LIBERO-plus @4976dc3."""
    sizes = {"libero_10": 2519, "libero_goal": 2591, "libero_spatial": 2402, "libero_object": 2518}
    classification = {s: [{"id": i + 1, "category": f"c{i % 7}"} for i in range(n)] for s, n in sizes.items()}
    tasks = libero.libero_plus_tasks(classification)
    ids = {s: [i for t, i in tasks if t == s] for s in sizes}
    assert {s: len(v) for s, v in ids.items()} == {
        "libero_10": 504, "libero_goal": 519, "libero_spatial": 481, "libero_object": 504,
    }  # fmt: skip
    assert {s: v[:4] + v[-2:] for s, v in ids.items()} == {
        "libero_10": [9, 11, 13, 15, 2510, 2516],
        "libero_goal": [5, 10, 14, 15, 2584, 2589],
        "libero_spatial": [3, 8, 9, 15, 2393, 2396],
        "libero_object": [1, 2, 4, 6, 2511, 2516],
    }
    assert tasks[("libero_10", 9)] == "c2"
