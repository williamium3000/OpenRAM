"""LIBERO eval runner end to end: real worker processes and pipes, `FakeSim` instead of LIBERO, a scripted policy."""

import json
import sys

import torch
from torch import nn

from actionkit.eval import libero
from actionkit.outputs import ActionOutput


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

    def predict_action(self, inputs, *, generator):
        self.batch_sizes.append(len(inputs["go"]))
        self.seeds.append(generator.initial_seed())
        actions = torch.zeros(len(inputs["go"]), 32, 7)
        actions[..., 0] = 0.25 * inputs["go"][:, None]
        return ActionOutput(actions=actions)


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
