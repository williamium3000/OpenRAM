"""CALVIN eval runner end to end: real worker processes and pipes, `FakeSim` instead of CALVIN, a scripted policy."""

import json
import sys

import torch
from torch import nn

from openram.eval import calvin
from openram.outputs import ActionOutput


class ScriptedProcessor:
    """Moves +0.5 in x per action row (FakeOracle: a subtask succeeds after 2 rows), except for subtask "stuck"."""

    def __call__(self, samples, mode):
        assert mode == "infer" and samples[0]["observation.images.static"].shape == (1, 200, 200, 3)
        assert samples[0]["observation.state"].dtype == torch.float64
        return {"go": torch.tensor([float(s["task"] != "do stuck") for s in samples])}

    def postprocess_actions(self, actions, samples):
        return actions


class ScriptedPolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.p = nn.Parameter(torch.zeros(()))
        self.calls = 0

    def predict_action(self, inputs):
        self.calls += 1
        actions = torch.zeros(len(inputs["go"]), 5, 7, dtype=torch.float64)
        actions[..., 0] = 0.5 * inputs["go"][:, None]
        return ActionOutput(actions=actions)


def test_evaluate(tmp_path, monkeypatch):
    monkeypatch.setattr(calvin, "WORKER_MODULE", "tests.eval.fake_calvin_worker")
    policy = ScriptedPolicy()
    chains = [
        ({}, ["a", "b", "c", "d", "e"]),
        ({}, ["a", "b", "stuck", "d", "e"]),
        ({}, ["stuck", "a", "b", "c", "d"]),
    ]
    result = calvin.evaluate(
        policy, ScriptedProcessor(), chains=chains, max_steps=12, dataset="data", num_workers=2,
        python=sys.executable, run_dir=tmp_path, params={"ckpt": "x"},
    )  # fmt: skip
    assert result["success_rate"] == [2 / 3, 2 / 3, 1 / 3, 1 / 3, 1 / 3]
    assert result["avg_len"] == (5 + 2 + 0) / 3
    assert result["tasks"]["stuck"] == {"successes": 0, "attempts": 2} and result["tasks"]["a"]["successes"] == 2
    lines = sorted(
        (json.loads(x) for x in (tmp_path / "metrics.jsonl").read_text().splitlines()), key=lambda c: c["chain"]
    )
    assert [c["steps"] for c in lines] == [[2] * 5, [2, 2, 12], [12]]  # "stuck" runs out after 12 env steps
    # one call per successful subtask (2 rows of the 5 executed), 3 calls (5 + 5 + 2 rows) per stuck subtask
    assert policy.calls == 5 + 2 + 3 + 3
    assert json.loads((tmp_path / "status.json").read_text())["state"] == "done"
    assert json.loads((tmp_path / "results.json").read_text()) == result


def _successes(tmp_path, monkeypatch, **kwargs) -> list[int]:
    monkeypatch.setattr(calvin, "WORKER_MODULE", "tests.eval.fake_calvin_leaky_worker")
    calvin.evaluate(
        ScriptedPolicy(), ScriptedProcessor(), chains=[({}, ["a", "b", "c", "d", "e"])] * 4, max_steps=3,
        dataset="data", python=sys.executable, run_dir=tmp_path, params={}, **kwargs,
    )  # fmt: skip
    lines = (json.loads(x) for x in (tmp_path / "metrics.jsonl").read_text().splitlines())
    return [c["successes"] for c in sorted(lines, key=lambda c: c["chain"])]


def test_fresh_env_per_chain(tmp_path, monkeypatch):
    # one env, chains in order (the reference): a chain depends on the chains before it in that env
    assert _successes(tmp_path / "seq", monkeypatch, num_workers=1) == [5, 0, 0, 0]
    # a fresh env per chain: every chain as if it ran first, whatever the number of workers
    assert _successes(tmp_path / "f1", monkeypatch, num_workers=1, fresh_env=True) == [5, 5, 5, 5]
    assert _successes(tmp_path / "f3", monkeypatch, num_workers=3, fresh_env=True) == [5, 5, 5, 5]
