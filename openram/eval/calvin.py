"""CALVIN long-horizon evaluation (ABC->D: env D) with any openram policy + processor, as the ReconVLA reference client
runs it (github.com/OpenHelix-Team/ReconVLA @047ccd9, evaluation/evaluate_policy_multiserver.py; docs/models/reconvla.md):
chains of 5 subtasks from `question.json` (= CALVIN's `get_sequences(1000)`), each subtask at most `max_steps` env
steps (theirs: 100 calls x 5 actions = 500; standard CALVIN: 360), a chain stopping at its first failed subtask.

Env workers (`openram.envs.calvin`) run in the CALVIN env, one chain at a time; the policy runs in this process on one
observation per call, executes every returned action row (the reference: its 5-step chunk) and replans.
CALVIN's reset does not restore the whole simulator, so a chain's outcome depends on the chains run before it in the
same env. The reference (and the official protocol) runs all chains in one env, in order: `num_workers=1`. With
`fresh_env`, every chain runs in a new worker process (a freshly created env, as if it ran first): results are then
deterministic whatever the number of workers, but not bit-for-bit comparable to the sequential run.

Writes to `run_dir`: config.yaml (JSON), metrics.jsonl (one line per chain), status.json, results.json.
"""

from __future__ import annotations

import json
import pickle
import select
import subprocess
import time
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import torch

WORKER_MODULE = "openram.envs.calvin"
REPO_ROOT = Path(__file__).resolve().parents[2]


# Copied from openram.eval.libero.Worker (job fields for a chain)
class Worker:
    """An env worker process with at most one request in flight."""

    def __init__(self, python: str):
        self.proc = subprocess.Popen(
            [python, "-m", WORKER_MODULE], stdin=subprocess.PIPE, stdout=subprocess.PIPE, cwd=REPO_ROOT
        )
        self.method = ""
        self.chain = 0
        self.tasks: list[str] = []
        self.done = 0
        self.steps: list[int] = []
        self.task = ""
        self.start = 0.0

    def send(self, method: str, **kwargs: Any) -> None:
        assert self.proc.stdin is not None
        self.method = method
        pickle.dump((method, kwargs), self.proc.stdin)
        self.proc.stdin.flush()

    def recv(self) -> Any:
        try:
            return pickle.load(self.proc.stdout)  # type: ignore[arg-type]
        except EOFError:
            raise RuntimeError(f"env worker exited with code {self.proc.wait()} (its stderr is above)") from None

    def fileno(self) -> int:
        assert self.proc.stdout is not None
        return self.proc.stdout.fileno()

    def close(self) -> None:
        assert self.proc.stdin is not None
        self.proc.stdin.close()


# Copied from openram.eval.libero._write_json
def _write_json(path: Path, obj: Any) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=1) + "\n")
    tmp.replace(path)


def summarize(chains: list[dict[str, Any]]) -> dict[str, Any]:
    """Success rate of 1..5 subtasks in a row, the average length, and per subtask successes / attempts."""
    n = len(chains)
    tasks: dict[str, dict[str, int]] = {}
    for c in chains:
        for i, task in enumerate(c["tasks"][: c["successes"] + 1]):
            t = tasks.setdefault(task, {"successes": 0, "attempts": 0})
            t["attempts"] += 1
            t["successes"] += i < c["successes"]
    return {
        "chains": n,
        "success_rate": [sum(c["successes"] >= i for c in chains) / n for i in range(1, 6)],
        "avg_len": sum(c["successes"] for c in chains) / n,
        "tasks": dict(sorted(tasks.items())),
    }


@torch.no_grad()
def evaluate(
    policy: Any,
    processor: Any,
    *,
    chains: list[tuple[dict[str, Any], list[str]]],
    max_steps: int,
    dataset: str,
    num_workers: int,
    fresh_env: bool = False,
    python: str,
    run_dir: Path,
    params: dict[str, Any],
) -> dict[str, Any]:
    """Run `chains` (initial state, 5 subtasks); `params` (checkpoint, inference settings) is recorded with the
    protocol in the config and the result."""
    config = params | {
        "num_chains": len(chains), "max_steps": max_steps, "dataset": dataset, "num_workers": num_workers,
        "fresh_env": fresh_env,
        "policy_calls": "one observation per call; every returned action row executed",
    }  # fmt: skip
    run_dir.mkdir(parents=True, exist_ok=True)
    _write_json(run_dir / "config.yaml", config)
    metrics = (run_dir / "metrics.jsonl").open("w")
    device = next(policy.parameters()).device
    queue, done, start = deque(enumerate(chains)), [], time.time()

    def next_chain(w: Worker) -> bool:
        if not queue:
            w.close()
            return False
        w.chain, (state, w.tasks) = queue.popleft()
        w.done, w.steps, w.start = 0, [], time.time()
        w.send("reset", initial_state=state)
        return True

    def act(w: Worker, obs: dict[str, Any]) -> list[list[float]]:
        """The actions as float lists: the worker's numpy 1.23 cannot unpickle numpy 2 arrays (python floats are the
        float64 values)."""
        sample = {k: torch.from_numpy(v) if isinstance(v, np.ndarray) else v for k, v in obs.items()}
        sample |= {"task": w.task, "meta.episode": (w.chain, w.done)}
        inputs = {k: v.to(device) for k, v in processor([sample], mode="infer").items()}
        out = policy.predict_action(inputs)
        return processor.postprocess_actions(out.actions, [sample])[0].cpu().numpy().tolist()

    workers = [Worker(python) for _ in range(min(num_workers, len(chains)))]
    for w in workers:
        w.send("make", dataset=dataset, max_steps=max_steps)
    busy = list(workers)
    try:
        while busy:
            for w in select.select(busy, [], [])[0]:
                reply = w.recv()
                if w.method == "make":
                    if not next_chain(w):
                        busy.remove(w)
                    continue
                if w.method == "reset":
                    w.send("start", subtask=w.tasks[w.done])
                    continue
                if w.method == "start":
                    obs, w.task = reply
                    w.send("step", actions=act(w, obs))
                    continue
                obs, success, steps = reply
                if not success and steps < max_steps:
                    w.send("step", actions=act(w, obs))
                    continue
                w.steps.append(steps)
                w.done += success
                if success and w.done < len(w.tasks):
                    w.send("start", subtask=w.tasks[w.done])
                    continue
                c = {"chain": w.chain, "tasks": w.tasks, "successes": w.done, "steps": w.steps,
                     "seconds": round(time.time() - w.start, 1)}  # fmt: skip
                done.append(c)
                metrics.write(json.dumps(c) + "\n")
                metrics.flush()
                s = summarize(done)
                _write_json(run_dir / "status.json", {"state": "running", "chains": len(done), "total": len(chains),
                            "avg_len": s["avg_len"], "success_rate": s["success_rate"], "elapsed_s": time.time() - start})  # fmt: skip
                if fresh_env and queue:  # the next chain in a new worker
                    w.close()
                    busy.remove(w)
                    workers.append(Worker(python))
                    workers[-1].send("make", dataset=dataset, max_steps=max_steps)
                    busy.append(workers[-1])
                elif not next_chain(w):
                    busy.remove(w)
    except BaseException as e:
        _write_json(run_dir / "status.json", {"state": "failed", "chains": len(done), "error": repr(e)})
        for w in workers:
            w.proc.kill()
        raise

    metrics.close()
    result = summarize(sorted(done, key=lambda c: c["chain"])) | {"config": config, "wall_time_s": time.time() - start}
    _write_json(run_dir / "results.json", result)
    _write_json(run_dir / "status.json", {"state": "done", "chains": len(done), "avg_len": result["avg_len"]})
    return result
