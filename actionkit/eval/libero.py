"""LIBERO evaluation with any actionkit policy + processor, under the FastWAM reference protocol
(github.com/yuantianyuan01/FastWAM @7faa711, experiments/libero/eval_libero_single.py).

Env workers (`actionkit.envs.libero`) run in the LIBERO env, one task at a time with its episodes in order, as the
reference does. The policy runs in this process on one observation per call, as the reference (a batched bf16 forward
is not bit-identical to batch 1), with noise from a fresh CPU generator seeded with `seed` (its `infer_action(seed=)`);
the other workers keep stepping meanwhile. Samples carry `meta.episode` = (suite, task_id, trial).

LIBERO-Plus (github.com/sylvestf/LIBERO-plus @4976dc3, installed in place of LIBERO: `scripts/setup_libero_plus.sh`)
keeps the suite names and steps; `libero_plus_tasks` samples its tasks as ImageWAM's eval does, and `evaluate` then
also reports success per perturbation category.

Writes to `run_dir`: config.yaml (JSON), metrics.jsonl (one line per episode), status.json, results.json.
"""

from __future__ import annotations

import json
import math
import pickle
import random
import select
import subprocess
import time
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import torch

SUITES = {  # name: (tasks, max policy steps per episode), eval_libero_single.py:451
    "libero_spatial": (10, 400),
    "libero_object": (10, 400),
    "libero_goal": (10, 400),
    "libero_10": (10, 700),
    "libero_90": (90, 700),
}
NUM_STEPS_WAIT = 30  # no-op steps after reset, configs/sim_libero.yaml
PLUS_SAMPLE_RATIO, PLUS_SAMPLE_SEED = 0.2, 42  # ImageWAM scripts/flux2/run_eval_flux2_libero_plus.sh, its default seed
WORKER_MODULE = "actionkit.envs.libero"
REPO_ROOT = Path(__file__).resolve().parents[2]


class Worker:
    """An env worker process with at most one request in flight."""

    def __init__(self, python: str):
        self.proc = subprocess.Popen(
            [python, "-m", WORKER_MODULE], stdin=subprocess.PIPE, stdout=subprocess.PIPE, cwd=REPO_ROOT
        )
        self.method = ""
        self.job: tuple[str, int] = ("", 0)
        self.task = ""
        self.trial = 0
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
        """Ends the worker loop; the process exits on its own (MuJoCo teardown would stall the other workers)."""
        assert self.proc.stdin is not None
        self.proc.stdin.close()


def _write_json(path: Path, obj: Any) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=1) + "\n")
    tmp.replace(path)


def libero_plus_tasks(classification: dict[str, list[dict[str, Any]]]) -> dict[tuple[str, int], str]:
    """LIBERO-Plus tasks as ImageWAM's eval samples them (experiments/libero/run_libero_manager.py:create_task_file):
    per suite, ceil(0.2 n) of its n task ids drawn with `random.Random(f"42:{suite}")` -> (suite, task_id): category.
    `classification` is LIBERO-plus's libero/libero/benchmark/task_classification.json: per suite, its tasks in id
    order, each with its perturbation `category`."""
    tasks = {}
    for suite, entries in classification.items():
        n = len(entries)
        rng = random.Random(f"{PLUS_SAMPLE_SEED}:{suite}")
        ids = sorted(rng.sample(list(range(n)), math.ceil(n * PLUS_SAMPLE_RATIO)))
        tasks |= {(suite, i): entries[i]["category"] for i in ids}
    return tasks


def _rates(episodes: list[dict[str, Any]], key: str) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for e in episodes:
        d = out.setdefault(e[key], {"successes": 0, "episodes": 0})
        d["successes"] += e["success"]
        d["episodes"] += 1
    for d in out.values():
        d["success_rate"] = d["successes"] / d["episodes"]
    return out


def summarize(episodes: list[dict[str, Any]]) -> dict[str, Any]:
    """Per-task and per-suite success; `average` is the mean over suites. Episodes with a `category` (LIBERO-Plus) also
    give per-category success and `category_average`, the mean over categories."""
    tasks: dict[tuple[str, int], dict[str, Any]] = {}
    for e in episodes:
        t = tasks.setdefault((e["suite"], e["task_id"]), {"suite": e["suite"], "task_id": e["task_id"], "task": e["task"],
                                                          "successes": 0, "episodes": 0})  # fmt: skip
        t["successes"] += e["success"]
        t["episodes"] += 1
    suites = _rates(episodes, "suite")
    out = {"tasks": [tasks[k] for k in sorted(tasks)], "suites": suites,
           "average": sum(s["success_rate"] for s in suites.values()) / len(suites)}  # fmt: skip
    if "category" in episodes[0]:
        categories = _rates(episodes, "category")
        out |= {"categories": categories,
                "category_average": sum(c["success_rate"] for c in categories.values()) / len(categories)}  # fmt: skip
    return out


@torch.no_grad()
def evaluate(
    policy: Any,
    processor: Any,
    *,
    tasks: list[tuple[str, int]],
    num_trials: int,
    seed: int,
    replan_steps: int,
    image_size: tuple[int, int],
    num_workers: int,
    python: str,
    run_dir: Path,
    params: dict[str, Any],
    categories: dict[tuple[str, int], str] | None = None,
) -> dict[str, Any]:
    """Run `num_trials` episodes (init states 0..num_trials-1) of each (suite, task_id); `params` (checkpoint,
    inference settings) is recorded with the protocol in the config and the result. `categories` (LIBERO-Plus) labels
    each task's episodes for per-category results."""
    config = params | {
        "tasks": [list(t) for t in tasks], "num_trials": num_trials, "seed": seed, "replan_steps": replan_steps,
        "image_size": list(image_size), "num_steps_wait": NUM_STEPS_WAIT,
        "max_steps": {s: SUITES[s][1] for s, _ in tasks}, "num_workers": num_workers,
        "noise": "fresh CPU torch.Generator(seed) per policy call, one observation per call",
    }  # fmt: skip
    run_dir.mkdir(parents=True, exist_ok=True)
    _write_json(run_dir / "config.yaml", config)
    metrics = (run_dir / "metrics.jsonl").open("w")
    device = next(policy.parameters()).device
    queue, episodes, start = deque(tasks), [], time.time()

    def next_task(w: Worker) -> bool:
        if not queue:
            w.close()
            return False
        w.job, w.trial = queue.popleft(), 0
        suite, task_id = w.job
        w.send("make", suite=suite, task_id=task_id, seed=seed, image_size=image_size, max_steps=SUITES[suite][1],
               num_steps_wait=NUM_STEPS_WAIT)  # fmt: skip
        return True

    def act(w: Worker, obs: dict[str, Any]) -> np.ndarray:
        sample = {k: torch.from_numpy(v) if isinstance(v, np.ndarray) else v for k, v in obs.items()}
        sample |= {"task": w.task, "meta.episode": (*w.job, w.trial)}
        inputs = {k: v.to(device) for k, v in processor([sample], mode="infer").items()}
        out = policy.predict_action(inputs, generator=torch.Generator().manual_seed(seed))
        return processor.postprocess_actions(out.actions, [sample])[0, :replan_steps].cpu().numpy()

    workers = [Worker(python) for _ in range(min(num_workers, len(tasks)))]
    busy = [w for w in workers if next_task(w)]
    try:
        while busy:
            for w in select.select(busy, [], [])[0]:
                reply = w.recv()
                if w.method == "make":
                    w.task = reply
                elif w.method == "reset":
                    w.send("step", actions=act(w, reply))
                    continue
                else:
                    obs, success, steps = reply
                    if not success and steps < SUITES[w.job[0]][1]:
                        w.send("step", actions=act(w, obs))
                        continue
                    e = {"suite": w.job[0], "task_id": w.job[1], "task": w.task, "trial": w.trial, "success": success,
                         "steps": steps, "seconds": round(time.time() - w.start, 1)}  # fmt: skip
                    if categories is not None:
                        e["category"] = categories[w.job]
                    episodes.append(e)
                    metrics.write(json.dumps(e) + "\n")
                    metrics.flush()
                    status = {"state": "running", "episodes": len(episodes), "total": len(tasks) * num_trials}
                    suites = summarize(episodes)["suites"]
                    _write_json(run_dir / "status.json", status | {"suites": suites, "elapsed_s": time.time() - start})
                    w.trial += 1
                if w.trial < num_trials:
                    w.start = time.time()
                    w.send("reset", trial=w.trial)
                elif not next_task(w):
                    busy.remove(w)
    except BaseException as e:
        _write_json(run_dir / "status.json", {"state": "failed", "episodes": len(episodes), "error": repr(e)})
        for w in workers:
            w.proc.kill()
        raise

    metrics.close()
    result = summarize(episodes) | {"config": config, "wall_time_s": time.time() - start}
    _write_json(run_dir / "results.json", result)
    _write_json(run_dir / "status.json", {"state": "done", "episodes": len(episodes), "average": result["average"]})
    return result
