"""LIBERO evaluation with any openram policy + processor, under the FastWAM reference protocol
(github.com/yuantianyuan01/FastWAM @7faa711, experiments/libero/eval_libero_single.py).

Env workers (`openram.envs.libero`) run in the LIBERO env, one task at a time with its episodes in order, as the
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
# openpi's LIBERO eval (openpi @215abfb examples/libero/main.py), for `scripts/eval_libero.py --preset openpi`: seed 7,
# 10 no-op steps, these max policy steps per suite (its policy replans every 5 steps; actions sent raw).
OPENPI_SEED, OPENPI_STEPS_WAIT = 7, 10
OPENPI_MAX_STEPS = {
    "libero_spatial": 220,
    "libero_object": 280,
    "libero_goal": 300,
    "libero_10": 520,
    "libero_90": 400,
}
# LeRobot v0.4.0's (lerobot-eval: `EvalPipelineConfig.seed`, envs/libero.py TASK_SUITE_MAX_STEPS; its policy acts every
# step) and SimVLA's (evaluation/libero/libero_client.py: openpi's env side with its own max steps, replan 5)
LEROBOT_SEED, LEROBOT_STEPS_WAIT = 1000, 10
LEROBOT_MAX_STEPS = {
    "libero_spatial": 280,
    "libero_object": 280,
    "libero_goal": 300,
    "libero_10": 520,
    "libero_90": 400,
}
SIMVLA_MAX_STEPS = {
    "libero_spatial": 800,
    "libero_object": 800,
    "libero_goal": 800,
    "libero_10": 900,
    "libero_90": 900,
}
PLUS_SAMPLE_RATIO, PLUS_SAMPLE_SEED = 0.2, 42  # ImageWAM scripts/flux2/run_eval_flux2_libero_plus.sh, its default seed
WORKER_MODULE = "openram.envs.libero"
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
        self.state: Any = None  # the policy's state for the current episode (None: stateless policy)
        self.generator = torch.Generator()  # the episode's noise (`noise_per_episode`)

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
    num_steps_wait: int = NUM_STEPS_WAIT,
    max_steps: dict[str, int] | None = None,
    raw_actions: bool = False,
    episodes_per_env: int | None = None,
    noise_per_episode: bool = False,
    device_noise: bool = False,
    lerobot: bool = False,
    lingbot: bool = False,
    reseed: bool = False,
    batch_policy: bool = False,
) -> dict[str, Any]:
    """Run `num_trials` episodes (init states 0..num_trials-1) of each (suite, task_id); `params` (checkpoint,
    inference settings) is recorded with the protocol in the config and the result. `categories` (LIBERO-Plus) labels
    each task's episodes for per-category results. Env side: `seed` (also the per-call noise seed), `num_steps_wait`
    no-op steps after reset, `max_steps` policy steps per suite (default: `SUITES`). Policy side: `replan_steps`, and
    `raw_actions`: the processor's actions are LIBERO env actions sent unchanged (continuous gripper; π0.5) instead of
    canonical actions with a binarized gripper (FastWAM / ImageWAM). `episodes_per_env`: a task's episodes run in a
    fresh env (seeded again) every that many episodes, as references that launch one process per chunk of init states
    (VLA-0: 5); default one env per task. A stateful policy's state starts from `init_state` at every episode. Noise: a
    fresh CPU generator seeded with `seed` per call (the WAM references), or with `noise_per_episode` one per episode,
    seeded with `seed` at its start and advancing over its calls (openpi draws fresh noise per call), or with
    `device_noise` the policy device's default generator, seeded with `seed` here and advancing over all calls
    (StarVLA's flow heads and QwenFast: their server draws from the unseeded global CUDA RNG, which is seeded alike for
    parity; call order = the reference's with one worker). `lerobot`: the env side of LeRobot v0.4.0's LIBERO eval
    (`openram.envs.libero.LiberoEnv`; with raw float32 actions). `lingbot`: the env side of LingBot-VA's client
    (`LiberoEnv(lingbot=True)`: renders at `image_size`, every executed step's frames go to the policy). `reseed`: the
    Cosmos Policy eval's per-step reseeding of the simulator's RNGs (`LiberoEnv._reseed`). `batch_policy`: every
    observation waiting when the policy is free joins one batched `predict_action` (per-sample states gathered and
    scattered) instead of one call each — for policies without per-call noise, whose batched decode is the reference's
    own protocol (VLA-0-Smol evals 50 envs per forward); episodes and seeds are unchanged."""
    if batch_policy and (noise_per_episode or device_noise):
        raise ValueError("batch_policy batches observations into one call: per-episode / device noise would differ")
    max_steps = {s: max_steps[s] if max_steps else SUITES[s][1] for s, _ in tasks}
    config = params | {
        "tasks": [list(t) for t in tasks], "num_trials": num_trials, "seed": seed, "replan_steps": replan_steps,
        "image_size": list(image_size), "num_steps_wait": num_steps_wait, "max_steps": max_steps, "num_workers": num_workers,
        "noise": "the policy device's default generator, seeded with seed" if device_noise else
                 f"{'one' if noise_per_episode else 'fresh'} CPU torch.Generator(seed) per "
                 f"{'episode' if noise_per_episode else 'policy call'}, "
                 f"{'ready observations batched per call' if batch_policy else 'one observation per call'}",
        "raw_actions": raw_actions, "episodes_per_env": episodes_per_env, "lerobot": lerobot, "lingbot": lingbot,
        "reseed": reseed, "batch_policy": batch_policy,
    }  # fmt: skip
    run_dir.mkdir(parents=True, exist_ok=True)
    _write_json(run_dir / "config.yaml", config)
    metrics = (run_dir / "metrics.jsonl").open("w")
    device = next(policy.parameters()).device
    if device_noise and device.type == "cuda":
        torch.cuda.manual_seed(seed)
    queue, episodes, start = deque(tasks), [], time.time()

    def next_task(w: Worker) -> bool:
        if not queue:
            w.close()
            return False
        w.job, w.trial = queue.popleft(), 0
        make(w)
        return True

    def make(w: Worker) -> None:
        suite, task_id = w.job
        w.send("make", suite=suite, task_id=task_id, seed=seed, image_size=image_size, max_steps=max_steps[suite],
               num_steps_wait=num_steps_wait, raw_actions=raw_actions, lerobot=lerobot, lingbot=lingbot,
               reseed=reseed)  # fmt: skip

    def act(w: Worker, obs: dict[str, Any]) -> Any:
        sample = {k: torch.from_numpy(v) if isinstance(v, np.ndarray) else v for k, v in obs.items()}
        sample |= {"task": w.task, "meta.episode": (*w.job, w.trial)}
        inputs = {k: v.to(device) for k, v in processor([sample], mode="infer").items()}
        generator = None if device_noise else w.generator if noise_per_episode else torch.Generator().manual_seed(seed)
        out = policy.predict_action(inputs, state=w.state, generator=generator)
        w.state = out.state
        actions = processor.postprocess_actions(out.actions, [sample])[0, :replan_steps].cpu().numpy()
        return (
            actions.tolist() if raw_actions else actions
        )  # plain floats: the worker's numpy may predate the policy's

    def act_batch(pairs: list[tuple[Worker, Any]]) -> list[Any]:
        samples = []
        for w, obs in pairs:
            sample = {k: torch.from_numpy(v) if isinstance(v, np.ndarray) else v for k, v in obs.items()}
            samples.append(sample | {"task": w.task, "meta.episode": (*w.job, w.trial)})
        inputs = {k: v.to(device) for k, v in processor(samples, mode="infer").items()}
        state = None if pairs[0][0].state is None else [w.state[0] for w, _ in pairs]
        out = policy.predict_action(inputs, state=state, generator=torch.Generator().manual_seed(seed))
        for i, (w, _) in enumerate(pairs):
            w.state = out.state if out.state is None else [out.state[i]]
        actions = processor.postprocess_actions(out.actions, samples)[:, :replan_steps].cpu().numpy()
        return [a.tolist() if raw_actions else a for a in actions]

    workers = [Worker(python) for _ in range(min(num_workers, len(tasks)))]
    busy = [w for w in workers if next_task(w)]
    try:
        while busy:
            ready = select.select(busy, [], [])[0]  # every worker whose reply is already queued
            stepping: list[tuple[Worker, Any]] = []
            for w in ready:
                reply = w.recv()
                if w.method == "make":
                    w.task = reply
                elif w.method == "reset":
                    stepping.append((w, reply))
                    continue
                else:
                    obs, success, steps = reply
                    if not success and steps < max_steps[w.job[0]]:
                        stepping.append((w, obs))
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
                    if episodes_per_env and 0 < w.trial < num_trials and w.trial % episodes_per_env == 0:
                        make(w)  # a fresh env for the next chunk of episodes
                        continue
                if w.trial < num_trials:
                    w.start, w.state = time.time(), policy.init_state(1)
                    w.generator.manual_seed(seed)
                    w.send("reset", trial=w.trial)
                elif not next_task(w):
                    busy.remove(w)
            if batch_policy and stepping:
                for (w, _), actions in zip(stepping, act_batch(stepping), strict=True):
                    w.send("step", actions=actions)
            else:
                for w, obs in stepping:
                    w.send("step", actions=act(w, obs))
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
