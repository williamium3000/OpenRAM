"""LIBERO evaluation under GR00T N1.7's protocol (Isaac-GR00T @708617f, examples/LIBERO/README.md: per task
`rollout_policy.py --n-episodes 10 --max-episode-steps 720 --n-action-steps 8 --n-envs 5`), with any openram policy +
processor that takes their observations (`Gr00tPolicy` / `Gr00tProcessor`).

The env side is theirs, run in-process (envs/gr00t_ref, which has their package and LIBERO): their `libero_sim/<task>`
gym env (no LIBERO init states, no wait steps), `MultiStepWrapper` (8 of the chunk's actions per call, 720 env steps,
terminate on success) and `run_rollout_gymnasium_policy` (5 async envs, the policy gets batches of 5 observations,
episodes counted until >= n have finished). Their README leaves the eval unseeded; here every task runs as
`--seed <seed>` does: `seed_everything(seed)`, first resets `seed + i`, policy noise from the default CUDA generator
(the policy's `predict_action` without a generator). cuDNN deterministic, as the parity runs
(scripts/parity/gr00t_closed_loop.py). Writes to `run_dir` as `openram.eval.libero`.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from openram.eval.libero import _write_json, summarize

N_ENVS, N_ACTION_STEPS, MAX_STEPS = 5, 8, 720
KEYS = ("x", "y", "z", "roll", "pitch", "yaw", "gripper")  # their state / action keys, in our vector's order
LANG = "annotation.human.action.task_description"


# Copied from scripts/parity/gr00t_closed_loop.py (OursPolicy, with gr00t_open_loop.sample)
class SimPolicy:
    """Their `BasePolicy` interface (`get_action(obs) -> (actions, info)`, `reset`) on an openram policy: their batched
    observations [B, 1, ...] -> canonical samples -> processor -> policy -> their per-key actions [B, chunk, 1]."""

    def __init__(self, policy: Any, processor: Any):
        self.policy, self.processor = policy, processor
        self.device = next(policy.parameters()).device

    def reset(self, options: dict[str, Any] | None = None) -> dict[str, Any]:
        return {}

    def get_action(self, observation: dict[str, Any], options: dict[str, Any] | None = None):
        tasks = observation[LANG]
        tasks = tasks.reshape(-1).tolist() if isinstance(tasks, np.ndarray) else list(tasks)
        samples = []
        for i in range(len(observation["video.image"])):
            state = np.concatenate([np.asarray(observation[f"state.{k}"][i, -1], np.float32) for k in KEYS])
            samples.append({
                "observation.images.image": torch.from_numpy(np.ascontiguousarray(observation["video.image"][i, -1]))[None],
                "observation.images.wrist_image": torch.from_numpy(
                    np.ascontiguousarray(observation["video.wrist_image"][i, -1]))[None],
                "observation.state": torch.from_numpy(state)[None],
                "task": str(tasks[i]),
            })  # fmt: skip
        inputs = {k: v.to(self.device) for k, v in self.processor(samples, mode="infer").items()}
        with torch.inference_mode():
            actions = self.processor.postprocess_actions(self.policy.predict_action(inputs).actions, samples).numpy()
        return {f"action.{k}": actions[..., i : i + 1] for i, k in enumerate(KEYS)}, {}


def evaluate(
    policy: Any, processor: Any, *, tasks: list[tuple[str, int]], num_trials: int, seed: int, run_dir: Path,
    params: dict[str, Any],
) -> dict[str, Any]:  # fmt: skip
    """Run at least `num_trials` episodes of each (suite, task_id) under their protocol; `params` is recorded."""
    # their package and LIBERO: envs/gr00t_ref only
    from gr00t.eval import rollout_policy as rollout  # pyright: ignore[reportMissingImports]
    from gr00t.eval._horizon_contract import PolicyHorizonSpec  # pyright: ignore[reportMissingImports]
    from gr00t.utils.determinism import seed_everything  # pyright: ignore[reportMissingImports]
    from libero.libero import benchmark  # pyright: ignore[reportMissingImports]

    torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic = False, True
    config = params | {
        "protocol": "gr00t (Isaac-GR00T 708617f rollout_policy.py)", "tasks": [list(t) for t in tasks],
        "num_trials": num_trials, "seed": seed, "n_envs": N_ENVS, "n_action_steps": N_ACTION_STEPS,
        "max_episode_steps": MAX_STEPS, "noise": "the default CUDA generator, seed_everything(seed) per task",
    }  # fmt: skip
    run_dir.mkdir(parents=True, exist_ok=True)
    _write_json(run_dir / "config.yaml", config)
    metrics, episodes, start = (run_dir / "metrics.jsonl").open("w"), [], time.time()
    sim_policy = SimPolicy(policy, processor)
    spec = PolicyHorizonSpec(n_action_steps=N_ACTION_STEPS, action_horizon=policy.config.chunk,
                             video_delta_indices=(0,), state_delta_indices=(0,))  # fmt: skip
    configs = rollout.WrapperConfigs(
        multistep=rollout.MultiStepConfig(contract=spec, max_episode_steps=MAX_STEPS, terminate_on_success=True),
        video=rollout.VideoConfig(video_dir=None, max_episode_steps=MAX_STEPS),
    )
    for suite, task_id in tasks:
        task = benchmark.get_benchmark_dict()[suite]().get_task(task_id)
        t0 = time.time()
        _, successes, infos = rollout.run_rollout_gymnasium_policy(
            f"libero_sim/{task.name}", sim_policy, configs, num_trials, N_ENVS, seed_everything(seed)
        )
        for trial, (success, steps) in enumerate(zip(successes, infos["episode_lengths"], strict=True)):
            e = {"suite": suite, "task_id": task_id, "task": task.language, "trial": trial, "success": bool(success),
                 "steps": int(steps), "seconds": round(time.time() - t0, 1)}  # fmt: skip
            episodes.append(e)
            metrics.write(json.dumps(e) + "\n")
        metrics.flush()
        _write_json(run_dir / "status.json", {"state": "running", "episodes": len(episodes),
                                              "suites": summarize(episodes)["suites"], "elapsed_s": time.time() - start})  # fmt: skip
    metrics.close()
    result = summarize(episodes) | {"config": config, "wall_time_s": time.time() - start}
    _write_json(run_dir / "results.json", result)
    _write_json(run_dir / "status.json", {"state": "done", "episodes": len(episodes), "average": result["average"]})
    return result
