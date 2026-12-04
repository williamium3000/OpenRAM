"""LeWM goal-conditioned planning eval: le-wm's `eval.py` protocol on stable-worldmodel 0.0.6's own envs.

Runs in the reference env (`envs/lewm_ref`, `scripts/setup_lewm_ref.sh`) with openram on the path: the simulators
(pymunk / pygame PushT, MuJoCo, ...), their vectorized `World`, its `evaluate_from_dataset` (reset, the state-setting
callables, `eval_budget` steps, success = terminated at any step) and the dataset rows are the reference's own code;
only the policy is ours. Per env preset (le-wm @bf04d3e8 `config/eval/*.yaml`): `num_eval` start states drawn from
the dataset with `np.random.default_rng(seed)` among the rows at least `goal_offset` + 1 steps before their episode's
end, the goal = the dataset frame (and state) `goal_offset` steps later, all episodes in one vectorized `World` of
`num_eval` envs rendering 224x224, the plan (`horizon * frameskip` env actions) executed in full before replanning.
Planning noise: one CUDA generator seeded `seed` for the whole eval (the reference solver's).
"""

from __future__ import annotations

import json
import os
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import torch

from openram.modeling_utils import PreTrainedPolicy
from openram.models.lewm.processing_lewm import LeWMProcessor

os.environ.setdefault("MUJOCO_GL", "egl")  # le-wm's eval.py sets it (the MuJoCo / dm_control presets render headless)

PRESETS: dict[str, dict[str, Any]] = {
    "pusht": {
        "world": {"env_name": "swm/PushT-v1"},
        "dataset": "pusht_expert_train",
        "callables": [
            {"method": "_set_state", "args": {"state": {"value": "state"}}},
            {"method": "_set_goal_state", "args": {"goal_state": {"value": "goal_state"}}},
        ],
    },
    "tworoom": {
        "world": {"env_name": "swm/TwoRoom-v1"},
        "dataset": "tworoom",
        "callables": [
            {"method": "_set_state", "args": {"state": {"value": "proprio"}}},
            {"method": "_set_goal_state", "args": {"goal_state": {"value": "goal_proprio"}}},
        ],
    },
    "reacher": {
        "world": {"env_name": "swm/ReacherDMControl-v0", "task": "qpos_match"},
        "dataset": "dmc/reacher_random",
        "callables": [
            {"method": "set_state", "args": {"qpos": {"value": "qpos"}, "qvel": {"value": "qvel"}}},
            {"method": "set_target_qpos", "args": {"target_qpos": {"value": "goal_qpos"}}},
        ],
    },
    "cube": {
        "world": {
            "env_name": "swm/OGBCube-v0",
            "env_type": "single",
            "ob_type": "states",
            "multiview": False,
            "width": 224,
            "height": 224,
            "visualize_info": False,
            "terminate_at_goal": True,
        },
        "dataset": "ogbench/cube_single_expert",
        "callables": [
            {"method": "set_state", "args": {"qpos": {"value": "qpos"}, "qvel": {"value": "qvel"}}},
            {
                "method": "set_target_pos",
                "args": {
                    "cube_id": {"value": 0, "in_dataset": False},
                    "target_pos": {"value": "goal_privileged_block_0_pos"},
                    "target_quat": {"value": "goal_privileged_block_0_quat"},
                },
            },
        ],
    },
}


class PlanningPolicy:
    """stable-worldmodel's policy interface (`set_env`, `get_action`) around a LeWM policy: plan for every env at once
    when the plan buffer is empty, then pop one env action per step (as its `WorldModelPolicy`)."""

    def __init__(self, policy: PreTrainedPolicy, processor: LeWMProcessor, generator: torch.Generator):
        self.policy, self.processor, self.generator = policy, processor, generator
        self.buffer: deque[torch.Tensor] = deque()
        self.env: Any = None

    def set_env(self, env: Any) -> None:
        self.env, self.buffer = env, deque()

    def get_action(self, infos: dict[str, Any]) -> np.ndarray:
        if not self.buffer:
            samples = [
                {"observation.images.pixels": torch.from_numpy(np.ascontiguousarray(p)),
                 "condition.goal.images.pixels": torch.from_numpy(np.ascontiguousarray(g))}
                for p, g in zip(infos["pixels"], infos["goal"], strict=True)
            ]  # fmt: skip
            inputs = self.processor(samples, mode="infer")
            plan = self.policy.predict_action(inputs, generator=self.generator).actions.cpu()  # [n, steps, A]
            self.buffer.extend(plan.transpose(0, 1))
        action = self.buffer.popleft()[:, None]  # [n, 1, A]
        return self.processor.postprocess_actions(action, [])[:, 0].numpy()


def evaluate(
    policy: PreTrainedPolicy,
    processor: LeWMProcessor,
    *,
    env: str,
    data_dir: str | Path,
    run_dir: str | Path,
    num_eval: int = 50,
    goal_offset: int = 25,
    eval_budget: int = 50,
    seed: int = 42,
    dataset_name: str | None = None,
) -> dict[str, Any]:
    """Copied from le-wm @bf04d3e8 eval.py (`run`, `get_episodes_length`, `get_dataset`; MIT) with our policy.
    `dataset_name`: the episodes to start from and the goals (le-wm's `eval.dataset_name`; default: the preset's, le-wm's
    config)."""
    import stable_worldmodel as swm  # pyright: ignore[reportMissingImports]

    preset = PRESETS[env]
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    world = swm.World(**preset["world"], num_envs=num_eval, max_episode_steps=2 * eval_budget, history_size=1,
                      frame_skip=1, image_shape=(224, 224))  # fmt: skip
    dataset = swm.data.HDF5Dataset(
        dataset_name or preset["dataset"], keys_to_cache=["action"], cache_dir=str(data_dir)
    )
    col = "episode_idx" if "episode_idx" in dataset.column_names else "ep_idx"
    episode_idx, step_idx = dataset.get_col_data(col), dataset.get_col_data("step_idx")
    ep_indices, inverse = np.unique(episode_idx, return_inverse=True)
    lengths = np.zeros(len(ep_indices), dtype=step_idx.dtype)
    np.maximum.at(lengths, inverse, step_idx)  # = the reference's per-episode max(step_idx), vectorized
    valid_indices = np.nonzero(step_idx <= (lengths + 1 - goal_offset - 1)[inverse])[0]
    g = np.random.default_rng(seed)
    rows = np.sort(valid_indices[g.choice(len(valid_indices) - 1, size=num_eval, replace=False)])
    row_data = dataset.get_row_data(rows)
    generator = torch.Generator(device="cuda").manual_seed(seed)
    world.set_policy(PlanningPolicy(policy, processor, generator))
    metrics = world.evaluate_from_dataset(
        dataset,
        start_steps=row_data["step_idx"].tolist(),
        goal_offset_steps=goal_offset,
        eval_budget=eval_budget,
        episodes_idx=row_data[col].tolist(),
        callables=preset["callables"],
        video_path=run_dir,
    )
    result = {
        "env": env,
        "success_rate": metrics["success_rate"],
        "episode_successes": [bool(s) for s in metrics["episode_successes"]],
        "rows": rows.tolist(),
        "num_eval": num_eval, "goal_offset": goal_offset, "eval_budget": eval_budget, "seed": seed,
    }  # fmt: skip
    (run_dir / "results.json").write_text(json.dumps(result, indent=1) + "\n")
    return result
