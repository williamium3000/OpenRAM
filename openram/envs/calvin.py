"""CALVIN env adapter (plan §4.8), pinned to the ReconVLA reference client (github.com/OpenHelix-Team/ReconVLA @047ccd9,
evaluation/evaluate_policy_multiserver.py; CALVIN @fa03f01).

Runs in the CALVIN env (`scripts/setup_calvin.sh`, Python 3.8: keep this file 3.8-compatible) as a worker process:
`python -m openram.envs.calvin` serves pickled requests on stdin / stdout (`serve`), as the LIBERO adapter.
- The simulator is env D built from `<dataset>/validation/.hydra/merged_config.yaml` (`get_env`), after
  `seed_everything(0, workers=True)` as the client does; a chain starts from its initial state
  (`get_env_state_for_initial_condition`), each subtask from the state the previous one left.
- Observation: the static (200x200) and gripper (84x84) renders and the 15-d `robot_obs`, kept float64 (the reference
  sends it as JSON floats and tokenizes it in float64); the instruction is the subtask's first validation annotation.
- Actions: rows of 7 relative actions (float64, as the reference returns them), each executed with its gripper set to
  +-1 (`> 0`), success checked after every env step by CALVIN's task oracle.
"""

from __future__ import annotations

import os
import pickle
import sys
import traceback
from pathlib import Path
from typing import Any

import numpy as np

EMBODIMENT = "calvin"


def canonical_obs(obs: dict) -> dict:
    """Raw CALVIN observation -> canonical inference sample (numpy, one observation step; no `task`)."""
    return {
        "observation.images.static": np.ascontiguousarray(obs["rgb_obs"]["rgb_static"])[None],
        "observation.images.gripper": np.ascontiguousarray(obs["rgb_obs"]["rgb_gripper"])[None],
        "observation.state": np.asarray(obs["robot_obs"], dtype=np.float64)[None],
        "observation.state_dim_mask": np.ones(15, dtype=bool),
        "observation.is_pad": np.zeros(1, dtype=bool),
        "action.dim_mask": np.ones(7, dtype=bool),
        "embodiment": EMBODIMENT,
    }


def env_action(action: np.ndarray) -> np.ndarray:
    """One canonical action row -> CALVIN's relative action, its gripper binarized as the client does."""
    out = np.array(action, dtype=np.float64)
    out[-1] = 1.0 if out[-1] > 0 else -1.0
    return out


def make_sim(dataset: str):
    """The client's env (`make_env`), task oracle and validation annotations."""
    import calvin_agent  # pyright: ignore[reportMissingImports]
    import hydra  # pyright: ignore[reportMissingImports]
    from calvin_env.envs.play_table_env import get_env  # pyright: ignore[reportMissingImports]
    from omegaconf import OmegaConf  # pyright: ignore[reportMissingImports]
    from pytorch_lightning import seed_everything  # pyright: ignore[reportMissingImports]

    seed_everything(0, workers=True)
    conf = Path(str(calvin_agent.__file__)).parents[1] / "conf"
    oracle = hydra.utils.instantiate(OmegaConf.load(conf / "callbacks/rollout/tasks/new_playtable_tasks.yaml"))
    annotations = OmegaConf.load(conf / "annotations/new_playtable_validation.yaml")
    return get_env(Path(dataset) / "validation", show_gui=False), oracle, annotations


def env_state(initial_state: dict) -> tuple:
    """A chain's initial condition (question.json) -> (robot_obs, scene_obs), CALVIN's own conversion."""
    from calvin_agent.evaluation.utils import (  # pyright: ignore[reportMissingImports]
        get_env_state_for_initial_condition,
    )

    return get_env_state_for_initial_condition(initial_state)


class CalvinEnv:
    """Env D; one chain at a time, its subtasks one after another, each at most `max_steps` env steps."""

    def __init__(self, dataset: str, max_steps: int):
        self.sim, self.oracle, self.annotations = make_sim(dataset)
        self.max_steps = max_steps
        self.subtask, self.start_info, self.t = "", None, 0

    def reset(self, initial_state: dict) -> None:
        robot_obs, scene_obs = env_state(initial_state)
        self.sim.reset(robot_obs=robot_obs, scene_obs=scene_obs)

    def start(self, subtask: str) -> tuple:
        """Begin `subtask` from the current state -> (observation, instruction)."""
        obs = self.sim.get_obs()  # before get_info, as the client
        self.subtask, self.start_info, self.t = subtask, self.sim.get_info(), 0
        return canonical_obs(obs), str(self.annotations[subtask][0])

    def step(self, actions: list) -> tuple:
        """Execute action rows (float lists) until success or `max_steps` env steps in the subtask -> (obs, success,
        steps)."""
        success = False
        for a in actions:
            obs, _, _, info = self.sim.step(env_action(a))
            self.t += 1
            success = len(self.oracle.get_task_info_for_set(self.start_info, info, {self.subtask})) > 0
            if success or self.t >= self.max_steps:
                break
        return canonical_obs(obs), success, self.t


def serve() -> None:
    """Worker loop: pickled `(method, kwargs)` on stdin, pickled reply on stdout. `"make"` builds the `CalvinEnv`.
    Exits with `os._exit` (the env hangs at interpreter exit, which would leave the eval waiting on a dead worker)."""
    replies = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)  # PyBullet / CALVIN print to stdout: keep the original stdout for replies only
    env: Any = None
    while True:
        try:
            method, kwargs = pickle.load(sys.stdin.buffer)
        except EOFError:
            os._exit(0)
        try:
            if method == "make":
                env = CalvinEnv(**kwargs)
                reply = None
            else:
                reply = getattr(env, method)(**kwargs)
        except BaseException:
            traceback.print_exc()
            os._exit(1)
        pickle.dump(reply, replies)
        replies.flush()


if __name__ == "__main__":
    serve()
