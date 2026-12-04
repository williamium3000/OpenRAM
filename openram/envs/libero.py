"""LIBERO env adapter (plan §4.8), pinned to the FastWAM reference eval (github.com/yuantianyuan01/FastWAM @7faa711,
experiments/libero/{eval_libero_single.py, libero_utils.py}).

Runs in the LIBERO env (`scripts/setup_libero.sh`, Python 3.10) as a worker process: `python -m openram.envs.libero`
serves pickled requests on stdin / stdout (`serve`). Conversions at the simulator boundary (`openram.data.libero`):
- images: agentview / eye-in-hand renders at 256x256, rotated 180 degrees, PIL-bilinear resized to `image_size`
  (as the reference eval does before its model, so the processor's own resize is then the identity);
- state: eef position, eef axis-angle (from the xyzw quaternion), gripper joint positions;
- action: canonical gripper (1 = open, 0 = close) -> LIBERO gripper (-1 = open, +1 = close), binarized.
"""

from __future__ import annotations

import math
import os
import pickle
import sys
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

EMBODIMENT = "libero"  # = openram.data.libero.EMBODIMENT (not imported: the worker env lacks openram's deps)
RESOLUTION = 256  # simulator render size
DUMMY_ACTION = [0, 0, 0, 0, 0, 0, -1]  # no-op with the gripper open, for the wait steps after reset


# Copied from FastWAM experiments/libero/libero_utils.py:156 (itself from robosuite transform_utils)
def quat2axisangle(quat: np.ndarray) -> np.ndarray:
    """xyzw quaternion -> axis-angle. Clips quat[3] to [-1, 1] in place, as the original."""
    if quat[3] > 1.0:
        quat[3] = 1.0
    elif quat[3] < -1.0:
        quat[3] = -1.0
    den = np.sqrt(1.0 - quat[3] * quat[3])
    if math.isclose(den, 0.0):
        return np.zeros(3)
    return (quat[:3] * 2.0 * math.acos(quat[3])) / den


def canonical_obs(obs: dict[str, Any], image_size: tuple[int, int]) -> dict[str, Any]:
    """Raw LIBERO observation -> canonical inference sample (numpy, one observation step; no `task`)."""
    h, w = image_size

    def image(key: str) -> np.ndarray:
        img = Image.fromarray(np.ascontiguousarray(obs[key][::-1, ::-1]))
        return np.array(img.resize((w, h), resample=Image.Resampling.BILINEAR))[None]

    state = np.concatenate(
        (obs["robot0_eef_pos"], quat2axisangle(obs["robot0_eef_quat"]), obs["robot0_gripper_qpos"])
    ).astype(np.float32)
    return {
        "observation.images.image": image("agentview_image"),
        "observation.images.wrist_image": image("robot0_eye_in_hand_image"),
        "observation.state": state[None],
        "observation.state_dim_mask": np.ones(8, dtype=bool),
        "observation.is_pad": np.zeros(1, dtype=bool),
        "action.dim_mask": np.ones(7, dtype=bool),
        "embodiment": EMBODIMENT,
    }


def env_action(action: np.ndarray) -> np.ndarray:
    """Canonical actions [..., 7] -> LIBERO actions; the gripper ops are the reference's (eval_libero_single.py:444)."""
    out = action.copy()
    out[..., -1] = np.sign(-(out[..., -1] * 2 - 1))
    return out


def make_sim(suite: str, task_id: int, seed: int):
    """The reference's env for one task (libero_utils.py:19, eval_libero_single.py:731) -> env, instruction, init
    states. `env.seed` seeds the global numpy RNG, which every `reset` draws fixture placements from (they are not part
    of the init state). Init states as ImageWAM's fork loads them (`get_task_init_states`, patched to
    `weights_only=False` by the setup scripts): on LIBERO the same file FastWAM loads; on LIBERO-Plus, whose perturbed
    tasks have no init-state file of their own, the base task's."""
    from libero.libero import benchmark, get_libero_path  # pyright: ignore[reportMissingImports]
    from libero.libero.envs import OffScreenRenderEnv  # pyright: ignore[reportMissingImports]

    task_suite = benchmark.get_benchmark_dict()[suite]()
    task = task_suite.get_task(task_id)
    bddl = Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=RESOLUTION, camera_widths=RESOLUTION)
    env.seed(seed)
    return env, task.language, task_suite.get_task_init_states(task_id)


class LiberoEnv:
    """One LIBERO task. Its episodes run one after another in this env, as in the reference (see `make_sim`)."""

    def __init__(
        self,
        suite: str,
        task_id: int,
        *,
        seed: int,
        image_size: tuple[int, int],
        max_steps: int,
        num_steps_wait: int,
        raw_actions: bool = False,
        lerobot: bool = False,
    ):
        self.sim, self.task, self.init_states = make_sim(suite, task_id, seed)
        self.image_size, self.max_steps, self.num_steps_wait = image_size, max_steps, num_steps_wait
        self.raw_actions, self.lerobot, self.seed = raw_actions, lerobot, seed
        self.t = 0
        # LeRobot's `_make_envs_task` resets once on construction; without it, scenes with articulated fixtures
        # (drawers, stove, microwave: libero_spatial 4, libero_10 3 / 8 / 9) start from other fixture and object poses
        if lerobot:
            self.sim.reset()

    def reset(self, trial: int | None) -> dict[str, Any]:
        """Start episode `trial` from its init state, then let objects settle with `num_steps_wait` no-ops. With
        `lerobot`, LeRobot v0.4.0's `LiberoEnv.reset` (batch size 1) instead: the env seeded with seed + trial (None:
        unseeded, its reset on success), init state 0 set *before* `reset`, which then samples new fixture placements:
        the init states go unused."""
        if self.lerobot:
            self.sim.seed(None if trial is None else self.seed + trial)
            self.sim.set_init_state(self.init_states[0])
            obs = self.sim.reset()
        else:
            self.sim.reset()
            obs = self.sim.set_init_state(self.init_states[trial])
        for _ in range(self.num_steps_wait):
            obs, _, _, _ = self.sim.step(DUMMY_ACTION)
        self.t = 0
        return canonical_obs(obs, self.image_size)

    def step(self, actions: Any) -> tuple[dict[str, Any], bool, int]:
        """Execute canonical `actions` [n, 7] until success or `max_steps` policy steps -> obs, success, policy steps
        so far in the episode (the episode is over on success or at `max_steps`). With `raw_actions`, `actions` are
        LIBERO env actions as lists of floats, sent unchanged (openpi's eval: its policy's float64 actions, gripper
        continuous, -1 open / +1 close); with `lerobot` as float32 arrays (its policies' dtype), done also on
        `check_success()`, and then an unseeded reset as LeRobot's `LiberoEnv.step` does: in scenes with articulated
        fixtures it changes where the next episode starts."""
        done = False
        for a in actions if self.raw_actions else (a.tolist() for a in env_action(actions)):
            obs, _, done, _ = self.sim.step(np.asarray(a, dtype=np.float32) if self.lerobot else a)
            done = done or (self.lerobot and self.sim.check_success())
            self.t += 1
            if done or self.t >= self.max_steps:
                break
        out = canonical_obs(obs, self.image_size), bool(done), self.t
        if self.lerobot and done:
            self.reset(None)
        return out

    def close(self) -> None:
        self.sim.close()


def serve() -> None:
    """Worker loop: pickled `(method, kwargs)` on stdin, pickled reply on stdout. `"make"` (re)builds the `LiberoEnv`
    and replies with its instruction; other methods are called on it."""
    replies = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)  # LIBERO and robosuite print to stdout: keep the original stdout for replies only
    env = None
    while True:
        try:
            method, kwargs = pickle.load(sys.stdin.buffer)
        except EOFError:
            return
        if method == "make":
            if env is not None:
                env.close()
            env = LiberoEnv(**kwargs)
            reply = env.task
        else:
            reply = getattr(env, method)(**kwargs)
        pickle.dump(reply, replies)
        replies.flush()


if __name__ == "__main__":
    serve()
