"""Diagnostic: the LIBERO scene after reset, LeRobot v0.4.0's `LiberoEnv` vs ours (`openram.envs.libero.LiberoEnv`,
`lerobot=True`), one process per side (each reset draws from the global numpy RNG). The SmolVLA full closed-loop eval
differed from the first frame of every trial of libero_spatial task 4 and libero_10 tasks 3 / 8 / 9 (state equal):
ours lacked the reset LeRobot's `_make_envs_task` does on construction (<host>, 2026-12-04: with it all identical).

  dump ref|ours --out x.pt [--tasks suite:id ...] [--trials N]
  diff a.pt b.pt        per task / trial: the sim state's differing joints, the agentview image
  PYTHONPATH=. CUDA_VISIBLE_DEVICES=0 ~/openram/envs/smolvla_ref/bin/sim-python scripts/parity/libero_reset_diff.py ...
"""

from __future__ import annotations

import argparse

import numpy as np
import torch

SEED = 1000
TASKS = ["libero_spatial:0", "libero_spatial:4", "libero_10:0", "libero_10:3", "libero_10:8", "libero_10:9"]


def scene(env) -> dict:
    """Sim state of the robosuite env under a LIBERO OffScreenRenderEnv, per joint qpos and the raw agentview frame."""
    sim = env.env.sim
    joints = {n: sim.data.get_joint_qpos(n).copy() for n in sim.model.joint_names}
    frame = env.env._get_observations(force_update=True)["agentview_image"].copy()
    return {"state": sim.get_state().flatten().copy(), "joints": joints, "frame": frame}


def dump(args: argparse.Namespace) -> None:
    out = {}
    for spec in args.tasks:
        suite, tid = spec.split(":")
        tid = int(tid)
        if args.side == "ref":
            from lerobot.envs.libero import LiberoEnv, _get_suite

            env = LiberoEnv(_get_suite(suite), tid, suite, obs_type="pixels_agent_pos")
            for trial in range(args.trials):
                env.reset(seed=SEED + trial)
                out[(spec, trial)] = scene(env._env)
            env.close()
        else:
            from openram.envs.libero import LiberoEnv

            env = LiberoEnv(suite, tid, seed=SEED, image_size=(256, 256), max_steps=1, num_steps_wait=10, lerobot=True)
            for trial in range(args.trials):
                env.reset(trial)
                out[(spec, trial)] = scene(env.sim)
            env.close()
    torch.save(out, args.out)


def diff(args: argparse.Namespace) -> None:
    a, b = torch.load(args.a, weights_only=False), torch.load(args.b, weights_only=False)
    for key in a:
        x, y = a[key], b[key]
        joints = [(n, float(np.abs(x["joints"][n] - y["joints"][n]).max())) for n in x["joints"]]
        joints = [(n, d) for n, d in joints if d > 0]
        frame = int((x["frame"] != y["frame"]).any(-1).sum())
        same = np.array_equal(x["state"], y["state"]) and frame == 0
        print(key, "IDENTICAL" if same else f"pixels differing {frame}; joints {joints}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["dump", "diff"])
    ap.add_argument("files", nargs="*")
    ap.add_argument("--out")
    ap.add_argument("--tasks", nargs="+", default=TASKS)
    ap.add_argument("--trials", type=int, default=2)
    a = ap.parse_args()
    if a.cmd == "diff":
        a.a, a.b = a.files
        diff(a)
    else:
        a.side = a.files[0]
        dump(a)
