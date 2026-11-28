"""Is LIBERO rendering bit-reproducible? Runs the reference env construction (`get_libero_env`, seed 42), resets to
init states 0..inits-1, 30 no-ops each, then a fixed random action sequence, and stores per-step camera images and
sim state. `--repeats` envs run one after another in this process; run the script twice to compare across processes.
The renderer is the launcher's (MUJOCO_GL=egl by default, or osmesa):
  CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. [MUJOCO_GL=osmesa] ~/openram/envs/libero/bin/sim-python \
      scripts/parity/libero_render.py --out run_a.pt [--compare run_b.pt]
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import torch

TASKS = [("libero_spatial", 0), ("libero_object", 3), ("libero_goal", 7), ("libero_10", 9)]


def rollout(ref, benchmark, get_libero_path, suite: str, task_id: int, inits: int, steps: int) -> dict:
    task = benchmark.get_benchmark_dict()[suite]().get_task(task_id)
    init = torch.load(
        os.path.join(get_libero_path("init_states"), task.problem_folder, task.init_states_file), weights_only=False
    )
    env, _ = ref.get_libero_env(task, ref.LIBERO_ENV_RESOLUTION, 42)
    rec: dict[str, list] = {"agentview": [], "wrist": [], "state": [], "seconds": []}
    for i in range(inits):
        env.reset()
        obs = env.set_init_state(init[i])
        for _ in range(30):
            obs, *_ = env.step(ref.get_libero_dummy_action())
        rng = np.random.default_rng(i)
        for _ in range(steps):
            a = rng.uniform(-1, 1, 7)
            a[-1] = np.sign(a[-1])
            t = time.perf_counter()
            obs, *_ = env.step(a.tolist())  # physics + both cameras
            rec["seconds"].append(time.perf_counter() - t)
            rec["agentview"].append(obs["agentview_image"].copy())
            rec["wrist"].append(obs["robot0_eye_in_hand_image"].copy())
            rec["state"].append(env.env.sim.get_state().flatten())
    env.close()
    return {k: np.stack(v) for k, v in rec.items()}


def rerender(ref, benchmark, get_libero_path) -> None:
    """Same sim state rendered 8 times per GL context, in 3 contexts one after another."""
    task = benchmark.get_benchmark_dict()["libero_goal"]().get_task(7)
    init = torch.load(
        os.path.join(get_libero_path("init_states"), task.problem_folder, task.init_states_file), weights_only=False
    )
    first = None
    for k in range(3):
        env, _ = ref.get_libero_env(task, ref.LIBERO_ENV_RESOLUTION, 42)
        env.reset()
        env.set_init_state(init[0])
        sim = env.env.sim
        t = time.perf_counter()
        frames = [sim.render(256, 256, camera_name=c) for _ in range(8) for c in ("agentview", "robot0_eye_in_hand")]
        per_frame = (time.perf_counter() - t) / len(frames)
        same = all(np.array_equal(f, frames[i % 2]) for i, f in enumerate(frames))
        first = first or frames[:2]
        across = [int(np.abs(a.astype(int) - b.astype(int)).max()) for a, b in zip(first, frames[:2], strict=True)]
        q = sim.model.vis.quality
        print(f"context {k}: 8 renders identical {same}; max diff vs context 0 {across}; "
              f"offsamples {q.offsamples} shadowsize {q.shadowsize}; {1000 * per_frame:.1f} ms / 256x256 frame", flush=True)  # fmt: skip
        env.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--compare")
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--inits", type=int, default=3)
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--rerender", action="store_true", help="only: render one state repeatedly, per context")
    ap.add_argument("--repo", default="FastWAM", help="whose experiments/libero/libero_utils.py (FastWAM or ImageWAM)")
    args = ap.parse_args()
    root = f"{os.environ['OPENRAM_ROOT']}/third_party/{args.repo}"
    sys.path[:0] = [root, f"{root}/experiments/libero"]
    from experiments.libero import libero_utils as ref
    from libero.libero import benchmark, get_libero_path

    if args.rerender:
        rerender(ref, benchmark, get_libero_path)
        return
    runs = [
        {t: rollout(ref, benchmark, get_libero_path, *t, args.inits, args.steps) for t in TASKS}
        for _ in range(args.repeats)
    ]
    torch.save(runs, args.out)
    step = np.median(np.concatenate([r[t]["seconds"] for r in runs for t in TASKS]))
    print(f"MUJOCO_GL={os.environ.get('MUJOCO_GL')}: median {1000 * step:.1f} ms per env step (physics + 2 cameras)")
    others = [("same process, repeat", runs[0], r) for r in runs[1:]]
    if args.compare:
        others += [("other process", runs[0], torch.load(args.compare, weights_only=False)[0])]
    for name, a, b in others:
        for t in TASKS:
            for k in ("agentview", "wrist", "state"):
                d = np.abs(a[t][k].astype(np.float64) - b[t][k].astype(np.float64))
                first = np.argmax(d.reshape(len(d), -1).max(1) > 0) if d.max() > 0 else -1
                print(f"{name:22s} {t[0]:15s} {k:9s} max {d.max():.3g} first differing step {first} "
                      f"frac {(d > 0).mean():.2e}")  # fmt: skip


if __name__ == "__main__":
    main()
