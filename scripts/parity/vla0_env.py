"""Our LIBERO env adapter vs the VLA-0 reference's env, on the reference's own rollouts.

Replays the env actions recorded by `vla0_ref_dump.py` (per episode: 10 settle no-ops, then the executed policy
actions) through `openram.envs.libero.LiberoEnv` (seed 7, 10 settle steps, 256x256, raw actions; the episodes of a
task one after another in one env, like one reference process) and compares, at every policy call, the raw agentview /
wrist renders (sha1 of the env's arrays: our canonical images flipped back), then success and policy steps. Run with
the reference's simulator packages and MSAA off (as the dump):
  CUDA_VISIBLE_DEVICES=0 PYTHONPATH=$HOME/openram/repo/scripts/parity/no_msaa:$HOME/openram/repo \\
    ~/openram/envs/vla0_ref/bin/sim-python scripts/parity/vla0_env.py ~/openram/runs/vla0_fix/ref
"""

import hashlib
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from openram.envs.libero import LiberoEnv

MAX_STEPS = {"libero_spatial": 220, "libero_object": 280, "libero_goal": 300, "libero_10": 520}


def sha(a: np.ndarray) -> str:
    return hashlib.sha1(np.ascontiguousarray(a[::-1, ::-1]).tobytes()).hexdigest()  # back to the env's orientation


def main():
    tasks = defaultdict(list)
    for f in sorted(Path(sys.argv[1]).glob("*.pt")):
        ep = torch.load(f, weights_only=False)
        tasks[(ep["suite"], ep["task_id"])].append(ep)
    total = same = 0
    for (suite, task_id), eps in sorted(tasks.items()):
        env = LiberoEnv(suite, task_id, seed=7, image_size=(256, 256), max_steps=MAX_STEPS[suite], num_steps_wait=10,
                        raw_actions=True)  # fmt: skip
        for ep in sorted(eps, key=lambda e: e["episode"]):
            assert all(a == [0.0] * 6 + [-1.0] for a in ep["env_actions"][:10])
            obs = env.reset(ep["episode"])
            first, success, steps = None, False, 0
            for k, call in enumerate(ep["calls"]):
                ok = (sha(obs["observation.images.image"][0]) == call["agentview_sha"]
                      and sha(obs["observation.images.wrist_image"][0]) == call["wrist_sha"])  # fmt: skip
                if not ok and first is None:
                    first = k
                obs, success, steps = env.step([ep["env_actions"][10 + k]])
            match = first is None and success == ep["success"] and steps == ep["steps"]
            total, same = total + 1, same + match
            print(f"{suite} {task_id} {ep['episode']}: renders identical at {len(ep['calls'])} calls"
                  if first is None else f"{suite} {task_id} {ep['episode']}: first render difference at call {first}",
                  f"success {success}/{ep['success']} steps {steps}/{ep['steps']}", flush=True)  # fmt: skip
        env.close()
    print(f"episodes identical: {same}/{total}")


if __name__ == "__main__":
    main()
