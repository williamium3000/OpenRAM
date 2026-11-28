"""VLA-0 closed-loop parity: our eval (`openram.eval.libero.evaluate`, our policy / processor / env adapter, VLA-0's
protocol: `scripts/eval_libero.py --preset vla0`) vs the reference's own eval recorded by `vla0_ref_dump.py`, on the
same episodes, both eager with MSAA off. Records every env action our eval sends (at `postprocess_actions`, which sees
the episode) and compares, per episode, every action with the reference's (exact) and success / policy steps.
  ours:    CUDA_VISIBLE_DEVICES=0 PYTHONPATH=scripts/parity/no_msaa:. python scripts/parity/vla0_closed_loop.py ours \\
             --out ours.pt --tasks libero_spatial:0 libero_object:1 libero_goal:9 libero_10:0 --num-trials 5
  compare: python scripts/parity/vla0_closed_loop.py compare ours.pt ~/openram/runs/vla0_fix/ref
"""

import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
MODEL = os.path.expanduser("~/openram/models/ankgoyal/vla0-libero/model_last")


def ours(args) -> None:
    from eval_libero import load_vla0

    from openram.eval import libero

    policy, processor, params = load_vla0(MODEL)
    actions = defaultdict(list)
    post = processor.postprocess_actions

    def record(a, samples):
        out = post(a, samples)
        actions[samples[0]["meta.episode"]].append(out[0, 0].cpu().clone())
        return out

    processor.postprocess_actions = record
    tasks = [(s, int(i)) for s, i in (t.split(":") for t in args.tasks)]
    result = libero.evaluate(
        policy, processor, tasks=tasks, num_trials=args.num_trials, seed=libero.OPENPI_SEED, replan_steps=1,
        image_size=(256, 256), num_workers=len(tasks), python=f"{os.environ['OPENRAM_ROOT']}/envs/vla0_ref/bin/sim-python",
        run_dir=Path(args.out).parent / "ours_run", params=params, num_steps_wait=libero.OPENPI_STEPS_WAIT,
        max_steps=libero.OPENPI_MAX_STEPS, raw_actions=True, episodes_per_env=5,
    )  # fmt: skip
    torch.save({"actions": dict(actions), "result": result}, args.out)


def compare(args) -> None:
    mine = torch.load(args.ours, weights_only=False)
    lines = [json.loads(x) for x in (Path(args.ours).parent / "ours_run" / "metrics.jsonl").read_text().splitlines()]
    eps = {(e["suite"], e["task_id"], e["trial"]): e for e in lines}
    same = total = 0
    for f in sorted(Path(args.ref).glob("*.pt")):
        ref = torch.load(f, weights_only=False)
        key = (ref["suite"], ref["task_id"], ref["episode"])
        if key not in eps:
            continue
        a = mine["actions"][key]
        b = [torch.tensor(x, dtype=torch.float32) for x in ref["env_actions"][10:]]
        first = next((i for i, (x, y) in enumerate(zip(a, b, strict=False)) if not torch.equal(x, y)), None)
        ok = first is None and len(a) == len(b) and eps[key]["success"] == ref["success"]
        total, same = total + 1, same + ok
        print(f"{key}: ours {eps[key]['success']}/{eps[key]['steps']} ref {ref['success']}/{ref['steps']}",
              "identical actions" if first is None and len(a) == len(b) else f"first action difference at {first}")  # fmt: skip
    print(f"episodes identical: {same}/{total}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    o = sub.add_parser("ours")
    o.add_argument("--out", required=True)
    o.add_argument("--tasks", nargs="+", required=True)
    o.add_argument("--num-trials", type=int, default=5)
    c = sub.add_parser("compare")
    c.add_argument("ours")
    c.add_argument("ref")
    args = p.parse_args()
    {"ours": ours, "compare": compare}[args.cmd](args)
