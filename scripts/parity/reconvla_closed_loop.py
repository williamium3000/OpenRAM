"""Closed-loop ReconVLA parity on CALVIN: our eval (openram policy + processor + CALVIN env adapter, one env worker)
vs the reference client + server (scripts/parity/reconvla_closed_loop.sh ref, which records every server call).

`ours` runs the same chains with the reference protocol (500 env steps per subtask) and records, per policy call, the
observation (static / gripper renders, float64 robot_obs, instruction) and the float64 actions returned. `compare`
aligns the two call streams and reports, per call, any difference (the first divergence fully), then both results.
From ~/openram/repo (openram env):
  CUDA_VISIBLE_DEVICES=3 python scripts/parity/reconvla_closed_loop.py ours --num-sequences 20 --out DIR/ours.pt
  python scripts/parity/reconvla_closed_loop.py compare --dir DIR
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # scripts/: eval_calvin
from eval_calvin import PROTOCOLS, QUESTIONS, SIM_PYTHON, load, parser

from openram.eval import calvin


class Recorder:
    """The processor, recording each call's observation and the actions returned for it."""

    def __init__(self, processor):
        self.processor, self.calls = processor, []

    def __call__(self, samples, mode):
        s = samples[0]
        self.calls.append({"static": s["observation.images.static"][0], "gripper": s["observation.images.gripper"][0],
                           "robot_obs": s["observation.state"][0], "instruction": s["task"]})  # fmt: skip
        return self.processor(samples, mode)

    def postprocess_actions(self, actions, samples):
        out = self.processor.postprocess_actions(actions, samples)
        self.calls[-1]["actions"] = out[0].flatten().clone()
        return out


def ours(args) -> None:
    os.environ.setdefault("EGL_VISIBLE_DEVICES", os.environ.get("CUDA_VISIBLE_DEVICES", "0"))
    run_dir = args.out.parent / "ours_run"
    policy, processor, params = load(run_dir)
    recorder = Recorder(processor)
    chains = [(s, t) for s, t in json.loads(QUESTIONS.read_text())[: args.num_sequences]]
    result = calvin.evaluate(policy, recorder, chains=chains, max_steps=PROTOCOLS["reconvla"][1],
                             dataset=parser().get_default("dataset"), num_workers=1, python=SIM_PYTHON,
                             run_dir=run_dir, params=params)  # fmt: skip
    torch.save({"calls": recorder.calls, "result": result}, args.out)
    print(json.dumps({k: result[k] for k in ("chains", "success_rate", "avg_len")}))


def compare(args) -> None:
    ref = [torch.load(f) for f in sorted((args.dir / "ref_calls").glob("*.pt"))]
    mine = torch.load(args.dir / "ours.pt")
    calls = mine["calls"]
    print(f"calls: ref {len(ref)}, ours {len(calls)}")
    first, differing = None, 0
    for i, (r, o) in enumerate(zip(ref, calls, strict=False)):
        ref_actions = torch.zeros(35, dtype=torch.float64)
        ref_actions[: min(35, len(r["actions"]))] = r["actions"][:35]
        diff = [k for k, a, b in (("static", r["static"], o["static"]), ("gripper", r["gripper"], o["gripper"]),
                                  ("robot_obs", r["robot_obs"], o["robot_obs"]), ("actions", ref_actions, o["actions"]))
                if a.shape != b.shape or not torch.equal(a, b)]  # fmt: skip
        if r["instruction"] != o["instruction"]:
            diff.append("instruction")
        if diff:
            differing += 1
            first = first if first is not None else (i, diff)
    print(f"calls with any difference: {differing}; first: {first}")
    log = next((args.dir / "ref_log" / "results").glob("*.jsonl"))
    print("ref client:", json.loads(log.read_text())["messages"][:7])
    print("ours:", {k: mine["result"][k] for k in ("chains", "success_rate", "avg_len")})


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    o = sub.add_parser("ours")
    o.add_argument("--num-sequences", type=int, required=True)
    o.add_argument("--out", type=Path, required=True)
    c = sub.add_parser("compare")
    c.add_argument("--dir", type=Path, required=True)
    args = ap.parse_args()
    {"ours": ours, "compare": compare}[args.cmd](args)


if __name__ == "__main__":
    main()
