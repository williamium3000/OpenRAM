"""π0.5 closed-loop LIBERO parity: openpi's own eval (examples/libero/main.py, unchanged, against
scripts/parity/pi05_ref.py's recording server: openpi's eager PyTorch policy given our eval's noise) vs ours
(scripts/eval_libero.py's π0.5 loader and `openram.eval.libero.evaluate` with openpi's settings, one env
worker so that the calls come in the reference's order). Both sides render with EGL without MSAA
(scripts/parity/no_msaa: MSAA resolves are not deterministic) in openpi's client env (envs/pi05_libero).

  ours --out ours.pt --suites .. --num-trials N   our eval, recording every policy call (image sha1s, prompt, the
                                                  float64 env actions of the whole chunk) and every episode
  compare --ref <dir> --ours ours.pt              call by call and episode by episode; <dir> holds ref_calls/ and
                                                  ref_<suite>.log (scripts/parity/pi05_closed_loop.sh)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

OPENRAM = Path(os.path.expanduser("~/openram"))


def sha1(a: np.ndarray) -> str:
    return hashlib.sha1(np.ascontiguousarray(a)).hexdigest()


class Recording:
    """Wraps a processor: records each inference call's inputs and returned env actions."""

    def __init__(self, inner: Any):
        self.inner, self.calls = inner, []

    def __call__(self, samples: list[dict[str, Any]], mode: str) -> dict[str, torch.Tensor]:
        s = samples[0]
        self.calls.append({"image": sha1(s["observation.images.image"][-1].numpy()),
                           "wrist_image": sha1(s["observation.images.wrist_image"][-1].numpy()),
                           "prompt": s["task"], "episode": s["meta.episode"]})  # fmt: skip
        return self.inner(samples, mode)

    def postprocess_actions(self, actions: torch.Tensor, samples: list[dict[str, Any]]) -> torch.Tensor:
        out = self.inner.postprocess_actions(actions, samples)
        self.calls[-1]["env_actions"] = out[0].cpu().numpy()
        return out


def ours(args: argparse.Namespace) -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from eval_libero import load_pi05  # pyright: ignore[reportMissingImports]

    from openram.eval import libero

    policy, processor, _ = load_pi05(str(OPENRAM / "models/openpi-assets/checkpoints/pi05_libero_pytorch"))
    rec = Recording(processor)
    tasks = [(s, i) for s in args.suites for i in range(libero.SUITES[s][0])]
    size = policy.config.vision.image_size
    run_dir = Path(args.out).with_suffix("")
    libero.evaluate(policy, rec, tasks=tasks, num_trials=args.num_trials, seed=libero.OPENPI_SEED, replan_steps=5,
                    image_size=(size, size), num_workers=1, python=str(OPENRAM / "envs/pi05_libero/bin/sim-python"),
                    run_dir=run_dir, params={}, num_steps_wait=libero.OPENPI_STEPS_WAIT,
                    max_steps=libero.OPENPI_MAX_STEPS, raw_actions=True)  # fmt: skip
    episodes = [json.loads(x) for x in (run_dir / "metrics.jsonl").read_text().splitlines()]
    torch.save({"calls": rec.calls, "episodes": episodes}, args.out)


def compare(args: argparse.Namespace) -> None:
    mine = torch.load(args.ours, weights_only=False)
    ref_files = sorted((args.ref / "ref_calls").glob("*.pt"))
    same_calls, first_diff = 0, None
    for i, (f, c) in enumerate(zip(ref_files, mine["calls"], strict=False)):
        r = torch.load(f, weights_only=False)
        ok = (r["sha1"]["observation/image"] == c["image"] and r["sha1"]["observation/wrist_image"] == c["wrist_image"]
              and str(r["obs"]["prompt"]) == c["prompt"] and r["env_actions"].dtype == c["env_actions"].dtype
              and np.array_equal(r["env_actions"], c["env_actions"]))  # fmt: skip
        same_calls += ok
        if not ok and first_diff is None:
            first_diff = (i, c["episode"])
    ref_eps = []  # main.py logs "Success: <bool>" per episode, suites in order
    for suite in dict.fromkeys(e["suite"] for e in mine["episodes"]):
        ref_eps += [
            x == "True" for x in re.findall(r"Success: (True|False)", (args.ref / f"ref_{suite}.log").read_text())
        ]
    our_eps = [e["success"] for e in mine["episodes"]]  # one worker: in the reference's order
    print(f"calls: {same_calls} / {len(mine['calls'])} identical (reference recorded {len(ref_files)}); first "
          f"difference: {first_diff}")  # fmt: skip
    print(f"episodes: {sum(a == b for a, b in zip(ref_eps, our_eps, strict=False))} / {len(our_eps)} same outcome; "
          f"successes ref {sum(ref_eps)} / {len(ref_eps)}, ours {sum(our_eps)} / {len(our_eps)}")  # fmt: skip


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["ours", "compare"])
    ap.add_argument("--out")
    ap.add_argument("--suites", nargs="+", default=["libero_spatial", "libero_object", "libero_goal", "libero_10"])
    ap.add_argument("--num-trials", type=int, default=2)
    ap.add_argument("--ref", type=Path)
    ap.add_argument("--ours")
    a = ap.parse_args()
    ours(a) if a.cmd == "ours" else compare(a)
