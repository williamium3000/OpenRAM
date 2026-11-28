"""StarVLA closed-loop LIBERO parity (docs/models/starvla.md): StarVLA's own LIBERO eval (its client
examples/LIBERO/eval_files/eval_libero.py @ f18fbc2, unchanged, in envs/starvla_libero) against its own server
(deployment/model_server, `--use_bf16`) whose policy is wrapped to record every call, vs ours
(scripts/eval_libero.py's StarVLA loader and `openram.eval.libero.evaluate` with the same protocol, one env worker so
that calls come in the reference's order). Both sides render with EGL without MSAA (scripts/parity/no_msaa).

  serve <dir> --port P       reference server (envs/starvla_ref), recording each call to <dir>/ref_calls/
  ours --out ours.pt ...     our eval, recording each call (sha1 of the two 224x224 inputs, prompt, normalized chunk)
  compare --ref <dir> --ours ours.pt   call by call (images, prompt, the float32 chunk) and episode by episode
The reference side runs via scripts/parity/starvla_closed_loop.sh.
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
REF = OPENRAM / "third_party/starVLA/f18fbc2"
RUN = OPENRAM / "models/StarVLA/Qwen3-VL-OFT-LIBERO-4in1"
BASE = OPENRAM / "models/Qwen/Qwen3-VL-4B-Instruct"


def sha1(a: np.ndarray) -> str:
    return hashlib.sha1(np.ascontiguousarray(a)).hexdigest()


def serve(args: argparse.Namespace) -> None:
    os.chdir(REF)
    sys.path.insert(0, str(REF))
    from deployment.model_server.tools.websocket_policy_server import WebsocketPolicyServer
    from starVLA.model.framework.base_framework import baseframework

    out = Path(args.dir) / "ref_calls"
    out.mkdir(parents=True, exist_ok=True)
    ckpt = next((RUN / "checkpoints").glob("steps_*_pytorch_model.pt"))
    vla = baseframework.from_pretrained(str(ckpt)).to(torch.bfloat16).to("cuda").eval()  # server_policy.py --use_bf16

    class Recorder:
        n = 0

        def predict_action(self, **msg: Any) -> dict:
            result = vla.predict_action(**msg)
            ex = msg["examples"][0]
            torch.save({"sha1": [sha1(np.asarray(im)) for im in ex["image"]], "lang": ex["lang"],
                        "normalized": result["normalized_actions"]}, out / f"{Recorder.n:06d}.pt")  # fmt: skip
            Recorder.n += 1
            return result

    WebsocketPolicyServer(policy=Recorder(), host="0.0.0.0", port=args.port, idle_timeout=-1,
                          metadata={"env": "simpler_env"}).serve_forever()  # fmt: skip


class Recording:
    """Wraps our processor: records each inference call's model inputs (the resized views) and normalized chunk."""

    def __init__(self, inner: Any):
        self.inner, self.calls = inner, []

    def __call__(self, samples: list[dict[str, Any]], mode: str) -> dict[str, torch.Tensor]:
        s = samples[0]
        views = [self.inner.resize(s[f"observation.images.{c}"][-1].cpu()).numpy() for c in self.inner.config.cameras]
        self.calls.append({"sha1": [sha1(v) for v in views], "lang": s["task"], "episode": s["meta.episode"]})
        return self.inner(samples, mode)

    def postprocess_actions(self, actions: torch.Tensor, samples: list[dict[str, Any]]) -> torch.Tensor:
        self.calls[-1]["normalized"] = actions.cpu().numpy()
        return self.inner.postprocess_actions(actions, samples)


def ours(args: argparse.Namespace) -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from eval_libero import load_starvla  # pyright: ignore[reportMissingImports]

    from openram.eval import libero

    policy, processor, _ = load_starvla(str(RUN), str(BASE))
    rec = Recording(processor)
    tasks = [(s, i) for s in args.suites for i in range(libero.SUITES[s][0])]
    run_dir = Path(args.out).with_suffix("")
    libero.evaluate(policy, rec, tasks=tasks, num_trials=args.num_trials, seed=libero.OPENPI_SEED, replan_steps=8,
                    image_size=(256, 256), num_workers=1, python=str(OPENRAM / "envs/starvla_libero/bin/sim-python"),
                    run_dir=run_dir, params={}, num_steps_wait=libero.OPENPI_STEPS_WAIT,
                    max_steps=libero.OPENPI_MAX_STEPS)  # fmt: skip
    episodes = [json.loads(x) for x in (run_dir / "metrics.jsonl").read_text().splitlines()]
    torch.save({"calls": rec.calls, "episodes": episodes}, args.out)


def compare(args: argparse.Namespace) -> None:
    mine = torch.load(args.ours, weights_only=False)
    ref_files = sorted((args.ref / "ref_calls").glob("*.pt"))
    same_calls, first_diff = 0, None
    for i, (f, c) in enumerate(zip(ref_files, mine["calls"], strict=False)):
        r = torch.load(f, weights_only=False)
        ok = (r["sha1"] == c["sha1"] and r["lang"] == c["lang"] and r["normalized"].dtype == c["normalized"].dtype
              and np.array_equal(r["normalized"], c["normalized"]))  # fmt: skip
        same_calls += ok
        if not ok and first_diff is None:
            first_diff = (i, c["episode"], r["sha1"] == c["sha1"], r["lang"] == c["lang"])
    ref_eps = []  # eval_libero.py logs "Success: <bool>" per episode, suites in order
    for suite in dict.fromkeys(e["suite"] for e in mine["episodes"]):
        ref_eps += [
            x == "True" for x in re.findall(r"Success: (True|False)", (args.ref / f"ref_{suite}.log").read_text())
        ]
    our_eps = [e["success"] for e in mine["episodes"]]  # one worker: the reference's order
    print(f"calls: {same_calls} / {len(mine['calls'])} identical (reference recorded {len(ref_files)}); first "
          f"difference (call, episode, images same, prompt same): {first_diff}")  # fmt: skip
    same_eps = sum(a == b for a, b in zip(ref_eps, our_eps, strict=False))
    print(f"episodes: {same_eps} / {len(our_eps)} same outcome; "
          f"successes ref {sum(ref_eps)} / {len(ref_eps)}, ours {sum(our_eps)} / {len(our_eps)}")  # fmt: skip
    ok = len(ref_files) == len(mine["calls"]) == same_calls and len(ref_eps) == len(our_eps) == same_eps
    print("CLOSED_LOOP_PASS" if ok else "CLOSED_LOOP_FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["serve", "ours", "compare"])
    ap.add_argument("dir", nargs="?")
    ap.add_argument("--port", type=int, default=5694)
    ap.add_argument("--out")
    ap.add_argument("--suites", nargs="+", default=["libero_spatial", "libero_object", "libero_goal", "libero_10"])
    ap.add_argument("--num-trials", type=int, default=2)
    ap.add_argument("--ref", type=Path)
    ap.add_argument("--ours")
    a = ap.parse_args()
    {"serve": serve, "ours": ours, "compare": compare}[a.cmd](a)
