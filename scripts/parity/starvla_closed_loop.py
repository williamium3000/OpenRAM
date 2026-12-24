"""StarVLA closed-loop LIBERO parity (docs/models/starvla.md): StarVLA's own LIBERO eval (its client
examples/LIBERO/eval_files/eval_libero.py @ f18fbc2, unchanged, in envs/starvla_libero) against its own server
(deployment/model_server @ f18fbc2, `--use_bf16`; the framework @ STARVLA_REF, default f18fbc2) whose policy is wrapped to record every call, vs ours
(scripts/eval_libero.py's StarVLA loader and `openram.eval.libero.evaluate` with the same protocol, one env worker so
that calls come in the reference's order). Both sides render with EGL without MSAA (scripts/parity/no_msaa).

  serve <dir> --port P       reference server (envs/starvla_ref), recording each call to <dir>/ref_calls/
  ours --out ours.pt ...     our eval, recording each call (sha1 of the two 224x224 inputs, prompt, normalized chunk)
  compare --ref <dir> --ours ours.pt   call by call (images, prompt, the float32 chunk) and episode by episode
The reference side runs via scripts/parity/starvla_closed_loop.sh. WanOFT: STARVLA_RUN=WM4A-Wan2d2-OFT-LIBERO-4in1
STARVLA_REF=36f7c19, PYTHONPATH=~/openram/envs/diffusers_0.37.1 for the server, STARVLA_BASE=<Wan2.2-TI2V-5B-Diffusers>
(an absolute path) for ours.
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

OPENRAM = Path(os.path.expanduser("~/openram"))
# the released run, the starVLA commit before its upload, its base VLM (docs/models/starvla.md)
REF = OPENRAM / "third_party/starVLA" / os.environ.get("STARVLA_REF", "f18fbc2")
RUN = OPENRAM / "models/StarVLA" / os.environ.get("STARVLA_RUN", "Qwen3-VL-OFT-LIBERO-4in1")
BASE = OPENRAM / "models/Qwen" / os.environ.get("STARVLA_BASE", "Qwen3-VL-4B-Instruct")
CLIENT = (
    OPENRAM / "third_party/starVLA/f18fbc2"
)  # every run's LIBERO client / server tooling (min / max un-normalization)


def purge(*packages: str) -> None:
    """Forget the imported modules of these top-level packages (the starVLA checkouts share package names)."""
    for name in [n for n in sys.modules if n.split(".")[0] in packages]:
        del sys.modules[name]


def reference_predict(vla: Any, images: list, lang: str) -> dict:
    """REF's `predict_action` for one observation, in either signature: f18fbc2 `examples=[{"image", "lang"}]`;
    2318d9d `batch_images` / `instructions`, given the PIL images f18fbc2's `to_pil_preserve` makes of the arrays."""
    from PIL import Image

    if "examples" in inspect.signature(vla.predict_action).parameters:
        return vla.predict_action(examples=[{"image": images, "lang": lang}])
    pil = [im if isinstance(im, Image.Image) else Image.fromarray(np.asarray(im)) for im in images]
    return vla.predict_action(batch_images=[pil], instructions=[lang])


def sha1(a: np.ndarray) -> str:
    return hashlib.sha1(np.ascontiguousarray(a)).hexdigest()


def serve(args: argparse.Namespace) -> None:
    sys.path.insert(0, str(CLIENT))
    from deployment.model_server.tools.websocket_policy_server import WebsocketPolicyServer

    sys.path.remove(str(CLIENT))
    purge("starVLA", "examples", "deployment")
    os.chdir(REF)
    sys.path.insert(0, str(REF))
    from starVLA.model.framework.base_framework import baseframework

    out = Path(args.dir) / "ref_calls"
    out.mkdir(parents=True, exist_ok=True)
    ckpt = next((RUN / "checkpoints").glob("steps_*_pytorch_model.pt"))
    vla = baseframework.from_pretrained(str(ckpt)).to(torch.bfloat16).to("cuda").eval()  # server_policy.py --use_bf16
    if "diffusers" in sys.modules:  # WanOFT: 0.37.1, the run's (PYTHONPATH=envs/diffusers_0.37.1)
        print(f"diffusers {sys.modules['diffusers'].__version__}", flush=True)
    if args.no_offload:  # WM4A's `build_inputs` moves UMT5 and the VAE to the GPU and back to the CPU on every call:
        for m in (vla.backbone.text_encoder, vla.backbone.vae):  # copies only (no arithmetic), ~15 s per call
            m.to = lambda *a, _m=m, **k: _m
    # the flow heads draw noise from the global CUDA RNG, which the reference never seeds (a random seed per process):
    # seeded as ours (`device_noise`: the eval seed) for parity
    torch.cuda.manual_seed(args.seed)

    class Recorder:
        n = 0

        def predict_action(self, **msg: Any) -> dict:
            ex = msg["examples"][0]
            result = reference_predict(vla, ex["image"], ex["lang"])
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
        # QwenFast: the generated ids, decoded (the reference server records the decoded chunk)
        fast = self.inner.config.head == "fast"
        self.calls[-1]["normalized"] = self.inner.decode_fast(actions) if fast else actions.cpu().numpy()
        return self.inner.postprocess_actions(actions, samples)


def ours(args: argparse.Namespace) -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from eval_libero import load_starvla  # pyright: ignore[reportMissingImports]

    from openram.eval import libero

    policy, processor, _ = load_starvla(str(RUN), str(BASE), str(OPENRAM / "models/physical-intelligence/fast"))
    rec = Recording(processor)
    tasks = [(s, i) for s in args.suites for i in range(libero.SUITES[s][0])]
    run_dir = Path(args.out).with_suffix("")
    libero.evaluate(policy, rec, tasks=tasks, num_trials=args.num_trials, seed=libero.OPENPI_SEED, replan_steps=8,
                    image_size=(256, 256), num_workers=1, python=str(OPENRAM / "envs/starvla_libero/bin/sim-python"),
                    run_dir=run_dir, params={}, num_steps_wait=libero.OPENPI_STEPS_WAIT,
                    max_steps=libero.OPENPI_MAX_STEPS, device_noise=True)  # fmt: skip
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
    ap.add_argument("--seed", type=int, default=7)  # = openram.eval.libero.OPENPI_SEED
    ap.add_argument("--no-offload", action="store_true", help="serve: keep WM4A's UMT5 / VAE on the GPU")
    ap.add_argument("--out")
    ap.add_argument("--suites", nargs="+", default=["libero_spatial", "libero_object", "libero_goal", "libero_10"])
    ap.add_argument("--num-trials", type=int, default=2)
    ap.add_argument("--ref", type=Path)
    ap.add_argument("--ours")
    a = ap.parse_args()
    {"serve": serve, "ours": ours, "compare": compare}[a.cmd](a)
