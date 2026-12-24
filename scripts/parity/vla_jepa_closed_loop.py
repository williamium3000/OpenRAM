"""VLA-JEPA closed-loop LIBERO parity (docs/models/vla_jepa.md): VLA-JEPA's own LIBERO eval (its client
examples/LIBERO/eval_libero.py @ ec90777, unchanged, in envs/starvla_libero) against its own server whose policy is
wrapped to record every call, vs ours (scripts/eval_libero.py's `load_vla_jepa` and `openram.eval.libero.evaluate`
with the same protocol, one env worker so that calls come in the reference's order). Both sides render with EGL
without MSAA (scripts/parity/no_msaa). The reference side runs via scripts/parity/vla_jepa_closed_loop.sh.

  serve <dir> --port P       reference server (envs/vlajepa_ref), recording each call to <dir>/ref_calls/
  ours --out ours.pt ...     our eval, recording each call (sha1 of the two 224 views, prompt, state, chunk)
  compare --ref <dir> --ours ours.pt   call by call and episode by episode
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
REF = OPENRAM / "third_party/jepa/VLA-JEPA"
RUN = OPENRAM / "models/ginwind/VLA-JEPA/LIBERO"
CONVERTED = OPENRAM / "models/converted/vla_jepa_libero"
QWEN = OPENRAM / "models/Qwen/Qwen3-VL-2B-Instruct"
VJEPA = OPENRAM / "models/facebook/vjepa2-vitl-fpc64-256"
# the client's own limits (eval_libero.py:95-101): libero_spatial is 250, not openpi's 220
MAX_STEPS = {"libero_spatial": 250, "libero_object": 280, "libero_goal": 300, "libero_10": 520}


def sha1(a: np.ndarray) -> str:
    return hashlib.sha1(np.ascontiguousarray(a)).hexdigest()


def patched_run(out: Path) -> Path:
    """The released run with the VLM / encoder paths patched to this machine (the client also reads it for the
    un-normalization statistics and the chunk size)."""
    import shutil

    from omegaconf import OmegaConf

    run = out / "ref_run"
    (run / "checkpoints").mkdir(parents=True, exist_ok=True)
    cfg = OmegaConf.load(str(RUN / "config.yaml"))
    cfg.framework.qwenvl.base_vlm = str(QWEN)
    cfg.framework.vj2_model.base_encoder = str(VJEPA)
    OmegaConf.save(cfg, str(run / "config.yaml"))
    shutil.copy(RUN / "dataset_statistics.json", run / "dataset_statistics.json")
    ckpt = run / "checkpoints" / "VLA-JEPA-LIBERO.pt"
    if not ckpt.exists():
        ckpt.symlink_to(RUN / "checkpoints" / "VLA-JEPA-LIBERO.pt")
    return ckpt


def serve(args: argparse.Namespace) -> None:
    os.chdir(REF)
    sys.path.insert(0, str(REF))
    from deployment.model_server.tools.websocket_policy_server import WebsocketPolicyServer
    from starVLA.model.framework.base_framework import baseframework

    out = Path(args.dir) / "ref_calls"
    out.mkdir(parents=True, exist_ok=True)
    ckpt = patched_run(Path(args.dir))
    vla = baseframework.from_pretrained(str(ckpt)).to(torch.bfloat16).to("cuda").eval()  # eval_libero.sh --use_bf16
    # predict_action draws the flow noise from the global CUDA RNG, which the reference never seeds (a random seed
    # per process): seeded as ours (`device_noise`: the eval seed) for parity
    torch.cuda.manual_seed(args.seed)

    class Recorder:
        n = 0

        def predict_action(self, **msg: Any) -> dict:
            images, lang = msg["batch_images"][0], msg["instructions"][0]
            state = np.asarray(msg["state"]) if msg.get("state") is not None else None
            result = vla.predict_action(batch_images=[images], instructions=[lang], state=state)
            torch.save({"sha1": [sha1(np.asarray(im)) for im in images], "lang": lang, "state": state,
                        "normalized": result["normalized_actions"]}, out / f"{Recorder.n:06d}.pt")  # fmt: skip
            Recorder.n += 1
            return result

    server = WebsocketPolicyServer(policy=Recorder(), host="0.0.0.0", port=args.port, metadata={"env": "simpler_env"})
    print("server listening", flush=True)  # the fork's server logs nothing on start; the client retries connecting
    server.serve_forever()


class Recording:
    """Wraps our processor: records each inference call's model inputs (the client-resized views, the state) and
    normalized chunk."""

    def __init__(self, inner: Any):
        self.inner, self.calls = inner, []

    def __call__(self, samples: list[dict[str, Any]], mode: str) -> dict[str, Any]:
        import cv2

        s, size = samples[0], self.inner.config.image_size
        views = [
            cv2.resize(s[f"observation.images.{c}"][-1].cpu().numpy(), (size, size), interpolation=cv2.INTER_AREA)
            for c in self.inner.config.cameras
        ]
        # the state as the model consumes it: float64, rebuilt from `meta.robot_states`
        self.calls.append({"sha1": [sha1(v) for v in views], "lang": s["task"], "episode": s["meta.episode"],
                           "state": self.inner._state(s)[None]})  # fmt: skip
        return self.inner(samples, mode)

    def postprocess_actions(self, actions: torch.Tensor, samples: list[dict[str, Any]]) -> torch.Tensor:
        self.calls[-1]["normalized"] = actions.cpu().numpy()
        return self.inner.postprocess_actions(actions, samples)


def ours(args: argparse.Namespace) -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from eval_libero import load_vla_jepa  # pyright: ignore[reportMissingImports]

    from openram.eval import libero

    policy, processor, _ = load_vla_jepa(str(CONVERTED))
    rec = Recording(processor)
    tasks = [(s, i) for s in args.suites for i in range(libero.SUITES[s][0])]
    run_dir = Path(args.out).with_suffix("")
    libero.evaluate(policy, rec, tasks=tasks, num_trials=args.num_trials, seed=libero.OPENPI_SEED, replan_steps=7,
                    image_size=(256, 256), num_workers=1, python=str(OPENRAM / "envs/starvla_libero/bin/sim-python"),
                    run_dir=run_dir, params={}, num_steps_wait=libero.OPENPI_STEPS_WAIT,
                    max_steps=MAX_STEPS, device_noise=True)  # fmt: skip
    episodes = [json.loads(x) for x in (run_dir / "metrics.jsonl").read_text().splitlines()]
    torch.save({"calls": rec.calls, "episodes": episodes}, args.out)


def compare(args: argparse.Namespace) -> None:
    mine = torch.load(args.ours, weights_only=False)
    ref_files = sorted((args.ref / "ref_calls").glob("*.pt"))
    same_calls, first_diff = 0, None
    for i, (f, c) in enumerate(zip(ref_files, mine["calls"], strict=False)):
        r = torch.load(f, weights_only=False)
        # the client sends `[state]` of an already-batched [1, 8]: compare the 8 values ([1, 1, 8] vs our [1, 8])
        state_same = np.array_equal(np.asarray(r["state"], dtype=np.float64).ravel(),
                                    np.asarray(c["state"], dtype=np.float64).ravel())  # fmt: skip
        ok = (r["sha1"] == c["sha1"] and r["lang"] == c["lang"] and r["normalized"].dtype == c["normalized"].dtype
              and np.array_equal(r["normalized"], c["normalized"]) and state_same)  # fmt: skip
        same_calls += ok
        if not ok and first_diff is None:
            first_diff = (i, c["episode"], r["sha1"] == c["sha1"], r["lang"] == c["lang"], state_same)
    ref_eps = []  # eval_libero.py logs "Success: <bool>" per episode, suites in order
    for suite in dict.fromkeys(e["suite"] for e in mine["episodes"]):
        ref_eps += [
            x == "True" for x in re.findall(r"Success: (True|False)", (args.ref / f"ref_{suite}.log").read_text())
        ]
    our_eps = [e["success"] for e in mine["episodes"]]  # one worker: the reference's order
    print(f"calls: {same_calls} / {len(mine['calls'])} identical (reference recorded {len(ref_files)}); first "
          f"difference (call, episode, images same, prompt same, state same): {first_diff}")  # fmt: skip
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
    ap.add_argument("--port", type=int, default=5697)
    ap.add_argument("--seed", type=int, default=7)  # = openram.eval.libero.OPENPI_SEED
    ap.add_argument("--out")
    ap.add_argument("--suites", nargs="+", default=["libero_spatial", "libero_object", "libero_goal", "libero_10"])
    ap.add_argument("--num-trials", type=int, default=2)
    ap.add_argument("--ref", type=Path)
    ap.add_argument("--ours")
    a = ap.parse_args()
    {"serve": serve, "ours": ours, "compare": compare}[a.cmd](a)
