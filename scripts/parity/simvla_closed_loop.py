"""SimVLA closed-loop LIBERO parity (docs/models/simvla.md): SimVLA's own LIBERO client (evaluation/libero/
libero_client.py @32700d0, unchanged, in envs/simvla_libero) against its own server (serve_smolvlm_libero.py's
`infer` behind its websocket loop, wrapped to record every call, noise = a fresh CPU `torch.Generator(7)` draw per call
instead of its unseeded CUDA `torch.randn`), vs ours (scripts/eval_libero.py's SimVLA loader and
`openram.eval.libero.evaluate` with `--preset simvla`'s settings and the same noise, one env worker, tasks in the
client's order: the last task first). Both sides render with EGL without MSAA (scripts/parity/no_msaa).

  serve <dir> --port P [--native-noise]   reference server (envs/simvla_ref), recording each call to <dir>/ref_calls/
  ours --out ours.pt ...     our eval, recording each call (sha1 of the two 224x224 frames and the float32 state, the
                             prompt, the float32 actions [10, 7])
  compare --ref <dir> --ours ours.pt
The reference side runs via scripts/parity/simvla_closed_loop.sh.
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
REF = OPENRAM / "third_party/SimVLA/32700d0"
CKPT = OPENRAM / "models/YuankaiLuo/SimVLA-LIBERO"
SMOLVLM = OPENRAM / "models/HuggingFaceTB/SmolVLM-500M-Instruct"
SEED = 7


def sha1(a: Any) -> str:
    return hashlib.sha1(np.ascontiguousarray(a)).hexdigest()


def serve(args: argparse.Namespace) -> None:
    sys.path.insert(0, str(REF))
    sys.path.insert(0, str(REF / "evaluation/libero"))
    import asyncio

    import serve_smolvlm_libero as server  # pyright: ignore[reportMissingImports]
    from models.modeling_smolvlm_vla import SmolVLMVLA  # pyright: ignore[reportMissingImports]
    from models.processing_smolvlm_vla import SmolVLMVLAProcessor  # pyright: ignore[reportMissingImports]

    out = Path(args.dir) / "ref_calls"
    out.mkdir(parents=True, exist_ok=True)
    # server.load_model, with the local SmolVLM folder for the config's Hub id
    server.model = SmolVLMVLA.from_pretrained(str(CKPT), smolvlm_model_path=str(SMOLVLM)).to("cuda").eval()
    server.processor = SmolVLMVLAProcessor.from_pretrained(str(SMOLVLM))
    server.model.action_space.load_norm_stats(str(REF / "norm_stats/libero_norm.json"))
    infer, randn, n = server.infer, torch.randn, [0]

    def recording_infer(observation: dict[str, Any]) -> dict[str, Any]:
        if not args.native_noise:  # else theirs: unseeded torch.randn on the GPU
            torch.randn = lambda *a, **k: randn(*a, generator=torch.Generator().manual_seed(SEED)).to(k["device"])
        try:
            result = infer(observation)
        finally:
            torch.randn = randn
        state = server.decode_numpy(observation["observation/state"])
        torch.save({"sha1": [sha1(server.decode_numpy(observation[k])) for k in ("observation/image",
                                                                                  "observation/wrist_image")],
                    "state": sha1(np.asarray(state, dtype=np.float32)), "prompt": observation["prompt"],
                    "actions": np.asarray(result["actions"])}, out / f"{n[0]:06d}.pt")  # fmt: skip
        n[0] += 1
        return result

    server.infer = recording_infer
    asyncio.run(server.serve("0.0.0.0", args.port))


class Recording:
    """Wraps our processor: records each inference call's inputs and the un-normalized actions."""

    def __init__(self, inner: Any):
        self.inner, self.calls = inner, []

    def __call__(self, samples: list[dict[str, Any]], mode: str) -> dict[str, torch.Tensor]:
        s = samples[0]
        self.calls.append({"sha1": [sha1(s[f"observation.images.{c}"][-1].numpy()) for c in self.inner.config.cameras],
                           "state": sha1(s["observation.state"][-1].numpy()), "prompt": s["task"],
                           "episode": s["meta.episode"]})  # fmt: skip
        return self.inner(samples, mode)

    def postprocess_actions(self, actions: torch.Tensor, samples: list[dict[str, Any]]) -> torch.Tensor:
        out = self.inner.postprocess_actions(actions, samples)
        self.calls[-1]["actions"] = out[0].numpy().copy()
        return out


def ours(args: argparse.Namespace) -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from eval_libero import load_simvla  # pyright: ignore[reportMissingImports]

    from openram.eval import libero

    policy, processor, _ = load_simvla(str(CKPT), str(SMOLVLM))
    rec = Recording(processor)
    tasks = [(s, i) for s in args.suites for i in reversed(range(libero.SUITES[s][0]))]  # the client's order
    run_dir = Path(args.out).with_suffix("")
    libero.evaluate(policy, rec, tasks=tasks, num_trials=args.num_trials, seed=SEED, replan_steps=5,
                    image_size=(224, 224), num_workers=1, python=str(OPENRAM / "envs/simvla_libero/bin/sim-python"),
                    run_dir=run_dir, params={}, num_steps_wait=libero.OPENPI_STEPS_WAIT,
                    max_steps=libero.SIMVLA_MAX_STEPS, raw_actions=True)  # fmt: skip
    episodes = [json.loads(x) for x in (run_dir / "metrics.jsonl").read_text().splitlines()]
    torch.save({"calls": rec.calls, "episodes": episodes}, args.out)


def compare(args: argparse.Namespace) -> None:
    mine = torch.load(args.ours, weights_only=False)
    ref_files = sorted((args.ref / "ref_calls").glob("*.pt"))
    same_calls, first_diff = 0, None
    for i, (f, c) in enumerate(zip(ref_files, mine["calls"], strict=False)):
        r = torch.load(f, weights_only=False)
        ok = all(r[k] == c[k] for k in ("sha1", "state", "prompt")) and r["actions"].dtype == c["actions"].dtype
        ok = ok and np.array_equal(r["actions"], c["actions"])
        same_calls += ok
        if not ok and first_diff is None:
            first_diff = (i, c["episode"], {k: r[k] == c[k] for k in ("sha1", "state", "prompt")})
    ref_eps = []  # the client logs "Task <id> Ep <ep>: SUCCESS / FAILURE" per episode, suites in order
    for suite in dict.fromkeys(e["suite"] for e in mine["episodes"]):
        ref_eps += [
            x == "SUCCESS"
            for x in re.findall(r"Ep \d+: (SUCCESS|FAILURE)", (args.ref / f"ref_{suite}.log").read_text())
        ]
    our_eps = [e["success"] for e in mine["episodes"]]  # one worker: the reference's order
    print(f"calls: {same_calls} / {len(mine['calls'])} identical (reference recorded {len(ref_files)}); first "
          f"difference (call, episode, same inputs): {first_diff}")  # fmt: skip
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
    ap.add_argument("--port", type=int, default=8102)
    ap.add_argument("--native-noise", action="store_true", help="serve: the reference's own noise (its numbers)")
    ap.add_argument("--out")
    ap.add_argument("--suites", nargs="+", default=["libero_spatial", "libero_object", "libero_goal", "libero_10"])
    ap.add_argument("--num-trials", type=int, default=2)
    ap.add_argument("--ref", type=Path)
    ap.add_argument("--ours")
    a = ap.parse_args()
    {"serve": serve, "ours": ours, "compare": compare}[a.cmd](a)
