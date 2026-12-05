"""LingBot-VA closed-loop LIBERO-Long parity (docs/models/lingbot_va.md): the reference's own server and client
(lingbot-va @7c6ffa9 `wan_va_server.py --config-name libero` behind its websocket server, `evaluation/libero/client.py`
`run_one` per episode) vs ours (`openram.eval.libero.evaluate` with `scripts/eval_libero.py --model lingbot_va`'s
settings, one env worker so that calls come in the reference's order).

Two determinism fixes, applied to both sides alike (the reference's published eval has neither): every episode's env
is seeded after construction (`env.seed(seed)`, the global numpy RNG that `reset` draws fixture placements from; ours:
`make_sim`), and the CUDA RNG is seeded once before the first episode (ours: `device_noise`). Render with EGL without
MSAA on both sides (PYTHONPATH=scripts/parity/no_msaa:.).

  server --port P --out ref_calls.jsonl            (envs/lingbot_ref, GPU) the reference server; logs every call
  client --port P --out ref_episodes.jsonl [--task-ids ..] [--num-trials N]
                                                  (envs/starvla_libero sim-python) the reference client
  ours --run-dir D [--task-ids ..] [--num-trials N] (envs/lingbot_ref, GPU) ours; logs D/calls.jsonl
  compare --ref-calls .. --ref-episodes .. --ours D call by call (sha1 of the uint8 frames sent, the float32 actions
                                                  executed) and episode by episode
scripts/parity/lingbot_va_closed_loop.sh runs a whole comparison on one GPU.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import types
from pathlib import Path

import numpy as np

OPENRAM = Path(os.path.expanduser("~/openram"))
REF = OPENRAM / "third_party/lingbot-va"
RELEASE = OPENRAM / "models/robbyant/lingbot-va-posttrain-libero-long"
CAMS = ("observation.images.agentview_rgb", "observation.images.eye_in_hand_rgb")
SUITE, SEED = "libero_10", 42


def sha1(x: np.ndarray) -> str:
    return hashlib.sha1(np.ascontiguousarray(x).tobytes()).hexdigest()


def frames_sha(frames: list[dict]) -> dict[str, str]:
    """The uint8 frames of one call, per camera [T, H, W, 3]."""
    return {c: sha1(np.stack([np.asarray(f[c]) for f in frames])) for c in CAMS}


def server(args: argparse.Namespace) -> None:
    import torch

    sys.path.insert(0, str(Path(__file__).parent))
    from lingbot_va import reference_server  # pyright: ignore[reportMissingImports]

    model = reference_server(Path(args.out).parent / "ref_save")
    from wan_va.utils.Simple_Remote_Infer.deploy.websocket_policy_server import (  # pyright: ignore[reportMissingImports]
        WebsocketPolicyServer,
    )

    torch.cuda.manual_seed(args.seed)
    log = Path(args.out).open("w")  # noqa: SIM115 (open while serving)
    pending: dict = {}

    class Recorder:
        def infer(self, obs: dict) -> dict:
            first = getattr(model, "frame_st_id", 0) == 0
            out = model.infer(obs)
            if obs.get("compute_kv_cache"):
                pending["frames"] = frames_sha(obs["obs"])
            elif not obs.get("reset"):
                a = out["action"]  # [7, F, N]: executed steps, time-major (the first chunk skips its first frame)
                a = (a[:, 1:] if first else a).reshape(a.shape[0], -1).T.astype(np.float32)
                frames = frames_sha([obs["obs"]]) if first else pending.pop("frames")
                log.write(json.dumps({"frames": frames, "actions": a.tolist(), "sha": sha1(a)}) + "\n")
                log.flush()
            return out

    WebsocketPolicyServer(Recorder(), host="127.0.0.1", port=args.port).serve_forever()


def client(args: argparse.Namespace) -> None:
    # the client's only lerobot use is `write_json`
    utils = types.ModuleType("lerobot.datasets.utils")
    utils.write_json = lambda data, path: Path(path).write_text(json.dumps(data))  # type: ignore[attr-defined]
    for name in ("lerobot", "lerobot.datasets"):
        sys.modules[name] = types.ModuleType(name)
    sys.modules["lerobot.datasets.utils"] = utils
    # the websocket client without `wan_va/__init__.py`, which imports the model (diffusers): not in a simulator env
    for name in ("wan_va", "wan_va.utils", "wan_va.utils.Simple_Remote_Infer"):
        package = sys.modules[name] = types.ModuleType(name)
        package.__path__ = [str(REF / name.replace(".", "/"))]
    sys.path[:0] = [str(REF), str(REF / "evaluation/libero")]
    import client as ref  # pyright: ignore[reportMissingImports]
    from wan_va.utils.Simple_Remote_Infer.deploy.websocket_client_policy import (  # pyright: ignore[reportMissingImports]
        WebsocketClientPolicy,
    )

    construct, steps = ref.construct_single_env, []

    def seeded(env_args):
        env = construct(env_args)
        env.seed(args.seed)
        close = env.close

        def closing():  # (`close` deletes the robosuite env and its step count)
            steps.append(env.env.timestep - 5)  # policy steps: minus the 5 no-ops
            close()

        env.close = closing
        return env

    ref.construct_single_env = seeded
    ref.save_video = lambda *a, **k: None  # (videos only)
    model = WebsocketClientPolicy(host="127.0.0.1", port=args.port)
    out = Path(args.out)
    with out.open("w") as log:
        for task_id in args.task_ids:
            for trial in range(args.num_trials):
                done = ref.run_one(model, SUITE, task_id, out.parent / "ref_videos", trial)
                e = {"task_id": task_id, "trial": trial, "success": bool(done), "steps": steps[-1]}
                log.write(json.dumps(e) + "\n")
                log.flush()
                print(e, flush=True)


def ours(args: argparse.Namespace) -> None:
    import torch

    sys.path.insert(0, str(Path(__file__).parents[1]))
    from eval_libero import load_lingbot_va  # pyright: ignore[reportMissingImports]

    from openram.eval import libero

    policy, processor, params = load_lingbot_va(str(RELEASE))
    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    log, predict, pending = (run_dir / "calls.jsonl").open("w"), policy.predict_action, {}

    class Recorder:  # the processor, logging the frames of each call
        def __call__(self, samples, mode):
            pending["frames"] = {c: sha1(np.asarray(samples[0][c])) for c in CAMS}
            return processor(samples, mode)

        def postprocess_actions(self, actions, samples):
            return processor.postprocess_actions(actions, samples)

    def record_actions(*a, **k):
        out = predict(*a, **k)
        actions = out.actions[0].numpy().astype(np.float32)
        log.write(json.dumps({"frames": pending.pop("frames"), "actions": actions.tolist(), "sha": sha1(actions)}))
        log.write("\n")
        log.flush()
        return out

    policy.predict_action = record_actions  # type: ignore[method-assign]
    with torch.no_grad():
        libero.evaluate(
            policy, Recorder(), tasks=[(SUITE, i) for i in args.task_ids], num_trials=args.num_trials, seed=args.seed,
            replan_steps=16, image_size=(128, 128), num_workers=1, python=args.sim_python, run_dir=run_dir,
            params=params, num_steps_wait=5, max_steps={SUITE: 795}, raw_actions=True, episodes_per_env=1,
            device_noise=True, lingbot=True,
        )  # fmt: skip


def compare(args: argparse.Namespace) -> None:
    ref_calls = [json.loads(line) for line in Path(args.ref_calls).read_text().splitlines()]
    our_calls = [json.loads(line) for line in (Path(args.ours) / "calls.jsonl").read_text().splitlines()]
    ref_eps = [json.loads(line) for line in Path(args.ref_episodes).read_text().splitlines()]
    our_eps = [json.loads(line) for line in (Path(args.ours) / "metrics.jsonl").read_text().splitlines()]
    first_diff = None
    for i, (r, o) in enumerate(zip(ref_calls, our_calls, strict=False)):
        if r["frames"] != o["frames"] or r["sha"] != o["sha"]:
            d = np.abs(np.array(r["actions"]) - np.array(o["actions"])).max() if r["sha"] != o["sha"] else 0.0
            first_diff = {"call": i, "frames_equal": r["frames"] == o["frames"], "actions_max_diff": float(d)}
            break
    same_eps = [
        (r["task_id"], r["trial"], r["success"], r["steps"]) == (o["task_id"], o["trial"], o["success"], o["steps"])
        for r, o in zip(ref_eps, our_eps, strict=False)
    ]
    report = {
        "calls": [len(ref_calls), len(our_calls)],
        "first_call_difference": first_diff,
        "episodes": [len(ref_eps), len(our_eps)],
        "episodes_identical": sum(same_eps),
        "ref_success": sum(e["success"] for e in ref_eps),
        "our_success": sum(e["success"] for e in our_eps),
        "per_episode": [[r, o] for r, o in zip(ref_eps, our_eps, strict=False)],
    }
    print(json.dumps(report, indent=1))
    ok = first_diff is None and len(ref_calls) == len(our_calls) and all(same_eps) and len(ref_eps) == len(our_eps)
    print("PARITY_PASS" if ok else "PARITY_FAIL")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["server", "client", "ours", "compare"])
    ap.add_argument("--port", type=int, default=29056)
    ap.add_argument("--out")
    ap.add_argument("--run-dir")
    ap.add_argument("--task-ids", type=int, nargs="+", default=list(range(10)))
    ap.add_argument("--num-trials", type=int, default=50)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--sim-python", default=str(OPENRAM / "envs/starvla_libero/bin/sim-python"))
    ap.add_argument("--ref-calls")
    ap.add_argument("--ref-episodes")
    ap.add_argument("--ours")
    args = ap.parse_args()
    {"server": server, "client": client, "ours": ours, "compare": compare}[args.mode](args)


if __name__ == "__main__":
    main()
