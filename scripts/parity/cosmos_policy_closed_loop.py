"""Cosmos Policy closed-loop LIBERO parity (docs/models/cosmos_policy.md): the reference's own eval loop in-process
(`run_task` of cosmos_policy/experiments/robot/libero/run_libero_eval.py, its LIBERO.md command: seed 195,
DETERMINISTIC, chunk 16 run open loop) with the released checkpoint, vs ours (`openram.eval.libero.evaluate` with the
same env side: seed 0, 10 no-op steps, 220 / 280 / 300 / 520 steps, raw float64 actions, `reseed`; one env worker so
that calls come in the reference's order). Both simulate in envs/cosmos_ref and render with EGL without MSAA
(PYTHONPATH=scripts/parity/no_msaa).

  ref --out ref.pt [--suites ...] [--task-ids ...] [--num-trials N]   (cwd = the reference repo)
  ours --out ours.pt [...] --ckpt <converted policy>                  (envs/cosmos_parity)
  compare ref.pt ours.pt      call by call (sha1 of both model images and of the bf16 proprio, the task, the float64
                              action chunk, the value) and episode by episode
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cosmos_policy_infer as infer

OPENRAM = infer.OPENRAM
MAX_STEPS = {"libero_spatial": 220, "libero_object": 280, "libero_goal": 300, "libero_10": 520}  # TASK_MAX_STEPS


def sha1(a: Any) -> str:
    return hashlib.sha1(np.ascontiguousarray(a)).hexdigest()


def proprio_sha1(p: torch.Tensor) -> str:  # the bf16 proprio the model gets
    return sha1(p.view(torch.int16).numpy())


def ref(args: argparse.Namespace) -> None:
    infer.patch_hf()
    sys.path.insert(0, os.getcwd())
    from cosmos_policy.experiments.robot import cosmos_utils as cu
    from cosmos_policy.experiments.robot.libero import run_libero_eval as rle
    from cosmos_policy.utils.utils import set_seed_everywhere
    from libero.libero import benchmark

    calls: list[dict[str, Any]] = []
    episodes: list[bool] = []
    get_action, run_episode = rle.get_action, rle.run_episode

    def recording_get_action(*a, **kw):
        out = get_action(*a, **kw)
        images = out["all_camera_images"]  # (wrist, primary), uint8 [224, 224, 3] each
        calls.append({"images": [sha1(images[0]), sha1(images[1])], "task": a[4],
                      "proprio": proprio_sha1(torch.from_numpy(out["proprio"]).to(torch.bfloat16)),
                      "actions": np.stack(out["actions"]), "value": out["value_prediction"]})  # fmt: skip
        return out

    def recording_run_episode(*a, **kw):
        out = run_episode(*a, **kw)
        episodes.append(bool(out[0]))
        return out

    rle.get_action, rle.run_episode = recording_get_action, recording_run_episode
    rle.save_rollout_video = rle.save_rollout_video_with_future_image_predictions = lambda *a, **kw: None

    # eval_libero(), serial inference
    cfg = rle.PolicyEvalConfig(
        config="cosmos_predict2_2b_480p_libero__inference_only", ckpt_path=str(infer.CKPT),
        dataset_stats_path=str(infer.CKPT_DIR / "libero_dataset_statistics.json"),
        t5_text_embeddings_path=str(infer.CKPT_DIR / "libero_t5_embeddings.pkl"), seed=infer.SEED, deterministic=True,
        num_trials_per_task=args.num_trials,
    )  # fmt: skip
    os.environ["DETERMINISTIC"] = "True"
    set_seed_everywhere(cfg.seed)
    cu.init_t5_text_embeddings_cache(cfg.t5_text_embeddings_path)
    stats = cu.load_dataset_stats(cfg.dataset_stats_path)
    model, _ = cu.get_model(cfg)
    for suite in args.suites:
        cfg.task_suite_name = suite
        task_suite = benchmark.get_benchmark_dict()[suite]()
        for task_id in args.task_ids or range(task_suite.n_tasks):
            rle.run_task(cfg, task_suite, task_id, model, None, stats, None, 224)
    torch.save({"calls": calls, "episodes": episodes}, args.out)


class Recording:
    """Wraps our processor: records each inference call's model inputs and the executed action chunk."""

    def __init__(self, inner: Any):
        self.inner, self.calls = inner, []

    def __call__(self, samples: list[dict[str, Any]], mode: str) -> dict[str, torch.Tensor]:
        out = self.inner(samples, mode)
        frames = self.inner.config.frames
        video = out["video"][0].permute(1, 2, 3, 0)  # [T, H, W, 3]
        wrist, primary = (video[1 + 4 * frames.index(r)].numpy() for r in ("wrist", "primary"))
        self.calls.append({"images": [sha1(wrist), sha1(primary)], "task": samples[0]["task"],
                           "proprio": proprio_sha1(out["proprio"][0])})  # fmt: skip
        return out

    def postprocess_actions(self, actions: torch.Tensor, samples: list[dict[str, Any]]) -> torch.Tensor:
        out = self.inner.postprocess_actions(actions, samples)
        self.calls[-1]["actions"] = out[0].numpy().copy()
        return out


def ours(args: argparse.Namespace) -> None:
    import dataclasses

    from openram.eval import libero
    from openram.models.cosmos_policy import CosmosPolicy, CosmosPolicyProcessor

    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
    policy = CosmosPolicy.from_pretrained(args.ckpt, dtype=torch.bfloat16, device="cuda")
    policy.config = dataclasses.replace(policy.config, noise_seed=infer.SEED)
    predict = policy.predict_action
    values: list[float] = []

    def predict_action(*a, **kw):
        out = predict(*a, **kw)
        values.append(out.aux["value"][0].item())
        return out

    policy.predict_action = predict_action  # type: ignore[method-assign]
    rec = Recording(CosmosPolicyProcessor.from_pretrained(args.ckpt))
    tasks = [(s, i) for s in args.suites for i in args.task_ids or range(libero.SUITES[s][0])]
    run_dir = Path(args.out).with_suffix("")
    libero.evaluate(policy, rec, tasks=tasks, num_trials=args.num_trials, seed=0, replan_steps=16,
                    image_size=(256, 256), num_workers=1, python=str(OPENRAM / "envs/cosmos_ref/bin/sim-python"),
                    run_dir=run_dir, params={}, num_steps_wait=10, max_steps=MAX_STEPS, raw_actions=True,
                    reseed=True)  # fmt: skip
    for call, v in zip(rec.calls, values, strict=True):
        call["value"] = v
    episodes = [json.loads(x)["success"] for x in (run_dir / "metrics.jsonl").read_text().splitlines()]
    torch.save({"calls": rec.calls, "episodes": episodes}, args.out)


def compare(args: argparse.Namespace) -> None:
    r, o = torch.load(args.ref, weights_only=False), torch.load(args.ours, weights_only=False)
    same, first = 0, None
    for i, (a, b) in enumerate(zip(r["calls"], o["calls"], strict=False)):
        flags = {k: a[k] == b[k] for k in ("images", "proprio", "task", "value")}
        flags["actions"] = a["actions"].dtype == b["actions"].dtype and np.array_equal(a["actions"], b["actions"])
        same += all(flags.values())
        if not all(flags.values()) and first is None:
            first = (i, flags, float(np.abs(a["actions"] - b["actions"]).max()))
    print(f"calls: {same} / {len(o['calls'])} identical (reference {len(r['calls'])}); first difference: {first}")
    eps = sum(a == b for a, b in zip(r["episodes"], o["episodes"], strict=False))
    print(f"episodes: {eps} / {len(o['episodes'])} same outcome; successes ref {sum(r['episodes'])} / "
          f"{len(r['episodes'])}, ours {sum(o['episodes'])} / {len(o['episodes'])}")  # fmt: skip
    ok = len(r["calls"]) == len(o["calls"]) == same and len(r["episodes"]) == len(o["episodes"]) == eps
    print("CLOSED_LOOP_PASS" if ok else "CLOSED_LOOP_FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["ref", "ours", "compare"])
    ap.add_argument("files", nargs="*")
    ap.add_argument("--out")
    ap.add_argument("--ckpt")
    ap.add_argument("--suites", nargs="+", default=["libero_spatial", "libero_object", "libero_goal", "libero_10"])
    ap.add_argument("--task-ids", type=int, nargs="+")
    ap.add_argument("--num-trials", type=int, default=2)
    a = ap.parse_args()
    if a.cmd == "compare":
        a.ref, a.ours = a.files
    {"ref": ref, "ours": ours, "compare": compare}[a.cmd](a)
