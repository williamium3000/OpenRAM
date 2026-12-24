"""SmolVLA closed-loop LIBERO parity (docs/models/smolvla.md): LeRobot v0.4.0's own LIBERO eval in-process
(`create_libero_envs` + `eval_policy_all` of scripts/lerobot_eval.py, one env per task, tasks in order, `start_seed`
1000) with the released `HuggingFaceVLA/smolvla_libero`, vs ours (scripts/eval_libero.py's SmolVLA loader and
`openram.eval.libero.evaluate` with `--preset lerobot`'s settings, one env worker so that calls come in the reference's
order). Deterministic cuDNN on both sides (`deterministic_cudnn`). Noise on both sides: one CPU `torch.Generator(1000)`
per episode, advancing over its calls (the reference's `sample_noise` patched; its own is `torch.normal` on the global
CUDA RNG). Both render with EGL without MSAA (PYTHONPATH=scripts/parity/no_msaa), both in envs/smolvla_ref.

  ref --out ref.pt [--suites ...] [--task-ids ...] [--num-trials N] [--native-noise]
                                       the reference, recording every policy call (--native-noise: its own noise,
                                       = `lerobot-eval --env.task=<suites> --eval.batch_size=1` with local paths)
  ours --out ours.pt [...]                                             ours, recording every policy call
  compare ref.pt ours.pt        call by call (sha1 of both float32 images and the state, the task, the float32 action)
                                and episode by episode
  CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 OPENRAM_ROOT=~/openram PYTHONPATH=.:scripts/parity/no_msaa \\
      ~/openram/envs/smolvla_ref/bin/python scripts/parity/smolvla_closed_loop.py ref --out ~/openram/runs/smol_cl/ref.pt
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

OPENRAM = Path(os.path.expanduser("~/openram"))
CKPT = OPENRAM / "models/HuggingFaceVLA/smolvla_libero"
SMOLVLM2 = OPENRAM / "models/HuggingFaceTB/SmolVLM2-500M-Video-Instruct"
SEED = 1000


def sha1(t: torch.Tensor) -> str:
    return hashlib.sha1(np.ascontiguousarray(t.detach().cpu().numpy())).hexdigest()


def deterministic_cudnn() -> None:
    """Both sides: deterministic cuDNN instead of lerobot-eval's `benchmark`, whose timed algorithm choice for the
    vision patch conv differs from run to run on a shared GPU (<host>, 2026-12-04: ours twice on the same inputs, the
    first action 0.0117 apart)."""
    torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic = False, True


def ref(args: argparse.Namespace) -> None:
    import gymnasium as gym
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.envs.libero import create_libero_envs
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    from lerobot.scripts.lerobot_eval import eval_policy_all
    from lerobot.utils.random_utils import set_seed

    torch.backends.cuda.matmul.allow_tf32 = True  # eval_main (its cudnn benchmark: see `deterministic_cudnn`)
    deterministic_cudnn()
    set_seed(SEED)
    envs = create_libero_envs(task=",".join(args.suites), n_envs=1, env_cls=gym.vector.SyncVectorEnv,
                              gym_kwargs={"obs_type": "pixels_agent_pos", "render_mode": "rgb_array",
                                          "task_ids": args.task_ids})  # fmt: skip
    cfg = PreTrainedConfig.from_pretrained(str(CKPT))
    cfg.vlm_model_name, cfg.device = str(SMOLVLM2), "cuda"
    policy = SmolVLAPolicy.from_pretrained(str(CKPT), config=cfg)
    overrides = {"device_processor": {"device": "cuda"}, "tokenizer_processor": {"tokenizer_name": str(SMOLVLM2)}}
    pre, post = make_pre_post_processors(cfg, pretrained_path=str(CKPT), preprocessor_overrides=overrides)

    if not args.native_noise:  # else the reference's own: torch.normal on the global CUDA RNG, seeded once
        generator = torch.Generator()
        policy.model.sample_noise = lambda shape, device: torch.randn(shape, generator=generator).to(device)
        reset = policy.reset

        def reset_with_noise() -> None:  # rollout() resets the policy at each episode start
            generator.manual_seed(SEED)
            reset()

        policy.reset = reset_with_noise
    calls: list[dict[str, Any]] = []

    def record_pre(obs: dict[str, Any]) -> dict[str, Any]:
        calls.append({"sha1": [sha1(obs[f"observation.images.{k}"][0]) for k in ("image", "image2")],
                      "state": sha1(obs["observation.state"][0]), "task": obs["task"][0]})  # fmt: skip
        return pre(obs)

    def record_post(action: torch.Tensor) -> torch.Tensor:
        action = post(action)
        calls[-1]["action"] = action[0].numpy().copy()
        return action

    with torch.no_grad():
        info = eval_policy_all(envs, policy, record_pre, record_post, args.num_trials, start_seed=SEED)  # pyright: ignore[reportArgumentType]
    episodes = [s for t in info["per_task"] for s in t["metrics"]["successes"]]
    torch.save({"calls": calls, "episodes": episodes}, args.out)


class Recording:
    """Wraps our processor: records each inference call's inputs and the executed action."""

    def __init__(self, inner: Any):
        self.inner, self.calls = inner, []

    def __call__(self, samples: list[dict[str, Any]], mode: str) -> dict[str, torch.Tensor]:
        out = self.inner(samples, mode)
        self.calls.append({"sha1": [sha1(out["images"][0, j]) for j in range(out["images"].shape[1])],
                           "state": sha1(out["state"][0]), "task": samples[0]["task"]})  # fmt: skip
        return out

    def postprocess_actions(self, actions: torch.Tensor, samples: list[dict[str, Any]]) -> torch.Tensor:
        out = self.inner.postprocess_actions(actions, samples)
        self.calls[-1]["action"] = out[0, 0].numpy().copy()
        return out


def ours(args: argparse.Namespace) -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from eval_libero import load_smolvla  # pyright: ignore[reportMissingImports]

    from openram.eval import libero

    policy, processor, _ = load_smolvla(str(CKPT), str(SMOLVLM2))
    deterministic_cudnn()
    rec = Recording(processor)
    tasks = [(s, i) for s in args.suites for i in args.task_ids or range(libero.SUITES[s][0])]
    run_dir = Path(args.out).with_suffix("")
    libero.evaluate(policy, rec, tasks=tasks, num_trials=args.num_trials, seed=SEED, replan_steps=1,
                    image_size=(256, 256), num_workers=1, python=str(OPENRAM / "envs/smolvla_ref/bin/sim-python"),
                    run_dir=run_dir, params={}, num_steps_wait=libero.LEROBOT_STEPS_WAIT,
                    max_steps=libero.LEROBOT_MAX_STEPS, raw_actions=True, noise_per_episode=True, lerobot=True)  # fmt: skip
    episodes = [json.loads(x)["success"] for x in (run_dir / "metrics.jsonl").read_text().splitlines()]
    torch.save({"calls": rec.calls, "episodes": episodes}, args.out)


def compare(args: argparse.Namespace) -> None:
    r, o = torch.load(args.ref, weights_only=False), torch.load(args.ours, weights_only=False)
    same, first = 0, None
    for i, (a, b) in enumerate(zip(r["calls"], o["calls"], strict=False)):
        ok = all(a[k] == b[k] for k in ("sha1", "state", "task")) and np.array_equal(a["action"], b["action"])
        same += ok
        if not ok and first is None:
            first = (i, {k: a[k] == b[k] for k in ("sha1", "state", "task")}, np.abs(a["action"] - b["action"]).max())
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
    ap.add_argument("--suites", nargs="+", default=["libero_spatial", "libero_object", "libero_goal", "libero_10"])
    ap.add_argument("--task-ids", type=int, nargs="+")
    ap.add_argument("--num-trials", type=int, default=2)
    ap.add_argument("--native-noise", action="store_true", help="ref: lerobot's own noise (= lerobot-eval per suite)")
    a = ap.parse_args()
    if a.cmd == "compare":
        a.ref, a.ours = a.files
    {"ref": ref, "ours": ours, "compare": compare}[a.cmd](a)
