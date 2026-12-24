"""VLA-0-Smol closed-loop LIBERO parity (docs/models/vla0_smol.md): the lerobot-experiments fork's own LIBERO eval
in-process (`create_libero_envs` + `eval_policy_all`, one env per task, tasks in order, `task_ids` passed directly —
the fork's `LiberoEnv.gym_kwargs` property hardcodes `[1]`) with the released `Robot-Learning-Collective/VLA-0-Smol`
under the blog's protocol (`n_action_steps 0`, `ensemble_size 8`: its README's eval command) and eval_main's flags
(`use_amp` -> a dtype-less fp16 autocast, TF32), vs ours (scripts/eval_libero.py's VLA-0-Smol loader and
`openram.eval.libero.evaluate` with `--preset lerobot`'s settings — the fork's env side is LeRobot v0.4.0's — one env
worker so the calls come in the reference's order). Deterministic cuDNN on both sides instead of lerobot-eval's
`benchmark` (as smolvla_closed_loop: the timed choice differs run to run on a shared GPU). Greedy decoding: no noise
to pin. Both render with EGL without MSAA (PYTHONPATH=scripts/parity/no_msaa), both in envs/vla0smol_ref.

Articulated-furniture tasks (libero_spatial 4, libero_10 3/8/9) are NOT comparable here: the reference constructs all
vec envs up front after one `set_seed(1000)` while ours seeds per task in its worker, so the construction-time draws
from the global numpy stream differ from the second task on — invisible everywhere except those scenes' articulation
sampling (and their post-success unseeded resets replay entropy on both sides anyway). Keep `--task-ids` clear of
them; a difference there is the harness, not the model.

  ref --out ref.pt [--suites ...] [--task-ids ...] [--num-trials N]      the reference, recording every policy call
  ours --out ours.pt [...]                                               ours, recording every policy call
  compare ref.pt ours.pt        call by call (sha1 of both float32 [0, 1] frames and the fork's float32 state, the
                                task, the executed float32 action) and episode by episode
  CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 OPENRAM_ROOT=~/openram PYTHONPATH=.:scripts/parity/no_msaa \\
      ~/openram/envs/vla0smol_ref/bin/sim-python scripts/parity/vla0_smol_closed_loop.py ref \\
      --out ~/openram/runs/vla0smol_cl/ref.pt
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
CKPT = OPENRAM / "models/Robot-Learning-Collective/VLA-0-Smol"
SMOLVLM2 = OPENRAM / "models/HuggingFaceTB/SmolVLM2-500M-Video-Instruct"
SEED = 1000


def sha1(t: torch.Tensor) -> str:
    return hashlib.sha1(np.ascontiguousarray(t.detach().cpu().numpy())).hexdigest()


def deterministic_cudnn() -> None:
    """Both sides: deterministic cuDNN instead of lerobot-eval's `benchmark` (see smolvla_closed_loop)."""
    torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic = False, True


def ref(args: argparse.Namespace) -> None:
    import gymnasium as gym
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.envs.configs import LiberoEnv
    from lerobot.envs.factory import make_env_pre_post_processors
    from lerobot.envs.libero import create_libero_envs
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.vla0_smol.modeling_vla0_smol import VLA0SmolPolicy
    from lerobot.scripts.lerobot_eval import eval_policy_all
    from lerobot.utils.random_utils import set_seed

    torch.backends.cuda.matmul.allow_tf32 = True  # eval_main (its cudnn benchmark: see `deterministic_cudnn`)
    deterministic_cudnn()
    set_seed(SEED)
    envs = create_libero_envs(task=",".join(args.suites), n_envs=1, env_cls=gym.vector.SyncVectorEnv,
                              gym_kwargs={"obs_type": "pixels_agent_pos", "render_mode": "rgb_array",
                                          "task_ids": args.task_ids})  # fmt: skip
    cfg = PreTrainedConfig.from_pretrained(str(CKPT))
    cfg.vlm_checkpoint, cfg.device = str(SMOLVLM2), "cuda"
    assert cfg.use_amp  # eval_main: a dtype-less `torch.autocast(device_type)` = float16 on CUDA
    cfg.n_action_steps, cfg.ensemble_size = 0, 8  # the blog's protocol (the released README's eval command)
    policy = VLA0SmolPolicy.from_pretrained(str(CKPT), config=cfg)
    policy.eval()
    pre, post = make_pre_post_processors(cfg, pretrained_path=str(CKPT),
                                         preprocessor_overrides={"device_processor": {"device": "cuda"}})  # fmt: skip
    env_pre, env_post = make_env_pre_post_processors(env_cfg=LiberoEnv(task=args.suites[0]), policy_cfg=cfg)
    calls: list[dict[str, Any]] = []

    def record_pre(obs: dict[str, Any]) -> dict[str, Any]:
        calls.append({"sha1": [sha1(obs[f"observation.images.{k}"][0]) for k in ("image", "image2")],
                      "state": sha1(obs["observation.state"][0]), "task": obs["task"][0]})  # fmt: skip
        return pre(obs)

    def record_post(action: torch.Tensor) -> torch.Tensor:
        action = post(action)
        calls[-1]["action"] = action[0].numpy().copy()
        return action

    with torch.no_grad(), torch.autocast(device_type="cuda"):  # eval_main's `use_amp` context
        info = eval_policy_all(envs, policy, env_pre, env_post, record_pre, record_post,  # pyright: ignore[reportArgumentType]
                               args.num_trials, start_seed=SEED)  # fmt: skip
    episodes = [s for t in info["per_task"] for s in t["metrics"]["successes"]]
    torch.save({"calls": calls, "episodes": episodes}, args.out)


class Recording:
    """Wraps our (camera-bridged) processor: records each call's inputs as the reference's env-preprocessed
    observation holds them (float32 [0, 1] flipped frames, the fork's float32 state), and the executed action."""

    def __init__(self, inner: Any):
        self.inner, self.calls = inner, []

    def __call__(self, samples: list[dict[str, Any]], mode: str) -> dict[str, torch.Tensor]:
        from openram.models.vla0_smol.processing_vla0_smol import VLA0SmolProcessor

        s = samples[0]
        frames = (s["observation.images.image"][-1], s["observation.images.wrist_image"][-1])
        self.calls.append({"sha1": [sha1(f.permute(2, 0, 1).float() / 255) for f in frames],
                           "state": sha1(VLA0SmolProcessor._state(s)), "task": s["task"]})  # fmt: skip
        return self.inner(samples, mode)

    def postprocess_actions(self, actions: torch.Tensor, samples: list[dict[str, Any]]) -> torch.Tensor:
        out = self.inner.postprocess_actions(actions, samples)
        self.calls[-1]["action"] = out[0, 0].numpy().copy()
        return out


def ours(args: argparse.Namespace) -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from eval_libero import load_vla0_smol  # pyright: ignore[reportMissingImports]

    from openram.eval import libero

    policy, processor, _ = load_vla0_smol(str(CKPT), str(SMOLVLM2))
    deterministic_cudnn()
    rec = Recording(processor)
    ids = sorted(set(args.task_ids)) if args.task_ids else None  # the ref's `_select_task_ids` sorts and dedups
    tasks = [(s, i) for s in args.suites for i in ids or range(libero.SUITES[s][0])]
    run_dir = Path(args.out).with_suffix("")
    libero.evaluate(policy, rec, tasks=tasks, num_trials=args.num_trials, seed=SEED, replan_steps=1,
                    image_size=(256, 256), num_workers=1, python=str(OPENRAM / "envs/vla0smol_ref/bin/sim-python"),
                    run_dir=run_dir, params={}, num_steps_wait=libero.LEROBOT_STEPS_WAIT,
                    max_steps=libero.LEROBOT_MAX_STEPS, raw_actions=True, lerobot=True)  # fmt: skip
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
    a = ap.parse_args()
    if a.cmd == "compare":
        a.ref, a.ours = a.files
    {"ref": ref, "ours": ours, "compare": compare}[a.cmd](a)
