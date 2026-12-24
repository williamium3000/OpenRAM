"""GR00T N1.7 closed-loop LIBERO parity (docs/models/gr00t.md): their own LIBERO eval in-process
(`gr00t.eval.rollout_policy.run_gr00t_sim_policy`'s body: `seed_everything(seed)`, the horizon contract from the
policy's modality config, `MultiStepWrapper(n_action_steps 8, max_episode_steps 720, terminate_on_success)`,
`run_rollout_gymnasium_policy` with N_ENVS async envs, first resets seeded seed + i) on each task of a suite, with
their policy (`Gr00tSimPolicyWrapper(Gr00tPolicy)`, as `run_gr00t_server.py --use-sim-policy-wrapper` serves it) vs
ours behind the same interface (`OursPolicy`: their flat observations -> canonical samples -> our processor / policy;
noise from the default CUDA generator, as theirs). Both render without MSAA (PYTHONPATH=scripts/parity/no_msaa: MuJoCo's
multisample resolve is not bit-reproducible, so a scene's first frame can differ between two runs). Every policy call
is recorded (sha1 of the observation's images and
states, the tasks, the float32 actions), and every episode's success.

  ref  --out ref.pt  [--suite libero_10] [--task-ids ...] [--n-episodes 10]
  ours --out ours.pt [...]
  compare ref.pt ours.pt
  CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 PYTHONPATH=.:scripts/parity/no_msaa ~/openram/envs/gr00t_ref/bin/sim-python \\
      scripts/parity/gr00t_closed_loop.py ref --out ~/openram/runs/gr00t_cl/libero_10/ref.pt
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from typing import Any

import numpy as np
import torch
from gr00t_open_loop import CKPTS, KEYS, LANG, VLM, reference_dir, sample  # pyright: ignore[reportMissingImports]

SEED, N_ENVS, N_ACTION_STEPS, MAX_STEPS = 0, 5, 8, 720


def sha1(x: np.ndarray) -> str:
    return hashlib.sha1(np.ascontiguousarray(x).tobytes()).hexdigest()


class OursPolicy:
    """Their `BasePolicy` interface (`get_action(obs) -> (actions, info)`, `reset`, `get_modality_config`) on our port."""

    def __init__(self, suite: str, modality_config: dict[str, Any]):
        from openram.models.gr00t.convert_gr00t_checkpoint import load_policy, load_processor

        self.policy = load_policy(CKPTS / suite, VLM).to_dtype(torch.bfloat16).to("cuda").eval()
        self.processor = load_processor(CKPTS / suite, VLM)
        self.modality_config = modality_config

    def get_modality_config(self) -> dict[str, Any]:
        return self.modality_config

    def reset(self, options: dict[str, Any] | None = None) -> dict[str, Any]:
        return {}

    def get_action(self, observation: dict[str, Any], options: dict[str, Any] | None = None):
        n = len(observation["video.image"])
        tasks = observation[LANG]
        tasks = tasks.reshape(-1).tolist() if isinstance(tasks, np.ndarray) else list(tasks)
        obs = [{"video.image": observation["video.image"][i, -1], "video.wrist_image": observation["video.wrist_image"][i, -1],
                LANG: str(tasks[i])} | {f"state.{k}": observation[f"state.{k}"][i, -1] for k in KEYS} for i in range(n)]  # fmt: skip
        samples = [sample(o) for o in obs]
        inputs = {k: v.to("cuda") for k, v in self.processor(samples, mode="infer").items()}
        with torch.inference_mode():
            actions = self.processor.postprocess_actions(self.policy.predict_action(inputs).actions, samples).numpy()
        return {f"action.{k}": actions[..., i : i + 1] for i, k in enumerate(KEYS)}, {}  # each action key: 1 value


class Recorder:
    """Wraps a policy: records every call."""

    def __init__(self, inner: Any):
        self.inner, self.calls = inner, []

    def get_modality_config(self):
        return self.inner.get_modality_config()

    def reset(self, options=None):
        return self.inner.reset(options)

    def get_action(self, observation, options=None):
        actions, info = self.inner.get_action(observation, options)
        flat = np.concatenate([actions[f"action.{k}"] for k in KEYS], -1)
        self.calls.append({
            "images": sha1(np.stack([observation["video.image"], observation["video.wrist_image"]])),
            "state": sha1(np.concatenate([observation[f"state.{k}"] for k in KEYS], -1)),
            "tasks": [str(t) for t in np.asarray(observation[LANG]).reshape(-1)],
            "actions": torch.from_numpy(flat.astype(np.float32)),
        })  # fmt: skip
        return actions, info


def rollout(policy: Any, args: argparse.Namespace) -> dict[str, Any]:
    from gr00t.eval._horizon_contract import PolicyHorizonSpec
    from gr00t.eval.rollout_policy import MultiStepConfig, VideoConfig, WrapperConfigs, run_rollout_gymnasium_policy
    from gr00t.utils.determinism import seed_everything
    from libero.libero import benchmark

    suite = benchmark.get_benchmark_dict()[args.suite]()
    ids = args.task_ids if args.task_ids else list(range(suite.get_num_tasks()))
    rec, results = Recorder(policy), {}
    for t in ids:
        seed = seed_everything(SEED)
        contract = PolicyHorizonSpec.from_policy(rec, n_action_steps=N_ACTION_STEPS)
        configs = WrapperConfigs(
            multistep=MultiStepConfig(contract=contract, max_episode_steps=MAX_STEPS, terminate_on_success=True),
            video=VideoConfig(video_dir=None, max_episode_steps=MAX_STEPS),
        )
        name = f"libero_sim/{suite.get_task(t).name}"
        _, successes, infos = run_rollout_gymnasium_policy(name, rec, configs, args.n_episodes, N_ENVS, seed)
        results[t] = {"successes": [bool(s) for s in successes], "lengths": list(infos["episode_lengths"])}
        print(f"task {t}: {sum(successes)}/{len(successes)} {name}", flush=True)
    return {"calls": rec.calls, "results": results}


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["ref", "ours", "compare"])
    p.add_argument("files", nargs="*")
    p.add_argument("--out")
    p.add_argument("--suite", default="libero_10")
    p.add_argument("--task-ids", type=int, nargs="*")
    p.add_argument("--n-episodes", type=int, default=10)
    args = p.parse_args()
    if args.mode == "compare":
        ref, got = (torch.load(f, weights_only=False) for f in args.files)
        n = min(len(ref["calls"]), len(got["calls"]))
        first = next((i for i in range(n) if any(ref["calls"][i][k] != got["calls"][i][k] for k in ("images", "state", "tasks"))
                      or not torch.equal(ref["calls"][i]["actions"], got["calls"][i]["actions"])), None)  # fmt: skip
        print(f"calls: ref {len(ref['calls'])}, ours {len(got['calls'])}; first difference: {first}")
        same_eps = ref["results"] == got["results"]
        for t in ref["results"]:
            r, g = ref["results"][t]["successes"], got["results"].get(t, {}).get("successes")
            print(f"task {t}: ref {sum(r)}/{len(r)}, ours {sum(g) if g else None}/{len(g) if g else None}")
        ok = first is None and len(ref["calls"]) == len(got["calls"]) and same_eps
        print("CLOSED_LOOP_PASS" if ok else "CLOSED_LOOP_FAIL")
        return 0 if ok else 1
    torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic = False, True
    if args.mode == "ref":
        from gr00t.policy.gr00t_policy import Gr00tPolicy, Gr00tSimPolicyWrapper

        policy = Gr00tSimPolicyWrapper(Gr00tPolicy("LIBERO_PANDA", str(reference_dir(args.suite)), device=0))
    else:
        import gr00t.model  # noqa: F401  (registers the processor)
        from transformers import AutoProcessor

        modality = AutoProcessor.from_pretrained(reference_dir(args.suite)).get_modality_configs()["libero_sim"]
        policy = OursPolicy(args.suite, {k: v for k, v in modality.items() if k != "rl_info"})
    torch.save(rollout(policy, args), args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
