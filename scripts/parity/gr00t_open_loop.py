"""GR00T N1.7 open-loop parity (docs/models/gr00t.md): our port (`openram.models.gr00t`) vs the reference as its LIBERO
eval runs it, on a released `nvidia/GR00T-N1.7-LIBERO/<suite>` checkpoint.

Reference (Isaac-GR00T @708617f): `Gr00tSimPolicyWrapper(Gr00tPolicy(LIBERO_PANDA, ckpt, device=0))` (the
`run_gr00t_server.py --use-sim-policy-wrapper` policy) on the flat observations of their LIBERO env
(`libero_sim/<task>`, `reset(seed)`, batched as the vector env batches them: video [B, 1, 256, 256, 3] uint8, state
[B, 1, d] float32, the task tuple). Its checkpoint folder is a copy of the released one (links) whose config.json /
processor_config.json point `model_name` at models/nvidia/Cosmos-Reason2-2B (scripts/setup_gr00t_ref.sh).
Ours: `load_policy` + `.to_dtype(torch.bfloat16)`, the processor on canonical samples of the same observations,
`predict_action` (no generator: the default CUDA one, as the reference), `postprocess_actions`.
Both draw the noise after `torch.manual_seed(SEED + call)`. Checks (`torch.equal`): the model inputs (ids, mask, grid,
the bf16 pixels and state), the backbone's last hidden state, the VL features, the state features, the normalized
chunk [B, 40, 132] and the actions [B, 16, 7], for batches of 1 and 5 (their eval's n_envs) observations.
One A100 (~20 GB), in envs/gr00t_ref:
  CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 PYTHONPATH=. ~/openram/envs/gr00t_ref/bin/sim-python scripts/parity/gr00t_open_loop.py \\
      [libero_10] [--batches 1 5]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

OPENRAM = Path(os.path.expanduser("~/openram"))
CKPTS = OPENRAM / "models/nvidia/GR00T-N1.7-LIBERO"
VLM = OPENRAM / "models/nvidia/Cosmos-Reason2-2B"
SEED = 7
KEYS = ("x", "y", "z", "roll", "pitch", "yaw", "gripper")
LANG = "annotation.human.action.task_description"


def reference_dir(suite: str) -> Path:
    """The released folder with `model_name` pointing at the local VLM folder (the rest linked)."""
    src, dst = CKPTS / suite, OPENRAM / "runs/gr00t_parity/ckpt" / suite
    dst.mkdir(parents=True, exist_ok=True)
    for f in src.iterdir():
        if f.name in ("config.json", "processor_config.json"):
            d = json.loads(f.read_text())
            d.get("processor_kwargs", d)["model_name"] = str(VLM)
            (dst / f.name).write_text(json.dumps(d, indent=2))
        elif not (dst / f.name).exists():
            (dst / f.name).symlink_to(f)
    return dst


def observations(suite: str, n: int) -> list[dict[str, Any]]:
    """n observations of their LIBERO env: the suite's tasks in turn, each reset with seed i."""
    import gymnasium as gym
    from gr00t.eval.sim.LIBERO.libero_env import register_libero_envs
    from libero.libero import benchmark

    register_libero_envs()
    tasks = benchmark.get_benchmark_dict()[suite]()
    out = []
    for i in range(n):
        env = gym.make(f"libero_sim/{tasks.get_task(i % tasks.get_num_tasks()).name}")
        obs, _ = env.reset(seed=i)
        out.append(obs)
        env.close()
    return out


def batch(obs: list[dict[str, Any]]) -> dict[str, Any]:
    """As the vector env + MultiStepWrapper give them: [B, 1, ...], states float32 (the Box dtype), tasks a tuple."""
    out: dict[str, Any] = {
        f"video.{k}": np.stack([o[f"video.{k}"] for o in obs])[:, None] for k in ("image", "wrist_image")
    }
    out |= {f"state.{k}": np.stack([np.asarray(o[f"state.{k}"], np.float32) for o in obs])[:, None] for k in KEYS}
    out[LANG] = tuple(o[LANG] for o in obs)
    return out


def sample(o: dict[str, Any]) -> dict[str, Any]:
    state = np.concatenate([np.asarray(o[f"state.{k}"], np.float32) for k in KEYS])
    return {
        "observation.images.image": torch.from_numpy(np.ascontiguousarray(o["video.image"]))[None],
        "observation.images.wrist_image": torch.from_numpy(np.ascontiguousarray(o["video.wrist_image"]))[None],
        "observation.state": torch.from_numpy(state)[None],
        "task": o[LANG],
    }


def reference(suite: str, batches: list[list[dict[str, Any]]]) -> list[dict[str, Any]]:
    from gr00t.policy.gr00t_policy import Gr00tPolicy, Gr00tSimPolicyWrapper

    policy = Gr00tSimPolicyWrapper(Gr00tPolicy("LIBERO_PANDA", str(reference_dir(suite)), device=0))
    model = policy.policy.model
    rec: dict[str, Any] = {}
    get_action = model.get_action

    def record_inputs(inputs, options=None):
        rec["inputs"] = {k: v.clone() for k, v in inputs.items() if isinstance(v, torch.Tensor)}
        out = get_action(inputs, options)
        rec["action_pred"] = out["action_pred"].clone()
        return out

    model.get_action = record_inputs
    model.backbone.register_forward_hook(lambda m, i, o: rec.__setitem__("hidden", o["backbone_features"].clone()))
    head = model.action_head
    head.vl_self_attention.register_forward_hook(lambda m, i, o: rec.__setitem__("vl", o.clone()))
    head.state_encoder.register_forward_hook(lambda m, i, o: rec.__setitem__("state_features", o.clone()))
    out = []
    for call, obs in enumerate(batches):
        torch.manual_seed(SEED + call)
        actions, _ = policy.get_action(batch(obs))
        out.append(dict(rec) | {"actions": np.concatenate([actions[f"action.{k}"] for k in KEYS], -1)})
    del policy, model
    torch.cuda.empty_cache()
    return out


def ours(suite: str, batches: list[list[dict[str, Any]]]) -> list[dict[str, Any]]:
    from openram.models.gr00t.convert_gr00t_checkpoint import load_policy, load_processor

    policy = load_policy(CKPTS / suite, VLM).to_dtype(torch.bfloat16).to("cuda").eval()
    processor = load_processor(CKPTS / suite, VLM)
    rec: dict[str, Any] = {}
    encode = policy.encode_observation

    def record(inputs, *, state=None):
        enc = encode(inputs, state=state)
        rec.update(vl=enc["vl"].clone(), state_features=enc["state_features"].clone())
        return enc

    policy.encode_observation = record  # type: ignore[method-assign]
    policy.backbone.register_forward_hook(lambda m, i, o: rec.__setitem__("hidden", o[-1].clone()))
    out = []
    for call, obs in enumerate(batches):
        samples = [sample(o) for o in obs]
        inputs = {k: v.to("cuda") for k, v in processor(samples, mode="infer").items()}
        torch.manual_seed(SEED + call)
        pred = policy.predict_action(inputs).actions
        actions = processor.postprocess_actions(pred, samples).numpy()
        out.append(dict(rec) | {"inputs": inputs, "action_pred": pred, "actions": actions})
    return out


def compare(ref: dict[str, Any], got: dict[str, Any]) -> bool:
    ri, gi = ref["inputs"], got["inputs"]
    pairs = {
        "input_ids": (ri["input_ids"], gi["input_ids"]),
        "attention_mask": (ri["attention_mask"], gi["attention_mask"]),
        "image_grid_thw": (ri["image_grid_thw"], gi["image_grid_thw"]),
        "pixel_values": (ri["pixel_values"], gi["pixel_values"].to(torch.bfloat16)),
        "state": (ri["state"], gi["state"].to(torch.bfloat16)),
        "embodiment_id": (ri["embodiment_id"], gi["embodiment_id"]),
        "hidden": (ref["hidden"], got["hidden"]),
        "vl": (ref["vl"], got["vl"]),
        "state_features": (ref["state_features"], got["state_features"]),
        "action_pred": (ref["action_pred"], got["action_pred"]),
        "actions": (torch.from_numpy(ref["actions"]), torch.from_numpy(got["actions"])),
    }
    ok = True
    for name, (a, b) in pairs.items():
        a, b = a.cpu(), b.cpu()
        same = a.shape == b.shape and a.dtype == b.dtype and torch.equal(a, b)
        d = (a.double() - b.double()).abs().max().item() if a.shape == b.shape else float("nan")
        print(
            f"  {name:15s} {'identical' if same else 'DIFFERENT'} {tuple(a.shape)} {a.dtype}/{b.dtype} max|d| {d:.3e}"
        )
        ok &= same
    return ok


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("suite", nargs="?", default="libero_10")
    p.add_argument("--batches", type=int, nargs="+", default=[1, 1, 5])
    args = p.parse_args()
    obs = observations(args.suite, sum(args.batches))
    batches, i = [], 0
    for n in args.batches:
        batches.append(obs[i : i + n])
        i += n
    ref = reference(args.suite, batches)
    got = ours(args.suite, batches)
    ok = True
    for call, (r, g) in enumerate(zip(ref, got, strict=True)):
        print(f"call {call} (batch {len(batches[call])}):")
        ok &= compare(r, g)
    print("PARITY_PASS" if ok else "PARITY_FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
