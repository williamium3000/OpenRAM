"""Evaluate the released ReconVLA CALVIN ABC->D checkpoint (or a policy we trained, `--policy`) through openram (policy,
processor, CALVIN env adapter) on env D, with the reference client's protocol (`--protocol reconvla`: the first 500
chains of question.json, 500 env steps per subtask, as the paper's numbers) or the standard CALVIN one (`--protocol
calvin`: 1000 chains, 360 steps). The policy runs as the reference eval server (float32, eager attention, greedy). Run
from the repository root; the simulator runs in a separate Python env with CALVIN installed (`--sim-python`, default
$SIM_PYTHON; README, "Simulators"):
  CUDA_VISIBLE_DEVICES=0 python scripts/eval_calvin.py --run-dir runs/<exp> [--protocol calvin]
    [--policy runs/reconvla_calvin/policy/step_005438] [--fresh-env --num-workers N]
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch
from safetensors.torch import load_file

from openram.eval import calvin
from openram.models.reconvla import ReconVLAPolicy
from openram.models.reconvla.convert_reconvla_checkpoint import (
    load_released_policy,
    qwen2_tokenizer,
    siglip_state_dict,
)
from openram.models.reconvla.processing_reconvla import ReconVLAProcessor

CKPT = Path("models/zzyzyzy/ReconVLA/checkpoint-5554")
VAE = Path("models/zzyzzzz699/recon_pretrained_vae")
QUESTIONS = Path("third_party/ReconVLA/evaluation/question.json")  # = CALVIN get_sequences(1000)
SIGLIP = Path("models/google/siglip-so400m-patch14-384")
PROTOCOLS = {"reconvla": (500, 500), "calvin": (1000, 360)}  # chains, max env steps per subtask


def load(run_dir: Path, policy_dir: Path | None):
    """The released checkpoint, or a policy saved by our trainer, as our policy (float32 on cuda) + processor, and the
    inference params. Ours gets SigLIP from Google's float32 file, as the reference server loads any checkpoint (the
    tower is frozen; the saved copy is its bf16 rounding)."""
    tokenizer = run_dir / "tokenizer.json"
    run_dir.mkdir(parents=True, exist_ok=True)
    if policy_dir is None:
        qwen2_tokenizer(CKPT).save(str(tokenizer))
        policy = load_released_policy(CKPT, SIGLIP, VAE)
    else:
        tokenizer = policy_dir / "tokenizer.json"
        policy = ReconVLAPolicy.from_pretrained(policy_dir, dtype=torch.float32)
        siglip = siglip_state_dict(load_file(SIGLIP / "model.safetensors"), policy.config.vision.num_layers)
        assert not policy.load_state_dict(siglip, strict=False).unexpected_keys
        policy = policy.to("cuda")
    params = {
        "ckpt": str(policy_dir or CKPT), "policy": "reconvla", "dtype": "float32", "attention": "eager", "decoding": "greedy",
        "repetition_penalty": policy.config.repetition_penalty, "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    }  # fmt: skip
    return policy, ReconVLAProcessor(policy.config, tokenizer_file=tokenizer), params


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--policy", type=Path, help="a policy saved by our trainer (default: the released checkpoint)")
    ap.add_argument("--protocol", choices=list(PROTOCOLS), default="reconvla")
    ap.add_argument("--num-chains", type=int, help="the first N chains (default: the protocol's)")
    ap.add_argument(
        "--num-workers",
        type=int,
        default=1,
        help="env workers; 1 = the reference client's single env. More without --fresh-env split the chains over envs "
        "and change results: CALVIN's reset does not restore everything, a chain depends on the chains before it",
    )
    ap.add_argument(
        "--fresh-env",
        action="store_true",
        help="every chain in a freshly created env (deterministic for any --num-workers; not comparable bit for bit "
        "to the official sequential run)",
    )
    ap.add_argument("--dataset", default="data/calvin/task_ABC_D")
    ap.add_argument("--sim-python", default=os.environ.get("SIM_PYTHON"),
                    help="the Python (with CALVIN) the simulator runs in; default: $SIM_PYTHON")  # fmt: skip
    return ap


def main() -> None:
    ap = parser()
    args = ap.parse_args()
    if args.sim_python is None:
        ap.error("pass --sim-python or set SIM_PYTHON")
    os.environ.setdefault("EGL_VISIBLE_DEVICES", os.environ.get("CUDA_VISIBLE_DEVICES", "0"))  # PyBullet EGL device
    n, max_steps = PROTOCOLS[args.protocol]
    chains = [(state, tasks) for state, tasks in json.loads(QUESTIONS.read_text())[: args.num_chains or n]]
    policy, processor, params = load(args.run_dir, args.policy and args.policy.expanduser())
    result = calvin.evaluate(
        policy, processor, chains=chains, max_steps=max_steps, dataset=args.dataset, num_workers=args.num_workers,
        fresh_env=args.fresh_env,
        python=args.sim_python, run_dir=args.run_dir, params=params | {"protocol": args.protocol},
    )  # fmt: skip
    print(json.dumps({k: result[k] for k in ("chains", "success_rate", "avg_len", "wall_time_s")}, indent=1))


if __name__ == "__main__":
    main()
