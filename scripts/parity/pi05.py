"""π0.5 inference parity: our processor + policy vs openpi's PyTorch policy (eager, bf16 conversion of the released
`pi05_libero`), bit for bit (docs/models/pi05.md, "Parity").

  net <net.pt>        network-level fixtures (scripts/parity/pi05_ref.py dump): transformed inputs (images, masks,
                      tokens), SigLIP + projector features per slot (fed the reference's images), the prefix embeddings
                      and mask, the 18-layer prefix K / V (fed the reference's prefix), each Euler step's velocity (fed
                      the reference's cache, x_t and t), and end to end the model-space and float64 env actions.
  calls <calls_dir>   open loop on calls recorded by the reference server (pi05_ref.py serve): the float64 env actions
                      from our processor + policy, end to end on the recorded observation.
Runs in envs/pi05_ref (openram installed there without deps: the reference's torch build) or envs/openram:
  CUDA_VISIBLE_DEVICES=2 python scripts/parity/pi05.py net ~/openram/runs/pi05_fix/net.pt
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch

from openram.models.pi05.convert_pi05_checkpoint import load_openpi_policy
from openram.models.pi05.modeling_pi05 import Pi05Policy
from openram.models.pi05.processing_pi05 import Pi05Processor

OPENRAM = Path(os.path.expanduser("~/openram"))
CKPT = OPENRAM / "models/openpi-assets/checkpoints/pi05_libero_pytorch"
TOKENIZER = OPENRAM / "models/big_vision/paligemma_tokenizer.json"
SEED = 7


def sample(obs: dict[str, Any]) -> dict[str, Any]:
    """The reference call's observation (openpi's client format) as the canonical sample our env adapter gives."""
    return {
        "observation.images.image": torch.from_numpy(np.ascontiguousarray(obs["observation/image"]))[None],
        "observation.images.wrist_image": torch.from_numpy(np.ascontiguousarray(obs["observation/wrist_image"]))[None],
        "observation.state": torch.as_tensor(obs["observation/state"], dtype=torch.float32)[None],
        "observation.state_dim_mask": torch.ones(8, dtype=torch.bool),
        "observation.is_pad": torch.zeros(1, dtype=torch.bool),
        "action.dim_mask": torch.ones(7, dtype=torch.bool),
        "task": str(obs["prompt"]),
        "embodiment": "libero",
    }


def same(a: torch.Tensor, b: torch.Tensor) -> bool:
    return a.shape == b.shape and a.dtype == b.dtype and torch.equal(a.cpu(), b.cpu())


class Tally(dict):
    def __call__(self, name: str, ok: bool) -> None:
        n = self.setdefault(name, [0, 0])
        n[0], n[1] = n[0] + ok, n[1] + 1

    def report(self) -> None:
        for name, (ok, n) in self.items():
            print(f"{name:>16}: {ok} / {n} identical")


def end_to_end(policy: Pi05Policy, processor: Pi05Processor, obs: dict[str, Any]) -> tuple[torch.Tensor, np.ndarray]:
    s = sample(obs)
    inputs = {k: v.cuda() for k, v in processor([s], mode="infer").items()}
    actions = policy.predict_action(inputs, generator=torch.Generator().manual_seed(SEED)).actions
    return actions, processor.postprocess_actions(actions, [s])[0].cpu().numpy()


@torch.no_grad()
def net(policy: Pi05Policy, processor: Pi05Processor, path: Path, tally: Tally) -> None:
    for rec in torch.load(path, weights_only=False):
        inputs = {k: v.cuda() for k, v in processor([sample(rec["obs"])], mode="infer").items()}
        slots = range(policy.config.num_image_slots)
        pixels = policy.pixels(inputs)
        tally("images", all(same(pixels[s], rec["images"][s]) and pixels[s].stride() == rec["images"][s].stride()
                            for s in slots))  # fmt: skip
        tally("image masks", all(same(inputs["image_masks"][:, s], rec["image_masks"][s]) for s in slots))
        tally("tokens", same(inputs["tokens"], rec["tokens"]) and same(inputs["token_mask"], rec["token_mask"]))
        feats = [policy.projector(policy.vision(rec["images"][s].cuda())) for s in slots]
        tally("image features", all(same(f, r) for f, r in zip(feats, rec["image_features"], strict=True)))
        embs, pad = policy.embed_prefix(pixels, inputs)
        tally("prefix", same(embs, rec["prefix"]) and same(pad, rec["prefix_pad"]))
        cache, _ = policy.prefill(rec["prefix"].cuda(), rec["prefix_pad"].cuda())
        tally("prefix K/V", all(same(a, x) and same(b, y) for (a, b), (x, y) in zip(cache, rec["kv"], strict=True)))
        ref_cache = ([(k.cuda(), v.cuda()) for k, v in rec["kv"]], rec["prefix_pad"].cuda())
        for step in rec["steps"]:
            v = policy.velocity(ref_cache, step["x_t"].cuda(), step["t"].cuda().expand(1))
            tally("velocity", same(v, step["v"]))
        actions, env = end_to_end(policy, processor, rec["obs"])
        tally("actions", same(actions, rec["actions"]))
        tally("env actions", env.dtype == rec["env_actions"].dtype and np.array_equal(env, rec["env_actions"]))


@torch.no_grad()
def calls(policy: Pi05Policy, processor: Pi05Processor, path: Path, tally: Tally, limit: int | None) -> None:
    for f in sorted(path.glob("*.pt"))[:limit]:
        rec = torch.load(f, weights_only=False)
        env = end_to_end(policy, processor, rec["obs"])[1]
        tally("env actions", env.dtype == rec["env_actions"].dtype and np.array_equal(env, rec["env_actions"]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["net", "calls"])
    ap.add_argument("path", type=Path)
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()
    policy = load_openpi_policy(CKPT)
    processor = Pi05Processor(policy.config, tokenizer_file=TOKENIZER)
    tally = Tally()
    if args.cmd == "net":
        net(policy, processor, args.path, tally)
    else:
        calls(policy, processor, args.path, tally, args.limit)
    print(f"torch {torch.__version__} (CUDA {torch.version.cuda}, cuDNN {torch.backends.cudnn.version()})")
    tally.report()


if __name__ == "__main__":
    main()
