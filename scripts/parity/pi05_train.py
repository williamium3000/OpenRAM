"""π0.5 training parity at step 1: openpi's PyTorch `PI0Pytorch.forward` (bf16 training precision as
`scripts/train_pytorch.py` builds it: bf16 but openpi's float32 set, gradient checkpointing on) vs our
`Pi05Policy.forward`, from `pi05_base` (openpi's float32 PyTorch conversion), on a batch of openpi's own `pi05_libero`
data pipeline, with the same noise and flow times and augmentation off (openpi's `preprocess_observation(train=False)`;
our `augment=False`), deterministic algorithms on both. Compares the loss and every parameter's gradient bit for bit.
Runs in envs/pi05_ref (openpi + openram, openpi's torch build) from openpi's root:
  CUDA_VISIBLE_DEVICES=2 HF_LEROBOT_HOME=~/openram/data/lerobot OPENPI_DATA_HOME=~/openram/models \\
      ~/openram/envs/pi05_ref/bin/python ~/openram/repo/scripts/parity/pi05_train.py --batch 4
"""

from __future__ import annotations

import argparse
import dataclasses
import os
from pathlib import Path

import numpy as np
import torch

from openram.models.pi05.convert_pi05_checkpoint import convert_state_dict, load_openpi_policy

OPENRAM = Path(os.path.expanduser("~/openram"))
BASE = OPENRAM / "models/openpi-assets/checkpoints/pi05_base_pytorch_fp32"
STATS = OPENRAM / "models/openpi-assets/checkpoints/pi05_libero/assets/physical-intelligence/libero"
SLOTS = ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")


def batch(n: int, seed: int) -> list[dict]:
    """`n` items of openpi's `pi05_libero` training pipeline (released statistics), at random frames."""
    from openpi.shared import normalize
    from openpi.training import config as _config
    from openpi.training import data_loader as _data

    cfg = _config.get_config("pi05_libero")
    dc = dataclasses.replace(cfg.data.create(cfg.assets_dirs, cfg.model), norm_stats=normalize.load(STATS))
    ds = _data.transform_dataset(_data.create_torch_dataset(dc, cfg.model.action_horizon, cfg.model), dc)
    return [ds[int(i)] for i in np.random.default_rng(seed).choice(len(ds), n, replace=False)]


def main() -> None:
    import safetensors.torch
    from openpi.models import model as _model
    from openpi.models_pytorch.pi0_pytorch import PI0Pytorch
    from openpi.training import config as _config

    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--checkpointing", action="store_true", help="ours with gradient checkpointing")
    ap.add_argument("--ref-checkpointing", action="store_true", help="the reference's PI0Pytorch-level checkpoints")
    ap.add_argument("--repeat", action="store_true", help="each side twice: its own run-to-run differences")
    args = ap.parse_args()
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.use_deterministic_algorithms(True)
    items = batch(args.batch, 0)
    g = torch.Generator().manual_seed(1)
    noise = torch.randn(args.batch, 10, 32, generator=g).cuda()
    time = (torch.rand(args.batch, generator=g) * 0.999 + 0.001).cuda()

    # reference, as train_pytorch.py builds it (bf16 precision) and loads the base weights
    mcfg = dataclasses.replace(_config.get_config("pi05_libero").model, dtype="bfloat16", pytorch_compile_mode=None)
    ref = PI0Pytorch(mcfg).cuda()
    if args.ref_checkpointing:  # train_pytorch.py enables it; its MoT layers are recomputed either way (forced)
        ref.gradient_checkpointing_enable()
    safetensors.torch.load_model(ref, str(BASE / "model.safetensors"))
    preprocess = ref._preprocess_observation
    ref._preprocess_observation = lambda obs, train=True: preprocess(obs, train=False)  # augmentation off
    ref.train()
    collated = _collate(items)
    obs = _model.Observation.from_dict(_to_cuda({k: v for k, v in collated.items() if k != "actions"}))
    actions = collated["actions"].to(torch.float32).cuda()  # as train_pytorch.py (the JAX trainer gets float32 too)

    policy = load_openpi_policy(BASE)
    policy.config = dataclasses.replace(policy.config, augment=False, gradient_checkpointing=args.checkpointing)
    policy.train()
    inputs = {f"image_{s}": collated["image"][k].cuda() for s, k in enumerate(SLOTS)}
    inputs |= {"image_masks": torch.stack([collated["image_mask"][k] for k in SLOTS], 1).cuda(),
               "tokens": collated["tokenized_prompt"].cuda(), "token_mask": collated["tokenized_prompt_mask"].cuda()}  # fmt: skip

    def step(model, loss_fn) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        model.zero_grad(set_to_none=True)
        loss = loss_fn()
        loss.backward()
        return loss.detach(), {n: p.grad.cpu() for n, p in model.named_parameters() if p.grad is not None}

    runs = {}
    for i in range(2 if args.repeat else 1):
        loss, grads = step(ref, lambda: ref(obs, actions, noise, time).mean())
        runs[f"ref{i}"] = (loss, convert_state_dict(grads))
        runs[f"ours{i}"] = step(policy, lambda: policy(action=actions, noise=noise, time=time, **inputs).loss)
    pairs = [("ref0", "ours0")] + ([("ref0", "ref1"), ("ours0", "ours1")] if args.repeat else [])
    for a, b in pairs:
        (la, ga), (lb, gb) = runs[a], runs[b]
        assert set(ga) == set(gb), set(ga) ^ set(gb)
        same = sum(torch.equal(ga[n], gb[n]) for n in ga)
        rel = [((ga[n].float() - gb[n].float()).norm() / ga[n].float().norm().clamp_min(1e-30)).item() for n in ga]
        print(f"{a} vs {b}: loss {la.item():.10f} / {lb.item():.10f} identical {torch.equal(la, lb)}; gradients "
              f"{same} / {len(ga)} identical, relative L2 median {sorted(rel)[len(rel) // 2]:.2e} max {max(rel):.2e}")  # fmt: skip


def _collate(items: list[dict]) -> dict:
    import jax

    return jax.tree.map(lambda *xs: torch.from_numpy(np.stack([np.asarray(x) for x in xs])), *items)


def _to_cuda(tree: dict) -> dict:
    import jax

    return jax.tree.map(lambda x: x.cuda(), tree)


if __name__ == "__main__":
    main()
