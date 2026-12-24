"""π0.5 multi-GPU training parity at step 1: openpi's `scripts/train_pytorch.py` setup (PI0Pytorch in bf16 from
`pi05_base`'s float32 conversion, forced per-layer recomputation + `gradient_checkpointing_enable`, DDP with
`find_unused_parameters=True`, its `DistributedSampler` (seed 0) batch per rank, seed 42 + rank) vs our trainer's
`shard` (FSDP2: float32 masters from the float32 weights, openpi's float32 set replicated in float32, the rest gathered in
bf16, gradients reduced in bf16 as DDP does) on the same samples per rank, each side drawing its noise and flow times
from the same per-rank RNG state, augmentation off on both (openpi's PyTorch augmentation is drawn per batch, ours per
sample). Reports each rank's loss and the reduced (rank-averaged) gradients against each other and, for both sides,
how far every reduced gradient element x is from the exact mean m of the ranks' local gradients g_r (from a second
reference backward under `no_sync`) relative to the bf16 reduction-order bound |x - m| <= (2^-8 + 2^-20) * sum_r |g_r|
(world - 1 bf16 additions, each off by at most 2^-8 of a partial sum <= sum_r |g_r|, then / world, plus one rounding
of the mean <= 2^-8 sum_r |g_r| / world; 2^-20: slack for the float32 mean). Gate (docs/models/pi05.md, "Parity
results" 8): GATE_PASS iff every rank's loss is bit-equal, no gradient is missing and OUR reduced gradients are within
the bound (the reference's deviation is reported, not gated); else GATE_FAIL.
Runs in envs/pi05_ref (openpi + openram) from openpi's root:
  CUDA_VISIBLE_DEVICES=0,1 HF_LEROBOT_HOME=~/openram/data/lerobot HF_HUB_OFFLINE=1 OPENPI_DATA_HOME=~/openram/models \\
      ~/openram/envs/pi05_ref/bin/torchrun --nproc-per-node 2 ~/openram/repo/scripts/parity/pi05_train_multi.py
"""

from __future__ import annotations

import argparse
import dataclasses
import os
import sys
from pathlib import Path

import torch
import torch.distributed as dist
from torch.distributed.tensor import DTensor

from openram.models.pi05.convert_pi05_checkpoint import convert_state_dict, load_openpi_policy
from openram.trainer.trainer import reduce_replicated, shard

sys.path.insert(0, str(Path(__file__).parent))
from pi05_train import BASE, SLOTS, _collate, _to_cuda  # pyright: ignore[reportMissingImports]


def main() -> None:
    import safetensors.torch
    from openpi.models import model as _model
    from openpi.models_pytorch.pi0_pytorch import PI0Pytorch
    from openpi.shared import normalize
    from openpi.training import config as _config
    from openpi.training import data_loader as _data

    ap = argparse.ArgumentParser()
    ap.add_argument("--batch-per-rank", type=int, default=4)
    ap.add_argument("--no-checkpointing", action="store_true", help="ours without recomputation")
    args = ap.parse_args()
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.use_deterministic_algorithms(True)
    rank, local = int(os.environ["RANK"]), int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local)
    device = torch.device("cuda", local)
    dist.init_process_group("nccl", device_id=device)
    world = dist.get_world_size()

    cfg = _config.get_config("pi05_libero")
    stats = normalize.load(BASE.parent / "pi05_libero/assets/physical-intelligence/libero")
    dc = dataclasses.replace(cfg.data.create(cfg.assets_dirs, cfg.model), norm_stats=stats)
    ds = _data.transform_dataset(_data.create_torch_dataset(dc, cfg.model.action_horizon, cfg.model), dc)
    sampler = torch.utils.data.distributed.DistributedSampler(ds, num_replicas=world, rank=rank, shuffle=True,
                                                              drop_last=True)  # fmt: skip
    indices = list(sampler)[: args.batch_per_rank]  # train_pytorch.py's first batch on this rank
    collated = _collate([ds[i] for i in indices])
    actions = collated["actions"].to(torch.float32).to(device)

    # openpi
    mcfg = dataclasses.replace(cfg.model, dtype="bfloat16", pytorch_compile_mode=None)
    ref = PI0Pytorch(mcfg).to(device)
    ref.gradient_checkpointing_enable()
    safetensors.torch.load_model(ref, str(BASE / "model.safetensors"))
    preprocess = ref._preprocess_observation
    ref._preprocess_observation = lambda obs, train=True: preprocess(obs, train=False)  # augmentation off
    ddp = torch.nn.parallel.DistributedDataParallel(ref, device_ids=[local], find_unused_parameters=True,
                                                    gradient_as_bucket_view=True)  # fmt: skip
    ddp.train()
    obs = _model.Observation.from_dict(_to_cuda({k: v for k, v in collated.items() if k != "actions"}))
    torch.manual_seed(42 + rank)
    ref_loss = ddp(obs, actions).mean()
    ref_loss.backward()
    # A copy: `.float()` of a float32 grad is the grad itself, a view of DDP's bucket (gradient_as_bucket_view), which
    # the no_sync backward below overwrites with the local gradient (run 1 of the 4-rank gate measured that).
    ref_grads = convert_state_dict(
        {n: p.grad.to(torch.float32, copy=True) for n, p in ref.named_parameters() if p.grad is not None}
    )
    for p in ref.parameters():  # the same backward without DDP's reduction: this rank's local gradients
        if p.grad is not None:
            p.grad.zero_()
    torch.manual_seed(42 + rank)
    with ddp.no_sync():
        ddp(obs, actions).mean().backward()
    local = convert_state_dict({n: p.grad for n, p in ref.named_parameters() if p.grad is not None})

    # ours
    policy = load_openpi_policy(BASE, device="cpu", dtype=torch.float32)
    policy.config = dataclasses.replace(policy.config, augment=False, gradient_checkpointing=not args.no_checkpointing)
    params = shard(
        policy, torch.bfloat16, device, reduce_dtype=torch.bfloat16, round_masters=False, cast_forward_inputs=False
    )
    policy.train()
    inputs = {f"image_{s}": collated["image"][k].to(device) for s, k in enumerate(SLOTS)}
    inputs |= {"image_masks": torch.stack([collated["image_mask"][k] for k in SLOTS], 1).to(device),
               "tokens": collated["tokenized_prompt"].to(device),
               "token_mask": collated["tokenized_prompt_mask"].to(device)}  # fmt: skip
    torch.manual_seed(42 + rank)
    loss = policy(action=actions, **inputs).loss
    loss.backward()
    reduce_replicated([p for p in params if not isinstance(p, DTensor)])
    names = {p: n for n, p in policy.named_parameters()}
    ours = {
        names[p]: (p.grad.full_tensor() if isinstance(p.grad, DTensor) else p.grad)
        for p in params
        if p.grad is not None
    }

    print(f"rank {rank}: loss ref {ref_loss.item():.10f} ours {loss.item():.10f} identical "
          f"{torch.equal(ref_loss, loss)}", flush=True)  # fmt: skip
    losses_equal = torch.tensor(int(torch.equal(ref_loss, loss)), device=device)
    dist.all_reduce(losses_equal, op=dist.ReduceOp.MIN)
    common = sorted(set(ours) & set(ref_grads) & set(local))
    over, ratio = {"ours": 0, "ref": 0}, {"ours": 0.0, "ref": 0.0}
    for n in common:  # every rank: the all-reduces
        g = local[n].float()
        mean, bound = g.clone(), g.abs()
        dist.all_reduce(mean)
        dist.all_reduce(bound)
        mean, bound = mean / world, bound * (2.0**-8 + 2.0**-20)
        for side, x in (("ours", ours[n]), ("ref", ref_grads[n])):
            err = (x.float() - mean).abs()
            over[side] += int((err > bound).sum())
            ratio[side] = max(ratio[side], (err / bound.clamp_min(1e-38)).max().item())
    if rank == 0:
        same = sum(torch.equal(ours[n], ref_grads[n]) for n in common)
        rel = sorted(((ours[n] - ref_grads[n]).norm() / ref_grads[n].norm().clamp_min(1e-30)).item() for n in common)
        print(f"{world} ranks: reduced gradients {same} / {len(common)} identical, relative L2 median "
              f"{rel[len(rel) // 2]:.2e} max {rel[-1]:.2e}; only ours {len(set(ours) - set(ref_grads))}, only ref "
              f"{len(set(ref_grads) - set(ours))}")  # fmt: skip
        groups: dict[str, list[float]] = {}
        for n in common:
            key = ".".join(n.split(".")[:2]) if n.startswith(("vlm.", "expert.", "vision.")) else n.split(".")[0]
            groups.setdefault(key, []).append(
                ((ours[n] - ref_grads[n]).norm() / ref_grads[n].norm().clamp_min(1e-30)).item()
            )
        for key, ds in sorted(groups.items()):
            print(f"  {key}: {sum(d == 0 for d in ds)} / {len(ds)} identical, max relative L2 {max(ds):.2e}")
        missing = len(set(ours) ^ set(ref_grads)) + len(set(ref_grads) - set(local))
        passed = bool(losses_equal) and missing == 0 and over["ours"] == 0
        print(f"{'GATE_PASS' if passed else 'GATE_FAIL'}: losses bit-equal on all ranks {bool(losses_equal)}; elements "
              f"over the reduction bound: ours {over['ours']} (max |x - m| / bound {ratio['ours']:.3f}), ref (not gated) "
              f"{over['ref']} ({ratio['ref']:.3f}); tensors missing on a side {missing}", flush=True)  # fmt: skip
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
