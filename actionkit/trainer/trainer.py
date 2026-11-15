"""Generic SFT trainer (plan §5): torchrun + FSDP2, AdamW with warmup / cosine, exact resume, `runs/<exp>` logging.

The loop only calls `policy(**processor(samples, "train")).loss`. Precision follows DeepSpeed ZeRO-1 with bf16
(FastWAM's setup, checked on DeepSpeed 0.18.7 + accelerate 1.12): the policy is cast to the compute dtype, trainable
parameters are kept as fp32 master weights sharded over the ranks, forward and backward run in the compute dtype,
gradients are averaged in it and applied in fp32 by AdamW. Frozen parameters are not sharded; they keep the compute
dtype. Trainable `_keep_in_fp32_modules` would still be computed in the compute dtype (no policy has them yet).
"""

from __future__ import annotations

import dataclasses
import functools
import itertools
import json
import math
import random
import time
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
import torch.distributed as dist
import yaml
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import FSDPModule, MixedPrecisionPolicy, fully_shard
from torch.distributed.tensor import DTensor
from torch.utils.data import DataLoader

from actionkit.modeling_utils import PreTrainedPolicy
from actionkit.processing_utils import PolicyProcessor
from actionkit.trainer.checkpoint import export_policy, latest_checkpoint, load_checkpoint, save_checkpoint
from actionkit.trainer.sampler import ResumableSampler


@dataclasses.dataclass(kw_only=True)
class TrainingArguments:
    output_dir: str  # runs/<exp>: config.yaml, metrics.jsonl, status.json, ckpt/ (training state), policy/ (exports)
    batch_size: int  # per rank and optimizer step
    micro_batches: int = 1  # forward / backward passes per step, each on batch_size / micro_batches samples
    num_epochs: int
    lr: float
    betas: tuple[float, float] = (0.9, 0.999)
    weight_decay: float = 0.0  # AdamW, on every trainable parameter
    warmup_ratio: float = 0.0  # linear warmup from lr / warmup_steps over int(total_steps * warmup_ratio) steps,
    min_lr_ratio: float = 0.0  # then cosine from lr down to min_lr_ratio * lr
    max_grad_norm: float = 1.0  # math.inf: no clipping (the norm is still logged)
    param_dtype: str = "bfloat16"  # compute dtype
    seed: int = 42
    num_workers: int = 0  # dataloader workers per rank: dataset decoding and the processor run there
    log_every: int = 10
    save_every: int = 0  # steps between checkpoints; one is always saved at the end
    max_steps: int | None = None  # stop early; the schedule still spans num_epochs


def lr_multiplier(step: int, *, warmup: int, total: int, min_ratio: float) -> float:
    """LR factor of the `step`-th update (0-based): linear from 1 / warmup to 1, then cosine down to `min_ratio`."""
    if step < warmup:
        return 1 / warmup + (1 - 1 / warmup) * step / warmup
    progress = (step - warmup) / max(total - warmup, 1)
    return min_ratio + (1 - min_ratio) * (1 + math.cos(math.pi * progress)) / 2


def shard(policy: PreTrainedPolicy, dtype: torch.dtype, device: torch.device) -> list[torch.nn.Parameter]:
    """FSDP2 over all ranks, one unit (the policy calls submodule methods, which per-module hooks would miss).
    Returns the trainable parameters: fp32 shards, all-gathered in `dtype` for forward / backward."""
    policy.to_dtype(dtype).to(device)
    for t in itertools.chain(policy.parameters(), policy.buffers()):
        dist.broadcast(t.data, src=0)  # every rank starts from rank 0's weights, as with DDP / DeepSpeed
    frozen = {p for p in policy.parameters() if not p.requires_grad}
    for p in policy.parameters():
        if p.requires_grad:
            p.data = p.data.float()  # master weights, from the dtype-rounded values as DeepSpeed does
    mesh = init_device_mesh(device.type, (dist.get_world_size(),))
    mp = MixedPrecisionPolicy(param_dtype=dtype, reduce_dtype=dtype)
    fully_shard(policy, mesh=mesh, mp_policy=mp, ignored_params=frozen)
    return [p for p in policy.parameters() if p.requires_grad]


def _seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # and every CUDA device


def _write_status(out: Path, **status: Any) -> None:
    tmp = out / "status.json.tmp"
    tmp.write_text(json.dumps(status) + "\n")
    tmp.replace(out / "status.json")


def train(args: TrainingArguments, policy: PreTrainedPolicy, processor: PolicyProcessor, dataset: Any) -> None:
    """Train `policy` on `dataset` (map-style: `len`, and `[i]` -> canonical sample); resumes from the latest
    complete `ckpt/step_*` in `args.output_dir`."""
    if args.batch_size % args.micro_batches:
        raise ValueError(f"batch_size {args.batch_size} is not divisible by micro_batches {args.micro_batches}")
    out = Path(args.output_dir).expanduser()
    if dist.get_rank() == 0:
        out.mkdir(parents=True, exist_ok=True)
    try:
        _train(args, policy, processor, dataset, out)
    except BaseException as e:
        if dist.get_rank() == 0:
            last = json.loads((out / "status.json").read_text()) if (out / "status.json").is_file() else {}
            _write_status(out, **(last | {"state": "failed", "error": repr(e)}))
        raise


def _train(args: TrainingArguments, policy: PreTrainedPolicy, processor: PolicyProcessor, dataset: Any, out: Path):
    rank, world = dist.get_rank(), dist.get_world_size()
    nccl = dist.get_backend() == "nccl"  # in-process gloo runs (the CPU tests) stay on CPU on a GPU host
    device = torch.device("cuda", torch.cuda.current_device()) if nccl else torch.device("cpu")
    dtype = getattr(torch, args.param_dtype)
    n = len(dataset)
    sampler = ResumableSampler(n, seed=args.seed, batch_size=args.batch_size, rank=rank, world_size=world)
    spe = sampler.steps_per_epoch
    total = spe * args.num_epochs
    stop = min(total, args.max_steps or total)
    warmup = min(int(total * args.warmup_ratio), total - 1)

    params = shard(policy, dtype, device)
    sharded = cast(FSDPModule, policy)
    optimizer = torch.optim.AdamW(params, lr=args.lr, betas=args.betas, weight_decay=args.weight_decay)
    _seed(args.seed + rank)
    step = 0
    meta = {"global_batch_size": args.batch_size * world, "dataset_len": n}
    if (ckpt := latest_checkpoint(out / "ckpt")) is not None:
        saved = load_checkpoint(ckpt, policy, optimizer)
        step = saved.pop("step")
        if saved != meta:
            raise ValueError(f"{ckpt} was trained with {saved}, this run has {meta}: the data order would differ")
        if rank == 0 and (out / "metrics.jsonl").is_file():  # drop steps logged after it by the interrupted run
            lines = (out / "metrics.jsonl").read_text().splitlines(keepends=True)
            (out / "metrics.jsonl").write_text("".join(x for x in lines if json.loads(x)["step"] <= step))
    worker_seeds = torch.Generator()  # not the global RNG (training noise); reseeded at each pass below
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        sampler=sampler,
        num_workers=args.num_workers,
        collate_fn=functools.partial(processor, mode="train"),
        pin_memory=device.type == "cuda",
        generator=worker_seeds,
    )
    if rank == 0:
        config = {"training": dataclasses.asdict(args), "world_size": world, "dataset_len": n, "total_steps": total}
        (out / "config.yaml").write_text(yaml.safe_dump(config | {"policy": policy.config.to_dict()}, sort_keys=False))
        _write_status(out, state="running", step=step, total_steps=stop)

    policy.train()
    start_step, t_start = step, time.perf_counter()
    log_step, t_log, data_s = step, t_start, 0.0
    while step < stop:
        sampler.start_step = step
        # Worker RNG (augmentation) = base + worker id, base drawn per pass from `worker_seeds` seeded by (seed, rank,
        # first step): distinct per rank and pass; a mid-epoch resume draws afresh until the next epoch. Without
        # workers the processor uses this process's RNG, which checkpoints restore.
        worker_seeds.manual_seed(hash((args.seed, rank, step)))
        t_data = time.perf_counter()
        for batch in loader:
            data_s += time.perf_counter() - t_data
            lr = args.lr * lr_multiplier(step, warmup=warmup, total=total, min_ratio=args.min_lr_ratio)
            for group in optimizer.param_groups:
                group["lr"] = lr
            losses = 0.0  # mean over micro-batches of [loss, *loss_dict], for logging
            for i, values in enumerate(zip(*(v.chunk(args.micro_batches) for v in batch.values()), strict=True)):
                last = i == args.micro_batches - 1  # reduce-scatter and reshard once per step
                sharded.set_requires_gradient_sync(last)
                sharded.set_reshard_after_backward(last)
                output = policy(**{k: v.to(device, non_blocking=True) for k, v in zip(batch, values, strict=True)})
                (output.loss / args.micro_batches).backward()
                losses += torch.stack([output.loss.detach(), *output.loss_dict.values()]) / args.micro_batches
            grad_norm = torch.nn.utils.clip_grad_norm_(params, args.max_grad_norm)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1

            if step % args.log_every == 0 or step == stop:  # this step's values; rates averaged since the last log
                losses = torch.as_tensor(losses, dtype=torch.float32)
                dist.all_reduce(losses)  # sum: gloo has no AVG
                losses = (losses / world).tolist()
                norm = grad_norm.full_tensor() if isinstance(grad_norm, DTensor) else grad_norm
                metrics = {
                    "step": step,
                    "epoch": round(step / spe, 4),
                    "loss": losses[0],
                    **{f"loss/{k}": v for k, v in zip(output.loss_dict, losses[1:], strict=True)},
                    "lr": lr,
                    "grad_norm": norm.item(),
                }
                now = time.perf_counter()
                metrics["samples_per_s"] = (step - log_step) * args.batch_size * world / (now - t_log)
                metrics["data_s"] = data_s / (step - log_step)  # per step, waiting for the dataloader
                if device.type == "cuda":
                    metrics["max_mem_gb"] = torch.cuda.max_memory_allocated() / 2**30
                log_step, t_log, data_s = step, now, 0.0
                if rank == 0:
                    eta = (stop - step) * (now - t_start) / (step - start_step)
                    with (out / "metrics.jsonl").open("a") as f:
                        f.write(json.dumps(metrics) + "\n")
                    _write_status(out, state="running", step=step, total_steps=stop, loss=losses[0], eta_s=eta)
                    print(
                        " ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in metrics.items()),
                        flush=True,
                    )

            if (args.save_every and step % args.save_every == 0) or step == stop:
                save_checkpoint(out / "ckpt" / f"step_{step:06d}", policy, optimizer, {"step": step, **meta})
            if step == stop:  # ~25 GB for FastWAM; intermediate exports can be made from ckpt/ when needed
                export_policy(out / "policy" / f"step_{step:06d}", policy, processor, dtype)
                break
            t_data = time.perf_counter()
    if rank == 0:
        _write_status(out, state="done", step=step, total_steps=stop)
