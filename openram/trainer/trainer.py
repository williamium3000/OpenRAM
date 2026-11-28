"""Generic SFT trainer (plan §5): torchrun + FSDP2, AdamW with warmup / cosine, exact resume, `runs/<exp>` logging.

The loop only calls `policy(**processor(samples, "train")).loss`. Precision follows DeepSpeed ZeRO-1 with bf16
(FastWAM's setup, checked on DeepSpeed 0.18.7 + accelerate 1.12): the policy is cast to the compute dtype, trainable
parameters are kept as fp32 master weights sharded over the ranks, forward and backward run in the compute dtype,
gradients are averaged in it and applied in fp32 by AdamW. Frozen parameters are not sharded; they keep the compute
dtype. Trainable parameters the policy's `to_dtype` keeps in float32 are replicated, computed and reduced in float32
(π0.5: openpi's float32 set). Options for the JAX recipes (openpi): masters from the unrounded float32 weights,
float32 gradient reduction, EMA, the policy's own input dtypes.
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

from openram.modeling_utils import PreTrainedPolicy
from openram.processing_utils import PolicyProcessor
from openram.trainer.checkpoint import export_policy, latest_checkpoint, load_checkpoint, prune, save_checkpoint
from openram.trainer.sampler import ResumableSampler


@dataclasses.dataclass(kw_only=True)
class TrainingArguments:
    output_dir: str  # runs/<exp>: config.yaml, metrics.jsonl, status.json, ckpt/ (training state), policy/ (exports)
    batch_size: int  # per rank and optimizer step
    micro_batches: int = 1  # forward / backward passes per step, each on batch_size / micro_batches samples
    num_epochs: int
    total_steps: int | None = None  # the schedule's and the run's length in steps instead (the data cycles)
    lr: float
    lr_groups: dict[str, float] = dataclasses.field(default_factory=dict)  # module name -> its parameters' lr (the
    # rest: `lr`), all scaled by the same schedule (StarVLA's per-module learning rates)
    betas: tuple[float, float] = (0.9, 0.999)
    weight_decay: float = 0.0  # AdamW, on every trainable parameter
    warmup_ratio: float = 0.0  # linear warmup from lr / warmup_steps over int(total_steps * warmup_ratio) steps,
    hf_warmup: bool = False  # instead transformers' warmup: from lr 0 (the first update) over ceil(...) steps,
    min_lr_ratio: float = 0.0  # then cosine from lr down to min_lr_ratio * lr
    warmup_start: float | None = None  # first warmup LR factor instead (optax's warmup: 1 / (warmup + 1))
    max_grad_norm: float = 1.0  # math.inf: no clipping (the norm is still logged)
    deepspeed_clipping: bool = False  # DeepSpeed ZeRO-1/2's norm and scale (`clip_grad_norm_deepspeed`)
    param_dtype: str = "bfloat16"  # compute dtype
    reduce_dtype: str | None = None  # dtype gradients are reduced across ranks in (None: param_dtype)
    round_master_weights: bool = True  # fp32 masters from the param_dtype-rounded weights (DeepSpeed); False: from the
    # policy's own weights (JAX: fp32 params, bf16 compute)
    master_weights: bool = (
        True  # False: no fp32 masters, AdamW on the param_dtype weights (and states) themselves (VLA-0)
    )
    cast_forward_inputs: bool = (
        True  # FSDP2 casts float model inputs to param_dtype; False: the policy gets them as is
    )
    ema_decay: float | None = None  # EMA of the fp32 weights after every update (JAX / openpi); exported instead
    seed: int = 42
    seed_per_rank: bool = (
        True  # training RNG seeded with seed + rank; False: seed on every rank (HF Trainer's set_seed)
    )
    num_workers: int = 0  # dataloader workers per rank: dataset decoding and the processor run there
    shard_data: bool = True  # False: every rank shuffles the whole dataset itself, an epoch = n / batch_size steps
    # (a DataLoader per rank without DistributedSampler: VLA-0's reference)
    shuffle: bool = True  # False: the dataset order, the epoch in the index (`ResumableSampler`; StarVLA's mixture)
    log_every: int = 10
    save_every: int = 0  # steps between saves (training state ckpt/ + policy export policy/); always one at the end
    save_max: int | None = 1  # saves kept in each of ckpt/ and policy/, the oldest deleted first; None: all
    max_steps: int | None = None  # stop early; the schedule still spans num_epochs


def lr_multiplier(
    step: int, *, warmup: int, total: int, min_ratio: float, from_zero: bool = False, start: float | None = None
) -> float:
    """LR factor of the `step`-th update (0-based): linear from `start` (default 1 / warmup, 0 if `from_zero`) to 1,
    then cosine down to `min_ratio`."""
    if step < warmup:
        start = start if start is not None else 0.0 if from_zero else 1 / warmup
        return start + (1 - start) * step / warmup
    progress = (step - warmup) / max(total - warmup, 1)
    return min_ratio + (1 - min_ratio) * (1 + math.cos(math.pi * progress)) / 2


def shard(
    policy: PreTrainedPolicy,
    dtype: torch.dtype,
    device: torch.device,
    reduce_dtype: torch.dtype | None = None,
    round_masters: bool = True,
    cast_forward_inputs: bool = True,
    master_weights: bool = True,
) -> list[torch.nn.Parameter]:
    """FSDP2 over all ranks: one unit for the policy (it calls submodule methods, which per-module hooks would miss),
    plus one per `policy._fsdp_modules` module. Trainable parameters that `policy.to_dtype(dtype)` keeps in float32 are
    not sharded: replicated float32 on every rank (their gradients all-reduced by `reduce_replicated`), so their
    modules keep the autograd graph of the plain module (FSDP units' hooks would reorder bf16 gradient sums); each of
    them must get a gradient on every rank or on none (their all-reduces are matched by order). Returns
    the trainable parameters: fp32 shards (masters from the `dtype`-rounded weights, or from the policy's own if not
    `round_masters`; without `master_weights` the `dtype` weights themselves), all-gathered in `dtype` for forward /
    backward, gradients reduced in `reduce_dtype` (default `dtype`)."""
    masters = (
        None if round_masters else {p: p.detach().float().clone() for p in policy.parameters() if p.requires_grad}
    )
    policy.to_dtype(dtype).to(device)
    keep_fp32 = {p for p in policy.parameters() if p.requires_grad and p.dtype == torch.float32 != dtype}
    for p in policy.parameters():
        if p.requires_grad and master_weights:  # from the dtype-rounded values (DeepSpeed), or the original ones
            p.data = p.data.float() if masters is None else masters[p].to(device)
    for t in itertools.chain(policy.parameters(), policy.buffers()):
        dist.broadcast(t.data, src=0)  # every rank starts from rank 0's weights, as with DDP / DeepSpeed
    frozen = {p for p in policy.parameters() if not p.requires_grad}
    mesh = init_device_mesh(device.type, (dist.get_world_size(),))
    mp = MixedPrecisionPolicy(
        param_dtype=dtype, reduce_dtype=reduce_dtype or dtype, cast_forward_inputs=cast_forward_inputs
    )
    # `ignored_params` only when needed: torch 2.6 (StarVLA's reference stack, for bit parity) does not have it
    ignore = lambda s: {"ignored_params": s} if s else {}  # noqa: E731
    for module in policy.modules():
        if type(module).__name__ in policy._fsdp_modules:
            fully_shard(module, mesh=mesh, mp_policy=mp, **ignore(keep_fp32))
    fully_shard(policy, mesh=mesh, mp_policy=mp, **ignore(frozen | keep_fp32))
    if dist.get_world_size() == 1 and device.type == "cuda":
        # NCCL 2.21 / 2.26 on one rank: an AVG (or PreMulSum) reduce-scatter leaves the tail of some sizes unwritten
        # (532487 elements: the last 7, a whole bias gradient), FSDP2's default for bf16 / fp32; SUM (= the mean of one
        # rank) is exact (scripts/parity/starvla_train.py found it). FSDP2 sets the op per param group, privately.
        for module in policy.modules():
            if isinstance(module, FSDPModule) and (group := module._get_fsdp_state()._fsdp_param_group) is not None:
                group.reduce_scatter_reduce_op = dist.ReduceOp.SUM  # pyright: ignore[reportAttributeAccessIssue]
    return [p for p in policy.parameters() if p.requires_grad]


def reduce_replicated(replicated: list[torch.nn.Parameter]) -> None:
    """Average the gradients of the replicated (float32-kept) parameters over the ranks."""
    for p in replicated:
        if p.grad is not None:  # the same on every rank (see `shard`)
            dist.all_reduce(p.grad)
            p.grad.div_(dist.get_world_size())


def clip_grad_norm(
    params: list[torch.nn.Parameter], replicated: list[torch.nn.Parameter], max_norm: float
) -> torch.Tensor:
    """`torch.nn.utils.clip_grad_norm_` over sharded and replicated parameters (it cannot stack their norms)."""
    plain = [p.grad for p in replicated if p.grad is not None]
    if not plain:
        return torch.nn.utils.clip_grad_norm_(params, max_norm)
    sharded = [p.grad for p in params if isinstance(p, DTensor) and p.grad is not None]
    norm = torch.nn.utils.get_total_norm(sharded)
    norm = norm.full_tensor() if isinstance(norm, DTensor) else norm
    total = torch.linalg.vector_norm(torch.stack([norm, torch.nn.utils.get_total_norm(plain).to(norm.device)]))
    for grads in (sharded, plain):
        torch.nn.utils.clip_grads_with_norm_(grads, max_norm, total)
    return total


def clip_grad_norm_deepspeed(groups: list[list[torch.nn.Parameter]], max_norm: float) -> torch.Tensor:
    """DeepSpeed 0.16.9 ZeRO-1/2 (`scaled_global_norm`, `get_grad_norm_direct`, `unscale_and_clip_grads`): per param
    group the float64 norms of this rank's gradient shards, squared, summed, as float32, summed over the ranks, square
    root; the L2 norm over the groups; gradients times 1 / max((norm + 1e-6) / max_norm, 1). Sharded parameters only
    (a replicated gradient would be counted once per rank)."""
    norms = []
    for group in groups:
        local = [p.grad.to_local() if isinstance(p.grad, DTensor) else p.grad for p in group if p.grad is not None]
        sq = torch.stack([torch.linalg.vector_norm(g.double()) for g in local]).square().sum().float()
        dist.all_reduce(sq)
        norms.append(sq.sqrt())
    norm = torch.linalg.vector_norm(torch.stack(norms))
    scale = 1.0 / torch.clamp((norm + 1e-6) / max_norm, min=1.0)
    for group in groups:
        for p in group:
            if p.grad is not None:
                (p.grad.to_local() if isinstance(p.grad, DTensor) else p.grad).mul_(scale)
    return norm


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
    sampler = ResumableSampler(
        n, seed=args.seed, batch_size=args.batch_size, rank=rank, world_size=world, shard=args.shard_data,
        shuffle=args.shuffle,
    )  # fmt: skip
    spe = sampler.steps_per_epoch
    total = args.total_steps or spe * args.num_epochs
    stop = min(total, args.max_steps or total)
    warmup = math.ceil(total * args.warmup_ratio) if args.hf_warmup else min(int(total * args.warmup_ratio), total - 1)

    reduce_dtype = getattr(torch, args.reduce_dtype) if args.reduce_dtype else None
    params = shard(
        policy, dtype, device, reduce_dtype, args.round_master_weights, args.cast_forward_inputs, args.master_weights
    )
    sharded = cast(FSDPModule, policy)
    replicated = [p for p in params if not isinstance(p, DTensor)]  # the float32-kept ones (see `shard`)
    if args.deepspeed_clipping and replicated:
        raise ValueError("deepspeed_clipping supports sharded parameters only")
    names = {p: n for n, p in policy.named_parameters()}
    lr_of = {
        p: next((lr for m, lr in args.lr_groups.items() if names[p].startswith(m + ".")), args.lr) for p in params
    }
    groups = []  # per lr, in the order of `lr_groups` then the rest; foreach kernels cannot mix sharded and replicated
    for lr in dict.fromkeys([*args.lr_groups.values(), args.lr]):
        for kind in (True, False):
            g = [p for p in params if lr_of[p] == lr and isinstance(p, DTensor) == kind]
            groups += [{"params": g, "lr": lr}] if g else []
    base_lrs = [g["lr"] for g in groups]
    optimizer = torch.optim.AdamW(groups, lr=args.lr, betas=args.betas, weight_decay=args.weight_decay)
    # EMA of the fp32 weights (sharded like them), from the initial weights, updated after every optimizer step
    ema = {names[p]: p.detach().clone() for p in params} if args.ema_decay is not None else None
    _seed(args.seed + rank if args.seed_per_rank else args.seed)
    step = 0
    meta = {"global_batch_size": args.batch_size * world, "dataset_len": n}
    if (ckpt := latest_checkpoint(out / "ckpt")) is not None:
        saved = load_checkpoint(ckpt, policy, optimizer, ema)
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
            mult = lr_multiplier(
                step, warmup=warmup, total=total, min_ratio=args.min_lr_ratio, from_zero=args.hf_warmup,
                start=args.warmup_start,
            )  # fmt: skip
            lr = args.lr * mult
            for group, base_lr in zip(optimizer.param_groups, base_lrs, strict=True):
                group["lr"] = base_lr * mult
            losses = 0.0  # mean over micro-batches of [loss, *loss_dict], for logging
            for i, values in enumerate(zip(*(v.chunk(args.micro_batches) for v in batch.values()), strict=True)):
                last = i == args.micro_batches - 1  # reduce-scatter and reshard once per step
                sharded.set_requires_gradient_sync(last)
                sharded.set_reshard_after_backward(last, recurse=False)  # `_fsdp_modules` units: after each pass
                output = policy(**{k: v.to(device, non_blocking=True) for k, v in zip(batch, values, strict=True)})
                (output.loss / args.micro_batches).backward()
                losses += torch.stack([output.loss.detach(), *output.loss_dict.values()]) / args.micro_batches
            reduce_replicated(replicated)
            if args.deepspeed_clipping:
                grad_norm = clip_grad_norm_deepspeed([g["params"] for g in optimizer.param_groups], args.max_grad_norm)
            else:
                grad_norm = clip_grad_norm(params, replicated, args.max_grad_norm)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            if ema is not None and args.ema_decay is not None:  # openpi (JAX): decay * ema + (1 - decay) * params
                with torch.no_grad():
                    for p in params:
                        ema[names[p]].mul_(args.ema_decay).add_(p, alpha=1 - args.ema_decay)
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
                save_checkpoint(out / "ckpt" / f"step_{step:06d}", policy, optimizer, {"step": step, **meta}, ema)
                with torch.no_grad():  # export the EMA weights (as openpi's checkpoints hold them), then restore
                    trained = [p.detach().clone() for p in params] if ema is not None else None
                    if ema is not None:
                        for p in params:
                            p.copy_(ema[names[p]])
                    export_policy(out / "policy" / f"step_{step:06d}", policy, processor, dtype)
                    if trained is not None:
                        for p, w in zip(params, trained, strict=True):
                            p.copy_(w)
                if rank == 0:
                    prune(out / "ckpt", args.save_max)
                    prune(out / "policy", args.save_max)
                dist.barrier()
            if step == stop:
                break
            t_data = time.perf_counter()
    if rank == 0:
        _write_status(out, state="done", step=step, total_steps=stop)
