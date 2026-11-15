"""FastWAM training throughput, per phase: ours (`FastWAMPolicy`, as recipes/fast_wam_libero.py trains it) vs the
reference (`FastWAMOptionalIDM.training_loss`, as its trainer calls it); ours on the recipe's LIBERO batches, the
reference on one batch of the same shapes (its env cannot decode our videos).

A whole training step of the 6.02B trainable parameters fits on no single 80 GB GPU for either side (fp32 master
weights + AdamW state alone are 72 GB), so a step is measured in parts:
  ours / ref  one pass of `batch` samples on one GPU, bf16 weights, plain module (no FSDP / DeepSpeed wrapper): data
              wait, T5, VAE, DiT forward (rest of the loss), backward (incl. recompute). Steps alternate between
              CUDA-synchronized phase timers and no inner syncs (wall time of the pass only).
  opt         the optimizer step of one rank: AdamW (+ the trainer's grad-norm) on the fp32 shards of the trainable
              parameters, 1 / `shards` of each along dim 0 as FSDP2 cuts them; foreach (trainer) vs fused, plain vs DTensor.
  comm        (torchrun) FSDP2's per-step collectives for its one unit: all-gather of the bf16 parameters and
              reduce-scatter of the bf16 gradients, 6.02B elements each.
  fsdp        (torchrun) the trainer's whole step (FSDP2 `shard`, micro-batches of 16, grad-norm, AdamW), per phase.
Weights are random (speed does not depend on their values).

  python scripts/bench/fast_wam_train_bench.py ours <out> [batch=16 steps=40 warmup=10 no_ckpt_layers=0 vae_compile=0]
  python scripts/bench/fast_wam_train_bench.py ref <out> [batch=4 text=cache|t5 ...]   # fastwam_ref env
  python scripts/bench/fast_wam_train_bench.py opt <out> [shards=8 steps=20]
  torchrun --nproc-per-node 2 scripts/bench/fast_wam_train_bench.py comm <out>
  torchrun --nproc-per-node 4 scripts/bench/fast_wam_train_bench.py fsdp <out> [micro_batches=2 text_cache=0]
`no_ckpt_layers=k`: the first k MoT layers are not checkpointed. `vae_compile=1`: the VAE encode runs through
`torch.compile(backend="cudagraphs")`, as the reference's. `profile=1`: GPU kernel time by kind (profile.txt). `layers=n`: n DiT (and T5) layers, for smoke tests.
Writes <out>/metrics.jsonl (one line per measured step), <out>/summary.json and <out>/status.json.
"""

from __future__ import annotations

import functools
import importlib.util
import itertools
import json
import os
import statistics
import sys
import time
from pathlib import Path
from typing import cast

import torch
from torch.utils.checkpoint import checkpoint as torch_checkpoint

REPO = Path(__file__).resolve().parents[2]
MODELS = Path("~/actionkit/models").expanduser()
GB = 2**30


class Timer:
    """Synchronized wall times of named phases (`sync=False`: no syncs, nothing recorded)."""

    def __init__(self):
        self.sync, self.times = True, {}

    def wrap(self, name, fn):
        @functools.wraps(fn)
        def timed(*args, **kwargs):
            if not self.sync:
                return fn(*args, **kwargs)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            out = fn(*args, **kwargs)
            torch.cuda.synchronize()
            self.times[name] = self.times.get(name, 0.0) + time.perf_counter() - t0
            return out

        return timed


def load_recipe():
    spec = importlib.util.spec_from_file_location("recipe", REPO / "recipes/fast_wam_libero.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def build_data(config, batch: int, num_workers: int = 8):
    """The recipe's dataset, processor and loader (the trainer's: sampler, workers running the processor)."""
    from actionkit.data import libero
    from actionkit.models.fast_wam import FastWAMProcessor
    from actionkit.models.fast_wam.convert_fast_wam_checkpoint import released_norm_stats
    from actionkit.trainer.sampler import ResumableSampler

    recipe = load_recipe()
    data = Path("~/actionkit/data/LIBERO-fastwam/lerobot_v30").expanduser()
    req = config.data_requirements()
    dataset = torch.utils.data.ConcatDataset(
        [recipe.LiberoDataset(data / f"{s}_no_noops_lerobot", req) for s in recipe.SUITES]
    )
    stats = released_norm_stats(
        MODELS / "yuanty/fastwam/libero_optional_idm_2cam224_dataset_stats.json", libero.EMBODIMENT
    )
    tokenizer = MODELS / "Wan-AI/Wan2.1-T2V-1.3B/google/umt5-xxl/tokenizer.json"
    processor = FastWAMProcessor(config, stats, tokenizer_file=tokenizer)
    sampler = ResumableSampler(len(dataset), seed=42, batch_size=batch, rank=0, world_size=1)
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=batch, sampler=sampler, num_workers=num_workers, pin_memory=True,
        collate_fn=functools.partial(processor, mode="train"), generator=torch.Generator(),
    )  # fmt: skip
    return dataset, processor, loader


def cpu_costs(dataset, processor, batch: int, reps: int = 3) -> dict:
    """Per batch, in one process: dataset decoding (`dataset[i]`) and the processor (the loader's workers run both)."""
    t_data = t_proc = 0.0
    for r in range(reps):
        t0 = time.perf_counter()
        samples = [dataset[(r * 7919 + i * 104729) % len(dataset)] for i in range(batch)]
        t1 = time.perf_counter()
        processor(samples, mode="train")
        t_data, t_proc = t_data + t1 - t0, t_proc + time.perf_counter() - t1
    return {"decode_s_per_batch": t_data / reps, "processor_s_per_batch": t_proc / reps}


def run_passes(out: Path, step_fn, loader, args: dict, timer: Timer) -> dict:
    """`step_fn(batch)` -> loss, then backward. Even steps: synced phase timers; odd steps: wall time only."""
    steps, warmup = int(args.get("steps", 40)), int(args.get("warmup", 10))
    rows, it = [], iter(loader)
    torch.cuda.reset_peak_memory_stats()
    for step in range(warmup + 2 * steps):
        timer.sync, timer.times = step % 2 == 0, {}
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        batch = next(it)
        t_data = time.perf_counter() - t0
        loss = timer.wrap("forward", step_fn)(batch)
        timer.wrap("backward", loss.backward)()
        torch.cuda.synchronize()
        row = {"step": step, "synced": timer.sync, "data_wait": t_data, "pass": time.perf_counter() - t0 - t_data}
        row |= timer.times
        if step >= warmup:
            rows.append(row)
            with (out / "metrics.jsonl").open("a") as f:
                f.write(json.dumps(row) + "\n")
        if step == warmup - 1:
            torch.cuda.reset_peak_memory_stats()
    if int(args.get("profile", 0)):  # GPU kernel time of 2 unsynced passes, by kind
        timer.sync = False
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
            for _ in range(2):
                step_fn(next(it)).backward()
            torch.cuda.synchronize()
        kernels = [e for e in prof.key_averages() if e.self_device_time_total > 0]
        kinds = {
            "attention": ("fmha", "flash", "attention"),
            "conv": ("conv", "implicit", "winograd", "cudnn"),
            "gemm": ("gemm", "cutlass", "sm80_xmma", "splitk"),
        }  # fmt: skip  (first match wins)
        by_kind: dict = {}
        for e in kernels:
            kind = next((k for k, keys in kinds.items() if any(x in e.key.lower() for x in keys)), "other")
            by_kind[kind] = by_kind.get(kind, 0.0) + e.self_device_time_total / 2e6  # s per pass
        top = sorted(kernels, key=lambda e: -e.self_device_time_total)[:40]
        (out / "profile.txt").write_text(
            "".join(f"{e.self_device_time_total / 2e6:.4f}s {e.count // 2:6d}x {e.key[:150]}\n" for e in top)
        )
    synced = [r for r in rows if r["synced"]]
    phases = {k: statistics.mean(r[k] for r in synced) for k in synced[0] if k not in ("step", "synced", "pass")}
    phases["dit_forward"] = phases["forward"] - sum(phases.get(k, 0.0) for k in ("h2d", "t5", "vae"))
    unsynced = [r["pass"] for r in rows if not r["synced"]]
    batch_size = int(args.get("batch", 16))
    return {
        "pass_s": statistics.mean(unsynced),
        "pass_s_stdev": statistics.stdev(unsynced),
        "pass_s_synced": statistics.mean(r["pass"] for r in synced),
        "samples_per_s": batch_size / statistics.mean(unsynced),
        "phases_s": phases,
        "max_mem_gb": torch.cuda.max_memory_allocated() / GB,
        "max_reserved_gb": torch.cuda.max_memory_reserved() / GB,
        "measured_steps": len(rows),
        **({"gpu_kernel_s_per_pass": by_kind} if int(args.get("profile", 0)) else {}),
    }


def ours(out: Path, args: dict) -> dict:
    from actionkit.models.backbone.wan.dit import WanDiTConfig
    from actionkit.models.backbone.wan.text_encoder import WanTextEncoderConfig
    from actionkit.models.fast_wam import FastWAMConfig, FastWAMPolicy, modeling_fast_wam

    batch, layers = int(args.get("batch", 16)), int(args.get("layers", 30))
    config = FastWAMConfig()
    if layers != 30:
        config = FastWAMConfig(
            video=WanDiTConfig(num_layers=layers), text_encoder=WanTextEncoderConfig(num_layers=layers)
        )
    dataset, processor, loader = build_data(config, batch)
    report: dict = {}
    torch.set_default_dtype(torch.bfloat16)  # random init, directly in the compute dtype
    with torch.device("cuda"):
        policy = FastWAMPolicy(config)
    torch.set_default_dtype(torch.float32)
    policy.to_dtype(torch.bfloat16).train()

    if k := int(args.get("no_ckpt_layers", 0)):  # skip `checkpoint` for the first k layer calls of each forward
        calls = itertools.count()

        def checkpoint(fn, *a, **kw):
            if next(calls) % layers < k:
                return fn(*a)
            return torch_checkpoint(fn, *a, **kw)

        modeling_fast_wam.checkpoint = checkpoint  # type: ignore[attr-defined]
    timer = Timer()
    policy.encode_text = timer.wrap("t5", policy.encode_text)
    encode = policy.vae.encode
    if int(args.get("vae_compile", 0)):
        encode = torch.compile(encode, backend="cudagraphs", fullgraph=True)
        compiled = encode
        encode = lambda v: compiled(v).clone()  # noqa: E731  the reference's: outputs of cudagraphs are reused
    policy.vae.encode = timer.wrap("vae", encode)
    params = [p for p in policy.parameters() if p.requires_grad]
    report["trainable_params"] = sum(p.numel() for p in params)

    def step(b):
        for p in params:
            p.grad = None
        b = timer.wrap("h2d", lambda: {k: v.to("cuda", non_blocking=True) for k, v in b.items()})()
        return policy(**b).loss

    report |= run_passes(out, step, loader, args, timer)
    # After the loader's workers: video decoders opened here before the fork would be corrupted in them.
    return report | {"cpu": cpu_costs(dataset, processor, batch)}


def ref(out: Path, args: dict) -> dict:
    from fastwam.trainer import Wan22Trainer
    from fastwam.utils.config_resolvers import register_default_resolvers
    from hydra import compose, initialize_config_dir
    from hydra.utils import instantiate

    from actionkit.models.fast_wam import FastWAMConfig

    batch, layers, text = int(args.get("batch", 4)), int(args.get("layers", 30)), args.get("text", "cache")
    c = FastWAMConfig()
    # The fastwam_ref env cannot decode our videos (its torchcodec does not load): one batch of the processor's
    # shapes and dtypes, reused (speed does not depend on the values); the reference's own loader is not timed.
    f, (h, w) = 1 + c.action_horizon // c.video_stride, c.image_size
    data = {
        "video": torch.rand(batch, 3, f, h, w * len(c.cameras)) * 2 - 1,
        "frame_is_pad": torch.zeros(batch, f, dtype=torch.bool),
        "action": torch.rand(batch, c.action_horizon, c.action_dim) * 2 - 1,
        "action_is_pad": torch.zeros(batch, c.action_horizon, dtype=torch.bool),
        "proprio": torch.rand(batch, c.proprio_dim) * 2 - 1,
    }
    loader = itertools.repeat({k: v.pin_memory() for k, v in data.items()})
    context = torch.randn(batch, c.text_len, c.video.text_dim, dtype=torch.bfloat16).pin_memory()
    context_mask = torch.ones(batch, c.text_len, dtype=torch.bool)
    register_default_resolvers()
    overrides = [
        "task=libero_optional_idm_2cam224_1e-4",
        f"model.load_text_encoder={text == 't5'}",
        "model.skip_dit_load_from_pretrain=true",  # random DiT weights
        "model.action_dit_pretrained_path=null",
    ]
    if layers != 30:
        overrides += [f"model.video_dit_config.num_layers={layers}", f"model.action_dit_config.num_layers={layers}"]
    with initialize_config_dir(config_dir=f"{os.environ['AK_ROOT']}/third_party/FastWAM/configs", version_base="1.3"):
        cfg = compose("train.yaml", overrides=overrides)
    model = instantiate(cfg.model, model_dtype=torch.bfloat16, device="cuda")
    Wan22Trainer._apply_dit_only_train_mode(model)  # its trainer's: DiT + proprio encoder trained, in train mode
    params = [p for p in model.parameters() if p.requires_grad]
    timer = Timer()
    model._encode_video_latents = timer.wrap("vae", model._encode_video_latents)
    model.encode_prompt = timer.wrap("t5", model.encode_prompt)

    def step(b):
        for p in params:
            p.grad = None
        b = timer.wrap("h2d", lambda: {k: v.to("cuda", non_blocking=True) for k, v in b.items()})()
        sample = {
            "video": b["video"], "action": b["action"], "action_is_pad": b["action_is_pad"],
            "image_is_pad": b["frame_is_pad"], "proprio": b["proprio"][:, None],
        }  # fmt: skip
        if text == "t5":  # padded to `text_len` tokens: any prompt costs the same
            sample["prompt"] = [c.prompt.format(task="put the black bowl on the plate")] * batch
        else:  # the reference's loader reads cached embeddings: CPU tensors, moved by `build_inputs`
            sample["context"], sample["context_mask"] = context, context_mask
        return model.training_loss(sample)[0]

    report = {"trainable_params": sum(p.numel() for p in params), "text": text}
    return report | run_passes(out, step, loader, args, timer)


def opt(out: Path, args: dict) -> dict:
    """AdamW on one rank's fp32 shards (the trainer's call: `clip_grad_norm_(params, inf)` then `step()`)."""
    import torch.distributed as dist
    from torch.distributed.tensor import DTensor, Shard

    from actionkit.models.fast_wam import FastWAMConfig
    from actionkit.models.fast_wam.modeling_fast_wam import FastWAMCore

    shards, steps = int(args.get("shards", 8)), int(args.get("steps", 20))
    with torch.device("meta"):
        shapes = [p.shape for p in FastWAMCore(FastWAMConfig()).parameters()]
    shapes = [(-(-s[0] // shards), *s[1:]) for s in shapes]
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29731")
    dist.init_process_group("nccl", rank=0, world_size=1, device_id=torch.device("cuda", 0))
    mesh = torch.distributed.device_mesh.init_device_mesh("cuda", (1,))
    gen = torch.Generator("cuda").manual_seed(0)
    report: dict = {"shards": shards, "numel": sum(torch.Size(s).numel() for s in shapes)}
    finals = {}
    for name, kw, dtensor in [
        ("foreach", {}, False),
        ("fused", {"fused": True}, False),
        ("foreach_dtensor", {}, True),
    ]:
        gen.manual_seed(0)
        params = [torch.nn.Parameter(torch.randn(s, device="cuda", generator=gen)) for s in shapes]
        grads = [torch.randn(s, device="cuda", generator=gen) * 1e-3 for s in shapes]
        if dtensor:  # the trainer's parameters are DTensors (FSDP2's Shard(0)); on one rank, the same local tensors
            params = [torch.nn.Parameter(DTensor.from_local(p.data, mesh, [Shard(0)])) for p in params]
            grads = [DTensor.from_local(g, mesh, [Shard(0)]) for g in grads]
        optimizer = torch.optim.AdamW(params, lr=1e-4, betas=(0.9, 0.95), weight_decay=1e-2, **kw)
        t_norm, t_step = [], []
        for i in range(steps):
            for p, g in zip(params, grads, strict=True):
                p.grad = g
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            torch.nn.utils.clip_grad_norm_(params, float("inf"))
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            optimizer.step()
            torch.cuda.synchronize()
            if i >= 3:
                t_norm.append(t1 - t0)
                t_step.append(time.perf_counter() - t1)
        report[name] = {"grad_norm_s": statistics.mean(t_norm), "step_s": statistics.mean(t_step),
                        "max_mem_gb": torch.cuda.max_memory_allocated() / GB}  # fmt: skip
        finals[name] = [(p.to_local() if isinstance(p, DTensor) else p).detach().clone() for p in params]
        del params, grads, optimizer
        torch.cuda.empty_cache()
    report["fused_bit_equal_foreach"] = all(map(torch.equal, finals["fused"], finals["foreach"]))
    report["fused_max_abs_diff"] = max(
        (a - b).abs().max().item() for a, b in zip(finals["fused"], finals["foreach"], strict=True)
    )
    dist.destroy_process_group()
    return report


def fsdp(out: Path, args: dict) -> dict:
    """(torchrun) The trainer's step on its FSDP2 setup (`shard`, micro-batch loop, grad-norm, AdamW), per phase."""
    import torch.distributed as dist
    from torch.distributed.fsdp import FSDPModule

    from actionkit.models.fast_wam import FastWAMConfig, FastWAMPolicy
    from actionkit.trainer.trainer import shard

    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", device_id=device)
    world, micro = dist.get_world_size(), int(args.get("micro_batches", 2))
    steps, warmup = int(args.get("steps", 10)), int(args.get("warmup", 4))
    config = FastWAMConfig()
    _, _, loader = build_data(config, 16 * micro)
    torch.set_default_dtype(torch.bfloat16)
    with torch.device("cuda"):
        policy = FastWAMPolicy(config)
    torch.set_default_dtype(torch.float32)
    if int(args.get("text_cache", 0)):  # no T5 on the GPU: the context comes precomputed (here: zeros)
        policy.text_encoder = torch.nn.Module()
        c = config
        policy.encode_text = lambda ids, mask: torch.zeros(
            *ids.shape, c.video.text_dim, device=device, dtype=torch.bfloat16
        )  # type: ignore[method-assign]
    params = shard(policy, torch.bfloat16, device)
    sharded = cast(FSDPModule, policy)
    optimizer = torch.optim.AdamW(params, lr=1e-4, betas=(0.9, 0.95), weight_decay=1e-2)
    policy.train()
    timer, rows, it = Timer(), [], iter(loader)
    for step in range(warmup + 2 * steps):
        timer.sync, timer.times = step % 2 == 0, {}
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        batch = next(it)
        for i, values in enumerate(zip(*(v.chunk(micro) for v in batch.values()), strict=True)):
            last = i == micro - 1
            sharded.set_requires_gradient_sync(last)
            sharded.set_reshard_after_backward(last)
            inputs = {k: v.to(device, non_blocking=True) for k, v in zip(batch, values, strict=True)}
            loss = timer.wrap(f"forward_{i}", lambda inputs=inputs: policy(**inputs).loss)()
            timer.wrap(f"backward_{i}", (loss / micro).backward)()
        timer.wrap("grad_norm", torch.nn.utils.clip_grad_norm_)(params, float("inf"))
        timer.wrap("optimizer", optimizer.step)()
        timer.wrap("zero_grad", optimizer.zero_grad)(set_to_none=True)
        torch.cuda.synchronize()
        if step >= warmup:
            rows.append({"step": step, "synced": timer.sync, "step_s": time.perf_counter() - t0} | timer.times)
    if dist.get_rank() == 0:
        with (out / "metrics.jsonl").open("a") as f:
            f.writelines(json.dumps(r) + "\n" for r in rows)
    synced = [r for r in rows if r["synced"]]
    unsynced = [r["step_s"] for r in rows if not r["synced"]]
    report = {
        "world": world,
        "micro_batches": micro,
        "step_s": statistics.mean(unsynced),
        "samples_per_s_per_gpu": 16 * micro / statistics.mean(unsynced),
        "phases_s": {k: statistics.mean(r[k] for r in synced) for k in synced[0] if k not in ("step", "synced")},
        "max_mem_gb": torch.cuda.max_memory_allocated() / GB,
        "max_reserved_gb": torch.cuda.max_memory_reserved() / GB,
        "alloc_retries": torch.cuda.memory_stats()["num_alloc_retries"],  # cudaFree + retry: device-wide syncs
        "alloc_conf": os.environ.get("PYTORCH_CUDA_ALLOC_CONF"),
    }
    dist.destroy_process_group()
    return report if int(os.environ["RANK"]) == 0 else {}


def comm(out: Path, args: dict) -> dict:
    """FSDP2's collectives for one unit of all trainable parameters, bf16: all-gather (forward) and reduce-scatter."""
    import torch.distributed as dist

    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", device_id=device)
    numel = -(-6_020_710_599 // world) * world
    full = torch.empty(numel, dtype=torch.bfloat16, device=device).normal_()
    shard = torch.empty(numel // world, dtype=torch.bfloat16, device=device).normal_()
    times: dict = {"all_gather": [], "reduce_scatter": []}
    for i in range(int(args.get("steps", 10)) + 2):
        for name, fn in [("all_gather", dist.all_gather_into_tensor), ("reduce_scatter", dist.reduce_scatter_tensor)]:
            dist.barrier()
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            fn(full, shard) if name == "all_gather" else fn(shard, full)
            torch.cuda.synchronize()
            if i >= 2:
                times[name].append(time.perf_counter() - t0)
    report: dict = {"world": world, "numel": numel}
    for name, ts in times.items():
        s = statistics.mean(ts)
        report[name] = {"s": s, "busbw_gb_s": numel * 2 * (world - 1) / world / s / 1e9}
    dist.destroy_process_group()
    return report if rank == 0 else {}


def main() -> None:
    mode, out = sys.argv[1], Path(sys.argv[2]).expanduser()
    args = {k: v for k, v in (a.split("=", 1) for a in sys.argv[3:])}
    out.mkdir(parents=True, exist_ok=True)
    report = {"mode": mode, "args": args, "gpu": torch.cuda.get_device_name(), "torch": torch.__version__}
    report |= {"ours": ours, "ref": ref, "opt": opt, "fsdp": fsdp, "comm": comm}[mode](out, args)
    if mode not in ("fsdp", "comm") or int(os.environ["RANK"]) == 0:
        (out / "summary.json").write_text(json.dumps(report, indent=1) + "\n")
        (out / "status.json").write_text(json.dumps({"state": "done"}) + "\n")
        print(json.dumps(report, indent=1), flush=True)


if __name__ == "__main__":
    main()
