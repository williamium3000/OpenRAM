"""DreamZero training parity on N GPUs through both trainers (docs/models/dreamzero.md): the reference's `VLATrainer`
(HF Trainer, groot/vla/experiment) with its DeepSpeed ZeRO-2 config (`configs/deepspeed/zero2.json`) and the
full-finetune recipe's arguments (AdamW lr 1e-5, betas 0.95 / 0.999, eps 1e-8, wd 1e-5 on its decay groups, cosine with
5% warmup, clip 1.0, bf16 + tf32, batch 1 per GPU) vs `openram.trainer.train` (FSDP2) with `DreamZeroPolicy` /
`DreamZeroProcessor`, on the cut model of scripts/parity/dreamzero_train.py (the first LAYERS DiT blocks; the full
UMT5 / CLIP / VAE), STEPS steps.

Samples (`data`, CPU): batch k = 33-frame clip of DROID episode k % 4 from frame 33 * (k // 4), random normalized
states / actions (`make_batch`). Rank r's step s gets batch k = s * N + r on both sides (theirs: an iterable dataset
behind accelerate's `IterableDatasetShard`; ours: `ResumableSampler(shuffle=False)`). torch's RNG is seeded with
SEED + 1000 * rank + s before each forward (video noise, timesteps, action noise). Recorded per rank and step: the loss;
per step: the gradient norm, the lr, a hash per reduced (cross-rank averaged) gradient and per float32 master after the
update (gathered: DeepSpeed's flat partitions, our FSDP2 shards). Deterministic kernels on both sides with
DETERMINISTIC=1 (flash-attn's deterministic backward, torch deterministic algorithms).

  data:    python dreamzero_train_multi.py data <samples.pt> --data <DROID data> --tokenizer <umt5 dir>
  ref:     torchrun --nproc-per-node N dreamzero_train_multi.py ref <samples.pt> <dir> --model <ckpt>
  ours:    torchrun --nproc-per-node N dreamzero_train_multi.py ours <samples.pt> <dir> --model <ckpt>
  compare: python dreamzero_train_multi.py compare <ref_dir> <ours_dir>
  (all: dreamzero_train_multi.sh)
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dreamzero_train import checkpoint_tensors, make_batch, reference_model  # pyright: ignore[reportMissingImports]

LAYERS, STEPS, SEED = 2, 4, 1234
LR, BETAS, EPS, WD, WARMUP_RATIO, CLIP = 1e-5, (0.95, 0.999), 1e-8, 1e-5, 0.05, 1.0


def sha(t: torch.Tensor) -> str:
    return hashlib.sha1(t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def rank_world() -> tuple[int, int]:
    return int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])


def seed_torch(step: int) -> None:
    torch.manual_seed(SEED + 1000 * rank_world()[0] + step)


def data(out: str, data_dir: Path, tokenizer: Path, n: int) -> None:
    samples = []
    for k in range(n):
        batch = make_batch(data_dir, tokenizer, k % 4, 33 * (k // 4))
        samples.append({key: v[0] for key, v in batch.items()})  # (the collator stacks them again)
    torch.save(samples, out)


def ref(samples_file: str, out_dir: str, model_dir: Path) -> None:
    import torch.distributed as dist
    from groot.vla.experiment.experiment import VLATrainer
    from transformers import TrainerCallback, TrainingArguments

    from openram.models.dreamzero.convert_dreamzero_checkpoint import rename

    rank, world = rank_world()
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    groot = Path(sys.modules["groot"].__file__).parent  # pyright: ignore[reportArgumentType]
    args = TrainingArguments(
        output_dir=out_dir, max_steps=STEPS, per_device_train_batch_size=1, learning_rate=LR, adam_beta1=BETAS[0],
        adam_beta2=BETAS[1], adam_epsilon=EPS, weight_decay=WD, lr_scheduler_type="cosine", warmup_ratio=WARMUP_RATIO,
        max_grad_norm=CLIP, bf16=True, tf32=True, optim="adamw_torch", logging_steps=1, save_strategy="no",
        report_to="none", seed=42, remove_unused_columns=False, dataloader_num_workers=0,
        dataloader_pin_memory=False, ddp_find_unused_parameters=False,
        deepspeed=str(groot / "vla/configs/deepspeed/zero2.json"),
        accelerator_config={"dispatch_batches": False},  # each rank its own batch (accelerate's IterableDatasetShard)
    )  # fmt: skip
    assert args.device.index == int(os.environ["LOCAL_RANK"])  # (initializes torch.distributed, as the trainer needs)
    model = reference_model(model_dir, LAYERS, checkpoint_tensors(model_dir, LAYERS))
    samples = torch.load(samples_file, weights_only=False)

    class Stream(torch.utils.data.IterableDataset):
        def __iter__(self):
            return iter(samples)

    rec: dict = {"steps": []}
    names = {p: n for n, p in model.named_parameters()}

    def pre_forward(module, a):
        seed_torch(len(rec["steps"]))
        rec["steps"].append({"grads": {}})

    model.register_forward_pre_hook(pre_forward)
    model.register_forward_hook(lambda m, a, o: rec["steps"][-1].update(loss=o["loss"].item()))
    trainer = VLATrainer(model=model, args=args, train_dataset=Stream(), compute_dtype=torch.bfloat16,
                         output_dir=out_dir)  # fmt: skip

    def gathered(zero, i: int, partition: torch.Tensor) -> dict[str, str]:
        """Hashes of group i's tensors from this rank's flat fp32 partition, all-gathered (the flat group holds its
        parameters in order, padded at the end), under our names."""
        parts = [torch.empty_like(partition) for _ in range(world)]
        dist.all_gather(parts, partition.contiguous())
        flat, offset, out = torch.cat(parts), 0, {}
        for p in zero.bit16_groups[i]:
            out[rename(names[p])] = sha(flat[offset : offset + p.numel()].view_as(p))
            offset += p.numel()
        return out

    class Record(TrainerCallback):
        def on_step_begin(self, args, state, control, optimizer=None, **kw):
            rec.setdefault("lr", []).append(optimizer.param_groups[0]["lr"] if optimizer else None)
            zero = trainer.model_wrapped.optimizer
            if state.global_step == 0:  # the reduced gradients: DeepSpeed's step hands each group's fp32 partition
                unscale, calls = zero.unscale_and_clip_grads, [0]  # to this, groups in order, before scaling it

                def recording(grad_groups_flat, total_norm):
                    i = calls[0] % len(zero.bit16_groups)
                    calls[0] += 1
                    rec["steps"][-1]["grads"] |= gathered(zero, i, grad_groups_flat[0].bfloat16())
                    return unscale(grad_groups_flat, total_norm)

                zero.unscale_and_clip_grads = recording

        def on_step_end(self, args, state, control, **kw):
            zero = trainer.model_wrapped.optimizer
            rec["steps"][-1]["masters"] = {}
            for i, flat in enumerate(zero.single_partition_of_fp32_groups):
                rec["steps"][-1]["masters"] |= gathered(zero, i, flat.detach())

    trainer.add_callback(Record())
    trainer.train()
    logs = [h for h in trainer.state.log_history if "grad_norm" in h]
    for step, lr, log in zip(rec["steps"], rec["lr"], logs, strict=True):
        step.update(lr=lr, grad_norm=log["grad_norm"])
    zero = trainer.model_wrapped.optimizer
    facts = {"zero_stage": trainer.model_wrapped.zero_optimization_stage(),
             "groups": [(len(g["params"]), g["weight_decay"]) for g in zero.optimizer.param_groups],
             "decayed": sorted(rename(names[p]) for p in zero.bit16_groups[0])}  # fmt: skip
    torch.save({"facts": facts, "steps": rec["steps"]}, Path(out_dir) / f"ref_rank{rank}.pt")


def ours(samples_file: str, out_dir: str, model_dir: Path) -> None:
    import torch.distributed as dist

    import openram.trainer.trainer as trainer_module
    from openram.models.dreamzero import DreamZeroConfig, DreamZeroPolicy, DreamZeroProcessor
    from openram.models.dreamzero.convert_dreamzero_checkpoint import rename
    from openram.trainer import TrainingArguments, train

    rank, _ = rank_world()
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True  # (tf32=True)
    config = dataclasses.replace(DreamZeroConfig(), dit=dataclasses.replace(DreamZeroConfig().dit, num_layers=LAYERS))
    with torch.device("meta"):
        policy = DreamZeroPolicy(config)
    sd = {n: t for k, t in checkpoint_tensors(model_dir, LAYERS).items() if (n := rename(k)) is not None}
    policy.load_state_dict(sd, strict=True, assign=True)
    policy.train_schedule.__init__(config.train_shift, config.num_train_timesteps)
    del sd
    tokenizer = Path(os.environ["OPENRAM_ROOT"]) / "models/Wan-AI/Wan2.1-I2V-14B-480P/google/umt5-xxl/tokenizer.json"
    processor = DreamZeroProcessor(config, None, tokenizer_file=tokenizer)
    dataset = [{"images": s["images"], "text_ids": s["text"], "text_mask": s["text_attention_mask"],
                "state": s["state"], "action": s["action"], "action_mask": s["action_mask"],
                "has_real_action": s["has_real_action"]} for s in torch.load(samples_file, weights_only=False)]  # fmt: skip

    rec: dict = {"steps": []}
    clip = trainer_module.clip_grad_norm_deepspeed

    def recording_clip(groups, max_norm):  # the reduced gradients before clipping
        names = {p: n for n, p in policy.named_parameters()}  # (the sharded parameters)
        rec["steps"][-1]["grads"] = {
            names[p]: sha(p.grad.full_tensor().bfloat16()) for g in groups for p in g if p.grad is not None
        }
        return clip(groups, max_norm)

    trainer_module.clip_grad_norm_deepspeed = recording_clip
    adamw_step = torch.optim.AdamW.step

    def recording_step(self, *a, **k):  # the float32 masters after each update
        out = adamw_step(self, *a, **k)
        names = {p: n for n, p in policy.named_parameters()}
        rec["steps"][-1]["masters"] = {names[p]: sha(p.full_tensor()) for g in self.param_groups for p in g["params"]}
        return out

    torch.optim.AdamW.step = recording_step

    def pre_forward(module, a, kw):
        seed_torch(len(rec["steps"]))
        rec["steps"].append({})

    policy.register_forward_pre_hook(pre_forward, with_kwargs=True)
    policy.register_forward_hook(lambda m, a, kw, o: rec["steps"][-1].update(loss=o.loss.item()), with_kwargs=True)
    args = TrainingArguments(
        output_dir=out_dir, batch_size=1, num_epochs=1, total_steps=STEPS, max_steps=STEPS, lr=LR, betas=BETAS,
        weight_decay=WD, hf_weight_decay=True, warmup_ratio=WARMUP_RATIO, hf_warmup=True, max_grad_norm=CLIP,
        deepspeed_clipping=True, shuffle=False, seed=42, seed_per_rank=False, log_every=1,
    )  # fmt: skip
    dist.init_process_group("nccl")
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    train(args, policy, processor, dataset)
    rec["decayed"] = sorted(
        trainer_module.hf_decayed(policy) & {n for n, p in policy.named_parameters() if p.requires_grad}
    )
    torch.save(rec, Path(out_dir) / f"ours_rank{rank}.pt")
    dist.destroy_process_group()


def compare(ref_dir: str, ours_dir: str) -> None:
    import numpy as np

    refs = sorted(Path(ref_dir).glob("ref_rank*.pt"))
    metrics = [json.loads(x) for x in (Path(ours_dir) / "metrics.jsonl").read_text().splitlines()]
    ok = len(refs) > 0
    for rank in range(len(refs)):
        r = torch.load(Path(ref_dir) / f"ref_rank{rank}.pt", weights_only=False)
        o = torch.load(Path(ours_dir) / f"ours_rank{rank}.pt", weights_only=False)
        same_decay = r["facts"]["decayed"] == o["decayed"]
        ok &= same_decay and len(r["steps"]) == len(o["steps"]) == len(metrics) == STEPS
        print(f"rank {rank}: zero stage {r['facts']['zero_stage']}, groups (params, wd) {r['facts']['groups']}; "
              f"decayed parameters the same: {same_decay} ({len(o['decayed'])})")  # fmt: skip
        for s, (a, b, m) in enumerate(zip(r["steps"], o["steps"], metrics, strict=False)):
            ulps = abs(np.float32(a["grad_norm"]).view(np.int32) - np.float32(m["grad_norm"]).view(np.int32))
            g = sum(b["grads"].get(k) == v for k, v in a["grads"].items())
            w = sum(b["masters"].get(k) == v for k, v in a["masters"].items())
            step_ok = a["loss"] == b["loss"] and ulps == 0 and a["lr"] == m["lr"]
            step_ok &= g == len(a["grads"]) == len(b["grads"]) and w == len(a["masters"]) == len(b["masters"])
            ok &= step_ok
            print(f"  step {s}: loss {a['loss']!r} vs {b['loss']!r}; grad norm {a['grad_norm']!r} vs "
                  f"{m['grad_norm']!r} ({ulps} float32 ulps); lr {a['lr']} vs {m['lr']!r}; reduced gradients "
                  f"identical {g} / {len(a['grads'])}; float32 masters after the update identical {w} / "
                  f"{len(a['masters'])}")  # fmt: skip
    print("TRAIN_PARITY_PASS" if ok else "TRAIN_PARITY_FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    if os.environ.get("DETERMINISTIC") == "1":  # flash-attn's backward (the reference passes deterministic=False)
        import flash_attn

        varlen = flash_attn.flash_attn_varlen_func
        flash_attn.flash_attn_varlen_func = lambda *a, **k: varlen(*a, **(k | {"deterministic": True}))
        torch.use_deterministic_algorithms(True)
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["data", "ref", "ours", "compare"])
    ap.add_argument("paths", nargs=2)
    ap.add_argument("--model", type=Path)
    ap.add_argument("--data", type=Path)
    ap.add_argument("--tokenizer", type=Path)
    ap.add_argument("--n", type=int, default=2 * STEPS, help="samples (data): STEPS x the GPUs")
    a = ap.parse_args()
    if a.mode == "data":
        data(a.paths[0], a.data, a.tokenizer, a.n)
    elif a.mode == "compare":
        compare(*a.paths)
    else:
        {"ref": ref, "ours": ours}[a.mode](*a.paths, a.model)
