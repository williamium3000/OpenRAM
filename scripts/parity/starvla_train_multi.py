"""StarVLA QwenOFT multi-GPU training gate at step 1 (docs/models/starvla.md): the reference's own step on N processes
(accelerate + DeepSpeed ZeRO-2 bf16, their prepared DataLoader: rank r's first batch of their LIBERO mixture) vs our
trainer (FSDP2, the same samples per rank: the reference's raw step data through our processor; the data layer itself is
parity result 4), from the cut base VLM of scripts/parity/starvla_train.py and the reference's initial head.
The reference records per rank its inputs, targets, predictions, loss and DeepSpeed's global gradient norm, and from its
ranks' local (unreduced bf16) gradients the exact mean m and the bf16 reduction-order bound
|x - m| <= (2^-8 + 2^-20) * sum_r |g_r| (as scripts/parity/pi05_train_multi.py), each sliced to the dim-0 chunk our
FSDP2 rank r holds. Gate: GATE_PASS iff on every rank the model inputs, targets and predictions are bit-equal, no
gradient is missing and every element of our reduced gradients x is within the bound of m; our gradient norm against
DeepSpeed's is reported (its partitioned sum order differs).
  ref:  cd ~/openram/third_party/starVLA/f18fbc2 && accelerate launch --config_file \\
          starVLA/config/deepseeds/deepspeed_zero2.yaml --num_processes N starvla_train_multi.py ref <cut> <dir>
  ours: torchrun --nproc-per-node N starvla_train_multi.py ours <cut> <dir>
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

sys.path.insert(0, str(Path(__file__).parent))
from starvla_train import DATA, LAYERS, REF, RUN, TOTAL, WARMUP  # pyright: ignore[reportMissingImports]

BATCH = 4
TOL = 2.0**-8 + 2.0**-20


def ref(cut: str, out: str) -> None:
    os.chdir(REF)
    sys.path.insert(0, str(REF))
    os.environ["WANDB_MODE"] = "disabled"
    from omegaconf import OmegaConf

    cfg = OmegaConf.load(RUN / "config.yaml")
    cfg.framework.qwenvl.base_vlm = cut
    cfg.datasets.vla_data.data_root_dir = str(DATA)
    cfg.datasets.vla_data.per_device_batch_size = BATCH
    cfg.trainer.num_warmup_steps, cfg.trainer.max_train_steps = WARMUP, TOTAL
    cfg.run_root_dir, cfg.run_id = out, "ref_run"
    import starVLA.training.train_starvla as T

    output_dir = T.setup_directories(cfg)
    vla = T.build_framework(cfg)
    init_head = {k: v.detach().clone() for k, v in vla.action_model.state_dict().items()}
    loader = T.prepare_data(cfg, T.accelerator, output_dir)
    optimizer, scheduler = T.setup_optimizer_and_scheduler(vla, cfg)
    trainer = T.VLATrainer(cfg=cfg, model=vla, vla_train_dataloader=loader, optimizer=optimizer,
                           lr_scheduler=scheduler, accelerator=T.accelerator)  # fmt: skip
    trainer.prepare_training()
    engine = trainer.model
    module = engine.module
    rank, world = dist.get_rank(), dist.get_world_size()
    mix = loader.dataset
    rec: dict = {"world": world}
    build = module.qwen_vl_interface.build_qwenvl_inputs

    def recording_build(*a, **kw):
        inputs = build(*a, **kw)
        rec["inputs"] = {k: v.detach().cpu().clone() for k, v in inputs.items()}
        return inputs

    module.qwen_vl_interface.build_qwenvl_inputs = recording_build
    module.l1_loss.register_forward_hook(
        lambda m, a, o: rec.update(pred=a[0].detach().cpu().clone(), target=a[1].detach().cpu().clone())
    )
    names = {p: n for n, p in module.named_parameters()}
    local: dict = {}
    for p in module.parameters():
        if p.requires_grad:
            p.register_hook(lambda g, n=names[p]: local.__setitem__(n, g.detach().clone()))
    # rank r's first batch: their mixture items r * BATCH .. (accelerate's sharding of the sequential DataLoader)
    raw, examples = [], []
    for i in range(rank * BATCH, (rank + 1) * BATCH):
        d, traj, base = mix.sample_step(i)
        data = d.get_step_data(traj, base)
        raw.append({"video": {k: np.array(data[k]) for k in d.modality_keys["video"]},
                    "action": np.concatenate([np.array(data[k]) for k in d.modality_keys["action"]], 1),
                    "lang": data[d.modality_keys["language"][0]][0]})  # fmt: skip
        examples.append(mix[i])
    loader_batch = next(iter(trainer.vla_train_dataloader))
    rec["loader_matches"] = [x["lang"] for x in loader_batch] == [x["lang"] for x in examples] and all(
        np.array_equal(a["action"], b["action"]) for a, b in zip(loader_batch, examples, strict=True)
    )
    rec["loss"] = trainer._train_step(examples)["action_dit_loss"]
    rec["grad_norm"] = float(engine.get_global_grad_norm())
    torch.save({"raw": raw, "init_head": init_head}, Path(out) / f"raw_rank{rank}.pt")
    rec["mean"], rec["bound"] = {}, {}
    for n in sorted(local):
        g = local[n].float()
        s, a = g.clone(), g.abs()
        dist.all_reduce(s)
        dist.all_reduce(a)
        chunks = (s / world, a * TOL)
        rec["mean"][n], rec["bound"][n] = (
            c.chunk(world, dim=0)[rank].cpu().clone() if rank < len(c.chunk(world, dim=0)) else None for c in chunks
        )
    torch.save(rec, Path(out) / f"ref_rank{rank}.pt")
    print(
        f"rank {rank}: loss {rec['loss']!r} grad norm {rec['grad_norm']!r} loader {rec['loader_matches']}", flush=True
    )


def ours(cut: str, out: str) -> None:
    import dataclasses

    from openram.models.starvla import StarVLAConfig, StarVLAProcessor
    from openram.models.starvla.convert_starvla_checkpoint import init_policy, rename
    from openram.trainer import TrainingArguments, train

    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    raws = [torch.load(Path(out) / f"raw_rank{q}.pt", weights_only=False) for q in range(world)]
    r = torch.load(Path(out) / f"ref_rank{rank}.pt", weights_only=False)
    base = StarVLAConfig()
    config = dataclasses.replace(
        base,
        backbone=dataclasses.replace(base.backbone, text=dataclasses.replace(base.backbone.text, num_layers=LAYERS)),
    )
    policy = init_policy(cut, config)
    policy.head.load_state_dict(
        {rename("action_model." + k).removeprefix("head."): v for k, v in raws[0]["init_head"].items()}
    )
    processor = StarVLAProcessor(config, tokenizer_file=Path(cut) / "tokenizer.json")
    dataset = []  # shuffle=False: rank q's first batch is items q * BATCH ..
    for x in (x for q in raws for x in q["raw"]):
        (prim,), (wrist,) = ([v for k, v in x["video"].items() if ("wrist" in k) == w] for w in (False, True))
        dataset.append({"observation.images.image": torch.from_numpy(prim[-1:]),
                        "observation.images.wrist_image": torch.from_numpy(wrist[-1:]), "task": x["lang"],
                        "action": torch.from_numpy(x["action"]).float(),
                        "action.is_pad": torch.zeros(len(x["action"]), dtype=torch.bool)})  # fmt: skip
    args = TrainingArguments(
        output_dir=str(Path(out) / "ours"), batch_size=BATCH, num_epochs=1, total_steps=TOTAL, max_steps=1,
        lr=2.5e-5, lr_groups={"head": 1e-4, "backbone": 1e-5}, betas=(0.9, 0.95), weight_decay=1e-8,
        hf_warmup=True, warmup_ratio=WARMUP / TOTAL, min_lr_ratio=1e-6 / 2.5e-5, max_grad_norm=1.0,
        deepspeed_clipping=True, cast_forward_inputs=False, shuffle=False, seed=42, log_every=1,
    )  # fmt: skip
    import openram.trainer.trainer as trainer_module

    rec: dict = {}
    to_ref = {rename(k): k for k in r["mean"]}
    clip = trainer_module.clip_grad_norm_deepspeed

    def checking_clip(groups, max_norm):  # the reduced gradients before clipping
        names = {p: n for n, p in policy.named_parameters()}  # the sharded parameters
        over = missing = 0
        ratio, seen = 0.0, set()
        for g in groups:
            for p in g:
                n = to_ref.get(names[p])
                if n is None:  # no gradient in the reference (the unused final norm)
                    missing += p.grad is not None
                    continue
                seen.add(n)
                m, b = r["mean"][n], r["bound"][n]
                if p.grad is None:
                    missing += m is not None and b.abs().sum().item() > 0
                    continue
                x = p.grad.to_local().float().cpu()
                if m is None:
                    missing += x.numel() > 0
                    continue
                err = (x - m).abs()
                over += int((err > b).sum())
                ratio = max(ratio, (err / b.clamp_min(1e-38)).max().item() if err.numel() else 0.0)
        rec.update(over=over, missing=missing + len(r["mean"].keys() - seen), ratio=ratio)
        norm = clip(groups, max_norm)
        rec["grad_norm"] = float(norm)
        return norm

    trainer_module.clip_grad_norm_deepspeed = checking_clip

    def record_inputs(module, args_, kwargs):
        rec["inputs"] = {k: v.detach().cpu().clone() for k, v in kwargs.items()}

    policy.register_forward_pre_hook(record_inputs, with_kwargs=True)
    head_fwd = policy.head.forward

    def recording_head(x):
        y = head_fwd(x)
        rec["pred"] = y.detach().cpu().clone()
        return y

    policy.head.forward = recording_head
    train(args, policy, processor, dataset)
    ri, oi = r["inputs"], rec["inputs"]
    same = {k: torch.equal(ri[k], oi[k]) for k in ("input_ids", "attention_mask", "pixel_values", "image_grid_thw")}
    same |= {"targets": torch.equal(r["target"], oi["actions"]), "pred": torch.equal(r["pred"], rec["pred"])}
    ok = all(same.values()) and rec["over"] == 0 and rec["missing"] == 0 and r["loader_matches"]
    print(f"rank {rank}: {same}; loader batch = mixture items {r['loader_matches']}; gradient elements over the bound "
          f"{rec['over']} (max |x - m| / bound {rec['ratio']:.3f}), missing {rec['missing']}; grad norm ours "
          f"{rec['grad_norm']!r} vs DeepSpeed {r['grad_norm']!r}", flush=True)  # fmt: skip
    flag = torch.tensor(int(ok), device="cuda")
    dist.all_reduce(flag, op=dist.ReduceOp.MIN)
    if rank == 0:
        print("GATE_PASS" if flag.item() else "GATE_FAIL", flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    if os.environ.get("FLASH_ATTENTION_DETERMINISTIC") == "1":  # + CUBLAS_WORKSPACE_CONFIG=:4096:8
        torch.use_deterministic_algorithms(True)
    {"ref": ref, "ours": ours}[sys.argv[1]](*sys.argv[2:])
