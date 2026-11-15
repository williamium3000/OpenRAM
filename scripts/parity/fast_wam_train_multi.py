"""FastWAM multi-step, multi-GPU training: our trainer (torchrun + FSDP2, `actionkit.trainer.train`) vs the reference
(accelerate + DeepSpeed ZeRO-1, its `Wan22Trainer` loop, task libero_optional_idm_2cam224_1e-4), from one identical
initial state, on the real data order, for a few steps. Per step and rank it records loss (total / video / action),
lr and the global grad norm; after the last step the fp32 master weights of every trainable parameter.

  init:  python fast_wam_train_multi.py init <dir>          (actionkit env, 1 GPU) -> <dir>/init.pt: the recipe's
         from-scratch init (`build_policy`: seeded default-init layers + `init_policy_from_wan`), trainable part, bf16
  text cache: the reference's own scripts/precompute_text_embeds.py (batches of 16), into <dir>/t5_cache
  ref:   cd third_party/FastWAM && accelerate launch --config_file scripts/accelerate_configs/accelerate_zero1_ds.yaml
         --num_processes 4 fast_wam_train_multi.py ref <dir> <run> [det] [const]          (fastwam_ref env)
  ours:  torchrun --nproc-per-node 4 fast_wam_train_multi.py ours <dir> <run> [det] [const] [ckpt] [micro2] [online]
                                                                                           (actionkit env)
  compare: python fast_wam_train_multi.py compare <dir> <run_a> <run_b>
Flags: det = `torch.use_deterministic_algorithms(True)`; const = lr 1e-4 from step 0 (else the real warmup + cosine
for this batch); ckpt = our gradient checkpointing; micro2 = 2 passes of 2 per step; online = our UMT5 encodes the
prompts (else the reference's cache is fed to both sides; ours also measures online vs cache every step); grads =
also save step 1's gradients as the optimizer sees them (fp32, after the cross-rank reduction).
Both sides: 4 GPUs, 4 samples per GPU per step, seed 42 + rank, `STEPS` steps, no evaluate() / checkpoint writes.
"""

from __future__ import annotations

import dataclasses
import hashlib
import importlib.util
import json
import math
import os
import sys
from pathlib import Path

import torch
import torch.distributed as dist

STEPS, BATCH, LR = 10, 4, 1e-4
SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")
DATA = Path("~/actionkit/data/LIBERO-fastwam").expanduser()
STATS = "yuanty/fastwam/libero_optional_idm_2cam224_dataset_stats.json"
MODELS = Path("~/actionkit/models").expanduser()
_TO_REF = {"video_expert.": "mot.mixtures.video.", "action_expert.": "mot.mixtures.action.", "proprio_encoder.": "proprio_encoder."}  # fmt: skip


def _ref_name(name: str) -> str:
    prefix = next(p for p in _TO_REF if name.startswith(p))
    return _TO_REF[prefix] + name[len(prefix) :]


def _recipe():
    spec = importlib.util.spec_from_file_location("recipe", Path(__file__).parents[2] / "recipes/fast_wam_libero.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _setup(flags: set[str]) -> None:
    if "det" in flags:
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        torch.use_deterministic_algorithms(True)


def init(out: str) -> None:
    from actionkit.models.fast_wam import FastWAMConfig

    with torch.device("cuda"):
        policy = _recipe().build_policy(FastWAMConfig(), MODELS)
    core = {k: v.to(torch.bfloat16).cpu() for k, v in policy.core.state_dict().items()}
    torch.save(core, Path(out) / "init.pt")
    print(f"saved {len(core)} tensors, {sum(v.numel() for v in core.values())} parameters")


class Recorder:
    """Per-rank jsonl of each step's loss parts / lr / grad norm, and the final fp32 masters (rank 0)."""

    def __init__(self, run: Path):
        self.run, self.rank, self.rows = run, dist.get_rank(), []
        run.mkdir(parents=True, exist_ok=True)

    def step(self, **row) -> None:
        self.rows.append(row)
        with (self.run / f"steps_rank{self.rank}.jsonl").open("a") as f:
            f.write(json.dumps({"step": len(self.rows), **row}) + "\n")

    def final(self, masters: dict[str, torch.Tensor], name: str = "final_fp32.pt") -> None:
        if self.rank == 0:
            torch.save(masters, self.run / name)
        dist.barrier()


def ref(root: str, run_name: str, *flags_list: str) -> None:
    """The reference: `runtime.run_training` with overrides, the init loaded, and recording hooks."""
    from fastwam.trainer import Wan22Trainer
    from fastwam.utils import misc
    from fastwam.utils.config_resolvers import register_default_resolvers
    from hydra import compose, initialize_config_dir
    from hydra.utils import instantiate

    flags = set(flags_list)
    _setup(flags)
    run = Path(root) / run_name
    register_default_resolvers()
    overrides = [
        "task=libero_optional_idm_2cam224_1e-4",
        f"data.train.dataset_dirs=[{','.join(str(DATA / f'{s}_no_noops_lerobot') for s in SUITES)}]",
        f"data.train.text_embedding_cache_dir={Path(root) / 't5_cache'}",
        f"batch_size={BATCH}",
        "num_workers=4",
        "eval_every=0",
        "save_every=0",
        "log_every=1",
        "wandb.enabled=false",
        f"output_dir={run}",
        "model.action_dit_pretrained_path=null",  # random, then overwritten by init.pt
    ]
    with initialize_config_dir(config_dir=f"{os.environ['AK_ROOT']}/third_party/FastWAM/configs", version_base="1.3"):
        cfg = compose("train.yaml", overrides=overrides)
    run.mkdir(parents=True, exist_ok=True)
    misc.register_work_dir(str(run))
    device = f"cuda:{int(os.environ['LOCAL_RANK'])}"
    model = instantiate(cfg.model, model_dtype=torch.bfloat16, device=device)
    init_sd = torch.load(Path(root) / "init.pt", weights_only=True)
    # (`named_parameters` deduplicated would name the experts `video_expert.*` / `action_expert.*`)
    target = {n: p for n, p in model.named_parameters(remove_duplicate=False) if n.startswith(("mot.", "proprio_"))}
    assert set(target) == {_ref_name(k) for k in init_sd}, "init.pt does not cover the reference's trainable weights"
    with torch.no_grad():
        for k, v in init_sd.items():
            target[_ref_name(k)].copy_(v)
    del init_sd
    # the released stats = the ones it computes from this data (fast_wam_train_init.py stats), without the pass
    train_ds = instantiate(cfg.data.train, pretrained_norm_stats=str(MODELS / STATS))
    if "const" in flags:
        Wan22Trainer._build_scheduler = lambda self, *a, **k: torch.optim.lr_scheduler.LambdaLR(
            self.optimizer, lambda step: 1.0
        )
    trainer = Wan22Trainer(cfg=cfg, model=model, train_dataset=train_ds, val_dataset=train_ds)
    trainer.max_steps = STEPS  # the schedule above was built for the full run

    rec = Recorder(run)
    loss_fn, clip = model.training_loss, trainer.accelerator.clip_grad_norm_
    pending = {}

    def training_loss(sample):
        loss, parts = loss_fn(sample)
        pending.update(
            loss=loss.item(), video=parts["loss_video"], action=parts["loss_action"],
            lr=trainer.optimizer.param_groups[0]["lr"],
        )  # fmt: skip
        return loss, parts

    def clip_grad_norm_(*a, **k):
        norm = clip(*a, **k)  # DeepSpeed's norm of this step (accelerate's backward already stepped)
        rec.step(**pending, grad_norm=float(norm))
        return norm

    def save_checkpoint():  # called after the last step: record instead of writing the training state
        rec.final(_ref_masters(trainer.model))
        return {"weights_path": None, "state_path": None}

    model.training_loss = training_loss
    trainer.accelerator.clip_grad_norm_ = clip_grad_norm_
    trainer.save_checkpoint = save_checkpoint
    if "grads" in flags:
        zero = trainer.model.optimizer
        optimizer_step = zero._optimizer_step

        def _optimizer_step(group):  # the averaged fp32 gradient partition is set; gather it once
            if not rec.rows:
                rec.final(_ref_grads(trainer.model), "grads1_fp32.pt")
            return optimizer_step(group)

        zero._optimizer_step = _optimizer_step
    trainer.train()


def _ref_grads(engine) -> dict[str, torch.Tensor]:
    """DeepSpeed ZeRO-1's averaged fp32 gradient partitions, gathered and split per parameter (one param group)."""
    from actionkit.models.fast_wam.convert_fast_wam_checkpoint import convert_state_dict

    zero = engine.optimizer
    (params,) = zero.bit16_groups
    part = zero.single_partition_of_fp32_groups[0].grad
    flat = torch.empty(part.numel() * dist.get_world_size(), dtype=part.dtype, device=part.device)
    dist.all_gather_into_tensor(flat, part)
    names = {id(p): n for n, p in engine.module.named_parameters(remove_duplicate=False) if n.startswith(("mot.", "proprio_"))}  # fmt: skip
    parts, offset = {"mot": {}, "proprio_encoder": {}}, 0
    for p in params:
        group, _, name = names[id(p)].partition(".")
        parts[group][name] = flat[offset : offset + p.numel()].view_as(p).cpu()
        offset += p.numel()
    return convert_state_dict(parts)


def _ref_masters(engine) -> dict[str, torch.Tensor]:
    """DeepSpeed's fp32 master of every trainable parameter, gathered (collective), in our core names on rank 0."""
    from deepspeed.utils import safe_get_full_fp32_param

    from actionkit.models.fast_wam.convert_fast_wam_checkpoint import convert_state_dict

    model = engine.module
    parts = {k: {n: safe_get_full_fp32_param(p).cpu() for n, p in getattr(model, k).named_parameters()}
             for k in ("mot", "proprio_encoder")}  # fmt: skip
    return convert_state_dict(parts)


def ours(root: str, run_name: str, *flags_list: str) -> None:
    import actionkit.trainer.trainer as trainer_module
    from actionkit.models.backbone.wan.vae import WanVAE
    from actionkit.models.fast_wam import FastWAMConfig, FastWAMPolicy, FastWAMProcessor
    from actionkit.models.fast_wam.convert_fast_wam_checkpoint import (
        released_norm_stats,
        vae_and_text_encoder_state_dict,
    )
    from actionkit.trainer import TrainingArguments, train

    flags = set(flags_list)
    _setup(flags)
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", device_id=device)
    run = Path(root) / run_name
    recipe = _recipe()

    config = dataclasses.replace(FastWAMConfig(), gradient_checkpointing="ckpt" in flags)
    req = config.data_requirements()
    dataset = torch.utils.data.ConcatDataset(
        [recipe.LiberoDataset(DATA / "lerobot_v30" / f"{s}_no_noops_lerobot", req) for s in SUITES]
    )
    stats = released_norm_stats(MODELS / STATS, "libero")
    tokenizer = MODELS / "Wan-AI/Wan2.1-T2V-1.3B/google/umt5-xxl/tokenizer.json"
    processor = FastWAMProcessor(config, stats, tokenizer_file=tokenizer)
    with torch.device("meta"):
        policy = FastWAMPolicy(config)
    policy.vae = WanVAE(config.vae_dim, config.vae_dec_dim).requires_grad_(False)  # real: non-persistent buffers
    policy.load_state_dict(vae_and_text_encoder_state_dict(MODELS), strict=False, assign=True)
    init_sd = torch.load(Path(root) / "init.pt", weights_only=True)
    missing, unexpected = policy.load_state_dict(
        {f"core.{k}": v for k, v in init_sd.items()}, strict=False, assign=True
    )
    assert not unexpected and not [k for k in missing if k.startswith("core.")], (missing, unexpected)
    del init_sd

    # The reference's cache, keyed by our token ids (the cache is keyed by prompt).
    tasks = [json.loads(x)["task"] for s in SUITES for x in (DATA / f"{s}_no_noops_lerobot/meta/tasks.jsonl").open()]
    prompts = [config.prompt.format(task=t) for t in tasks]
    ids, _ = processor.tokenizer(prompts)
    cache = {}
    for prompt, row in zip(prompts, ids, strict=True):
        name = f"{hashlib.sha256(prompt.encode()).hexdigest()}.t5_len128.wan22ti2v5b.pt"
        payload = torch.load(Path(root) / "t5_cache" / name, weights_only=True)
        cache[tuple(row.tolist())] = torch.where(payload["mask"][:, None], payload["context"], 0)  # as the dataset
    rec = Recorder(run)
    text_log = []
    encode_text = policy.encode_text

    def cached_text(ids_, mask):
        online = encode_text(ids_, mask)
        cached = torch.stack([cache[tuple(r.tolist())] for r in ids_.cpu()]).to(online.device, online.dtype)
        text_log.append(
            {"max_abs_diff": (online.float() - cached.float()).abs().max().item(),
             "fraction_differing": (online != cached).float().mean().item(), "batch": len(ids_)}
        )  # fmt: skip
        return online if "online" in flags else cached

    policy.encode_text = cached_text
    forward = policy.forward
    pending = []

    def recording_forward(**inputs):
        out = forward(**inputs)
        pending.append([out.loss.item(), *(v.item() for v in out.loss_dict.values())])
        return out

    policy.forward = recording_forward
    clip = torch.nn.utils.clip_grad_norm_

    def clip_grad_norm_(params, max_norm):
        norm = clip(params, max_norm)
        full = norm.full_tensor() if hasattr(norm, "full_tensor") else norm
        loss, video, action = (sum(x) / len(pending) for x in zip(*pending, strict=True))
        lr = trainer_optimizer_lr()
        rec.step(loss=loss, video=video, action=action, lr=lr, grad_norm=full.item(), text=text_log[-len(pending) :])
        pending.clear()
        return norm

    optimizers = []
    adamw = torch.optim.AdamW

    def recording_adamw(*a, **k):  # to read the lr the step uses (and with `grads`, step 1's gradients)
        optimizer = adamw(*a, **k)
        optimizers.append(optimizer)
        if "grads" in flags:
            step = optimizer.step

            def step_once_recorded(*sa, **sk):
                if len(rec.rows) == 1:  # clip_grad_norm_ (before the step) has recorded step 1
                    grads = {}
                    for n, p in policy.named_parameters():
                        if p.requires_grad:
                            full = p.grad.full_tensor()
                            if dist.get_rank() == 0:
                                grads[n.removeprefix("core.")] = full.float().cpu()
                    rec.final(grads, "grads1_fp32.pt")
                return step(*sa, **sk)

            optimizer.step = step_once_recorded
        return optimizer

    def trainer_optimizer_lr():
        return optimizers[0].param_groups[0]["lr"]

    # This process only runs this training: patch what the trainer calls.
    torch.optim.AdamW = recording_adamw
    torch.nn.utils.clip_grad_norm_ = clip_grad_norm_
    trainer_module.save_checkpoint = lambda *a, **k: None
    trainer_module.export_policy = lambda *a, **k: None

    const = "const" in flags
    args = TrainingArguments(
        output_dir=str(run / "trainer"),
        batch_size=BATCH,
        micro_batches=2 if "micro2" in flags else 1,
        num_epochs=10,
        lr=LR,
        betas=(0.9, 0.95),
        weight_decay=1e-2,
        warmup_ratio=0.0 if const else 0.05,
        min_lr_ratio=1.0 if const else 0.01,
        max_grad_norm=math.inf,
        param_dtype="bfloat16",
        seed=42,
        num_workers=4,
        log_every=1,
        max_steps=STEPS,
    )
    train(args, policy, processor, dataset)
    masters = {}
    for n, p in policy.named_parameters():
        if p.requires_grad:
            full = p.full_tensor() if hasattr(p, "full_tensor") else p
            if dist.get_rank() == 0:
                masters[n.removeprefix("core.")] = full.detach().float().cpu()
    rec.final(masters)
    dist.destroy_process_group()


def compare(root: str, a: str, b: str) -> None:
    """Per step: |diff| of rank-0..3 losses (max over ranks), grad norm, lr; then the final fp32 masters."""
    rows = {}
    for name in (a, b):
        rows[name] = [
            [json.loads(x) for x in (Path(root) / name / f"steps_rank{r}.jsonl").read_text().splitlines()]
            for r in range(4)
        ]
    report = {"steps": []}
    for s in range(STEPS):
        ra = [rows[a][r][s] for r in range(4)]
        rb = [rows[b][r][s] for r in range(4)]
        step = {"step": s + 1}
        for k in ("loss", "video", "action"):
            step[f"{k}_a"] = sum(x[k] for x in ra) / 4
            step[f"{k}_absdiff_max_rank"] = max(abs(x[k] - y[k]) for x, y in zip(ra, rb, strict=True))
        step["grad_norm_a"], step["grad_norm_b"] = ra[0]["grad_norm"], rb[0]["grad_norm"]
        step["lr_a"], step["lr_b"] = ra[0]["lr"], rb[0]["lr"]
        report["steps"].append(step)
    report["final"] = _diff(
        torch.load(Path(root) / a / "final_fp32.pt", weights_only=True),
        torch.load(Path(root) / b / "final_fp32.pt", weights_only=True),
    )
    if (Path(root) / a / "grads1_fp32.pt").is_file() and (Path(root) / b / "grads1_fp32.pt").is_file():
        report["grads_step1"] = _diff(
            torch.load(Path(root) / a / "grads1_fp32.pt", weights_only=True),
            torch.load(Path(root) / b / "grads1_fp32.pt", weights_only=True),
        )
    text = [t for r in range(4) for row in rows[b][r] for t in row.get("text", [])]
    if text:
        report["text_online_vs_cache_" + b] = {
            "max_abs_diff": max(t["max_abs_diff"] for t in text),
            "fraction_differing_max": max(t["fraction_differing"] for t in text),
            "batches": sorted({t["batch"] for t in text}),
        }
    out = Path(root) / f"compare_{a}__{b}.json"
    out.write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


def _diff(fa: dict[str, torch.Tensor], fb: dict[str, torch.Tensor]) -> dict:
    """Max |a - b|, relative L2 to b, fractions of bit-equal values (fp32, and rounded to bf16)."""
    assert set(fa) == set(fb), set(fa) ^ set(fb)
    sq_d = sq = 0.0
    n_eq = n_eq_bf16 = n = 0
    max_abs = 0.0
    for k, va in fa.items():
        vb = fb[k]
        d = (va - vb).abs()
        max_abs = max(max_abs, d.max().item())
        sq_d += d.double().square().sum().item()
        sq += vb.double().square().sum().item()
        n_eq += (va == vb).sum().item()
        n_eq_bf16 += (va.bfloat16() == vb.bfloat16()).sum().item()
        n += va.numel()
    return {
        "tensors": len(fa), "params": n, "max_abs_diff": max_abs, "relative_l2": math.sqrt(sq_d / sq),
        "fraction_bit_equal_fp32": n_eq / n, "fraction_bit_equal_bf16": n_eq_bf16 / n,
    }  # fmt: skip


if __name__ == "__main__":
    {"init": init, "ref": ref, "ours": ours, "compare": compare}[sys.argv[1]](*sys.argv[2:])
