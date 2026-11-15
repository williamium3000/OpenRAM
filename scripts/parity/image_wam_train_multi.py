"""ImageWAM multi-step, multi-GPU training: our trainer (torchrun + FSDP2, `actionkit.trainer.train`) vs the reference
(accelerate + DeepSpeed ZeRO-1, its `Wan22Trainer` loop, task libero_flux2_klein_4b_base_imagewam), from one identical
initial state, on the real data order with the real augmentation, for a few steps. Per step and rank it records loss
(total / video x 0.5 / action), lr and the global grad norm; after the last step the fp32 master weights of every
trainable parameter. (Structure: fast_wam_train_multi.py.)

  init:  python image_wam_train_multi.py init <dir>        (actionkit env, 1 GPU) -> <dir>/init.pt: the recipe's
         from-scratch init (`build_policy`: seeded default-init layers + `init_policy_from_flux2`), core, bf16
  text cache: the reference's own scripts/flux2/precompute_flux2_qwen3_embeds.py (len 512), into <dir>/qwen3_cache
  ref:   cd third_party/ImageWAM && accelerate launch --config_file scripts/accelerate_configs/accelerate_zero1_ds.yaml
         --num_processes 4 image_wam_train_multi.py ref <dir> <run> [det] [const] [grads]    (imagewam_ref env)
  ours:  torchrun --nproc-per-node 4 image_wam_train_multi.py ours <dir> <run> [det] [const] [grads] [micro2] [online]
                                                                                           (actionkit env)
  compare: python image_wam_train_multi.py compare <dir> <run_a> <run_b>
Flags: det = `torch.use_deterministic_algorithms(True)`; const = lr 1e-4 from step 0 (else the real warmup + cosine
for this batch); micro2 = 2 passes of 2 per step; online = our Qwen3 encodes the prompts (else the reference's cache is
fed to both sides; ours also measures online vs cache every pass); grads = also save step 1's gradients as the
optimizer sees them (fp32, after the cross-rank reduction).
Both sides: 4 GPUs, 4 samples per GPU per step, seed 42 + rank, 4 dataloader workers, `STEPS` steps, no evaluate() /
checkpoint writes. Augmentation: each side's own code, but our workers are seeded as the reference's (its
`worker_init_function` on the base seed a ref run records in <dir>; run a ref first): our trainer seeds them its own
way (docs/models/image_wam.md), which draws different augmentations.
"""

from __future__ import annotations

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
STATS = "yuyangalin/ImageWAM-FLUX.2-4B-LIBERO/dataset_stats.json"
MODELS = Path("~/actionkit/models").expanduser()
_TO_REF = {"video_expert.": "mot.mixtures.video.transformer.", "action_expert.": "mot.mixtures.action.", "proprio_encoder.": "proprio_encoder."}  # fmt: skip
_REF_ALIASES = ("mot.mixtures.video.double_blocks.", "mot.mixtures.video.single_blocks.")  # = transformer blocks


# Copied from scripts/parity/fast_wam_train_multi.py
def _ref_name(name: str) -> str:
    prefix = next(p for p in _TO_REF if name.startswith(p))
    return _TO_REF[prefix] + name[len(prefix) :]


def _recipe():
    spec = importlib.util.spec_from_file_location("recipe", Path(__file__).parents[2] / "recipes/image_wam_libero.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# Copied from scripts/parity/fast_wam_train_multi.py
def _setup(flags: set[str]) -> None:
    if "det" in flags:
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        torch.use_deterministic_algorithms(True)


def init(out: str) -> None:
    from actionkit.models.image_wam import ImageWAMConfig

    with torch.device("cuda"):
        policy = _recipe().build_policy(ImageWAMConfig(), MODELS)
    core = {k: v.to(torch.bfloat16).cpu() for k, v in policy.core.state_dict().items()}
    torch.save(core, Path(out) / "init.pt")
    print(f"saved {len(core)} tensors, {sum(v.numel() for v in core.values())} parameters")


# Copied from scripts/parity/fast_wam_train_multi.py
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
    from hydra import compose, initialize_config_dir
    from hydra.utils import instantiate
    from imagewam.trainer import Wan22Trainer
    from imagewam.utils import misc, pytorch_utils
    from imagewam.utils.config_resolvers import register_default_resolvers

    flags = set(flags_list)
    _setup(flags)
    run = Path(root) / run_name
    register_default_resolvers()
    third_party = f"{os.environ['AK_ROOT']}/third_party"
    overrides = [
        "task=libero_flux2_klein_4b_base_imagewam",
        f"data.train.dataset_dirs=[{','.join(str(DATA / f'{s}_no_noops_lerobot') for s in SUITES)}]",
        f"data.train.qwen_text_cache_dir={Path(root) / 'qwen3_cache'}",
        f"batch_size={BATCH}",
        "num_workers=4",
        "eval_every=0",
        "save_every=0",
        "log_every=1",
        "wandb.enabled=false",
        f"output_dir={run}",
        f"model.flux2_src_path={third_party}/flux2",
        f"model.flux2_model_path={MODELS}/black-forest-labs/FLUX.2-klein-base-4B/flux-2-klein-base-4b.safetensors",
        f"model.ae_model_path={MODELS}/black-forest-labs/FLUX.2-dev/ae.safetensors",
        # model.action_dit_pretrained_path stays null: random, then overwritten by init.pt
    ]
    with initialize_config_dir(config_dir=f"{third_party}/ImageWAM/configs", version_base="1.3"):
        cfg = compose("train.yaml", overrides=overrides)
    run.mkdir(parents=True, exist_ok=True)
    misc.register_work_dir(str(run))
    device = f"cuda:{int(os.environ['LOCAL_RANK'])}"
    model = instantiate(cfg.model, model_dtype=torch.bfloat16, device=device)
    init_sd = torch.load(Path(root) / "init.pt", weights_only=True)
    target = {n: p for n, p in model.named_parameters(remove_duplicate=False) if n.startswith(("mot.", "proprio_"))}
    assert {n for n in target if not n.startswith(_REF_ALIASES)} == {_ref_name(k) for k in init_sd}, (
        "init.pt does not cover the reference's weights"
    )
    with torch.no_grad():
        for k, v in init_sd.items():
            target[_ref_name(k)].copy_(v)
    del init_sd
    # the released stats = the ones it computes from this data (image_wam_train_init.py notes), without the pass
    train_ds = instantiate(cfg.data.train, pretrained_norm_stats=str(MODELS / STATS))
    for d in train_ds.lerobot_dataset.multi_dataset._datasets:
        d.video_backend = "pyav"  # torchcodec does not load in this env (image_wam_data.py)
    if "const" in flags:
        Wan22Trainer._build_scheduler = lambda self, *a, **k: torch.optim.lr_scheduler.LambdaLR(
            self.optimizer, lambda step: 1.0
        )
    worker_init = pytorch_utils.worker_init_function
    rank = int(os.environ["RANK"])

    def recording_worker_init(worker_id: int) -> None:  # record the base seed for `ours` (same in every ref run)
        (Path(root) / f"ref_worker_base_rank{rank}.txt").write_text(str(torch.initial_seed() - worker_id))
        worker_init(worker_id)

    pytorch_utils.worker_init_function = recording_worker_init  # `set_global_seed` returns it
    trainer = Wan22Trainer(cfg=cfg, model=model, train_dataset=train_ds, val_dataset=train_ds)
    trainer.max_steps = STEPS  # the schedule above was built for the full run

    rec = Recorder(run)
    loss_fn = model.training_loss
    clip = trainer.accelerator.clip_grad_norm_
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


# Copied from scripts/parity/fast_wam_train_multi.py
def _ref_grads(engine) -> dict[str, torch.Tensor]:
    """DeepSpeed ZeRO-1's averaged fp32 gradient partitions, gathered and split per parameter (one param group)."""
    from actionkit.models.image_wam.convert_image_wam_checkpoint import convert_state_dict

    zero = engine.optimizer
    (params,) = zero.bit16_groups
    part = zero.single_partition_of_fp32_groups[0].grad
    flat = torch.empty(part.numel() * dist.get_world_size(), dtype=part.dtype, device=part.device)
    dist.all_gather_into_tensor(flat, part)
    names = {id(p): n for n, p in engine.module.named_parameters(remove_duplicate=False)
             if n.startswith(("mot.", "proprio_")) and not n.startswith(_REF_ALIASES)}  # fmt: skip
    parts, offset = {"mot": {}, "proprio_encoder": {}}, 0
    for p in params:
        group, _, name = names[id(p)].partition(".")
        parts[group][name] = flat[offset : offset + p.numel()].view_as(p).cpu()
        offset += p.numel()
    return convert_state_dict(parts)


# Copied from scripts/parity/fast_wam_train_multi.py
def _ref_masters(engine) -> dict[str, torch.Tensor]:
    """DeepSpeed's fp32 master of every trainable parameter, gathered (collective), in our core names on rank 0."""
    from deepspeed.utils import safe_get_full_fp32_param

    from actionkit.models.image_wam.convert_image_wam_checkpoint import convert_state_dict

    model = engine.module
    parts = {k: {n: safe_get_full_fp32_param(p).cpu() for n, p in getattr(model, k).named_parameters()}
             for k in ("mot", "proprio_encoder")}  # fmt: skip
    return convert_state_dict(parts)


def ours(root: str, run_name: str, *flags_list: str) -> None:
    import numpy as np

    import actionkit.trainer.trainer as trainer_module
    from actionkit.models.image_wam import ImageWAMConfig, ImageWAMPolicy, ImageWAMProcessor
    from actionkit.models.image_wam.convert_image_wam_checkpoint import (
        ae_and_text_encoder_state_dict,
        released_norm_stats,
    )
    from actionkit.trainer import TrainingArguments, train

    flags = set(flags_list)
    _setup(flags)
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", device_id=device)
    rank = dist.get_rank()
    run = Path(root) / run_name
    recipe = _recipe()

    config = ImageWAMConfig()
    req = config.data_requirements()
    dataset = torch.utils.data.ConcatDataset(
        [recipe.LiberoDataset(DATA / "lerobot_v30" / f"{s}_no_noops_lerobot", req) for s in SUITES]
    )
    stats = released_norm_stats(MODELS / STATS, "libero")
    processor = ImageWAMProcessor(config, stats, tokenizer_file=MODELS / "Qwen/Qwen3-4B/tokenizer.json")
    with torch.device("meta"):
        policy = ImageWAMPolicy(config)
    policy.load_state_dict(ae_and_text_encoder_state_dict(MODELS, config), strict=False, assign=True)
    init_sd = torch.load(Path(root) / "init.pt", weights_only=True)
    missing, unexpected = policy.load_state_dict(
        {f"core.{k}": v for k, v in init_sd.items()}, strict=False, assign=True
    )
    assert not unexpected and not [k for k in missing if k.startswith("core.")], (missing, unexpected)
    del init_sd

    # The reference's cache, keyed by our token ids (the cache is keyed by prompt).
    tasks = [json.loads(x)["task"] for s in SUITES for x in (DATA / f"{s}_no_noops_lerobot/meta/tasks.jsonl").open()]
    prompts = [config.prompt.format(task=t) for t in tasks]
    ids, masks = processor.tokenizer(prompts)
    cache = {}
    for prompt, row, mask in zip(prompts, ids, masks, strict=True):
        name = f"{hashlib.sha256(prompt.encode()).hexdigest()}.qwen3_flux2_len{config.text_len}.pt"
        payload = torch.load(Path(root) / "qwen3_cache" / name, weights_only=True)
        assert torch.equal(payload["text_attention_mask"], mask.bool()), prompt
        cache[tuple(row.tolist())] = payload["text_hidden_states"]
    rec = Recorder(run)
    text_log = []
    encode_text = policy.text_encoder.forward

    def cached_text(ids_, mask):
        online = encode_text(ids_, mask)
        cached = torch.stack([cache[tuple(r.tolist())] for r in ids_.cpu()]).to(online.device, online.dtype)
        a, b = online[mask.bool()].float(), cached[mask.bool()].float()  # valid tokens (padded ones are masked)
        text_log.append(
            {"max_abs_diff": (a - b).abs().max().item(), "fraction_differing": (a != b).float().mean().item(),
             "relative_l2": ((a - b).norm() / b.norm()).item(), "batch": len(ids_)}
        )  # fmt: skip
        return online if "online" in flags else cached

    policy.text_encoder.forward = cached_text
    forward = policy.forward
    pending = []

    def recording_forward(**inputs):
        out = forward(**inputs)
        parts = out.loss_dict  # the reference logs the weighted parts
        video = config.loss_lambda_video * parts["video"].item()
        pending.append([out.loss.item(), video, config.loss_lambda_action * parts["action"].item()])
        return out

    policy.forward = recording_forward
    clip = torch.nn.utils.clip_grad_norm_

    def clip_grad_norm_(params, max_norm):
        norm = clip(params, max_norm)
        full = norm.full_tensor() if hasattr(norm, "full_tensor") else norm
        loss, video, action = (sum(x) / len(pending) for x in zip(*pending, strict=True))
        lr = optimizers[0].param_groups[0]["lr"]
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
                            if rank == 0:
                                grads[n.removeprefix("core.")] = full.float().cpu()
                    rec.final(grads, "grads1_fp32.pt")
                return step(*sa, **sk)

            optimizer.step = step_once_recorded
        return optimizer

    base = int((Path(root) / f"ref_worker_base_rank{rank}.txt").read_text())

    def worker_init(worker_id: int) -> None:
        # Copied from imagewam.utils.pytorch_utils.worker_init_function (its torch seed), on the reference's base seed
        seed_seq = np.random.SeedSequence([base, worker_id, rank])
        torch.manual_seed(int(seed_seq.spawn(3)[0].generate_state(1, dtype=np.uint64)[0]))

    # This process only runs this training: patch what the trainer calls.
    torch.optim.AdamW = recording_adamw
    torch.nn.utils.clip_grad_norm_ = clip_grad_norm_
    loader = trainer_module.DataLoader
    trainer_module.DataLoader = lambda *a, **k: loader(*a, worker_init_fn=worker_init, **k)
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
            if rank == 0:
                masters[n.removeprefix("core.")] = full.detach().float().cpu()
    rec.final(masters)
    dist.destroy_process_group()


# Copied from scripts/parity/fast_wam_train_multi.py (+ any number of ranks, the text relative L2)
def compare(root: str, a: str, b: str) -> None:
    """Per step: |diff| of the ranks' losses (max over ranks), grad norm, lr; then the final fp32 masters."""
    world = len(list((Path(root) / a).glob("steps_rank*.jsonl")))
    rows = {}
    for name in (a, b):
        rows[name] = [
            [json.loads(x) for x in (Path(root) / name / f"steps_rank{r}.jsonl").read_text().splitlines()]
            for r in range(world)
        ]
    report = {"steps": []}
    for s in range(STEPS):
        ra = [rows[a][r][s] for r in range(world)]
        rb = [rows[b][r][s] for r in range(world)]
        step = {"step": s + 1}
        for k in ("loss", "video", "action"):
            step[f"{k}_a"] = sum(x[k] for x in ra) / world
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
    text = [t for r in range(world) for row in rows[b][r] for t in row.get("text", [])]
    if text:
        report["text_online_vs_cache_" + b] = {
            "max_abs_diff": max(t["max_abs_diff"] for t in text),
            "fraction_differing_max": max(t["fraction_differing"] for t in text),
            "relative_l2_max": max(t["relative_l2"] for t in text),
            "batches": sorted({t["batch"] for t in text}),
        }
    out = Path(root) / f"compare_{a}__{b}.json"
    out.write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


# Copied from scripts/parity/fast_wam_train_multi.py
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
