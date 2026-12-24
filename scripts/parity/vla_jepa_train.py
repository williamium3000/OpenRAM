"""VLA-JEPA training-step parity on one GPU (docs/models/vla_jepa.md): the reference's own training step (VLA-JEPA @
ec90777 `train_starvla.py`: `build_framework`, the real Pretrain checkpoint via `load_pretrained_backbones`,
`setup_optimizer_and_scheduler`, `VLATrainer.prepare_training` (accelerate + DeepSpeed ZeRO-2 bf16, its
`deepspeed_zero2.yaml`), `VLATrainer._train_step`) vs our `openram.trainer.train` with `VLAJEPAPolicy` /
`VLAJEPAProcessor`, for STEPS steps of the full model, the released recipe otherwise
(`vlajepa_libero_ft.yaml`: AdamW 0.9 / 0.95 eps 1e-8 wd 1e-8; lr 3e-5 base (the un-frozen vj_encoder) / 1e-5 VLM /
1e-4 head / 5e-4 predictor; cosine_with_min_lr to 1e-5 of base; clipping 1.0; no gradient checkpointing — the yaml's
flag is never read), with a short schedule (WARMUP of TOTAL steps) so that the steps move the weights.
`repeated_diffusion_steps` = 4 (`config.trainer.get`, not the action_model's 8). The frozen-by-`no_grad` encoder
sits in the reference's optimizer with zero gradients: its wd decay `mul_(1 - lr * 1e-8)` rounds to `mul_(1.0)` in
float32, a bit no-op, so our frozen encoder (outside the optimizer) matches.

  ref:     cd ~/openram/third_party/jepa/VLA-JEPA && accelerate launch --config_file \\
             starVLA/config/deepseeds/deepspeed_zero2.yaml --num_processes 1 vla_jepa_train.py ref <dir>/ref.pt
  ours:    torchrun --nproc-per-node 1 vla_jepa_train.py ours <ref.pt> <run_dir>
  compare: python vla_jepa_train.py compare <ref.pt> <run_dir>

Reference batches: their LIBERO mixture (epoch 0), indices 0.. in order (= their DataLoader on one process),
recording per sample the raw step data besides their example. Ours gets those raw samples, in the reference's order,
through its sampler (dataset slots permuted accordingly). Recorded per step: the VLM inputs, the world model's
inputs, the head's targets and the action decoder's output, both losses, lr, DeepSpeed's global gradient norm,
per-parameter gradient hashes; at the end the float32 masters. Both sides run deterministic kernels
(FLASH_ATTENTION_DETERMINISTIC=1, torch deterministic algorithms, CUBLAS_WORKSPACE_CONFIG=:4096:8).
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

OPENRAM = Path(os.path.expanduser("~/openram"))
REF = OPENRAM / "third_party/jepa/VLA-JEPA"
RUN = OPENRAM / "models/ginwind/VLA-JEPA/LIBERO"
PRETRAIN = OPENRAM / "models/ginwind/VLA-JEPA/Pretrain/checkpoints/VLA-JEPA-pretrain.pt"
QWEN = OPENRAM / "models/Qwen/Qwen3-VL-2B-Instruct"
VJEPA = OPENRAM / "models/facebook/vjepa2-vitl-fpc64-256"
DATA = OPENRAM / "data/lerobot/IPEC-COMMUNITY"
BATCH, STEPS, WARMUP, TOTAL, SEED = 4, 4, 2, 8, 1234


def sha(t: torch.Tensor) -> str:
    return hashlib.sha1(t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def ref(out: str) -> None:
    os.chdir(REF)
    sys.path.insert(0, str(REF))
    os.environ["WANDB_MODE"] = "disabled"
    from omegaconf import OmegaConf

    cfg = OmegaConf.load(RUN / "config.yaml")
    cfg.framework.qwenvl.base_vlm = str(QWEN)
    cfg.framework.vj2_model.base_encoder = str(VJEPA)
    cfg.datasets.vla_data.data_root_dir = str(DATA)
    cfg.datasets.vla_data.per_device_batch_size = BATCH
    cfg.trainer.num_warmup_steps, cfg.trainer.max_train_steps = WARMUP, TOTAL
    cfg.trainer.pretrained_checkpoint = str(PRETRAIN)
    cfg.run_root_dir, cfg.run_id = str(Path(out).parent), "ref_run"
    import starVLA.training.train_starvla as T

    output_dir = T.setup_directories(cfg)
    vla = T.build_framework(cfg)
    loader = T.prepare_data(cfg, T.accelerator, output_dir)
    mix = loader.dataset
    optimizer, scheduler = T.setup_optimizer_and_scheduler(vla, cfg)
    trainer = T.VLATrainer(cfg=cfg, model=vla, vla_train_dataloader=loader, optimizer=optimizer,
                           lr_scheduler=scheduler, accelerator=T.accelerator)  # fmt: skip
    groups = [(g["name"], g["lr"], len(g["params"])) for g in optimizer.param_groups]
    trainer.prepare_training()  # seeds 42 + rank, loads the Pretrain checkpoint (strict), freezes nothing
    engine, zero = trainer.model, trainer.model.optimizer
    module = engine.module
    facts = {
        "groups": groups, "zero_stage": engine.zero_optimization_stage(), "bf16": engine.bfloat16_enabled(),
        "gradient_clipping": engine.gradient_clipping(), "wrapper": type(zero).__name__,
        "client_optimizer": type(zero.optimizer).__name__,
        "param_dtypes": sorted({str(p.dtype) for p in module.parameters()}),
        "master_dtype": str(zero.single_partition_of_fp32_groups[0].dtype),
        "repeated_diffusion_steps": module.config.trainer.get("repeated_diffusion_steps", 4),
    }  # fmt: skip
    print(json.dumps(facts, indent=1), flush=True)
    names = {p: n for n, p in module.named_parameters()}
    rec: dict = {}

    build = module.qwen_vl_interface.build_qwenvl_inputs

    def recording_build(*a, **kw):
        inputs = build(*a, **kw)
        rec["inputs"] = {k: v.detach().cpu().clone() for k, v in inputs.items()}
        return inputs

    module.qwen_vl_interface.build_qwenvl_inputs = recording_build
    module.vj_predictor.register_forward_pre_hook(
        lambda m, a: rec.update(wm_inputs=[x.detach().cpu().clone() for x in a])
    )
    module.action_model.register_forward_pre_hook(
        lambda m, a: rec.update(target=a[1].detach().cpu().clone(), state=a[2].detach().cpu().clone())
    )
    module.action_model.action_decoder.register_forward_hook(lambda m, a, o: rec.update(pred=o.detach().cpu().clone()))
    for p in module.parameters():
        if p.requires_grad:
            p.register_hook(lambda g, n=names[p]: rec["grads"].__setitem__(n, sha(g)))
    steps, raw = [], []
    for s in range(STEPS):
        examples = []
        for i in range(s * BATCH, (s + 1) * BATCH):
            d, traj, base = mix.sample_step(i)
            data = d.get_step_data(traj, base)  # before the transforms (normalization)
            raw.append({"video": {k: np.array(data[k]) for k in d.modality_keys["video"]},
                        "action": np.concatenate([np.array(data[k]) for k in d.modality_keys["action"]], 1),
                        "state": np.concatenate([np.array(data[k]) for k in d.modality_keys["state"]], 1),
                        "lang": data[d.modality_keys["language"][0]][0], "trajectory": int(traj),
                        "base_index": int(base)})  # fmt: skip
            examples.append(mix[i])
        rec["grads"] = {}
        lr = [g["lr"] for g in optimizer.param_groups]
        torch.manual_seed(SEED + s)  # the flow head's noise, times and dropout: the same draws on both sides
        losses = trainer._train_step(examples)
        steps.append({"lr": lr, "losses": losses, "grad_norm": float(engine.get_global_grad_norm()),
                      "inputs": rec["inputs"], "wm_inputs": rec["wm_inputs"], "target": rec["target"],
                      "state": rec["state"], "pred": rec["pred"], "grads": rec["grads"]})  # fmt: skip
        print(f"step {s}: lr {lr} losses {losses!r} grad norm {steps[-1]['grad_norm']!r}", flush=True)
    masters = {}  # DeepSpeed's flat float32 partitions (one rank: the whole group), split back into parameters
    for flat, group in zip(zero.single_partition_of_fp32_groups, zero.bit16_groups, strict=True):
        offset = 0
        for p in group:
            masters[names[p]] = sha(flat[offset : offset + p.numel()].view_as(p))
            offset += p.numel()
    torch.save({"facts": facts, "raw": raw, "steps": steps, "masters": masters}, out)


def ours(ref_file: str, run_dir: str) -> None:
    import torch.distributed as dist

    from openram.models.vla_jepa import VLAJEPAProcessor
    from openram.models.vla_jepa.convert_vla_jepa_checkpoint import config_from_run, load_policy
    from openram.trainer import TrainingArguments, train
    from openram.trainer.sampler import ResumableSampler

    r = torch.load(ref_file, weights_only=False)
    parity_run = Path(run_dir) / "pretrain_as_run"  # the Pretrain weights under the FT run's config
    (parity_run / "checkpoints").mkdir(parents=True, exist_ok=True)
    for f in ("config.json", "config.yaml", "dataset_statistics.json"):
        (parity_run / f).write_bytes((RUN / f).read_bytes())
    if not (ckpt := parity_run / "checkpoints" / PRETRAIN.name).exists():
        ckpt.symlink_to(PRETRAIN)
    config = config_from_run(parity_run)
    policy = load_policy(parity_run).train()
    processor = VLAJEPAProcessor(config, tokenizer_file=OPENRAM / "models/converted/vla_jepa_libero/tokenizer.json")
    samples = []
    t = len(config.data_requirements().future_offsets)
    for x in r["raw"]:
        (prim,), (wrist,) = ([v for k, v in x["video"].items() if ("wrist" in k) == w] for w in (False, True))
        views = {"image": torch.from_numpy(prim), "wrist_image": torch.from_numpy(wrist)}
        samples.append({"task": x["lang"], "action": torch.from_numpy(x["action"]).float(),
                        "action.is_pad": torch.zeros(len(x["action"]), dtype=torch.bool),
                        "observation.state": torch.from_numpy(x["state"][:1]).float(),
                        "future.is_pad": torch.zeros(t, dtype=torch.bool),
                        **{f"observation.images.{c}": v[:1] for c, v in views.items()},
                        **{f"future.images.{c}": v[1:] for c, v in views.items()}})  # fmt: skip
    args = TrainingArguments(
        output_dir=run_dir, batch_size=BATCH, num_epochs=1, total_steps=TOTAL, max_steps=STEPS, hf_warmup=True,
        warmup_ratio=WARMUP / TOTAL, deepspeed_clipping=True, cast_forward_inputs=False, seed=42, log_every=1,
        lr=3e-5, lr_groups={"backbone": 1e-5, "head": 1e-4}, betas=(0.9, 0.95), weight_decay=1e-8,
        min_lr_ratio=1e-6 / 3e-5, max_grad_norm=1.0,  # the run's groups (the wm at base) and `min_lr` 1e-6 / base
    )  # fmt: skip
    dist.init_process_group("nccl")
    torch.cuda.set_device(0)
    order = list(ResumableSampler(len(samples), seed=args.seed, batch_size=BATCH, rank=0, world_size=1))
    dataset = [None] * len(samples)
    for j, slot in enumerate(order):  # the trainer consumes slot order[j] j-th: the reference's j-th sample
        dataset[slot] = samples[j]
    import openram.trainer.trainer as trainer_module

    rec: dict = {"steps": []}
    clip = trainer_module.clip_grad_norm_deepspeed

    def recording_clip(groups, max_norm):  # the reduced gradients before clipping (float32 copies of the bf16 ones)
        names = {p: n for n, p in policy.named_parameters()}
        rec["steps"][-1]["grads"] = {
            names[p]: sha(p.grad.to_local().bfloat16()) for g in groups for p in g if p.grad is not None
        }
        return clip(groups, max_norm)

    trainer_module.clip_grad_norm_deepspeed = recording_clip

    def record_inputs(module, args_, kwargs):
        torch.manual_seed(SEED + len(rec["steps"]))  # as the reference before each step
        rec["steps"].append({"inputs": {k: v.detach().cpu().clone() for k, v in kwargs.items()
                                        if isinstance(v, torch.Tensor)}})  # fmt: skip

    policy.register_forward_pre_hook(record_inputs, with_kwargs=True)
    policy.wm.register_forward_pre_hook(
        lambda m, a: rec["steps"][-1].__setitem__("wm_inputs", [x.detach().cpu().clone() for x in a])
    )
    policy.head.action_decoder.register_forward_hook(
        lambda m, a, o: rec["steps"][-1].__setitem__("pred", o.detach().cpu().clone())
    )
    train(args, policy, processor, dataset)
    rec["masters"] = {n: sha(p.to_local()) for n, p in policy.named_parameters() if p.requires_grad}  # one rank
    torch.save(rec, Path(run_dir) / "ours_steps.pt")
    dist.destroy_process_group()


def compare(ref_file: str, run_dir: str) -> None:
    from openram.models.vla_jepa.convert_vla_jepa_checkpoint import rename

    r = torch.load(ref_file, weights_only=False)
    o = torch.load(Path(run_dir) / "ours_steps.pt", weights_only=False)
    metrics = [json.loads(x) for x in (Path(run_dir) / "metrics.jsonl").read_text().splitlines()]
    to_ref = {n: k for k in r["masters"] if (n := rename(k)) is not None}  # our name -> theirs
    print(json.dumps(r["facts"], indent=1))
    repeat = r["facts"]["repeated_diffusion_steps"]
    ok = len(r["steps"]) == len(o["steps"]) == len(metrics)
    for s, (a, b, m) in enumerate(zip(r["steps"], o["steps"], metrics, strict=False)):
        ri, oi = a["inputs"], b["inputs"]
        same = {
            k: torch.equal(ri[k], oi[k]) for k in ("input_ids", "attention_mask", "pixel_values", "image_grid_thw")
        }
        same["wm_features"] = torch.equal(a["wm_inputs"][0], b["wm_inputs"][0])
        same["wm_actions"] = torch.equal(a["wm_inputs"][1], b["wm_inputs"][1])
        same["targets"] = torch.equal(a["target"], oi["actions"].to(a["target"].dtype).repeat(repeat, 1, 1))
        same["state"] = torch.equal(a["state"], oi["state"].to(a["state"].dtype).repeat(repeat, 1, 1))
        same["pred"] = torch.equal(a["pred"], b["pred"])
        # the trainer logs the float32 tensor sum of the loss dict; the ref recorded the two items separately
        loss = float(np.float32(a["losses"]["action_loss"]) + np.float32(a["losses"]["wm_loss"]))
        same["loss"], same["grad_norm"] = loss == np.float32(m["loss"]), a["grad_norm"] == m["grad_norm"]
        g = sum(a["grads"].get(to_ref[k]) == v for k, v in b["grads"].items())
        ok &= all(same.values()) and g == len(a["grads"]) == len(b["grads"])
        print(f"step {s}: {same}; loss {loss!r} vs {m['loss']!r}; grad norm {a['grad_norm']!r} vs "
              f"{m['grad_norm']!r}; lr {a['lr']} vs {m['lr']!r}; gradients identical {g} / {len(a['grads'])} "
              f"(ours {len(b['grads'])})")  # fmt: skip
    same_m = sum(r["masters"].get(to_ref[k]) == v for k, v in o["masters"].items())
    trainable = len(o["masters"])
    ok &= same_m == trainable
    print(f"float32 masters after the last step identical {same_m} / {trainable} (the reference's frozen-in-"
          f"optimizer encoder not compared: {len(r['masters']) - trainable})")  # fmt: skip
    print("VLA_JEPA_TRAIN_PARITY_PASS" if ok else "VLA_JEPA_TRAIN_PARITY_FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    if os.environ.get("FLASH_ATTENTION_DETERMINISTIC") == "1":  # + CUBLAS_WORKSPACE_CONFIG=:4096:8
        torch.use_deterministic_algorithms(True)
    {"ref": ref, "ours": ours, "compare": compare}[sys.argv[1]](*sys.argv[2:])
