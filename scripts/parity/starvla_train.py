"""StarVLA QwenOFT training-step parity on one GPU (docs/models/starvla.md): the reference's own training step
(starVLA @ f18fbc2 `train_starvla.py`: `build_framework`, `setup_optimizer_and_scheduler`, `VLATrainer.prepare_training`
(accelerate + DeepSpeed ZeRO-2 bf16, their `deepspeed_zero2.yaml` / `ds_config.yaml`), `VLATrainer._train_step`) vs our
`openram.trainer.train` with `StarVLAPolicy` / `StarVLAProcessor`, for STEPS steps from Qwen3-VL-4B-Instruct cut to
LAYERS decoder layers (the full model's ZeRO-2 state does not fit one GPU), the released recipe otherwise
(`Qwen3-VL-OFT-LIBERO-4in1/config.yaml`: AdamW 0.9 / 0.95, wd 1e-8, lr 1e-5 VLM / 1e-4 head, cosine_with_min_lr to
1e-6, clipping 1.0), with a short schedule (WARMUP of TOTAL steps) so that the steps move the weights.

  trunc:   python starvla_train.py trunc <dir>        the cut base VLM (an HF folder; both sides load it; the
           reference picks its VLM by a "Qwen3-VL" substring of the path)
  ref:     cd ~/openram/third_party/starVLA/f18fbc2 && accelerate launch --config_file \\
             starVLA/config/deepseeds/deepspeed_zero2.yaml --num_processes 1 starvla_train.py ref <dir> <ref.pt>
  ours:    torchrun --nproc-per-node 1 starvla_train.py ours <dir> <ref.pt> <run_dir>
  compare: python starvla_train.py compare <ref.pt> <run_dir>

Reference batches: their LIBERO mixture dataset (libero_all, epoch 0), indices 0.. in order (= their DataLoader on one
process), recording per sample the raw step data (the 256x256 frames, raw actions, task) besides their example. Ours
gets those raw samples, in the reference's order, through its sampler (dataset slots permuted accordingly), and the
reference's initial head (theirs is drawn before any seeding). Recorded per step: the model inputs, targets, loss, lr,
gradient norm, per-parameter gradient hashes; at the end the float32 masters. Both sides run deterministic kernels
(FLASH_ATTENTION_DETERMINISTIC=1, torch deterministic algorithms, CUBLAS_WORKSPACE_CONFIG=:4096:8).
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

OPENRAM = Path(os.path.expanduser("~/openram"))
REF = OPENRAM / "third_party/starVLA/f18fbc2"
RUN = OPENRAM / "models/StarVLA/Qwen3-VL-OFT-LIBERO-4in1"
BASE = OPENRAM / "models/Qwen/Qwen3-VL-4B-Instruct"
DATA = OPENRAM / "data/lerobot/IPEC-COMMUNITY"
LAYERS, BATCH, STEPS, WARMUP, TOTAL = 4, 4, 4, 2, 8


def sha(t: torch.Tensor) -> str:
    return hashlib.sha1(t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def trunc(out: str) -> None:
    """Qwen3-VL-4B-Instruct with the decoder layers >= LAYERS dropped (config.json `num_hidden_layers` = LAYERS)."""
    from safetensors.torch import load_file, save_file

    dst = Path(out)
    dst.mkdir(parents=True, exist_ok=True)
    for f in BASE.iterdir():
        if f.is_file() and not f.name.startswith("model.safetensors") and not f.name.endswith(".safetensors"):
            (dst / f.name).write_bytes(f.read_bytes())
    cfg = json.loads((BASE / "config.json").read_text())
    cfg["text_config"]["num_hidden_layers"] = LAYERS
    (dst / "config.json").write_text(json.dumps(cfg, indent=2))
    index = json.loads((BASE / "model.safetensors.index.json").read_text())["weight_map"]
    sd = {}
    for shard in sorted(set(index.values())):
        for k, v in load_file(str(BASE / shard)).items():
            parts = k.split(".")
            if k.startswith("model.language_model.layers.") and int(parts[3]) >= LAYERS:
                continue
            sd[k] = v
    save_file(sd, str(dst / "model.safetensors"), metadata={"format": "pt"})
    (dst / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": dict.fromkeys(sd, "model.safetensors")})
    )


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
    cfg.run_root_dir, cfg.run_id = str(Path(out).parent), "ref_run"
    import starVLA.training.train_starvla as T

    output_dir = T.setup_directories(cfg)
    vla = T.build_framework(cfg)
    init_head = {k: v.detach().clone() for k, v in vla.action_model.state_dict().items()}
    loader = T.prepare_data(cfg, T.accelerator, output_dir)
    mix = loader.dataset
    optimizer, scheduler = T.setup_optimizer_and_scheduler(vla, cfg)
    trainer = T.VLATrainer(cfg=cfg, model=vla, vla_train_dataloader=loader, optimizer=optimizer,
                           lr_scheduler=scheduler, accelerator=T.accelerator)  # fmt: skip
    groups = [(g["name"], g["lr"], len(g["params"])) for g in optimizer.param_groups]
    trainer.prepare_training()
    engine, zero = trainer.model, trainer.model.optimizer
    module = engine.module
    facts = {
        "groups": groups, "zero_stage": engine.zero_optimization_stage(), "bf16": engine.bfloat16_enabled(),
        "gradient_clipping": engine.gradient_clipping(), "wrapper": type(zero).__name__,
        "client_optimizer": type(zero.optimizer).__name__,
        "param_dtypes": sorted({str(p.dtype) for p in module.parameters()}),
        "inv_freq": {n: str(b.dtype) for n, b in module.named_buffers() if n.endswith("inv_freq")},
        "master_dtype": str(zero.single_partition_of_fp32_groups[0].dtype),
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
    module.l1_loss.register_forward_hook(
        lambda m, a, o: rec.update(pred=a[0].detach().cpu().clone(), target=a[1].detach().cpu().clone())
    )
    for p in module.parameters():
        if p.requires_grad:
            p.register_hook(lambda g, n=names[p]: rec["grads"].__setitem__(n, sha(g)))
    steps, raw = [], []
    for s in range(STEPS):
        examples = []
        for i in range(s * BATCH, (s + 1) * BATCH):
            d, traj, base = mix.sample_step(i)
            data = d.get_step_data(traj, base)  # before the transforms (normalization)
            video = {k: np.array(data[k]) for k in d.modality_keys["video"]}
            raw.append({"video": video, "action": np.concatenate([np.array(data[k]) for k in d.modality_keys["action"]], 1),
                        "lang": data[d.modality_keys["language"][0]][0], "trajectory": traj, "base_index": base})  # fmt: skip
            examples.append(mix[i])
        rec["grads"] = {}
        lr = [g["lr"] for g in optimizer.param_groups]
        loss = trainer._train_step(examples)["action_dit_loss"]
        steps.append({"lr": lr, "loss": loss, "grad_norm": float(engine.get_global_grad_norm()),
                      "inputs": rec["inputs"], "pred": rec["pred"], "target": rec["target"], "grads": rec["grads"],
                      "images": [[np.array(im) for im in ex["image"]] for ex in examples],
                      "actions": [ex["action"] for ex in examples], "langs": [ex["lang"] for ex in examples]})  # fmt: skip
        print(f"step {s}: lr {lr} loss {loss!r} grad norm {steps[-1]['grad_norm']!r}", flush=True)
    masters = {}  # DeepSpeed's flat float32 partitions (one rank: the whole group), split back into parameters
    for flat, group in zip(zero.single_partition_of_fp32_groups, zero.bit16_groups, strict=True):
        offset = 0
        for p in group:
            masters[names[p]] = sha(flat[offset : offset + p.numel()].view_as(p))
            offset += p.numel()
    torch.save({"facts": facts, "init_head": init_head, "raw": raw, "steps": steps, "masters": masters}, out)


def ours(cut: str, ref_file: str, run_dir: str) -> None:
    import torch.distributed as dist

    from openram.models.starvla import StarVLAConfig, StarVLAProcessor
    from openram.models.starvla.convert_starvla_checkpoint import init_policy, rename
    from openram.trainer import TrainingArguments, train
    from openram.trainer.sampler import ResumableSampler

    r = torch.load(ref_file, weights_only=False)
    base = StarVLAConfig()
    config = dataclasses.replace(
        base,
        backbone=dataclasses.replace(base.backbone, text=dataclasses.replace(base.backbone.text, num_layers=LAYERS)),
    )
    policy = init_policy(cut, config)
    policy.head.load_state_dict(
        {rename("action_model." + k).removeprefix("head."): v for k, v in r["init_head"].items()}
    )
    processor = StarVLAProcessor(config, tokenizer_file=Path(cut) / "tokenizer.json")
    samples = []
    for x in r["raw"]:
        (prim,), (wrist,) = ([v for k, v in x["video"].items() if ("wrist" in k) == w] for w in (False, True))
        samples.append({"observation.images.image": torch.from_numpy(prim[-1:]),
                        "observation.images.wrist_image": torch.from_numpy(wrist[-1:]), "task": x["lang"],
                        "action": torch.from_numpy(x["action"]).float(),
                        "action.is_pad": torch.zeros(len(x["action"]), dtype=torch.bool)})  # fmt: skip
    args = TrainingArguments(
        output_dir=run_dir, batch_size=BATCH, num_epochs=1, total_steps=TOTAL, max_steps=STEPS, lr=2.5e-5,
        lr_groups={"head": 1e-4, "backbone": 1e-5}, betas=(0.9, 0.95), weight_decay=1e-8, hf_warmup=True,
        warmup_ratio=WARMUP / TOTAL, min_lr_ratio=1e-6 / 2.5e-5, max_grad_norm=1.0, deepspeed_clipping=True,
        cast_forward_inputs=False, seed=42, log_every=1,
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
        rec["steps"].append({"inputs": {k: v.detach().cpu().clone() for k, v in kwargs.items()}})

    policy.register_forward_pre_hook(record_inputs, with_kwargs=True)
    head_fwd = policy.head.forward

    def recording_head(x):
        y = head_fwd(x)
        rec["steps"][-1]["pred"] = y.detach().cpu().clone()
        return y

    policy.head.forward = recording_head
    train(args, policy, processor, dataset)
    rec["masters"] = {n: sha(p.to_local()) for n, p in policy.named_parameters() if p.requires_grad}  # one rank
    torch.save(rec, Path(run_dir) / "ours_steps.pt")
    dist.destroy_process_group()


def compare(ref_file: str, run_dir: str) -> None:
    from openram.models.starvla.convert_starvla_checkpoint import rename

    r = torch.load(ref_file, weights_only=False)
    o = torch.load(Path(run_dir) / "ours_steps.pt", weights_only=False)
    metrics = [json.loads(x) for x in (Path(run_dir) / "metrics.jsonl").read_text().splitlines()]
    to_ref = {rename(k): k for k in r["masters"]}  # our name -> theirs
    print(json.dumps(r["facts"], indent=1))
    ok = len(r["steps"]) == len(o["steps"]) == len(metrics)
    for s, (a, b, m) in enumerate(zip(r["steps"], o["steps"], metrics, strict=False)):
        ri, oi = a["inputs"], b["inputs"]
        same = {
            k: torch.equal(ri[k], oi[k]) for k in ("input_ids", "attention_mask", "pixel_values", "image_grid_thw")
        }
        same["targets"] = torch.equal(a["target"], oi["actions"])
        same["pred"] = torch.equal(a["pred"], b["pred"])
        same["loss"], same["grad_norm"] = a["loss"] == m["loss"], a["grad_norm"] == m["grad_norm"]
        g = sum(a["grads"].get(to_ref[k]) == v for k, v in b["grads"].items())
        ok &= all(same.values()) and g == len(a["grads"]) == len(b["grads"])
        print(f"step {s}: {same}; loss {a['loss']!r} vs {m['loss']!r}; grad norm {a['grad_norm']!r} vs "
              f"{m['grad_norm']!r}; lr {a['lr']} vs {m['lr']!r}; gradients identical {g} / {len(a['grads'])} "
              f"(ours {len(b['grads'])})")  # fmt: skip
    same = sum(r["masters"].get(to_ref[k]) == v for k, v in o["masters"].items())
    ok &= same == len(r["masters"]) == len(o["masters"])
    print(f"float32 masters after the last step identical {same} / {len(r['masters'])} (ours {len(o['masters'])})")
    print("TRAIN_PARITY_PASS" if ok else "TRAIN_PARITY_FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    if os.environ.get("FLASH_ATTENTION_DETERMINISTIC") == "1":  # + CUBLAS_WORKSPACE_CONFIG=:4096:8
        torch.use_deterministic_algorithms(True)
    {"trunc": trunc, "ref": ref, "ours": ours, "compare": compare}[sys.argv[1]](*sys.argv[2:])
