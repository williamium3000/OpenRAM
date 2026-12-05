"""GR00T N1.7 training-step parity on one GPU (docs/models/gr00t.md): the reference's training step (Isaac-GR00T
@708617f: the model as `Gr00tN1d7Pipeline._create_model` loads it, their processor in training mode + collator, their
`Gr00tTrainer` (HF Trainer) with the README recipe's settings: AdamW lr 1e-4, wd 1e-5, cosine, warmup ratio 0.05,
clip 1.0, bf16 + tf32 and their DeepSpeed ZeRO-2 config, which `experiment.run` selects for every multi-GPU run) vs
our `openram.trainer.train` with `Gr00tPolicy` / `Gr00tProcessor`, for STEPS steps of BATCH samples continuing from the
released `GR00T-N1.7-LIBERO/libero_10` weights, the schedule over the STEPS steps (HF: max_steps).

  samples: gr00t_train.py samples <samples.pt>                        (CPU)
  ref:     torchrun --nproc-per-node 1 gr00t_train.py ref <samples.pt> <ref.pt> <dir>
  ours:    torchrun --nproc-per-node 1 gr00t_train.py ours <samples.pt> <run_dir>
  compare: gr00t_train.py compare <ref.pt> <run_dir>
  (envs/gr00t_ref, PYTHONPATH=.:scripts/parity, HF_HUB_OFFLINE=1; FLASH_ATTENTION_DETERMINISTIC=1 and
  CUBLAS_WORKSPACE_CONFIG=:4096:8 for deterministic kernels on both sides)

Samples: frames of IPEC libero_10 (our lossless v3.0 copy) whose 16-step chunk lies inside the episode (their loader
samples only those). Both sides get the same raw samples in the same order. RNG: per step, Python's and NumPy's global
generators seeded with SEED + step before the batch is processed (the augmentation and the processor's state dropout),
and torch's before the forward (the head's state dropout, noise, Beta time, dropout). Recorded per step: the model
inputs, the loss, the gradient norm, the lr, a hash per gradient; at the end a hash per trainable float32 master.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch
from gr00t_open_loop import CKPTS, KEYS, VLM, reference_dir  # pyright: ignore[reportMissingImports]

OPENRAM = Path(os.path.expanduser("~/openram"))
DATA = OPENRAM / "data/lerobot/IPEC-COMMUNITY/libero_10_no_noops_1.0.0_lerobot_v30_ffv1"
SUITE = "libero_10"
BATCH, STEPS, SEED = 4, 4, 1234
INDICES = [17, 5000, 23456, 40000, 61234, 80000, 99000, 12345, 33333, 55555, 70707, 90000, 2024, 45678, 66666, 88888]
LR, WD, WARMUP_RATIO, CLIP = 1e-4, 1e-5, 0.05, 1.0


def sha(t: torch.Tensor) -> str:
    return hashlib.sha1(t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def samples(out: str) -> None:
    from openram.data.lerobot import LeRobotDataset
    from openram.data.libero_ipec import delta_indices, to_canonical
    from openram.models.gr00t import Gr00tConfig

    req = Gr00tConfig().data_requirements()
    data = LeRobotDataset(DATA, delta_indices(req))
    got = []
    for i in INDICES[: BATCH * STEPS]:
        while (s := to_canonical(data[i], req))["action.is_pad"].any():  # (back off until the chunk fits)
            i -= 16
        got.append(s)
    torch.save(got, out)


def seed_py(step: int) -> None:
    random.seed(SEED + step)
    np.random.seed(SEED + step)


def ref(samples_file: str, out: str, out_dir: str) -> None:
    import gr00t.model  # noqa: F401  (registers the model / processor)
    from gr00t.configs.base_config import Config
    from gr00t.data.embodiment_tags import EmbodimentTag
    from gr00t.data.types import MessageType, VLAStepData
    from gr00t.experiment.trainer import Gr00tTrainer
    from transformers import AutoModel, AutoProcessor, TrainerCallback, TrainingArguments

    ckpt = reference_dir(SUITE)
    loading = {"trust_remote_code": True, "local_files_only": True}
    model = AutoModel.from_pretrained(
        ckpt, tune_llm=False, tune_visual=False, tune_projector=True, tune_diffusion_model=True, tune_vlln=True,
        state_dropout_prob=0.2, backbone_trainable_params_fp32=True, load_bf16=False,
        transformers_loading_kwargs=loading, **loading,
    )  # fmt: skip
    processor = AutoProcessor.from_pretrained(ckpt)
    processor.train()
    data = torch.load(samples_file, weights_only=False)

    class Stream(torch.utils.data.IterableDataset):
        """The samples in order, each through their processor (training mode); the step's RNG seeded first."""

        def __iter__(self):
            for j, s in enumerate(data):
                if j % BATCH == 0:
                    seed_py(j // BATCH)
                state = s["observation.state"][-1:].numpy().astype(np.float32)
                action = s["action"].numpy().astype(np.float32)
                step = VLAStepData(
                    images={"image": [s["observation.images.image"][-1].numpy()],
                            "wrist_image": [s["observation.images.wrist_image"][-1].numpy()]},
                    states={k: state[:, a:b] for k, (a, b) in zip(KEYS, SPLITS["state"], strict=True)},
                    actions={k: action[:, a:b] for k, (a, b) in zip(KEYS, SPLITS["action"], strict=True)},
                    text=s["task"], embodiment=EmbodimentTag.LIBERO_PANDA,
                )  # fmt: skip
                yield processor([{"type": MessageType.EPISODE_STEP.value, "content": step}])

    rec: dict = {"steps": []}
    names = {p: n for n, p in model.named_parameters()}
    for p in model.parameters():
        if p.requires_grad:
            p.register_hook(lambda g, n=names[p]: rec["steps"][-1]["grads"].__setitem__(n, sha(g)))

    def pre_forward(module, args, kwargs):
        inputs = kwargs.get("inputs", args[0] if args else None)
        torch.manual_seed(SEED + len(rec["steps"]))
        rec["steps"].append({"inputs": {k: v.detach().cpu().clone() for k, v in inputs.items()}, "grads": {}})

    model.register_forward_pre_hook(pre_forward, with_kwargs=True)

    model.register_forward_hook(lambda m, a, kw, o: rec["steps"][-1].update(loss=o["loss"].item()), with_kwargs=True)

    class Record(TrainerCallback):
        def on_step_begin(self, args, state, control, optimizer=None, **kw):
            rec.setdefault("lr", []).append(optimizer.param_groups[0]["lr"] if optimizer else None)

    args = TrainingArguments(
        output_dir=out_dir, max_steps=STEPS, per_device_train_batch_size=BATCH, learning_rate=LR,
        lr_scheduler_type="cosine", weight_decay=WD, warmup_ratio=WARMUP_RATIO, max_grad_norm=CLIP, logging_steps=1,
        save_strategy="no", bf16=True, tf32=True, optim="adamw_torch", dataloader_num_workers=0, report_to="none",
        seed=42, deepspeed=Config().get_deepspeed_config(), ddp_find_unused_parameters=False,
        remove_unused_columns=False, ignore_data_skip=True,
    )  # fmt: skip
    trainer = Gr00tTrainer(model=model, args=args, train_dataset=Stream(), data_collator=processor.collator)
    trainer.add_callback(Record())
    trainer.train()
    for step, lr, log in zip(rec["steps"], rec["lr"], [h for h in trainer.state.log_history if "grad_norm" in h],
                             strict=True):  # fmt: skip
        step.update(lr=lr, grad_norm=log["grad_norm"])
    engine = trainer.model_wrapped
    zero = engine.optimizer
    masters = {}
    for flat, group in zip(zero.single_partition_of_fp32_groups, zero.bit16_groups, strict=True):
        offset = 0
        for p in group:
            masters[names[p]] = sha(flat[offset : offset + p.numel()].view_as(p))
            offset += p.numel()
    facts = {"zero_stage": engine.zero_optimization_stage(), "bf16": engine.bfloat16_enabled(),
             "groups": [(len(g["params"]), g["weight_decay"], g["lr"]) for g in zero.optimizer.param_groups],
             "param_dtypes": sorted({str(p.dtype) for p in engine.module.parameters()})}  # fmt: skip
    print(json.dumps(facts), flush=True)
    torch.save({"facts": facts, "steps": rec["steps"], "masters": masters, "log": trainer.state.log_history}, out)


SPLITS = {"state": [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 8)],
          "action": [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 7)]}  # fmt: skip


def ours(samples_file: str, run_dir: str) -> None:
    import torch.distributed as dist

    from openram.models.gr00t.convert_gr00t_checkpoint import load_policy, load_processor
    from openram.trainer import TrainingArguments, train

    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True  # (tf32=True)
    policy = load_policy(CKPTS / SUITE, VLM).train()
    processor = load_processor(CKPTS / SUITE, VLM)
    cls = type(processor)
    call, steps = cls.__call__, {"n": 0}

    def seeded(self, samples, mode):  # the step's RNG seeded before the batch, as the reference's stream does
        seed_py(steps["n"])
        steps["n"] += 1
        return call(self, samples, mode)

    cls.__call__ = seeded  # (`processor(...)` looks `__call__` up on the class)
    import openram.trainer.trainer as trainer_module

    rec: dict = {"steps": []}
    clip = trainer_module.clip_grad_norm_deepspeed

    def recording_clip(groups, max_norm):
        names = {p: n for n, p in policy.named_parameters()}
        rec["steps"][-1]["grads"] = {
            names[p]: sha(p.grad.to_local().bfloat16()) for g in groups for p in g if p.grad is not None
        }
        return clip(groups, max_norm)

    trainer_module.clip_grad_norm_deepspeed = recording_clip

    def record_inputs(module, args_, kwargs):
        torch.manual_seed(SEED + len(rec["steps"]))
        rec["steps"].append({"inputs": {k: v.detach().cpu().clone() for k, v in kwargs.items()}})

    policy.register_forward_pre_hook(record_inputs, with_kwargs=True)
    args = TrainingArguments(
        output_dir=run_dir, batch_size=BATCH, num_epochs=1, total_steps=STEPS, max_steps=STEPS, lr=LR, weight_decay=WD,
        hf_weight_decay=True, warmup_ratio=WARMUP_RATIO, hf_warmup=True, max_grad_norm=CLIP, deepspeed_clipping=True,
        cast_forward_inputs=False, shuffle=False, seed=42, seed_per_rank=False, log_every=1,
    )  # fmt: skip
    dist.init_process_group("nccl")
    torch.cuda.set_device(0)
    train(args, policy, processor, torch.load(samples_file, weights_only=False))
    rec["masters"] = {n: sha(p.to_local()) for n, p in policy.named_parameters() if p.requires_grad}
    torch.save(rec, Path(run_dir) / "ours_steps.pt")
    dist.destroy_process_group()


def to_ours(name: str) -> str:
    return name.replace("action_head.", "head.", 1)


def compare(ref_file: str, run_dir: str) -> None:
    r = torch.load(ref_file, weights_only=False)
    o = torch.load(Path(run_dir) / "ours_steps.pt", weights_only=False)
    metrics = [json.loads(x) for x in (Path(run_dir) / "metrics.jsonl").read_text().splitlines()]
    print(json.dumps(r["facts"]))
    ok = len(r["steps"]) == len(o["steps"]) == len(metrics)
    for s, (a, b, m) in enumerate(zip(r["steps"], o["steps"], metrics, strict=False)):
        ri, oi = a["inputs"], b["inputs"]
        # (HF Trainer hands DeepSpeed bf16 runs their float inputs in bf16; ours cast them in the policy)
        oi = {k: v.to(ri[k].dtype) if v.is_floating_point() else v for k, v in oi.items() if k in ri}
        same = {k: torch.equal(ri[k], oi[k]) for k in ("input_ids", "attention_mask", "pixel_values", "image_grid_thw",
                                                         "state", "action", "action_mask", "embodiment_id")}  # fmt: skip
        g = sum(b["grads"].get(to_ours(k)) == v for k, v in a["grads"].items())
        same |= {"loss": a["loss"] == m["loss"], "grad_norm": a["grad_norm"] == m["grad_norm"]}
        ok &= all(same.values()) and g == len(a["grads"]) == len(b["grads"])
        print(f"step {s}: {same}; loss {a['loss']!r} vs {m['loss']!r}; grad norm {a['grad_norm']!r} vs "
              f"{m['grad_norm']!r}; lr {a['lr']} vs {m['lr']!r}; gradients identical {g} / {len(a['grads'])}")  # fmt: skip
    same = sum(o["masters"].get(to_ours(k)) == v for k, v in r["masters"].items())
    ok &= same == len(r["masters"]) == len(o["masters"])
    print(
        f"float32 masters after {len(metrics)} steps identical {same} / {len(r['masters'])} (ours {len(o['masters'])})"
    )
    print("TRAIN_PARITY_PASS" if ok else "TRAIN_PARITY_FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    if os.environ.get("FLASH_ATTENTION_DETERMINISTIC") == "1":
        torch.use_deterministic_algorithms(True)
    {"samples": samples, "ref": ref, "ours": ours, "compare": compare}[sys.argv[1]](*sys.argv[2:])
