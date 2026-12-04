"""SmolVLA training-step parity on one GPU (docs/models/smolvla.md): lerobot v0.4.0's training step (`lerobot_train.py`
`update_policy`: accelerate, no mixed precision, `policy.forward`, backward, `clip_grad_norm_` at 10, AdamW, the
CosineDecayWithWarmup LambdaLR; TF32 matmuls) vs our `openram.trainer.train` with `SmolVLAPolicy` / `SmolVLAProcessor`,
for STEPS steps of BATCH samples from the training start of the released recipe: SmolVLM2-500M (all 32 layers, bf16)
with a freshly initialized expert (the reference's, copied to ours), the checkpoint's config and normalizer statistics,
its optimizer preset, and a short schedule (TOTAL steps: the preset auto-scales to 2 warmup steps, then cosine).

  samples: smolvla_train.py samples <samples.pt>          (where the data is; CPU)
  ref:     smolvla_train.py ref <samples.pt> <ref.pt>     (envs/smolvla_ref, one GPU)
  ours:    torchrun --nproc-per-node 1 smolvla_train.py ours <samples.pt> <ref.pt> <run_dir>
  compare: smolvla_train.py compare <ref.pt> <run_dir>

Batches: LIBERO samples of physical-intelligence/libero (our lossless v3.0 copy; = HuggingFaceVLA/libero's frames, see
the doc), the reference's batch dict built from them as its DataLoader builds it (frames as float CHW / 255, the 50
actions edge-padded with `action_is_pad`). RNG: the global CPU / CUDA generators seeded with SEED right before the
first step on both sides (the noise on CUDA, then the time on the CPU, per step). Recorded per step: the loss, the
gradient norm, the lr and a hash per gradient; at the end a hash per trainable parameter.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

import torch

OPENRAM = Path(os.path.expanduser("~/openram"))
CKPT = OPENRAM / "models/HuggingFaceVLA/smolvla_libero"
SMOLVLM2 = OPENRAM / "models/HuggingFaceTB/SmolVLM2-500M-Video-Instruct"
DATA = OPENRAM / "data/lerobot/physical-intelligence/libero_v30_ffv1"
BATCH, STEPS, TOTAL, SEED = 4, 4, 60, 1000
INDICES = [0, 213, 5000, 91000, 150000, 220000, 273414, 1234, 77777, 180000, 30000, 260000, 999, 55555, 120000, 273460]


def sha(t: torch.Tensor) -> str:
    return hashlib.sha1(t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def samples(out: str) -> None:
    from openram.data.libero_openpi import LiberoOpenpiDataset
    from openram.models.smolvla import SmolVLAConfig

    data = LiberoOpenpiDataset(str(DATA), SmolVLAConfig().data_requirements())
    torch.save([data[i] for i in INDICES[: BATCH * STEPS]], out)


def ref(samples_file: str, out: str) -> None:
    from accelerate import Accelerator
    from accelerate.utils import DistributedDataParallelKwargs
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    from lerobot.policies.smolvla.processor_smolvla import make_smolvla_pre_post_processors
    from safetensors.torch import load_file

    torch.backends.cudnn.benchmark = True  # lerobot_train.train
    torch.backends.cuda.matmul.allow_tf32 = True
    accelerator = Accelerator(step_scheduler_with_optimizer=False,
                              kwargs_handlers=[DistributedDataParallelKwargs(find_unused_parameters=True)])  # fmt: skip
    cfg = PreTrainedConfig.from_pretrained(str(CKPT))
    cfg.vlm_model_name, cfg.device, cfg.pretrained_path = str(SMOLVLM2), "cuda", None
    torch.manual_seed(SEED)
    policy = SmolVLAPolicy(cfg).to("cuda")
    init = {k: v.detach().cpu().clone() for k, v in policy.state_dict().items()}
    norm = load_file(str(next(CKPT.glob("policy_preprocessor_step_*_normalizer_processor.safetensors"))))
    stats = {"observation.state": {"mean": norm["observation.state.mean"], "std": norm["observation.state.std"]},
             "action": {"mean": norm["action.mean"], "std": norm["action.std"]}}  # fmt: skip
    pre, _ = make_smolvla_pre_post_processors(cfg, dataset_stats=stats)
    optimizer = cfg.get_optimizer_preset().build(policy.get_optim_params())
    scheduler = cfg.get_scheduler_preset().build(optimizer, TOTAL)
    policy, optimizer, scheduler = accelerator.prepare(policy, optimizer, scheduler)
    data = torch.load(samples_file, weights_only=False)
    rec: dict = {"init": init, "steps": []}
    world, rank = accelerator.num_processes, accelerator.process_index
    n = BATCH // world  # per rank: the trainer's unshuffled sharding of each global batch
    torch.manual_seed(SEED)  # lerobot's `set_seed(cfg.seed, accelerator)`: the same seed on every rank
    for step in range(STEPS):
        b = data[step * BATCH + rank * n : step * BATCH + (rank + 1) * n]
        raw = {
            "observation.images.image": torch.stack([s["observation.images.image"][-1].permute(2, 0, 1) for s in b]),
            "observation.images.image2": torch.stack([s["observation.images.wrist_image"][-1].permute(2, 0, 1)
                                                      for s in b]),
            "observation.state": torch.stack([s["observation.state"][-1] for s in b]),
            "action": torch.stack([s["action"] for s in b]), "action_is_pad": torch.stack([s["action.is_pad"] for s in b]),
            "task": [s["task"] for s in b],
        }  # fmt: skip
        for k in ("observation.images.image", "observation.images.image2"):
            raw[k] = raw[k].to(torch.float32).div(255)  # ToTensor
        batch = pre(raw)
        # Copied from lerobot v0.4.0 scripts/lerobot_train.py update_policy, recording between backward and clipping
        policy.train()
        with accelerator.autocast():
            loss, _ = policy.forward(batch)
        accelerator.backward(loss)
        grads = {n: sha(p.grad) for n, p in policy.named_parameters() if p.grad is not None}
        grad_norm = accelerator.clip_grad_norm_(policy.parameters(), cfg.optimizer_grad_clip_norm)
        lr = optimizer.param_groups[0]["lr"]
        optimizer.step()
        optimizer.zero_grad()
        scheduler.step()
        mean = accelerator.reduce(loss.detach().float()[None], "sum") / world  # (the trainer's logged mean)
        rec["steps"].append({"loss": mean.item(), "grad_norm": grad_norm.item(), "lr": lr,
                             "grads": grads, "tokens": batch["observation.language.tokens"].cpu()})  # fmt: skip
        print(f"ref step {step}: loss {loss.item():.10f} grad_norm {grad_norm.item():.6f} lr {lr}", flush=True)
    rec["params"] = {n: sha(p) for n, p in policy.named_parameters() if p.requires_grad}
    if rank == 0:
        torch.save(rec, out)


def ours(samples_file: str, ref_file: str, run_dir: str) -> None:
    import torch.distributed as dist

    import openram.trainer.trainer as trainer_module
    from openram.models.smolvla import SmolVLAPolicy, SmolVLAProcessor
    from openram.models.smolvla.convert_smolvla_checkpoint import config_from_checkpoint, rename
    from openram.trainer import TrainingArguments, train

    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    r = torch.load(ref_file, weights_only=False)
    config = config_from_checkpoint(CKPT)
    policy = SmolVLAPolicy(config)
    policy.load_state_dict(
        {n: v for k, v in r["init"].items() if (n := rename(k.removeprefix("module."))) is not None}, strict=True
    )
    processor = SmolVLAProcessor(config, tokenizer_file=SMOLVLM2 / "tokenizer.json")
    args = TrainingArguments(
        output_dir=run_dir, batch_size=BATCH // int(os.environ['WORLD_SIZE']), num_epochs=1, total_steps=TOTAL, max_steps=STEPS, lr=1e-4,
        betas=(0.9, 0.95), weight_decay=1e-10, lerobot_schedule=(int(1000 * (TOTAL / 30000)), TOTAL),
        min_lr_ratio=2.5e-6 / 1e-4, max_grad_norm=10.0, torch_clipping=True, param_dtype="bfloat16", master_weights=False,
        cast_forward_inputs=False, shuffle=False, seed=SEED, seed_per_rank=False, log_every=1,
    )  # fmt: skip
    dist.init_process_group("nccl")
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    grads: list[dict] = []
    clip = trainer_module.clip_grad_norm_torch  # (args.torch_clipping)
    local = lambda t: t.full_tensor() if hasattr(t, "full_tensor") else t  # noqa: E731

    def recording_clip(params, max_norm):  # the parameters are FSDP's by now
        grads.append({n: sha(local(p.grad)) for n, p in policy.named_parameters() if p.grad is not None})
        return clip(params, max_norm)

    trainer_module.clip_grad_norm_torch = recording_clip
    train(args, policy, processor, torch.load(samples_file, weights_only=False))
    params = {n: sha(local(p)) for n, p in policy.named_parameters() if p.requires_grad}
    if dist.get_rank() == 0:
        torch.save({"grads": grads, "params": params}, Path(run_dir) / "ours.pt")


def compare(ref_file: str, run_dir: str) -> None:
    from openram.models.smolvla.convert_smolvla_checkpoint import rename

    r, o = torch.load(ref_file, weights_only=False), torch.load(Path(run_dir) / "ours.pt", weights_only=False)
    metrics = [json.loads(x) for x in (Path(run_dir) / "metrics.jsonl").read_text().splitlines()]
    ok = True
    for i, (rs, m, og) in enumerate(zip(r["steps"], metrics, o["grads"], strict=True)):
        rg = {rename(k.removeprefix("module.")): v for k, v in rs["grads"].items()}
        same = sum(og.get(k) == v for k, v in rg.items())
        step_ok = (
            rs["loss"] == m["loss"]
            and same == len(rg) == len(og)
            and rs["lr"] == m["lr"]
            and rs["grad_norm"] == m["grad_norm"]
        )
        ok &= step_ok
        print(f"step {i}: loss {rs['loss']!r} vs {m['loss']!r}, lr {rs['lr']!r} vs {m['lr']!r}, grad norm "
              f"{rs['grad_norm']!r} vs {m['grad_norm']!r}, gradients {same} / {len(rg)} identical (ours {len(og)})")  # fmt: skip
    rp = {rename(k.removeprefix("module.")): v for k, v in r["params"].items()}
    same = sum(o["params"].get(k) == v for k, v in rp.items())
    ok &= same == len(rp) == len(o["params"])
    print(f"trainable parameters after {len(metrics)} steps: {same} / {len(rp)} identical")
    print("TRAIN_PARITY_PASS" if ok else "TRAIN_PARITY_FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    {"samples": samples, "ref": ref, "ours": ours, "compare": compare}[sys.argv[1]](*sys.argv[2:])
