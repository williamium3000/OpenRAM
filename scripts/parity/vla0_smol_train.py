"""VLA-0-Smol training-step parity on one GPU (docs/models/vla0_smol.md): lerobot-experiments@8e71efb's training step
(`lerobot_train.py` `update_policy`: accelerate mixed_precision bf16, `policy.forward`, backward,
`accelerator.clip_grad_norm_` at 1.0, AdamW (0.9, 0.95) eps 1e-8 wd 0.01, CosineDecayWithWarmup 1000 / 100000 to
5e-6; TF32 matmuls) vs our `openram.trainer.train` (float32 params, autocast bf16) with `VLA0SmolPolicy` /
`VLA0SmolProcessor`, for STEPS steps of BATCH samples from the training start of the released recipe: SmolVLM2-500M
float32 with the <MASK_ACT> rows drawn by the reference (`resize_token_embeddings(49281, mean_resizing=False)`,
recorded in init), the checkpoint's config and normalizer statistics.

  samples: vla0_smol_train.py samples <samples.pt>        (envs/vla0smol_ref; the reference's own LeRobotDataset)
  both:    torchrun --nproc-per-node 1 vla0_smol_train.py both <samples.pt> <ref.pt> <run_dir>
           (envs/vla0smol_ref, one GPU: ref then ours in ONE process — kernel selection, cudnn benchmark and
            cublasLt algos, is per process, and the vision backward's bits follow it; our code is pure torch)
  compare: vla0_smol_train.py compare <ref.pt> <run_dir>

Batches: HuggingFaceVLA/libero (revision 8695891) frames as the reference's loader decodes them, stored as uint8
HWC (their float / 255 forms are bit-checked at record time). RNG: `random` and the global torch generators seeded
with SEED right before the first step on both sides (the reference's masking uses Python's `random`, the crops the
global torch RNG, in the same per-sample order). Recorded per step: the loss, the gradient norm, the lr and a hash
per gradient; at the end a hash per trainable parameter.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import sys
from pathlib import Path

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

OPENRAM = Path(os.path.expanduser("~/openram"))
CKPT = OPENRAM / "models/Robot-Learning-Collective/VLA-0-Smol"
SMOLVLM2 = OPENRAM / "models/HuggingFaceTB/SmolVLM2-500M-Video-Instruct"
DATA = OPENRAM / "data/lerobot/HuggingFaceVLA/libero_8695891"
BATCH, STEPS, TOTAL, SEED = 4, 4, 100000, 1000
INDICES = [0, 213, 5000, 91000, 150000, 220000, 273414, 1234, 77777, 180000, 30000, 260000, 999, 55555, 120000, 273460]


def sha(t: torch.Tensor) -> str:
    return hashlib.sha1(t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def math_sdpa(attention_class) -> None:
    """The vision tower's sdpa under the math backend, both sides: the mem-efficient backward's dK / dV atomics are
    not reproducible even ref vs ref (the cosmos_policy_train.py precedent; the text stack is reproducible as is, and
    under math its backward bits differ between the two graphs, so only the vision attention is pinned)."""
    orig = attention_class.forward

    def forward(self, *args, **kwargs):
        with sdpa_kernel(SDPBackend.MATH):
            return orig(self, *args, **kwargs)

    attention_class.forward = forward


def samples(out: str) -> None:
    """The reference's own dataset items (envs/vla0smol_ref), frames re-encoded as uint8 HWC."""
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    data = LeRobotDataset(
        "HuggingFaceVLA/libero", root=str(DATA), delta_timestamps={"action": [i / 10.0 for i in range(8)]}
    )
    items = []
    for i in INDICES[: BATCH * STEPS]:
        it = data[i]
        sample = {"observation.state": it["observation.state"][None], "action": it["action"],
                  "action.is_pad": it["action_is_pad"], "task": it["task"]}  # fmt: skip
        for cam in ("image", "image2"):
            f = it[f"observation.images.{cam}"]  # float32 [3, 256, 256] in [0, 1]
            u8 = (f * 255).round().to(torch.uint8)
            assert torch.equal(u8.float() / 255, f), "frames are not uint8 / 255"
            sample[f"observation.images.{cam}"] = u8.permute(1, 2, 0)[None]  # [1, H, W, 3]
        items.append(sample)
    torch.save(items, out)


def ref(samples_file: str, out: str) -> None:
    from accelerate import Accelerator
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.vla0_smol.modeling_vla0_smol import VLA0SmolPolicy
    from lerobot.policies.vla0_smol.processor_vla0_smol import make_vla0_smol_pre_post_processors
    from safetensors.torch import load_file

    torch.backends.cudnn.benchmark = True  # lerobot_train.train
    torch.backends.cuda.matmul.allow_tf32 = True
    # Reproducibility pins, identical on both sides: deterministic kernels (atomics;
    # CUBLAS_WORKSPACE_CONFIG=:4096:8) and `math_sdpa`. The `both` mode exists because kernel selection is
    # per process (cudnn benchmark, cublasLt heuristics): ref and ours must share one process to share it.
    torch.use_deterministic_algorithms(True, warn_only=True)
    math_sdpa(__import__("transformers.models.smolvlm.modeling_smolvlm", fromlist=["x"]).SmolVLMVisionAttention)
    accelerator = Accelerator(mixed_precision="bf16", step_scheduler_with_optimizer=False)
    cfg = PreTrainedConfig.from_pretrained(str(CKPT))
    cfg.vlm_checkpoint, cfg.device, cfg.pretrained_path = str(SMOLVLM2), "cuda", None
    torch.manual_seed(SEED)  # lerobot's set_seed, before make_policy
    policy = VLA0SmolPolicy(cfg).to("cuda")
    init = {k: v.detach().cpu().clone() for k, v in policy.state_dict().items()}
    norm = load_file(str(next(CKPT.glob("policy_preprocessor_step_*_normalizer_processor.safetensors"))))
    stats: dict = {}
    for k, v in norm.items():
        key, stat = k.rsplit(".", 1)
        stats.setdefault(key, {})[stat] = v
    pre, _ = make_vla0_smol_pre_post_processors(cfg, dataset_stats=stats)
    optimizer = cfg.get_optimizer_preset().build(policy.get_optim_params())
    scheduler = cfg.get_scheduler_preset().build(optimizer, TOTAL)
    policy, optimizer, scheduler = accelerator.prepare(policy, optimizer, scheduler)
    data = torch.load(samples_file, weights_only=False)
    rec: dict = {"init": init, "steps": []}
    torch.manual_seed(SEED)  # both sides: the same RNG state at the first step (crops; masking below)
    random.seed(SEED)
    for step in range(STEPS):
        b = data[step * BATCH : (step + 1) * BATCH]
        raw = {
            "observation.state": torch.stack([s["observation.state"][-1] for s in b]),
            "action": torch.stack([s["action"] for s in b]),
            "action_is_pad": torch.stack([s["action.is_pad"] for s in b]),
            "task": [s["task"] for s in b],
        }
        for cam in ("image", "image2"):
            raw[f"observation.images.{cam}"] = torch.stack(
                [s[f"observation.images.{cam}"][-1].permute(2, 0, 1).to(torch.float32).div(255) for s in b]
            )
        batch = pre(raw)
        # Copied from lerobot-experiments@8e71efb scripts/lerobot_train.py update_policy, recording after backward
        policy.train()
        with accelerator.autocast():
            loss, _ = policy.forward(batch)
        accelerator.backward(loss)
        grads = {n: sha(p.grad) for n, p in policy.named_parameters() if p.grad is not None}
        grad_norm = accelerator.clip_grad_norm_(policy.parameters(), cfg.grad_clip_norm)
        lr = optimizer.param_groups[0]["lr"]
        optimizer.step()
        optimizer.zero_grad()
        scheduler.step()
        rec["steps"].append({"loss": loss.item(), "grad_norm": grad_norm.item(), "lr": lr, "grads": grads})
        print(f"ref step {step}: loss {loss.item():.10f} grad_norm {grad_norm.item():.6f} lr {lr}", flush=True)
    rec["params"] = {n: sha(p) for n, p in policy.named_parameters() if p.requires_grad}
    torch.save(rec, out)


def ours(samples_file: str, ref_file: str, run_dir: str) -> None:
    import torch.distributed as dist

    import openram.trainer.trainer as trainer_module
    from openram.models.vla0_smol import VLA0SmolPolicy, VLA0SmolProcessor
    from openram.models.vla0_smol.convert_vla0_smol_checkpoint import config_from_checkpoint, rename
    from openram.trainer import TrainingArguments, train

    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.use_deterministic_algorithms(True, warn_only=True)  # the ref side's reproducibility pins
    from openram.models.backbone.smolvlm.modeling_smolvlm import VisionAttention

    math_sdpa(VisionAttention)
    r = torch.load(ref_file, weights_only=False)
    config = config_from_checkpoint(CKPT)
    policy = VLA0SmolPolicy(config)
    policy.load_state_dict({rename(k.removeprefix("module.")): v for k, v in r["init"].items()}, strict=True)
    processor = VLA0SmolProcessor(config, tokenizer_file=SMOLVLM2 / "tokenizer.json")
    args = TrainingArguments(
        output_dir=run_dir, batch_size=BATCH, num_epochs=1, total_steps=TOTAL, max_steps=STEPS, lr=5e-5,
        betas=(0.9, 0.95), weight_decay=0.01, lerobot_schedule=(1000, TOTAL), min_lr_ratio=5e-6 / 5e-5,
        max_grad_norm=1.0, torch_clipping=True, param_dtype="float32", master_weights=False,
        autocast_dtype="bfloat16", cast_forward_inputs=False, shuffle=False, seed=SEED, seed_per_rank=False,
        log_every=1,
    )  # fmt: skip
    if not dist.is_initialized():  # `both` runs after the ref side's Accelerator, which already created the group
        dist.init_process_group("nccl")
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    random.seed(SEED)  # the reference masking's RNG (the trainer seeds torch itself)
    grads: list[dict] = []
    clip = trainer_module.clip_grad_norm_torch  # (args.torch_clipping)
    local = lambda t: t.full_tensor() if hasattr(t, "full_tensor") else t  # noqa: E731

    def recording_clip(params, max_norm, clip_dtype=None):
        grads.append({n: sha(local(p.grad)) for n, p in policy.named_parameters() if p.grad is not None})
        return clip(params, max_norm, clip_dtype)

    trainer_module.clip_grad_norm_torch = recording_clip
    train(args, policy, processor, torch.load(samples_file, weights_only=False))
    params = {n: sha(local(p)) for n, p in policy.named_parameters() if p.requires_grad}
    if dist.get_rank() == 0:
        torch.save({"grads": grads, "params": params}, Path(run_dir) / "ours.pt")


def both(samples_file: str, ref_file: str, run_dir: str) -> None:
    ref(samples_file, ref_file)
    torch.cuda.empty_cache()
    ours(samples_file, ref_file, run_dir)


def compare(ref_file: str, run_dir: str) -> None:
    from openram.models.vla0_smol.convert_vla0_smol_checkpoint import rename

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
    {"samples": samples, "ref": ref, "ours": ours, "both": both, "compare": compare}[sys.argv[1]](*sys.argv[2:])
