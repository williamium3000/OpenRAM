"""SmolVLA on LIBERO (4 suites jointly): the released `HuggingFaceVLA/smolvla_libero` setup (docs/models/smolvla.md,
"Training recipe"). Run: 100,000 steps x 64 on one GPU, 73.75 LIBERO
average (89 / 93 / 76 / 37, 10 trials per task).

    torchrun --nproc-per-node 1 -m openram.trainer recipes/smolvla_libero.py output_dir=$HOME/openram/runs/<exp>

lerobot v0.4.0's `lerobot-train --policy.type=smolvla` with the checkpoint's config: SmolVLM2-500M-Video-Instruct, all 32
layers, frozen (bf16, eval mode), a 32-layer expert of width 480 trained in bf16 (AdamW on the bf16 weights: no
masters), the float32 projections and cross-attention k / v; AdamW (0.9 / 0.95, eps 1e-8, weight decay 1e-10), lr 1e-4,
its CosineDecayWithWarmup (1000 warmup steps from 1e-4 / 1001, cosine over the absolute step to 2.5e-6 at 30,000, flat
after; auto-scaled below 30,000 steps), `clip_grad_norm_` 10 (torch's on one rank), TF32 matmuls, the loss over all 50
steps and 32 dims (v0.4.0 never masks padding). Data: HuggingFaceVLA/libero (= physical-intelligence/libero byte for
byte; its lossless v3.0 copy), chunks of 50 edge-padded, reshuffled every epoch, no image augmentation (lerobot's
default). Steps and batch of the release are not published: STEPS / BATCH below are lerobot's documented LIBERO example
(100,000 x 64 on one GPU; open question).
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import torch
import torch.distributed as dist

from openram.data.libero_openpi import LiberoOpenpiDataset
from openram.models.smolvla import SmolVLAProcessor
from openram.models.smolvla.convert_smolvla_checkpoint import config_from_checkpoint, init_policy
from openram.trainer import TrainingArguments

STEPS, GLOBAL_BATCH = 100_000, 64


def recipe(
    output_dir: str,
    data_dir: str = "~/openram/data/lerobot/physical-intelligence/libero_v30_ffv1",
    models_dir: str = "~/openram/models",
    steps: int = STEPS,
    **overrides,
):
    steps = overrides.pop("total_steps", steps)  # (the schedule below scales with it)
    if GLOBAL_BATCH % dist.get_world_size():
        raise ValueError(f"the global batch {GLOBAL_BATCH} must split evenly over {dist.get_world_size()} ranks")
    torch.backends.cuda.matmul.allow_tf32 = True  # lerobot_train.train
    torch.backends.cudnn.benchmark = True
    models = Path(models_dir).expanduser()
    smolvlm = models / "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"
    config = config_from_checkpoint(models / "HuggingFaceVLA/smolvla_libero")  # architecture + normalizer statistics
    dataset = LiberoOpenpiDataset(str(Path(data_dir).expanduser()), config.data_requirements())
    processor = SmolVLAProcessor(config, tokenizer_file=smolvlm / "tokenizer.json")
    policy = init_policy(smolvlm, config).train()
    # CosineDecayWithWarmupSchedulerConfig.build: below 30,000 steps both lengths scale with the run
    warmup, decay = (1000, 30_000) if steps >= 30_000 else (int(1000 * (steps / 30_000)), steps)
    args = TrainingArguments(
        output_dir=output_dir,
        batch_size=GLOBAL_BATCH // dist.get_world_size(),
        num_epochs=1,
        total_steps=steps,
        lr=1e-4,
        betas=(0.9, 0.95),
        weight_decay=1e-10,
        lerobot_schedule=(warmup, decay),
        min_lr_ratio=2.5e-6 / 1e-4,
        max_grad_norm=10.0,
        torch_clipping=True,
        param_dtype="bfloat16",
        master_weights=False,
        cast_forward_inputs=False,  # images / state / targets stay float32, as lerobot feeds them
        seed=1000,  # lerobot's default `seed`
        seed_per_rank=False,  # lerobot's `set_seed(seed, accelerator)`: the same seed on every rank (accelerate's default)
        num_workers=4,
        log_every=100,
        save_every=20_000,  # lerobot's `save_freq`
        save_max=None,
    )
    return dataclasses.replace(args, **overrides), policy, processor, dataset
