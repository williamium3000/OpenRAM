"""π0.5 on LIBERO (4 suites jointly): openpi's `pi05_libero` training config, with the JAX trainer's semantics
(docs/models/pi05.md, "Training recipe").

    torchrun --nproc-per-node 8 -m openram.trainer recipes/pi05_libero.py output_dir=$HOME/openram/runs/<exp>

From `pi05_base` (openpi's float32 PyTorch conversion), every parameter trained: global batch 256, 30,000 steps,
AdamW (b1 0.9, b2 0.95, eps 1e-8, weight decay 1e-10 on every parameter), gradient clipping at global norm 1.0, LR
warmup over 10,000 steps from 5e-5 / 10,001 to 5e-5 then constant (optax's warmup_cosine_decay_schedule with
end = peak), EMA 0.999 of the weights (exported), float32 master weights from the float32 base (not rounded) with
bfloat16 compute (openpi's float32 set computed and reduced in float32), gradients reduced in float32, per-sample
augmentation in the model (augmax's chain), seed 42. Data: openpi's LIBERO conversion read as it does (images resized
by openpi's ResizeImages, quantile statistics of the released pi05_libero), reshuffled every epoch, from its v3.0
lossless-video copy (frame for frame equal to openpi's PNGs; openram/data/libero_openpi.py).
"""

from __future__ import annotations

import dataclasses
import math
from pathlib import Path

import torch
import torch.distributed as dist

from openram.data.libero_openpi import LiberoOpenpiDataset
from openram.models.pi05 import Pi05Config, Pi05Processor
from openram.models.pi05.convert_pi05_checkpoint import load_openpi_policy
from openram.trainer import TrainingArguments

GLOBAL_BATCH, STEPS, WARMUP = 256, 30_000, 10_000


def recipe(
    output_dir: str,
    data_dir: str = "~/openram/data/lerobot/physical-intelligence/libero_v30_ffv1",
    models_dir: str = "~/openram/models",
    **overrides,
):
    if GLOBAL_BATCH % dist.get_world_size():
        raise ValueError(f"the global batch {GLOBAL_BATCH} must split evenly over {dist.get_world_size()} ranks")
    config = Pi05Config(gradient_checkpointing=True)
    dataset = LiberoOpenpiDataset(str(Path(data_dir).expanduser()), config.data_requirements())
    models = Path(models_dir).expanduser()
    processor = Pi05Processor(config, tokenizer_file=models / "big_vision/paligemma_tokenizer.json")
    base = models / "openpi-assets/checkpoints/pi05_base_pytorch_fp32"
    policy = load_openpi_policy(base, config, device="cpu", dtype=torch.float32).train()
    # The trainer's schedule spans whole epochs: 30,000 steps of 256 are 28.1 epochs, so run 29 and stop at 30,000;
    # warmup_ratio gives exactly 10,000 warmup steps, and min_lr_ratio 1 makes the LR constant after them.
    total = math.ceil(len(dataset) / GLOBAL_BATCH) * 29
    args = TrainingArguments(
        output_dir=output_dir,
        batch_size=GLOBAL_BATCH // dist.get_world_size(),
        num_epochs=29,
        max_steps=STEPS,
        lr=5e-5,
        betas=(0.9, 0.95),
        weight_decay=1e-10,
        warmup_ratio=WARMUP / total,
        warmup_start=1 / (WARMUP + 1),
        min_lr_ratio=1.0,
        max_grad_norm=1.0,
        param_dtype="bfloat16",
        reduce_dtype="float32",
        round_master_weights=False,
        cast_forward_inputs=False,  # actions / noise stay float32, as in openpi
        ema_decay=0.999,
        seed=42,
        num_workers=8,
        log_every=10,
        save_every=1000,
    )
    return dataclasses.replace(args, **overrides), policy, processor, dataset
