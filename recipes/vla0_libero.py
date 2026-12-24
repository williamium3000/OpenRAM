"""VLA-0 on LIBERO (4 suites jointly): the released `ankgoyal/vla0-libero` checkpoint's recipe (docs/models/vla0.md,
"Paper vs code": its `model_last.pth` holds the schedule actually run).

    torchrun --nproc-per-node 8 -m openram.trainer recipes/vla0_libero.py output_dir=$HOME/openram/runs/<exp>

From the base Qwen2.5-VL-3B-Instruct, every parameter trained: a global batch of 64 (theirs: 8 GPUs x 8; on fewer GPUs
as passes of 8), 252,000 steps (24 epochs of 10,500 steps there), AdamW (0.9, 0.999, eps 1e-8, weight decay 1e-10) on
the bf16 weights themselves (no float32 masters, bf16 optimizer states), lr 4e-5 constant (5e-6 x 8 GPUs; `LR_SCHED
none`), no gradient clipping, gradients reduced in bf16 (DDP's all-reduce of bf16 gradients). Data:
`physical-intelligence/libero` (the lossless v3.0 copy, `scripts/convert_lerobot_v2_to_v30.py --codec ffv1`), every
rank shuffling the whole dataset itself (theirs: a DataLoader per rank without DistributedSampler, unseeded; ours
seeded 42 + rank); the processor's training augmentation (crops, color jitter, masked actions) as the reference's.
Training is bit-equal over the first steps on one GPU (`scripts/parity/vla0_train.py`; several GPUs:
`vla0_train_multi.py`); the full run is compared on performance (94.7).
"""

from __future__ import annotations

import dataclasses
import math
from pathlib import Path

import torch.distributed as dist

from openram.data.libero_openpi import LiberoOpenpiDataset
from openram.models.vla0 import VLA0Config
from openram.models.vla0.convert_vla0_checkpoint import load_policy, load_processor
from openram.trainer import TrainingArguments

GLOBAL_BATCH, PASS, STEPS, LR = 64, 8, 252_000, 4e-5


def recipe(
    output_dir: str,
    data_dir: str = "~/openram/data/lerobot/physical-intelligence/libero_v30_ffv1",
    base_vlm: str = "~/openram/models/Qwen/Qwen2.5-VL-3B-Instruct",
    **overrides,
):
    if GLOBAL_BATCH % (dist.get_world_size() * PASS):
        raise ValueError(f"the global batch {GLOBAL_BATCH} must be whole passes of {PASS} per GPU")
    per_gpu = GLOBAL_BATCH // dist.get_world_size()
    config = VLA0Config()
    base = Path(base_vlm).expanduser()
    dataset = LiberoOpenpiDataset(str(Path(data_dir).expanduser()), config.data_requirements())
    processor = load_processor(base, config)
    policy = load_policy(base, config).train()
    args = TrainingArguments(
        output_dir=output_dir,
        batch_size=per_gpu,
        micro_batches=per_gpu // PASS,
        num_epochs=1,
        total_steps=STEPS,
        lr=LR,
        betas=(0.9, 0.999),
        weight_decay=1e-10,
        min_lr_ratio=1.0,  # no warmup, constant
        max_grad_norm=math.inf,
        param_dtype="bfloat16",
        reduce_dtype="bfloat16",
        master_weights=False,
        cast_forward_inputs=False,
        shard_data=False,
        seed=42,
        num_workers=8,
        log_every=10,
        save_every=10_000,
    )
    return dataclasses.replace(args, **overrides), policy, processor, dataset
