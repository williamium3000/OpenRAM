"""LeWorldModel from scratch on one of its datasets, with le-wm's own training recipe (docs/models/lewm.md, "Training"):

    torchrun --nproc-per-node 1 -m openram.trainer recipes/lewm.py output_dir=$HOME/openram/runs/<exp> env=pusht

One GPU, batch 128 windows of 4 frames (every 5 env steps) and 4 action blocks, on the reference's training subset (a
90% random split of the windows, seed 3072); AdamW lr 5e-5 / weight decay 1e-3, clipping at norm 1.0, LR warmup from 0
over 1% of the steps then cosine to 0, float32 weights with a bf16 autocast forward (Lightning's bf16-mixed);
`epochs` 100 = le-wm's config (the paper says 10). The action statistics are the dataset's, as the reference computes
them. Differences from le-wm's run: our sampler (seeded, padded epochs: same number of steps, another order), no
validation pass (le-wm logs a validation loss every epoch; it does not affect training), seeded model init.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import torch

from openram.data.lewm import LeWMDataset, action_stats, train_split
from openram.models.lewm import LeWMConfig, LeWMPolicy, LeWMProcessor
from openram.trainer import TrainingArguments

DATASETS = {  # le-wm config/train/data/*.yaml
    "pusht": "pusht_expert_train.h5",
    "tworoom": "tworoom.h5",
    "reacher": "reacher.h5",
    "cube": "ogbench/cube_single_expert.h5",
}
BATCH = 128


def recipe(output_dir: str, env: str = "pusht", data_dir: str = "~/openram/data/lewm", epochs: int = 100, **overrides):
    path = Path(data_dir).expanduser() / DATASETS[env]
    stats = action_stats(path)
    config = LeWMConfig(action_dim=len(stats["action_mean"]), **stats)
    dataset = LeWMDataset(path, config.data_requirements())
    train = torch.utils.data.Subset(dataset, train_split(len(dataset), seed=3072))
    torch.manual_seed(3072)
    policy = LeWMPolicy(config)
    batch = overrides.get("batch_size", BATCH)
    total = epochs * (len(train) // batch)  # le-wm: `epochs` passes of its drop_last loader
    args = TrainingArguments(
        output_dir=output_dir,
        batch_size=batch,
        num_epochs=epochs,
        total_steps=total,
        lr=5e-5,
        weight_decay=1e-3,
        warmup_ratio=0.01,
        warmup_start=0.0,
        min_lr_ratio=0.0,
        max_grad_norm=1.0,
        param_dtype="float32",
        autocast_dtype="bfloat16",
        seed=3072,
        num_workers=6,
        log_every=100,
        save_every=len(train) // batch,  # every epoch, as le-wm's checkpoint callback
        save_max=None,
    )
    return dataclasses.replace(args, **overrides), policy, LeWMProcessor(config), train
