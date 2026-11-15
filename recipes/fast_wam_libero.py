"""FastWAM on LIBERO (4 suites, 2 cameras at 224x224): FastWAM's `libero_optional_idm_2cam224_1e-4` recipe.

    torchrun --nproc-per-node 8 -m actionkit.trainer recipes/fast_wam_libero.py output_dir=$HOME/actionkit/runs/<exp>

Reference: configs/task/libero_optional_idm_2cam224_1e-4.yaml on configs/train.yaml, launched by
scripts/train_zero1.sh (accelerate + DeepSpeed ZeRO-1, bf16) on 8 GPUs. Its `max_grad_norm: 1.0` has no effect: the
DeepSpeed config has no `gradient_clipping`, so DeepSpeed's default 0 (off) applies and accelerate only reads the
norm back (checked on DeepSpeed 0.18.7 + accelerate 1.12). We do not clip either.
"""

from __future__ import annotations

import dataclasses
import math
from pathlib import Path

import torch
import torch.distributed as dist
from torch.utils.data import ConcatDataset, Dataset

from actionkit.data import libero
from actionkit.data.lerobot import LeRobotDataset
from actionkit.data.requirements import DataRequirements
from actionkit.models.fast_wam import FastWAMConfig, FastWAMPolicy, FastWAMProcessor
from actionkit.models.fast_wam.convert_fast_wam_checkpoint import init_policy_from_wan, released_norm_stats
from actionkit.trainer import TrainingArguments

SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")  # the reference's order (= sample indices)


class LiberoDataset(Dataset):
    """Canonical samples of one LIBERO suite (LeRobot v3), one per frame."""

    def __init__(self, root: Path, req: DataRequirements):
        self.req = req
        self.frames = LeRobotDataset(root, libero.delta_indices(req))

    def __len__(self) -> int:
        return len(self.frames)

    def __getitem__(self, index: int) -> dict:
        return libero.to_canonical(self.frames[index], self.req)


def build_policy(config: FastWAMConfig, models: Path) -> FastWAMPolicy:
    """FastWAM's from-scratch training init: Wan2.2-TI2V-5B video expert, action expert interpolated from it, Wan2.2
    VAE and UMT5 encoder; the action encoder / head and the proprio encoder keep their random init (seeded here;
    the trainer broadcasts rank 0's weights)."""
    torch.manual_seed(0)
    policy = FastWAMPolicy(config)
    init_policy_from_wan(policy, models)
    return policy


def recipe(
    output_dir: str,
    data_dir: str = "~/actionkit/data/LIBERO-fastwam/lerobot_v30",
    models_dir: str = "~/actionkit/models",
    **overrides,
):
    config = FastWAMConfig()  # its defaults are this recipe (optional IDM, action_idm_prob 0.5)
    req = config.data_requirements()
    data = Path(data_dir).expanduser()
    dataset = ConcatDataset([LiberoDataset(data / f"{suite}_no_noops_lerobot", req) for suite in SUITES])
    models = Path(models_dir).expanduser()
    # The min / max stats the reference computed from this data for its release.
    stats_file = models / "yuanty/fastwam/libero_optional_idm_2cam224_dataset_stats.json"
    tokenizer = models / "Wan-AI/Wan2.1-T2V-1.3B/google/umt5-xxl/tokenizer.json"
    processor = FastWAMProcessor(config, released_norm_stats(stats_file, libero.EMBODIMENT), tokenizer_file=tokenizer)
    with torch.device("cuda"):  # 8 ranks' fp32 builds of ~11B parameters would not fit in host memory
        policy = build_policy(config, models)
    args = TrainingArguments(
        output_dir=output_dir,
        # FastWAM's global batch, 16 per GPU x 8 GPUs: the same 128 samples per step (and so the same steps per
        # epoch and LR schedule) on any number of GPUs dividing 128.
        batch_size=128 // dist.get_world_size(),
        # Passes of 16 samples, as FastWAM's (one noise draw per 16); they fit on an 80 GB A100 with per-layer
        # gradient checkpointing (FastWAMConfig default). Fewer than 8 GPUs: several passes per step, summed in bf16.
        micro_batches=128 // dist.get_world_size() // 16,
        num_epochs=10,
        lr=1e-4,
        betas=(0.9, 0.95),
        weight_decay=1e-2,
        warmup_ratio=0.05,
        min_lr_ratio=0.01,
        max_grad_norm=math.inf,
        param_dtype="bfloat16",
        seed=42,
        num_workers=8,
        log_every=10,
        save_every=2000,
    )
    return dataclasses.replace(args, **overrides), policy, processor, dataset
