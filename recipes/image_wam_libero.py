"""ImageWAM (FLUX.2 [klein] 4B) on LIBERO (4 suites, 2 cameras at 224x224): ImageWAM's
`libero_flux2_klein_4b_base_imagewam` recipe (the released ImageWAM-FLUX.2-4B-LIBERO `config.yaml`).

    torchrun --nproc-per-node 8 -m actionkit.trainer recipes/image_wam_libero.py output_dir=$HOME/actionkit/runs/<exp>

Reference: configs/task/libero_flux2_klein_4b_base_imagewam.yaml on configs/train.yaml, launched by
scripts/flux2/run_train_flux2_klein_imagewam.sh (accelerate + DeepSpeed ZeRO-1, bf16) on 8 GPUs; the trainer and
DeepSpeed configs are FastWAM's, so `max_grad_norm: 1.0` has no effect there either (recipes/fast_wam_libero.py). Two
differences: the reference trains on a precomputed Qwen3 text cache, we encode the prompts online; on 80 GB GPUs a
step runs in passes of 5 samples (own noise draws, gradients summed in bf16) instead of one pass of 10.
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
from actionkit.models.image_wam import ImageWAMConfig, ImageWAMPolicy, ImageWAMProcessor
from actionkit.models.image_wam.convert_image_wam_checkpoint import init_policy_from_flux2, released_norm_stats
from actionkit.trainer import TrainingArguments

SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")  # the reference's order (= sample indices)


# Copied from recipes/fast_wam_libero.py
class LiberoDataset(Dataset):
    """Canonical samples of one LIBERO suite (LeRobot v3), one per frame."""

    def __init__(self, root: Path, req: DataRequirements):
        self.req = req
        self.frames = LeRobotDataset(root, libero.delta_indices(req))

    def __len__(self) -> int:
        return len(self.frames)

    def __getitem__(self, index: int) -> dict:
        return libero.to_canonical(self.frames[index], self.req)


def build_policy(config: ImageWAMConfig, models: Path) -> ImageWAMPolicy:
    """ImageWAM's from-scratch training init: FLUX.2 [klein] base 4B video expert, action expert interpolated from
    it, FLUX.2 AE and Qwen3-4B; the action encoder / head and the proprio encoder keep their random init (seeded
    here; the trainer broadcasts rank 0's weights)."""
    torch.manual_seed(0)
    policy = ImageWAMPolicy(config)
    init_policy_from_flux2(policy, models)
    return policy


def recipe(
    output_dir: str,
    data_dir: str = "~/actionkit/data/LIBERO-fastwam/lerobot_v30",
    models_dir: str = "~/actionkit/models",
    **overrides,
):
    config = ImageWAMConfig()  # its defaults are this recipe (incl. the train augmentation, p = 0.65)
    req = config.data_requirements()
    data = Path(data_dir).expanduser()
    dataset = ConcatDataset([LiberoDataset(data / f"{suite}_no_noops_lerobot", req) for suite in SUITES])
    models = Path(models_dir).expanduser()
    # The min / max stats the reference computed from this data for its release (= `compute_min_max` on it).
    stats_file = models / "yuyangalin/ImageWAM-FLUX.2-4B-LIBERO/dataset_stats.json"
    tokenizer = models / "Qwen/Qwen3-4B/tokenizer.json"
    processor = ImageWAMProcessor(config, released_norm_stats(stats_file, libero.EMBODIMENT), tokenizer_file=tokenizer)
    with torch.device("cuda"):  # 8 ranks' fp32 builds of ~8B parameters would not fit in host memory
        policy = build_policy(config, models)
    args = TrainingArguments(
        output_dir=output_dir,
        # ImageWAM's global batch, 10 per GPU x 8 GPUs: the same 80 samples per step (and so the same steps per epoch
        # and LR schedule) on any number of GPUs dividing 80.
        batch_size=80 // dist.get_world_size(),
        # Passes of 5 samples: 10 do not fit on an 80 GB A100 next to the online Qwen3 (docs/models/image_wam.md).
        micro_batches=80 // dist.get_world_size() // 5,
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
        save_every=1000,
    )
    return dataclasses.replace(args, **overrides), policy, processor, dataset
