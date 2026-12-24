"""VLA-0-Smol on LIBERO (4 suites jointly): the released `Robot-Learning-Collective/VLA-0-Smol` train_config.json
(docs/models/vla0_smol.md, "Training run"). Reported (blog, 100k steps, ensembled over the last 8 chunks):
spatial 92.2 / object 97.2 / goal 95.6 / long 91.2, average 94.1 (90.7 unensembled).

    torchrun --nproc-per-node 8 -m openram.trainer recipes/vla0_smol_libero.py output_dir=$HOME/openram/runs/<exp>

From the base SmolVLM2-500M-Video-Instruct (one `<MASK_ACT>` row appended, N(0, 0.02)), every parameter trained in
float32 under bf16 AMP (`use_amp`, backward outside the autocast, as Accelerate runs it); a global batch of 192
(theirs: 8 GPUs x 24), 100,000 steps, AdamW (0.9, 0.95, eps 1e-8, weight decay 0.01), lr 5e-5, lerobot's
CosineDecayWithWarmup (1000 warmup steps, cosine to 5e-6 over the full 100,000), `clip_grad_norm_` 1.0 (accelerate's =
torch's), TF32 matmuls. Data: `HuggingFaceVLA/libero` v3.0 (`image` features: PNG frames decoded by our reader bit for
bit, `scripts/parity/vla0_smol_train.py` samples), the last frame of every episode never sampled (`drop_n_last_frames
1`, lerobot's EpisodeAwareSampler), one global order reshuffled every epoch with ranks taking consecutive slices
(accelerate's BatchSamplerShard = our `shard_data`), seed 1000 on every rank; the processor's training augmentation
(per-sample random 230 crops, action masking) as the reference's. Training is bit-equal over the first
steps on one GPU (`scripts/parity/vla0_smol_train.py`)."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import torch
import torch.distributed as dist

from openram.data.lerobot import LeRobotDataset
from openram.models.vla0_smol.convert_vla0_smol_checkpoint import config_from_checkpoint, init_policy, load_processor
from openram.trainer import TrainingArguments

STEPS, GLOBAL_BATCH = 100_000, 192


class DropLastFrame(torch.utils.data.Dataset):
    """lerobot's EpisodeAwareSampler(drop_n_last_frames=1): each episode's last frame is never drawn."""

    def __init__(self, dataset: LeRobotDataset):
        self.dataset = dataset
        ranges = zip(dataset.ep_from.tolist(), dataset.ep_to.tolist(), strict=True)
        self.indices = [i for start, to in ranges for i in range(start, to - 1)]

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: int):
        return self.dataset[self.indices[index]]


def recipe(
    output_dir: str,
    data_dir: str = "~/openram/data/lerobot/HuggingFaceVLA/libero_8695891",
    models_dir: str = "~/openram/models",
    **overrides,
):
    if GLOBAL_BATCH % dist.get_world_size():
        raise ValueError(f"the global batch {GLOBAL_BATCH} must split evenly over {dist.get_world_size()} ranks")
    torch.backends.cuda.matmul.allow_tf32 = True  # lerobot_train.train
    torch.backends.cudnn.benchmark = True
    models = Path(models_dir).expanduser()
    ckpt = models / "Robot-Learning-Collective/VLA-0-Smol"
    config = config_from_checkpoint(ckpt)  # architecture + statistics
    delta = {
        "observation.state": (0,),
        "observation.images.image": (0,),
        "observation.images.image2": (0,),
        "action": tuple(range(config.chunk)),
    }
    dataset = DropLastFrame(LeRobotDataset(Path(data_dir).expanduser(), delta))
    smolvlm = models / "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"
    processor = load_processor(ckpt, smolvlm)
    torch.manual_seed(1000)  # the reference's set_seed(1000) before make_policy: the resized rows' init draws
    policy = init_policy(smolvlm, config).train()
    args = TrainingArguments(
        output_dir=output_dir,
        batch_size=GLOBAL_BATCH // dist.get_world_size(),
        num_epochs=1,
        total_steps=STEPS,
        lr=5e-5,
        betas=(0.9, 0.95),
        weight_decay=0.01,
        lerobot_schedule=(1000, STEPS),
        min_lr_ratio=5e-6 / 5e-5,
        max_grad_norm=1.0,
        torch_clipping=True,
        param_dtype="float32",
        autocast_dtype="bfloat16",
        master_weights=False,
        cast_forward_inputs=False,  # images / state stay as the processor made them
        seed=1000,  # lerobot's default `seed`
        seed_per_rank=False,  # lerobot's set_seed: the same seed on every rank
        num_workers=4,
        log_every=100,
        save_every=25_000,  # lerobot's `save_freq`
        save_max=None,
    )
    return dataclasses.replace(args, **overrides), policy, processor, dataset
