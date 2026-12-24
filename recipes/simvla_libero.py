"""SimVLA on LIBERO (the 4 suites + libero_90): `train_smolvlm_large.sh` of LUOyk1999/SimVLA @32700d0, whose step 150,000
is the released `YuankaiLuo/SimVLA-LIBERO` (docs/models/simvla.md, "Training recipe"). Prepared, not yet run.

    torchrun --nproc-per-node 4 -m openram.trainer recipes/simvla_libero.py output_dir=$HOME/openram/runs/<exp>

From SmolVLM-500M-Instruct (float32) and a fresh large action transformer (1024 x 24, concat conditioning): 4 ranks x 64,
AdamW (0.9 / 0.95, eps 1e-8, no weight decay), lr 2e-4 (the VLM 2e-4 x 0.1), the VLM and the transformer core at lr 0
for the first 1000 steps (`freeze_steps`; the action encoder / decoder train from step 0), constant after, clipping at
1.0, float32 weights with bf16 autocast (accelerate's bf16 mixed precision: our param_dtype float32, the policy's
autocast), seed 0. Data: the original LIBERO hdf5 in SimVLA's sampling order (per rank 4 worker streams of shuffled
files / demos / frames, a batch = 64 consecutive items of one stream), color jitter in the processor. Saved every 10,000
steps (theirs); the run is 200,000 steps, the release is step 150,000.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import torch.distributed as dist

from openram.data.libero_hdf5 import LiberoHdf5Dataset, SimVLAStream
from openram.models.backbone.smolvlm import load_smolvlm
from openram.models.simvla import SimVLAConfig, SimVLAPolicy, SimVLAProcessor
from openram.trainer import TrainingArguments

STEPS, BATCH, WORKERS, LR, COEF, FREEZE, SEED = 200_000, 64, 4, 2e-4, 0.1, 1000, 0
CORE = ("backbone", "head.blocks", "head.vlm_proj", "head.pos_emb", "head.norm")  # all but action_encoder / decoder


def recipe(output_dir: str, data_dir: str = "~/openram/data/LIBERO-datasets", models_dir: str = "~/openram/models",
           **overrides):  # fmt: skip
    config = SimVLAConfig()
    smolvlm = Path(models_dir).expanduser() / "HuggingFaceTB/SmolVLM-500M-Instruct"
    world = dist.get_world_size()
    base = LiberoHdf5Dataset(Path(data_dir).expanduser(), num_actions=config.num_actions)
    batch = overrides.get("batch_size", BATCH)  # (the stream decodes its indices with the trainer's batch)
    dataset = SimVLAStream(base, batch_size=batch, world_size=world, workers=WORKERS, seed=SEED)
    processor = SimVLAProcessor(config, tokenizer_file=smolvlm / "tokenizer.json")
    policy = SimVLAPolicy(config)  # the head's init (xavier, N(0, 0.02) positions); the VLM below, float32
    policy.backbone = load_smolvlm(smolvlm, config.backbone).float()
    args = TrainingArguments(
        output_dir=output_dir,
        batch_size=batch,
        num_epochs=1,
        total_steps=STEPS,
        lr=LR,
        lr_groups={"backbone": LR * COEF},
        lr_delays=dict.fromkeys(CORE, FREEZE),
        betas=(0.9, 0.95),
        weight_decay=0.0,
        min_lr_ratio=1.0,  # constant (no warmup, `use_cosine_decay` off)
        max_grad_norm=1.0,
        torch_clipping=True,  # accelerate's clip_grad_norm_ over the DDP-reduced gradients
        param_dtype="float32",
        cast_forward_inputs=False,
        shuffle=False,  # SimVLAStream's order
        seed=SEED,
        num_workers=WORKERS,
        log_every=20,
        save_every=10_000,
        save_max=None,
    )
    return dataclasses.replace(args, **overrides), policy.train(), processor, dataset
