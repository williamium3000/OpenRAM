"""GR00T N1.7 on LIBERO, one suite per run: Isaac-GR00T 708617f's fine-tune as its README runs it
(examples/LIBERO/README.md, examples/finetune.sh, gr00t/experiment/launch_finetune.py; docs/models/gr00t.md, P).

    torchrun --nproc-per-node 8 -m openram.trainer recipes/gr00t_libero.py output_dir=$HOME/openram/runs/<exp> \
        suite=libero_10

From `nvidia/GR00T-N1.7-3B` with its VLM (Cosmos-Reason2-2B) frozen; the projectors, the DiT, the VL LayerNorm and the
VL self-attention trained, float32 masters, bf16 compute, TF32. 20,000 steps of a global batch of 640 (theirs: 8 GPUs
x 80; on fewer GPUs as passes of 80, a different order of the bf16 gradient sums), AdamW (0.9, 0.999, eps 1e-8) lr
1e-4, weight decay 1e-5 on transformers' groups, transformers' cosine schedule with 5 % warmup, DeepSpeed's clipping
at 1.0, state dropout 0.2 and their image augmentation (the processor's training mode), seed 42 on every rank (HF
Trainer's `set_seed`). Data: the suite's IPEC LeRobot set (our v3.0 FFV1 copy; libero_goal's with their episode-82
wrist-video patch), only the frames whose 16-step chunk lies inside the episode, q01 / q99 from the suite as their
`generate_stats` (the base model has no LIBERO statistics). Not reproduced: their sample order (shards of 10 % of an
episode's steps, a shard schedule, a shuffle buffer per DataLoader worker): ours shuffles the same frames uniformly
per epoch (`LiberoIpecSuite`). Saves every 1,000 steps, the last 5 kept, as theirs.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import torch
import torch.distributed as dist

from openram.data.libero_ipec import LiberoIpecSuite
from openram.models.gr00t import Gr00tConfig
from openram.models.gr00t.convert_gr00t_checkpoint import ipec_statistics, load_policy, load_processor
from openram.trainer import TrainingArguments

STEPS, GLOBAL_BATCH, PASS = 20_000, 640, 80  # README table; 8 GPUs x 80 per step
SUFFIX = {"libero_goal": "_no_noops_1.0.0_lerobot_gr00t_v30_ffv1"}  # (the patched copy)


def recipe(
    output_dir: str,
    suite: str = "libero_10",
    data_dir: str = "~/openram/data/lerobot/IPEC-COMMUNITY",
    models_dir: str = "~/openram/models",
    global_batch: int = GLOBAL_BATCH,
    **overrides,
):
    batch, world = global_batch // dist.get_world_size(), dist.get_world_size()
    if global_batch % world or (batch > PASS and batch % PASS):
        raise ValueError(f"the global batch {global_batch} must split into passes of {PASS} over {world} ranks")
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True  # (HF `tf32=True`)
    models = Path(models_dir).expanduser()
    base, vlm = models / "nvidia/GR00T-N1.7-3B", models / "nvidia/Cosmos-Reason2-2B"
    root = Path(data_dir).expanduser() / f"{suite}{SUFFIX.get(suite, '_no_noops_1.0.0_lerobot_v30_ffv1')}"
    dataset = LiberoIpecSuite(root, Gr00tConfig().data_requirements())
    stats = ipec_statistics(dataset.data)
    policy, processor = load_policy(base, vlm, statistics=stats).train(), load_processor(base, vlm, statistics=stats)
    args = TrainingArguments(
        output_dir=output_dir, batch_size=batch, micro_batches=max(1, batch // PASS), num_epochs=1,
        total_steps=STEPS, lr=1e-4, weight_decay=1e-5, hf_weight_decay=True, warmup_ratio=0.05, hf_warmup=True,
        max_grad_norm=1.0, deepspeed_clipping=True, cast_forward_inputs=False, seed=42, seed_per_rank=False,
        num_workers=4, log_every=10, save_every=1000, save_max=5,
    )  # fmt: skip
    return dataclasses.replace(args, **overrides), policy, processor, dataset
