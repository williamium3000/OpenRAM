"""Cosmos Policy on LIBERO (the four suites, one model): cosmos-policy @18a2acc's `cosmos_predict2_2b_480p_libero`
(docs/models/cosmos_policy.md, P).

    torchrun --nproc-per-node 8 -m openram.trainer recipes/cosmos_policy_libero.py output_dir=$HOME/openram/runs/<exp>

From `init`: the base `nvidia/Cosmos-Predict2-2B-Video2World` DiT converted with the Wan2.1 VAE (theirs: its
480p / 16 fps checkpoint), or for a smoke run the converted release. Data: `nvidia/LIBERO-Cosmos-Policy`
(`CosmosLiberoDataset`: demos and policy rollouts, half and half, world-model / value-function samples, the "stronger"
augmentation; the reference's samples bit for bit, scripts/parity/cosmos_policy_data.py). Their training as the
training-step parity (T) runs it: bf16 parameters with float32 masters, TE's FusedAdam update (lr 1e-4, betas
(0.9, 0.99), eps 1e-8, weight decay 0.1 on every parameter), `clip_grad_norm_` at 1.0 on the bf16 gradients, the
reference's FSDP units without a mixed-precision cast of their inputs, TF32; imaginaire's LambdaLinear schedule
(warmup from 1e-6 over 1,000 steps, linear to 0.3 at 30,000, then 0.06); RNGs seeded with 0 + rank (its
`set_random_seed(by_rank=True)`), 12 workers. 40,000 steps (their README) of a global batch of 1,920 (theirs: 64 GPUs
x 30; here GPUs x passes of `micro_batch`, the mean over the passes' losses: the same gradient up to summation order).
Differences: the reference's sampler never calls `set_epoch` (every epoch in the same order); ours reshuffles each
epoch, deals samples to ranks in another order, and seeds its workers per pass; no EMA either way. The trained
processor keeps the dataset's statistics and T5 table (equal to the release's).
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import torch
import torch.distributed as dist

from openram.models.cosmos_policy.convert_cosmos_policy_checkpoint import released_norm_stats
from openram.models.cosmos_policy.dataset_cosmos_policy import CosmosLiberoDataset
from openram.models.cosmos_policy.modeling_cosmos_policy import CosmosPolicy
from openram.models.cosmos_policy.processing_cosmos_policy import CosmosPolicyProcessor
from openram.trainer import TrainingArguments

STEPS, GLOBAL_BATCH, PASS = 40_000, 1920, 30  # README; 64 GPUs x 30 per step
SCHEDULE = dict(warm_up_steps=[1000, 0], cycle_lengths=[30000, 100000000000000], f_start=[1e-6, 0.06],
                f_max=[1.0, 0.06], f_min=[0.3, 0.06])  # fmt: skip


def recipe(
    output_dir: str,
    init: str = "~/openram/runs/cosmos_base/policy",
    data_dir: str = "~/openram/data/LIBERO-Cosmos-Policy",
    global_batch: int = GLOBAL_BATCH,
    micro_batch: int = PASS // 2,  # 30 per pass OOMed on an A100-80GB (docs/models/cosmos_policy.md, P: smoke)
    **overrides,
):
    world = dist.get_world_size()
    batch = global_batch // world
    if global_batch % world or batch % micro_batch:
        raise ValueError(f"global batch {global_batch} must be {world} GPUs x whole passes of {micro_batch}")
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True  # (its model loader)
    policy = CosmosPolicy.from_pretrained(Path(init).expanduser(), dtype=torch.bfloat16)
    data = Path(data_dir).expanduser()
    dataset = CosmosLiberoDataset(data, image_size=policy.config.image_size)
    stats = released_norm_stats(data / "success_only/dataset_statistics.json")
    processor = CosmosPolicyProcessor(policy.config, stats, text_embeddings=dataset.text)
    args = TrainingArguments(
        output_dir=output_dir,
        batch_size=batch,
        micro_batches=batch // micro_batch,
        num_epochs=1,
        total_steps=STEPS,
        lr=1e-4,
        betas=(0.9, 0.99),
        weight_decay=0.1,
        te_adam=True,
        lambda_linear=SCHEDULE,
        max_grad_norm=1.0,
        torch_clipping=True,
        clip_dtype="bfloat16",
        cast_forward_inputs=False,
        seed=0,
        num_workers=12,
        log_every=10,
        save_every=1000,
        save_max=5,
    )
    return dataclasses.replace(args, **overrides), policy, processor, dataset
