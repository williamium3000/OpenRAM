"""LingBot-VA post-training on LIBERO-Long: the released `robbyant/lingbot-va-posttrain-libero-long` recipe
(lingbot-va @7c6ffa9 `configs/va_libero_train_cfg.py`, `script/run_va_posttrain.sh` with NGPU=8; docs/models/lingbot_va.md).

    torchrun --nproc-per-node 8 -m openram.trainer recipes/lingbot_va_libero.py output_dir=$HOME/openram/runs/<exp>

From `robbyant/lingbot-va-base` (the transformer; UMT5 / VAE are the release's files) on the released latent set
`robbyant/libero-long-lerobot` (500 episode segments, `LingBotLatentDataset`: the reference dataset's samples,
bit-identical, scripts/parity/lingbot_va_data.py), text dropped to the empty prompt's embedding with p = 0.1. 5000
optimizer steps of a global 80 segments (theirs: 8 GPUs x 1 x 10 accumulation passes; here GLOBAL / GPUs passes of
one segment per GPU, gradients reduced once per step), AdamW (fused) lr 1e-5, 10 warmup steps from 0 then constant,
betas (0.9, 0.95), wd 0.1, clip 2.0, FSDP2 with float32 masters, bf16 compute, float32 reduction, the reference's
units and per-block activation checkpointing (these settings: the training-step parity, T). Differences: the
segments are shuffled per epoch over all ranks with seed 42 as the reference's `DistributedSampler`, but dealt to
ranks / passes in another order; our RNGs are seeded (theirs are not); saves every 1000 steps (theirs 200).
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import torch
import torch.distributed as dist

from openram.models.lingbot_va.convert_lingbot_va_checkpoint import load_release
from openram.models.lingbot_va.dataset_lingbot_va import LingBotLatentDataset
from openram.models.lingbot_va.processing_lingbot_va import LingBotVAProcessor
from openram.trainer import TrainingArguments

GLOBAL, STEPS, WARMUP = 80, 5000, 10


def empty_prompt_embedding(policy, processor) -> torch.Tensor:
    """The empty prompt's UMT5 embedding [512, 4096] (bf16, padded positions zeroed): the reference dataset's text
    dropout target (`empty_emb.pt`, computed by its `_get_t5_prompt_embeds("")` on the GPU; ours is bit-equal)."""
    ids, mask = processor.tokenizer([""])
    encoder = policy.text_encoder.to("cuda", torch.bfloat16)
    with torch.no_grad():
        out = encoder(ids.cuda(), mask.cuda()).to(torch.bfloat16)
    encoder.to("cpu")
    return torch.where(mask.cuda().bool()[..., None], out, 0)[0].cpu()


def recipe(
    output_dir: str,
    release: str = "~/openram/models/robbyant/lingbot-va-posttrain-libero-long",
    base: str = "~/openram/models/robbyant/lingbot-va-base",
    data_dir: str = "~/openram/data/robbyant/libero-long-lerobot",
    layers: int | None = None,  # keep the first n blocks (a smoke run of the cut model)
    **overrides,
):
    world = dist.get_world_size()
    if GLOBAL % world:
        raise ValueError(f"the global batch {GLOBAL} must be whole passes per GPU")
    release_dir, base_dir = Path(release).expanduser(), Path(base).expanduser()
    policy = load_release(release_dir, transformer=base_dir)
    if layers is not None:
        policy.transformer.blocks = policy.transformer.blocks[:layers]
    processor = LingBotVAProcessor(policy.config, tokenizer_file=release_dir / "tokenizer/tokenizer.json")
    dataset = LingBotLatentDataset(
        Path(data_dir).expanduser(), policy.config, empty_prompt_embedding(policy, processor), cfg_prob=0.1
    )
    args = TrainingArguments(
        output_dir=output_dir,
        batch_size=GLOBAL // world,  # one pass per segment (`LingBotVAProcessor` train mode)
        num_epochs=1,
        total_steps=STEPS,
        lr=1e-5,
        betas=(0.9, 0.95),
        weight_decay=0.1,
        fused_adamw=True,
        hf_warmup=True,
        warmup_ratio=(WARMUP - 1e-6) / STEPS,  # (ceil: exactly WARMUP steps)
        min_lr_ratio=1.0,
        max_grad_norm=2.0,
        reduce_dtype="float32",
        cast_forward_inputs=False,
        seed=42,
        num_workers=4,
        log_every=10,
        save_every=1000,
        save_max=None,
    )
    return dataclasses.replace(args, **overrides), policy, processor, dataset
