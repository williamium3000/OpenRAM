"""StarVLA QwenOFT on LIBERO (4 suites jointly): the released `StarVLA/Qwen3-VL-OFT-LIBERO-4in1` run's recipe
(its config.yaml; docs/models/starvla.md), with DeepSpeed ZeRO-2 bf16's semantics.

    torchrun --nproc-per-node 8 -m openram.trainer recipes/starvla_libero.py output_dir=$HOME/openram/runs/<exp>

From Qwen3-VL-4B-Instruct with a freshly initialized OFT head, every parameter trained: a global batch of 128 (theirs:
8 GPUs x 16; on fewer GPUs as passes of 16, a different data order), an 80,000-step schedule (the release is its
step-50,000 checkpoint; all saves are kept, every 10,000 steps as theirs), AdamW (0.9, 0.95, eps 1e-8, weight decay
1e-8) with lr 1e-5 for the VLM and 1e-4 for the head, transformers' cosine_with_min_lr (5,000 warmup steps
from 0, then cosine to 1e-6, relative to the base lr 2.5e-5), DeepSpeed's gradient clipping at 1.0, float32 masters
from the bf16 weights, gradients reduced in bf16, seed 42. Data: their `libero_all` mixture of IPEC-COMMUNITY's
four suites (openram/data/libero_ipec.py: drawn per item from (epoch, index), no shuffling), from the lossless v3.0
copies (their in-loop eval every 100 steps also takes a batch it does not train on; not reproduced: training is
bit-equal over the first steps, the full run is compared on performance). The head is initialized under seed 42 on
every rank (the reference's is drawn before its seeding).

`delete_pause_frames=True`: an experiment, not the reference's code. The release's code (f18fbc2) trains on every
frame (273,465), yet its `dataset_statistics.json` counts 272,104 transitions, the frames 2318d9d's pause-frame
deletion keeps: its fixed step cache was probably written by older code. This run tests whether training on those
frames reproduces the release better (docs/models/starvla.md, Data).
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import torch
import torch.distributed as dist

from openram.data.libero_ipec import LiberoIpecMixture
from openram.models.starvla import StarVLAConfig, StarVLAProcessor
from openram.models.starvla.convert_starvla_checkpoint import init_policy
from openram.trainer import TrainingArguments

GLOBAL_BATCH, PASS, STEPS, WARMUP, BASE_LR = 128, 16, 80_000, 5_000, 2.5e-5


def recipe(
    output_dir: str,
    data_dir: str = "~/openram/data/lerobot/IPEC-COMMUNITY",
    base_vlm: str = "~/openram/models/Qwen/Qwen3-VL-4B-Instruct",
    delete_pause_frames: bool = False,
    **overrides,
):
    if GLOBAL_BATCH % (dist.get_world_size() * PASS):
        raise ValueError(f"the global batch {GLOBAL_BATCH} must be whole passes of {PASS} per GPU")
    per_gpu = GLOBAL_BATCH // dist.get_world_size()
    config = StarVLAConfig()
    base = Path(base_vlm).expanduser()
    data = str(Path(data_dir).expanduser())
    dataset = LiberoIpecMixture(data, config.data_requirements(), delete_pause_frames=delete_pause_frames)
    processor = StarVLAProcessor(config, tokenizer_file=base / "tokenizer.json")
    torch.manual_seed(42)  # the same head on every rank
    policy = init_policy(base, config).train()
    args = TrainingArguments(
        output_dir=output_dir,
        batch_size=per_gpu,
        micro_batches=per_gpu // PASS,
        num_epochs=1,
        total_steps=STEPS,
        lr=BASE_LR,
        lr_groups={"head": 1e-4, "backbone": 1e-5},
        betas=(0.9, 0.95),
        weight_decay=1e-8,
        hf_warmup=True,
        warmup_ratio=WARMUP / STEPS,
        min_lr_ratio=1e-6 / BASE_LR,
        max_grad_norm=1.0,
        deepspeed_clipping=True,
        cast_forward_inputs=False,  # targets stay float32 (float16-rounded), as QwenOFT's
        shuffle=False,
        seed=42,
        num_workers=8,
        log_every=10,
        save_every=10_000,
        save_max=None,  # every 10k-step policy (the release is step 50,000)
    )
    return dataclasses.replace(args, **overrides), policy, processor, dataset
