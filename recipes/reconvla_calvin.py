"""ReconVLA fine-tune on CALVIN ABC→D from the released pretrain checkpoint: the reference's finetune.sh run
(docs/models/reconvla.md, "Training recipe").

    torchrun --nproc-per-node 8 -m openram.trainer recipes/reconvla_calvin.py output_dir=$HOME/openram/runs/<exp>

Needs the gaze boxes of the training split (scripts/calvin_gaze_crops.py <split> <boxes>) and, by default, the split
cut to what the run reads (scripts/calvin_cut_npz.py; same samples as the full split).
Reference: HF Trainer + DeepSpeed ZeRO-3, bf16, 6 GPUs x 8 samples x 8 accumulation steps = 384 per step, 2 epochs,
AdamW lr 2e-5 (0.9 / 0.999, wd 0), transformers' cosine schedule with 3% warmup, TF32, no clipping (the DeepSpeed config
has no `gradient_clipping`), seed 42 on every rank (ours: 42 + rank); the denoiser is freshly initialized (unseeded there, seeded here). Differences
(scripts/parity/reconvla_train_ds.py): DeepSpeed reduces every micro-batch's gradients over the ranks in bf16 and
accumulates the reduced ones in bf16, we accumulate each rank's micro-batches in bf16 and reduce once (same sum,
other rounding); data order: our seeded shuffle, theirs LLaVA's length-grouped one (CALVIN prompts differ by a few
tokens, so it is a shuffle as well).
"""

from __future__ import annotations

import dataclasses
import json
import math
from pathlib import Path

import torch
import torch.distributed as dist

from openram.data.calvin import CalvinDataset
from openram.models.reconvla import ReconVLAConfig, ReconVLAPolicy, ReconVLAProcessor
from openram.models.reconvla.convert_reconvla_checkpoint import qwen2_tokenizer, released_policy_state_dict
from openram.models.reconvla.modeling_reconvla import ReconDenoiser
from openram.trainer import TrainingArguments

PRETRAIN = "zzyzyzy/ReconVLA/pretrain-checkpoint-10388"
SIGLIP = "google/siglip-so400m-patch14-384"
VAE = "zzyzzzz699/recon_pretrained_vae"


def build_policy(config: ReconVLAConfig, models: Path, seed: int = 0) -> ReconVLAPolicy:
    """The released pretrain checkpoint (LLM, projector), SigLIP and the VAE encoder; the denoiser freshly
    initialized (seeded; the trainer broadcasts rank 0's weights)."""
    with torch.device("meta"):
        policy = ReconVLAPolicy(config)
    torch.manual_seed(seed)
    denoiser = ReconDenoiser(config)
    sd = released_policy_state_dict(models / PRETRAIN, models / SIGLIP, models / VAE, config)
    sd |= {f"mm_inv_projector.{k}": v for k, v in denoiser.state_dict().items()}
    policy.load_state_dict(sd, strict=True, assign=True)
    return policy


def recipe(
    output_dir: str,
    data_dir: str = "~/openram/data/calvin/task_ABC_D_reconvla/training",  # scripts/calvin_cut_npz.py's (or the
    boxes: str = "~/openram/data/calvin/task_ABC_D_reconvla/reconvla_gaze_boxes_training.json",  # full split)
    models_dir: str = "~/openram/models",
    **overrides,
):
    torch.backends.cuda.matmul.allow_tf32 = True  # finetune.sh's --tf32 True: the denoiser's float32 GEMMs
    torch.backends.cudnn.allow_tf32 = True
    config = ReconVLAConfig()
    models = Path(models_dir).expanduser()
    out = Path(output_dir).expanduser()
    tokenizer = out / "tokenizer.json"
    if dist.get_rank() == 0:
        out.mkdir(parents=True, exist_ok=True)
        qwen2_tokenizer(models / PRETRAIN).save(str(tokenizer))
    dist.barrier()
    processor = ReconVLAProcessor(config, tokenizer_file=tokenizer)
    dataset = CalvinDataset(Path(data_dir).expanduser(), json.loads(Path(boxes).expanduser().read_text()))
    policy = build_policy(config, models)
    args = TrainingArguments(
        output_dir=output_dir,
        batch_size=384 // dist.get_world_size(),  # the reference's 384 per step on any number of GPUs dividing it
        micro_batches=384 // dist.get_world_size() // 8,  # passes of 8, as theirs
        num_epochs=2,
        lr=2e-5,
        betas=(0.9, 0.999),
        weight_decay=0.0,
        warmup_ratio=0.03,
        hf_warmup=True,
        min_lr_ratio=0.0,
        max_grad_norm=math.inf,
        param_dtype="bfloat16",
        seed=42,  # + rank (`seed_per_rank`): a deliberate deviation, the reference seeds every rank with 42 (identical
        # VAE / denoiser noise on all ranks); the parity scripts pass seed_per_rank=False to match it
        num_workers=8,
        log_every=10,
        save_every=500,
    )
    return dataclasses.replace(args, **overrides), policy, processor, dataset
