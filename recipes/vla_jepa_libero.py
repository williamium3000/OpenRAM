"""VLA-JEPA on LIBERO (4 suites jointly): the released `ginwind/VLA-JEPA` LIBERO fine-tune's recipe
(`vlajepa_libero_ft.yaml`; docs/models/vla_jepa.md), with DeepSpeed ZeRO-2 bf16's semantics.

    torchrun --nproc-per-node 8 -m openram.trainer recipes/vla_jepa_libero.py output_dir=$HOME/openram/runs/<exp>

From the released Pretrain checkpoint, everything but the V-JEPA 2 encoder trained (the reference leaves the encoder
in its optimizer with zero gradients; its wd decay `mul_(1 - lr * 1e-8)` rounds to a float32 no-op, so freezing it is
bit-equal): a global batch of 256 (theirs: 8 GPUs x 32), 30,000 steps (saves every 10,000, as theirs), AdamW
(0.9, 0.95, eps 1e-8, weight decay 1e-8) with lr 1e-5 for the VLM and 1e-4 for the action head — the released run's
`learning_rate` names no other module, so the world model trains at the base 3e-5 (the LIBERO `config.yaml` dump is
the recipe; the repo's `vlajepa_libero_ft.yaml` has since changed) — transformers' cosine_with_min_lr (5,000 warmup
steps from 0, then one cosine factor for all groups to the floor `min_lr` 1e-6 / base, transformers derives it from
`optimizer.defaults["lr"]` = the base group's 3e-5), DeepSpeed's gradient clipping at 1.0,
float32 masters from the bf16 weights, gradients reduced in bf16, seed 42, no gradient checkpointing (the yaml's
flag is never read). Data: their `libero_all` mixture with `delete_pause_frame=True` (their fork's default;
272,104 frames) from the lossless v3.0 copies, drawn per (epoch, index), no shuffling — bit-equal to theirs
(scripts/parity/vla_jepa_data.py). Their in-loop eval every 100 steps takes a rank-0 batch it does not train on and
draws rank-0 CUDA noise; not reproduced, as StarVLA: training is bit-equal over the first steps
(scripts/parity/vla_jepa_train.py), the full run is compared on performance."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import torch
import torch.distributed as dist

from openram.data.libero_ipec import LiberoIpecMixture
from openram.models.vla_jepa import VLAJEPAConfig, VLAJEPAPolicy, VLAJEPAProcessor
from openram.models.vla_jepa.convert_vla_jepa_checkpoint import rename
from openram.models.vla_jepa.modeling_vla_jepa import block_causal_mask
from openram.trainer import TrainingArguments

GLOBAL_BATCH, STEPS, WARMUP, BASE_LR = 256, 30_000, 5_000, 3e-5


def recipe(
    output_dir: str,
    data_dir: str = "~/openram/data/lerobot/IPEC-COMMUNITY",
    pretrain: str = "~/openram/models/ginwind/VLA-JEPA/Pretrain/checkpoints/VLA-JEPA-pretrain.pt",
    tokenizer: str = "~/openram/models/converted/vla_jepa_libero/tokenizer.json",
    **overrides,
):
    if GLOBAL_BATCH % dist.get_world_size():
        raise ValueError(f"the global batch {GLOBAL_BATCH} must divide over {dist.get_world_size()} GPUs")
    config = VLAJEPAConfig()
    dataset = LiberoIpecMixture(str(Path(data_dir).expanduser()), config.data_requirements(), delete_pause_frames=True)
    processor = VLAJEPAProcessor(config, tokenizer_file=Path(tokenizer).expanduser())
    sd = {}
    for key, value in torch.load(Path(pretrain).expanduser(), map_location="cpu", weights_only=True).items():
        if (ours := rename(key)) is not None:
            sd[ours] = value
    with torch.device("meta"):
        policy = VLAJEPAPolicy(config)
    policy.load_state_dict(sd, strict=True, assign=True)  # bf16, as stored (float32 masters from these)
    policy.backbone.reset_rotary()  # non-persistent buffers stay meta after an assign load
    c = config.wm
    mask = block_causal_mask(c.steps, c.grid_size, c.grid_size, add_tokens=c.action_tokens)
    policy.wm.register_buffer("attn_mask", mask, persistent=False)
    args = TrainingArguments(
        output_dir=output_dir,
        batch_size=GLOBAL_BATCH // dist.get_world_size(),
        num_epochs=1,
        total_steps=STEPS,
        lr=BASE_LR,
        lr_groups={"backbone": 1e-5, "head": 1e-4},  # the wm stays at the base lr: the run names no group for it
        betas=(0.9, 0.95),
        weight_decay=1e-8,
        hf_warmup=True,
        warmup_ratio=WARMUP / STEPS,
        min_lr_ratio=1e-6 / BASE_LR,
        max_grad_norm=1.0,
        deepspeed_clipping=True,
        cast_forward_inputs=False,  # the policy casts its own inputs, as the reference
        shuffle=False,
        seed=42,
        num_workers=8,
        log_every=10,
        save_every=10_000,
        save_max=None,  # every 10k-step policy (the release is step 30,000)
    )
    return dataclasses.replace(args, **overrides), policy.train(), processor, dataset
