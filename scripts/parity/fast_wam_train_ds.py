"""The reference's optimizer step, observed: accelerate + DeepSpeed ZeRO-1 with the FastWAM launch configs and the
calls of `fastwam/trainer.py` (bf16 model, `Accelerator(mixed_precision="bf16")`, AdamW(betas 0.9/0.95, wd 1e-2),
warmup + cosine schedule, `clip_grad_norm_(max_grad_norm=1.0)`), on a small bf16 model, against plain-PyTorch
emulations of the step:
  bf16 params and gradients, float32 master weights updated by torch AdamW, then rounded back to bf16;
  with and without clipping the global gradient norm to 1.0 (DeepSpeed's formula).
Prints the DeepSpeed facts (dtypes, clipping, optimizer) and which emulation matches bit for bit over a few steps.
Runs in the `fastwam_ref` env on one GPU (or in `imagewam_ref` from ~/actionkit/third_party/ImageWAM, whose
launch configs are identical):
  cd ~/actionkit/third_party/FastWAM && CUDA_VISIBLE_DEVICES=0 accelerate launch \
    --config_file scripts/accelerate_configs/accelerate_zero1_ds.yaml --num_processes 1 \
    ~/actionkit/repo/scripts/parity/fast_wam_train_ds.py <report.json>
"""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from accelerate import Accelerator
from torch import nn

try:
    from fastwam.trainer import Wan22Trainer
except ImportError:  # the imagewam_ref env: ImageWAM's trainer, same optimizer / scheduler / clipping code
    from imagewam.trainer import Wan22Trainer

LR, STEPS, TOTAL = 1e-3, 4, 40  # a large lr so that one step moves bf16 weights; warmup = int(0.05 * TOTAL) = 2


class Toy(nn.Module):
    def __init__(self):
        super().__init__()
        self.dit = nn.Sequential(nn.Linear(64, 256), nn.GELU(), nn.Linear(256, 64))  # trained
        self.vae = nn.Linear(64, 64)  # frozen

    def forward(self, x):
        return (self.dit(self.vae(x)) - x).pow(2).sum()  # large loss: grad norm >> 1, so clipping would show


def optimizer_and_scheduler(params):
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=1e-2, betas=(0.9, 0.95))
    trainer = SimpleNamespace(optimizer=opt, learning_rate=LR)
    return opt, Wan22Trainer._build_scheduler(trainer, "cosine", TOTAL, int(TOTAL * 0.05))


class Emulation:
    """bf16 model + bf16 grads, float32 master copy stepped by torch AdamW, master rounded back into the model."""

    def __init__(self, model: Toy, clip: float | None):
        self.model, self.clip = copy.deepcopy(model), clip
        self.params = [p for p in self.model.parameters() if p.requires_grad]
        self.master = [p.detach().float().clone() for p in self.params]
        self.opt, self.sched = optimizer_and_scheduler(self.master)

    def step(self, x):
        self.model(x).backward()
        grads = [p.grad.float() for p in self.params]
        if self.clip is not None:  # DeepSpeed's `unscale_and_clip_grads`, norm in float64 as `get_grad_norm_direct`
            norm = torch.stack([torch.linalg.vector_norm(g.double()) for g in grads]).square().sum().float().sqrt()
            scale = torch.clamp((norm + 1e-6) / self.clip, min=1.0)
            grads = [g.mul_(1.0 / scale) for g in grads]
        for m, g in zip(self.master, grads, strict=True):
            m.grad = g
        self.opt.step()
        self.sched.step()
        for p, m in zip(self.params, self.master, strict=True):
            p.grad = None
            p.data.copy_(m)


def main() -> None:
    accelerator = Accelerator(
        gradient_accumulation_steps=1, mixed_precision="bf16", step_scheduler_with_optimizer=False
    )
    torch.manual_seed(0)
    model = Toy().to(accelerator.device, torch.bfloat16)  # the reference builds its model in bf16
    model.requires_grad_(False)
    model.dit.requires_grad_(True)
    emulations = {"no_clip": Emulation(model, None), "clip_1.0": Emulation(model, 1.0)}
    data = torch.randn(STEPS * 2, 64, generator=torch.Generator().manual_seed(1)).to(torch.bfloat16)
    loader = torch.utils.data.DataLoader(data, batch_size=2)
    opt, sched = optimizer_and_scheduler(list(model.dit.parameters()))
    engine, opt, loader, sched = accelerator.prepare(model, opt, loader, sched)

    zero = engine.optimizer
    grad_dtypes = set()
    for p in engine.module.dit.parameters():
        p.register_hook(lambda g: grad_dtypes.add(str(g.dtype)))
    report = {
        "zero_stage": engine.zero_optimization_stage(),
        "bf16_enabled": engine.bfloat16_enabled(),
        "gradient_clipping": engine.gradient_clipping(),
        "optimizer_wrapper": type(zero).__name__,
        "client_optimizer": type(zero.optimizer).__name__,
        "param_dtypes": sorted({str(p.dtype) for p in engine.module.parameters()}),
        "master_dtype": str(zero.single_partition_of_fp32_groups[0].dtype),
        "steps": [],
    }
    names = {id(p): n for n, p in engine.module.named_parameters()}
    for step, x in enumerate(loader):
        lr = opt.param_groups[0]["lr"]
        with accelerator.autocast():  # a no-op under DeepSpeed, as in the reference
            loss = engine(x)
        accelerator.backward(loss)
        grad_norm = accelerator.clip_grad_norm_(engine.parameters(), 1.0)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)

        # DeepSpeed's flat float32 master, split back into parameters (world size 1: one partition).
        flat, offset, master = zero.single_partition_of_fp32_groups[0], 0, {}
        for p in zero.bit16_groups[0]:
            master[names[id(p)]] = flat[offset : offset + p.numel()].view_as(p)
            offset += p.numel()
        record = {"step": step, "lr": lr, "loss": loss.item(), "ds_grad_norm": float(grad_norm)}
        for name, emu in emulations.items():
            emu.step(x.to(accelerator.device))
            ep = dict(emu.model.named_parameters())
            em = dict(zip([n for n, p in ep.items() if p.requires_grad], emu.master, strict=True))
            record[name] = {
                "bf16_params_equal": all(torch.equal(p, ep[n]) for n, p in engine.module.named_parameters()),
                "master_max_abs_diff": max((master[n] - em[n]).abs().max().item() for n in master),
            }
        report["steps"].append(record)
        print(json.dumps(record), flush=True)
    report["grad_dtypes"] = sorted(grad_dtypes)
    report["matches"] = [
        name
        for name in emulations
        if all(s[name]["bf16_params_equal"] and s[name]["master_max_abs_diff"] == 0 for s in report["steps"])
    ]
    print(json.dumps({k: v for k, v in report.items() if k != "steps"}, indent=1))
    Path(sys.argv[1]).write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
