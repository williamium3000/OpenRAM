"""The reference's optimizer step, observed: HF Trainer (transformers 4.43.1) + DeepSpeed 0.14.5 ZeRO-3 with
ReconVLA's `scripts/zero3.json` and finetune.sh's arguments (bf16, AdamW torch 0.9 / 0.999 / 1e-8, wd 0,
`max_grad_norm` 1.0, cosine with warmup ratio 0.03), here with 2 ranks x 2 micro-batches of 2 per step, on a small
bf16 model (a trained MLP over a frozen layer). Against plain-PyTorch emulations, recomputing every rank's
micro-batch gradients in one process:
  ds:   per micro-batch, each rank's bf16 gradient / world, summed over ranks in bf16 (reduce-scatter), accumulated
        over micro-batches in bf16; float32 masters stepped by torch AdamW; HF's schedule (lr 0 at step 0)
  ours: our trainer (openram.trainer): each rank accumulates its micro-batch gradients in bf16, one bf16 average
        over ranks, float32 AdamW; same schedule
Prints which emulation matches the DeepSpeed masters bit for bit per step, and the gap of the other.
  cd ~/openram/third_party/ReconVLA/reconvla && CUDA_VISIBLE_DEVICES=2,3 ~/openram/envs/reconvla_ref/bin/torchrun \
    --nproc-per-node 2 ~/openram/repo/scripts/parity/reconvla_train_ds.py <report.json>
"""

from __future__ import annotations

import copy
import json
import math
import sys
from pathlib import Path

import deepspeed
import torch
import torch.distributed as dist
import transformers
from torch import nn

LR, STEPS, MICRO, ACCUM, WORLD = 1e-3, 6, 2, 2, 2
N = STEPS * MICRO * ACCUM * WORLD


class Toy(nn.Module):
    def __init__(self):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(64, 256), nn.GELU(), nn.Linear(256, 64))  # trained
        self.frozen = nn.Linear(64, 64)
        self.config = transformers.PretrainedConfig(hidden_size=64)  # DeepSpeed's "auto" bucket sizes

    def forward(self, x, index=None):
        return {"loss": (self.mlp(self.frozen(x)) - x).float().pow(2).mean()}


class Data(torch.utils.data.Dataset):
    def __init__(self):
        self.x = torch.randn(N, 64, generator=torch.Generator().manual_seed(1)).to(torch.bfloat16)

    def __len__(self):
        return N

    def __getitem__(self, i):
        return {"x": self.x[i], "index": i}


def schedule(step: int, total: int, warmup: int) -> float:  # transformers' cosine with warmup
    if step < warmup:
        return step / max(1, warmup)
    return max(0.0, 0.5 * (1.0 + math.cos(math.pi * (step - warmup) / max(1, total - warmup))))


def emulate(model: Toy, data: Data, order: list, mode: str, total: int, warmup: int) -> list[dict[str, torch.Tensor]]:
    """order[step][rank][micro] = sample indices. Returns the float32 masters after each step."""
    model = copy.deepcopy(model)
    params = dict(model.mlp.named_parameters())
    master = {n: p.detach().float().clone().requires_grad_() for n, p in params.items()}
    opt = torch.optim.AdamW(master.values(), lr=LR, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)
    out = []
    for step, ranks in enumerate(order):
        grads = [[None] * ACCUM for _ in range(WORLD)]  # bf16 grads, loss / ACCUM as DeepSpeed scales it
        for r in range(WORLD):
            for k in range(ACCUM):
                model.zero_grad(set_to_none=True)
                (model(data.x[ranks[r][k]].cuda())["loss"] / ACCUM).backward()
                grads[r][k] = {n: p.grad.clone() for n, p in params.items()}
        total_grad = {}
        for n in params:
            if mode == "ds":
                acc = None
                for k in range(ACCUM):
                    reduced = grads[0][k][n] / WORLD
                    for r in range(1, WORLD):
                        reduced = reduced + grads[r][k][n] / WORLD
                    acc = reduced if acc is None else acc + reduced
            else:
                per_rank = []
                for r in range(WORLD):
                    a = grads[r][0][n]
                    for k in range(1, ACCUM):
                        a = a + grads[r][k][n]
                    per_rank.append(a)
                acc = per_rank[0] / WORLD
                for a in per_rank[1:]:
                    acc = acc + a / WORLD
            total_grad[n] = acc.float()
        for group in opt.param_groups:
            group["lr"] = LR * schedule(step, total, warmup)
        for n, m in master.items():
            m.grad = total_grad[n]
        opt.step()
        with torch.no_grad():
            for n, p in params.items():
                p.copy_(master[n])
        out.append({n: m.detach().clone() for n, m in master.items()})
    return out


class Record(transformers.TrainerCallback):
    def __init__(self, model):
        self.model, self.masters, self.lrs = model, [], []

    def on_step_end(self, args, state, control, model=None, optimizer=None, **kw):
        self.masters.append({n: deepspeed.utils.safe_get_full_fp32_param(p).detach().clone()
                             for n, p in self.model.mlp.named_parameters()})  # fmt: skip
        self.lrs.append(kw["lr_scheduler"].get_last_lr()[0])


def main() -> None:
    out = Path(sys.argv[1])
    zero3 = Path("scripts/zero3.json").resolve()
    args = transformers.TrainingArguments(
        output_dir=str(out.parent / "ds_toy"), deepspeed=str(zero3), bf16=True, per_device_train_batch_size=MICRO,
        gradient_accumulation_steps=ACCUM, learning_rate=LR, weight_decay=0.0, warmup_ratio=0.03,
        lr_scheduler_type="cosine", num_train_epochs=1, max_grad_norm=1.0, seed=42, report_to=[], save_strategy="no",
        logging_steps=1, dataloader_drop_last=False, remove_unused_columns=False,
    )  # fmt: skip
    torch.manual_seed(0)
    model = Toy().to(torch.bfloat16)
    model.frozen.requires_grad_(False)
    init = copy.deepcopy(model)
    data = Data()
    seen: list[list[int]] = []  # this rank's micro-batches, in order

    def collate(items):
        seen.append([i["index"] for i in items])
        return {"x": torch.stack([i["x"] for i in items])}

    rec = Record(model)
    trainer = transformers.Trainer(model=model, args=args, train_dataset=data, data_collator=collate, callbacks=[rec])
    trainer.train()
    seen_all = [None] * WORLD
    dist.all_gather_object(seen_all, seen[: STEPS * ACCUM])
    if dist.get_rank() != 0:
        return
    order = [[[seen_all[r][s * ACCUM + k] for k in range(ACCUM)] for r in range(WORLD)] for s in range(STEPS)]
    total, warmup = STEPS, math.ceil(STEPS * 0.03)
    init = init.cuda()
    report = {"ds_lrs": rec.lrs, "schedule": [LR * schedule(s + 1, total, warmup) for s in range(STEPS)],
              "grad_accum_dtype": str(trainer.deepspeed.get_data_types()[1]),
              "communication_data_type": str(trainer.deepspeed.communication_data_type),
              "gradient_clipping": trainer.deepspeed.gradient_clipping(), "steps": []}  # fmt: skip
    emus = {m: emulate(init, data, order, m, total, warmup) for m in ("ds", "ours")}
    for s in range(STEPS):
        rec_s = {}
        for m, masters in emus.items():
            diff = [(rec.masters[s][n].cpu() - masters[s][n].cpu()) for n in masters[s]]
            ref = torch.cat([rec.masters[s][n].cpu().flatten() for n in masters[s]])
            rec_s[m] = {"bit_equal": all(bool((d == 0).all()) for d in diff),
                        "rel_l2": float(torch.cat([d.flatten() for d in diff]).norm() / ref.norm())}  # fmt: skip
        report["steps"].append(rec_s)
        print(s, json.dumps(rec_s), flush=True)
    print(json.dumps({k: v for k, v in report.items() if k != "steps"}, indent=1))
    out.write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
