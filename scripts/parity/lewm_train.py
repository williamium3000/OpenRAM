"""LeWM training-step parity on one GPU: le-wm's train.py (recorded by `lewm_ref.py train`) vs our trainer
(`openram.trainer.train`: FSDP2 on 1 rank, float32 weights, bf16 autocast, AdamW, clipping 1.0, warmup-cosine LR)
with our dataset reader / processor / policy, from the reference's initial weights, on the reference's batches (its
training subset and sampler order: our run reads them unshuffled), from its CUDA RNG state (SIGReg projections,
dropout). Recorded per step: the batch (sha1), the losses, every gradient before clipping, the LR, every parameter /
buffer after the step. All comparisons exact.
  ours:    STABLEWM_HOME=... PYTHONPATH=. python scripts/parity/lewm_train.py ours <ref_train.pt> <model_dir> \\
             <dataset.h5> <run_dir>      (DETERMINISTIC=1: torch's deterministic algorithms, as the reference run)
  compare: python scripts/parity/lewm_train.py compare <ref_train.pt> <run_dir>/ours_train.pt
"""

import hashlib
import json
import os
import sys
from pathlib import Path

import torch
import torch.distributed as dist
from torch.optim.optimizer import register_optimizer_step_post_hook


def sha(t: torch.Tensor) -> str:
    return hashlib.sha1(t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def full(t: torch.Tensor) -> torch.Tensor:
    return (t.full_tensor() if hasattr(t, "full_tensor") else t).detach().cpu().clone()  # pyright: ignore


def ours(ref_file: str, model_dir: str, dataset: str, run_dir: str) -> None:
    from openram.data.lewm import LeWMDataset, train_split
    from openram.models.lewm import LeWMConfig, LeWMPolicy, LeWMProcessor
    from openram.trainer import TrainingArguments, train
    from openram.trainer import trainer as trainer_module

    if os.environ.get("DETERMINISTIC") == "1":
        torch.use_deterministic_algorithms(True)
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=os.environ.get("MASTER_PORT", "29533"))
    dist.init_process_group("nccl", rank=0, world_size=1)
    torch.cuda.set_device(0)
    ref = torch.load(ref_file, weights_only=False)
    config = LeWMConfig.from_pretrained(model_dir)
    policy = LeWMPolicy(config)
    policy.load_state_dict(ref["init"], strict=True)
    data = LeWMDataset(dataset, config.data_requirements())
    subset = train_split(len(data), 3072)
    assert subset == ref["subset_indices"], "training subset differs from the reference's random_split"
    steps = len(ref["steps"])
    order = [subset[p] for p in ref["positions"][: steps * 128]]
    rec: dict = {"steps": [{} for _ in range(steps)]}
    calls = {"forward": 0, "clip": 0}

    forward = LeWMPolicy.forward

    def recorded_forward(self, pixels, action):
        s = rec["steps"][calls["forward"]]
        calls["forward"] += 1
        out = forward(self, pixels, action)
        s |= {"pixels": sha(pixels), "action": sha(action), "loss": out.loss.detach().cpu(),
              "pred_loss": out.loss_dict["pred_loss"].cpu(), "sigreg_loss": out.loss_dict["sigreg_loss"].cpu()}  # fmt: skip
        return out

    clip = trainer_module.clip_grad_norm

    def recorded_clip(params, replicated, max_norm):
        k = calls["clip"]
        calls["clip"] += 1
        names = {p: n for n, p in policy.named_parameters()}
        rec["steps"][k]["grads"] = {names[p]: full(p.grad) for p in params}
        return clip(params, replicated, max_norm)

    def after_step(optimizer, args, kwargs):
        rec["steps"][calls["clip"] - 1]["after"] = {n: full(v) for n, v in policy.state_dict().items()}

    seed = trainer_module._seed

    def seed_as_reference(s):
        seed(s)
        torch.cuda.set_rng_state(ref["steps"][0]["cuda_rng"])

    LeWMPolicy.forward = recorded_forward
    trainer_module.clip_grad_norm = recorded_clip
    trainer_module._seed = seed_as_reference
    register_optimizer_step_post_hook(after_step)
    total = 100 * (len(subset) // 128)  # le-wm: 100 epochs of the drop_last loader
    args = TrainingArguments(
        output_dir=str(Path(run_dir) / "ours_run"), batch_size=128, num_epochs=100, total_steps=total,
        max_steps=steps, shuffle=False, lr=5e-5, weight_decay=1e-3, warmup_ratio=0.01, warmup_start=0.0,
        min_lr_ratio=0.0, max_grad_norm=1.0, param_dtype="float32", autocast_dtype="bfloat16", num_workers=6,
        log_every=1,
    )  # fmt: skip
    train(args, policy, LeWMProcessor(config), torch.utils.data.Subset(data, order))
    metrics = [json.loads(x) for x in (Path(run_dir) / "ours_run" / "metrics.jsonl").read_text().splitlines()]
    for s, m in zip(rec["steps"], metrics, strict=True):
        s["lr"] = m["lr"]
    torch.save(rec, Path(run_dir) / "ours_train.pt")
    dist.destroy_process_group()


def compare(ref_file: str, ours_file: str) -> None:
    ref, mine = torch.load(ref_file, weights_only=False), torch.load(ours_file, weights_only=False)
    for k, (r, o) in enumerate(zip(ref["steps"], mine["steps"], strict=True)):
        line = {
            "step": k + 1,
            "batch": r["pixels"] == o["pixels"] and r["action"] == o["action"],
            "lr": r["lr"] == o["lr"] or [r["lr"], o["lr"]],
        }
        for key in ("loss", "pred_loss", "sigreg_loss"):
            line[key] = torch.equal(r[key].float(), o[key].float()) or [r[key].item(), o[key].item()]
        for key in ("grads", "after"):
            same = [n for n in r[key] if torch.equal(r[key][n], o[key][n])]
            line[key] = f"{len(same)}/{len(r[key])}"
            diff = [n for n in r[key] if n not in same]
            if diff:
                rel = {
                    n: ((r[key][n].double() - o[key][n].double()).norm() / r[key][n].double().norm()).item()
                    for n in diff
                }
                line[f"{key}_max_rel_l2"] = max(rel.values())
        print(json.dumps(line))


if __name__ == "__main__":
    {"ours": ours, "compare": compare}[sys.argv[1]](*sys.argv[2:])
