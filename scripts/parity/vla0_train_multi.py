"""VLA-0 multi-GPU training parity: the reference's setup (`rv_train/train.py`: `QwenActor` on the base Qwen2.5-VL-3B,
DDP with `find_unused_parameters=True`, bf16 gradient all-reduce, AdamW lr 5e-6 x world (or the given lr) / wd 1e-10 on
the bf16 weights, autocast bf16) vs our trainer's `shard` (FSDP2 with `master_weights=False`: AdamW on the bf16 shards,
gradients reduce-scattered in bf16; DecoderLayer / VisionBlock units), `STEPS` steps on `world` ranks, deterministic
algorithms on both sides (as `vla0_train.py`). A rank's batch runs as passes of at most `PASS` samples, losses divided
by the number of passes, gradients accumulated locally and reduced once (our trainer's `micro_batches`; the reference:
DDP's `no_sync` on all passes but the last).

Data: each rank its own batch per step (frames of `physical-intelligence/libero` through the reference's own loader,
LeRobot 0.1.0 + RoboVerse with its augmentation, seeded per frame; the masks from Python `random` seeded per rank),
standing in for the reference's per-rank full-dataset shuffling (unseeded there, so not reproducible as such). The
reference records each rank's model inputs (ids with '?', pixel values, labels) and loss per step; rank 0 also the
all-reduced gradients of step 1 and the weights after every step (sha1) and at the end; every rank also its local
(not reduced) gradients of step 1, from an extra backward under DDP's `no_sync` first (the RNG states restored, so the
real pass draws the same masks; its loss must equal the real one). Ours replays those inputs on the same ranks without
autocast, as our trainer runs, and compares: per-rank losses, step-1 reduced gradients, the weights after every step.
Gate (as pi05_train_multi.py): every rank's step-1 loss bit-equal to the reference's, no gradient missing, and every
element x of OUR step-1 reduced gradients within the bf16 reduction-order bound of the exact mean m = sum_r g_r / world
of the local gradients: |x - m| <= (2^-8 + 2^-20) * sum_r |g_r| (the reference's DDP is reported, not gated); prints
GATE_PASS or GATE_FAIL.
  ref:  cd ~/openram/third_party/vla0 && HF_DATASETS_CACHE=~/openram/cache/hf_datasets HF_HUB_OFFLINE=1 \\
          ~/openram/envs/vla0_ref/bin/torchrun --standalone --nproc-per-node N ~/openram/repo/scripts/parity/vla0_train_multi.py ref OUT
  ours: torchrun --standalone --nproc-per-node N scripts/parity/vla0_train_multi.py ours OUT
(scripts/parity/vla0_train_multi.sh runs both and the comparison.)
"""

import contextlib
import datetime
import hashlib
import os
import random
import sys
from pathlib import Path

import torch
import torch.distributed as dist

BASE = os.path.expanduser("~/openram/models/Qwen/Qwen2.5-VL-3B-Instruct")
CKPT = os.path.expanduser("~/openram/models/ankgoyal/vla0-libero")
STEPS, N_FRAMES, PASS = 10, 273465, 8  # passes of at most PASS samples (the reference's 8 per GPU)
KEYS = ("input_ids", "attention_mask", "pixel_values", "image_grid_thw")


def sha(t: torch.Tensor) -> str:
    return hashlib.sha1(t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def frame(rank: int, step: int, j: int) -> int:
    return (rank * 99991 + step * 1009 + j * 7919) % N_FRAMES


def hparams(world: int) -> tuple[int, float]:
    """Per-rank batch and lr: 4 and the reference's 5e-6 x world by default, or `<global batch> <lr>` after OUT (the
    checkpoint's recipe: 64 4e-5, i.e. 8 GPUs x 8) on any number of ranks dividing that batch."""
    if len(sys.argv) > 3:
        global_batch, lr = int(sys.argv[3]), float(sys.argv[4])
        assert global_batch % world == 0, (global_batch, world)
        return global_batch // world, lr
    return 4, 5e-6 * world


def chunks(batch_size: int) -> int:
    """Passes per step (gradients accumulated locally, reduced once: our trainer's `micro_batches`)."""
    assert batch_size <= PASS or batch_size % PASS == 0, batch_size
    return max(batch_size // PASS, 1)


def setup() -> tuple[int, int, torch.device]:
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.use_deterministic_algorithms(True)
    rank, local = int(os.environ["RANK"]), int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local)
    # rank 0's step-1 gradient checks run alone and take longer than NCCL's default 10 min (the others wait)
    dist.init_process_group("nccl", timeout=datetime.timedelta(hours=2))
    return rank, dist.get_world_size(), torch.device("cuda", local)


def ref(out: str) -> None:
    import pickle

    import roboverse
    from rv_train.train import get_cfg, get_model
    from torch.nn.parallel import DistributedDataParallel as DDP

    rank, world, device = setup()
    cfg = get_cfg(f"{CKPT}/config.yaml", "")
    model = get_model(cfg, calculate_dataset_stats=False)  # the base weights (the checkout's relative `Qwen` link)
    with open(f"{CKPT}/dataset_stats.pkl", "rb") as f:
        model.set_dataset_stats(pickle.load(f))
    model.to(device)
    actor = model
    model = DDP(model, device_ids=[device], find_unused_parameters=True)  # train.py: no gradient checkpointing
    batch_size, lr = hparams(world)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=cfg.TRAIN.l2)
    data = roboverse.get_unified_dataset(**dict(cfg.DATALOADER.ROBOVERSE))
    rec: dict = {}
    actor.model.register_forward_pre_hook(
        lambda m, a, kw: rec.__setitem__("inputs", {k: kw[k].detach().cpu().clone() for k in KEYS}), with_kwargs=True
    )
    actor.loss_fn.register_forward_pre_hook(lambda m, a: rec.__setitem__("labels", a[1].detach().cpu().clone()))
    names = {p: n.removeprefix("model.") for n, p in actor.named_parameters()}
    random.seed(rank)
    model.train()
    micro = chunks(batch_size)
    size = batch_size // micro
    steps = []
    for step in range(STEPS):
        items = []
        for j in range(batch_size):
            torch.manual_seed(frame(rank, step, j))  # the crop / jitter draws of this frame
            items.append(data[frame(rank, step, j)])
        batch = {
            "rgb": torch.stack([torch.as_tensor(x["rgb"]) for x in items]).float().to(device),
            "instr": [x["instr"] for x in items],
            "out_ori_act": torch.stack([torch.as_tensor(x["out_ori_act"]) for x in items]).float().to(device),
        }

        def passes(batch: dict, sync: bool) -> tuple[list[dict], torch.Tensor]:
            """Forward + backward of every pass (loss / micro, as our trainer), DDP's all-reduce on the last one only
            if `sync`; each pass's recorded inputs and loss."""
            recs, losses = [], []
            for m in range(micro):
                part = {k: v[m * size : (m + 1) * size] for k, v in batch.items()}
                with contextlib.nullcontext() if sync and m == micro - 1 else model.no_sync():
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):  # train.py: cfg.EXP.AMP
                        loss = model(**part, get_loss=True)["loss"]
                    (loss / micro).backward()
                recs.append({"inputs": rec["inputs"], "labels": rec["labels"]})
                losses.append(loss.detach().cpu())
            return recs, torch.stack(losses)

        if step == 0:  # local gradients: no_sync passes that leave every RNG as they found it
            states = random.getstate(), torch.get_rng_state(), torch.cuda.get_rng_state(device)
            optimizer.zero_grad()
            _, local_loss = passes(batch, sync=False)
            local = {names[p]: p.grad.detach().cpu() for p in actor.parameters() if p.grad is not None}
            torch.save({"loss": local_loss, "grads": local}, f"{out}/ref_local0_rank{rank}.pt")
            random.setstate(states[0])
            torch.set_rng_state(states[1])
            torch.cuda.set_rng_state(states[2], device)
        optimizer.zero_grad()
        recs, loss = passes(batch, sync=True)
        if step == 0:
            assert torch.equal(loss, local_loss), "the no_sync passes saw other inputs"
        s = {"passes": recs, "loss": loss}
        if rank == 0 and step == 0:
            torch.save({names[p]: p.grad.detach().cpu() for p in actor.parameters()}, f"{out}/ref_grads0.pt")
        optimizer.step()
        if rank == 0:
            s["params"] = {names[p]: sha(p) for p in actor.parameters()}
        steps.append(s)
    torch.save(steps, f"{out}/ref_rank{rank}.pt")
    if rank == 0:
        torch.save({names[p]: p.detach().cpu() for p in actor.parameters()}, f"{out}/ref_final.pt")
    dist.destroy_process_group()


def bound_check(out: str, world: int, ours: dict, ref: dict) -> tuple[int, float, int, float, int]:
    """Elements of our / the reference's step-1 reduced gradients over the bf16 reduction-order bound of the exact mean
    of the ranks' local gradients, the largest |x - m| / bound of each, and the tensors missing on a side."""
    local = [torch.load(f"{out}/ref_local0_rank{r}.pt")["grads"] for r in range(world)]
    names = set(ours) | set(ref) | {n for g in local for n in g}
    missing = sum(not (n in ours and n in ref and all(n in g for g in local)) for n in names)
    counts = {"ours": [0, 0.0], "ref": [0, 0.0]}
    for n in sorted(set(ours) & set(ref) & set.intersection(*(set(g) for g in local))):
        g = torch.stack([x[n].double() for x in local])
        mean, bound = g.sum(0) / world, (2**-8 + 2**-20) * g.abs().sum(0)
        for side, x in (("ours", ours[n]), ("ref", ref[n])):
            err = (x.double() - mean).abs()
            counts[side][0] += int((err > bound).sum())
            ratio = (err / bound.clamp_min(1e-300))[bound > 0]
            counts[side][1] = max(
                counts[side][1],
                ratio.max().item() if ratio.numel() else 0.0,
                float("inf") if bool((err[bound == 0] > 0).any()) else 0.0,
            )
    return counts["ours"][0], counts["ours"][1], counts["ref"][0], counts["ref"][1], missing


def ours(out: str) -> None:
    from typing import cast

    from torch.distributed.fsdp import FSDPModule
    from torch.distributed.tensor import DTensor

    from openram.models.vla0.convert_vla0_checkpoint import load_policy
    from openram.trainer.trainer import shard

    rank, world, device = setup()
    policy = load_policy(BASE)
    params = shard(policy, torch.bfloat16, device, reduce_dtype=torch.bfloat16, cast_forward_inputs=False,
                   master_weights=False)  # fmt: skip
    _, lr = hparams(world)  # the batch comes from the reference's recorded passes
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=1e-10)
    names = {p: n for n, p in policy.named_parameters()}
    ref_steps = torch.load(f"{out}/ref_rank{rank}.pt", weights_only=False)

    def full(t):
        return t.full_tensor() if isinstance(t, DTensor) else t

    policy.train()
    report = []
    losses_equal = True
    for step, r in enumerate(ref_steps):
        optimizer.zero_grad()
        losses = []
        for m, rp in enumerate(r["passes"]):  # as our trainer's micro-batches: one reduce-scatter per step
            last = m == len(r["passes"]) - 1
            cast(FSDPModule, policy).set_requires_gradient_sync(last)
            cast(FSDPModule, policy).set_reshard_after_backward(last, recurse=False)
            inputs = {k: rp["inputs"][k].to(device) for k in KEYS}
            n = rp["inputs"]["input_ids"].shape[0]
            labels = torch.cat([torch.full_like(rp["labels"].view(n, -1)[:, :1], -100), rp["labels"].view(n, -1)], 1)
            pass_loss = policy(**inputs, labels=labels.to(device)).loss  # no autocast, as our trainer
            (pass_loss / len(r["passes"])).backward()
            losses.append(pass_loss.detach().cpu())
        loss = torch.stack(losses)
        line = f"step {step} rank {rank}: losses ref {r['loss'].tolist()} ours {loss.tolist()} " + (
            "identical" if torch.equal(r["loss"], loss) else "DIFFERENT")  # fmt: skip
        if step == 0:
            losses_equal = torch.equal(r["loss"], loss)
        grads = {names[p]: full(p.grad).cpu() for p in params} if step == 0 else None  # collective: every rank
        optimizer.step()
        weights = {names[p]: sha(full(p)) for p in params}
        if rank == 0:
            if grads is not None:
                ref_grads = torch.load(f"{out}/ref_grads0.pt")
                same = sum(torch.equal(grads[n], ref_grads[n]) for n in ref_grads)
                rel = sorted(((grads[n].float() - ref_grads[n].float()).norm()
                              / ref_grads[n].float().norm().clamp_min(1e-30)).item() for n in ref_grads)  # fmt: skip
                frac = sum((grads[n] != ref_grads[n]).sum().item() for n in ref_grads) / sum(
                    g.numel() for g in ref_grads.values())  # fmt: skip
                line += (f"; reduced grads identical {same}/{len(ref_grads)}, values differing {frac:.2%}, rel L2 "
                         f"median {rel[len(rel) // 2]:.2e} max {rel[-1]:.2e}")  # fmt: skip
                gate = bound_check(out, world, grads, ref_grads)
            line += f"; weights identical {sum(weights[n] == h for n, h in r['params'].items())}/{len(weights)}"
        report.append(line)
    final = {names[p]: full(p).detach().cpu() for p in params}
    if rank == 0:
        ref_final = torch.load(f"{out}/ref_final.pt")
        rel = sorted(((final[n].float() - ref_final[n].float()).norm() / ref_final[n].float().norm()).item()
                     for n in ref_final)  # fmt: skip
        init = load_policy(BASE).state_dict()
        moved = sorted(((ref_final[n].float() - init[n].float()).norm() / init[n].float().norm().clamp_min(1e-30)).item()
                       for n in ref_final)  # fmt: skip
        report.append(f"final weights: ours vs ref rel L2 median {rel[len(rel) // 2]:.2e} max {rel[-1]:.2e}; "
                      f"ref moved from init rel L2 median {moved[len(moved) // 2]:.2e}")  # fmt: skip
    all_equal = torch.tensor(int(losses_equal), device=device)
    dist.all_reduce(all_equal, op=dist.ReduceOp.MIN)
    if rank == 0:
        ours_over, ours_max, ref_over, ref_max, missing = gate
        ok = bool(all_equal.item()) and ours_over == 0 and missing == 0
        report.append(f"{'GATE_PASS' if ok else 'GATE_FAIL'}: step-1 losses bit-equal on all ranks {bool(all_equal.item())}; "
                      f"elements over the reduction bound: ours {ours_over} (max |x - m| / bound {ours_max:.3f}), "
                      f"ref (not gated) {ref_over} ({ref_max:.3f}); tensors missing on a side {missing}")  # fmt: skip
    for line in report:
        print(line, flush=True)
    Path(f"{out}/ours_rank{rank}.txt").write_text("\n".join(report) + "\n")
    dist.destroy_process_group()


if __name__ == "__main__":
    {"ref": ref, "ours": ours}[sys.argv[1]](sys.argv[2])
