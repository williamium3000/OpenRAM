"""VLA-0 training-step parity on one GPU: the reference (`QwenActor.forward(get_loss=True)` from the base
Qwen2.5-VL-3B-Instruct, the released config) vs our `VLA0Policy` / `VLA0Processor`, for 3 AdamW steps on bf16 weights
(lr 4e-5 = 5e-6 x 8 GPUs, weight decay 1e-10, no clipping, autocast bf16: the checkpoint's recipe).

Batch: the first BATCH frames of `vla0_data.py` (the reference's augmented uint8 crops, instructions, action targets), the same
batch every step, the masking drawn from Python's `random` seeded 0 (fresh masks each step). The reference side
records its model inputs (input ids with '?', pixel_values, grid), labels, loss, every gradient (sha1) and every
parameter after each step (sha1); ours feeds the same inputs, and separately rebuilds them with our processor from the
same images and the same `random` state. All comparisons exact.
  ref:     cd ~/openram/third_party/vla0 && CUDA_VISIBLE_DEVICES=1 ~/openram/envs/vla0_ref/bin/python \\
             ~/openram/repo/scripts/parity/vla0_train.py ref <data ref.pt> <out ref_train.pt>
  ours:    CUDA_VISIBLE_DEVICES=1 python scripts/parity/vla0_train.py ours <data ref.pt> <ref_train.pt> <out ours_train.pt>
  compare: python scripts/parity/vla0_train.py compare <ref_train.pt> <ours_train.pt>
  time:    CUDA_VISIBLE_DEVICES=1 python scripts/parity/vla0_train.py time <data ref.pt> [batch] [steps]
With DETERMINISTIC=1 (and CUBLAS_WORKSPACE_CONFIG=:4096:8) both sides run torch's deterministic algorithms: by default
the backward is not reproducible run to run (atomics in SDPA's memory-efficient backward).
"""

import hashlib
import os
import random
import sys

import torch

BASE = os.path.expanduser("~/openram/models/Qwen/Qwen2.5-VL-3B-Instruct")
STATS = os.path.expanduser("~/openram/models/ankgoyal/vla0-libero/dataset_stats.pkl")
STEPS, BATCH, LR, WD = 3, 4, 4e-5, 1e-10  # batch 4: peak memory under ~68 GB on a shared GPU


def sha(t: torch.Tensor) -> str:
    return hashlib.sha1(t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def batch_frames(data: dict) -> list[dict]:
    return [data[i] for i in sorted(data)[:BATCH]]


def ref(data_file: str, out: str) -> None:
    import pickle

    from rv_train.train import get_cfg, get_model

    cfg = get_cfg(os.path.expanduser("~/openram/models/ankgoyal/vla0-libero/config.yaml"), "")
    model = get_model(cfg, calculate_dataset_stats=False)  # QwenActor on the base weights (relative `Qwen` link)
    with open(STATS, "rb") as f:
        model.set_dataset_stats(pickle.load(f))
    model.to(0)
    model.train()
    frames = batch_frames(torch.load(data_file))
    batch = {
        "rgb": torch.cat([f["aug"] for f in frames]).float()[:, None].cuda(),  # [B, 1, 2, 224, 224, 3]
        "instr": [f["instr"] for f in frames],
        "out_ori_act": torch.stack([f["actions"] for f in frames]).float().cuda(),
    }
    rec: dict = {}
    model.model.register_forward_pre_hook(
        lambda m, a, kw: rec.__setitem__("inputs", {k: v.detach().cpu().clone() for k, v in kw.items()}),
        with_kwargs=True,
    )
    model.loss_fn.register_forward_pre_hook(lambda m, a: rec.__setitem__("labels", a[1].detach().cpu().clone()))
    names = {p: n.removeprefix("model.") for n, p in model.named_parameters()}
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    random.seed(0)
    steps = []
    for _ in range(STEPS):
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            loss = model(**batch, get_loss=True)["loss"]
        optimizer.zero_grad()
        loss.backward()
        grads = {names[p]: sha(p.grad) for p in model.parameters()}
        optimizer.step()
        steps.append({"inputs": rec["inputs"], "labels": rec["labels"], "loss": loss.detach().cpu(), "grads": grads,
                      "params": {names[p]: sha(p) for p in model.parameters()}})  # fmt: skip
    torch.save(steps, out)


def ours(data_file: str, ref_file: str, out: str) -> None:
    import dataclasses

    from openram.models.vla0.convert_vla0_checkpoint import load_policy, load_processor

    policy = load_policy(BASE).to("cuda").train()
    config = dataclasses.replace(policy.config, frame_size=224, brightness=0.0, contrast=0.0, saturation=0.0, hue=0.0)
    processor = load_processor(BASE, config)  # the crops are the reference's: no crop / jitter here
    frames = batch_frames(torch.load(data_file))
    samples = [
        {"observation.images.image": f["aug"][:, 0], "observation.images.wrist_image": f["aug"][:, 1],
         "task": f["instr"], "action": f["actions"].float(), "action.is_pad": torch.zeros(len(f["actions"]), dtype=torch.bool)}
        for f in frames
    ]  # fmt: skip
    ref_steps = torch.load(ref_file)
    names = {p: n for n, p in policy.named_parameters()}
    optimizer = torch.optim.AdamW(policy.parameters(), lr=LR, weight_decay=WD)
    random.seed(0)
    steps = []
    for r in ref_steps:
        built = processor(samples, mode="train")  # draws the same masks from `random` as the reference
        inputs = {k: r["inputs"][k].cuda() for k in ("input_ids", "attention_mask", "pixel_values", "image_grid_thw")}
        labels = torch.cat([torch.full_like(r["labels"].view(BATCH, -1)[:, :1], -100), r["labels"].view(BATCH, -1)], 1)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            loss = policy(**inputs, labels=labels.cuda()).loss
        optimizer.zero_grad()
        loss.backward()
        grads = {names[p]: sha(p.grad) for p in policy.parameters()}
        optimizer.step()
        steps.append({"built_input_ids": torch.equal(built["input_ids"], r["inputs"]["input_ids"]),
                      "built_labels": torch.equal(built["labels"][:, 1:].reshape(-1), r["labels"]),
                      "built_pixel_values": torch.equal(built["pixel_values"], r["inputs"]["pixel_values"]),
                      "loss": loss.detach().cpu(), "grads": grads,
                      "params": {names[p]: sha(p) for p in policy.parameters()}})  # fmt: skip
    torch.save(steps, out)


def step_time(data_file: str, batch: str = "8", steps: str = "12") -> None:
    """Our forward + backward + AdamW step on one GPU at `batch` samples (default mode): seconds per step (after 2
    warm-up steps) and peak memory."""
    import time

    from openram.models.vla0.convert_vla0_checkpoint import load_policy, load_processor

    policy = load_policy(BASE).to("cuda").train()
    processor = load_processor(BASE)
    frames = [f for _, f in sorted(torch.load(data_file).items())][: int(batch)]
    samples = [
        {"observation.images.image": f["raw"][:, 0].to(torch.uint8), "observation.images.wrist_image":
         f["raw"][:, 1].to(torch.uint8), "task": f["instr"], "action": f["actions"].float(),
         "action.is_pad": torch.zeros(len(f["actions"]), dtype=torch.bool)}
        for f in frames
    ]  # fmt: skip
    optimizer = torch.optim.AdamW(policy.parameters(), lr=LR, weight_decay=WD)
    times = []
    for _ in range(int(steps)):
        inputs = {k: v.cuda() for k, v in processor(samples, mode="train").items()}
        torch.cuda.synchronize()
        t = time.time()
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            loss = policy(**inputs).loss
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        torch.cuda.synchronize()
        times.append(time.time() - t)
    tokens = int(inputs["attention_mask"].sum())
    print(
        f"batch {batch}: {sum(times[2:]) / len(times[2:]):.3f} s/step, {tokens} tokens in the last batch, "
        f"peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB allocated"
    )


def compare(ref_file: str, ours_file: str) -> None:
    r, o = torch.load(ref_file), torch.load(ours_file)
    for i, (a, b) in enumerate(zip(r, o, strict=True)):
        g = sum(a["grads"][k] == b["grads"].get(k) for k in a["grads"])
        p = sum(a["params"][k] == b["params"].get(k) for k in a["params"])
        built = " ".join(f"{k.removeprefix('built_')} {b[k]}" for k in b if k.startswith("built_"))
        print(f"step {i}: processor [{built}]; loss {a['loss'].item()!r} vs {b['loss'].item()!r} "
              f"{'identical' if torch.equal(a['loss'], b['loss']) else 'DIFFERENT'}; grads identical {g}/{len(a['grads'])}; "
              f"params after the step identical {p}/{len(a['params'])}")  # fmt: skip


if __name__ == "__main__":
    if os.environ.get("DETERMINISTIC") == "1":  # deterministic kernels (+ CUBLAS_WORKSPACE_CONFIG=:4096:8)
        torch.use_deterministic_algorithms(True)
    {"ref": ref, "ours": ours, "compare": compare, "time": step_time}[sys.argv[1]](*sys.argv[2:])
