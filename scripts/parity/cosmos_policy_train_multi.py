"""Cosmos Policy training steps, optimizer included, through our trainer (docs/models/cosmos_policy.md): the reference's
step as its trainer runs it (`training_step`, backward, `GradClip`: `nan_to_num` + `clip_grad_norm_` at 1.0 on the
bf16 gradients, its TE 2.2 `FusedAdam` with `master_weights` / `capturable`, lr 1e-4 (the schedule's peak, constant
here), wd 0.1, betas 0.9 / 0.99) vs `openram.trainer.train` with `te_adam` (TE's update re-compiled, bit-exact) and
`torch_clipping` in bf16 (`clip_dtype`) on
`CosmosPolicy`, STEPS steps from the released checkpoint, deterministic kernels on both sides (as
scripts/parity/cosmos_policy_train.py: deterministic cuDNN, SDPA's math backend in the DiT, deterministic algorithms).

  data (envs/cosmos_ref, cwd = the reference repo): batch k = 3 reference dataset samples (a demo, a successful and a
       failed rollout sample: indices 5 + k, n_demo + 7 + k, n_demo + n_success + 11 + k), floats in bf16.
  ref  (envs/cosmos_ref, cwd = the reference repo, torchrun N): rank r's step s = batch s * N + r. N > 1: the
       reference's FSDP (`net.fully_shard` on the data-parallel mesh, as its model does with `fsdp_shard_size` = N).
  ours (envs/cosmos_parity, torchrun N): the same batches through `CosmosPolicyProcessor(mode="train")`.
  compare <ref_dir> <ours_dir>
RNG: torch, NumPy and Python seeded with SEED + 1000 * rank + s before each step's forward. Recorded per rank and
step: the loss; per step: the gradient norm, a hash per (reduced) bf16 gradient before clipping and per float32
master weight after the update.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cosmos_policy_infer as infer  # pyright: ignore[reportMissingImports]

STEPS, SEED, LR, BETAS, WD, CLIP = 3, 1, 1e-4, (0.9, 0.99), 0.1, 1.0


def sha(t: torch.Tensor) -> str:
    return hashlib.sha1(t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def rank_world() -> tuple[int, int]:
    return int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))


def seed_all(step: int) -> None:
    s = SEED + 1000 * rank_world()[0] + step
    torch.manual_seed(s)
    np.random.seed(s)
    random.seed(s)


def deterministic() -> None:
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = True  # (the model loader sets TF32)
    torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic = False, True
    torch.use_deterministic_algorithms(True, warn_only=True)


def reference_model():
    os.environ["BASE_DATASETS_DIR"] = str(infer.OPENRAM / "data")
    os.environ["DEBUGGING"] = "True"  # the dataset loads only its first demo file (all rollouts stay lazy)
    infer.patch_hf()
    sys.path.insert(0, os.getcwd())
    from cosmos_policy._src.predict2.utils.model_loader import load_model_from_checkpoint

    return load_model_from_checkpoint("cosmos_predict2_2b_480p_libero", str(infer.CKPT),
                                      "cosmos_policy/config/config.py", load_ema_to_reg=False)  # fmt: skip


def data(out: str, n: int) -> None:
    from cosmos_policy._src.imaginaire.lazy_config import instantiate
    from torch.utils.data import default_collate

    _, config = reference_model()
    dataset = instantiate(config.dataloader_train.dataset)
    n_demo, n_success = dataset.adjusted_demo_count, dataset.adjusted_success_rollout_count
    torch.manual_seed(0)
    random.seed(0)
    batches = []
    for k in range(n):
        batch = default_collate([dataset[i] for i in (5 + k, n_demo + 7 + k, n_demo + n_success + 11 + k)])
        batches.append({k_: v.to(torch.bfloat16) if torch.is_tensor(v) and v.is_floating_point() else v
                        for k_, v in batch.items()})  # fmt: skip
    torch.save(batches, out)


def ref(batches_file: str, out_dir: str) -> None:
    import torch.distributed as dist
    from cosmos_policy._src.imaginaire.utils import misc
    from cosmos_policy._src.imaginaire.utils.fused_adam import FusedAdam

    rank, world = rank_world()
    torch.cuda.set_device(rank)
    if world > 1:
        dist.init_process_group("nccl")
    model, _ = reference_model()
    model.train()
    deterministic()  # (after the loader, which sets its own cuDNN flags)
    if world > 1:  # the reference model's FSDP (`fsdp_shard_size` = N): its units, then the whole DiT
        from torch.distributed.device_mesh import init_device_mesh
        from torch.distributed.fsdp import fully_shard

        mesh = init_device_mesh("cuda", (world,))
        model.net.fully_shard(mesh=mesh)
        fully_shard(model.net, mesh=mesh, reshard_after_forward=True)
    import cosmos_policy._src.predict2.networks.attention as attention_module

    attention_module.sdpa_kernel = lambda backends, **kw: sdpa_kernel(SDPBackend.MATH)
    names = {p: n.replace("_checkpoint_wrapped_module.", "") for n, p in model.net.named_parameters()}
    params = [p for p in model.net.parameters() if p.requires_grad]
    opt = FusedAdam(params, lr=LR, betas=BETAS, eps=1e-8, weight_decay=WD, capturable=True, master_weights=True)
    full = lambda t: t.full_tensor() if hasattr(t, "full_tensor") else t  # noqa: E731
    batches = torch.load(batches_file, weights_only=False)
    steps = []
    for s in range(STEPS):
        batch = misc.to(batches[s * world + rank], device="cuda")
        seed_all(s)
        _, loss = model.training_step(batch, s)
        loss.backward()
        grads = {names[p]: sha(full(p.grad)) for p in params if p.grad is not None}
        grad_list = [p.grad for p in model.parameters() if p.grad is not None]  # GradClip: nan_to_num, then clip
        for g in grad_list:
            torch.nan_to_num(g, nan=0.0, posinf=0.0, neginf=0.0, out=g)
        norm = model.clip_grad_norm_(CLIP)
        opt.step()
        opt.zero_grad(set_to_none=True)
        masters = {names[p]: sha(full(m)) for p, m in zip(params, opt.param_groups_master[0]["params"], strict=True)}
        steps.append({"loss": loss.item(), "grad_norm": float(full(norm)), "grads": grads, "masters": masters})
        print(f"rank {rank} step {s}: loss {steps[-1]['loss']!r} grad norm {steps[-1]['grad_norm']!r}", flush=True)
    torch.save(steps, Path(out_dir) / f"ref_rank{rank}.pt")
    if dist.is_initialized():
        dist.destroy_process_group()


def ours(batches_file: str, out_dir: str, ckpt: str) -> None:
    import torch.distributed as dist

    import openram.trainer.trainer as trainer_module
    from openram.models.cosmos_policy import CosmosPolicy, CosmosPolicyProcessor
    from openram.trainer import TrainingArguments, train
    from openram.trainer.te_adam import TEFusedAdam

    rank, world = rank_world()
    deterministic()
    policy = CosmosPolicy.from_pretrained(ckpt, dtype=torch.bfloat16)
    if world == 1:  # the reference's one-GPU run has no FSDP units
        policy._fsdp_modules = ()
    processor = CosmosPolicyProcessor.from_pretrained(ckpt)

    def with_sdpa(forward):  # the DiT's attention only, as the reference's patch (its VAE keeps its SDPA)
        def wrapped(*a, **kw):  # per block: the activation checkpointing's recomputation runs it again
            with sdpa_kernel(SDPBackend.MATH):
                return forward(*a, **kw)

        return wrapped

    for block in policy.net.blocks:
        block.forward = with_sdpa(block.forward)
    keys = {"video": "video", "text_embeddings": "t5_text_embeddings", "actions": "actions", "proprio": "proprio",
            "future_proprio": "future_proprio", "value": "value_function_return", "world_model":
            "world_model_sample_mask", "value_sample": "value_function_sample_mask"}  # fmt: skip
    dataset = [{k: b[r][i] for k, r in keys.items()} for b in torch.load(batches_file, weights_only=False)
               for i in range(len(b["video"]))]  # fmt: skip
    rec: dict = {"steps": []}
    clip = trainer_module.clip_grad_norm_torch

    def recording_clip(params, max_norm, dtype):  # the reduced gradients before clipping
        names = {p: n.removeprefix("net.") for n, p in policy.named_parameters()}
        rec["steps"][-1]["grads"] = {
            names[p]: sha(p.grad.full_tensor().bfloat16()) for p in params if p.grad is not None
        }
        norm = clip(params, max_norm, dtype)
        rec["steps"][-1]["grad_norm"] = float(norm.full_tensor() if hasattr(norm, "full_tensor") else norm)
        return norm

    trainer_module.clip_grad_norm_torch = recording_clip
    adam_step = TEFusedAdam.step

    def recording_step(self, *a, **k):
        out = adam_step(self, *a, **k)
        names = {p: n.removeprefix("net.") for n, p in policy.named_parameters()}
        rec["steps"][-1]["masters"] = {names[p]: sha(p.full_tensor()) for g in self.param_groups for p in g["params"]}
        return out

    TEFusedAdam.step = recording_step

    def pre_forward(module, a, kw):
        seed_all(len(rec["steps"]))
        rec["steps"].append({})

    policy.register_forward_pre_hook(pre_forward, with_kwargs=True)
    policy.register_forward_hook(lambda m, a, kw, o: rec["steps"][-1].update(loss=o.loss.item()), with_kwargs=True)
    # (cast_forward_inputs: the reference has no mixed-precision policy, its units' float inputs stay as they are)
    args = TrainingArguments(
        output_dir=out_dir, batch_size=3, num_epochs=1, total_steps=STEPS, max_steps=STEPS, lr=LR, betas=BETAS,
        weight_decay=WD, te_adam=True, min_lr_ratio=1.0, max_grad_norm=CLIP, torch_clipping=True, clip_dtype="bfloat16",
        cast_forward_inputs=False, shuffle=False, seed=42, seed_per_rank=False, log_every=1,
    )  # fmt: skip
    dist.init_process_group("nccl")
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    train(args, policy, processor, dataset)
    torch.save(rec["steps"], Path(out_dir) / f"ours_rank{rank}.pt")
    dist.destroy_process_group()


def compare(ref_dir: str, ours_dir: str) -> None:
    ok, ranks = True, len(list(Path(ref_dir).glob("ref_rank*.pt")))
    for rank in range(ranks):
        r = torch.load(Path(ref_dir) / f"ref_rank{rank}.pt", weights_only=False)
        o = torch.load(Path(ours_dir) / f"ours_rank{rank}.pt", weights_only=False)
        ok &= len(r) == len(o) == STEPS
        print(f"rank {rank}:")
        for s, (a, b) in enumerate(zip(r, o, strict=False)):
            g = sum(b["grads"].get(k) == v for k, v in a["grads"].items())
            w = sum(b["masters"].get(k) == v for k, v in a["masters"].items())
            step_ok = a["loss"] == b["loss"] and a["grad_norm"] == b["grad_norm"]
            step_ok &= g == len(a["grads"]) == len(b["grads"]) and w == len(a["masters"]) == len(b["masters"])
            ok &= step_ok
            print(f"  step {s}: loss {a['loss']!r} vs {b['loss']!r}; grad norm {a['grad_norm']!r} vs {b['grad_norm']!r}; "
                  f"reduced gradients identical {g} / {len(a['grads'])}; float32 masters after the update identical "
                  f"{w} / {len(a['masters'])}")  # fmt: skip
    print("TRAIN_PARITY_PASS" if ok and ranks else "TRAIN_PARITY_FAIL")
    sys.exit(0 if ok and ranks else 1)


if __name__ == "__main__":
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["data", "ref", "ours", "compare"])
    ap.add_argument("paths", nargs="+")
    a = ap.parse_args()
    {"data": lambda p: data(p[0], int(p[1])), "ref": lambda p: ref(*p), "ours": lambda p: ours(*p),
     "compare": lambda p: compare(*p)}[a.mode](a.paths)  # fmt: skip
