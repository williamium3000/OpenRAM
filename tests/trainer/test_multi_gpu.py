"""The trainer CLI under torchrun with 2 ranks (2 micro-batches, 2 dataloader workers): a run, and a resume that
reproduces it exactly. On 2 GPUs (NCCL, bf16 compute, fp32 sharded master weights, a float32-kept layer replicated,
EMA) and on CPU (gloo)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file


def _run(output_dir, max_steps: int, device: str, *extra: str) -> None:
    cmd = [sys.executable, "-m", "torch.distributed.run", "--nproc-per-node", "2", "--master-port", "29531"]
    cmd += ["-m", "openram.trainer", "tests/trainer/toy_recipe.py", f"output_dir={output_dir}"]
    dtype = "bfloat16" if device == "cuda" else "float32"
    cmd += [f"max_steps={max_steps}", f"param_dtype={dtype}", "micro_batches=2", "num_workers=2", "num_samples=50"]
    cmd += ["fp32_layer=True", "ema_decay=0.9"] if device == "cuda" else []
    env = os.environ | ({} if device == "cuda" else {"CUDA_VISIBLE_DEVICES": ""})
    subprocess.run([*cmd, *extra], check=True, cwd=Path(__file__).parents[2], env=env)


def _metrics(run) -> list[list]:
    lines = (run / "metrics.jsonl").read_text().splitlines()
    return [[m[k] for k in ("step", "loss", "grad_norm", "lr")] for m in map(json.loads, lines)]


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=[
                pytest.mark.multi_gpu,
                pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs 2 CUDA devices"),
            ],
        ),
    ],
)
def test_two_rank_run_and_resume(tmp_path, device):
    a, b = tmp_path / "a", tmp_path / "b"
    _run(a, 12, device, "save_every=5")
    _run(b, 5, device)
    _run(b, 12, device)
    assert json.loads((a / "status.json").read_text())["state"] == "done"
    assert _metrics(b) == _metrics(a)
    assert [m[0] for m in _metrics(a)] == list(range(1, 13))
    assert all(m[2] > 0 for m in _metrics(a))  # gradients reach the shards
    wa, wb = (load_file(r / "policy" / "step_000012" / "model.safetensors") for r in (a, b))
    assert all(torch.equal(wa[k], wb[k]) for k in wa)
    if device == "cuda":  # the replicated float32 layer is exported in float32, as the policy computes it
        assert wa["denoiser.0.weight"].dtype == torch.float32


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=[
                pytest.mark.multi_gpu,
                pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs 2 CUDA devices"),
            ],
        ),
    ],
)
def test_two_rank_lora_in_units_run_and_resume(tmp_path, device):
    """LoRA inside FSDP units: a unit mixing frozen weights (bf16 on CUDA), adapters and a `train_modules` layer
    (float32 masters), and an all-frozen unit; exported merged. (Not with `fp32_layer`: that policy calls the
    denoiser's layers one by one, which a denoiser unit's hooks would miss.)"""
    extra = ("units=True", "fp32_layer=False", "lora={'r':2,'alpha':4,'targets':'denoiser.2'}",
             "train_modules=('denoiser.4',)")  # fmt: skip
    a, b = tmp_path / "a", tmp_path / "b"
    _run(a, 8, device, "save_every=4", *extra)
    _run(b, 4, device, *extra)
    _run(b, 8, device, *extra)
    assert _metrics(b) == _metrics(a)
    wa, wb = (load_file(r / "policy" / "step_000008" / "model.safetensors") for r in (a, b))
    assert not any("lora" in k for k in wa) and all(torch.equal(wa[k], wb[k]) for k in wa)


class _Wide(torch.nn.Module):
    """A Linear 512 -> 1024 -> 7 policy stand-in: 532487 parameters, one FSDP group."""

    _fsdp_modules = ()

    def __init__(self):
        super().__init__()
        self.net = torch.nn.Sequential(torch.nn.Linear(512, 1024), torch.nn.Linear(1024, 7))

    def to_dtype(self, dtype):
        return self.to(dtype)

    def forward(self, x):
        return self.net(x).abs().mean()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_one_gpu_gradients_are_complete(tmp_path):
    """On one NCCL rank, NCCL's AVG reduce-scatter leaves the last 7 of 532487 gradient elements (the last bias)
    unwritten; the trainer's `shard` must not lose them (it reduces with SUM there)."""
    import copy

    import torch.distributed as dist
    from torch.distributed.tensor import DTensor

    from openram.trainer.trainer import shard

    dist.init_process_group("nccl", init_method=f"file://{tmp_path / 'store'}", rank=0, world_size=1)
    try:
        policy = _Wide()
        plain = copy.deepcopy(policy).cuda()
        x = torch.randn(32, 512, device="cuda")
        shard(policy, torch.float32, torch.device("cuda"))  # pyright: ignore[reportArgumentType]
        policy(x).backward()
        plain(x).backward()
        for p, q in zip(policy.parameters(), plain.parameters(), strict=True):
            assert isinstance(p.grad, DTensor) and q.grad is not None and torch.equal(p.grad.to_local(), q.grad)
    finally:
        dist.destroy_process_group()
