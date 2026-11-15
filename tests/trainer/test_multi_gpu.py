"""The trainer CLI under torchrun with 2 ranks (2 micro-batches, 2 dataloader workers): a run, and a resume that
reproduces it exactly. On 2 GPUs (NCCL, bf16 compute, fp32 sharded master weights) and on CPU (gloo)."""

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
    cmd += ["-m", "actionkit.trainer", "tests/trainer/toy_recipe.py", f"output_dir={output_dir}"]
    dtype = "bfloat16" if device == "cuda" else "float32"
    cmd += [f"max_steps={max_steps}", f"param_dtype={dtype}", "micro_batches=2", "num_workers=2", "num_samples=50"]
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
