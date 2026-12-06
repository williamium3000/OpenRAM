"""TEFusedAdam (TE 2.2's FusedAdam arithmetic, JIT-compiled): an AdamW update, close to torch's (bit-exactness against
TE itself: scripts/parity/cosmos_policy_train_multi.py). Needs CUDA and nvcc."""

import shutil

import pytest
import torch

from openram.trainer.te_adam import TEFusedAdam

pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or shutil.which("nvcc") is None, reason="CUDA + nvcc")


def test_close_to_torch_adamw():
    torch.manual_seed(0)
    w = torch.randn(10_000, device="cuda")
    a, b = torch.nn.Parameter(w.clone()), torch.nn.Parameter(w.clone())
    ours = TEFusedAdam([a], lr=1e-3, betas=(0.9, 0.99), weight_decay=0.1)
    ref = torch.optim.AdamW([b], lr=1e-3, betas=(0.9, 0.99), weight_decay=0.1)
    for _ in range(3):
        g = torch.randn_like(w).bfloat16().float()
        a.grad, b.grad = g.clone(), g.clone()
        ours.step()
        ref.step()
    torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-6)
