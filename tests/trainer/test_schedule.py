"""`lr_multiplier` equals FastWAM's scheduler: SequentialLR(LinearLR warmup, CosineAnnealingLR to 1% of the peak)."""

from __future__ import annotations

import pytest
import torch
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR

from actionkit.trainer.trainer import lr_multiplier


# Copied from FastWAM src/fastwam/trainer.py `Wan22Trainer._build_scheduler` (MIT), cosine branch.
def _reference_scheduler(optimizer, learning_rate: float, total_train_steps: int, warmup_steps: int):
    warmup_steps = min(max(int(warmup_steps), 0), total_train_steps - 1)
    remaining_steps = max(total_train_steps - warmup_steps, 1)
    main = CosineAnnealingLR(optimizer, T_max=remaining_steps, eta_min=learning_rate * 0.01)
    if warmup_steps <= 0:
        return main
    warmup = LinearLR(optimizer, start_factor=1.0 / warmup_steps, end_factor=1.0, total_iters=warmup_steps)
    return SequentialLR(optimizer, schedulers=[warmup, main], milestones=[warmup_steps])


@pytest.mark.parametrize("total", [1, 7, 100, 2137])
@pytest.mark.filterwarnings("ignore::UserWarning")  # SequentialLR passes an epoch to step() (deprecated)
def test_matches_reference_scheduler(total):
    lr = 1e-4
    warmup = min(int(total * 0.05), total - 1)
    optimizer = torch.optim.AdamW([torch.nn.Parameter(torch.zeros(1))], lr=lr)
    scheduler = _reference_scheduler(optimizer, lr, total, int(total * 0.05))
    for step in range(total):  # the lr of the step-th update; the reference steps its scheduler after each update
        expected = optimizer.param_groups[0]["lr"]
        assert lr * lr_multiplier(step, warmup=warmup, total=total, min_ratio=0.01) == pytest.approx(
            expected, rel=1e-9
        )
        optimizer.step()
        scheduler.step()
