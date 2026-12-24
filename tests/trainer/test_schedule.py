"""`lr_multiplier` equals FastWAM's scheduler: SequentialLR(LinearLR warmup, CosineAnnealingLR to 1% of the peak); with
`from_zero`, transformers' cosine schedule with warmup (ReconVLA)."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR

from openram.trainer.trainer import lambda_linear_multiplier, lr_multiplier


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


# Copied from transformers 4.43.1 src/transformers/optimization.py `_get_cosine_schedule_with_warmup_lr_lambda`
# (Apache-2.0), with TrainingArguments.get_warmup_steps.
def _hf_lambda(current_step: int, *, num_warmup_steps: int, num_training_steps: int, num_cycles: float = 0.5):
    if current_step < num_warmup_steps:
        return float(current_step) / float(max(1, num_warmup_steps))
    progress = float(current_step - num_warmup_steps) / float(max(1, num_training_steps - num_warmup_steps))
    return max(0.0, 0.5 * (1.0 + math.cos(math.pi * float(num_cycles) * 2.0 * progress)))


@pytest.mark.parametrize("total", [1, 7, 100, 5554])
def test_hf_warmup_matches_transformers(total):
    warmup = math.ceil(total * 0.03)
    for step in range(total):
        expected = _hf_lambda(step, num_warmup_steps=warmup, num_training_steps=total)
        assert lr_multiplier(step, warmup=warmup, total=total, min_ratio=0.0, from_zero=True) == expected


def test_warmup_start_matches_optax_warmup_cosine_decay():
    """openpi's `CosineDecaySchedule` = optax.warmup_cosine_decay_schedule(init_value=peak / (warmup + 1), peak,
    warmup, decay_steps, end_value): linear from init to peak, then cosine to end (pi05_libero: end = peak)."""
    peak, warmup, decay_steps, end = 5e-5, 10, 50, 1e-5
    init = peak / (warmup + 1)
    for step in range(decay_steps):
        if step < warmup:
            expected = init + (peak - init) * step / warmup
        else:
            expected = end + (peak - end) * 0.5 * (1 + math.cos(math.pi * (step - warmup) / (decay_steps - warmup)))
        got = peak * lr_multiplier(
            step, warmup=warmup, total=decay_steps, min_ratio=end / peak, start=1 / (warmup + 1)
        )
        assert got == pytest.approx(expected, rel=1e-12)


# Copied from cosmos-policy @18a2acc (Apache-2.0) cosmos_policy/_src/imaginaire/functional/lr_scheduler.py
# (LambdaWarmUpCosineScheduler2.__init__ / find_in_interval, LambdaLinearScheduler.schedule), logging dropped.
class _LambdaLinearScheduler:
    def __init__(self, warm_up_steps, f_min, f_max, f_start, cycle_lengths):
        self.lr_warm_up_steps, self.f_start, self.f_min, self.f_max = warm_up_steps, f_start, f_min, f_max
        self.cycle_lengths = cycle_lengths
        self.cum_cycles = np.cumsum([0] + list(self.cycle_lengths))  # noqa: RUF005

    def find_in_interval(self, n):
        interval = 0
        for cl in self.cum_cycles[1:]:
            if n <= cl:
                return interval
            interval += 1  # noqa: SIM113

    def schedule(self, n):
        cycle = self.find_in_interval(n)
        n = n - self.cum_cycles[cycle]
        if n < self.lr_warm_up_steps[cycle]:
            return (self.f_max[cycle] - self.f_start[cycle]) / self.lr_warm_up_steps[cycle] * n + self.f_start[cycle]
        return self.f_min[cycle] + (self.f_max[cycle] - self.f_min[cycle]) * (self.cycle_lengths[cycle] - n) / (
            self.cycle_lengths[cycle] - self.lr_warm_up_steps[cycle]
        )


def test_lambda_linear_matches_imaginaire():
    """Cosmos Policy's LIBERO schedule (`cosmos_predict2_2b_480p_libero`), through torch's LambdaLR as its trainer
    runs it (stepped after each update): every update's lr identical."""
    cfg = dict(warm_up_steps=[1000, 0], cycle_lengths=[30000, 100000000000000], f_start=[1e-6, 0.06],
               f_max=[1.0, 0.06], f_min=[0.3, 0.06])  # fmt: skip
    ref = _LambdaLinearScheduler(**cfg)
    optimizer = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=1e-4)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=[ref.schedule])
    steps = {*range(0, 1003), *range(29990, 30010), 40000}
    for step in range(max(steps) + 1):
        if step in steps:
            assert 1e-4 * lambda_linear_multiplier(step, **cfg) == optimizer.param_groups[0]["lr"], step
        optimizer.step()
        scheduler.step()
    assert (
        lambda_linear_multiplier(30000, **cfg) == pytest.approx(0.3) and lambda_linear_multiplier(30001, **cfg) == 0.06
    )
