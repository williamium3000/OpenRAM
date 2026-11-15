"""Global-batch sampler whose position is a step, so resuming needs no sampler state.

The order is FastWAM's (`ResumableEpochSampler` sharded by accelerate's `BatchSamplerShard`): epoch e is
`randperm(n)` seeded with `seed + e`, padded with its own first indices to a whole number of global batches; global
step s is positions [s * G, (s + 1) * G) of that order (G = batch_size * world_size), and rank r takes the r-th
`batch_size` slice of it. (A resumed FastWAM run pads its resumed epoch from the post-offset order instead; ours
always pads like an uninterrupted run.)
"""

from __future__ import annotations

import math
from collections.abc import Iterator

import torch
from torch.utils.data import Sampler


class ResumableSampler(Sampler[int]):
    def __init__(self, n: int, *, seed: int, batch_size: int, rank: int, world_size: int):
        self.n, self.seed, self.batch_size, self.rank, self.world_size = n, seed, batch_size, rank, world_size
        self.steps_per_epoch = math.ceil(n / (batch_size * world_size))
        self.start_step = 0  # global step to start from; iteration stops at the end of its epoch

    def __iter__(self) -> Iterator[int]:
        epoch, offset = divmod(self.start_step, self.steps_per_epoch)
        perm = torch.randperm(self.n, generator=torch.Generator().manual_seed(self.seed + epoch))
        padded = perm.repeat(math.ceil(self.steps_per_epoch * self.batch_size * self.world_size / self.n))
        steps = padded[: self.steps_per_epoch * self.batch_size * self.world_size].view(
            self.steps_per_epoch, self.world_size, self.batch_size
        )
        return iter(steps[offset:, self.rank].flatten().tolist())

    def __len__(self) -> int:
        return (self.steps_per_epoch - self.start_step % self.steps_per_epoch) * self.batch_size
