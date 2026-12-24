"""Global-batch sampler whose position is a step, so resuming needs no sampler state.

The order is FastWAM's (`ResumableEpochSampler` sharded by accelerate's `BatchSamplerShard`): epoch e is
`randperm(n)` seeded with `seed + e`, padded with its own first indices to a whole number of global batches; global
step s is positions [s * G, (s + 1) * G) of that order (G = batch_size * world_size), and rank r takes the r-th
`batch_size` slice of it. (A resumed FastWAM run pads its resumed epoch from the post-offset order instead; ours
always pads like an uninterrupted run.)
With `shard=False` every rank orders the whole dataset itself (rank r: `randperm(n)` seeded with
`seed + epoch + 1_000_003 * r`, an epoch = ceil(n / batch_size) steps), as a DataLoader per rank without a
DistributedSampler (VLA-0's reference), but seeded.
With `shuffle=False` epoch e is the dataset order, each index plus e * n: StarVLA's DataLoader (no sampler) sharded
the same way, whose mixture dataset draws each item from the epoch accelerate sets on it (`divmod(index, n)`).
"""

from __future__ import annotations

import math
from collections.abc import Iterator

import torch
from torch.utils.data import Sampler


class ResumableSampler(Sampler[int]):
    def __init__(
        self,
        n: int,
        *,
        seed: int,
        batch_size: int,
        rank: int,
        world_size: int,
        shard: bool = True,
        shuffle: bool = True,
    ):
        self.n, self.seed, self.batch_size, self.shuffle = n, seed, batch_size, shuffle
        # unsharded: each rank is a world of its own, with its own seed
        self.rank, self.world_size = (rank, world_size) if shard else (0, 1)
        self.rank_seed = 0 if shard else 1_000_003 * rank
        self.steps_per_epoch = math.ceil(n / (batch_size * self.world_size))
        self.start_step = 0  # global step to start from; iteration stops at the end of its epoch

    def __iter__(self) -> Iterator[int]:
        epoch, offset = divmod(self.start_step, self.steps_per_epoch)
        g = torch.Generator().manual_seed(self.seed + epoch + self.rank_seed)
        perm = torch.randperm(self.n, generator=g) if self.shuffle else torch.arange(self.n) + epoch * self.n
        padded = perm.repeat(math.ceil(self.steps_per_epoch * self.batch_size * self.world_size / self.n))
        steps = padded[: self.steps_per_epoch * self.batch_size * self.world_size].view(
            self.steps_per_epoch, self.world_size, self.batch_size
        )
        return iter(steps[offset:, self.rank].flatten().tolist())

    def __len__(self) -> int:
        return (self.steps_per_epoch - self.start_step % self.steps_per_epoch) * self.batch_size
