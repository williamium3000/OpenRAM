"""`ResumableSampler` reproduces FastWAM's data order: `ResumableEpochSampler` behind accelerate's `BatchSamplerShard`."""

from __future__ import annotations

import pytest
import torch

from actionkit.trainer.sampler import ResumableSampler


# Copied from FastWAM src/fastwam/utils/samplers.py (MIT), resume offset omitted.
def _reference_epoch_indices(n: int, seed: int, epoch: int) -> list[int]:
    g = torch.Generator(device="cpu")
    g.manual_seed(seed + epoch)
    return torch.randperm(n, generator=g).tolist()


# Copied from accelerate 1.12 data_loader.py `BatchSamplerShard._iter_with_no_split` (Apache-2.0), with
# split_batches=False, even_batches=True, drop_last=False: what each process gets from the sampler above.
def _reference_rank_batches(indices: list[int], batch_size: int, num_processes: int, process_index: int):
    batches = [indices[i : i + batch_size] for i in range(0, len(indices), batch_size)]
    initial_data, batch_to_yield, out = [], [], []
    idx, batch = 0, []
    for idx, batch in enumerate(batches):
        if idx < num_processes:
            initial_data += batch
        if idx % num_processes == process_index:
            batch_to_yield = batch
        if idx % num_processes == num_processes - 1 and len(batch) == batch_size:
            out.append(batch_to_yield)
            batch_to_yield = []
    if len(batch_to_yield) == batch_size:
        out.append(batch_to_yield)
    while len(initial_data) < num_processes * batch_size:
        initial_data += initial_data
    if len(batch) == batch_size:
        batch = []
        idx += 1
    cycle_index = 0
    while idx % num_processes != 0 or len(batch) > 0:
        end_index = cycle_index + batch_size - len(batch)
        batch += initial_data[cycle_index:end_index]
        if idx % num_processes == process_index:
            out.append(batch)
        cycle_index = end_index
        batch = []
        idx += 1
    return out


@pytest.mark.parametrize(
    ("n", "batch_size", "world_size"),
    [(64, 4, 2), (70, 4, 2), (37, 4, 3), (5, 4, 3), (12, 4, 3), (100, 16, 1), (101, 3, 4)],
)
def test_order_matches_reference(n, batch_size, world_size):
    for rank in range(world_size):
        sampler = ResumableSampler(n, seed=42, batch_size=batch_size, rank=rank, world_size=world_size)
        for epoch in range(3):
            sampler.start_step = epoch * sampler.steps_per_epoch
            ours = list(sampler)
            ref = _reference_rank_batches(_reference_epoch_indices(n, 42, epoch), batch_size, world_size, rank)
            assert ours == [i for b in ref for i in b]
            assert len(ref) == sampler.steps_per_epoch == len(sampler) // batch_size


def test_start_step_resumes_mid_epoch():
    sampler = ResumableSampler(70, seed=0, batch_size=4, rank=1, world_size=2)
    spe = sampler.steps_per_epoch
    sampler.start_step = spe  # epoch 1 from its start
    full = list(sampler)
    sampler.start_step = spe + 3
    assert list(sampler) == full[3 * 4 :]
    assert len(sampler) == len(full) - 3 * 4
