"""π0.5 training throughput of one pass on one GPU, as recipes/pi05_libero.py trains it (bf16 compute with openpi's
float32 set, per-layer recomputation, per-sample augmentation in the model), on the recipe's LIBERO batches through
the dataloader (8 workers): data wait, forward, backward, peak memory. Not measured here: FSDP2's all-gather /
reduce-scatter and the optimizer step (sharded over the ranks).
  CUDA_VISIBLE_DEVICES=2 ~/openram/envs/pi05/bin/python scripts/bench/pi05_train_bench.py [batch=16 steps=12 warmup=3]
"""

from __future__ import annotations

import functools
import os
import sys
import time
from pathlib import Path

import torch

from openram.data.libero_openpi import LiberoOpenpiDataset
from openram.models.pi05 import Pi05Config, Pi05Processor
from openram.models.pi05.convert_pi05_checkpoint import load_openpi_policy

OPENRAM = Path(os.path.expanduser("~/openram"))


def main(batch: int = 16, steps: int = 12, warmup: int = 3) -> None:
    config = Pi05Config(gradient_checkpointing=True)
    dataset = LiberoOpenpiDataset(
        str(OPENRAM / "data/lerobot/physical-intelligence/libero_v30_ffv1"), config.data_requirements()
    )
    processor = Pi05Processor(config, tokenizer_file=OPENRAM / "models/big_vision/paligemma_tokenizer.json")
    loader = torch.utils.data.DataLoader(dataset, batch_size=batch, shuffle=True, num_workers=8,
                                         collate_fn=functools.partial(processor, mode="train"))  # fmt: skip
    policy = load_openpi_policy(OPENRAM / "models/openpi-assets/checkpoints/pi05_base_pytorch_fp32", config).train()
    times, it = [], iter(loader)
    for step in range(steps):
        t0 = time.perf_counter()
        inputs = {k: v.cuda() for k, v in next(it).items()}
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        loss = policy(**inputs).loss
        torch.cuda.synchronize()
        t2 = time.perf_counter()
        loss.backward()
        torch.cuda.synchronize()
        t3 = time.perf_counter()
        policy.zero_grad(set_to_none=True)
        if step >= warmup:
            times.append((t1 - t0, t2 - t1, t3 - t2))
    data, fwd, bwd = (sum(x) / len(times) for x in zip(*times, strict=True))
    print(f"batch {batch}: data {data:.2f} s, forward {fwd:.2f} s, backward {bwd:.2f} s, "
          f"{batch / (fwd + bwd):.2f} samples/s (compute), peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")  # fmt: skip


if __name__ == "__main__":
    main(**{k: int(v) for k, v in (a.split("=") for a in sys.argv[1:])})
