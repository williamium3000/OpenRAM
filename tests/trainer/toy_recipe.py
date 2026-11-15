"""A recipe for the toy policy, used by the trainer tests (in process on CPU, and via the CLI on GPUs)."""

from __future__ import annotations

import dataclasses

import torch

from actionkit.trainer import TrainingArguments
from tests.toy_policy import ToyConfig, ToyPolicy, ToyProcessor, make_toy_samples, make_toy_stats


def recipe(output_dir: str, num_samples: int = 10, **overrides):
    config = ToyConfig()
    torch.manual_seed(0)  # same frozen weights in every run (they are not checkpointed)
    policy = ToyPolicy(config)
    args = TrainingArguments(
        output_dir=output_dir,
        batch_size=4,
        num_epochs=3,
        lr=3e-3,
        warmup_ratio=0.1,
        min_lr_ratio=0.01,
        param_dtype="float32",
        log_every=1,
    )
    args = dataclasses.replace(args, **overrides)
    return args, policy, ToyProcessor(config, make_toy_stats(config)), make_toy_samples(config, num_samples)
