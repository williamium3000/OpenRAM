"""A recipe for the toy policy, used by the trainer tests (in process on CPU, and via the CLI on GPUs)."""

from __future__ import annotations

import dataclasses
from typing import cast

import torch

from openram.trainer import TrainingArguments
from tests.toy_policy import ToyConfig, ToyPolicy, ToyProcessor, make_toy_samples, make_toy_stats


class Fp32DenoiserPolicy(ToyPolicy):
    """Keeps the denoiser's first layer in float32 under `to_dtype`, and checks the dtypes it is computed in."""

    def to_dtype(self, dtype):
        super().to_dtype(dtype)
        self.denoiser[0].float()
        return self

    def forward(self, **inputs):
        assert self.denoiser[0].weight.dtype == torch.float32 and self.denoiser[2].weight.dtype == torch.bfloat16
        return super().forward(**{k: v.bfloat16() if v.is_floating_point() else v for k, v in inputs.items()})

    def _velocity(self, x_t, t, feat):
        b = x_t.shape[0]
        h = self.denoiser[0](torch.cat([x_t.reshape(b, -1), t.reshape(b, 1), feat], dim=-1).float())
        return self.denoiser[1:](h.bfloat16()).reshape_as(x_t)


class TiedPolicy(ToyPolicy):
    """One parameter under two names (as a language model's tied input embedding and output head)."""

    def __init__(self, config):
        super().__init__(config)
        self.head = torch.nn.Linear(config.hidden, config.hidden, bias=False)
        self.head.weight = cast(torch.nn.Linear, self.denoiser[2]).weight


def recipe(
    output_dir: str,
    num_samples: int = 10,
    fp32_layer: bool = False,
    tied: bool = False,
    units: bool = False,
    **overrides,
):
    config = ToyConfig()
    torch.manual_seed(0)  # same frozen weights in every run (they are not checkpointed)
    cls = Fp32DenoiserPolicy if fp32_layer else TiedPolicy if tied else ToyPolicy
    if units:  # obs_encoder and denoiser as FSDP units of their own
        cls = type(f"Unit{cls.__name__}", (cls,), {"_fsdp_modules": ("Sequential",)})
    policy = cls(config)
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
