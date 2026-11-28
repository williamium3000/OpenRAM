"""A tiny LeWM setup for CPU tests: 28x28 frames (2x2 patches of 14), 16-d embeddings, action blocks of 2 steps of 2
dims, a 4-frame window (3 history + 1 prediction) and a small CEM."""

from __future__ import annotations

import dataclasses

import torch

from openram.models.lewm.configuration_lewm import EncoderConfig, LeWMConfig, PredictorConfig


def tiny_config(**kw) -> LeWMConfig:
    config = LeWMConfig(
        encoder=EncoderConfig(image_size=28, patch_size=14, hidden_size=16, num_layers=2, num_heads=2,
                              intermediate_size=32),
        predictor=PredictorConfig(depth=2, heads=2, dim_head=8, mlp_dim=32, dropout=0.1),
        embed_dim=16, projector_hidden=32, action_dim=2, frameskip=2, action_smoothed_dim=4, sigreg_num_proj=32,
        horizon=2, num_samples=16, cem_steps=3, topk=4, action_mean=(0.1, -0.2), action_std=(0.5, 2.0),
        plan_action_mean=(0.1, -0.2), plan_action_scale=(0.5, 2.0),
    )  # fmt: skip
    return dataclasses.replace(config, **kw)


def make_samples(config: LeWMConfig, n: int, seed: int = 0) -> list[dict]:
    """Canonical training samples (with the goal image an env would add); the last action step of every other sample
    is padded (NaN in the reference data)."""
    g = torch.Generator().manual_seed(seed)
    s = config.encoder.image_size
    req = config.data_requirements()
    out = []
    for i in range(n):
        is_pad = torch.zeros(req.action_horizon, dtype=torch.bool)
        is_pad[-1] = i % 2 == 0
        out.append(
            {
                "observation.images.pixels": torch.randint(0, 256, (1, s, s, 3), generator=g, dtype=torch.uint8),
                "future.images.pixels": torch.randint(
                    0, 256, (len(req.future_offsets), s, s, 3), generator=g, dtype=torch.uint8
                ),
                "future.is_pad": torch.zeros(len(req.future_offsets), dtype=torch.bool),
                "condition.goal.images.pixels": torch.randint(0, 256, (1, s, s, 3), generator=g, dtype=torch.uint8),
                "observation.state": torch.randn(1, 4, generator=g),
                "observation.state_dim_mask": torch.ones(4, dtype=torch.bool),
                "observation.is_pad": torch.zeros(1, dtype=torch.bool),
                "action": torch.where(is_pad[:, None], 0.0, torch.randn(req.action_horizon, 2, generator=g)),
                "action.is_pad": is_pad,
                "action.dim_mask": torch.ones(2, dtype=torch.bool),
                "has_action": True,
                "embodiment": "lewm",
            }
        )
    return out
