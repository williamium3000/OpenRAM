"""A tiny π0.5 setup for CPU tests: a word-level tokenizer, a tiny config and LIBERO-like canonical samples."""

from __future__ import annotations

from pathlib import Path

import torch
from tokenizers import Tokenizer, models, pre_tokenizers

from openram.models.pi05.configuration_pi05 import GemmaConfig, Pi05Config, SiglipConfig

WORDS = ["<pad>", "<eos>", "<bos>", "<unk>", "\n", "pick", "up", "the", "bowl", "open", "drawer", "put", "on", "plate"]


def tiny_tokenizer(path: Path) -> Path:
    tok = Tokenizer(models.WordLevel({w: i for i, w in enumerate(WORDS)}, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Sequence(  # type: ignore[assignment]
        [pre_tokenizers.Split("\n", behavior="isolated"), pre_tokenizers.Split(" ", behavior="removed")]
    )
    file = path / "tokenizer.json"
    tok.save(str(file))
    return file


def tiny_config(**kw) -> Pi05Config:
    return Pi05Config(
        vision=SiglipConfig(
            hidden_size=16, intermediate_size=32, num_layers=1, num_heads=2, patch_size=4, image_size=8
        ),
        vlm=GemmaConfig(hidden_size=32, intermediate_size=48, num_layers=2, num_heads=2, num_kv_heads=1, head_dim=8),
        expert=GemmaConfig(
            hidden_size=16, intermediate_size=24, num_layers=2, num_heads=2, num_kv_heads=1, head_dim=8
        ),
        vocab_size=len(WORDS),
        max_token_len=8,
        action_dim=9,
        action_horizon=4,
        num_inference_steps=4,
        **kw,
    )


def make_samples(config: Pi05Config, n: int, seed: int = 0) -> list[dict]:
    """LIBERO-like samples: actions within the quantile range with a +-1 gripper, the last steps of every other sample
    padded (edge-repeated, as the data layer pads)."""
    g = torch.Generator().manual_seed(seed)
    lo, hi = torch.tensor(config.action_q01), torch.tensor(config.action_q99)
    size = config.vision.image_size
    samples = []
    for i in range(n):
        h = config.action_horizon
        is_pad = torch.arange(h) >= h - (i % 2) * 2
        action = lo + (hi - lo) * torch.rand(h, config.env_action_dim, generator=g)
        action[:, -1] = torch.where(action[:, -1] > 0, 1.0, -1.0)
        action[is_pad] = action[~is_pad][-1]
        sample = {
            f"observation.images.{cam}": torch.randint(0, 256, (1, size, size, 3), generator=g, dtype=torch.uint8)
            for cam in config.cameras
        }
        samples.append(
            sample
            | {
                "observation.state": torch.randn(1, 8, generator=g),
                "observation.state_dim_mask": torch.ones(8, dtype=torch.bool),
                "observation.is_pad": torch.zeros(1, dtype=torch.bool),
                "action": action,
                "action.is_pad": is_pad,
                "action.dim_mask": torch.ones(config.env_action_dim, dtype=torch.bool),
                "has_action": True,
                "task": ["pick up the bowl", "put the bowl on the plate"][i % 2],
                "embodiment": "libero",
            }
        )
    return samples
