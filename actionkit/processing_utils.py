"""`PolicyProcessor`: the right-side adapter, one per model (plan §4.4).

Turns a list of canonical samples into model tensors, and model-space actions back into canonical
units. The same code runs in dataloader workers and at inference (P2); `mode` only controls whether
training targets are produced.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, ClassVar, Literal, Self

import torch

from actionkit.configuration_utils import PolicyConfig
from actionkit.data.stats import NormStats, load_norm_stats, save_norm_stats

PROCESSOR_CONFIG_NAME = "processor_config.json"
STATS_NAME = "norm_stats.safetensors"


class PolicyProcessor:
    config_class: ClassVar[type[PolicyConfig]]

    def __init__(self, config: PolicyConfig, stats: NormStats | None = None):
        self.config = config
        self.stats = stats

    def __call__(self, samples: list[dict[str, Any]], mode: Literal["train", "infer"]) -> dict[str, Any]:
        raise NotImplementedError

    def postprocess_actions(self, actions: torch.Tensor, samples: list[dict[str, Any]]) -> torch.Tensor:
        """Model-space actions [B, H, D] -> canonical actions."""
        raise NotImplementedError

    # ---- serialization -----------------------------------------------------------------------
    def save_extra(self, save_directory: Path) -> None:
        """Save state beyond config and stats (e.g. a tokenizer)."""

    @classmethod
    def load_extra_kwargs(cls, path: Path) -> dict[str, Any]:
        """Inverse of `save_extra`: extra `__init__` kwargs."""
        return {}

    def save_pretrained(self, save_directory: str | Path) -> None:
        save_directory = Path(save_directory)
        save_directory.mkdir(parents=True, exist_ok=True)
        meta = {"processor_class": type(self).__name__}
        (save_directory / PROCESSOR_CONFIG_NAME).write_text(json.dumps(meta, indent=2) + "\n")
        self.config.save_pretrained(save_directory)
        (save_directory / STATS_NAME).unlink(missing_ok=True)  # never leave stale stats behind
        if self.stats is not None:
            save_norm_stats(save_directory / STATS_NAME, self.stats)
        self.save_extra(save_directory)

    @classmethod
    def from_pretrained(cls, path: str | Path) -> Self:
        path = Path(path)
        saved_by = json.loads((path / PROCESSOR_CONFIG_NAME).read_text())["processor_class"]
        if saved_by != cls.__name__:
            raise ValueError(f"{path} was saved by {saved_by}, not {cls.__name__}")
        stats = load_norm_stats(path / STATS_NAME) if (path / STATS_NAME).is_file() else None
        return cls(cls.config_class.from_pretrained(path), stats=stats, **cls.load_extra_kwargs(path))
