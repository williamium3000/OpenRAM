"""SmolVLA processor (docs/models/smolvla.md): LIBERO samples -> SmolVLA inputs as lerobot v0.4.0 builds them, and the
model's normalized actions -> raw LIBERO env actions as its postprocessor un-normalizes them.

Images: per camera in `config.cameras` the uint8 frame (rotated 180 degrees, 256x256 as the env and the dataset give
it) as float32 CHW / 255 on the CPU (`preprocess_observation`; the dataset's `ToTensor`); the model resizes them.
Text: the task + "\\n" (`SmolVLANewLineProcessor`) through SmolVLM2's tokenizer, truncated to `tokenizer_max_length`,
right-padded with <|im_end|> to the longest in the batch, with its bool mask. State and action targets stay raw (the
model z-scores them on the device, where the reference's normalizer runs). Actions out: `x * std + mean` on the CPU
(the checkpoint's postprocessor moves to the CPU first), float32 = LIBERO env actions (gripper -1 open / +1 close).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import torch
from tokenizers import Tokenizer

from openram.data.stats import NormStats
from openram.models.smolvla.configuration_smolvla import SmolVLAConfig
from openram.processing_utils import PolicyProcessor

TOKENIZER_FILE = "tokenizer.json"
PAD_ID = 2  # <|im_end|>, SmolVLM2's pad token


# Copied from openram/models/vla0/processing_vla0.py VLA0Processor.target_actions
def target_actions(sample: dict[str, Any]) -> torch.Tensor:
    """Padded steps (past the episode end) = the last valid one, as the reference's data pads them."""
    a, pad = sample["action"].float(), sample["action.is_pad"]
    last = int((~pad).nonzero().max())
    return torch.where(pad[:, None], a[last], a)


class SmolVLAProcessor(PolicyProcessor):
    config_class = SmolVLAConfig
    config: SmolVLAConfig

    def __init__(self, config: SmolVLAConfig, stats: NormStats | None = None, *, tokenizer_file: str | Path):
        super().__init__(config, stats)
        self.tokenizer_file = Path(tokenizer_file)
        self.tokenizer = Tokenizer.from_file(str(tokenizer_file))

    def save_extra(self, save_directory: Path) -> None:
        (save_directory / TOKENIZER_FILE).write_bytes(self.tokenizer_file.read_bytes())

    @classmethod
    def load_extra_kwargs(cls, path: Path) -> dict[str, Any]:
        return {"tokenizer_file": path / TOKENIZER_FILE}

    def __call__(self, samples: list[dict[str, Any]], mode: Literal["train", "infer"]) -> dict[str, Any]:
        images = [
            torch.stack([s[f"observation.images.{c}"][-1].permute(2, 0, 1).contiguous() for c in self.config.cameras])
            for s in samples
        ]
        tasks = [s["task"] if s["task"].endswith("\n") else s["task"] + "\n" for s in samples]
        ids = [self.tokenizer.encode(t).ids[: self.config.tokenizer_max_length] for t in tasks]
        n = max(len(x) for x in ids)
        out = {
            "images": torch.stack(images).type(torch.float32) / 255,
            "lang_tokens": torch.tensor([x + [PAD_ID] * (n - len(x)) for x in ids]),
            "lang_masks": torch.tensor([[True] * len(x) + [False] * (n - len(x)) for x in ids]),
            "state": torch.stack([s["observation.state"][-1].float() for s in samples]),
        }
        if mode == "train":
            out["actions"] = torch.stack([target_actions(s) for s in samples])
        return out

    def postprocess_actions(self, actions: torch.Tensor, samples: list[dict[str, Any]]) -> torch.Tensor:
        c = self.config
        std, mean = torch.tensor(c.action_std), torch.tensor(c.action_mean)
        return actions.detach().cpu() * std + mean
