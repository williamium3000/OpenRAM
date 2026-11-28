# Ported from openpi (github.com/Physical-Intelligence/openpi @215abfb, Apache-2.0): src/openpi/{transforms.py,
# models/tokenizer.py, models/model.py, policies/libero_policy.py, shared/normalize.py}.
"""π0.5 processor: canonical LIBERO samples -> openpi's model inputs, and model actions -> env actions.

- Images: one key per slot, `image_<s>` uint8 [B, H, W, 3] (the model scales them to [-1, 1] on its device, as
  openpi's `Observation.from_dict`, and augments them in training, as openpi's `preprocess_observation`). Frames not
  at `image_size` (training data: 256²) are resized as openpi's `ResizeImages` (openpi_client's PIL-bilinear
  `resize_with_pad`, as its eval client does: the env adapter's resize at inference). Slots past `cameras` are zero
  images with mask False.
- Prompt (`PaligemmaTokenizer`, pi0 format, `discrete_state_input=False`): `[bos] + ids(clean) + ids("\\n")`, clean =
  prompt stripped with `_` and newlines as spaces, right-padded with 0 / mask False to `max_token_len` (truncated
  beyond). The tokenizer is the PaliGemma SentencePiece model converted to a `tokenizers` file
  (`convert_pi05_checkpoint.convert_tokenizer`).
- Actions: quantile normalization `(a - q01) / (q99 - q01 + 1e-6) * 2 - 1` (no clipping), padded with zeros to
  `action_dim` (model space). Inverse (`Unnormalize`, numpy float64 in openpi): `((x + 1) / 2)` in float32, then
  `* (q99 - q01 + 1e-6) + q01` in float64 -> float64 env actions (LIBERO: gripper -1 open, +1 close, continuous).
  The statistics are float64, as openpi parses `norm_stats.json` (config fields, not float32 `NormStats`).
- State: unused by `pi05_libero` (no state tokens), so not passed to the model.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
from PIL import Image
from tokenizers import Tokenizer

from openram.data.stats import NormStats
from openram.models.pi05.configuration_pi05 import Pi05Config
from openram.processing_utils import PolicyProcessor

TOKENIZER_NAME = "tokenizer.json"


def _quantile_range(q01: tuple[float, ...], q99: tuple[float, ...]) -> tuple[torch.Tensor, torch.Tensor]:
    lo, hi = torch.tensor(q01, dtype=torch.float64), torch.tensor(q99, dtype=torch.float64)
    return lo, hi - lo + 1e-6


def resize_with_pad(frame: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    """openpi_client's `image_tools.resize_with_pad` (openpi's `ResizeImages`) on a uint8 [H, W, 3] frame: PIL bilinear
    resize keeping the aspect ratio, pasted centered on a black `size` canvas."""
    (h, w), (th, tw) = frame.shape[:2], size
    ratio = max(w / tw, h / th)
    rh, rw = int(h / ratio), int(w / ratio)
    resized = Image.fromarray(frame.numpy()).resize((rw, rh), resample=Image.Resampling.BILINEAR)
    canvas = Image.new(resized.mode, (tw, th), 0)
    canvas.paste(resized, (max(0, int((tw - rw) / 2)), max(0, int((th - rh) / 2))))
    return torch.from_numpy(np.asarray(canvas).copy())


class Pi05Processor(PolicyProcessor):
    config_class = Pi05Config
    config: Pi05Config

    def __init__(self, config: Pi05Config, stats: NormStats | None = None, *, tokenizer_file: str | Path):
        super().__init__(config, stats)
        self.tokenizer = Tokenizer.from_file(str(tokenizer_file))
        self.tokenizer.no_padding()
        self.tokenizer.no_truncation()

    def tokenize(self, prompt: str) -> tuple[torch.Tensor, torch.Tensor]:
        clean = prompt.strip().replace("_", " ").replace("\n", " ")
        enc = self.tokenizer.encode
        ids = [
            self.config.bos_token_id,
            *enc(clean, add_special_tokens=False).ids,
            *enc("\n", add_special_tokens=False).ids,
        ]
        ids = ids[: self.config.max_token_len]
        n = len(ids)
        pad = self.config.max_token_len - n
        return torch.tensor(ids + [0] * pad), torch.tensor([True] * n + [False] * pad)

    def __call__(self, samples: list[dict[str, Any]], mode: Literal["train", "infer"]) -> dict[str, torch.Tensor]:
        c = self.config
        size = (c.vision.image_size, c.vision.image_size)
        out: dict[str, torch.Tensor] = {}
        for s in range(c.num_image_slots):
            if s < len(c.cameras):
                frames = [x[f"observation.images.{c.cameras[s]}"][-1] for x in samples]
                out[f"image_{s}"] = torch.stack(
                    [f if tuple(f.shape[:2]) == size else resize_with_pad(f, size) for f in frames]
                )
            else:
                out[f"image_{s}"] = torch.zeros(len(samples), *size, 3, dtype=torch.uint8)
        out["image_masks"] = torch.tensor([[i < len(c.cameras) for i in range(c.num_image_slots)]] * len(samples))
        tokens = [self.tokenize(x["task"]) for x in samples]
        out["tokens"] = torch.stack([t[0] for t in tokens])
        out["token_mask"] = torch.stack([t[1] for t in tokens])
        if mode == "train":
            out["action"] = torch.stack([self.normalize_actions(x) for x in samples])
        return out

    def normalize_actions(self, sample: dict[str, Any]) -> torch.Tensor:
        """[H, env_action_dim] -> [H, action_dim] float32. Padded steps repeat the last valid one (openpi's LeRobot
        loader repeats the episode's last frame); masked and padding dims are 0."""
        c = self.config
        a, valid = sample["action"], ~sample["action.is_pad"]
        a = a[torch.where(valid, torch.arange(len(a)), valid.nonzero()[-1, 0] if valid.any() else 0)]
        lo, span = _quantile_range(c.action_q01, c.action_q99)
        x = ((a.double() - lo) / span * 2.0 - 1.0).float()
        x = torch.where(sample["action.dim_mask"], x, 0.0)
        return torch.cat([x, x.new_zeros(len(x), c.action_dim - x.shape[1])], dim=1)

    def postprocess_actions(self, actions: torch.Tensor, samples: list[dict[str, Any]]) -> torch.Tensor:
        """Model-space [B, H, action_dim] -> env actions [B, H, env_action_dim] float64."""
        c = self.config
        lo, span = (v.to(actions.device) for v in _quantile_range(c.action_q01, c.action_q99))
        x = (actions[..., : c.env_action_dim].float() + 1.0) / 2.0
        return x.double() * span + lo

    def save_extra(self, save_directory: Path) -> None:
        self.tokenizer.save(str(save_directory / TOKENIZER_NAME))

    @classmethod
    def load_extra_kwargs(cls, path: Path) -> dict[str, Any]:
        return {"tokenizer_file": path / TOKENIZER_NAME}
