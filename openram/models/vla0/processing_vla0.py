"""VLA-0 processor (docs/models/vla0.md): canonical LIBERO samples -> Qwen2.5-VL inputs, and the action <-> text codec.

Re-implemented from the paper and the spec; the reference (NVlabs/vla0) is CC BY-NC 4.0 and is not copied. The image
arithmetic follows transformers 4.51.3's slow `Qwen2VLImageProcessor` (Apache-2.0), bit for bit at VLA-0's sizes.

- Images: each camera's 256x256 uint8 frame is cropped to 224x224 (center at inference; in training random per camera,
  then one `ColorJitter` draw shared by the cameras and truncated back to uint8), tiled side by side [image | wrist],
  rescaled (float64 * 1/255 -> float32), normalized in float32 and cut into 14x14x2 patches in the 2x2-merge order.
- Prompt: the Qwen chat with a system turn (`config.system_prompt`), the image + the instruction (no "Picture 1: "), and
  the assistant header; training appends the action text + "<|im_end|>\n". Right padding with <|endoftext|>.
- Labels: only the answer (action text, <|im_end|>, "\n"); masked action characters (each character is one token) get
  label -100 and input '?'.
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
from torchvision.transforms import ColorJitter

from openram.data.stats import NormStats
from openram.models.vla0.configuration_vla0 import VLA0Config
from openram.processing_utils import PolicyProcessor

IGNORE_INDEX = -100
TOKENIZER_FILE = "tokenizer.json"


def action_text(actions: torch.Tensor, config: VLA0Config) -> str:
    """[H, D] float32 actions in [min, max] -> "i i i ..." with i = round((a - min) / (max - min) * num_bins)."""
    lo, hi = torch.tensor(config.action_min), torch.tensor(config.action_max)
    n = torch.round((actions - lo) / (hi - lo) * config.num_bins).long()
    return " ".join(str(x) for x in n.flatten().tolist())


def parse_action_text(text: str, config: VLA0Config) -> torch.Tensor:
    """Generated text -> [horizon, action_dim] float32: whole steps only, the last step repeated up to the horizon,
    extra steps dropped; unparsable text (e.g. an empty field, or no whole step) -> the middle of the range."""
    lo, hi = torch.tensor(config.action_min), torch.tensor(config.action_max)
    h, d = config.horizon, config.action_dim
    try:
        n = torch.tensor([int(x) for x in text.strip().split(" ")], dtype=torch.float32)
        n = n[: len(n) - len(n) % d].view(-1, d)
        if not len(n):  # no whole step: the reference returns an empty chunk and its eval fails on it
            raise ValueError(text)
        n = torch.cat([n, n[-1:].repeat(h - len(n), 1)]) if len(n) < h else n[:h]
        return n / config.num_bins * (hi - lo) + lo
    except (ValueError, RuntimeError, IndexError):
        return ((lo + hi) / 2).repeat(h, 1)


def binarize_gripper(actions: torch.Tensor) -> torch.Tensor:
    """LIBERO env actions: a gripper value other than exactly -1 / +1 becomes +1 if > 0 else -1."""
    g = actions[..., -1]
    keep = (g == 1) | (g == -1)
    return torch.cat([actions[..., :-1], torch.where(keep, g, torch.where(g > 0, 1.0, -1.0))[..., None]], dim=-1)


class VLA0Processor(PolicyProcessor):
    config_class = VLA0Config
    config: VLA0Config

    def __init__(self, config: VLA0Config, stats: NormStats | None = None, *, tokenizer_file: str | Path):
        from tokenizers import Tokenizer

        super().__init__(config, stats)
        self.tokenizer_file = Path(tokenizer_file)
        self.tokenizer = Tokenizer.from_file(str(tokenizer_file))
        self.jitter = ColorJitter(config.brightness, config.contrast, config.saturation, config.hue)

    # ---- serialization ---------------------------------------------------------------------------------------------
    def save_extra(self, save_directory: Path) -> None:
        (save_directory / TOKENIZER_FILE).write_bytes(self.tokenizer_file.read_bytes())

    @classmethod
    def load_extra_kwargs(cls, path: Path) -> dict[str, Any]:
        return {"tokenizer_file": path / TOKENIZER_FILE}

    # ---- images ----------------------------------------------------------------------------------------------------
    def tile(self, sample: dict[str, Any], train: bool) -> torch.Tensor:
        """The cropped cameras side by side, uint8 [crop, crop * cameras, 3]."""
        c, f = self.config.crop_size, self.config.frame_size
        frames = torch.stack([sample[f"observation.images.{cam}"][-1] for cam in self.config.cameras])
        frames = frames.permute(0, 3, 1, 2)  # [cams, 3, f, f] uint8
        if frames.shape[-2:] != (f, f):
            raise ValueError(f"expected {f}x{f} frames, got {tuple(frames.shape[-2:])}")
        if not train:
            o = round((f - c) / 2.0)  # torchvision center_crop
            return frames[:, :, o : o + c, o : o + c].permute(2, 0, 3, 1).reshape(c, -1, 3)
        crops = []
        for frame in frames.float():  # per camera, as the reference: top then left from the global torch RNG
            top = int(torch.randint(0, f - c + 1, (1,)).item())
            left = int(torch.randint(0, f - c + 1, (1,)).item())
            crops.append(frame[:, top : top + c, left : left + c])
        jittered = self.jitter(torch.stack(crops)[None] / 255.0)[0]  # one draw for all cameras
        return (jittered * 255.0).to(torch.uint8).permute(2, 0, 3, 1).reshape(c, -1, 3)

    def pixel_values(self, image: torch.Tensor) -> torch.Tensor:
        """uint8 [H, W, 3] -> [H/14 * W/14, 3 * 2 * 14 * 14] float32 patches (+ the frame repeated along time)."""
        v = self.config.vision
        p, t, m = v.patch_size, v.temporal_patch_size, v.spatial_merge_size
        # Copied from transformers 4.51.3 image_transforms.rescale / normalize (the slow image processor's arithmetic)
        x = (image.numpy().astype(np.float64) * (1 / 255)).astype(np.float32)
        x = (x - np.array(self.config.image_mean, dtype=np.float32)) / np.array(
            self.config.image_std, dtype=np.float32
        )
        # Copied from transformers 4.51.3 models/qwen2_vl/image_processing_qwen2_vl.py Qwen2VLImageProcessor._preprocess
        patches = np.repeat(x.transpose(2, 0, 1)[None], t, axis=0)  # [t, 3, H, W]
        gh, gw = image.shape[0] // p, image.shape[1] // p
        patches = patches.reshape(1, t, 3, gh // m, m, p, gw // m, m, p).transpose(0, 3, 6, 4, 7, 2, 1, 5, 8)
        return torch.from_numpy(np.ascontiguousarray(patches.reshape(gh * gw, 3 * t * p * p)))

    # ---- text --------------------------------------------------------------------------------------------------------
    def prompt(self, instruction: str) -> str:
        image = "<|vision_start|>" + "<|image_pad|>" * self.config.num_image_tokens + "<|vision_end|>"
        return (
            f"<|im_start|>system\n{self.config.system_prompt}<|im_end|>\n<|im_start|>user\n{image}"
            f"{instruction}<|im_end|>\n<|im_start|>assistant\n"
        )

    def encode(self, text: str) -> list[int]:
        return self.tokenizer.encode(text).ids

    def target_actions(self, sample: dict[str, Any]) -> torch.Tensor:
        """The [H, D] action targets; padded steps (past the episode end) are the last valid step, which is also what
        the data layer repeats there."""
        a, pad = sample["action"], sample["action.is_pad"]
        last = int((~pad).nonzero().max())
        return torch.where(pad[:, None], a[last], a)

    # ---- call --------------------------------------------------------------------------------------------------------
    def __call__(self, samples: list[dict[str, Any]], mode: Literal["train", "infer"]) -> dict[str, Any]:
        train = mode == "train"
        tid = self.config.token_ids
        ids, labels, pixels = [], [], []
        for s in samples:
            pixels.append(self.pixel_values(self.tile(s, train)))
            prompt = self.encode(self.prompt(s["task"]))
            if not train:
                ids.append(prompt)
                continue
            text = action_text(self.target_actions(s), self.config)
            answer = self.encode(text + "<|im_end|>\n")
            if len(answer) != len(text) + 2:
                raise ValueError("expected one token per action character")
            label = list(answer)
            frac = (
                0.0
                if random.random() < self.config.mask_skip_prob
                else random.uniform(0, self.config.mask_max_fraction)
            )
            for i in random.sample(range(len(text)), int(len(text) * frac)):
                answer[i], label[i] = tid.question_mark, IGNORE_INDEX
            ids.append(prompt + answer)
            labels.append([IGNORE_INDEX] * len(prompt) + label)
        n = max(len(x) for x in ids)
        c, p = self.config.crop_size, self.config.vision.patch_size
        out: dict[str, Any] = {
            "input_ids": torch.tensor([x + [tid.endoftext] * (n - len(x)) for x in ids]),
            "attention_mask": torch.tensor([[1] * len(x) + [0] * (n - len(x)) for x in ids]),
            "pixel_values": torch.cat(pixels),
            "image_grid_thw": torch.tensor([[1, c // p, c * len(self.config.cameras) // p]] * len(samples)),
        }
        if train:
            out["labels"] = torch.tensor([x + [IGNORE_INDEX] * (n - len(x)) for x in labels])
        return out

    def postprocess_actions(self, actions: torch.Tensor, samples: list[dict[str, Any]]) -> torch.Tensor:
        """Model-space actions (LIBERO env actions) -> the same with the gripper binarized to -1 / +1."""
        return binarize_gripper(actions)
