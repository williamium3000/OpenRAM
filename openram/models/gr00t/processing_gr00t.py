"""GR00T N1.7 processor (docs/models/gr00t.md): LIBERO samples -> the inputs `Gr00tPolicy` (Isaac-GR00T @708617f,
gr00t/policy/gr00t_policy.py + gr00t/model/gr00t_n1d7/processing_gr00t_n1d7.py) builds, and the model's normalized
chunk -> the LIBERO actions its `decode_action` returns.

Images (uint8, rotated 180 degrees as their LIBERO env gives them), per camera in `config.cameras`: albumentations'
eval transform in cv2: shortest edge to `image_size` (INTER_AREA; skipped when already there), centre crop of
`int(side * crop_fraction)`, shortest edge to `image_size` again (INTER_AREA); training: a random crop and colour
jitter instead (`augment`), and the state dropped (zeros) with `state_dropout_prob`, as their training processor. Text: lower-cased, punctuation removed
(`formalize_language`), in Qwen3-VL's chat template as one user turn (the images, then the text; no generation prompt),
left-padded. State: (x - q01) / (q99 - q01) in float64, stored in float32, `2 x - 1` and clipped in float32, zero-padded
to `max_state_dim` [B, 1, max_state_dim]. Actions out: the first `chunk` steps and `action_dim` values, clipped,
`(a + 1) / 2` in float32, `* (q99 - q01) + q01` in float64, cast to float32 (gripper 1 = open, 0 = closed, as the
IPEC data; `openram.envs.libero.env_action` maps it to the env as their LIBERO env does).
"""

from __future__ import annotations

import random
import re
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch

from openram.data.stats import NormStats
from openram.models.backbone.qwen3_vl import Qwen3VLProcessor
from openram.models.gr00t.configuration_gr00t import Gr00tConfig
from openram.processing_utils import PolicyProcessor

TOKENIZER_FILE = "tokenizer.json"


# Copied from openram/models/vla0/processing_vla0.py VLA0Processor.target_actions
def target_actions(sample: dict[str, Any]) -> torch.Tensor:
    a, pad = sample["action"].float(), sample["action.is_pad"]
    last = int((~pad).nonzero().max())
    return torch.where(pad[:, None], a[last], a)


def smallest_max_size(image: np.ndarray, size: int) -> np.ndarray:
    """albumentations 1.4.18 SmallestMaxSize(size, cv2.INTER_AREA) on uint8 [H, W, 3]."""
    import cv2

    h, w = image.shape[:2]
    scale = size / min(h, w)
    if scale == 1.0:
        return image
    new_h, new_w = round(h * scale), round(w * scale)
    return cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)


def crop_size(image: np.ndarray, fraction: float) -> tuple[int, int]:
    h, w = image.shape[:2]
    return max(1, int(h * fraction)), max(1, int(w * fraction))


def center_crop(image: np.ndarray, fraction: float) -> np.ndarray:
    """Isaac-GR00T's FractionalCenterCrop."""
    (h, w), (ch, cw) = image.shape[:2], crop_size(image, fraction)
    y, x = (h - ch) // 2, (w - cw) // 2
    return image[y : y + ch, x : x + cw]


# Copied from albumentations 1.4.18 (MIT) augmentations/functional.py adjust_{brightness,contrast,saturation,hue}_torchvision
# with albucore 0.0.17 (MIT) functions.py multiply_lut / multiply_add_lut, for uint8 RGB images
def jitter(image: np.ndarray, kind: int, factor: float) -> np.ndarray:
    import cv2

    if kind == 0:  # brightness
        if factor == 1:
            return image
        lut = np.clip(np.arange(256, dtype=np.float32) * np.float32(factor), 0, 255).astype(np.uint8)
        return cv2.LUT(image, lut)
    if kind == 1:  # contrast
        if factor == 1:
            return image
        mean = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).mean()
        lut = np.clip(np.arange(256, dtype=np.float32) * factor + float(mean * (1 - factor)), 0, 255).astype(np.uint8)
        return cv2.LUT(image, lut)
    if kind == 2:  # saturation
        if factor == 1:
            return image
        gray = cv2.cvtColor(cv2.cvtColor(image, cv2.COLOR_RGB2GRAY), cv2.COLOR_GRAY2RGB)
        return cv2.addWeighted(image, factor, gray, 1 - factor, gamma=0)
    if factor == 0:  # hue
        return image
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    lut = np.mod(np.arange(0, 256, dtype=np.int16) + 180 * factor, 180).astype(np.uint8)
    hsv[..., 0] = cv2.LUT(hsv[..., 0], lut)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)


class Gr00tProcessor(PolicyProcessor):
    config_class = Gr00tConfig
    config: Gr00tConfig

    def __init__(self, config: Gr00tConfig, stats: NormStats | None = None, *, tokenizer_file: str | Path):
        super().__init__(config, stats)
        self.tokenizer_file = Path(tokenizer_file)
        self.vlm = Qwen3VLProcessor(tokenizer_file, config.backbone)

    def save_extra(self, save_directory: Path) -> None:
        (save_directory / TOKENIZER_FILE).write_bytes(self.tokenizer_file.read_bytes())

    @classmethod
    def load_extra_kwargs(cls, path: Path) -> dict[str, Any]:
        return {"tokenizer_file": path / TOKENIZER_FILE}

    def image(self, frame: np.ndarray) -> np.ndarray:
        c = self.config
        x = smallest_max_size(np.ascontiguousarray(frame), c.image_size)
        return smallest_max_size(np.ascontiguousarray(center_crop(x, c.crop_fraction)), c.image_size)

    def augment(self, frames: list[np.ndarray]) -> list[np.ndarray]:
        """The training transform (albumentations ReplayCompose: shortest edge, random crop, shortest edge, colour
        jitter in a random order), drawn for the first frame and replayed on the others, from Python's and NumPy's
        global RNGs in its order: Compose's `random() < p`, the sizes, the crop offsets, the four factors, the order's seed."""
        c, s = self.config, self.config.color_jitter
        random.random()
        random.choice([c.image_size])  # SmallestMaxSize draws its size from the list [max_size]
        first = smallest_max_size(np.ascontiguousarray(frames[0]), c.image_size)
        (h, w), (ch, cw) = first.shape[:2], crop_size(first, c.crop_fraction)
        y = np.random.randint(0, h - ch + 1) if h > ch else 0
        x = np.random.randint(0, w - cw + 1) if w > cw else 0
        random.choice([c.image_size])
        factors = [random.uniform(max(0.0, 1 - v), 1 + v) for v in s[:3]] + [random.uniform(-s[3], s[3])]
        order = [0, 1, 2, 3]
        np.random.RandomState(random.randint(0, (1 << 32) - 1)).shuffle(order)
        out = []
        for frame in frames:
            img = smallest_max_size(np.ascontiguousarray(frame), c.image_size)
            img = smallest_max_size(np.ascontiguousarray(img[y : y + ch, x : x + cw]), c.image_size)
            for i in order:
                img = jitter(img, i, factors[i])
            out.append(img)
        return out

    def text(self, task: str) -> str:
        return re.sub(r"[^\w\s]", "", task.lower()) if self.config.formalize_language else task

    def prompt(self, num_image_tokens: list[int], text: str) -> str:
        images = "".join(f"<|vision_start|>{'<|image_pad|>' * n}<|vision_end|>" for n in num_image_tokens)
        return f"<|im_start|>user\n{images}{text}<|im_end|>\n"

    @staticmethod
    def normalize(x: np.ndarray, lo: tuple[float, ...], hi: tuple[float, ...]) -> np.ndarray:
        """float32 [..., D] -> (x - lo) / (hi - lo) in float64 stored in float32, `2 x - 1` and clipped in float32."""
        out = np.zeros(x.shape, dtype=np.float32)
        out[:] = (x - np.array(lo)) / (np.array(hi) - np.array(lo))
        return np.clip(2 * out - 1, -1.0, 1.0)

    def __call__(self, samples: list[dict[str, Any]], mode: Literal["train", "infer"]) -> dict[str, Any]:
        """Training: per sample the state dropout draw (Python's RNG: zeros instead of the normalized state), the
        augmentation, the action targets [action_horizon, max_action_dim] (normalized, clipped, zero-padded) and
        their mask (1 on the first `chunk` steps' `action_dim` values that are not past the episode end; those steps
        repeat the last valid one: their loader only samples full chunks)."""
        c, h, train = self.config, self.config.head, mode == "train"
        merge = c.backbone.vision.spatial_merge_size**2
        pixels, grids, ids, states, actions, masks = [], [], [], [], [], []
        for s in samples:
            state = s["observation.state"][-1:].float().cpu().numpy()
            drop = train and c.state_dropout_prob > 0 and random.random() < c.state_dropout_prob
            state = np.zeros_like(state) if drop else self.normalize(state, c.state_min, c.state_max)
            states.append(np.concatenate([state, np.zeros((1, h.max_state_dim - c.state_dim), np.float32)], -1))
            views = [s[f"observation.images.{cam}"][-1].cpu().numpy() for cam in c.cameras]
            frames = self.augment(views) if train else [self.image(v) for v in views]
            counts = []
            for frame in frames:
                patches, grid = self.vlm.pixel_values(torch.from_numpy(frame))
                pixels.append(patches)
                grids.append(grid)
                counts.append(int(np.prod(grid)) // merge)
            ids.append(
                self.vlm.tokenizer.encode(self.prompt(counts, self.text(s["task"])), add_special_tokens=False).ids
            )
            if train:
                a = np.zeros((h.action_horizon, h.max_action_dim), np.float32)
                a[: c.chunk, : c.action_dim] = self.normalize(target_actions(s).numpy(), c.action_min, c.action_max)
                m = np.zeros_like(a)
                m[: c.chunk, : c.action_dim] = (~s["action.is_pad"].numpy())[:, None]
                actions.append(a)
                masks.append(m)
        n, pad = max(len(x) for x in ids), c.backbone.token_ids.endoftext
        out = {
            "input_ids": torch.tensor([[pad] * (n - len(x)) + x for x in ids]),
            "attention_mask": torch.tensor([[0] * (n - len(x)) + [1] * len(x) for x in ids]),
            "pixel_values": torch.cat(pixels),
            "image_grid_thw": torch.tensor(grids),
            "state": torch.from_numpy(np.stack(states)),
            "embodiment_id": torch.full((len(samples),), c.embodiment_id),
        }
        if train:
            out |= {"action": torch.from_numpy(np.stack(actions)), "action_mask": torch.from_numpy(np.stack(masks))}
        return out

    def postprocess_actions(self, actions: torch.Tensor, samples: list[dict[str, Any]]) -> torch.Tensor:
        c = self.config
        a = actions.detach().float().cpu().numpy()[:, : c.chunk, : c.action_dim]
        lo, hi = np.array(c.action_min), np.array(c.action_max)
        a = (np.clip(a, -1.0, 1.0) + 1.0) / 2.0 * (hi - lo) + lo
        return torch.from_numpy(a.astype(np.float32))
