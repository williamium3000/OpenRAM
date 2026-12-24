# Image arithmetic copied from transformers 4.57.0 (Apache-2.0): models/qwen2_vl/image_processing_qwen2_vl_fast.py
# (Qwen2VLImageProcessorFast._preprocess), models/qwen2_vl/image_processing_qwen2_vl.py (smart_resize),
# image_processing_utils_fast.py (resize, rescale_and_normalize). The transformers tokenizer is replaced by the
# `tokenizers` package on the checkpoint's tokenizer.json, and the chat template (chat_template.json) is rendered as a
# fixed string for StarVLA's one user turn (`build_qwenvl_inputs`: images, then the text; add_generation_prompt).
"""Qwen3-VL inputs as `Qwen3VLProcessor.apply_chat_template(messages, tokenize=True, padding=True,
add_generation_prompt=True, return_dict=True, return_tensors="pt")` builds them, with left padding.

Per image (uint8 [H, W, 3]): `smart_resize` to multiples of 32 within [min_pixels, max_pixels] (a 224x224 LIBERO view
becomes 256x256: 224^2 < min_pixels 65536), torchvision bicubic antialiased resize of the uint8 tensor, rescale +
normalize fused in float32 as `(x - 127.5) / 127.5` (mean / std divided by the 1/255 rescale factor), the frame
repeated to 2 time steps and cut into 16x16x2 patches in the 2x2-merge order -> [h * w, 1536] with grid (1, h, w).
Text: `<|im_start|>user\\n` + `<|vision_start|><|image_pad|>*n<|vision_end|>` per image (n = h * w / 4) + text +
`<|im_end|>\\n<|im_start|>assistant\\n` (the template adds no system turn).
"""

from __future__ import annotations

import math
from pathlib import Path

import torch
from tokenizers import Tokenizer
from torchvision.transforms.v2 import InterpolationMode
from torchvision.transforms.v2 import functional as TF

from openram.models.backbone.qwen3_vl.configuration_qwen3_vl import Qwen3VLConfig

RESCALE_FACTOR = 1 / 255  # BaseImageProcessorFast.rescale_factor


# Copied from transformers 4.57.0 models/qwen2_vl/image_processing_qwen2_vl.py smart_resize
def smart_resize(height: int, width: int, factor: int, min_pixels: int, max_pixels: int) -> tuple[int, int]:
    """(height, width) rounded to multiples of `factor`, rescaled (aspect kept) into [min_pixels, max_pixels]."""
    if max(height, width) / min(height, width) > 200:
        raise ValueError(
            f"absolute aspect ratio must be smaller than 200, got {max(height, width) / min(height, width)}"
        )
    h_bar = round(height / factor) * factor
    w_bar = round(width / factor) * factor
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = max(factor, math.floor(height / beta / factor) * factor)
        w_bar = max(factor, math.floor(width / beta / factor) * factor)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = math.ceil(height * beta / factor) * factor
        w_bar = math.ceil(width * beta / factor) * factor
    return h_bar, w_bar


class Qwen3VLProcessor:
    def __init__(self, tokenizer_file: str | Path, config: Qwen3VLConfig | None = None):
        self.config = config or Qwen3VLConfig()
        self.tokenizer = Tokenizer.from_file(str(tokenizer_file))

    def pixel_values(self, image: torch.Tensor) -> tuple[torch.Tensor, list[int]]:
        """uint8 [H, W, 3] -> float32 patches [t * h * w, 3 * T * p * p] and the grid [t, h, w]."""
        c, v = self.config, self.config.vision
        p, tp, m = v.patch_size, v.temporal_patch_size, v.spatial_merge_size
        image = image.permute(2, 0, 1).contiguous()  # channels first, as BaseImageProcessorFast._process_image
        height, width = image.shape[-2:]
        resized_height, resized_width = smart_resize(height, width, p * m, c.min_pixels, c.max_pixels)
        # Copied from transformers 4.57.0 image_processing_utils_fast.py BaseImageProcessorFast.resize
        image = TF.resize(
            image[None], [resized_height, resized_width], interpolation=InterpolationMode.BICUBIC, antialias=True
        )
        # Copied from transformers 4.57.0 image_processing_utils_fast.py BaseImageProcessorFast.rescale_and_normalize
        # (_fuse_mean_std_and_rescale_factor: rescale folded into mean / std)
        image_mean = torch.tensor(c.image_mean, device=image.device) * (1.0 / RESCALE_FACTOR)
        image_std = torch.tensor(c.image_std, device=image.device) * (1.0 / RESCALE_FACTOR)
        patches = TF.normalize(image.to(dtype=torch.float32), image_mean, image_std)  # type: ignore[arg-type]
        # Copied from transformers 4.57.0 models/qwen2_vl/image_processing_qwen2_vl_fast.py
        # Qwen2VLImageProcessorFast._preprocess
        patches = patches.unsqueeze(1)  # add a temporal dimension
        if patches.shape[1] % tp != 0:
            repeats = patches[:, -1:].repeat(1, tp - 1, 1, 1, 1)
            patches = torch.cat([patches, repeats], dim=1)
        batch_size, grid_t, channel = patches.shape[:3]
        grid_t = grid_t // tp
        grid_h, grid_w = resized_height // p, resized_width // p
        patches = patches.view(batch_size, grid_t, tp, channel, grid_h // m, m, p, grid_w // m, m, p)
        patches = patches.permute(0, 1, 4, 7, 5, 8, 3, 2, 6, 9)
        flatten_patches = patches.reshape(grid_t * grid_h * grid_w, channel * tp * p * p)
        return flatten_patches, [grid_t, grid_h, grid_w]

    def prompt(self, num_image_tokens: list[int], text: str, answer: str | None = None) -> str:
        """The chat with `add_generation_prompt`; with `answer` an assistant turn first (StarVLA's `solutions`: the
        generation prompt still follows it)."""
        images = "".join(f"<|vision_start|>{'<|image_pad|>' * n}<|vision_end|>" for n in num_image_tokens)
        reply = "" if answer is None else f"<|im_start|>assistant\n{answer}<|im_end|>\n"
        return f"<|im_start|>user\n{images}{text}<|im_end|>\n{reply}<|im_start|>assistant\n"

    def __call__(
        self, images: list[list[torch.Tensor]], texts: list[str], answers: list[str] | None = None
    ) -> dict[str, torch.Tensor]:
        """Per sample a list of uint8 [H, W, 3] images and a text (and an answer) -> input_ids / attention_mask [B, L]
        (int64, left padded with <|endoftext|>, mask 0 there), pixel_values [patches, 1536] float32, image_grid_thw
        [images, 3]."""
        merge = self.config.vision.spatial_merge_size**2
        pixels, grids, ids = [], [], []
        for i, (sample_images, text) in enumerate(zip(images, texts, strict=True)):
            counts = []
            for image in sample_images:
                patches, grid = self.pixel_values(image)
                pixels.append(patches)
                grids.append(grid)
                counts.append(math.prod(grid) // merge)
            answer = None if answers is None else answers[i]
            ids.append(self.tokenizer.encode(self.prompt(counts, text, answer), add_special_tokens=False).ids)
        n, pad = max(len(x) for x in ids), self.config.token_ids.endoftext
        return {
            "input_ids": torch.tensor([[pad] * (n - len(x)) + x for x in ids]),
            "attention_mask": torch.tensor([[0] * (n - len(x)) + [1] * len(x) for x in ids]),
            "pixel_values": torch.cat(pixels),
            "image_grid_thw": torch.tensor(grids),
        }
