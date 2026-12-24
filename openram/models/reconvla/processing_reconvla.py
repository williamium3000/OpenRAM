# Ported from ReconVLA (github.com/OpenHelix-Team/ReconVLA @047ccd9, MIT): reconvla/{action_tokenizer.py, train_vla.py
# (format_source_data, preprocess_qwen_2_vla, mask_qwen_labels, LazySupervisedDataset), serve/flask_server.py
# (compose_robot_input), scripts/helper/calvin_json.py, recon/mm_utils.py (tokenizer_image_token)}; and transformers
# 4.43.1 (Apache-2.0) SiglipImageProcessor.preprocess with the so400m-patch14-384 preprocessor_config.
"""ReconVLA processor: canonical CALVIN samples -> prompt ids (with the image slot) + SigLIP pixels, op for op as the
reference's training data (train) and eval server (infer).

- Values (proprio, actions) -> ids: clip to [-1, 1], `np.digitize` on `linspace(-1, 1, n_bins)` (float64), id = base
  vocab size - bin. Proprio is first normalized (x - mean) / (std + 1e-5) / 3 in float64 (the env's float64 robot_obs).
- The reference does not put those ids in the prompt directly: it decodes them to text, builds the prompt string,
  tokenizes it, then overwrites, by position, the 15 ids before the first " ASSISTANT" token with the proprio ids and,
  in training, the ids between the last ":" and the final token with the action ids (positions taken before the first
  splice). That is reproduced as is: when the decoded text does not re-tokenize to the same number of ids, the
  reference's prompt shifts, and so does ours.
- Image: one square composite, the top camera resized (PIL LANCZOS) over the bottom one; training reproduces
  calvin_json.py (rows 173 / 161, JPEG round trip), inference the eval server (167 / 167). Then SigLIP's preprocessing:
  PIL bicubic to 384, uint8 * (1 / 255) in float64 -> float32, (x - 0.5) / 0.5 in float32.
- Training target: the same composite with the gaze crop (canonical camera `gaze`) on top.
- Model-space actions are bin indices into the 255 bin centers (float32; -1 = no value generated, which the reference
  client fills with 0.0); `postprocess_actions` returns the float64 bin centers the reference sends to the simulator.
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
from PIL import Image
from tokenizers import Tokenizer

from openram.data.stats import NormStats
from openram.models.reconvla.configuration_reconvla import ReconVLAConfig
from openram.processing_utils import PolicyProcessor

IMAGE_TOKEN = -200  # placeholder the model replaces by the image tokens (recon/constants.py IMAGE_TOKEN_INDEX)
IGNORE_INDEX = -100
TOKENIZER_NAME = "tokenizer.json"


class ReconVLAProcessor(PolicyProcessor):
    config_class = ReconVLAConfig
    config: ReconVLAConfig

    def __init__(self, config: ReconVLAConfig, stats: NormStats | None = None, *, tokenizer_file: str | Path):
        super().__init__(config, stats)  # the proprio statistics are part of the config (float64, as the reference)
        self.tokenizer = Tokenizer.from_file(str(tokenizer_file))
        self.bins = np.linspace(-1, 1, config.n_bins)
        self.bin_centers = (self.bins[:-1] + self.bins[1:]) / 2.0

    # ---- values <-> ids ----------------------------------------------------------------------
    def value_ids(self, x: np.ndarray) -> list[int]:
        """`ActionTokenizer.__call__` on a float64 vector."""
        bins = np.digitize(np.clip(x, a_min=-1.0, a_max=1.0), self.bins)
        return [int(i) for i in self.config.tokenizer_vocab_size - bins]

    def state_ids(self, state: np.ndarray) -> list[int]:
        """`encode_robot_obs`: normalize with the statistics.yaml mean / std, divide by 3, tokenize."""
        c = self.config
        x = (np.asarray(state, dtype=np.float64) - np.array(c.state_mean)) / (np.array(c.state_std) + 1e-5)
        return self.value_ids(x / 3.0)

    # ---- prompt ------------------------------------------------------------------------------
    def _tokenize(self, prompt: str) -> list[int]:
        """`tokenizer_image_token`: each `<image>`-separated chunk tokenized on its own, joined by IMAGE_TOKEN."""
        chunks = [self.tokenizer.encode(chunk).ids for chunk in prompt.split("<image>")]
        ids = chunks[0]
        for chunk in chunks[1:]:
            ids = [*ids, IMAGE_TOKEN, *chunk]
        return ids

    def prompt(self, task: str, state: np.ndarray, actions: np.ndarray | None) -> tuple[list[int], list[int] | None]:
        """Prompt ids (and labels when `actions` is given), spliced as `preprocess_qwen_2_vla` / the server do."""
        c = self.config
        obs = self.state_ids(state)
        instruction = f"{task}\n<image>\n{task}\n{self.tokenizer.decode(obs, skip_special_tokens=False)}"
        text = f"{c.system} USER: {instruction} ASSISTANT:"
        act = None
        if actions is not None:
            act = self.value_ids(np.asarray(actions, dtype=np.float64).reshape(-1))
            text += f" {self.tokenizer.decode(act, skip_special_tokens=False)}{c.im_end}"
        ids = self._tokenize(text)
        assistant = [i for i, t in enumerate(ids) if t == c.assistant_token_id]
        colons = [i for i, t in enumerate(ids) if t == c.colon_token_id]
        last = len(ids) - 1
        if assistant:
            start = max(assistant[0] - c.state_dim, 0)
            ids = ids[:start] + obs + ids[assistant[0] :]
        if act is None:
            return ids, None
        if colons and colons[-1] + 1 < last:  # positions from before the proprio splice, as the reference
            ids = ids[: colons[-1] + 1] + act + ids[last:]
        last_colon = max(i for i, t in enumerate(ids) if t == c.colon_token_id)
        return ids, [IGNORE_INDEX] * (last_colon + 1) + ids[last_colon + 1 :]

    # ---- images ------------------------------------------------------------------------------
    @staticmethod
    def resize(img: Image.Image, size: tuple[int, int], resample: Image.Resampling) -> Image.Image:
        """`img.resize(size, resample)` as the reference's Pillow 10.4 computes it: the horizontal pass, then the
        vertical one. Pillow >= 11 runs the vertical pass first when the height shrinks much more than the width (the
        200 -> 334 x 167 static camera), which rounds the intermediate image differently."""
        return img.resize((size[0], img.height), resample).resize(size, resample)

    def composite(self, top: np.ndarray, bottom: np.ndarray, rows: tuple[int, int]) -> Image.Image:
        s = self.config.composite_size
        img = Image.new("RGB", (s, s))
        img.paste(self.resize(Image.fromarray(top), (s, rows[0]), Image.Resampling.LANCZOS), (0, 0))
        img.paste(self.resize(Image.fromarray(bottom), (s, rows[1]), Image.Resampling.LANCZOS), (0, rows[0]))
        return img

    def jpeg(self, img: Image.Image) -> Image.Image:
        """The training images went through a JPEG file (calvin_json.py `save`, then `Image.open(...).convert`)."""
        buf = io.BytesIO()
        img.save(buf, format="JPEG")  # PIL defaults, as `save("<name>.jpg")`
        return Image.open(io.BytesIO(buf.getvalue())).convert("RGB")

    def pixel_values(self, img: Image.Image) -> torch.Tensor:
        """`SiglipImageProcessor.preprocess` -> float32 [3, size, size]."""
        size = self.config.vision.image_size
        x = np.array(self.resize(img, (size, size), Image.Resampling.BICUBIC))
        x = (x * 0.00392156862745098).astype(np.float32)  # rescale_factor, in float64 then cast
        x = (x - np.array([0.5] * 3, dtype=np.float32)) / np.array([0.5] * 3, dtype=np.float32)
        return torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1)))

    # ---- batching ----------------------------------------------------------------------------
    def __call__(self, samples: list[dict[str, Any]], mode: Literal["train", "infer"]) -> dict[str, torch.Tensor]:
        c = self.config
        top, bottom = c.cameras
        ids, labels, pixels, targets = [], [], [], []
        for s in samples:
            frames = {cam: s[f"observation.images.{cam}"][-1].numpy() for cam in c.cameras}
            state = s["observation.state"][-1].numpy()
            if mode == "infer":
                ids.append(self.prompt(s["task"], state, None)[0])
                pixels.append(self.pixel_values(self.composite(frames[top], frames[bottom], c.infer_rows)))
                continue
            # Steps past the end of the language window repeat its last action (calvin_json.py `pad_action`).
            last = int((~s["action.is_pad"]).nonzero().max())
            actions = s["action"].numpy().astype(np.float64)
            actions[last + 1 :] = actions[last]
            i, lab = self.prompt(s["task"], state, actions)
            ids.append(i)
            labels.append(lab)
            pixels.append(self.pixel_values(self.jpeg(self.composite(frames[top], frames[bottom], c.train_rows))))
            gaze = s[f"observation.images.{c.gaze_camera}"][-1].numpy()
            targets.append(self.pixel_values(self.jpeg(self.composite(gaze, frames[bottom], c.train_rows))))
        width = max(len(i) for i in ids)
        out = {
            "input_ids": torch.tensor([i + [c.pad_token_id] * (width - len(i)) for i in ids]),
            "attention_mask": torch.tensor([[True] * len(i) + [False] * (width - len(i)) for i in ids]),
            "pixel_values": torch.stack(pixels),
        }
        if mode == "infer":
            return out
        return out | {
            "labels": torch.tensor([lab + [IGNORE_INDEX] * (width - len(lab)) for lab in labels]),
            "target_pixel_values": torch.stack(targets),
        }

    def postprocess_actions(self, actions: torch.Tensor, samples: list[dict[str, Any]]) -> torch.Tensor:
        """Bin indices [B, H, D] (-1: none) -> float64 bin centers (0.0 where none, as the reference client pads)."""
        idx = actions.detach().cpu().long()
        centers = torch.from_numpy(self.bin_centers)[idx.clamp(min=0)]
        return torch.where(idx < 0, 0.0, centers).to(torch.float64)

    def save_extra(self, save_directory: Path) -> None:
        self.tokenizer.save(str(save_directory / TOKENIZER_NAME))

    @classmethod
    def load_extra_kwargs(cls, path: Path) -> dict[str, Any]:
        return {"tokenizer_file": path / TOKENIZER_NAME}
