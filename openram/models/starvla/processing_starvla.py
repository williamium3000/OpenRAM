"""StarVLA processor (docs/models/starvla.md): LIBERO samples -> the Qwen3-VL inputs QwenOFT builds, and the model's
normalized chunks -> canonical LIBERO actions as StarVLA's LIBERO client computes them.

Images: each camera's frame (uint8, already rotated 180 degrees as the client does) resized to `image_size`: at
inference with cv2 INTER_AREA (the LIBERO client's `_resize_image`; cv2 4.11 in both the client env and ours), in
training with PIL's default (bicubic) `Image.resize` (the reference dataloader, gr00t_lerobot/datasets.py) - a train /
eval difference of the reference, kept. Then the backbone's processor (Qwen3-VL / Qwen2.5-VL). Prompt: `config.prompt(task)`. Training targets:
min_max-normalized actions where `action_mask` (in float64, as the reference), rounded to float16 (the dataloader's
`astype(np.float16)`) and back to float32 (QwenOFT's `torch.tensor(..., dtype=pred_actions.dtype)`); padded steps
(past the episode end) as `config.action_padding`: the last valid step or zeros, before normalization.
WanOFT (`WanWMConfig`): the resized views as video frames, each resized to the world model's `width` x `height` with
PIL lanczos and scaled to [-1, 1] in float32 (diffusers' `VideoProcessor.preprocess_video`), and the instruction's
UMT5 ids / mask (no cleaning, padded to `text_len`).
Actions out (the client, in numpy): clip to [-1, 1], gripper to 0 / 1 at 0.5, un-normalize in float64 where the mask
is set, cast to float32 = canonical LIBERO actions (gripper 1 = open, as the IPEC data); the client's last step, gripper
1 -> -1 and 0 -> +1, is the env's `env_action` (openram/envs/libero.py).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
from PIL import Image
from tokenizers import Tokenizer

from openram.data.stats import NormStats
from openram.models.backbone.qwen2_5_vl import Qwen2_5VLConfig, Qwen2_5VLProcessor
from openram.models.backbone.qwen3_vl import Qwen3VLProcessor
from openram.models.backbone.wan.text_encoder import WanTokenizer
from openram.models.starvla.configuration_starvla import CosmosWMConfig, FASTHeadConfig, StarVLAConfig, WanWMConfig
from openram.processing_utils import PolicyProcessor

TOKENIZER_FILE = "tokenizer.json"
FAST_TOKENIZER_FILE = "fast_tokenizer.json"


# Copied from openram/models/vla0/processing_vla0.py VLA0Processor.target_actions
def target_actions(sample: dict[str, Any]) -> torch.Tensor:
    a, pad = sample["action"].float(), sample["action.is_pad"]
    last = int((~pad).nonzero().max())
    return torch.where(pad[:, None], a[last], a)


# Copied from physical-intelligence/fast (Apache-2.0) processing_action_tokenizer.py UniversalActionProcessor, with the
# loaded tokenizer's `PreTrainedTokenizerFast.decode` (transformers 4.57.0 tokenization_utils_base.py
# clean_up_tokenization: its tokenizer_config.json sets clean_up_tokenization_spaces, which edits the decoded
# characters too).
class FASTTokenizer:
    """Action chunks [B, T, D] <-> FAST token ids (DCT over time, x scale, rounded, shifted, BPE)."""

    def __init__(self, tokenizer_file: str | Path, c: FASTHeadConfig, chunk: int, action_dim: int):
        self.bpe = Tokenizer.from_file(str(tokenizer_file))
        self.c, self.chunk, self.action_dim = c, chunk, action_dim
        got = {"vocab_size": self.bpe.get_vocab_size()}
        meta = Path(tokenizer_file).with_name("processor_config.json")
        m = json.loads(meta.read_text()) if meta.exists() else {}
        if m.get("processor_class") == "UniversalActionProcessor":  # the released FAST folder's
            got |= {"scale": float(m["scale"]), "min_token": m["min_token"]}
        want = {"vocab_size": c.vocab_size, "scale": c.scale, "min_token": c.min_token}
        if any(want[k] != v for k, v in got.items()):
            raise ValueError(f"{tokenizer_file}: FAST tokenizer {got} != the config's {want}")

    def encode(self, chunks: np.ndarray) -> list[list[int]]:
        from scipy.fft import dct

        coeff = np.around(np.asarray(dct(chunks, axis=1, norm="ortho")) * self.c.scale)
        strings = ["".join(map(chr, np.maximum(e.flatten() - self.c.min_token, 0).astype(int))) for e in coeff]
        return [self.bpe.encode(x).ids for x in strings]

    def decode(self, tokens: list[list[int]]) -> np.ndarray:
        """[B, T, D] float64; an undecodable sequence (wrong length) gives the zero chunk, as the reference."""
        from scipy.fft import idct

        out = []
        for ids in tokens:
            text = self.bpe.decode(ids, skip_special_tokens=False)
            for a, b in ((" .", "."), (" ?", "?"), (" !", "!"), (" ,", ","), (" ' ", "'"), (" n't", "n't"),
                         (" 'm", "'m"), (" 's", "'s"), (" 've", "'ve"), (" 're", "'re")):  # fmt: skip
                text = text.replace(a, b)
            coeff = np.array(list(map(ord, text))) + self.c.min_token
            if coeff.size != self.chunk * self.action_dim:
                coeff = np.zeros((self.chunk, self.action_dim))
            out.append(idct(coeff.reshape(-1, self.action_dim) / self.c.scale, axis=0, norm="ortho"))
        return np.stack(out)


class StarVLAProcessor(PolicyProcessor):
    config_class = StarVLAConfig
    config: StarVLAConfig

    def __init__(
        self,
        config: StarVLAConfig,
        stats: NormStats | None = None,
        *,
        tokenizer_file: str | Path,
        fast_tokenizer_file: str | Path | None = None,
    ):
        super().__init__(config, stats)
        self.tokenizer_file = Path(tokenizer_file)
        self.fast_tokenizer_file = None if fast_tokenizer_file is None else Path(fast_tokenizer_file)
        self.fast = (
            None
            if self.fast_tokenizer_file is None
            else FASTTokenizer(self.fast_tokenizer_file, config.fast, config.chunk, config.action_dim)
        )
        if config.head == "fast" and self.fast is None:
            raise ValueError("QwenFast needs the FAST tokenizer (fast_tokenizer_file)")
        b = config.backbone
        if isinstance(b, (WanWMConfig, CosmosWMConfig)):  # UMT5's / T5's tokenizer.json, transformers' padding
            self.wan_tokenizer = WanTokenizer(tokenizer_file, b.text_len, clean=False)
            return
        self.vlm = (
            Qwen2_5VLProcessor(tokenizer_file, b)
            if isinstance(b, Qwen2_5VLConfig)
            else Qwen3VLProcessor(tokenizer_file, b)
        )
        self.action_token_id = self.vlm.tokenizer.encode(config.action_token, add_special_tokens=False).ids[0]

    def save_extra(self, save_directory: Path) -> None:
        (save_directory / TOKENIZER_FILE).write_bytes(self.tokenizer_file.read_bytes())
        if self.fast_tokenizer_file is not None:
            (save_directory / FAST_TOKENIZER_FILE).write_bytes(self.fast_tokenizer_file.read_bytes())

    @classmethod
    def load_extra_kwargs(cls, path: Path) -> dict[str, Any]:
        fast = path / FAST_TOKENIZER_FILE
        return {"tokenizer_file": path / TOKENIZER_FILE, "fast_tokenizer_file": fast if fast.exists() else None}

    def resize(self, frame: torch.Tensor, train: bool = False) -> torch.Tensor:
        s = self.config.image_size
        if train:
            return torch.from_numpy(np.array(Image.fromarray(frame.numpy()).resize((s, s))))
        import cv2

        return torch.from_numpy(cv2.resize(frame.numpy(), (s, s), interpolation=cv2.INTER_AREA))

    def video(self, views: list[torch.Tensor]) -> torch.Tensor:
        """The views (uint8 [H, W, 3]) as one video [3, T, height, width] in [-1, 1] (float32), as diffusers 0.37.1's
        `VideoProcessor.preprocess_video` makes it of PIL images."""
        b = self.config.backbone
        assert isinstance(b, (WanWMConfig, CosmosWMConfig))
        frames = [
            Image.fromarray(v.numpy()).resize((b.width, b.height), resample=Image.Resampling.LANCZOS) for v in views
        ]
        x = torch.from_numpy(np.stack([np.array(f).astype(np.float32) / 255.0 for f in frames]).transpose(0, 3, 1, 2))
        return (2.0 * x - 1.0).permute(1, 0, 2, 3)

    def target_actions(self, sample: dict[str, Any]) -> torch.Tensor:
        if self.config.action_padding == "first_last":
            return target_actions(sample)
        return torch.where(sample["action.is_pad"][:, None], 0.0, sample["action"].float())

    def normalize(self, actions: torch.Tensor) -> torch.Tensor:
        """float64, as the reference's StateActionTransform: its statistics are float32 tensors cast to the data's
        float64."""
        lo, hi = (torch.tensor(v).double() for v in (self.config.action_min, self.config.action_max))
        mask, x = torch.tensor(self.config.action_mask), actions.double()
        return torch.where(mask, 2 * ((x - lo) / (hi - lo)) - 1, x)

    def __call__(self, samples: list[dict[str, Any]], mode: Literal["train", "infer"]) -> dict[str, Any]:
        train = mode == "train"
        images = [
            [self.resize(s[f"observation.images.{c}"][-1].cpu(), train) for c in self.config.cameras] for s in samples
        ]
        texts = [self.config.prompt(s["task"]) for s in samples]
        # numpy's float64 -> float16 rounds once (torch's goes through float32)
        half = (
            np.stack([self.normalize(self.target_actions(s)).numpy().astype(np.float16) for s in samples])
            if train
            else None
        )
        if isinstance(self.config.backbone, (WanWMConfig, CosmosWMConfig)):
            ids, mask = self.wan_tokenizer(texts)
            out = {"video": torch.stack([self.video(views) for views in images]), "text_ids": ids, "text_mask": mask}
            if half is not None:
                out["actions"] = torch.from_numpy(half).float()
            return out
        if self.config.head == "fast":
            assert self.fast is not None
            answers = None
            if half is not None:  # the chunk's FAST tokens as <robot_action_i> text (the float16 targets, as theirs)
                answers = ["".join(f"<robot_action_{t}>" for t in ids) for ids in self.fast.encode(half)]
            out: dict[str, Any] = self.vlm(images, texts, answers)
            if half is not None:
                out["labels"] = self.labels(out["input_ids"])
            return out
        out = self.vlm(images, texts)
        out["action_token_id"] = torch.full((len(samples),), self.action_token_id)  # per sample: batch-first
        if half is not None:
            out["actions"] = torch.from_numpy(half).float()
        return out

    def labels(self, input_ids: torch.Tensor) -> torch.Tensor:
        """QwenFast's labels (`build_qwenvl_inputs`): the ids from the first action token on (the answer, its
        <|im_end|> and the generation prompt that follows), padding -100."""
        f, b = self.config.fast, self.config.backbone
        assert not isinstance(b, (WanWMConfig, CosmosWMConfig))
        labels = input_ids.clone()
        is_action = (labels >= f.action_token_min) & (labels < f.action_token_min + f.vocab_size)
        for row, act in zip(labels, is_action, strict=True):
            first = act.nonzero()
            row[: int(first[0]) if len(first) else len(row)] = -100
        labels[labels == b.token_ids.endoftext] = -100
        return labels

    def decode_fast(self, ids: torch.Tensor) -> np.ndarray:
        """QwenFast's generated ids [B, n] -> the normalized chunks [B, chunk, A] (float64): its action tokens in
        order, minus the first action token's id, FAST-decoded."""
        assert self.fast is not None
        f = self.config.fast
        rows = [[t - f.action_token_min for t in r.tolist() if f.action_token_min <= t < f.action_token_min + f.vocab_size]
                for r in ids]  # fmt: skip
        return self.fast.decode(rows)

    def postprocess_actions(self, actions: torch.Tensor, samples: list[dict[str, Any]]) -> torch.Tensor:
        """The client's math, in numpy: the model's float32 chunk (QwenFast: its float64 decoded chunk) clipped, the
        gripper thresholded, un-normalized in float64 where masked, cast to float32."""
        x = self.decode_fast(actions) if self.config.head == "fast" else actions.detach().float().cpu().numpy()
        a = np.clip(x, -1, 1)
        g = len(self.config.action_mask) - 1
        a[..., g] = np.where(a[..., g] < 0.5, 0, 1)
        lo, hi = np.array(self.config.action_min), np.array(self.config.action_max)
        a = np.where(np.array(self.config.action_mask), 0.5 * (a + 1) * (hi - lo) + lo, a)
        return torch.from_numpy(a.astype(np.float32))
