"""A tiny VLA-0 setup for CPU tests: a byte-level tokenizer with Qwen2's pre-tokenizer and no merges (every character
is one token, as digits and spaces are in Qwen2's real vocabulary) plus Qwen2.5-VL's special tokens, a tiny config,
and LIBERO-like samples (16x16 frames cropped to 8x8, actions in the LIBERO range with a +-1 gripper)."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import torch
from tokenizers import AddedToken, Regex, Tokenizer, decoders, pre_tokenizers
from tokenizers.models import BPE

from openram.models.backbone.qwen2_5_vl import Qwen2_5VLTextConfig, Qwen2_5VLVisionConfig
from openram.models.vla0.configuration_vla0 import TokenIds, VLA0Config

# Qwen2's pre-tokenizer split (digits one by one, a space before a letter run kept with it)
PRETOKENIZE_REGEX = r"""(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"""
SPECIALS = ("<|endoftext|>", "<|im_start|>", "<|im_end|>", "<|vision_start|>", "<|vision_end|>", "<|image_pad|>")
TASKS = ("put the bowl on the plate", "open the top drawer", "turn on the stove", "pick up the ketchup")


def tiny_tokenizer(path: Path) -> Path:
    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    tok = Tokenizer(BPE(vocab={c: i for i, c in enumerate(alphabet)}, merges=[]))
    tok.pre_tokenizer = pre_tokenizers.Sequence(  # type: ignore[assignment]
        [
            pre_tokenizers.Split(Regex(PRETOKENIZE_REGEX), behavior="isolated", invert=False),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    tok.decoder = decoders.ByteLevel()  # type: ignore[assignment]
    tok.add_special_tokens([AddedToken(t, special=True, normalized=False) for t in SPECIALS])
    file = path / "tokenizer.json"
    tok.save(str(file))
    return file


def tiny_config(tokenizer_file: Path, **kw) -> VLA0Config:
    tok = Tokenizer.from_file(str(tokenizer_file))

    def tid(s: str) -> int:
        i = tok.token_to_id(s)
        assert i is not None
        return i

    config = VLA0Config(
        text=Qwen2_5VLTextConfig(
            vocab_size=tok.get_vocab_size() + 2,
            hidden_size=32,
            intermediate_size=64,
            num_layers=2,
            num_heads=4,
            num_kv_heads=2,
            mrope_section=(2, 1, 1),
        ),
        vision=Qwen2_5VLVisionConfig(
            depth=2,
            hidden_size=16,
            intermediate_size=32,
            num_heads=2,
            patch_size=2,
            window_size=8,
            fullatt_blocks=(1,),
            out_hidden_size=32,
        ),
        token_ids=TokenIds(
            endoftext=tid("<|endoftext|>"),
            im_end=tid("<|im_end|>"),
            vision_start=tid("<|vision_start|>"),
            image_pad=tid("<|image_pad|>"),
            question_mark=tid("?"),
            digits=tuple(tid(str(i)) for i in range(10)),
            space=tid("Ġ"),
        ),
        horizon=2,
        frame_size=16,
        crop_size=8,
        max_new_tokens=80,
        ensemble=1,
        mask_max_fraction=0.0,  # the common tests read the targets back from the labels
    )
    return dataclasses.replace(config, **kw)


def make_samples(config: VLA0Config, n: int, seed: int = 0) -> list[dict]:
    """Canonical LIBERO samples; every other one has its last step padded (the data layer repeats the last valid
    step there)."""
    g = torch.Generator().manual_seed(seed)
    lo, hi = torch.tensor(config.action_min), torch.tensor(config.action_max)
    samples = []
    for i in range(n):
        action = lo + (hi - lo) * torch.rand(config.horizon, config.action_dim, generator=g)
        action[:, -1] = torch.where(action[:, -1] > 0, 1.0, -1.0)
        pad = torch.arange(config.horizon) >= config.horizon - (i % 2)
        action[pad] = action[~pad][-1]
        f = config.frame_size
        samples.append(
            {
                "observation.images.image": torch.randint(0, 256, (1, f, f, 3), generator=g, dtype=torch.uint8),
                "observation.images.wrist_image": torch.randint(0, 256, (1, f, f, 3), generator=g, dtype=torch.uint8),
                "observation.state": torch.randn(1, 8, generator=g),
                "observation.state_dim_mask": torch.ones(8, dtype=torch.bool),
                "observation.is_pad": torch.zeros(1, dtype=torch.bool),
                "action": action,
                "action.is_pad": pad,
                "action.dim_mask": torch.ones(config.action_dim, dtype=torch.bool),
                "has_action": True,
                "task": TASKS[i % len(TASKS)],
                "embodiment": "libero",
            }
        )
    return samples


def stateful(config: VLA0Config, **kw) -> VLA0Config:
    return dataclasses.replace(config, ensemble=config.horizon, **kw)
