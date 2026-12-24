"""A tiny VLA-0-Smol setup for CPU tests: a byte-level character tokenizer with SmolVLM2's special tokens (the
processor adds <MASK_ACT> itself, as the reference), a tiny config, and the SmolVLA tiny LIBERO samples."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import torch
from tokenizers import AddedToken, Tokenizer, decoders, pre_tokenizers
from tokenizers.models import BPE

from openram.models.backbone.smolvlm import SmolVLMConfig, SmolVLMTextConfig, SmolVLMVisionConfig
from openram.models.vla0_smol.configuration_vla0_smol import (
    LIBERO_ACTION_MAX,
    LIBERO_ACTION_MIN,
    TokenIds,
    VLA0SmolConfig,
)
from tests.models.vla0.tiny import TASKS

SPECIALS = ("<|im_start|>", "<|im_end|>", "<end_of_utterance>", "<fake_token_around_image>", "<global-img>", "<image>")


def tiny_tokenizer(path: Path) -> Path:
    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    tok = Tokenizer(BPE(vocab={c: i for i, c in enumerate(alphabet)}, merges=[]))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True)  # type: ignore[assignment]
    tok.decoder = decoders.ByteLevel()  # type: ignore[assignment]
    tok.add_special_tokens([AddedToken(t, special=True, normalized=False) for t in SPECIALS])
    file = path / "tokenizer.json"
    tok.save(str(file))
    return file


def tiny_config(tokenizer_file: Path, **kw) -> VLA0SmolConfig:
    tok = Tokenizer.from_file(str(tokenizer_file))

    def tid(s: str) -> int:
        i = tok.token_to_id(s)
        assert i is not None
        return i

    config = VLA0SmolConfig(
        backbone=SmolVLMConfig(
            vision=SmolVLMVisionConfig(
                hidden_size=16, intermediate_size=32, num_layers=2, num_heads=2, image_size=16, patch_size=2
            ),
            text=SmolVLMTextConfig(
                vocab_size=tok.get_vocab_size() + 1,
                hidden_size=32,
                intermediate_size=64,
                num_layers=2,
                num_heads=4,
                num_kv_heads=2,
                head_dim=8,
            ),
            scale_factor=2,
        ),
        token_ids=TokenIds(
            pad=tid("<|im_end|>"),
            end_of_utterance=tid("<end_of_utterance>"),
            fake_around_image=tid("<fake_token_around_image>"),
            global_img=tid("<global-img>"),
            image=tid("<image>"),
            mask_action=tok.get_vocab_size(),  # the processor appends it
        ),
        chunk=2,
        # crop = the sample frames' full 16x16 (no crop variation: the overfit smoke trains and predicts on the same
        # images; the reference's random vs center crop is a deliberate train / eval gap) = the vision grid (no resize)
        crop=16,
        mask_aug=0.0,  # the common tests read the targets back from the training tokens
        mask_skip=0.0,
        max_decoding_steps=64,
    )
    return dataclasses.replace(config, **kw)


def make_samples(n: int, chunk: int, cameras: tuple[str, ...], size: int = 16, seed: int = 0) -> list[dict]:
    """Canonical LIBERO samples; every other one has its last step padded (edge-repeated, as the data pads).
    Actions stay inside the config's min / max (as the dataset the statistics come from): an out-of-range value
    would encode as an out-of-range integer, which decoding clamps (the reference does the same)."""
    g = torch.Generator().manual_seed(seed)
    lo, hi = torch.tensor(LIBERO_ACTION_MIN), torch.tensor(LIBERO_ACTION_MAX)
    out = []
    for i in range(n):
        action = lo + (hi - lo) * torch.rand(chunk, 7, generator=g)
        action[:, -1] = torch.where(action[:, -1] > 0, 1.0, -1.0)
        pad = torch.arange(chunk) >= chunk - (i % 2)
        action[pad] = action[~pad][-1]
        frames = {
            f"observation.images.{c}": torch.randint(0, 256, (1, size, size, 3), generator=g, dtype=torch.uint8)
            for c in cameras
        }
        out.append(frames | {
            "observation.state": torch.randn(1, 8, generator=g) * 0.1,
            "observation.state_dim_mask": torch.ones(8, dtype=torch.bool),
            "observation.is_pad": torch.zeros(1, dtype=torch.bool), "action": action, "action.is_pad": pad,
            "action.dim_mask": torch.ones(7, dtype=torch.bool), "has_action": True,
            "task": TASKS[i % len(TASKS)], "embodiment": "libero",
        })  # fmt: skip
    return out
