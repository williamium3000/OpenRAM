"""Tiny SmolVLM-family setup for CPU tests: a tiny SmolVLM (a byte-level tokenizer without merges: one token
per character) and LIBERO-like canonical samples (16x16 frames, raw env actions with a -1 / +1 gripper)."""

from __future__ import annotations

from pathlib import Path

import torch
from tokenizers import AddedToken, Regex, Tokenizer, decoders, pre_tokenizers
from tokenizers.models import BPE

from openram.models.backbone.smolvlm import SmolVLMConfig, SmolVLMTextConfig, SmolVLMVisionConfig

# a GPT2 / Qwen2-style pre-tokenizer split (digits one by one, a space before a letter run kept with it)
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


def tiny_backbone(tokenizer_file: Path) -> SmolVLMConfig:
    vocab = Tokenizer.from_file(str(tokenizer_file)).get_vocab_size()
    return SmolVLMConfig(
        vision=SmolVLMVisionConfig(hidden_size=16, intermediate_size=32, num_layers=2, num_heads=2, image_size=16,
                                   patch_size=2),
        text=SmolVLMTextConfig(vocab_size=vocab, hidden_size=32, intermediate_size=64, num_layers=4, num_heads=4,
                               num_kv_heads=2, head_dim=8),
        scale_factor=2,
    )  # fmt: skip


def make_samples(n: int, horizon: int, cameras: tuple[str, ...], size: int = 16, seed: int = 0) -> list[dict]:
    """Canonical LIBERO samples; every other one has its last two steps padded (edge-repeated, as the data pads)."""
    g = torch.Generator().manual_seed(seed)
    out = []
    for i in range(n):
        action = torch.rand(horizon, 7, generator=g) - 0.5
        action[:, -1] = torch.where(action[:, -1] > 0, 1.0, -1.0)
        pad = torch.arange(horizon) >= horizon - 2 * (i % 2)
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
