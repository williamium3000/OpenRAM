"""A tiny ReconVLA setup for CPU tests: a byte-level BPE tokenizer built as Qwen2's (" ASS" and ":" pieces, value
tokens at the top of the base vocabulary, the three special tokens after it), a tiny config and CALVIN-like samples."""

from __future__ import annotations

import string
from pathlib import Path

import torch
from tokenizers import AddedToken, Regex, Tokenizer, decoders, normalizers, pre_tokenizers, processors
from tokenizers.models import BPE

from openram.models.backbone.flux1.autoencoder import AutoEncoderConfig
from openram.models.reconvla.configuration_reconvla import DenoiserConfig, LLMConfig, ReconVLAConfig, VisionConfig
from openram.models.reconvla.convert_reconvla_checkpoint import PRETOKENIZE_REGEX

N_BINS = 16
SPECIALS = ("<|endoftext|>", "<|im_start|>", "<|im_end|>")


def tiny_tokenizer(path: Path) -> Path:
    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    vocab = {c: i for i, c in enumerate(alphabet)}
    merges = [("Ġ", "A"), ("ĠA", "S"), ("ĠAS", "S")]
    merges += [(a, b) for a in string.ascii_lowercase for b in string.ascii_lowercase][: N_BINS + 4]
    for a, b in merges:
        vocab[a + b] = len(vocab)
    tok = Tokenizer(BPE(vocab=vocab, merges=merges, continuing_subword_prefix="", end_of_word_suffix=""))
    tok.normalizer = normalizers.NFC()  # type: ignore[assignment]
    tok.pre_tokenizer = pre_tokenizers.Sequence(  # type: ignore[assignment]
        [
            pre_tokenizers.Split(Regex(PRETOKENIZE_REGEX), behavior="isolated", invert=False),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    tok.decoder = decoders.ByteLevel()  # type: ignore[assignment]
    tok.post_processor = processors.ByteLevel(trim_offsets=False)  # type: ignore[assignment]
    tok.add_special_tokens([AddedToken(t, special=True, normalized=False) for t in SPECIALS])
    file = path / "tokenizer.json"
    tok.save(str(file))
    return file


def tiny_config(tokenizer_file: Path) -> ReconVLAConfig:
    tok = Tokenizer.from_file(str(tokenizer_file))
    base = tok.get_vocab_size(with_added_tokens=False)
    assistant, colon = tok.token_to_id("ĠASS"), tok.token_to_id(":")
    assert assistant is not None and colon is not None
    return ReconVLAConfig(
        vision=VisionConfig(
            hidden_size=16, intermediate_size=32, num_layers=1, num_heads=2, patch_size=2, image_size=8
        ),
        llm=LLMConfig(
            vocab_size=base + 8,
            hidden_size=32,
            intermediate_size=64,
            num_layers=2,
            num_heads=4,
            num_kv_heads=2,
            max_position_embeddings=512,
        ),
        denoiser=DenoiserConfig(width=16, depth=1, num_heads=2),
        vae=AutoEncoderConfig(block_out_channels=(8, 8), layers_per_block=1, latent_channels=4, norm_num_groups=4),
        composite_size=12,
        train_rows=(7, 5),
        infer_rows=(6, 6),
        n_bins=N_BINS,
        tokenizer_vocab_size=base,
        inference_vocab_size=base + 3,
        pad_token_id=base,
        assistant_token_id=assistant,
        colon_token_id=colon,
        eos_token_ids=(base + 2, base),
        max_new_tokens=40,
    )


def make_samples(config: ReconVLAConfig, n: int, seed: int = 0) -> list[dict]:
    """CALVIN-like training samples: float64 proprio around the statistics, actions in [-1, 1] with a +-1 gripper,
    the last steps of every other sample padded."""
    g = torch.Generator().manual_seed(seed)
    mean, std = (
        torch.tensor(config.state_mean, dtype=torch.float64),
        torch.tensor(config.state_std, dtype=torch.float64),
    )
    samples = []
    for i in range(n):
        action = torch.rand(config.action_horizon, config.action_dim, generator=g, dtype=torch.float64) * 2 - 1
        action[:, -1] = torch.where(action[:, -1] > 0, 1.0, -1.0)
        samples.append(
            {
                "observation.images.static": torch.randint(0, 256, (1, 10, 10, 3), generator=g, dtype=torch.uint8),
                "observation.images.gripper": torch.randint(0, 256, (1, 6, 6, 3), generator=g, dtype=torch.uint8),
                "observation.images.gaze": torch.randint(0, 256, (1, 5, 7, 3), generator=g, dtype=torch.uint8),
                "observation.state": (mean + std * torch.randn(config.state_dim, generator=g, dtype=torch.float64))[
                    None
                ],
                "observation.state_dim_mask": torch.ones(config.state_dim, dtype=torch.bool),
                "observation.is_pad": torch.zeros(1, dtype=torch.bool),
                "action": action,
                "action.is_pad": torch.arange(config.action_horizon) >= config.action_horizon - (i % 2) * 2,
                "action.dim_mask": torch.ones(config.action_dim, dtype=torch.bool),
                "has_action": True,
                "task": ["open the drawer", "push the red block left"][i % 2],
                "embodiment": "calvin",
            }
        )
    return samples
