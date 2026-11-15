"""Qwen3 text encoder and tokenizer (tiny random encoder, synthetic tokenizer, CPU)."""

import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers

from actionkit.models.backbone.qwen3.text_encoder import Qwen3TextEncoder, Qwen3TextEncoderConfig, Qwen3Tokenizer

TINY = Qwen3TextEncoderConfig(
    vocab_size=50, hidden_size=16, intermediate_size=32, num_heads=4, num_kv_heads=2, head_dim=8, output_layers=(1, 3)
)


@pytest.fixture(scope="module")
def encoder():
    torch.manual_seed(0)
    return Qwen3TextEncoder(TINY).eval()


@torch.no_grad()
def test_encoder_is_causal_and_masks_padded_keys(encoder):
    ids = torch.randint(0, 50, (2, 10), generator=torch.Generator().manual_seed(0))
    mask = torch.tensor([[1] * 10, [1] * 4 + [0] * 6])
    out = encoder(ids, mask)
    assert out.shape == (2, 10, 2 * 16) and len(encoder.layers) == 3
    # hidden_states[0] is the embedding: layer 1's output, then layer 3's, concatenated
    ids2 = ids.clone()
    ids2[:, 6:] = (ids2[:, 6:] + 1) % 50  # later tokens / padding never reach earlier positions
    out2 = encoder(ids2, mask)
    torch.testing.assert_close(out2[:, :6], out[:, :6], rtol=0, atol=0)
    assert not torch.allclose(out2[0, 6:], out[0, 6:])
    # padded keys are masked: without the mask, padded positions of row 1 see more tokens
    unmasked = encoder(ids, torch.ones_like(mask))
    torch.testing.assert_close(unmasked[1, :4], out[1, :4], rtol=0, atol=0)
    assert not torch.allclose(unmasked[1, 5:], out[1, 5:])


def test_state_dict_matches_qwen3_4b_minus_unused_layers():
    # Qwen/Qwen3-4B: 398 tensors = embeddings + 36 x 11 + final norm; layers 27..35 and the norm are not needed.
    with torch.device("meta"):
        sd = Qwen3TextEncoder(Qwen3TextEncoderConfig()).state_dict()
    assert len(sd) == 1 + 27 * 11
    assert sd["embed_tokens.weight"].shape == (151936, 2560)
    assert sd["layers.26.self_attn.k_proj.weight"].shape == (1024, 2560)
    assert sd["layers.26.self_attn.q_norm.weight"].shape == (128,)
    assert sd["layers.0.mlp.gate_proj.weight"].shape == (9728, 2560)


@pytest.fixture
def tokenizer(tmp_path):
    specials = ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<think>", "</think>"]
    words = [*specials, "<unk>", "user", "assistant", "put", "the", "bowl"]
    tok = Tokenizer(models.WordLevel({w: i for i, w in enumerate(words)}, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok.add_special_tokens(specials)
    tok.save(str(tmp_path / "tokenizer.json"))
    return Qwen3Tokenizer(tmp_path / "tokenizer.json", max_len=12)


def test_tokenizer_applies_the_chat_template_and_pads_right(tokenizer):
    ids, mask = tokenizer(["put the bowl", "bowl"])
    # <|im_start|> user put the bowl <|im_end|> <|im_start|> assistant <think> </think>, then <|endoftext|>
    assert ids.tolist() == [[1, 6, 8, 9, 10, 2, 1, 7, 3, 4, 0, 0], [1, 6, 10, 2, 1, 7, 3, 4, 0, 0, 0, 0]]
    assert mask.tolist() == [[1] * 10 + [0] * 2, [1] * 8 + [0] * 4]
    assert ids.dtype == mask.dtype == torch.int64


def test_tokenizer_truncates_on_the_right(tokenizer):
    ids, mask = tokenizer("put the bowl put the bowl")
    assert ids.tolist() == [[1, 6, 8, 9, 10, 8, 9, 10, 2, 1, 7, 3]] and mask.tolist() == [[1] * 12]
