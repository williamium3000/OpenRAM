"""UMT5 text encoder and tokenizer (tiny random encoder, synthetic tokenizer, CPU)."""

import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers, processors

from openram.models.backbone.wan.text_encoder import WanTextEncoder, WanTextEncoderConfig, WanTokenizer


@pytest.fixture(scope="module")
def encoder():
    torch.manual_seed(0)
    cfg = WanTextEncoderConfig(vocab=50, dim=16, dim_attn=16, dim_ffn=32, num_heads=2, num_layers=2, num_buckets=8)
    return WanTextEncoder(cfg).eval()


@torch.no_grad()
def test_encoder_shape_and_mask(encoder):
    ids = torch.randint(0, 50, (2, 10))
    mask = torch.tensor([[1] * 10, [1] * 4 + [0] * 6])
    out = encoder(ids, mask)
    assert out.shape == (2, 10, 16)
    # tokens never attend to padding: changing padded ids leaves the unpadded outputs unchanged
    ids2 = ids.clone()
    ids2[1, 4:] = (ids2[1, 4:] + 1) % 50
    torch.testing.assert_close(encoder(ids2, mask)[1, :4], out[1, :4])
    assert not torch.allclose(encoder(ids2, torch.ones_like(mask))[1, :4], out[1, :4])


def test_state_dict_matches_converted_checkpoint():
    # Wan-Series-Converted-Safetensors/models_t5_umt5-xxl-enc-bf16.safetensors: 242 tensors, keys as-is
    with torch.device("meta"):
        sd = WanTextEncoder(WanTextEncoderConfig()).state_dict()
    assert len(sd) == 242
    assert sd["token_embedding.weight"].shape == (256384, 4096)
    assert sd["blocks.23.pos_embedding.embedding.weight"].shape == (32, 64)
    assert sd["blocks.0.ffn.gate.0.weight"].shape == (10240, 4096)


@pytest.fixture
def tokenizer(tmp_path):
    # T5-like: </s> appended by the post-processor, <pad> = 0
    words = ["<pad>", "</s>", "<unk>", "put", "the", "bowl", "on", "plate", "&"]
    tok = Tokenizer(models.WordLevel({w: i for i, w in enumerate(words)}, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok.post_processor = processors.TemplateProcessing(single="$A </s>", special_tokens=[("</s>", 1)])
    tok.save(str(tmp_path / "tokenizer.json"))
    return WanTokenizer(tmp_path / "tokenizer.json", max_len=6)


def test_tokenizer_pads_and_masks(tokenizer):
    ids, mask = tokenizer(["put the bowl", "on"])
    assert ids.tolist() == [[3, 4, 5, 1, 0, 0], [6, 1, 0, 0, 0, 0]]
    assert mask.tolist() == [[1, 1, 1, 1, 0, 0], [1, 1, 0, 0, 0, 0]]
    assert ids.dtype == mask.dtype == torch.int64


def test_tokenizer_truncates_keeping_eos(tokenizer):
    ids, mask = tokenizer("put the bowl on the plate put the bowl")
    assert ids.tolist() == [[3, 4, 5, 6, 4, 1]]
    assert mask.tolist() == [[1] * 6]


def test_tokenizer_cleans_whitespace_and_html(tokenizer):
    ids, _ = tokenizer("  put\tthe\n\n bowl &amp;amp; ")
    assert ids.tolist() == [[3, 4, 5, 8, 1, 0]]


def test_tokenizer_without_cleaning_keeps_the_text(tokenizer, tmp_path):
    raw = WanTokenizer(tmp_path / "tokenizer.json", max_len=6, clean=False)
    ids, _ = raw("put the bowl &amp;amp;")
    assert ids.tolist() == [[3, 4, 5, 2, 1, 0]]  # (`&amp;amp;` unknown: not unescaped)
