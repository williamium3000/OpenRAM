"""SmolVLM port (tiny random config, CPU). The comparison with transformers' own SmolVLM / Idefics3 runs only where
transformers (4.57) is importable (the servers' envs/smolvla_ref and envs/simvla_ref)."""

from __future__ import annotations

import importlib.util

import pytest
import torch

from openram.models.backbone.smolvlm import SmolVLMConfig, SmolVLMModel, SmolVLMTextConfig, SmolVLMVisionConfig
from openram.models.backbone.smolvlm.modeling_smolvlm import Connector

HAS_TRANSFORMERS = importlib.util.find_spec("transformers") is not None

CONFIG = SmolVLMConfig(
    vision=SmolVLMVisionConfig(hidden_size=16, intermediate_size=32, num_layers=2, num_heads=2, image_size=16,
                               patch_size=2),
    text=SmolVLMTextConfig(vocab_size=64, hidden_size=32, intermediate_size=64, num_layers=3, num_heads=4,
                           num_kv_heads=2, head_dim=8, pad_token_id=2),
    scale_factor=2,
)  # fmt: skip


@pytest.fixture(scope="module")
def model() -> SmolVLMModel:
    torch.manual_seed(0)
    return SmolVLMModel(CONFIG).eval()


def test_pixel_shuffle_groups_2x2_patches():
    """Token (i, j) of the shuffled grid holds patches (2i + a, 2j + b), the inner (a, b) loops as in transformers."""
    x = torch.arange(16).float().view(1, 16, 1)  # a 4x4 patch grid, one channel: value = row * 4 + col
    out = Connector(CONFIG).pixel_shuffle(x, 2)
    assert out.shape == (1, 4, 4)
    assert out[0, 0].tolist() == [0, 1, 4, 5] and out[0, 1].tolist() == [2, 3, 6, 7]


def test_shapes(model):
    with torch.no_grad():
        image = model.embed_image(torch.randn(3, 3, 16, 16))  # 8x8 patches -> 16 tokens of the text width
        hidden = model.text_model(torch.randn(2, 5, 32))
    assert image.shape == (3, 16, 32) and hidden.shape == (2, 5, 32)


def test_smaller_images_use_bucketed_positions(model):
    """A 12x12 image (6x6 patches) reads the 8x8 position table at the buckets of i / 6 * (1 - 1e-6)."""
    emb = model.vision_model.embeddings
    with torch.no_grad():
        got = emb(torch.zeros(1, 3, 12, 12)) - emb.patch_embedding(torch.zeros(1, 3, 12, 12)).flatten(2).transpose(
            1, 2
        )
    rows = [int(i / 6 * (1 - 1e-6) * 8) for i in range(6)]
    want = emb.position_embedding.weight[torch.tensor([r * 8 + c for r in rows for c in rows])]
    torch.testing.assert_close(got[0], want)


def test_causal(model):
    x = torch.randn(1, 6, 32)
    with torch.no_grad():
        a, b = model.text_model(x), model.text_model(torch.cat([x[:, :4], torch.randn(1, 2, 32)], dim=1))
    torch.testing.assert_close(a[:, :4], b[:, :4])


def test_left_padded_batch_matches_per_row(model):
    """A left-padded batch with per-row `position_ids` and the padding mask: each row's real tokens equal their
    unpadded forward, and the all-padding query rows come out finite (unmasked) instead of NaN."""
    torch.manual_seed(1)
    full, short = torch.randn(1, 6, 32), torch.randn(1, 3, 32)
    embeds = torch.cat([full, torch.cat([torch.zeros(1, 3, 32), short], dim=1)])
    mask = torch.tensor([[1] * 6, [0, 0, 0, 1, 1, 1]])
    with torch.no_grad():
        batched = model.text_model(embeds, mask, None, 0, (mask.cumsum(dim=-1) - 1).clamp(min=0))
        alone = [model.text_model(full), model.text_model(short)]
    torch.testing.assert_close(batched[0], alone[0][0])
    torch.testing.assert_close(batched[1, 3:], alone[1][0])
    assert not batched.isnan().any()


@pytest.mark.skipif(not HAS_TRANSFORMERS, reason="needs transformers")
@pytest.mark.parametrize("model_type", ["smolvlm", "idefics3"])
def test_matches_transformers(model, model_type):
    """Bit-equal to transformers' `get_image_features` and `text_model(inputs_embeds)` with SDPA (float32, CPU)."""
    import transformers  # pyright: ignore[reportMissingImports]

    v, t = CONFIG.vision, CONFIG.text
    cls = {"smolvlm": transformers.SmolVLMConfig, "idefics3": transformers.Idefics3Config}[model_type]
    hf_config = cls(
        vision_config={"hidden_size": v.hidden_size, "intermediate_size": v.intermediate_size,
                       "num_hidden_layers": v.num_layers, "num_attention_heads": v.num_heads,
                       "image_size": v.image_size, "patch_size": v.patch_size},
        text_config={"model_type": "llama", "vocab_size": t.vocab_size, "hidden_size": t.hidden_size,
                     "intermediate_size": t.intermediate_size, "num_hidden_layers": t.num_layers,
                     "num_attention_heads": t.num_heads, "num_key_value_heads": t.num_kv_heads, "head_dim": t.head_dim,
                     "rope_theta": t.rope_theta, "rms_norm_eps": t.rms_norm_eps, "pad_token_id": t.pad_token_id},
        scale_factor=CONFIG.scale_factor,
    )  # fmt: skip
    hf_config._attn_implementation = "sdpa"
    hf_config.vision_config._attn_implementation = "sdpa"
    hf_config.text_config._attn_implementation = "sdpa"
    auto = transformers.AutoModelForImageTextToText.from_config(hf_config).eval()
    auto.model.load_state_dict(model.state_dict(), strict=True)
    pixels, embeds = torch.randn(2, 3, 16, 16), torch.randn(2, 7, 32)
    with torch.no_grad():
        want_image = auto.model.connector(auto.model.vision_model(pixel_values=pixels).last_hidden_state)
        want_text = auto.model.text_model(inputs_embeds=embeds, attention_mask=torch.ones(2, 7, dtype=torch.long))
        assert torch.equal(model.embed_image(pixels), want_image)
        assert torch.equal(model.text_model(embeds), want_text.last_hidden_state)
