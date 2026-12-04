"""Qwen2.5-VL port (tiny random config, synthetic byte-level tokenizer, CPU / SDPA). The comparison with transformers'
own implementation runs only where transformers (4.57) is importable (e.g. <host>'s envs/starvla_parity); the
bit-exact checks on the real weights: scripts/parity/qwen2_5_vl.py."""

from __future__ import annotations

import dataclasses
import importlib.util
import re

import pytest
import torch
from tokenizers import Tokenizer

from openram.models.backbone.qwen2_5_vl import (
    Qwen2_5VLConfig,
    Qwen2_5VLModel,
    Qwen2_5VLProcessor,
    Qwen2_5VLTextConfig,
    Qwen2_5VLTokenIds,
    Qwen2_5VLVisionConfig,
)
from openram.models.backbone.qwen2_5_vl.modeling_qwen2_5_vl import flash_unpad_args, get_rope_index
from openram.models.backbone.qwen3_vl.processing_qwen3_vl import smart_resize
from tests.models.vla0.tiny import tiny_tokenizer

HAS_TRANSFORMERS = importlib.util.find_spec("transformers") is not None
TEXTS = ("put the bowl on the plate", "open the top drawer of the cabinet and put the bowl inside")


@pytest.fixture(scope="module")
def tokenizer_file(tmp_path_factory):
    return tiny_tokenizer(tmp_path_factory.mktemp("tok"))


@pytest.fixture(scope="module")
def config(tokenizer_file) -> Qwen2_5VLConfig:
    tok = Tokenizer.from_file(str(tokenizer_file))

    def tid(s: str) -> int:
        i = tok.token_to_id(s)
        assert i is not None
        return i

    return Qwen2_5VLConfig(
        text=Qwen2_5VLTextConfig(vocab_size=tok.get_vocab_size(), hidden_size=32, intermediate_size=64, num_layers=3,
                                 num_heads=4, num_kv_heads=2, mrope_section=(2, 1, 1)),
        vision=Qwen2_5VLVisionConfig(depth=3, hidden_size=16, intermediate_size=32, num_heads=2, patch_size=2,
                                     window_size=8, fullatt_blocks=(1,), out_hidden_size=32),
        token_ids=Qwen2_5VLTokenIds(endoftext=tid("<|endoftext|>"), vision_start=tid("<|vision_start|>"),
                                    image_pad=tid("<|image_pad|>")),
        attn_implementation="sdpa", min_pixels=8 * 8, max_pixels=64 * 64,
    )  # fmt: skip


@pytest.fixture(scope="module")
def processor(tokenizer_file, config):
    return Qwen2_5VLProcessor(tokenizer_file, config)


@pytest.fixture(scope="module")
def model(config):
    torch.manual_seed(0)
    m = Qwen2_5VLModel(config).eval()
    with torch.no_grad():  # non-trivial norms / biases
        for name, p in m.named_parameters():
            if name.endswith(("norm.weight", "norm1.weight", "norm2.weight", "layernorm.weight", "ln_q.weight")):
                p.add_(0.1 * torch.randn_like(p))
            elif name.endswith("bias"):
                p.normal_(0, 0.1)
    return m


def images(n: int, size: int = 8, seed: int = 0) -> list[torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    return [torch.randint(0, 256, (size, size, 3), generator=g, dtype=torch.uint8) for _ in range(n)]


def batch(processor, texts=TEXTS, size: int = 8):
    return processor([images(2, size=size, seed=i) for i in range(len(texts))], list(texts))


# ---- processor ---------------------------------------------------------------------------------------------------------
def test_smart_resize_keeps_libero_views():
    c = Qwen2_5VLConfig()
    assert smart_resize(224, 224, 28, c.min_pixels, c.max_pixels) == (224, 224)
    assert smart_resize(256, 256, 28, c.min_pixels, c.max_pixels) == (252, 252)


def test_processor_renders_the_chat_with_the_system_turn_and_pads_left(processor, config, tokenizer_file):
    out = batch(processor)
    ids, mask = out["input_ids"], out["attention_mask"]
    assert ids.dtype == mask.dtype == torch.int64 and ids.shape == mask.shape
    assert out["image_grid_thw"].tolist() == [[1, 4, 4]] * 4  # 8x8 images: a 4x4 patch grid, 4 tokens each
    assert out["pixel_values"].shape == (4 * 16, 3 * 2 * 2 * 2) and out["pixel_values"].dtype == torch.float32
    tok = Tokenizer.from_file(str(tokenizer_file))
    for row, m, text in zip(ids, mask, TEXTS, strict=True):
        pad = int((m == 0).sum())
        assert m.tolist() == [0] * pad + [1] * (len(m) - pad)
        assert (row[:pad] == config.token_ids.endoftext).all()
        decoded = tok.decode(row[pad:].tolist(), skip_special_tokens=False)
        image = "<|vision_start|>" + "<|image_pad|>" * 4 + "<|vision_end|>"
        assert decoded == (
            "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
            f"<|im_start|>user\n{image}{image}{text}<|im_end|>\n<|im_start|>assistant\n"
        )


def test_pixel_values_are_clip_normalized_patches_in_merge_order(processor, config):
    v = config.vision
    p, m = v.patch_size, v.spatial_merge_size
    image = images(1, size=8)[0]
    patches, grid = processor.pixel_values(image)
    assert grid == [1, 4, 4]
    x = patches.view(4 // m, 4 // m, m, m, 3, 2, p, p)
    assert torch.equal(x[..., 0, :, :], x[..., 1, :, :])  # the frame repeated along time
    rebuilt = x[..., 0, :, :].permute(4, 0, 2, 5, 1, 3, 6).reshape(3, 8, 8)
    mean, std = (torch.tensor(t)[:, None, None] * 255 for t in (config.image_mean, config.image_std))
    torch.testing.assert_close(rebuilt, (image.permute(2, 0, 1).float() - mean) / std, rtol=1e-6, atol=1e-6)


# ---- network -----------------------------------------------------------------------------------------------------------
def test_get_rope_index_positions_and_deltas(config):
    t, v = config.token_ids, config.vision
    ids = torch.tensor([[t.endoftext, 7, 8, t.vision_start, *[t.image_pad] * 4, 9, 10]])  # one left pad
    mask = torch.tensor([[0, 1, 1, 1, 1, 1, 1, 1, 1, 1]])
    pos, deltas = get_rope_index(
        ids, torch.tensor([[1, 4, 4]]), mask, v.spatial_merge_size, t.image_pad, t.vision_start
    )
    assert pos[:, 0].tolist() == [
        [1, 0, 1, 2, 3, 3, 3, 3, 5, 6],
        [1, 0, 1, 2, 3, 3, 4, 4, 5, 6],
        [1, 0, 1, 2, 3, 4, 3, 4, 5, 6],
    ]
    assert deltas.tolist() == [[7 - 10]]  # next text position (7) - the row length (10)


def test_flash_unpad_args_follow_transformers_dispatch(processor):
    padded = batch(processor)
    mask = padded["attention_mask"]
    args = flash_unpad_args(mask)
    assert args is not None
    indices, cu, max_len = args
    lengths = mask.sum(-1)
    assert torch.equal(indices, mask.flatten().nonzero().flatten())
    assert cu.tolist() == [0, lengths[0], lengths.sum()] and cu.dtype == torch.int32 and max_len == lengths.max()
    one = processor([images(2)], [TEXTS[0]])  # no padding (a batch of one included): flash_attn_func
    assert flash_unpad_args(one["attention_mask"]) is None and flash_unpad_args(None) is None


@torch.no_grad()
def test_hidden_states_are_the_layer_inputs_then_the_normed_output(model, processor, config):
    out = batch(processor)
    hidden = model(**out)
    assert len(hidden) == config.text.num_layers + 1
    assert all(h.shape == (*out["input_ids"].shape, config.text.hidden_size) for h in hidden)
    lm, t, v = model.language_model, config.token_ids, config.vision
    pos, _ = get_rope_index(out["input_ids"], out["image_grid_thw"], out["attention_mask"], v.spatial_merge_size,
                            t.image_pad, t.vision_start)  # fmt: skip
    last = lm(hidden[0], pos, out["attention_mask"])  # without output_hidden_states: the normed last hidden state
    torch.testing.assert_close(hidden[-1], last, rtol=0, atol=0)
    # the short sample alone (no padding) = its valid positions in the left-padded batch
    alone = model(**processor([images(2, seed=0)], [TEXTS[0]]))
    valid = out["attention_mask"][0].bool()
    for a, b in zip(alone, hidden, strict=True):
        torch.testing.assert_close(a[0], b[0, valid], rtol=1e-5, atol=1e-5)


@torch.no_grad()
def test_window_attention_differs_from_full_attention(model, processor, config):
    out = batch(processor, size=16)  # an 8x8 patch grid = 2x2 windows of 2x2 merged tokens
    full = Qwen2_5VLModel(config).eval()
    full.load_state_dict(model.state_dict())
    full.visual.c = dataclasses.replace(config.vision, fullatt_blocks=(0, 1, 2))
    a = model.visual(out["pixel_values"], out["image_grid_thw"])
    b = full.visual(out["pixel_values"], out["image_grid_thw"])
    assert a.shape == b.shape and not torch.allclose(a, b)


def test_state_dict_names_match_the_checkpoint():
    # Qwen/Qwen2.5-VL-3B-Instruct: 824 tensors (`model.*` -> `language_model.*`, `visual.*`; no lm_head: tied)
    with torch.device("meta"):
        sd = Qwen2_5VLModel(Qwen2_5VLConfig()).state_dict()
    assert len(sd) == 824
    assert {re.sub(r"\.\d+\.", ".N.", k).split(".")[0] for k in sd} == {"visual", "language_model"}
    assert sd["visual.patch_embed.proj.weight"].shape == (1280, 3, 2, 14, 14)
    assert sd["visual.merger.mlp.2.weight"].shape == (2048, 5120)
    assert sd["language_model.layers.35.self_attn.k_proj.weight"].shape == (256, 2048)
    assert sd["language_model.layers.0.self_attn.q_proj.bias"].shape == (2048,)


# ---- against transformers 4.57 (where installed) ----------------------------------------------------------------------
def hf_config(config: Qwen2_5VLConfig):
    from transformers import Qwen2_5_VLConfig as HFConfig  # pyright: ignore[reportMissingImports]

    t, v = config.text, config.vision
    return HFConfig(
        text_config={
            "vocab_size": t.vocab_size, "hidden_size": t.hidden_size, "intermediate_size": t.intermediate_size,
            "num_hidden_layers": t.num_layers, "num_attention_heads": t.num_heads, "num_key_value_heads": t.num_kv_heads,
            "rope_theta": t.rope_theta, "rms_norm_eps": t.rms_norm_eps, "tie_word_embeddings": t.tie_word_embeddings,
            "rope_scaling": {"type": "mrope", "mrope_section": list(t.mrope_section)},
        },
        vision_config={
            "depth": v.depth, "hidden_size": v.hidden_size, "intermediate_size": v.intermediate_size,
            "num_heads": v.num_heads, "patch_size": v.patch_size, "temporal_patch_size": v.temporal_patch_size,
            "spatial_merge_size": v.spatial_merge_size, "window_size": v.window_size,
            "fullatt_block_indexes": list(v.fullatt_blocks), "out_hidden_size": v.out_hidden_size,
        },
        image_token_id=config.token_ids.image_pad,
        vision_start_token_id=config.token_ids.vision_start,
        video_token_id=config.token_ids.image_pad + 1000,
        tie_word_embeddings=t.tie_word_embeddings,
    )  # fmt: skip


@pytest.mark.skipif(not HAS_TRANSFORMERS, reason="transformers not installed")
@pytest.mark.parametrize("size", [224, 200, 300])
def test_image_processor_matches_transformers(tokenizer_file, size):
    from PIL import Image
    from transformers import Qwen2VLImageProcessorFast  # pyright: ignore[reportMissingImports]

    config = Qwen2_5VLConfig()  # the checkpoint's processor settings
    v = config.vision
    hf = Qwen2VLImageProcessorFast(
        size={"shortest_edge": config.min_pixels, "longest_edge": config.max_pixels}, patch_size=v.patch_size,
        temporal_patch_size=v.temporal_patch_size, merge_size=v.spatial_merge_size,
        image_mean=list(config.image_mean), image_std=list(config.image_std),
    )  # fmt: skip
    image = images(1, size=size)[0]
    ours, grid = Qwen2_5VLProcessor(tokenizer_file, config).pixel_values(image)
    ref = hf(images=[Image.fromarray(image.numpy())], return_tensors="pt")
    assert torch.equal(ours, ref["pixel_values"]) and [grid] == ref["image_grid_thw"].tolist()


@pytest.mark.skipif(not HAS_TRANSFORMERS, reason="transformers not installed")
@torch.no_grad()
def test_hidden_states_match_transformers(model, processor, config):
    """Close, not bit-equal: our "sdpa" is 4.51.3's path (one block-masked SDPA call in the vision tower), 4.57's
    splits the windows into separate calls."""
    from transformers import Qwen2_5_VLForConditionalGeneration  # pyright: ignore[reportMissingImports]

    ref = Qwen2_5_VLForConditionalGeneration._from_config(hf_config(config), attn_implementation="sdpa").eval()
    missing, unexpected = ref.load_state_dict({f"model.{k}": v for k, v in model.state_dict().items()}, strict=False)
    assert unexpected == [] and missing == ["lm_head.weight"]  # tied to the embeddings
    for texts in (TEXTS, TEXTS[:1]):  # padded batch, batch of one
        out = batch(processor, texts)
        hidden = model(**out)
        ref_hidden = ref(**out, output_hidden_states=True, return_dict=True).hidden_states
        assert len(ref_hidden) == len(hidden)
        valid = out["attention_mask"].bool()
        for a, b in zip(hidden, ref_hidden, strict=True):
            torch.testing.assert_close(a[valid], b[valid], rtol=1e-5, atol=1e-5)
