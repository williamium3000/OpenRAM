"""Qwen3-VL port (tiny random config, synthetic byte-level tokenizer, CPU / SDPA). The comparison with transformers'
own implementation runs only where transformers (4.57) is importable (e.g. <host>'s envs/starvla_parity)."""

from __future__ import annotations

import importlib.util
import re

import pytest
import torch
from tokenizers import Tokenizer

from openram.models.backbone.qwen3_vl import (
    Qwen3VLConfig,
    Qwen3VLModel,
    Qwen3VLProcessor,
    Qwen3VLTextConfig,
    Qwen3VLTokenIds,
    Qwen3VLVisionConfig,
)
from openram.models.backbone.qwen3_vl.modeling_qwen3_vl import flash_varlen_args, get_rope_index
from openram.models.backbone.qwen3_vl.processing_qwen3_vl import smart_resize
from tests.models.vla0.tiny import tiny_tokenizer

HAS_TRANSFORMERS = importlib.util.find_spec("transformers") is not None
TEXTS = ("put the bowl on the plate", "open the top drawer of the cabinet and put the bowl inside")


@pytest.fixture(scope="module")
def tokenizer_file(tmp_path_factory):
    return tiny_tokenizer(tmp_path_factory.mktemp("tok"))


@pytest.fixture(scope="module")
def config(tokenizer_file) -> Qwen3VLConfig:
    tok = Tokenizer.from_file(str(tokenizer_file))

    def tid(s: str) -> int:
        i = tok.token_to_id(s)
        assert i is not None
        return i

    return Qwen3VLConfig(
        text=Qwen3VLTextConfig(
            vocab_size=tok.get_vocab_size(),
            hidden_size=32,
            intermediate_size=64,
            num_layers=4,
            num_heads=4,
            num_kv_heads=2,
            head_dim=8,
            mrope_section=(2, 1, 1),
        ),
        vision=Qwen3VLVisionConfig(
            depth=3,
            hidden_size=16,
            intermediate_size=32,
            num_heads=2,
            patch_size=2,
            num_position_embeddings=16,
            out_hidden_size=32,
            deepstack_layers=(0, 1),
        ),
        token_ids=Qwen3VLTokenIds(
            endoftext=tid("<|endoftext|>"), vision_start=tid("<|vision_start|>"), image_pad=tid("<|image_pad|>")
        ),
        attn_implementation="sdpa",
        min_pixels=16 * 16,  # 8x8 images are upscaled to 16x16: an 8x8 patch grid, 16 tokens each
        max_pixels=64 * 64,
    )


@pytest.fixture(scope="module")
def processor(tokenizer_file, config):
    return Qwen3VLProcessor(tokenizer_file, config)


@pytest.fixture(scope="module")
def model(config):
    torch.manual_seed(0)
    m = Qwen3VLModel(config).eval()
    with torch.no_grad():  # non-trivial norms / biases
        for name, p in m.named_parameters():
            if name.endswith(("norm.weight", "norm1.weight", "norm2.weight", "layernorm.weight")):
                p.add_(0.1 * torch.randn_like(p))
            elif name.endswith("bias"):
                p.normal_(0, 0.1)
    return m


def images(n: int, size: int = 8, seed: int = 0) -> list[torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    return [torch.randint(0, 256, (size, size, 3), generator=g, dtype=torch.uint8) for _ in range(n)]


def batch(processor, texts=TEXTS):
    return processor([images(2, seed=i) for i in range(len(texts))], list(texts))


# ---- processor ---------------------------------------------------------------------------------------------------------
def test_smart_resize_upscales_libero_views():
    c = Qwen3VLConfig()
    assert smart_resize(224, 224, 32, c.min_pixels, c.max_pixels) == (256, 256)  # 224^2 < 65536
    assert smart_resize(256, 256, 32, c.min_pixels, c.max_pixels) == (256, 256)
    assert smart_resize(480, 640, 32, c.min_pixels, c.max_pixels) == (480, 640)
    assert smart_resize(100, 3000, 32, 0, 20000) == (32, 768)  # shrunk into max_pixels, never below one factor


def test_processor_renders_the_chat_and_pads_left(processor, config, tokenizer_file):
    out = batch(processor)
    ids, mask = out["input_ids"], out["attention_mask"]
    assert ids.dtype == mask.dtype == torch.int64 and ids.shape == mask.shape
    assert out["image_grid_thw"].tolist() == [[1, 8, 8]] * 4
    assert out["pixel_values"].shape == (4 * 64, 3 * 2 * 2 * 2) and out["pixel_values"].dtype == torch.float32
    tok = Tokenizer.from_file(str(tokenizer_file))
    for row, m, text in zip(ids, mask, TEXTS, strict=True):
        pad = int((m == 0).sum())
        assert m.tolist() == [0] * pad + [1] * (len(m) - pad)
        assert (row[:pad] == config.token_ids.endoftext).all()
        decoded = tok.decode(row[pad:].tolist(), skip_special_tokens=False)
        image = "<|vision_start|>" + "<|image_pad|>" * 16 + "<|vision_end|>"
        assert decoded == f"<|im_start|>user\n{image}{image}{text}<|im_end|>\n<|im_start|>assistant\n"
    assert (mask[1] == 1).all() and (mask[0] == 0).any()  # the longer text sets the length


def test_pixel_values_are_normalized_patches_in_merge_order(processor, config):
    v = config.vision
    p, m = v.patch_size, v.spatial_merge_size
    image = images(1, size=16)[0]  # 16x16 >= min_pixels: no resize
    patches, grid = processor.pixel_values(image)
    assert grid == [1, 8, 8]
    x = patches.view(8 // m, 8 // m, m, m, 3, 2, p, p)  # (block row, block col, row in block, col in block, c, t, ...)
    assert torch.equal(x[..., 0, :, :], x[..., 1, :, :])  # the frame repeated along time
    rebuilt = x[..., 0, :, :].permute(4, 0, 2, 5, 1, 3, 6).reshape(3, 16, 16)
    assert torch.equal(rebuilt, (image.permute(2, 0, 1).float() - 127.5) / 127.5)


# ---- network -----------------------------------------------------------------------------------------------------------
def test_get_rope_index_positions(config):
    t = config.token_ids
    ids = torch.tensor([[t.endoftext, 7, 8, t.vision_start, *[t.image_pad] * 4, 9, 10]])  # one left pad
    mask = torch.tensor([[0, 1, 1, 1, 1, 1, 1, 1, 1, 1]])
    pos = get_rope_index(ids, torch.tensor([[1, 4, 4]]), mask, config)  # 2x2 merged grid
    assert pos[:, 0].tolist() == [
        [1, 0, 1, 2, 3, 3, 3, 3, 5, 6],
        [1, 0, 1, 2, 3, 3, 4, 4, 5, 6],
        [1, 0, 1, 2, 3, 4, 3, 4, 5, 6],
    ]


def test_flash_varlen_args_follow_transformers_dispatch(processor, config):
    padded = batch(processor)
    mask = padded["attention_mask"]
    pos = get_rope_index(padded["input_ids"], padded["image_grid_thw"], mask, config)[0]
    args = flash_varlen_args(mask, pos)  # unpad
    assert args is not None
    indices, cu, max_len = args
    lengths = mask.sum(-1)
    assert torch.equal(indices, mask.flatten().nonzero().flatten())
    assert cu.tolist() == [0, lengths[0], lengths.sum()] and cu.dtype == torch.int32 and max_len == lengths.max()
    one = processor([images(2)], [TEXTS[0]])  # batch of one with an image: "packed", one sequence
    n = one["input_ids"].shape[1]
    pos = get_rope_index(one["input_ids"], one["image_grid_thw"], one["attention_mask"], config)[0]
    args = flash_varlen_args(one["attention_mask"], pos)
    assert args is not None
    indices, cu, max_len = args
    assert indices is None and cu.tolist() == [0, n] and max_len == n
    two = processor([images(2), images(2, seed=1)], [TEXTS[0]] * 2)  # unpadded batch > 1: flash_attn_func
    pos = get_rope_index(two["input_ids"], two["image_grid_thw"], two["attention_mask"], config)[0]
    assert flash_varlen_args(two["attention_mask"], pos) is None


@torch.no_grad()
def test_hidden_states_shapes_and_padding_invariance(model, processor, config):
    out = batch(processor)
    hidden = model(**out)
    assert len(hidden) == config.text.num_layers + 1
    assert all(h.shape == (*out["input_ids"].shape, config.text.hidden_size) for h in hidden)
    # the short sample alone (no padding) = its valid positions in the left-padded batch
    alone = model(**processor([images(2, seed=0)], [TEXTS[0]]))
    valid = out["attention_mask"][0].bool()
    for a, b in zip(alone, hidden, strict=True):
        torch.testing.assert_close(a[0], b[0, valid], rtol=1e-5, atol=1e-5)


@torch.no_grad()
def test_deepstack_features_are_in_the_recorded_hidden_states(model, processor, config):
    out = batch(processor)
    hidden = model(**out)
    _, deepstack = model.visual(out["pixel_values"], out["image_grid_thw"])
    plain = Qwen3VLModel(config).eval()
    plain.load_state_dict(model.state_dict())
    for name, p in plain.named_parameters():
        if name.startswith("visual.deepstack_merger_list.") and ".linear_fc2." in name:
            p.zero_()
    plain_hidden = plain(**out)
    image = out["input_ids"] == config.token_ids.image_pad
    torch.testing.assert_close(hidden[0], plain_hidden[0], rtol=0, atol=0)
    # layer 0's computation is unaffected; its recorded output includes deepstack[0] at the image positions
    torch.testing.assert_close(hidden[1][~image], plain_hidden[1][~image], rtol=0, atol=0)
    torch.testing.assert_close(hidden[1][image] - plain_hidden[1][image], deepstack[0], rtol=1e-5, atol=1e-5)


def test_state_dict_names_match_the_checkpoint():
    # Qwen/Qwen3-VL-4B-Instruct: 713 tensors under `model.` (no lm_head: tied)
    with torch.device("meta"):
        sd = Qwen3VLModel(Qwen3VLConfig()).state_dict()
    assert len(sd) == 713
    assert {re.sub(r"\.\d+\.", ".N.", k).split(".")[0] for k in sd} == {"visual", "language_model"}
    assert sd["visual.pos_embed.weight"].shape == (2304, 1024)
    assert sd["visual.patch_embed.proj.weight"].shape == (1024, 3, 2, 16, 16)
    assert sd["visual.deepstack_merger_list.2.norm.weight"].shape == (4096,)
    assert sd["visual.merger.linear_fc2.weight"].shape == (2560, 4096)
    assert sd["language_model.layers.35.self_attn.k_proj.weight"].shape == (1024, 2560)
    assert sd["language_model.layers.0.self_attn.q_norm.weight"].shape == (128,)


# ---- against transformers 4.57 (where installed) ----------------------------------------------------------------------
def hf_config(config: Qwen3VLConfig):
    from transformers import Qwen3VLConfig as HFConfig  # pyright: ignore[reportMissingImports]

    t, v = config.text, config.vision
    return HFConfig(
        text_config={
            "vocab_size": t.vocab_size, "hidden_size": t.hidden_size, "intermediate_size": t.intermediate_size,
            "num_hidden_layers": t.num_layers, "num_attention_heads": t.num_heads, "num_key_value_heads": t.num_kv_heads,
            "head_dim": t.head_dim, "rope_theta": t.rope_theta, "rms_norm_eps": t.rms_norm_eps,
            "rope_scaling": {"rope_type": "default", "mrope_section": list(t.mrope_section), "mrope_interleaved": True},
        },
        vision_config={
            "depth": v.depth, "hidden_size": v.hidden_size, "intermediate_size": v.intermediate_size,
            "num_heads": v.num_heads, "patch_size": v.patch_size, "temporal_patch_size": v.temporal_patch_size,
            "spatial_merge_size": v.spatial_merge_size, "num_position_embeddings": v.num_position_embeddings,
            "out_hidden_size": v.out_hidden_size, "deepstack_visual_indexes": list(v.deepstack_layers),
        },
        image_token_id=config.token_ids.image_pad,
        vision_start_token_id=config.token_ids.vision_start,
        video_token_id=config.token_ids.image_pad + 1000,
    )  # fmt: skip


def hf_image_processor(config: Qwen3VLConfig):
    from transformers import Qwen2VLImageProcessorFast  # pyright: ignore[reportMissingImports]

    v = config.vision
    return Qwen2VLImageProcessorFast(
        size={"shortest_edge": config.min_pixels, "longest_edge": config.max_pixels},
        patch_size=v.patch_size,
        temporal_patch_size=v.temporal_patch_size,
        merge_size=v.spatial_merge_size,
        image_mean=list(config.image_mean),
        image_std=list(config.image_std),
    )


@pytest.mark.skipif(not HAS_TRANSFORMERS, reason="transformers not installed")
@pytest.mark.parametrize("size", [224, 200, 300])
def test_image_processor_matches_transformers(tokenizer_file, size):
    from PIL import Image

    config = Qwen3VLConfig()  # the checkpoint's processor settings
    image = images(1, size=size)[0]
    ours, grid = Qwen3VLProcessor(tokenizer_file, config).pixel_values(image)
    ref = hf_image_processor(config)(images=[Image.fromarray(image.numpy())], return_tensors="pt")
    assert torch.equal(ours, ref["pixel_values"]) and [grid] == ref["image_grid_thw"].tolist()


@pytest.mark.skipif(not HAS_TRANSFORMERS, reason="transformers not installed")
@torch.no_grad()
def test_hidden_states_match_transformers(model, processor, config):
    from transformers import Qwen3VLForConditionalGeneration  # pyright: ignore[reportMissingImports]

    ref = Qwen3VLForConditionalGeneration._from_config(hf_config(config), attn_implementation="sdpa").eval()
    missing, unexpected = ref.load_state_dict({f"model.{k}": v for k, v in model.state_dict().items()}, strict=False)
    assert unexpected == [] and missing == ["lm_head.weight"]  # tied to the embeddings
    for texts in (TEXTS, TEXTS[:1]):  # padded batch, batch of one
        out = batch(processor, texts)
        hidden = model(**out)
        ref_hidden = ref(**out, output_hidden_states=True, return_dict=True).hidden_states
        assert len(ref_hidden) == len(hidden)
        for a, b in zip(hidden, ref_hidden, strict=True):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
