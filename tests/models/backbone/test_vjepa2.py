"""V-JEPA 2 encoder port (tiny random config, CPU). The comparison with transformers' own VJEPA2Model runs only where
transformers (4.57) is importable (the servers' envs/vlajepa_ref)."""

from __future__ import annotations

import importlib.util
import math

import pytest
import torch
from safetensors.torch import save_file

from openram.models.backbone.vjepa2 import VJEPA2Config, VJEPA2Encoder, load_vjepa2
from openram.models.backbone.vjepa2.modeling_vjepa2 import RopeAttention, rotate_queries_or_keys

HAS_TRANSFORMERS = importlib.util.find_spec("transformers") is not None

CONFIG = VJEPA2Config(hidden_size=28, num_layers=2, num_heads=2, mlp_ratio=2, patch_size=2, tubelet_size=2,
                      crop_size=8)  # head dim 14: the three RoPE thirds rotate 4 dims each, 2 stay unrotated  # fmt: skip


@pytest.fixture(scope="module")
def encoder() -> VJEPA2Encoder:
    torch.manual_seed(0)
    return VJEPA2Encoder(CONFIG).eval()


def test_shapes(encoder: VJEPA2Encoder):
    with torch.no_grad():
        features = encoder(torch.randn(2, 4, 3, 8, 8))  # 4 frames / tubelet 2 = 2 steps of 4x4 patches
    assert features.shape == (2, 2 * 16, 28)


def test_single_frame_is_duplicated_to_a_tubelet(encoder: VJEPA2Encoder):
    """num_frames < tubelet_size: the reference repeats the frames to fill one tubelet."""
    frame = torch.randn(1, 1, 3, 8, 8)
    with torch.no_grad():
        once = encoder(frame)
        twice = encoder(frame.repeat(1, 2, 1, 1, 1))
    torch.testing.assert_close(once, twice)


def test_position_ids_decompose_the_token_index():
    """Token id -> (frame, row, column) of the 3D grid, derived from the flat index as the reference."""
    frame, height, width = RopeAttention(CONFIG).get_position_ids(torch.zeros(1, 32, 28))
    assert frame.tolist() == [i // 16 for i in range(32)]
    assert height.tolist() == [i % 16 // 4 for i in range(32)]
    assert width.tolist() == [i % 4 for i in range(32)]


def test_rotation_formula():
    """The reference pairs (x0, x1) but tiles sin / cos: out = [x0 c0 - x1 s0, x1 c1 + x0 s1, ...] with
    omega_j = 10000^(-2j / D)."""
    x = torch.randn(1, 1, 1, 4)
    out = rotate_queries_or_keys(x, torch.tensor([[[3]]]))
    c = [math.cos(3 * 10000 ** (-2 * j / 4)) for j in range(2)]
    s = [math.sin(3 * 10000 ** (-2 * j / 4)) for j in range(2)]
    x0, x1, x2, x3 = x.flatten().tolist()
    want = [x0 * c[0] - x1 * s[0], x1 * c[1] + x0 * s[1], x2 * c[0] - x3 * s[0], x3 * c[1] + x2 * s[1]]
    torch.testing.assert_close(out.flatten(), torch.tensor(want))


def test_rope_thirds_take_frame_row_column_in_order():
    """Each head dim third rotates by its own axis's position (frame, then row, then column); the remainder passes
    through. Pinned at token 27 = frame 1, row 2, column 3 of the 4x4x2 grid."""
    attention = RopeAttention(CONFIG)
    q = torch.randn(1, 2, 32, 14)
    rotated = attention.apply_rotary_embeddings(q, attention.get_position_ids(torch.zeros(1, 32, 28)))
    pos = [torch.full((1, 1, 1), float(p)) for p in (1, 2, 3)]
    want = [rotate_queries_or_keys(q[:, :, 27:28, s : s + 4], pos=p) for s, p in zip((0, 4, 8), pos, strict=True)]
    torch.testing.assert_close(rotated[:, :, 27:28], torch.cat([*want, q[:, :, 27:28, 12:]], dim=-1))


def test_rope_rotates_nothing_at_the_origin():
    """Token 0 sits at (0, 0, 0): its query / key pass through unrotated."""
    attention = RopeAttention(CONFIG)
    q = torch.randn(1, 2, 32, 14)
    rotated = attention.apply_rotary_embeddings(q, attention.get_position_ids(torch.zeros(1, 32, 28)))
    torch.testing.assert_close(rotated[:, :, 0], q[:, :, 0])


def test_loader_maps_the_reference_names(tmp_path):
    """`load_vjepa2` reads an HF snapshot: encoder.* keys renamed to ours, the pretraining predictor dropped."""
    torch.manual_seed(1)
    source = VJEPA2Encoder(CONFIG)
    state = {
        "encoder."
        + k.replace("layers.", "layer.", 1).replace("embeddings.proj", "embeddings.patch_embeddings.proj"): v
        for k, v in source.state_dict().items()
    }
    state["predictor.mask_token"] = torch.zeros(1)
    save_file(state, tmp_path / "model.safetensors")
    loaded = load_vjepa2(tmp_path, CONFIG)
    videos = torch.randn(1, 4, 3, 8, 8)
    with torch.no_grad():
        assert torch.equal(loaded(videos), source(videos))


@pytest.mark.skipif(not HAS_TRANSFORMERS, reason="transformers not installed")
def test_matches_transformers():
    from transformers.models.vjepa2 import VJEPA2Config as HFConfig  # pyright: ignore[reportMissingImports]
    from transformers.models.vjepa2 import VJEPA2Model  # pyright: ignore[reportMissingImports]

    hf_config = HFConfig(hidden_size=28, num_hidden_layers=2, num_attention_heads=2, mlp_ratio=2, patch_size=2,
                         tubelet_size=2, crop_size=8, frames_per_clip=4, pred_hidden_size=28,
                         pred_num_attention_heads=2, pred_num_hidden_layers=1, attn_implementation="sdpa")  # fmt: skip
    torch.manual_seed(0)
    hf = VJEPA2Model(hf_config).eval()
    ours = VJEPA2Encoder(CONFIG).eval()
    state = {k.removeprefix("encoder."): v for k, v in hf.state_dict().items() if k.startswith("encoder.")}
    state = {k.replace("layer.", "layers.", 1).replace(".patch_embeddings.", "."): v for k, v in state.items()}
    ours.load_state_dict(state)
    videos = torch.randn(2, 4, 3, 8, 8)
    with torch.no_grad():
        assert torch.equal(ours(videos), hf.get_vision_features(videos))
