"""CosmosPolicyProcessor on synthetic canonical samples (CPU)."""

import numpy as np
import pytest
import torch

from openram.models.auto import AutoProcessor
from openram.models.cosmos_policy import CosmosPolicyConfig, CosmosPolicyProcessor
from openram.models.cosmos_policy.processing_cosmos_policy import eval_image

CONFIG = CosmosPolicyConfig(image_size=32)
LO, HI = torch.arange(9.0) - 4, torch.arange(9.0) + 1
STATS = {
    "libero": {
        "meta.robot_states": {"min": LO, "max": HI},
        "action": {"min": -torch.ones(7) * 2, "max": torch.ones(7) * 3},
    }
}
TASK = "put the bowl on the plate"


@pytest.fixture
def processor():
    return CosmosPolicyProcessor(CONFIG, STATS, text_embeddings={TASK: torch.randn(512, 1024).to(torch.bfloat16)})


def sample(seed=0):
    g = np.random.default_rng(seed)
    raw = {k: g.integers(0, 256, (40, 40, 3), dtype=np.uint8) for k in ("agent", "wrist")}
    state = g.normal(size=9)
    return raw, {
        # the env adapter's rotation by 180 degrees of the raw renders
        "observation.images.image": torch.from_numpy(raw["agent"][::-1, ::-1].copy())[None],
        "observation.images.wrist_image": torch.from_numpy(raw["wrist"][::-1, ::-1].copy())[None],
        "meta.robot_states": torch.from_numpy(state)[None],
        "task": TASK,
        "embodiment": "libero",
    }


def test_video_layout_and_vertical_flip(processor):
    raw, s = sample()
    video = processor([s], mode="infer")["video"][0]  # [3, 1 + 4 * 8, H, W]
    assert video.shape == (3, 33, 32, 32) and video.dtype == torch.uint8
    wrist = eval_image(np.ascontiguousarray(np.flipud(raw["wrist"])), 32)
    primary = eval_image(np.ascontiguousarray(np.flipud(raw["agent"])), 32)
    for role, image in (("wrist", wrist), ("primary", primary), ("future_wrist", wrist), ("future_primary", primary)):
        i = 1 + 4 * CONFIG.frames.index(role)
        assert all(torch.equal(video[:, j], image) for j in range(i, i + 4))
    for role in ("proprio", "action", "future_proprio", "value"):
        i = 1 + 4 * CONFIG.frames.index(role)
        assert not video[:, i : i + 4].any()
    assert not video[:, 0].any()


def test_proprio_is_min_max_in_float64_then_bf16(processor):
    _, s = sample()
    p = processor([s], mode="infer")["proprio"][0]
    expected = (2 * ((s["meta.robot_states"][0] - LO.double()) / (HI.double() - LO.double())) - 1).to(torch.bfloat16)
    assert p.dtype == torch.bfloat16 and torch.equal(p, expected)


def test_postprocess_maps_back_to_env_actions(processor):
    _, s = sample()
    a = torch.tensor([[-1.0] * 7, [1.0] * 7, [0.0] * 7])[None]
    out = processor.postprocess_actions(a, [s])[0]
    assert out.dtype == torch.float64
    torch.testing.assert_close(out, torch.tensor([[-2.0] * 7, [3.0] * 7, [0.5] * 7], dtype=torch.float64))


def test_save_load_roundtrip(processor, tmp_path):
    processor.save_pretrained(tmp_path)
    loaded = AutoProcessor.from_pretrained(tmp_path)
    assert isinstance(loaded, CosmosPolicyProcessor)
    assert torch.equal(loaded.text_embeddings[TASK], processor.text_embeddings[TASK])
    _, s = sample(1)
    a, b = processor([s], mode="infer"), loaded([s], mode="infer")
    assert all(torch.equal(a[k], b[k]) for k in a)


def test_train_mode_stacks_samples_in_input_format(processor):
    from openram.models.cosmos_policy.processing_cosmos_policy import TRAIN_KEYS

    samples = [{k: torch.full((2,), float(i)) for k in TRAIN_KEYS} for i in range(3)]
    out = processor(samples, mode="train")
    assert set(out) == set(TRAIN_KEYS) and all(torch.equal(out[k][:, 0], torch.arange(3.0)) for k in TRAIN_KEYS)
