"""Pi05Processor on synthetic canonical samples (CPU): openpi's input / output transforms."""

import numpy as np
import pytest
import torch

from openram.data.schema import strip_targets
from openram.models.pi05 import Pi05Processor
from openram.models.pi05.processing_pi05 import resize_with_pad
from tests.models.pi05.tiny import WORDS, make_samples, tiny_config, tiny_tokenizer


@pytest.fixture
def processor(tmp_path):
    return Pi05Processor(tiny_config(), tokenizer_file=tiny_tokenizer(tmp_path))


def test_images_slots_and_masks(processor):
    samples = make_samples(processor.config, 2)
    out = processor([strip_targets(s) for s in samples], mode="infer")
    assert out["image_masks"].tolist() == [[True, True, False]] * 2
    frame = samples[1]["observation.images.wrist_image"][-1]
    assert torch.equal(out["image_1"][1], frame)
    assert out["image_2"].shape == out["image_0"].shape and (out["image_2"] == 0).all()  # zero image, masked
    big = strip_targets(samples[0]) | {"observation.images.image": torch.full((1, 16, 16, 3), 7, dtype=torch.uint8)}
    assert (processor([big], mode="infer")["image_0"] == 7).all()  # resized (openpi's ResizeImages) to 8 x 8


def test_resize_with_pad_keeps_the_aspect_ratio_and_pads_with_zeros():
    frame = torch.full((4, 8, 3), 200, dtype=torch.uint8)
    out = resize_with_pad(frame, (8, 8))
    assert out.shape == (8, 8, 3) and (out[2:6] == 200).all() and (out[:2] == 0).all() and (out[6:] == 0).all()


def test_prompt_is_bos_text_newline_right_padded(processor):
    ids, mask = processor.tokenize("  put_the bowl\n ")
    w = {t: i for i, t in enumerate(WORDS)}
    expected = [processor.config.bos_token_id, w["put"], w["the"], w["bowl"], w["\n"]]
    assert ids.tolist() == expected + [0] * 3 and mask.tolist() == [True] * 5 + [False] * 3
    ids, mask = processor.tokenize("pick up the bowl on the plate the bowl")  # 1 + 9 + 1 > 8: truncated
    assert len(ids) == 8 and mask.all() and ids[-1] == w["plate"]


def test_actions_normalize_and_unnormalize_as_openpi(processor):
    c = processor.config
    s = make_samples(c, 2)[1]  # last two steps padded
    s["action"][-1] = 5.0  # padded values are irrelevant: the last valid step is repeated
    s["action.dim_mask"] = torch.tensor([True] * 6 + [False])
    x = processor.normalize_actions(s)
    q01, q99 = np.array(c.action_q01), np.array(c.action_q99)
    a = s["action"].numpy()[[0, 1, 1, 1]]
    expected = ((a - q01) / (q99 - q01 + 1e-6) * 2.0 - 1.0).astype(np.float32)
    expected[:, 6] = 0.0
    assert x.shape == (c.action_horizon, c.action_dim) and (x[:, 7:] == 0).all()
    np.testing.assert_array_equal(x[:, :7].numpy(), expected)

    model = torch.randn(1, c.action_horizon, c.action_dim)
    out = processor.postprocess_actions(model, [s])
    m = model.numpy()[0]  # openpi's `Unnormalize`: numpy float32 model output, float64 statistics
    ref = np.concatenate([(m[..., :7] + 1.0) / 2.0 * (q99 - q01 + 1e-6) + q01, m[..., 7:]], axis=-1)[..., :7]
    assert out.dtype == torch.float64 and np.array_equal(out[0].numpy(), ref)
