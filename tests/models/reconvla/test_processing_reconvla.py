"""ReconVLAProcessor on the tiny tokenizer (CPU): the reference's prompt splicing, value binning and image pipeline."""

import io

import numpy as np
import pytest
import torch
from PIL import Image

from openram.data.schema import strip_targets, validate_sample
from openram.models.reconvla import ReconVLAProcessor
from openram.models.reconvla.processing_reconvla import IGNORE_INDEX, IMAGE_TOKEN
from tests.models.reconvla.tiny import make_samples, tiny_config, tiny_tokenizer


@pytest.fixture
def processor(tmp_path):
    file = tiny_tokenizer(tmp_path)
    return ReconVLAProcessor(tiny_config(file), tokenizer_file=file)


def test_samples_are_canonical(processor):
    c = processor.config
    for s in make_samples(c, 2):
        validate_sample(s, requirements=c.data_requirements(), state_dim=15, action_dim=7, mode="train")
        validate_sample(strip_targets(s), requirements=c.data_requirements(), state_dim=15, action_dim=7, mode="infer")


def test_value_binning_is_the_reference_action_tokenizer(processor):
    c = processor.config
    x = np.array([-2.0, -1.0, -0.999, 0.0, 0.5, 1.0, 3.0])
    bins = np.digitize(np.clip(x, -1.0, 1.0), np.linspace(-1, 1, c.n_bins))
    assert processor.value_ids(x) == list(c.tokenizer_vocab_size - bins)
    # decoding: id -> clip(vocab - id - 1, 0, n_bins - 2) -> bin center; 1.0 lands in the last bin
    idx = np.clip(c.tokenizer_vocab_size - np.array(processor.value_ids(x)) - 1, 0, c.n_bins - 2)
    assert idx[0] == 0 and idx[-1] == idx[-2] == c.n_bins - 2


def test_state_is_normalized_in_float64(processor):
    c = processor.config
    state = np.array(c.state_mean) + 0.3 * np.array(c.state_std)
    expected = (state - np.array(c.state_mean)) / (np.array(c.state_std) + 1e-5) / 3.0
    assert processor.state_ids(state) == processor.value_ids(expected)


def test_infer_prompt_has_the_proprio_ids_before_assistant(processor):
    c = processor.config
    s = strip_targets(make_samples(c, 1)[0])
    ids, labels = processor.prompt(s["task"], s["observation.state"][0].numpy(), None)
    assert labels is None
    a = ids.index(c.assistant_token_id)
    assert ids[a - c.state_dim : a] == processor.state_ids(s["observation.state"][0].numpy())
    assert ids.count(IMAGE_TOKEN) == 1
    tok = processor.tokenizer
    assert tok.decode([i for i in ids[: ids.index(IMAGE_TOKEN)]]) == f"{c.system} USER: {s['task']}\n"


def test_train_labels_are_the_action_ids_and_im_end(processor):
    c = processor.config
    s = make_samples(c, 2)[1]  # its last 2 steps are padded: they repeat the last valid action
    out = processor([s], mode="train")
    labels = out["labels"][0][out["attention_mask"][0]]
    answer = labels[labels != IGNORE_INDEX].tolist()
    actions = s["action"].numpy().copy()
    actions[3:] = actions[2]
    assert answer == [*processor.value_ids(actions.reshape(-1)), processor.tokenizer.token_to_id(c.im_end)]
    ids = out["input_ids"][0][out["attention_mask"][0]].tolist()
    assert ids[-len(answer) :] == answer and ids[-len(answer) - 1] == c.colon_token_id


def two_pass(img: Image.Image, size: tuple[int, int], resample) -> Image.Image:
    """Pillow 10.4's resize: horizontal pass, then vertical (Pillow >= 11 may run the vertical pass first)."""
    return img.resize((size[0], img.height), resample).resize(size, resample)


def test_resize_is_a_single_resize_when_every_pillow_goes_horizontal_first():
    img = Image.fromarray(np.random.default_rng(0).integers(0, 256, (6, 9, 3), dtype=np.uint8))
    for resample in (Image.Resampling.LANCZOS, Image.Resampling.BICUBIC):
        got = ReconVLAProcessor.resize(img, (13, 11), resample)
        assert np.array_equal(np.array(got), np.array(img.resize((13, 11), resample)))


def _siglip(img: Image.Image, size: int) -> torch.Tensor:
    x = np.array(two_pass(img, (size, size), Image.Resampling.BICUBIC)) * (1 / 255)
    x = (x.astype(np.float32) - np.float32(0.5)) / np.float32(0.5)
    return torch.from_numpy(x.transpose(2, 0, 1).copy())


def test_infer_image_is_the_server_composite(processor):
    c = processor.config
    s = strip_targets(make_samples(c, 1)[0])
    static, gripper = s["observation.images.static"][0].numpy(), s["observation.images.gripper"][0].numpy()
    img = Image.new("RGB", (12, 12))
    img.paste(two_pass(Image.fromarray(static), (12, 6), Image.Resampling.LANCZOS), (0, 0))
    img.paste(two_pass(Image.fromarray(gripper), (12, 6), Image.Resampling.LANCZOS), (0, 6))
    out = processor([s], mode="infer")
    assert torch.equal(out["pixel_values"][0], _siglip(img, c.vision.image_size))


def test_train_images_use_the_calvin_json_layout_and_a_jpeg_round_trip(processor):
    c = processor.config
    s = make_samples(c, 1)[0]
    gaze, gripper = s["observation.images.gaze"][0].numpy(), s["observation.images.gripper"][0].numpy()
    img = Image.new("RGB", (12, 12))
    img.paste(two_pass(Image.fromarray(gaze), (12, 7), Image.Resampling.LANCZOS), (0, 0))
    img.paste(two_pass(Image.fromarray(gripper), (12, 5), Image.Resampling.LANCZOS), (0, 7))
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    jpeg = Image.open(io.BytesIO(buf.getvalue())).convert("RGB")
    out = processor([s], mode="train")
    assert torch.equal(out["target_pixel_values"][0], _siglip(jpeg, c.vision.image_size))


def test_postprocess_returns_float64_bin_centers_and_zero_for_missing(processor):
    actions = torch.tensor([[[0.0, 14.0, -1.0, 3.0, 0.0, 0.0, 14.0]] * 5])
    out = processor.postprocess_actions(actions, [])
    assert out.dtype == torch.float64
    assert out[0, 0, 1].item() == processor.bin_centers[14] and out[0, 0, 2].item() == 0.0


def test_save_load_keeps_the_tokenizer(processor, tmp_path):
    processor.save_pretrained(tmp_path / "p")
    loaded = ReconVLAProcessor.from_pretrained(tmp_path / "p")
    s = strip_targets(make_samples(processor.config, 1)[0])
    assert torch.equal(loaded([s], mode="infer")["input_ids"], processor([s], mode="infer")["input_ids"])
