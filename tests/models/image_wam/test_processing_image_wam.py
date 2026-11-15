"""ImageWAMProcessor on synthetic canonical samples (CPU)."""

import dataclasses
import json

import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers

from actionkit.data.schema import strip_targets, validate_sample
from actionkit.models.auto import AutoProcessor
from actionkit.models.image_wam import ImageWAMConfig, ImageWAMProcessor
from actionkit.models.image_wam.convert_image_wam_checkpoint import released_norm_stats

CONFIG = dataclasses.replace(ImageWAMConfig(), image_size=(8, 8), text_len=24, augment_p=0.0)
RAW = 16  # raw camera resolution
A_LO, A_HI = torch.tensor([-1.0, -1, -1, -0.5, -0.5, -0.5, 0]), torch.tensor([1.0, 1, 1, 0.5, 0.5, 0.5, 1])
STATS = {
    "libero": {
        "observation.state": {"min": torch.zeros(8), "max": torch.tensor([2.0] * 7 + [0.0])},  # last dim: no range
        "action": {"min": A_LO, "max": A_HI},
    }
}
SPECIALS = ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<think>", "</think>"]
WORDS = [*SPECIALS, "<unk>", "user", "assistant", "A", "video", "pick", "up", "the", "bowl"]


@pytest.fixture
def tokenizer_file(tmp_path):
    tok = Tokenizer(models.WordLevel({w: i for i, w in enumerate(WORDS)}, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok.add_special_tokens(SPECIALS)
    tok.save(str(tmp_path / "tok.json"))
    return tmp_path / "tok.json"


@pytest.fixture
def processor(tokenizer_file):
    return ImageWAMProcessor(CONFIG, STATS, tokenizer_file=tokenizer_file)


def make_samples(n=2, pad_from=14):
    g = torch.Generator().manual_seed(0)
    h = CONFIG.action_horizon
    samples = []
    for i in range(n):
        s = {
            "observation.state": torch.rand(1, 8, generator=g) * 2,
            "observation.state_dim_mask": torch.ones(8, dtype=torch.bool),
            "observation.is_pad": torch.zeros(1, dtype=torch.bool),
            "action": (torch.rand(h, 7, generator=g) * (A_HI - A_LO) + A_LO),
            "action.is_pad": torch.arange(h) >= pad_from + i,
            "action.dim_mask": torch.ones(7, dtype=torch.bool),
            "has_action": True,
            "future.is_pad": torch.tensor([pad_from + i <= h]),
            "task": "pick up the bowl",
            "embodiment": "libero",
        }
        for cam in CONFIG.cameras:
            for prefix in ("observation", "future"):
                s[f"{prefix}.images.{cam}"] = torch.randint(0, 256, (1, RAW, RAW, 3), generator=g, dtype=torch.uint8)
        samples.append(s)
    return samples


def infer_samples(n=2):
    """Inference samples with cameras already at `image_size`, as the LIBERO env adapter delivers them."""
    g = torch.Generator().manual_seed(1)
    samples = [strip_targets(s) for s in make_samples(n)]
    for s in samples:
        for cam in CONFIG.cameras:
            s[f"observation.images.{cam}"] = torch.randint(
                0, 256, (1, *CONFIG.image_size, 3), generator=g, dtype=torch.uint8
            )
    return samples


def test_samples_are_canonical():
    dims = {"state_dim": 8, "action_dim": 7}
    for s in make_samples():
        validate_sample(s, requirements=CONFIG.data_requirements(), mode="train", **dims)
        validate_sample(strip_targets(s), requirements=CONFIG.data_requirements(), mode="infer", **dims)


def test_shapes_and_keys(processor):
    b, (h, w) = 2, CONFIG.image_size
    train = processor(make_samples(b), mode="train")
    infer = processor(infer_samples(b), mode="infer")
    assert set(infer) == {"image", "proprio", "text_ids", "text_mask"}
    assert set(train) == {*infer, "target_image", "action", "action_is_pad", "action_dim_is_pad"}
    assert infer["image"].shape == train["target_image"].shape == (b, 3, h, 2 * w)
    assert infer["image"].dtype == torch.bfloat16
    assert train["action"].shape == (b, 16, 7) and train["action_is_pad"].shape == (b, 16)
    assert not train["action_dim_is_pad"].any() and train["action_dim_is_pad"].shape == (b, 7)
    assert train["proprio"].shape == (b, 8) and train["text_ids"].shape == train["text_mask"].shape == (b, 24)


def test_prompt_goes_through_the_qwen3_chat_template(processor):
    ids, mask = (processor(infer_samples(1), mode="infer")[k][0].tolist() for k in ("text_ids", "text_mask"))
    v = {w: i for i, w in enumerate(WORDS)}
    # <|im_start|>user\nA video recorded ...: pick up the bowl<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n
    assert ids[:4] == [v["<|im_start|>"], v["user"], v["A"], v["video"]]
    n = sum(mask)
    tail = ["pick", "up", "the", "bowl", "<|im_end|>", "<|im_start|>", "assistant", "<think>", "</think>"]
    assert ids[n - len(tail) : n] == [v[w] for w in tail]
    assert ids[n:] == [v["<|endoftext|>"]] * (24 - n) and mask == [1] * n + [0] * (24 - n)


def test_infer_image_is_the_reference_eval_arithmetic(processor):
    """uint8 -> bf16 -> x * (2/255) - 1, each op rounded to bf16 (eval_libero_single.py `_obs_to_model_input`)."""
    s = infer_samples(1)[0]
    values = torch.arange(256, dtype=torch.uint8)
    s["observation.images.image"] = values.repeat(3)[: 8 * 8 * 3].view(1, 8, 8, 3)
    s["observation.images.wrist_image"] = values.flip(0).repeat(3)[: 8 * 8 * 3].view(1, 8, 8, 3)
    image = processor([s], mode="infer")["image"][0]
    pixels = torch.cat([s["observation.images.image"][0], s["observation.images.wrist_image"][0]], dim=1)
    two_roundings = ((pixels.float() * torch.tensor(2 / 255)).bfloat16().float() - 1).bfloat16()
    assert torch.equal(image, two_roundings.permute(2, 0, 1))


def test_infer_matches_the_current_training_frame_up_to_rounding(processor):
    samples = make_samples()
    for s in samples:  # all frames at image_size: the training resize is then the identity
        for key in [k for k in s if ".images." in k]:
            s[key] = s[key][:, : CONFIG.image_size[0], : CONFIG.image_size[1]]
    train = processor(samples, mode="train")
    infer = processor([strip_targets(s) for s in samples], mode="infer")
    for key in ("proprio", "text_ids", "text_mask"):
        assert torch.equal(infer[key], train[key])
    assert (infer["image"].float() - train["image"]).abs().max() <= 2**-8  # one bf16 ulp in [0.5, 1)


def test_infer_rejects_cameras_not_at_image_size(processor):
    with pytest.raises(ValueError, match="image_size"):
        processor([strip_targets(make_samples(1)[0])], mode="infer")


def test_cameras_side_by_side_in_minus_one_one(processor):
    s = infer_samples(1)[0]
    s["observation.images.image"] = torch.zeros(1, *CONFIG.image_size, 3, dtype=torch.uint8)
    s["observation.images.wrist_image"] = torch.full((1, *CONFIG.image_size, 3), 255, dtype=torch.uint8)
    image = processor([s], mode="infer")["image"]
    w = CONFIG.image_size[1]
    assert (image[..., :w] == -1).all() and (image[..., w:] == 1).all()


def test_padded_delta_dims_are_zeroed_before_normalization(processor):
    s = make_samples(1, pad_from=14)[0]
    action = processor([s], mode="train")["action"][0]
    scale = 2 / (A_HI - A_LO)
    zero = -1 - scale * A_LO  # normalized physical 0
    torch.testing.assert_close(action[14:, :6], zero[:6].expand(2, 6))
    torch.testing.assert_close(action[14:, 6], (s["action"][14:, 6] * scale[6] - 1))  # gripper is kept
    torch.testing.assert_close(action[:14], s["action"][:14] * scale + zero)


def test_masked_dims_are_zeroed_after_normalization(processor):
    s = make_samples(1)[0]
    s["observation.state_dim_mask"][-2:] = False
    s["action.dim_mask"][3:6] = False
    out = processor([s], mode="train")
    assert (out["proprio"][0, -2:] == 0).all() and (out["proprio"][0, :-2] != 0).any()
    assert (out["action"][0, :, 3:6] == 0).all()
    assert out["action_dim_is_pad"][0].tolist() == [False] * 3 + [True] * 3 + [False]


def test_normalization(processor):
    s = make_samples(1)[0]
    s["observation.state"] = torch.tensor([[0.0, 1, 2, 4, -100, 0, 0, 0.5]])
    s["action"][0] = A_HI * 100
    out = processor([s], mode="train")
    # min/max to [-1, 1], clamped to +-5; a dim with no range is shifted by -min instead
    torch.testing.assert_close(out["proprio"][0], torch.tensor([-1.0, 0, 1, 3, -5, -1, -1, 0.5]))
    assert (out["action"][0, 0] == 5).all()


def test_postprocess_inverts_normalization(processor):
    samples = make_samples()
    actions = processor(samples, mode="train")["action"]
    canonical = processor.postprocess_actions(actions, samples)
    valid = ~torch.stack([s["action.is_pad"] for s in samples])
    torch.testing.assert_close(canonical[valid], torch.stack([s["action"] for s in samples])[valid])


def test_save_load_roundtrip(processor, tmp_path):
    processor.save_pretrained(tmp_path / "p")
    loaded = AutoProcessor.from_pretrained(tmp_path / "p")
    assert isinstance(loaded, ImageWAMProcessor) and loaded.config == CONFIG
    samples = make_samples()
    a, b = processor(samples, mode="train"), loaded(samples, mode="train")
    assert all(torch.equal(a[k], b[k]) for k in a)


def test_released_norm_stats(tmp_path):
    feature = {"global_min": [0.1, -2], "global_max": [1, 2], "stepwise_min": [[0, 0]]}
    (tmp_path / "s.json").write_text(json.dumps({"state": {"default": feature}, "action": {"default": feature}}))
    stats = released_norm_stats(tmp_path / "s.json", "libero")
    assert set(stats["libero"]["action"]) == {"min", "max"}
    assert stats["libero"]["action"]["min"].tolist() == torch.tensor([0.1, -2.0]).tolist()


def _augmenting(tokenizer_file, p=1.0):
    return ImageWAMProcessor(dataclasses.replace(CONFIG, augment_p=p), STATS, tokenizer_file=tokenizer_file)


def test_augmentation_is_seeded_bounded_and_train_only(processor, tokenizer_file):
    augmenting, samples = _augmenting(tokenizer_file), make_samples()
    torch.manual_seed(0)
    a = augmenting(samples, mode="train")
    torch.manual_seed(0)
    b = augmenting(samples, mode="train")
    torch.manual_seed(1)
    c = augmenting(samples, mode="train")
    plain = processor(samples, mode="train")
    for key in ("image", "target_image"):
        assert torch.equal(a[key], b[key]) and not torch.equal(a[key], c[key]) and not torch.equal(a[key], plain[key])
        assert a[key].min() >= -1 and a[key].max() <= 1
    assert all(torch.equal(a[k], plain[k]) for k in a if k not in ("image", "target_image"))
    rng = torch.get_rng_state()
    infer = infer_samples()
    assert torch.equal(augmenting(infer, mode="infer")["image"], processor(infer, mode="infer")["image"])
    assert torch.equal(torch.get_rng_state(), rng)  # inference draws nothing


def test_augmentation_shares_parameters_across_frames_not_cameras(tokenizer_file):
    s = make_samples(1)[0]
    for prefix in ("observation", "future"):  # every camera and frame shows the same picture
        for cam in CONFIG.cameras:
            s[f"{prefix}.images.{cam}"] = make_samples(1)[0]["observation.images.image"]
    for seed in range(5):
        torch.manual_seed(seed)
        out = _augmenting(tokenizer_file)([s], mode="train")
        assert torch.equal(out["image"], out["target_image"])  # frames t and t + H: one draw per camera
        w = CONFIG.image_size[1]
        assert not torch.equal(out["image"][..., :w], out["image"][..., w:])  # cameras: independent draws


def test_augmentation_probability(processor, tokenizer_file):
    augmenting, samples = _augmenting(tokenizer_file, p=0.65), make_samples(1)
    plain = processor(samples, mode="train")["image"]
    torch.manual_seed(0)
    augmented = [not torch.equal(augmenting(samples, mode="train")["image"], plain) for _ in range(200)]
    assert 0.55 < sum(augmented) / 200 < 0.75
