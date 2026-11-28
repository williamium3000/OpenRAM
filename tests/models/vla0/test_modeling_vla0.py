"""VLA-0 on a tiny config (CPU): the common policy contract, and the reference semantics the port relies on (the
bit-exact checks against the reference run on the server: scripts/parity/vla0*.py)."""

import random

import pytest
import torch

from openram.models.vla0 import VLA0Config, VLA0Policy, VLA0Processor
from openram.models.vla0.modeling_vla0 import causal_mask, repetition_penalty
from openram.models.vla0.processing_vla0 import IGNORE_INDEX, action_text, binarize_gripper, parse_action_text
from tests.models.vla0.tiny import make_samples, stateful, tiny_config, tiny_tokenizer
from tests.test_modeling_common import PolicyTesterMixin


class TestVLA0Policy(PolicyTesterMixin):
    policy_class = VLA0Policy
    processor_class = VLA0Processor
    is_deterministic = True  # greedy decoding
    roundtrip_atol = 1.875 / 1000 / 2 + 1e-6  # integers 0..1000 over the widest range: half a step

    @pytest.fixture(autouse=True)
    def _tokenizer(self, tmp_path):
        self.tokenizer_file = tiny_tokenizer(tmp_path)

    def get_config(self):
        # no image augmentation: the overfit smoke test trains and predicts on the same images (the reference's random
        # crop + color jitter in training vs center crop at inference is a deliberate train / eval gap)
        return tiny_config(self.tokenizer_file, crop_size=16, brightness=0.0, contrast=0.0, saturation=0.0, hue=0.0)

    def get_processor(self, config):
        assert isinstance(config, VLA0Config)
        return VLA0Processor(config, tokenizer_file=self.tokenizer_file)

    def get_samples(self, config, n):
        assert isinstance(config, VLA0Config)
        return make_samples(config, n)

    def expected_action_shape(self, config, batch_size):
        assert isinstance(config, VLA0Config)
        return (batch_size, config.horizon, config.action_dim)

    def model_space_actions(self, model_inputs):
        """The labelled answer (action text, <|im_end|>, newline) parsed back into actions."""
        config = self.get_config()
        chars = {d: str(i) for i, d in enumerate(config.token_ids.digits)} | {config.token_ids.space: " "}
        out = []
        for labels in model_inputs["labels"]:
            ids = labels[labels != IGNORE_INDEX].tolist()
            out.append(parse_action_text("".join(chars[i] for i in ids if i in chars), config))
        return torch.stack(out)

    def test_processor_train_infer_consistency(self):
        """Replaces the common P2 check: training images are random crops + color jitter (center crops at inference,
        as the reference) and training sequences carry the answer; the prompt must be the same."""
        _, processor, samples = self._build()
        train, infer = processor(samples, mode="train"), processor(self._strip_targets(samples), mode="infer")
        assert set(infer) <= set(train)
        for t, i, m in zip(train["input_ids"], infer["input_ids"], infer["attention_mask"], strict=True):
            assert torch.equal(t[: int(m.sum())], i[m.bool()])
        assert train["pixel_values"].shape == infer["pixel_values"].shape


@pytest.fixture
def setup(tmp_path):
    torch.manual_seed(0)
    file = tiny_tokenizer(tmp_path)
    config = tiny_config(file)
    return VLA0Policy(config).eval(), VLA0Processor(config, tokenizer_file=file), config


def test_action_text_codec(setup):
    _, _, config = setup
    lo, hi = torch.tensor(config.action_min), torch.tensor(config.action_max)
    a = torch.stack([lo, hi, (lo + hi) / 2])[:2]
    text = action_text(a, config)
    assert text.split(" ")[:7] == ["0"] * 7 and text.split(" ")[7:] == ["1000"] * 7
    torch.testing.assert_close(parse_action_text(text, config), a, rtol=0, atol=1e-6)
    # whole steps only, the last step repeated up to the horizon; unparsable -> the middle of the range
    assert torch.equal(parse_action_text("0 0 0 0 0 0 0 5", config), parse_action_text(" ".join(["0"] * 14), config))
    assert torch.equal(parse_action_text("1  2", config), ((lo + hi) / 2).repeat(config.horizon, 1))
    long = " ".join(["500"] * 7 * (config.horizon + 3))
    assert parse_action_text(long, config).shape == (config.horizon, config.action_dim)


def test_binarize_gripper():
    a = torch.tensor([[0.3, 1.0], [0.1, -1.0], [0.2, 0.0], [0.4, 0.2], [0.5, -0.7]])
    assert binarize_gripper(a)[:, 1].tolist() == [1.0, -1.0, -1.0, 1.0, -1.0]
    assert torch.equal(binarize_gripper(a)[:, 0], a[:, 0])


def test_prompt_and_labels(setup):
    _, processor, config = setup
    sample = make_samples(config, 1)[0]
    batch = processor([sample], mode="train")
    ids, labels = batch["input_ids"][0], batch["labels"][0]
    prompt = processor.encode(processor.prompt(sample["task"]))
    assert ids[: len(prompt)].tolist() == prompt and (labels[: len(prompt)] == IGNORE_INDEX).all()
    assert (ids == config.token_ids.image_pad).sum() == config.num_image_tokens
    text = action_text(processor.target_actions(sample), config)
    answer = labels[len(prompt) :]
    assert len(answer) == len(text) + 2 and answer[len(text)] == config.token_ids.im_end  # + <|im_end|>, "\n"
    assert processor.tokenizer.decode(ids[len(prompt) : len(prompt) + len(text)].tolist()) == text
    assert batch["pixel_values"].shape == (config.num_image_tokens * 4, 3 * 2 * config.vision.patch_size**2)


def test_masked_action_augmentation(tmp_path):
    file = tiny_tokenizer(tmp_path)
    config = tiny_config(file, mask_max_fraction=0.4, mask_skip_prob=0.0)
    processor = VLA0Processor(config, tokenizer_file=file)
    sample = make_samples(config, 1)[0]
    random.seed(3)
    batch = processor([sample], mode="train")
    random.seed(3)
    frac = random.uniform(0, 0.4) if random.random() >= 0.0 else 0.0
    text = action_text(processor.target_actions(sample), config)
    n_prompt = len(processor.encode(processor.prompt(sample["task"])))
    masked = batch["labels"][0, n_prompt : n_prompt + len(text)] == IGNORE_INDEX
    assert int(masked.sum()) == int(len(text) * frac) > 0
    assert (batch["input_ids"][0, n_prompt : n_prompt + len(text)][masked] == config.token_ids.question_mark).all()


def test_ensemble_matches_the_docs_formula(setup):
    """a_t = (c_t[0] + w * sum_k c_{t-k}[k]) / (1 + w * n): the chunk of k steps ago contributes its step k."""
    _, _, config = setup
    policy = VLA0Policy(stateful(config))
    g = torch.Generator().manual_seed(0)
    chunks = [torch.randn(config.horizon, config.action_dim, generator=g) for _ in range(5)]
    state: list = []
    for t, c in enumerate(chunks):
        out, state = policy.ensemble(state, c)
        older = [chunks[t - k][k] for k in range(1, min(config.horizon, t + 1))]
        expected = (c[0] + 0.5 * sum(older, torch.zeros(config.action_dim))) / (1 + 0.5 * len(older))
        torch.testing.assert_close(out[0], expected, rtol=1e-6, atol=1e-6)


def test_stateful_policy_returns_one_ensembled_action(setup):
    policy, processor, config = setup
    policy = VLA0Policy(stateful(config)).eval()
    sample = make_samples(config, 1)[0]
    inputs = processor([sample], mode="infer")
    state = policy.init_state(1)
    first = policy.predict_action(inputs, state=state)
    second = policy.predict_action(inputs, state=first.state)
    assert first.actions.shape == (1, 1, config.action_dim) and second.actions.shape == (1, 1, config.action_dim)
    chunk = parse_action_text(policy.text(policy.generate(inputs["input_ids"], inputs["pixel_values"],
                                                          inputs["image_grid_thw"])), config)  # fmt: skip
    torch.testing.assert_close(second.actions[0, 0], (chunk[0] + 0.5 * chunk[1]) / 1.5, rtol=0, atol=1e-6)
    assert policy.reset_state(second.state, torch.tensor([True])) == [[]]


def test_repetition_penalty():
    scores = torch.tensor([[2.0, -2.0, 1.0, -1.0]])
    out = repetition_penalty(torch.tensor([[0, 1, 1]]), scores, 2.0)
    assert out.tolist() == [[1.0, -4.0, 1.0, -1.0]]


def test_causal_mask():
    x = torch.zeros(2, 3, 4)
    assert causal_mask(None, x, 0, False) is None and causal_mask(torch.ones(2, 3), x, 0, False) is None
    assert causal_mask(torch.ones(2, 4), x[:, :1], 3, False) is None  # one new token: nothing to mask
    m = causal_mask(torch.tensor([[1, 1, 1], [1, 1, 0]]), x, 0, False)
    assert m is not None
    blocked = m == torch.finfo(torch.float32).min
    assert blocked[0, 0].tolist() == [[False, True, True], [False, False, True], [False, False, False]]
    assert blocked[1, 0].tolist() == [[False, True, True], [False, False, True], [False, False, True]]


def test_cached_decoding_matches_full_recompute(setup):
    """Each decoding step's logits with the KV cache = a full forward over the sequence so far (fp32)."""
    policy, processor, config = setup
    inputs = processor(make_samples(config, 1), mode="infer")
    ids = policy.generate(inputs["input_ids"], inputs["pixel_values"], inputs["image_grid_thw"])
    seq = torch.cat([inputs["input_ids"][0], ids])[None]
    with torch.no_grad():
        logits = policy.logits(seq, torch.ones_like(seq), inputs["pixel_values"], inputs["image_grid_thw"])
    n = inputs["input_ids"].shape[1]
    greedy = []
    for i in range(len(ids)):
        s = repetition_penalty(seq[:, : n + i], logits[:, n + i - 1].float(), config.repetition_penalty)
        allowed = torch.tensor([*config.token_ids.digits, config.token_ids.space, config.token_ids.im_end])
        greedy.append(int(allowed[s[0, allowed].argmax()]))
    assert greedy == ids.tolist()
