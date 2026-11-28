"""ReconVLA on a tiny config (CPU): the common policy contract, and the reference semantics the port relies on."""

import dataclasses

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from openram.models.reconvla import ReconVLAConfig, ReconVLAPolicy, ReconVLAProcessor
from openram.models.reconvla.modeling_reconvla import causal_mask, cosine_schedule, rope_table, sincos_2d
from openram.models.reconvla.processing_reconvla import IGNORE_INDEX, IMAGE_TOKEN
from tests.models.reconvla.tiny import N_BINS, make_samples, tiny_config, tiny_tokenizer
from tests.test_modeling_common import PolicyTesterMixin


class TestReconVLAPolicy(PolicyTesterMixin):
    policy_class = ReconVLAPolicy
    processor_class = ReconVLAProcessor
    is_deterministic = True  # greedy decoding
    roundtrip_atol = 1 / (N_BINS - 1) + 1e-9  # values come back as bin centers: half a bin width

    @pytest.fixture(autouse=True)
    def _tokenizer(self, tmp_path):
        self.tokenizer_file = tiny_tokenizer(tmp_path)

    def get_config(self):
        return tiny_config(self.tokenizer_file)

    def get_processor(self, config):
        assert isinstance(config, ReconVLAConfig)
        return ReconVLAProcessor(config, tokenizer_file=self.tokenizer_file)

    def get_samples(self, config, n):
        assert isinstance(config, ReconVLAConfig)
        return make_samples(config, n)

    def expected_action_shape(self, config, batch_size):
        assert isinstance(config, ReconVLAConfig)
        return (batch_size, config.action_horizon, config.action_dim)

    def model_space_actions(self, model_inputs):
        """The labelled value ids (the answer but its final <|im_end|>) as bin indices."""
        config = self.get_config()
        out = []
        for labels in model_inputs["labels"]:
            ids = labels[labels != IGNORE_INDEX][:-1]
            out.append((config.tokenizer_vocab_size - ids - 1).clamp(0, config.n_bins - 2).float())
        return torch.stack(out).view(len(out), config.action_horizon, config.action_dim)

    def test_processor_train_infer_consistency(self):
        """Replaces the common P2 check: by the reference's design, training images use another layout (calvin_json.py:
        173 / 161 rows + JPEG) than the eval server (167 / 167), and training prompts carry the answer. The prompt up
        to " ASSISTANT:" must be the same."""
        _, processor, samples = self._build()
        train, infer = processor(samples, mode="train"), processor(self._strip_targets(samples), mode="infer")
        assert set(infer) <= set(train)
        for t, i, m in zip(train["input_ids"], infer["input_ids"], infer["attention_mask"], strict=True):
            assert torch.equal(t[: int(m.sum())], i[m])
        assert train["pixel_values"].shape == infer["pixel_values"].shape


@pytest.fixture
def setup(tmp_path):
    torch.manual_seed(0)
    file = tiny_tokenizer(tmp_path)
    config = tiny_config(file)
    return ReconVLAPolicy(config).eval(), ReconVLAProcessor(config, tokenizer_file=file), config


def test_rope_table_matches_the_reference_formula():
    cos, sin = rope_table(8, 10000.0, 16)
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, 8, 2).float() / 8))
    emb = torch.cat([torch.outer(torch.arange(16).float(), inv_freq)] * 2, dim=-1)
    assert torch.equal(cos, emb.cos()) and torch.equal(sin, emb.sin()) and cos.device.type == "cpu"


def test_causal_mask_is_additive_min_above_the_diagonal_and_on_padding():
    m = causal_mask(torch.tensor([[True, True, False]]), torch.float32)
    lo = torch.finfo(torch.float32).min
    expected = torch.tensor([[0.0, lo, lo], [0.0, 0.0, lo], [0.0, 0.0, lo]])
    assert torch.equal(m[0, 0], expected)


def test_kv_cache_decoding_equals_the_full_sequence(setup):
    """Greedy decoding with the KV cache gives the logits a full forward over prompt + generated ids gives."""
    policy, processor, config = setup
    inputs = processor([{k: v for k, v in make_samples(config, 1)[0].items() if k != "action"}], mode="infer")
    embeds = policy.encode_observation(inputs)[0]
    tokens = policy.generate(embeds)
    assert 1 <= len(tokens) <= config.max_new_tokens
    full = torch.cat([embeds, policy.llm.embed_tokens(torch.tensor(tokens[:-1]))[None]], dim=1)
    n = full.shape[1]
    mask = causal_mask(torch.ones(1, n, dtype=torch.bool), full.dtype)
    hidden = policy.llm(full, torch.arange(n)[None], mask, None, eager=True)
    logits = F.linear(hidden, policy.lm_head.weight[: config.inference_vocab_size])[0, embeds.shape[1] - 1 :]
    # greedy with the repetition penalty: replay it on the full-sequence logits
    for step, token in enumerate(tokens):
        score = logits[step].clone()
        seen = torch.tensor(tokens[:step], dtype=torch.long)
        s = score[seen]
        score[seen] = torch.where(s < 0, s * config.repetition_penalty, s / config.repetition_penalty)
        assert int(score.argmax()) == token


def test_generation_stops_at_eos_and_uses_only_the_inference_vocabulary(setup):
    policy, processor, config = setup
    with torch.no_grad():  # make the first non-inference id the best logit everywhere: it must never be chosen
        policy.lm_head.weight[config.inference_vocab_size] = (
            100 * policy.lm_head.weight[: config.inference_vocab_size].abs().max()
        )
        policy.lm_head.weight[config.eos_token_ids[0]] = 50 * policy.lm_head.weight.abs().max()
    inputs = processor([{k: v for k, v in make_samples(config, 1)[0].items() if k != "action"}], mode="infer")
    out = policy.predict_action(inputs)
    assert out.aux["tokens"] == [[config.eos_token_ids[0]]]
    assert (out.actions == -1).all()  # nothing generated before eos: the client pads with 0.0
    assert torch.equal(
        processor.postprocess_actions(out.actions, []), torch.zeros_like(out.actions, dtype=torch.float64)
    )


def test_inference_rounds_pixels_and_features_to_float16(setup):
    policy, _, _ = setup
    pixels = torch.rand(1, 3, 8, 8) * 2 - 1
    with torch.no_grad():
        feats = policy.vision(pixels.half().float()).half().float()
        expected = policy.mm_projector(feats)
        got = policy.image_features(pixels.to(torch.float16))
    assert torch.equal(got, expected)


def test_training_splices_image_tokens_and_masks_them_out_of_the_loss(setup):
    policy, processor, config = setup
    inputs = processor(make_samples(config, 2), mode="train")
    ids = inputs["input_ids"][0][inputs["attention_mask"][0]]
    assert int((ids == IMAGE_TOKEN).sum()) == 1
    embeds, start = policy.embed(ids, torch.zeros(config.image_tokens, config.llm.hidden_size))
    assert (
        len(embeds) == len(ids) - 1 + config.image_tokens and (embeds[start : start + config.image_tokens] == 0).all()
    )
    policy.train()
    torch.manual_seed(0)
    out = policy(**inputs)
    assert set(out.loss_dict) == {"lm", "vm"}
    torch.testing.assert_close(out.loss, out.loss_dict["lm"] + out.loss_dict["vm"])
    # a fresh denoiser predicts 0: the reconstruction loss is E[eps^2] ~ 1 (the released fine-tune starts at 1.00)
    assert 0.8 < out.loss_dict["vm"].item() < 1.2


def test_cosine_schedule_matches_guided_diffusion():
    sqrt_a, sqrt_1ma = cosine_schedule(1000)

    def alpha_bar(t):
        return np.cos((t + 0.008) / 1.008 * np.pi / 2) ** 2

    expected = alpha_bar(np.arange(1, 1001) / 1000) / alpha_bar(0)
    np.testing.assert_allclose(sqrt_a[:-1] ** 2, expected[:-1], rtol=1e-6)  # the last beta is clipped to 0.999
    np.testing.assert_allclose(sqrt_a**2 + sqrt_1ma**2, 1.0)


def test_sincos_2d_layout():
    emb = sincos_2d(8, 3)  # [9, 8]: column (w) dims first, then row (h) dims; per axis sin then cos
    assert emb.shape == (9, 8)
    np.testing.assert_allclose(emb[4, :2], np.sin([1.0, 1.0 / 100]))  # token (h=1, w=1)
    np.testing.assert_allclose(emb[1, 4:6], np.sin([0.0, 0.0]))  # token (h=0, w=1): row 0


def test_gradient_checkpointing_gives_the_same_loss_and_gradients(setup):
    policy, processor, config = setup
    inputs = processor(make_samples(config, 2), mode="train")
    policy.train()
    results = []
    for checkpointing in (False, True):
        policy.config = dataclasses.replace(config, gradient_checkpointing=checkpointing)
        policy.zero_grad()
        torch.manual_seed(1)
        out = policy(**inputs)
        out.loss.backward()
        results.append(
            (out.loss.detach(), {n: p.grad.clone() for n, p in policy.named_parameters() if p.grad is not None})
        )
    (l0, g0), (l1, g1) = results
    assert torch.equal(l0, l1) and all(torch.equal(g0[n], g1[n]) for n in g0)


def test_config_validates_rows():
    with pytest.raises(ValueError, match="rows"):
        dataclasses.replace(ReconVLAPolicy.config_class(), train_rows=(100, 100))
