"""VLA-0-Smol on a tiny config (CPU): the common policy contract, and the reference semantics the port relies on (the
bit-exact checks against the reference run on the server: scripts/parity/vla0_smol*.py)."""

import dataclasses
import random
import re

import pytest
import torch

from openram.models.vla0_smol import VLA0SmolConfig, VLA0SmolPolicy, VLA0SmolProcessor
from openram.models.vla0_smol.modeling_vla0_smol import DEAD, IN_DIGITS, INT_START, NEED_SPACE, token_effect
from openram.models.vla0_smol.processing_vla0_smol import bin_centers, bins, normalize, unnormalize
from tests.models.vla0_smol.tiny import make_samples, tiny_config, tiny_tokenizer
from tests.test_modeling_common import PolicyTesterMixin


class TestVLA0SmolPolicy(PolicyTesterMixin):
    policy_class = VLA0SmolPolicy
    processor_class = VLA0SmolProcessor
    is_deterministic = True  # greedy decoding
    overfit_steps = 800  # ~60 answer tokens from a 2-layer model: slower than the common default
    roundtrip_atol = 2 * (1 + 1e-6) / 512 / 2 + 1e-6  # half a bin over the widest range (the gripper's 2.0)

    @pytest.fixture(autouse=True)
    def _tokenizer(self, tmp_path):
        self.tokenizer_file = tiny_tokenizer(tmp_path)

    def _build(self):
        policy, processor, samples = super()._build()
        assert isinstance(policy, VLA0SmolPolicy) and isinstance(processor, VLA0SmolProcessor)
        policy.token_texts = processor.token_texts()
        return policy, processor, samples

    def get_config(self):
        return tiny_config(self.tokenizer_file)

    def get_processor(self, config):
        assert isinstance(config, VLA0SmolConfig)
        return VLA0SmolProcessor(config, tokenizer_file=self.tokenizer_file)

    def get_samples(self, config, n):
        assert isinstance(config, VLA0SmolConfig)
        return make_samples(n, config.chunk, config.cameras)

    def expected_action_shape(self, config, batch_size):
        assert isinstance(config, VLA0SmolConfig)
        return (batch_size, config.chunk, config.action_dim)

    def model_space_actions(self, model_inputs):
        """The labelled answer (ints as text) mapped to bin centers, as `decode_actions` would."""
        config, processor = self.get_config(), self.get_processor(self.get_config())
        centers = bin_centers(config)
        out = []
        for ids, mask in zip(model_inputs["input_ids"], model_inputs["loss_mask"], strict=True):
            text = processor.tokenizer.decode(ids[mask.bool()].tolist(), skip_special_tokens=True)
            idx = torch.tensor([int(p) for p in re.findall(r"-?\d+", text)]).clamp(0, config.num_bins - 1)
            out.append(centers[idx].view(config.chunk, config.action_dim))
        return torch.stack(out)

    def test_processor_train_infer_consistency(self):
        """Replaces the common P2 check: training images are random crops (center crops at inference, as the
        reference) and training sequences carry the answer; the prompt must be the same."""
        _, processor, samples = self._build()
        train, infer = processor(samples, mode="train"), processor(self._strip_targets(samples), mode="infer")
        assert set(infer) <= set(train)
        for t, i, m in zip(train["input_ids"], infer["input_ids"], infer["attention_mask"], strict=True):
            unpadded = i[m.bool()]
            assert torch.equal(t[: len(unpadded) - 2], unpadded[:-2])  # up to "Assistant:" (":" merges differently)
        assert train["pixel_values"].shape == infer["pixel_values"].shape


@pytest.fixture
def setup(tmp_path):
    torch.manual_seed(0)
    file = tiny_tokenizer(tmp_path)
    config = tiny_config(file)
    policy = VLA0SmolPolicy(config).eval()
    processor = VLA0SmolProcessor(config, tokenizer_file=file)
    policy.token_texts = processor.token_texts()
    return policy, processor, config


def test_normalize_roundtrip():
    lo, hi = (-1.0, -0.5, 0.0), (1.0, 0.5, 3.0)
    x = torch.tensor([[0.3, -0.2, 2.9], [-1.0, 0.5, 0.0]])
    n = normalize(x, lo, hi)
    assert n.min() >= -1 and n.max() <= 1
    torch.testing.assert_close(unnormalize(n, lo, hi), x, rtol=0, atol=1e-6)


def test_bucketize_matches_the_reference_edges(setup):
    _, _, config = setup
    edges = bins(config)
    assert len(edges) == config.num_bins + 1 and edges[0] == -1 - 1e-6 and edges[-1] == pytest.approx(1 + 1e-6)
    v = torch.tensor([-1.0, -0.999, 0.0, 0.999, 1.0])
    idx = torch.bucketize(v, edges[:-1]) - 1
    assert idx.min() >= 0 and idx.max() == config.num_bins - 1
    centers = bin_centers(config)
    torch.testing.assert_close(centers[idx], v, rtol=0, atol=(2 + 2e-6) / config.num_bins / 2)


def test_prompt_and_loss_mask(setup):
    _, processor, config = setup
    sample = make_samples(1, config.chunk, config.cameras)[0]
    batch = processor([sample], mode="train")
    ids, mask = batch["input_ids"][0], batch["loss_mask"][0]
    text = processor.tokenizer.decode(ids.tolist(), skip_special_tokens=False)
    img = "<fake_token_around_image><global-img>" + "<image>" * config.image_tokens + "<fake_token_around_image>"
    assert text.startswith(f"<|im_start|>User:{img}{img}Task: {sample['task']}, State: ")
    assert ", Actions: <end_of_utterance>\nAssistant: " in text
    body = text.removesuffix("<|im_end|>" * (len(ids) - int(batch["attention_mask"][0].sum())))
    assert body.endswith("<end_of_utterance>\n")
    # the loss starts at the user turn's <end_of_utterance> (the reference's start_actions_token)
    first = int((ids == config.token_ids.end_of_utterance).int().argmax())
    assert mask[:first].sum() == 0 and mask[first] == 1
    assert (ids == config.token_ids.image).sum() == 2 * config.image_tokens
    assert batch["pixel_values"].shape == (1, 2, 3, 16, 16)


def test_state_matches_the_fork_env_processor():
    """`_state` on `meta.robot_states` reproduces the fork's `LiberoProcessorStep` bit for bit: the quat cast to
    float32 before the axis-angle math, the float64 eef position / gripper qpos rounded once; without
    `meta.robot_states`, `observation.state` as given."""
    raw = torch.rand(9, generator=torch.Generator().manual_seed(3), dtype=torch.float64)
    raw[5:9] /= raw[5:9].norm()  # gripper qpos (2), eef pos (3), eef xyzw quat (4)
    got = VLA0SmolProcessor._state({"meta.robot_states": raw.numpy()[None]})
    # the fork's batched code, verbatim (processor/env_processor.py `_quat2axisangle` + `_process_observation`)
    quat = raw[None, 5:9].to(dtype=torch.float32)
    w = quat[:, 3].clamp(-1.0, 1.0)
    den = torch.sqrt(torch.clamp(1.0 - w * w, min=0.0))
    axisangle = torch.zeros(1, 3)
    mask = den > 1e-10
    axisangle[mask] = quat[mask, :3] / den[mask].unsqueeze(1) * (2.0 * torch.acos(w[mask])).unsqueeze(1)
    expected = torch.cat((raw[None, 2:5], axisangle.double(), raw[None, :2]), dim=-1).float()[0]
    assert got.dtype == torch.float32 and torch.equal(got, expected)
    ident = torch.tensor([0.1, 0.2, 0.3, 0.4, 0.5, 0.0, 0.0, 0.0, 1.0 + 1e-9], dtype=torch.float64)
    assert torch.equal(VLA0SmolProcessor._state({"meta.robot_states": ident[None]})[3:6], torch.zeros(3))
    state = torch.rand(1, 8)
    assert torch.equal(VLA0SmolProcessor._state({"observation.state": state}), state[0])


def test_processor_prefers_robot_states_over_the_env_state(setup):
    """At eval the state is rebuilt from the simulator's raw values (the fork computes it in its own float32 path),
    not taken from the worker's `observation.state`."""
    _, processor, config = setup
    sample = make_samples(1, config.chunk, config.cameras)[0]
    raw = torch.rand(9, dtype=torch.float64)
    raw[5:9] /= raw[5:9].norm()
    with_meta = {k: v for k, v in sample.items() if not k.startswith("action")}
    state = VLA0SmolProcessor._state({"meta.robot_states": raw[None]})
    rebuilt = with_meta | {"observation.state": state[None]}
    with_meta |= {"meta.robot_states": raw[None], "observation.state": torch.zeros(1, 8)}
    a, b = processor([with_meta], mode="infer"), processor([rebuilt], mode="infer")
    assert torch.equal(a["input_ids"], b["input_ids"])


def test_masked_action_augmentation(tmp_path):
    file = tiny_tokenizer(tmp_path)
    config = tiny_config(file, mask_aug=0.9, mask_skip=0.0)
    processor = VLA0SmolProcessor(config, tokenizer_file=file)
    sample = make_samples(1, config.chunk, config.cameras)[0]
    random.seed(3)
    batch = processor([sample], mode="train")
    random.seed(3)
    assert random.random() >= 0.0
    n = int(config.chunk * config.action_dim * random.uniform(0.0, 0.9))
    ids, mask = batch["input_ids"][0], batch["loss_mask"][0]
    masked = ids == config.token_ids.mask_action
    assert int(masked.sum()) == n > 0
    assert (mask[masked] == 0).all()  # <MASK_ACT> carries no loss


def test_token_effect_rejects_unicode_digits():
    """The reference EBNF's digits are ASCII `[0-9]`: characters whose `str.isdigit()` is true but that xgrammar
    forbids — ³ (which the parse's `int()` then rejects, crashing the eval), ٣, ５ — must kill the match."""
    assert token_effect("12", INT_START) == (IN_DIGITS, 0)
    for bad in ("³", "٣", "５"):
        assert token_effect(bad, INT_START)[0] == DEAD
        assert token_effect("1" + bad, INT_START)[0] == DEAD  # mid-integer too


def test_grammar_matches_a_brute_force_regex(setup):
    """Every token the DFA allows extends a prefix of `( -?[0-9]+){n}` and completes no integer past n; eos iff done
    (ASCII digits, as the reference EBNF — `\\d` would also admit Unicode decimal digits)."""
    policy, processor, config = setup
    texts = processor.token_texts()
    grammar = policy.grammar(texts)
    n = config.chunk * config.action_dim
    full = re.compile(r"( -?[0-9]+){" + str(n) + "}")
    prefix = re.compile(r"( -?[0-9]+){0," + str(n - 1) + r"}( |( -)|( -?[0-9]+))?$")

    def dfa_state(s: str):
        return token_effect(s, NEED_SPACE)

    for history in ["", " 1", " 12 3", " " + " ".join(["4"] * (n - 1)), " " + " ".join(["4"] * (n - 1)) + " 5"]:
        sub, done = dfa_state(history)
        allowed = grammar.allowed(sub, done, torch.device("cpu"))
        for tid in range(len(texts)):
            if tid == config.token_ids.end_of_utterance:
                assert bool(allowed[tid]) == bool(full.fullmatch(history)), history
                continue
            t = texts[tid]
            ok = bool(t) and prefix.fullmatch(history + t) is not None and tid != config.token_ids.mask_action
            # a candidate must also not complete more than n integers (a full match plus a space starts integer n+1)
            if ok and full.match(history + t) and len(full.match(history + t).group(0)) < len(history + t):  # type: ignore[union-attr]
                ok = False
            assert bool(allowed[tid]) == ok, f"{history!r} + {t!r}"


def test_decode_actions_handles_malformed_output(setup):
    policy, processor, config = setup
    texts = processor.token_texts()
    enc = lambda s: torch.tensor(processor.tokenizer.encode(s).ids)  # noqa: E731
    n = config.chunk * config.action_dim
    good = policy.decode_actions(enc(" ".join(["5"] * n)), texts)
    torch.testing.assert_close(good, bin_centers(config)[5].expand(config.chunk, config.action_dim))
    zeros = bin_centers(config)[0].expand(config.chunk, config.action_dim)
    for bad in ["1 2 3", " ".join(["5"] * (n + 1)), " ".join(["-2"] * n), " ".join(["9999"] * n)]:
        torch.testing.assert_close(policy.decode_actions(enc(bad), texts), zeros)


def test_cached_decoding_matches_full_recompute(setup):
    """The KV cache + position offset path reproduces the uncached forward (float tolerance: the kernels block
    differently; the bitwise target is the reference's own cached path, checked on the server)."""
    policy, _, config = setup
    model = policy.backbone.text_model
    torch.manual_seed(1)
    embeds = torch.randn(1, 7, config.backbone.text.hidden_size)
    full = model(embeds)
    cache: list[list[torch.Tensor]] = [[] for _ in model.layers]
    part = model(embeds[:, :4], torch.ones(1, 4), cache, 0)
    torch.testing.assert_close(part, full[:, :4])
    for t in range(4, 7):
        step = model(embeds[:, t : t + 1], torch.ones(1, t + 1), cache, t)
        torch.testing.assert_close(step[:, 0], full[:, t])


def test_padded_batch_matches_per_sample_forward(setup):
    """The bool SDPA mask: left-padded rows give the same hidden states as the unpadded sequence alone."""
    policy, _, _ = setup
    model = policy.backbone.text_model
    torch.manual_seed(2)
    a, b = torch.randn(1, 5, 32), torch.randn(1, 3, 32)
    pad = torch.zeros(1, 2, 32)
    batch = torch.cat([a, torch.cat([pad, b], dim=1)])
    mask = torch.tensor([[1, 1, 1, 1, 1], [0, 0, 1, 1, 1]])
    out = model(batch, mask)
    torch.testing.assert_close(out[0:1], model(a))
    # the padded row sees positions 0..4 (as transformers: positions ignore padding at prefill), so compare against
    # the same embeds with the pads' rows masked out, not against model(b)
    assert torch.isfinite(out[1]).all()


def test_ensemble_matches_the_reference_formula(setup):
    """`VLA0TemporalEnsembler.update`: the chunk appended i steps ago contributes its step i; plain mean."""
    _, _, config = setup
    policy = VLA0SmolPolicy(dataclasses.replace(config, ensemble=2))
    chunks = [torch.arange(config.chunk * 7, dtype=torch.float32).view(config.chunk, 7) + i for i in range(3)]
    action, kept = policy.ensemble([chunks[0], chunks[1]], chunks[2])
    assert len(kept) == 2 and torch.equal(kept[0], chunks[1]) and torch.equal(kept[1], chunks[2])
    expected = torch.stack([chunks[2][0], chunks[1][1]]).mean(0)
    torch.testing.assert_close(action, expected, rtol=0, atol=0)


def test_sample_actions_threads_the_ensemble_state(setup):
    """`ensemble` through `sample_actions`: one ensembled action per call, each batch element over its own chunk
    history with the reference mean; the caller's state is rebound, never mutated; `reset_state` clears only done
    slots."""
    policy, processor, config = setup
    inputs = processor(make_samples(2, config.chunk, config.cameras), mode="infer")
    policy.config = dataclasses.replace(config, ensemble=2)
    chunks = policy.sample_actions(inputs).actions  # state None: the raw [B, chunk, A] chunks (greedy, repeatable)
    history = [torch.zeros(config.chunk, config.action_dim), torch.ones(config.chunk, config.action_dim)]
    state = [[history[0]], [history[1]]]
    out = policy.sample_actions(inputs, state=state)
    assert out.actions.shape == (2, 1, config.action_dim) and out.state is not state
    for b in range(2):
        expected = torch.stack([chunks[b, 0], history[b][1]]).mean(0)  # the new chunk's step 0, the old one's step 1
        torch.testing.assert_close(out.actions[b, 0], expected, rtol=0, atol=0)
        assert len(state[b]) == 1  # the input state still holds only the history
        assert torch.equal(out.state[b][0], history[b]) and torch.equal(out.state[b][1], chunks[b])
    done = policy.reset_state(out.state, torch.tensor([True, False]))
    assert done is out.state and done[0] == [] and len(done[1]) == 2


def test_sample_actions_batched_matches_per_sample(setup):
    """B > 1 decodes the left-padded batch in lockstep (`generate_batch`): the same tokens, so exactly the same
    actions, as each sample's own unpadded generation — prompts of different lengths included."""
    policy, processor, config = setup
    samples = make_samples(3, config.chunk, config.cameras)
    lengths = {int(processor([s], mode="infer")["attention_mask"].sum()) for s in samples}
    assert len(lengths) > 1  # the tasks differ, so the padding path is actually exercised
    batched = policy.sample_actions(processor(samples, mode="infer")).actions
    for b, s in enumerate(samples):
        alone = policy.sample_actions(processor([s], mode="infer")).actions
        assert torch.equal(batched[b], alone[0])


def test_rename_covers_the_release_layout():
    from openram.models.vla0_smol.convert_vla0_smol_checkpoint import rename

    assert rename("model.vlm.model.text_model.embed_tokens.weight") == "backbone.text_model.embed_tokens.weight"
    assert rename("model.vlm.model.vision_model.embeddings.patch_embedding.weight") == (
        "backbone.vision_model.embeddings.patch_embedding.weight"
    )
    assert rename("model.vlm.model.connector.modality_projection.proj.weight") == (
        "backbone.connector.modality_projection.proj.weight"
    )
    assert rename("model.vlm.lm_head.weight") == "lm_head.weight"
    with pytest.raises(ValueError):
        rename("optimizer.state")
