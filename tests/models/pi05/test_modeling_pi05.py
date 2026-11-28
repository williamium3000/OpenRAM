"""π0.5 on a tiny config (CPU): the common policy contract, and the reference semantics the port relies on."""

import math

import pytest
import torch
import torch.nn.functional as F

from openram.models.pi05 import Pi05Config, Pi05Policy, Pi05Processor
from openram.models.pi05.modeling_pi05 import MASK_VALUE, RMSNorm, attention_mask_4d, time_embedding
from tests.models.pi05.tiny import make_samples, tiny_config, tiny_tokenizer
from tests.test_modeling_common import PolicyTesterMixin


class TestPi05Policy(PolicyTesterMixin):
    policy_class = Pi05Policy
    processor_class = Pi05Processor
    # The loss reads the VLM only through the K / V of its layers: its last layer's output (attention out-projection,
    # MLP) and final norm never reach it (openpi trains with DDP find_unused_parameters=True for this).
    last = f"vlm.layers.{tiny_config().vlm.num_layers - 1}"
    params_allowed_without_grad = (f"{last}.self_attn.o_proj", f"{last}.post_attention_layernorm", f"{last}.mlp",
                                   "vlm.norm")  # fmt: skip

    @pytest.fixture(autouse=True)
    def _tokenizer(self, tmp_path):
        self.tokenizer_file = tiny_tokenizer(tmp_path)

    def get_config(self):
        return tiny_config(augment=False)

    def get_processor(self, config):
        assert isinstance(config, Pi05Config)
        return Pi05Processor(config, tokenizer_file=self.tokenizer_file)

    def get_samples(self, config, n):
        assert isinstance(config, Pi05Config)
        return make_samples(config, n)

    def expected_action_shape(self, config, batch_size):
        assert isinstance(config, Pi05Config)
        return (batch_size, config.action_horizon, config.action_dim)


@pytest.fixture
def setup(tmp_path):
    torch.manual_seed(0)
    config = tiny_config(augment=False)
    policy = Pi05Policy(config).eval()
    for name, p in policy.named_parameters():  # adaRMS / norms are zero-initialized: make every path non-trivial
        if "dense" in name or "norm" in name:
            torch.nn.init.normal_(p, std=0.1)
    processor = Pi05Processor(config, tokenizer_file=tiny_tokenizer(tmp_path))
    samples = make_samples(config, 2)
    inputs = processor(samples, mode="train")
    return policy, inputs


def test_cached_inference_velocity_equals_the_joint_training_forward(setup):
    """The prefix K / V cache + suffix path (inference) computes the same velocity as one joint forward over [prefix;
    suffix] (training): the loss with given noise / time equals the MSE against the cached path's velocity."""
    policy, inputs = setup
    action = inputs.pop("action")
    noise = torch.randn(action.shape, generator=torch.Generator().manual_seed(1))
    t = torch.tensor([0.3, 0.9])
    with torch.no_grad():
        loss = policy(action=action, noise=noise, time=t, **inputs).loss
        x_t = t[:, None, None] * noise + (1 - t[:, None, None]) * action
        v = policy.velocity(policy.encode_observation(inputs), x_t, t)
    torch.testing.assert_close(loss, F.mse_loss(noise - action, v), rtol=1e-5, atol=0)


def test_masked_prompt_tokens_and_image_slots_do_not_change_the_actions(setup):
    """Padded prompt tokens and masked image slots only add masked keys: their content is irrelevant."""
    policy, inputs = setup
    inputs.pop("action")
    ref = policy.predict_action(inputs, generator=torch.Generator().manual_seed(0)).actions
    changed = dict(inputs)
    changed["tokens"] = torch.where(inputs["token_mask"], inputs["tokens"], 7)
    changed["image_2"] = torch.randint_like(inputs["image_2"], 256)
    out = policy.predict_action(changed, generator=torch.Generator().manual_seed(0)).actions
    torch.testing.assert_close(out, ref, rtol=0, atol=0)


def test_attention_mask_blocks():
    """big_vision's block mask: the prefix (block 0) is bidirectional, the suffix (block 1) sees the prefix and itself,
    the prefix never sees the suffix, padded tokens are never attended to."""
    pad = torch.tensor([[True, True, False, True, True]])
    block_start = torch.tensor([[0, 0, 0, 1, 0]])
    m = attention_mask_4d(pad, block_start)[0, 0] == 0
    expected = torch.tensor(
        [[1, 1, 0, 0, 0], [1, 1, 0, 0, 0], [0, 0, 0, 0, 0], [1, 1, 0, 1, 1], [1, 1, 0, 1, 1]], dtype=torch.bool
    )
    assert torch.equal(m, expected)
    assert attention_mask_4d(pad, block_start).dtype == torch.float32
    assert attention_mask_4d(pad, block_start).min() == torch.tensor(MASK_VALUE, dtype=torch.float32)


def test_time_embedding_is_openpi_sinusoid():
    t = torch.tensor([0.25, 1.0])
    emb = time_embedding(t, 8)
    period = 4e-3 * (4.0 / 4e-3) ** torch.linspace(0, 1, 4, dtype=torch.float64)
    x = t.double()[:, None] * (2 * math.pi / period)[None]
    assert emb.dtype == torch.float32
    torch.testing.assert_close(emb, torch.cat([x.sin(), x.cos()], 1).float(), rtol=1e-6, atol=1e-7)


def test_adaptive_rmsnorm_starts_as_identity_with_a_closed_gate():
    norm = RMSNorm(4, 1e-6, cond_dim=3)
    x = torch.randn(2, 5, 4)
    y, gate = norm(x, torch.randn(2, 3))
    assert gate is not None and torch.equal(gate, torch.zeros(2, 1, 4))
    torch.testing.assert_close(y, x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6))


def test_euler_runs_num_inference_steps(setup, monkeypatch):
    policy, inputs = setup
    inputs.pop("action")
    calls = []
    velocity = policy.velocity
    monkeypatch.setattr(policy, "velocity", lambda *a: calls.append(float(a[2][0])) or velocity(*a))
    policy.predict_action(inputs, generator=torch.Generator().manual_seed(0))
    assert len(calls) == policy.config.num_inference_steps
    assert calls[0] == 1.0 and abs(calls[-1] - 1 / policy.config.num_inference_steps) < 1e-6


def test_to_dtype_keeps_openpis_float32_set():
    """As openpi's `to_bfloat16_for_selected_params`: SigLIP's patch / position embeddings, every Gemma RMSNorm (incl.
    the adaRMS `dense`), and the action / time projections stay float32; SigLIP's LayerNorms do not."""
    policy = Pi05Policy(tiny_config())
    before = policy.action_in_proj.weight.detach().clone()
    policy.to_dtype(torch.bfloat16)
    assert torch.equal(policy.action_in_proj.weight, before)  # unrounded (openpi loads float32 files into them)
    fp32 = {n for n, p in policy.named_parameters() if p.dtype == torch.float32}
    prefixes = ("action_in_proj.", "action_out_proj.", "time_mlp_in.", "time_mlp_out.", "vision.patch_embedding.",
                "vision.position_embedding.", "vlm.norm.", "expert.norm.")  # fmt: skip
    expected = {
        n
        for n, _ in policy.named_parameters()
        if n.startswith(prefixes) or ".input_layernorm." in n or ".post_attention_layernorm." in n
    }
    assert fp32 == expected and "vision.post_layernorm.weight" not in fp32
    assert policy.vlm.inv_freq.dtype == torch.bfloat16  # openpi casts the RoPE frequencies with the model


def test_gradient_checkpointing_changes_no_bits(setup):
    """Recomputing the SigLIP and MoT layers in the backward gives the same loss and gradients."""
    import dataclasses

    policy, inputs = setup
    action = inputs.pop("action")
    noise, t = torch.randn(action.shape, generator=torch.Generator().manual_seed(1)), torch.tensor([0.3, 0.9])
    grads = []
    for recompute in (False, True):
        policy.config = dataclasses.replace(policy.config, gradient_checkpointing=recompute)
        policy.train().zero_grad()
        policy(action=action, noise=noise, time=t, **inputs).loss.backward()
        grads.append({n: p.grad.clone() for n, p in policy.named_parameters() if p.grad is not None})
    assert grads[0].keys() == grads[1].keys() and all(torch.equal(grads[0][n], grads[1][n]) for n in grads[0])
