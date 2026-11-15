"""Tests for `PreTrainedPolicy` behaviour that the common mixin does not cover."""

import pytest
import torch
from safetensors.torch import load_file, save_file
from torch import nn

from actionkit.modeling_utils import randn_tensor
from tests.toy_policy import ToyConfig, ToyPolicy, ToyProcessor, make_toy_samples, make_toy_stats


def _policy(**kw) -> ToyPolicy:
    torch.manual_seed(0)
    return ToyPolicy(ToyConfig(**kw))


def test_frozen_modules_are_frozen_and_stay_in_eval_mode():
    policy = _policy()
    assert not any(p.requires_grad for p in policy.frozen_bias.parameters())
    assert all(p.requires_grad for p in policy.denoiser.parameters())
    assert set(policy.frozen_parameter_names()) == {"frozen_bias.weight", "frozen_bias.bias"}
    policy.train()
    assert policy.denoiser.training and not policy.frozen_bias.training


@pytest.mark.parametrize("edit", ["missing", "unexpected"])
def test_from_pretrained_is_strict(tmp_path, edit):
    _policy().save_pretrained(tmp_path)
    weights = load_file(tmp_path / "model.safetensors")
    if edit == "missing":
        del weights["denoiser.0.weight"]
    else:
        weights["extra.weight"] = torch.zeros(1)
    save_file(weights, tmp_path / "model.safetensors")
    with pytest.raises(ValueError, match=r"denoiser\.0\.weight|extra\.weight"):
        ToyPolicy.from_pretrained(tmp_path)


def test_from_pretrained_fails_on_shape_mismatch(tmp_path):
    _policy().save_pretrained(tmp_path)
    weights = load_file(tmp_path / "model.safetensors")
    weights["denoiser.0.bias"] = torch.zeros(3)
    save_file(weights, tmp_path / "model.safetensors")
    with pytest.raises(RuntimeError, match=r"denoiser\.0\.bias"):
        ToyPolicy.from_pretrained(tmp_path)


def test_from_pretrained_eval_mode_dtype_and_frozen(tmp_path):
    _policy().save_pretrained(tmp_path)
    p = ToyPolicy.from_pretrained(tmp_path, dtype=torch.bfloat16)
    assert not p.training
    assert all(t.dtype == torch.bfloat16 for t in p.parameters())
    assert not any(t.requires_grad for t in p.frozen_bias.parameters())


class _Fp32Toy(ToyPolicy):
    _keep_in_fp32_modules = ("denoiser",)

    def __init__(self, config):
        super().__init__(config)
        self.register_buffer("schedule", torch.linspace(0.999, 0.9999, 1000), persistent=False)
        self.denoiser.register_buffer("alphas", torch.linspace(0.999, 0.9999, 1000), persistent=False)
        self.register_buffer("counter", torch.zeros(3, dtype=torch.long), persistent=False)


def test_keep_in_fp32_modules_survive_dtype_cast(tmp_path):
    torch.manual_seed(0)
    _Fp32Toy(ToyConfig()).save_pretrained(tmp_path)
    p = _Fp32Toy.from_pretrained(tmp_path, dtype=torch.bfloat16)
    assert all(t.dtype == torch.float32 for t in p.denoiser.parameters())
    assert p.denoiser.alphas.dtype == torch.float32  # 0.999 and 0.9999 collapse to the same bf16 value
    assert all(t.dtype == torch.bfloat16 for t in p.obs_encoder.parameters())
    assert p.schedule.dtype == torch.bfloat16
    assert p.counter.dtype == torch.long  # integer tensors are never cast


def test_keep_in_fp32_matches_whole_module_names():
    class _P(ToyPolicy):
        _keep_in_fp32_modules = ("layers.1",)  # must not match "layers.10"

        def __init__(self, config):
            super().__init__(config)
            self.layers = nn.Sequential(*[nn.Linear(2, 2) for _ in range(11)])

    p = _P(ToyConfig()).to_dtype(torch.float16)
    assert p.layers[1].weight.dtype == torch.float32
    assert p.layers[10].weight.dtype == torch.float16


def test_randn_tensor_is_device_independent():
    a = randn_tensor((2, 3), generator=torch.Generator().manual_seed(3))
    b = randn_tensor((2, 3), generator=torch.Generator().manual_seed(3), dtype=torch.float64)
    torch.testing.assert_close(a.double(), b, rtol=0, atol=1e-7)
    if torch.backends.mps.is_available():
        c = randn_tensor((2, 3), generator=torch.Generator().manual_seed(3), device="mps")
        torch.testing.assert_close(c.cpu(), a, rtol=0, atol=0)


def test_predict_action_composes_encode_and_sample_and_forwards_state():
    seen = {}

    class _S(ToyPolicy):
        def sample_actions(self, obs_enc, *, state=None, **kw):
            seen["state"] = state
            return super().sample_actions(obs_enc, state=state, **kw)

    torch.manual_seed(0)
    policy = _S(ToyConfig())
    cfg = policy.config
    inputs = ToyProcessor(cfg, stats=make_toy_stats(cfg))(make_toy_samples(cfg, 2), mode="infer")
    a = policy.predict_action(inputs, state="sentinel", generator=torch.Generator().manual_seed(7))
    b = policy.sample_actions(policy.encode_observation(inputs), generator=torch.Generator().manual_seed(7))
    assert seen == {"state": None} and torch.equal(a.actions, b.actions)
    policy.predict_action(inputs, state="sentinel", generator=torch.Generator().manual_seed(7))
    assert seen["state"] == "sentinel"
