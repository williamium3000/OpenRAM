"""Mutation tests for `PolicyTesterMixin`: deliberately broken toy variants must fail the common tests."""

import pytest
import torch

from openram.outputs import ActionOutput, PolicyCapabilities
from tests import test_toy_policy
from tests.toy_policy import ToyPolicy, ToyProcessor


def _run(test_cls, name, tmp_path=None):
    t = test_cls()
    fn = getattr(t, name)
    return fn(tmp_path) if tmp_path is not None else fn()


def test_catches_processor_reading_actions_at_inference():
    class _Proc(ToyProcessor):
        def __call__(self, samples, mode):
            _ = [s["action"] for s in samples]  # an env never provides this
            return super().__call__(samples, mode)

    class _T(test_toy_policy.TestToyPolicy):
        processor_class = _Proc

    with pytest.raises(KeyError):
        _run(_T, "test_predict_action_shape_and_determinism")


def test_catches_global_rng_use_at_inference():
    class _Pol(ToyPolicy):
        def sample_actions(self, obs_enc, **kw):
            torch.rand(1)
            return super().sample_actions(obs_enc, **kw)

    class _T(test_toy_policy.TestToyPolicy):
        policy_class = _Pol

    with pytest.raises(AssertionError, match="generator"):
        _run(_T, "test_predict_does_not_touch_global_rng")


def test_catches_padding_leak():
    class _Proc(ToyProcessor):
        def __call__(self, samples, mode):
            out = super().__call__(samples, mode)
            if mode == "train":  # leak raw (unmasked) normalized actions into the model
                out["action"] = torch.stack([s["action"] for s in samples]) / 4
            return out

    class _T(test_toy_policy.TestToyPolicy):
        processor_class = _Proc

    with pytest.raises(AssertionError):
        _run(_T, "test_padding_invariance")


def test_catches_stray_frozen_parameter():
    class _Pol(ToyPolicy):
        def __init__(self, config):
            super().__init__(config)
            self.denoiser[0].bias.requires_grad_(False)  # frozen but not declared

    class _T(test_toy_policy.TestToyPolicy):
        policy_class = _Pol

    with pytest.raises(AssertionError, match="frozen_modules"):
        _run(_T, "test_forward_backward")


def test_catches_declared_but_missing_logprob():
    class _Pol(ToyPolicy):
        default_capabilities = PolicyCapabilities(action_logprob="diffusion_chain")

    class _T(test_toy_policy.TestToyPolicy):
        policy_class = _Pol

    with pytest.raises(NotImplementedError):
        _run(_T, "test_capabilities_consistent")


def test_catches_trace_that_does_not_end_at_actions():
    class _Pol(ToyPolicy):
        default_capabilities = PolicyCapabilities(action_logprob="diffusion_chain")

        def sample_actions(self, obs_enc, **kw):
            out = super().sample_actions(obs_enc, **kw)
            return ActionOutput(actions=out.actions.clamp(-0.1, 0.1), trace=out.trace)

    class _T(test_toy_policy.TestToyPolicy):
        policy_class = _Pol

    with pytest.raises(AssertionError):
        _run(_T, "test_capabilities_consistent")


def test_catches_non_canonical_test_samples():
    class _T(test_toy_policy.TestToyPolicy):
        def get_samples(self, config, n):
            samples = super().get_samples(config, n)
            for s in samples:
                s["observation.state"] = s["observation.state"].half()  # canonical state is float32 or float64
            return samples

    with pytest.raises(ValueError, match=r"observation\.state"):
        _run(_T, "test_samples_follow_canonical_schema")
