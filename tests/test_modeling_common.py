"""Common tests every policy must pass (plan §8.1), in the spirit of transformers' `ModelTesterMixin`.

A model test class inherits `PolicyTesterMixin` and implements the `get_*` hooks with a tiny config
that runs on CPU in seconds.
"""

from __future__ import annotations

import copy
from typing import Any, ClassVar

import pytest
import torch

from openram.configuration_utils import PolicyConfig
from openram.data.requirements import DataRequirements
from openram.data.schema import strip_targets, validate_sample
from openram.data.stats import NormStats
from openram.modeling_utils import PreTrainedPolicy
from openram.models.auto import AutoPolicy, AutoProcessor
from openram.processing_utils import PolicyProcessor


class PolicyTesterMixin:
    policy_class: ClassVar[type[PreTrainedPolicy]]
    processor_class: ClassVar[type[PolicyProcessor]]

    batch_size: ClassVar[int] = 4
    # Deterministic policies (e.g. ACT at inference) produce the same actions for different seeds.
    is_deterministic: ClassVar[bool] = False
    # Overfit smoke test on one fixed batch. Diffusion / flow losses have an irreducible part (the noise
    # is unidentifiable near t=0), so the loss criterion is loose; the action criterion is the real check:
    # actions sampled after overfitting must be close to the training targets.
    overfit_steps: ClassVar[int] = 300
    overfit_lr: ClassVar[float] = 3e-3
    overfit_window: ClassVar[int] = 20
    overfit_min_loss_drop: ClassVar[float] = 0.5  # mean loss over the last window vs the first window
    overfit_min_action_err_drop: ClassVar[float] = 0.8  # canonical-space action MAE after vs before
    # Trainable parameters that legitimately get no gradient from a single forward (must be justified).
    params_allowed_without_grad: ClassVar[tuple[str, ...]] = ()
    # Numeric tolerance for comparisons that cross a save/load or a processor round trip.
    roundtrip_atol: ClassVar[float] = 1e-5

    # ---- hooks -------------------------------------------------------------------------------
    def get_config(self) -> PolicyConfig:
        raise NotImplementedError

    def get_stats(self, config: PolicyConfig) -> NormStats:
        raise NotImplementedError

    def get_samples(self, config: PolicyConfig, n: int) -> list[dict[str, Any]]:
        raise NotImplementedError

    def get_processor(self, config: PolicyConfig) -> PolicyProcessor:
        """Override when the processor needs more than config and stats (e.g. a tokenizer file)."""
        return self.processor_class(config, stats=self.get_stats(config))

    def expected_action_shape(self, config: PolicyConfig, batch_size: int) -> tuple[int, ...]:
        raise NotImplementedError

    def mutate_padding(self, samples: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Return a copy of `samples` with only padded / masked-out values changed.

        Covers padded action steps, masked action dims, masked state dims and padded future frames.
        """
        out = copy.deepcopy(samples)
        for s in out:
            if "action" in s:
                invalid = s["action.is_pad"][:, None] | ~s["action.dim_mask"][None, :]
                s["action"] = torch.where(invalid, torch.full_like(s["action"], 1e3), s["action"])
            if "observation.state" in s:
                masked = ~s["observation.state_dim_mask"]
                s["observation.state"] = torch.where(
                    masked[None, :], torch.full_like(s["observation.state"], 1e3), s["observation.state"]
                )
            for key in [k for k in s if k.startswith("future.images.")]:
                pad = s["future.is_pad"]
                s[key] = torch.where(pad[:, None, None, None], torch.full_like(s[key], 255), s[key])
        return out

    def model_space_actions(self, model_inputs: dict[str, Any]) -> torch.Tensor:
        """Training targets in model space as [B, H, D] floats. Token-action models override this."""
        return model_inputs["action"]

    def check_stateful_equivalence(self, policy: PreTrainedPolicy, processor: PolicyProcessor) -> None:
        raise NotImplementedError("stateful policies must implement check_stateful_equivalence")

    # ---- helpers -----------------------------------------------------------------------------
    def _build(self) -> tuple[PreTrainedPolicy, PolicyProcessor, list[dict[str, Any]]]:
        torch.manual_seed(0)
        config = self.get_config()
        policy = self.policy_class(config)
        processor = self.get_processor(config)
        samples = self.get_samples(config, self.batch_size)
        return policy, processor, samples

    @staticmethod
    def _strip_targets(samples: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """What an environment provides at inference (canonical `strip_targets`)."""
        return [strip_targets(s) for s in samples]

    def _predict(self, policy, processor, samples, seed: int, **kw):
        policy.eval()
        inputs = processor(self._strip_targets(samples), mode="infer")
        g = torch.Generator().manual_seed(seed)
        return policy.predict_action(inputs, state=policy.init_state(len(samples)), generator=g, **kw)

    def _loss(self, policy, processor, samples, seed: int = 0) -> torch.Tensor:
        torch.manual_seed(seed)
        return policy(**processor(samples, mode="train")).loss

    # ---- tests -------------------------------------------------------------------------------
    def test_samples_follow_canonical_schema(self):
        """Test samples must be valid canonical samples, so the other tests exercise the real contract."""
        config = self.get_config()
        for sample in self.get_samples(config, self.batch_size):
            dims: dict[str, Any] = dict(
                state_dim=len(sample["observation.state_dim_mask"]), action_dim=len(sample["action.dim_mask"])
            )
            validate_sample(sample, requirements=config.data_requirements(), mode="train", **dims)
            validate_sample(strip_targets(sample), requirements=config.data_requirements(), mode="infer", **dims)

    def test_config_roundtrip(self, tmp_path):
        config = self.get_config()
        config.save_pretrained(tmp_path)
        assert type(config).from_pretrained(tmp_path) == config

    def test_data_requirements(self):
        assert isinstance(self.get_config().data_requirements(), DataRequirements)

    def test_forward_backward(self):
        policy, processor, samples = self._build()
        policy.train()
        out = policy(**processor(samples, mode="train"))
        assert out.loss.ndim == 0 and torch.isfinite(out.loss)
        out.loss.backward()
        frozen = set(policy.frozen_parameter_names())
        allowed = self.params_allowed_without_grad
        for name, p in policy.named_parameters():
            if name in frozen:
                assert not p.requires_grad, f"{name} should be frozen"
                assert p.grad is None, f"frozen param {name} received a gradient"
            else:
                assert p.requires_grad, f"{name} has requires_grad=False but is not declared in frozen_modules()"
                if not any(name == a or name.startswith(a + ".") for a in allowed):
                    assert p.grad is not None, f"trainable param {name} received no gradient"
                    assert torch.isfinite(p.grad).all(), f"non-finite gradient in {name}"

    def test_predict_action_shape_and_determinism(self):
        policy, processor, samples = self._build()
        a = self._predict(policy, processor, samples, seed=0)
        b = self._predict(policy, processor, samples, seed=0)
        assert tuple(a.actions.shape) == self.expected_action_shape(policy.config, len(samples))
        assert a.actions.dtype == torch.float32
        assert torch.isfinite(a.actions).all()
        assert torch.equal(a.actions, b.actions), "same generator seed must give bitwise-identical actions"
        c = self._predict(policy, processor, samples, seed=1)
        if self.is_deterministic:
            assert torch.equal(a.actions, c.actions)
        else:
            assert not torch.equal(a.actions, c.actions), "different seeds gave identical actions"

    def test_predict_does_not_touch_global_rng(self):
        policy, processor, samples = self._build()
        torch.manual_seed(123)
        before = torch.get_rng_state()
        self._predict(policy, processor, samples, seed=0)
        assert torch.equal(before, torch.get_rng_state()), "inference must draw randomness only from `generator`"

    def test_save_load_roundtrip(self, tmp_path):
        policy, processor, samples = self._build()
        ref = self._predict(policy, processor, samples, seed=0).actions
        policy.save_pretrained(tmp_path)
        processor.save_pretrained(tmp_path)
        policy2 = type(policy).from_pretrained(tmp_path)
        processor2 = type(processor).from_pretrained(tmp_path)
        assert torch.equal(self._predict(policy2, processor2, samples, seed=0).actions, ref)
        # The Auto classes must resolve the same classes from `config.json`.
        policy3 = AutoPolicy.from_pretrained(tmp_path)
        processor3 = AutoProcessor.from_pretrained(tmp_path)
        assert type(policy3) is type(policy) and type(processor3) is type(processor)
        assert torch.equal(self._predict(policy3, processor3, samples, seed=0).actions, ref)

    def test_processor_action_roundtrip(self):
        _, processor, samples = self._build()
        model_inputs = processor(samples, mode="train")
        recovered = processor.postprocess_actions(self.model_space_actions(model_inputs), samples)
        for i, s in enumerate(samples):
            valid = (~s["action.is_pad"])[:, None] & s["action.dim_mask"][None, :]
            torch.testing.assert_close(
                recovered[i][valid], s["action"][valid].to(recovered.dtype), atol=self.roundtrip_atol, rtol=0
            )

    def test_processor_train_infer_consistency(self):
        _, processor, samples = self._build()
        train = processor(samples, mode="train")
        infer = processor(self._strip_targets(samples), mode="infer")
        for key, value in infer.items():
            assert key in train, f"infer-mode key {key!r} missing in train mode"
            if isinstance(value, torch.Tensor):
                assert torch.equal(value, train[key]), f"{key!r} differs between train and infer (P2)"

    def test_padding_invariance(self):
        policy, processor, samples = self._build()
        policy.eval()  # remove dropout so the only difference can come from the padded values
        mutated_samples = self.mutate_padding(samples)
        changed = any(
            not torch.equal(a[k], b[k])
            for a, b in zip(samples, mutated_samples, strict=True)
            for k in a
            if isinstance(a[k], torch.Tensor)
        )
        assert changed, "get_samples() must include padded steps / masked dims, otherwise this test is vacuous"
        with torch.no_grad():
            ref = self._loss(policy, processor, samples)
            mutated = self._loss(policy, processor, mutated_samples)
        torch.testing.assert_close(mutated, ref, rtol=0, atol=0)

    def test_capabilities_consistent(self):
        policy, processor, samples = self._build()
        caps = policy.capabilities
        state = policy.init_state(len(samples))
        assert (state is not None) == caps.stateful, "init_state must return a state iff capabilities.stateful"
        out = self._predict(policy, processor, samples, seed=0, trace=True)
        if caps.outputs_video:
            assert "video" in out.aux
        if caps.outputs_value:
            assert "value" in out.aux
        if caps.stateful:
            assert out.state is not None
        if caps.action_logprob in ("diffusion_chain", "exact_ar"):
            assert out.trace is not None, "policies that support log-probs must record a trace on request"
        if caps.action_logprob == "diffusion_chain":
            assert out.trace is not None and out.trace.chain is not None
            torch.testing.assert_close(out.trace.chain[:, -1], out.actions, rtol=0, atol=0)
        if caps.action_logprob != "none":
            inputs = processor(self._strip_targets(samples), mode="infer")
            with torch.no_grad():
                obs_enc = policy.encode_observation(inputs, state=policy.init_state(len(samples)))
                lp = policy.log_prob(obs_enc, out.trace if out.trace is not None else out.actions)
            assert lp.logp.shape[0] == len(samples) and torch.isfinite(lp.logp).all()
        if caps.outputs_value:
            inputs = processor(self._strip_targets(samples), mode="infer")
            with torch.no_grad():
                v = policy.value(policy.encode_observation(inputs, state=policy.init_state(len(samples))))
            assert v.shape[0] == len(samples) and torch.isfinite(v).all()

    def test_stateful_equivalence(self):
        policy, processor, _ = self._build()
        if not policy.capabilities.stateful:
            pytest.skip("stateless policy")
        self.check_stateful_equivalence(policy, processor)

    def _action_error(self, policy, processor, samples) -> float:
        """Mean |predicted - target| over the valid canonical action entries."""
        pred = processor.postprocess_actions(self._predict(policy, processor, samples, seed=0).actions, samples)
        target = torch.stack([s["action"] for s in samples])
        valid = torch.stack([(~s["action.is_pad"])[:, None] & s["action.dim_mask"][None, :] for s in samples])
        return (pred - target).abs()[valid].mean().item()

    def test_overfit_smoke(self):
        policy, processor, samples = self._build()
        err_before = self._action_error(policy, processor, samples)
        policy.train()
        inputs = processor(samples, mode="train")
        opt = torch.optim.Adam([p for p in policy.parameters() if p.requires_grad], lr=self.overfit_lr)
        torch.manual_seed(0)
        losses = []
        for _ in range(self.overfit_steps):
            loss = policy(**inputs).loss
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            losses.append(loss.item())
        w = self.overfit_window
        first, last = sum(losses[:w]) / w, sum(losses[-w:]) / w
        assert last < (1 - self.overfit_min_loss_drop) * first, f"loss {first:.4f} -> {last:.4f}"
        err_after = self._action_error(policy, processor, samples)
        assert err_after < (1 - self.overfit_min_action_err_drop) * err_before, (
            f"action MAE {err_before:.4f} -> {err_after:.4f}"
        )
