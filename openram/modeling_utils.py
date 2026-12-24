"""`PreTrainedPolicy`: the base class of every policy (plan §4.5).

SFT contract: `forward` (loss), `encode_observation` + `sample_actions` (= `predict_action`).
Splitting inference in two lets RL reuse the observation encoding and replay the sampling chain.
RL contract (optional, see `capabilities`): `log_prob`, `value`.

Inference noise comes from `randn_tensor` with a CPU `torch.Generator`, so the random stream is the
same on CPU, CUDA and MPS (paired evaluation, RL replay).

Stateful policies return a state from `init_state`, receive it in `encode_observation`,
`sample_actions` and `log_prob`, return the new one in `ActionOutput.state`, and implement
`reset_state` for batch entries whose episode ended.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any, ClassVar, Self

import torch
from safetensors.torch import load_model, save_model
from torch import nn

from openram.configuration_utils import PolicyConfig
from openram.outputs import ActionOutput, LogProbOutput, PolicyCapabilities, PolicyOutput

WEIGHTS_NAME = "model.safetensors"


def randn_tensor(
    shape: Sequence[int], *, generator: torch.Generator | None, device: Any = None, dtype: torch.dtype = torch.float32
) -> torch.Tensor:
    """Standard normal noise drawn in float32 on CPU from `generator`, then moved to `device` / `dtype`."""
    return torch.randn(tuple(shape), generator=generator).to(device=device, dtype=dtype)


class PreTrainedPolicy(nn.Module):
    config_class: ClassVar[type[PolicyConfig]]
    default_capabilities: ClassVar[PolicyCapabilities] = PolicyCapabilities()
    # Submodules whose float tensors stay float32 under `to_dtype` (e.g. noise-schedule buffers).
    _keep_in_fp32_modules: ClassVar[tuple[str, ...]] = ()
    # Module classes (names) the trainer wraps as FSDP units of their own (e.g. decoder layers: the trainer then
    # gathers one layer's weights at a time instead of the whole policy). A unit that trains only some of its parameters
    # (LoRA, `train_modules`) leaves the frozen ones unsharded.
    _fsdp_modules: tuple[str, ...] = ()  # (an instance may narrow it, e.g. by its config)

    def __init__(self, config: PolicyConfig):
        super().__init__()
        self.config = config

    @property
    def capabilities(self) -> PolicyCapabilities:
        """Override when capabilities depend on the config."""
        return self.default_capabilities

    def post_init(self) -> None:
        """Call at the end of `__init__`: freezes `frozen_modules` and puts `eval_modules` in eval mode."""
        for name in self.frozen_modules():
            self.get_submodule(name).requires_grad_(False)
        self.train(self.training)

    def train(self, mode: bool = True) -> Self:
        super().train(mode)
        for name in self.eval_modules():
            self.get_submodule(name).eval()
        return self

    # ---- SFT contract ------------------------------------------------------------------------
    def forward(self, **inputs: Any) -> PolicyOutput:
        raise NotImplementedError

    def encode_observation(self, inputs: dict[str, Any], *, state: Any = None) -> Any:
        raise NotImplementedError

    def sample_actions(
        self,
        obs_enc: Any,
        *,
        state: Any = None,
        generator: torch.Generator | None = None,
        trace: bool = False,
        **kw: Any,
    ) -> ActionOutput:
        raise NotImplementedError

    @torch.no_grad()
    def predict_action(
        self,
        inputs: dict[str, Any],
        *,
        state: Any = None,
        generator: torch.Generator | None = None,
        trace: bool = False,
        **kw: Any,
    ) -> ActionOutput:
        obs_enc = self.encode_observation(inputs, state=state)
        return self.sample_actions(obs_enc, state=state, generator=generator, trace=trace, **kw)

    def init_state(self, batch_size: int, *, device: Any = None, dtype: torch.dtype | None = None) -> Any:
        return None

    def reset_state(self, state: Any, done: torch.Tensor) -> Any:
        if state is not None:
            raise NotImplementedError(f"{type(self).__name__} is stateful and must implement reset_state")
        return None

    # ---- RL contract (optional) --------------------------------------------------------------
    def log_prob(self, obs_enc: Any, trace_or_actions: Any, *, state: Any = None) -> LogProbOutput:
        raise NotImplementedError

    def value(self, obs_enc: Any) -> torch.Tensor:
        raise NotImplementedError

    # ---- training hooks ----------------------------------------------------------------------
    def frozen_modules(self) -> list[str]:
        """Submodules whose parameters are not trained."""
        return []

    def eval_modules(self) -> list[str]:
        """Submodules kept in eval mode during training (frozen BatchNorm / dropout)."""
        return self.frozen_modules()

    def frozen_parameter_names(self) -> list[str]:
        """All intentionally untrained parameters. Override when e.g. LoRA adapters live in a frozen module."""
        return [f"{m}.{n}" for m in self.frozen_modules() for n, _ in self.get_submodule(m).named_parameters()]

    def to_dtype(self, dtype: torch.dtype) -> Self:
        """Cast floating-point tensors to `dtype`, except those in `_keep_in_fp32_modules`."""
        keep = self._keep_in_fp32_modules
        for module_name, module in self.named_modules():
            fp32 = any(module_name == p or module_name.startswith(p + ".") for p in keep)
            for tensors in (module._parameters, module._buffers):
                for t in tensors.values():
                    if t is not None and t.is_floating_point():
                        t.data = t.data.to(torch.float32 if fp32 else dtype)
        return self

    # ---- serialization -----------------------------------------------------------------------
    def save_pretrained(self, save_directory: str | Path) -> None:
        self.config.save_pretrained(save_directory)
        save_model(self, str(Path(save_directory) / WEIGHTS_NAME))

    @classmethod
    def from_pretrained(cls, path: str | Path, *, dtype: torch.dtype | None = None, device: Any = "cpu") -> Self:
        """Load a policy saved with `save_pretrained`. Every weight must match exactly (P1).

        TODO(M3): build on the meta device so multi-billion-parameter models are not materialized twice.
        """
        policy = cls(cls.config_class.from_pretrained(path))
        missing, unexpected = load_model(policy, str(Path(path) / WEIGHTS_NAME), strict=False)
        if missing or unexpected:
            raise ValueError(f"weights do not match {cls.__name__}: missing={missing}, unexpected={unexpected}")
        if dtype is not None:
            policy.to_dtype(dtype)  # before moving, so the fp32 copy never lands on the device
        return policy.to(device).eval()
