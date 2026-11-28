"""Typed outputs shared by every policy (plan §4.5-4.6)."""

from __future__ import annotations

import dataclasses
from typing import Any, Literal

import torch


@dataclasses.dataclass(frozen=True, kw_only=True)
class PolicyCapabilities:
    """What a policy supports beyond the SFT contract. Checked by the common tests."""

    stateful: bool = False  # init_state() returns a state that predict_action consumes and returns
    outputs_video: bool = False  # ActionOutput.aux["video"]
    outputs_value: bool = False  # ActionOutput.aux["value"]
    action_logprob: Literal["none", "exact_ar", "diffusion_chain", "gaussian"] = "none"  # what log_prob() computes
    supports_prefix_cache: bool = False
    supports_language: bool = False


@dataclasses.dataclass(kw_only=True)
class PolicyOutput:
    """Output of `forward` (training)."""

    loss: torch.Tensor  # scalar
    loss_dict: dict[str, torch.Tensor] = dataclasses.field(default_factory=dict)  # detached parts, for logging


# FSDP2 hooks the backward onto the output tensors it finds with pytree. torch 2.7 does not look into unregistered
# dataclasses: the gradients would silently never reach the shards, and every training step would be a no-op.
torch.export.register_dataclass(PolicyOutput)


@dataclasses.dataclass(kw_only=True)
class RolloutTrace:
    """What is needed to replay a sampling run and recompute its log-probability (RL).

    diffusion_chain: `chain` [B, K+1, ...] holds x_K ... x_0, `timesteps` [K+1], `sigmas` [K] the injected
    noise std per step. ar_tokens: `tokens` [B, L]. `generator_state` is the CPU generator state before sampling.
    """

    kind: Literal["diffusion_chain", "ar_tokens", "gaussian", "deterministic"]
    chain: torch.Tensor | None = None
    timesteps: torch.Tensor | None = None
    sigmas: torch.Tensor | None = None
    tokens: torch.Tensor | None = None
    generator_state: torch.Tensor | None = None


@dataclasses.dataclass(kw_only=True)
class ActionOutput:
    """Output of `predict_action` / `sample_actions` (inference)."""

    actions: torch.Tensor  # [B, H, D] in model space; the processor maps it back to canonical units
    state: Any = None  # new state of a stateful policy
    aux: dict[str, Any] = dataclasses.field(default_factory=dict)  # "video", "value", ...
    trace: RolloutTrace | None = None


@dataclasses.dataclass(kw_only=True)
class LogProbOutput:
    """Output of `log_prob` (RL). How to reduce over steps / dims is the algorithm's choice."""

    logp: torch.Tensor
    valid: torch.Tensor | None = None  # bool mask shaped like logp
