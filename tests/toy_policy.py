"""A tiny flow-matching policy used only to exercise the base classes and the common test mixin.

It is deliberately written the way a real model folder would be (config / processor / policy), so
that the base-class contracts get tested on something that looks like a real model.
"""

from __future__ import annotations

import dataclasses
from typing import Any, ClassVar, Literal

import torch
from torch import nn

from actionkit.configuration_utils import PolicyConfig
from actionkit.data.requirements import DataRequirements
from actionkit.data.stats import NormStats
from actionkit.modeling_utils import PreTrainedPolicy, randn_tensor
from actionkit.models import auto
from actionkit.outputs import ActionOutput, PolicyCapabilities, PolicyOutput, RolloutTrace
from actionkit.processing_utils import PolicyProcessor


@dataclasses.dataclass(kw_only=True, frozen=True)
class ToyConfig(PolicyConfig):
    model_type: ClassVar[str] = "toy"

    state_dim: int = 3
    action_dim: int = 2
    horizon: int = 4
    n_obs_steps: int = 2
    hidden: int = 64
    num_inference_steps: int = 10

    def data_requirements(self) -> DataRequirements:
        return DataRequirements(
            fps=None,
            obs_offsets=tuple(range(-(self.n_obs_steps - 1), 1)),
            action_horizon=self.horizon,
        )


def _minmax(x: torch.Tensor, lo: torch.Tensor, hi: torch.Tensor) -> torch.Tensor:
    return 2.0 * (x - lo) / (hi - lo).clamp_min(1e-6) - 1.0


def _unminmax(x: torch.Tensor, lo: torch.Tensor, hi: torch.Tensor) -> torch.Tensor:
    return (x + 1.0) / 2.0 * (hi - lo).clamp_min(1e-6) + lo


class ToyProcessor(PolicyProcessor):
    config_class = ToyConfig
    config: ToyConfig

    def __call__(self, samples: list[dict[str, Any]], mode: Literal["train", "infer"]) -> dict[str, torch.Tensor]:
        stats = self.stats
        assert stats is not None
        states, actions, pads, dim_masks = [], [], [], []
        for s in samples:
            emb = stats[s["embodiment"]]
            st = _minmax(s["observation.state"], emb["observation.state"]["min"], emb["observation.state"]["max"])
            states.append(torch.where(s["observation.state_dim_mask"][None, :], st, torch.zeros_like(st)))
            if mode == "train":
                a = _minmax(s["action"], emb["action"]["min"], emb["action"]["max"])
                valid = (~s["action.is_pad"])[:, None] & s["action.dim_mask"][None, :]
                actions.append(torch.where(valid, a, torch.zeros_like(a)))  # padded entries never reach the model
                pads.append(s["action.is_pad"])
                dim_masks.append(s["action.dim_mask"])
        out = {"state": torch.stack(states)}
        if mode == "train":
            out["action"] = torch.stack(actions)
            out["action_is_pad"] = torch.stack(pads)
            out["action_dim_mask"] = torch.stack(dim_masks)
        return out

    def postprocess_actions(self, actions: torch.Tensor, samples: list[dict[str, Any]]) -> torch.Tensor:
        stats = self.stats
        assert stats is not None
        out = []
        for a, s in zip(actions, samples, strict=True):
            emb = stats[s["embodiment"]]
            out.append(_unminmax(a, emb["action"]["min"], emb["action"]["max"]))
        return torch.stack(out)


class ToyPolicy(PreTrainedPolicy):
    config_class = ToyConfig
    config: ToyConfig
    default_capabilities = PolicyCapabilities()

    def __init__(self, config: ToyConfig):
        super().__init__(config)
        c = config
        self.obs_encoder = nn.Sequential(nn.Linear(c.n_obs_steps * c.state_dim, c.hidden), nn.SiLU())
        self.frozen_bias = nn.Linear(1, c.hidden)  # stands in for a frozen pretrained module
        flat = c.horizon * c.action_dim
        self.denoiser = nn.Sequential(
            nn.Linear(flat + 1 + c.hidden, c.hidden), nn.SiLU(), nn.Linear(c.hidden, c.hidden), nn.SiLU(),
            nn.Linear(c.hidden, flat),
        )  # fmt: skip
        self.post_init()

    def frozen_modules(self) -> list[str]:
        return ["frozen_bias"]

    def _velocity(self, x_t: torch.Tensor, t: torch.Tensor, feat: torch.Tensor) -> torch.Tensor:
        b = x_t.shape[0]
        h = torch.cat([x_t.reshape(b, -1), t.reshape(b, 1), feat], dim=-1)
        return self.denoiser(h).reshape_as(x_t)

    def encode_observation(self, inputs: dict[str, torch.Tensor], *, state: Any = None) -> torch.Tensor:
        s = inputs["state"]
        ones = torch.ones(s.shape[0], 1, dtype=s.dtype, device=s.device)
        return self.obs_encoder(s.reshape(s.shape[0], -1)) + self.frozen_bias(ones)

    def forward(self, **inputs: torch.Tensor) -> PolicyOutput:
        feat = self.encode_observation(inputs)
        action = inputs["action"]
        noise = torch.randn_like(action)
        t = torch.rand(action.shape[0], device=action.device, dtype=action.dtype)
        x_t = t[:, None, None] * noise + (1 - t[:, None, None]) * action
        pred = self._velocity(x_t, t, feat)
        valid = (~inputs["action_is_pad"])[:, :, None] & inputs["action_dim_mask"][:, None, :]
        err = (pred - (noise - action)) ** 2
        loss = (err * valid).sum() / valid.sum().clamp_min(1)
        return PolicyOutput(loss=loss, loss_dict={"action": loss.detach()})

    @torch.no_grad()
    def sample_actions(
        self,
        obs_enc: torch.Tensor,
        *,
        state: Any = None,
        generator: torch.Generator | None = None,
        trace: bool = False,
        num_inference_steps: int | None = None,
    ) -> ActionOutput:
        c = self.config
        k = num_inference_steps or c.num_inference_steps
        b = obs_enc.shape[0]
        x = randn_tensor((b, c.horizon, c.action_dim), generator=generator, device=obs_enc.device)
        ts = torch.linspace(1.0, 0.0, k + 1, device=obs_enc.device)
        chain = [x]
        for i in range(k):
            t = ts[i].expand(b)
            x = x + (ts[i + 1] - ts[i]) * self._velocity(x, t, obs_enc)
            chain.append(x)
        tr = RolloutTrace(kind="diffusion_chain", chain=torch.stack(chain, dim=1), timesteps=ts) if trace else None
        return ActionOutput(actions=x, trace=tr)


auto.register(ToyConfig, ToyPolicy, ToyProcessor)


def make_toy_stats(config: ToyConfig) -> NormStats:
    return {
        "toy_robot": {
            "observation.state": {
                "min": torch.full((config.state_dim,), -2.0),
                "max": torch.full((config.state_dim,), 2.0),
            },
            "action": {"min": torch.full((config.action_dim,), -1.0), "max": torch.full((config.action_dim,), 3.0)},
        }
    }


def make_toy_samples(config: ToyConfig, n: int, seed: int = 0) -> list[dict[str, Any]]:
    g = torch.Generator().manual_seed(seed)
    samples = []
    for i in range(n):
        is_pad = torch.zeros(config.horizon, dtype=torch.bool)
        if i % 2 == 1:
            is_pad[-1] = True  # episode end: last action step is padding
        dim_mask = torch.ones(config.action_dim, dtype=torch.bool)
        if config.action_dim > 1 and i % 3 == 2:
            dim_mask[-1] = False  # an embodiment slot that this sample does not have
        state_dim_mask = torch.ones(config.state_dim, dtype=torch.bool)
        if config.state_dim > 1 and i % 3 == 1:
            state_dim_mask[-1] = False  # a state slot that this embodiment does not have
        samples.append(
            {
                "observation.state": torch.rand(config.n_obs_steps, config.state_dim, generator=g) * 4 - 2,
                "observation.state_dim_mask": state_dim_mask,
                "observation.is_pad": torch.arange(config.n_obs_steps) < (i % config.n_obs_steps),
                "action": torch.rand(config.horizon, config.action_dim, generator=g) * 4 - 1,
                "action.is_pad": is_pad,
                "action.dim_mask": dim_mask,
                "has_action": True,
                "task": "push the block",
                "embodiment": "toy_robot",
            }
        )
    return samples
