# Ported from Cosmos Policy (github.com/NVlabs/cosmos-policy @18a2acc, Apache-2.0): cosmos_policy/models/
# {policy_text2world_model.py, policy_video2world_model.py}, cosmos_policy/modules/{cosmos_sampler.py,
# hybrid_edm_sde.py}, cosmos_policy/_src/imaginaire/{modules/res_sampler.py, functional/multi_step.py,
# functional/runge_kutta.py, modules/denoiser_scaling.py}, cosmos_policy/experiments/robot/cosmos_utils.py (get_action).
"""Cosmos Policy: Cosmos-Predict2-2B fine-tuned as a policy, world model and value function at once.

The latent video holds one latent frame per element (`CosmosPolicyConfig.frames`): images are VAE-encoded, the proprio,
the action chunk and the value are vectors tiled over a whole latent frame (no new parameters). Frames are denoised
jointly with full attention, one noise level for all frames of a sample; the first `num_conditional_frames` (blank,
current proprio / wrist / primary image) are given clean. Rectified-flow preconditioning in EDM's sigma
parametrization, 2nd-order multistep (RES) sampler.
"""

from __future__ import annotations

import itertools
import math
from statistics import NormalDist

import numpy as np
import torch

from openram.modeling_utils import PreTrainedPolicy, randn_tensor
from openram.models.backbone.cosmos_predict2.dit import CosmosPredict2DiT
from openram.models.backbone.cosmos_predict2.tokenizer import Wan21VAEEncoder
from openram.models.cosmos_policy.configuration_cosmos_policy import CosmosPolicyConfig
from openram.outputs import ActionOutput, PolicyCapabilities, PolicyOutput


def tile_into_frame(latent: torch.Tensor, values: torch.Tensor, index: int) -> None:
    """`replace_latent_with_proprio` / `_action_chunk`: write `values` [B, ...], flattened and repeated, over latent
    frame `index` of `latent` [B, C, T, H, W] (in place)."""
    b, c, _, h, w = latent.shape
    flat = values.reshape(b, -1)
    n = c * h * w
    latent[:, :, index] = flat.repeat(1, -(-n // flat.shape[1]))[:, :n].reshape(b, c, h, w)


def rf_scaling(sigma: torch.Tensor):
    """`RectifiedFlowScaling` (t_scaling_factor 1) in the EDM sigma parametrization: c_skip, c_out, c_in, c_noise."""
    t = sigma / (sigma + 1)
    return 1.0 - t, -t, 1.0 - t, t * 1.0


def rev_sigmas(sigma_min: float, sigma_max: float, num_steps: int, rho: float) -> torch.Tensor:
    """`get_rev_ts`: num_steps + 1 noise levels from sigma_max down to sigma_min (float64)."""
    i = torch.arange(num_steps + 1, dtype=torch.float64)
    return (sigma_max ** (1 / rho) + i / num_steps * (sigma_min ** (1 / rho) - sigma_max ** (1 / rho))) ** rho


def _bmul(a: torch.Tensor, x: torch.Tensor) -> torch.Tensor:  # `batch_mul`: a [B] broadcast over x [B, ...]
    return a.view(-1, *([1] * (x.ndim - 1))) * x


def phi1(t: torch.Tensor) -> torch.Tensor:
    return torch.expm1(t) / t


def res_x0_rk2_step(x_s, t, s, x0_s, s1, x0_s1):
    """`res_x0_rk2_step`: 2nd-order step from s to t using the x0 predictions at s and at the previous level s1."""
    s, t, m = -torch.log(s), -torch.log(t), -torch.log(s1)
    dt = t - s
    c2 = (m - s) / dt
    p1 = phi1(-dt)
    p2 = (p1 - 1.0) / (-dt)
    b1 = torch.nan_to_num(p1 - 1.0 / c2 * p2, nan=0.0)
    b2 = torch.nan_to_num(1.0 / c2 * p2, nan=0.0)
    return _bmul(torch.exp(-dt), x_s) + _bmul(dt, _bmul(b1, x0_s) + _bmul(b2, x0_s1))


class CosmosPolicy(PreTrainedPolicy):
    """Model inputs (from `CosmosPolicyProcessor`): `video` uint8 [B, 3, 1 + 4 (state_t - 1), H, W], `proprio` bf16
    [B, proprio_dim] in [-1, 1], `text_embeddings` [B, 512, 1024] (T5-11B)."""

    config_class = CosmosPolicyConfig
    config: CosmosPolicyConfig
    default_capabilities = PolicyCapabilities(outputs_value=True, supports_language=True)
    # the reference's FSDP units (`MiniTrainDIT.fully_shard`: blocks, final layer, timestep MLP): on several GPUs their
    # hooks fix the order in which the shared timestep embedding's gradients are summed (one GPU: no FSDP there)
    _fsdp_modules = ("Block", "FinalLayer", "TimestepEmbedding")

    def __init__(self, config: CosmosPolicyConfig):
        super().__init__(config)
        self.net = CosmosPredict2DiT(config.dit)
        self.vae = Wan21VAEEncoder()
        self.post_init()

    def frozen_modules(self) -> list[str]:
        return ["vae"]

    def _dtype(self) -> torch.dtype:
        return self.net.t_embedding_norm.weight.dtype  # (a root-unit parameter: gathered in the compute dtype)

    @torch.no_grad()
    def encode_video(self, video: torch.Tensor, eval_layout: bool = False) -> torch.Tensor:
        """uint8 video -> latents [B, 16, state_t, h, w] float32 (`_normalize_video_databatch_inplace`, `encode`). The
        reference eval's video is a [B, T, H, W, C] array viewed as [B, C, T, H, W] (`eval_layout`): the VAE's
        convolutions get that memory layout (cuDNN then computes in channels-last, with other roundings), so it is
        reproduced; its training batches are contiguous."""
        if eval_layout:
            video = video.permute(0, 2, 3, 4, 1).contiguous().permute(0, 4, 1, 2, 3)
        x = video.to(self._dtype()) / 127.5 - 1.0
        return (self.vae.encode(x, self.config.vae_temporal_window) * self.config.sigma_data).contiguous().float()

    def denoise(self, xt, sigma, gt, mask, context, fps, padding_mask) -> torch.Tensor:
        """x0 prediction (float32) of the noisy latents `xt` at noise level `sigma` [B]: the given frames (`mask`
        [B, 1, T, H, W] = 1) are replaced by `gt` in the network input and in the output."""
        c = self.config
        sigma = sigma.view(-1, 1, 1, 1, 1)
        c_skip, c_out, c_in, c_noise = rf_scaling(sigma)
        net_in = xt * c_in
        cond_in = gt.type_as(net_in) / c.sigma_data
        cmask = mask.repeat(1, xt.shape[1], 1, 1, 1).type_as(net_in)
        net_in = cond_in * cmask + net_in * (1 - cmask)
        c_noise_cond = rf_scaling(torch.ones_like(sigma) * c.sigma_conditional)[3]
        m = cmask.mean(dim=[1, 3, 4], keepdim=True)
        c_noise = c_noise_cond * m + c_noise * (1 - m)
        dt = self._dtype()
        out = self.net(
            net_in.to(dt), c_noise.squeeze(dim=[1, 3, 4]).to(dt), context, mask.to(dt), padding_mask, fps
        ).float()
        x0 = c_skip * xt + c_out * out
        return gt.type_as(x0) * cmask + x0 * (1 - cmask)

    def encode_observation(self, inputs: dict[str, torch.Tensor], *, state=None) -> dict[str, torch.Tensor]:
        c = self.config
        latents = self.encode_video(inputs["video"], eval_layout=True)
        gt = latents.clone()
        tile_into_frame(gt, inputs["proprio"], c.frame_index("proprio"))
        b, _, t, h, w = latents.shape
        mask = torch.zeros((b, 1, t, h, w), dtype=latents.dtype, device=latents.device)
        mask[:, :, : c.num_conditional_frames] += 1
        return {"gt": gt, "mask": mask, "context": inputs["text_embeddings"].to(self._dtype())}

    @torch.no_grad()
    def sample_actions(self, obs_enc, *, state=None, generator=None, trace=False, **kw) -> ActionOutput:
        c = self.config
        gt, mask, context = obs_enc["gt"], obs_enc["mask"], obs_enc["context"]
        b, device, dt = gt.shape[0], gt.device, self._dtype()
        fps = torch.full((b,), c.fps, dtype=dt, device=device)
        padding_mask = torch.zeros((b, 1, c.image_size, c.image_size), dtype=dt, device=device)
        if c.noise_seed is None:
            noise = randn_tensor(gt.shape, generator=generator, device=device)
        else:
            noise = torch.from_numpy(np.random.RandomState(c.noise_seed).standard_normal(gt.shape).astype(np.float32))
            noise = noise.to(device)

        def x0_fn(x: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
            sigma = sigma.to(torch.float32)
            return self.denoise(x.to(torch.float32), sigma, gt, mask, context, fps, padding_mask).to(torch.float64)

        x = noise * c.sigma_max
        sigmas = rev_sigmas(c.sigma_min, c.sigma_max, max(c.num_steps - 1, 1), c.rho).to(device)
        ones = torch.ones(b, dtype=torch.float64, device=device)
        if c.num_steps > 1:
            prev = None
            for s, t in itertools.pairwise(sigmas):
                x0 = x0_fn(x, s * ones)
                if prev is None:
                    x = _bmul((s - t) / s * ones, x0) + _bmul(t / s * ones, x)
                else:
                    x = res_x0_rk2_step(x, t * ones, s * ones, x0, prev[1], prev[0])
                prev = (x0, s * ones)
            latent = x0_fn(x, sigmas[-1] * ones).to(torch.float32)
        else:
            latent = x0_fn(x, sigmas[0] * ones).to(torch.float32)

        action_frame = latent[:, :, c.frame_index("action")].reshape(b, -1)
        n = c.chunk_size * c.action_dim
        actions = action_frame[:, : action_frame.shape[1] // n * n].reshape(b, -1, c.chunk_size, c.action_dim).mean(1)
        value = latent[:, :, c.frame_index("value")].reshape(b, -1).mean(dim=1)
        value = torch.clamp((value + 1) / 2, min=0, max=1)
        return ActionOutput(actions=actions, aux={"value": value, "latent": latent})

    def sample_sigma(self, b: int, device) -> torch.Tensor:
        """`HybridEDMSDE.sample_t` x sqrt(state_t) (`adjust_video_noise`) -> [B, 1]: with probability 0.7 log-normal
        (numpy's global RNG for the quantiles), else uniform; the global CUDA RNG for the choice and the uniforms."""
        c = self.config
        samples = torch.zeros(b, device=device)
        lognormal = torch.rand(b, device=device) < c.lognormal_prob
        k = int(lognormal.sum().item())
        if k:
            dist = NormalDist(mu=c.p_mean, sigma=c.p_std)
            samples[lognormal] = torch.exp(
                torch.tensor([dist.inv_cdf(q) for q in np.random.uniform(size=k)], device=device)
            )
        if k < b:
            samples[~lognormal] = torch.empty(b - k, device=device).uniform_(*c.uniform_sigma)
        return samples[:, None] * math.sqrt(c.state_t)

    def forward(self, **inputs: torch.Tensor) -> PolicyOutput:
        """Joint denoising loss on one demonstration or rollout sample per row (`compute_loss_with_epsilon_and_sigma`):
        x0 MSE over all latent frames, weighted by (1 + sigma)^2 / sigma^2, mean x `loss_scale`. Inputs as
        `sample_actions` plus `actions` [B, chunk, A], `future_proprio`, `value` [B] (all bf16, the reference's
        `LowPrecisionCallback`) and the per-row flags `world_model` (the action chunk is given) and `value_sample`
        (everything but the value is given). Random draws: epsilon (global CUDA RNG), then `sample_sigma`."""
        c, dt = self.config, self._dtype()
        x0 = self.encode_video(inputs["video"])
        b, _, t, h, w = x0.shape
        idx = {r: c.frame_index(r) for r in ("proprio", "action", "future_proprio", "value")}
        # the given frames (`set_video_condition`, `get_data_and_condition`): a bf16 copy of the latents
        gt = x0.to(dt)
        mask = torch.zeros((b, 1, t, h, w), dtype=dt, device=x0.device)
        mask[:, :, : c.num_conditional_frames] += 1
        mask[:, :, idx["action"]] = inputs["world_model"].view(b, 1, 1, 1).expand(-1, 1, h, w).to(dt)
        value_sample = inputs["value_sample"].view(b, 1, 1, 1, 1).bool()
        mask = torch.where(value_sample, torch.ones_like(mask), mask)
        mask[:, :, idx["value"]] = torch.where(value_sample[:, :, 0], 0, mask[:, :, idx["value"]])
        targets = {
            "action": inputs["actions"],
            "proprio": inputs["proprio"],
            "future_proprio": inputs["future_proprio"],
        }
        for latent in (gt, x0):
            for role, values in targets.items():
                tile_into_frame(latent, values, idx[role])
            latent[:, :, idx["value"]] = (
                inputs["value"].view(b, 1, 1, 1).expand(-1, x0.shape[1], h, w).to(latent.dtype)
            )

        epsilon = torch.randn(x0.shape, device=x0.device)
        sigma = self.sample_sigma(b, x0.device)
        xt = x0 + epsilon * sigma.view(b, 1, 1, 1, 1)
        fps = torch.full((b,), c.fps, dtype=dt, device=x0.device)
        padding_mask = torch.zeros((b, 1, c.image_size, c.image_size), dtype=dt, device=x0.device)
        pred = self.denoise(xt, sigma, gt, mask, inputs["text_embeddings"].to(dt), fps, padding_mask)
        weight = (1 + sigma) ** 2 / sigma**2
        loss = ((x0 - pred) ** 2 * weight.view(b, 1, 1, 1, 1)).mean() * c.loss_scale
        action = (x0 - pred)[:, :, idx["action"]].detach()
        return PolicyOutput(loss=loss, loss_dict={"action_mse": (action**2).mean(), "action_l1": action.abs().mean()})
