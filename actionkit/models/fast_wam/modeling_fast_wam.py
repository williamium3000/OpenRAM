# Ported from FastWAM (github.com/yuantianyuan01/FastWAM @7faa711, MIT): src/fastwam/models/wan22/{fastwam.py,
# fastwam_idm.py, fastwam_optional_idm.py, action_dit.py, mot.py, schedulers/scheduler_continuous.py}. The three MoT
# code paths (joint training, video prefill, action denoising on the cached video K/V) are one function, `mot_layer`.
"""FastWAM: a Wan2.2 video expert and a small action expert joined per layer by mixture-of-transformers attention.

At inference actions attend to the first video frame only, so the video K/V is prefilled once and actions are denoised
on it. Training is the optional-IDM recipe: actions attend to a clean copy of the video, all of it for a random subset
of the samples (inverse dynamics), else only its first frame.
"""

from __future__ import annotations

import functools
from collections.abc import Sequence
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

from actionkit.modeling_utils import PreTrainedPolicy, randn_tensor
from actionkit.models.backbone.wan.dit import (
    DiTBlock,
    WanVideoDiT,
    attention,
    rope_freqs,
    sinusoidal_embedding_1d,
)
from actionkit.models.backbone.wan.text_encoder import WanTextEncoder
from actionkit.models.backbone.wan.vae import WanVAE
from actionkit.models.fast_wam.configuration_fast_wam import FastWAMConfig
from actionkit.outputs import ActionOutput, PolicyOutput


class ActionDiT(nn.Module):
    """Action expert: Wan DiT blocks over action tokens, 1D RoPE, one timestep per sample."""

    def __init__(self, config: FastWAMConfig):
        super().__init__()
        v, d = config.video, config.action_hidden_dim
        self.action_encoder = nn.Linear(config.action_dim, d)
        self.text_embedding = nn.Sequential(nn.Linear(v.text_dim, d), nn.GELU(approximate="tanh"), nn.Linear(d, d))
        self.time_embedding = nn.Sequential(nn.Linear(v.freq_dim, d), nn.SiLU(), nn.Linear(d, d))
        self.time_projection = nn.Sequential(nn.SiLU(), nn.Linear(d, d * 6))
        self.blocks = nn.ModuleList(
            DiTBlock(d, v.attn_head_dim, v.num_heads, config.action_ffn_dim, v.eps) for _ in range(v.num_layers)
        )
        self.head = nn.Linear(d, config.action_dim)
        self.freq_dim, self.attn_head_dim = v.freq_dim, v.attn_head_dim

    def prepare(self, actions: torch.Tensor, timestep: torch.Tensor, context: torch.Tensor):
        """actions [B, T, A], timestep [B] or [1] -> tokens, t_mod [B, 6, D], context [B, L, D], freqs [T, 1, ·]."""
        t = self.time_embedding(sinusoidal_embedding_1d(self.freq_dim, timestep))
        t_mod = self.time_projection(t).unflatten(1, (6, t.shape[-1]))
        freqs = rope_freqs(self.attn_head_dim, actions.shape[1]).view(actions.shape[1], 1, -1).to(actions.device)
        return self.action_encoder(actions), t_mod, self.text_embedding(context), freqs


def mot_layer(
    blocks: Sequence[Any],  # DiTBlock per expert (ModuleList items are typed as Module)
    xs: Sequence[torch.Tensor],
    t_mods: Sequence[torch.Tensor],
    freqs: Sequence[torch.Tensor],
    contexts: Sequence[torch.Tensor],
    mask: torch.Tensor,
    prefix_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
):
    """One mixture-of-transformers layer: every expert uses its own block weights, attention is joint over the
    concatenated tokens (plus `prefix_kv`, cached keys/values of tokens not recomputed here) under `mask`.

    Returns the updated tokens per expert and this layer's (k, v) over the experts' tokens.
    """
    parts = [blk.qkv(x, t_mod, fr) for blk, x, t_mod, fr in zip(blocks, xs, t_mods, freqs, strict=True)]
    q, k, v = (torch.cat([p[i] for p in parts], dim=1) for i in range(3))
    k_all, v_all = (k, v) if prefix_kv is None else (torch.cat([prefix_kv[0], k], 1), torch.cat([prefix_kv[1], v], 1))
    out = attention(q, k_all, v_all, blocks[0].num_heads, mask).split([x.shape[1] for x in xs], dim=1)
    new = []
    for blk, x, o, p, ctx in zip(blocks, xs, out, parts, contexts, strict=True):
        # All True, but passed (and expanded) as in the reference: SDPA picks its kernel by the mask.
        ctx_mask = torch.ones(ctx.shape[:2], dtype=torch.bool, device=x.device)[:, None, None]
        new.append(blk.post(x, o, p[3], ctx, ctx_mask.expand(-1, 1, x.shape[1], -1)))
    return new, (k, v)


def mot_attention_mask(video_len: int, action_len: int, tokens_per_frame: int, device) -> torch.Tensor:
    """[video; action] boolean mask: video tokens attend causally to the first frame (the first frame sees only
    itself, later frames see everything), actions attend to each other and to the first frame only."""
    n = video_len + action_len
    mask = torch.zeros((n, n), dtype=torch.bool, device=device)
    mask[:video_len, :video_len] = True
    mask[:tokens_per_frame, tokens_per_frame:video_len] = False
    mask[video_len:, video_len:] = True
    mask[video_len:, :tokens_per_frame] = True
    return mask


def teacher_forcing_masks(video_len: int, action_len: int, tokens_per_frame: int, device):
    """Training masks over [noisy video; clean video; action] (`fastwam_idm.py`, `fastwam_optional_idm.py`): each video
    copy attends within itself like the video of `mot_attention_mask`, actions attend to each other and to the clean
    video: all of it (IDM mask) or its first frame (first-frame mask). Returns (idm, first_frame)."""
    v, n = video_len, 2 * video_len + action_len
    video = mot_attention_mask(v, 0, tokens_per_frame, device)
    idm = torch.zeros((n, n), dtype=torch.bool, device=device)
    idm[:v, :v] = video
    idm[v : 2 * v, v : 2 * v] = video
    idm[2 * v :, 2 * v :] = True
    first_frame = idm.clone()
    idm[2 * v :, v : 2 * v] = True
    first_frame[2 * v :, v : v + tokens_per_frame] = True
    return idm, first_frame


# ---- continuous flow matching (sigma = shift * u / (1 + (shift - 1) u), timestep = 1000 sigma) ----------------------
def _shift(u: torch.Tensor, shift: float) -> torch.Tensor:
    return shift * u / (1.0 + (shift - 1.0) * u)


def inference_schedule(num_steps: int, shift: float, num_train_timesteps: int, device, dtype):
    """Timesteps and Euler step sizes (sigma_{i+1} - sigma_i), from sigma = 1 to 0."""
    sigma = _shift(torch.linspace(1.0, 0.0, num_steps + 1, device=device, dtype=torch.float32), shift)
    return (sigma[:-1] * num_train_timesteps).to(dtype), (sigma[1:] - sigma[:-1]).to(dtype)


def sample_timesteps(batch: int, shift: float, num_train_timesteps: int, device, dtype) -> torch.Tensor:
    return (_shift(torch.rand((batch,), device=device, dtype=torch.float32), shift) * num_train_timesteps).to(dtype)


def training_weight(timestep: torch.Tensor, shift: float, num_train_timesteps: int) -> torch.Tensor:
    """Gaussian bump over timesteps, shifted to min 0 and normalized to mean 1 on the shifted training grid."""
    n = float(num_train_timesteps)

    def bump(t):
        return torch.exp(-2.0 * ((t - n / 2.0) / n) ** 2)

    grid = bump(_shift(torch.linspace(1.0, 0.0, num_train_timesteps + 1, dtype=torch.float64)[:-1], shift) * n)
    y_min = float(grid.min())
    norm = float((grid - y_min).mean())
    return (bump(timestep.float()) - y_min) / (norm + 1e-10)


def add_noise(x: torch.Tensor, noise: torch.Tensor, timestep: torch.Tensor, num_train_timesteps: int) -> torch.Tensor:
    sigma = (timestep / float(num_train_timesteps)).to(x.device, dtype=x.dtype).view(-1, *([1] * (x.ndim - 1)))
    return (1 - sigma) * x + sigma * noise


class FastWAMCore(nn.Module):
    """The trainable FastWAM network on latents and text embeddings (no VAE / text encoder)."""

    def __init__(self, config: FastWAMConfig):
        super().__init__()
        self.config = config
        self.video_expert = WanVideoDiT(config.video)
        self.action_expert = ActionDiT(config)
        self.proprio_encoder = nn.Linear(config.proprio_dim, config.video.text_dim)

    def context(self, text: torch.Tensor, proprio: torch.Tensor) -> torch.Tensor:
        """Text embeddings [B, L, text_dim] + one proprio token (proprio of the current frame, [B, proprio_dim])."""
        token = self.proprio_encoder(proprio.to(text.dtype).unsqueeze(1)).to(text.dtype)
        return torch.cat([text, token], dim=1)

    def prefill_video(self, first_latent: torch.Tensor, context: torch.Tensor, mask: torch.Tensor):
        """Run the video expert on the clean first latent frame [B, C, 1, h, w]; return per-layer (k, v)."""
        timestep = torch.zeros(first_latent.shape[:1], dtype=first_latent.dtype, device=first_latent.device)
        x, _, t_mod, ctx, freqs, _ = self.video_expert.prepare(first_latent, timestep, context)
        cache = []
        for blk in self.video_expert.blocks:
            (x,), kv = mot_layer([blk], [x], [t_mod], [freqs], [ctx], mask)
            cache.append(kv)
        return cache

    def action_velocity(self, actions, timestep, context, video_cache, mask) -> torch.Tensor:
        """Velocity for noisy `actions` [B, T, A] attending to the cached video K/V; `mask` [T, video + T]."""
        x, t_mod, ctx, freqs = self.action_expert.prepare(actions, timestep, context)
        for blk, kv in zip(self.action_expert.blocks, video_cache, strict=True):
            (x,), _ = mot_layer([blk], [x], [t_mod], [freqs], [ctx], mask, prefix_kv=kv)
        return self.action_expert.head(x)

    @torch.no_grad()
    def sample_actions(self, first_latent, context, noise, *, num_steps: int, shift: float) -> torch.Tensor:
        """Euler integration of the action flow from `noise` [B, T, A] (sigma 1) to actions (sigma 0)."""
        h, w = first_latent.shape[-2:]
        p = self.config.video.patch_size
        video_len = (h // p[1]) * (w // p[2])
        mask = mot_attention_mask(video_len, noise.shape[1], video_len, noise.device)
        cache = self.prefill_video(first_latent, context, mask[:video_len, :video_len])
        timesteps, deltas = inference_schedule(
            num_steps, shift, self.config.num_train_timesteps, noise.device, noise.dtype
        )
        x = noise
        for t, dt in zip(timesteps, deltas, strict=True):
            x = x + self.action_velocity(x, t.unsqueeze(0), context, cache, mask[video_len:]) * dt
        return x

    def joint_forward(self, noisy, t_video, clean, actions, t_action, context, idm):
        """Training forward with teacher forcing: the video expert runs on [noisy; clean] video latents [B, C, F, h, w]
        (the noisy video's first frame is clean), the action expert on noisy actions [B, T, A]; `idm` [B] selects
        `teacher_forcing_masks` per sample. Returns the velocities of the noisy video and of the actions."""
        xn, tn, tmod_n, ctx_v, freqs_n, grid = self.video_expert.prepare(noisy, t_video, context)
        xc, _, tmod_c, _, freqs_c, _ = self.video_expert.prepare(clean, torch.zeros_like(t_video), context)
        xa, tmod_a, ctx_a, freqs_a = self.action_expert.prepare(actions, t_action, context)
        idm_mask, first_mask = teacher_forcing_masks(xn.shape[1], xa.shape[1], grid[1] * grid[2], xn.device)
        mask = torch.where(idm.view(-1, 1, 1, 1), idm_mask, first_mask)  # [B, 1, N, N]
        # Both video copies go through the video expert as one sequence, as in the reference.
        xv, tmod_v, freqs_v = torch.cat([xn, xc], 1), torch.cat([tmod_n, tmod_c], 1), torch.cat([freqs_n, freqs_c])
        layer = mot_layer
        if self.config.gradient_checkpointing and torch.is_grad_enabled():
            layer = functools.partial(checkpoint, mot_layer, use_reentrant=False)
        for bv, ba in zip(self.video_expert.blocks, self.action_expert.blocks, strict=True):
            (xv, xa), _ = layer([bv, ba], [xv, xa], [tmod_v, tmod_a], [freqs_v, freqs_a], [ctx_v, ctx_a], mask)
        return self.video_expert.post(xv[:, : xn.shape[1]], tn, grid), self.action_expert.head(xa)

    def loss(self, latents, context, actions, action_is_pad, frame_is_pad):
        """Flow-matching loss on VAE latents [B, C, F, h, w] (first latent frame = clean conditioning) and actions
        [B, T, A]. `frame_is_pad` [B, 1 + 4 (F - 1)] flags padded video frames; a latent step is padded when all
        its frames are."""
        c = self.config
        b, n, device = latents.shape[0], c.num_train_timesteps, latents.device
        # Same random draws in the same order as the reference, so a seeded step reproduces its loss.
        noise_v = torch.randn_like(latents)
        t_v = sample_timesteps(b, c.video_shift, n, device, latents.dtype)
        noise_a = torch.randn_like(actions)
        t_a = sample_timesteps(b, c.action_shift, n, device, actions.dtype)
        torch.rand((b,), device=device)  # the reference's "noise the clean video" draw (`video_cond_noise_prob` = 0)
        idm = torch.rand((b,), device=device) < c.action_idm_prob
        noisy_v = add_noise(latents, noise_v, t_v, n)
        noisy_v[:, :, :1] = latents[:, :, :1]
        noisy_a = add_noise(actions, noise_a, t_a, n)

        pred_v, pred_a = self.joint_forward(noisy_v, t_v, latents, noisy_a, t_a, context, idm)

        target_v = (noise_v - latents)[:, :, 1:]  # the clean first frame is not predicted
        err_v = F.mse_loss(pred_v[:, :, 1:].float(), target_v.float(), reduction="none").mean(dim=(1, 3, 4))
        valid_v = ~frame_is_pad[:, 1:].view(b, err_v.shape[1], -1).all(dim=2)
        loss_v = _masked_mean(err_v, valid_v) * training_weight(t_v, c.video_shift, n)
        err_a = F.mse_loss(pred_a.float(), (noise_a - actions).float(), reduction="none").mean(dim=2)
        loss_a = _masked_mean(err_a, ~action_is_pad) * training_weight(t_a, c.action_shift, n)
        loss_v, loss_a = loss_v.mean(), loss_a.mean()
        return c.loss_lambda_video * loss_v + c.loss_lambda_action * loss_a, {"video": loss_v, "action": loss_a}


def _masked_mean(err: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Per-sample mean of `err` [B, N] over valid entries."""
    valid = valid.to(err.dtype)
    return (err * valid).sum(dim=1) / valid.sum(dim=1).clamp(min=1.0)


class FastWAMPolicy(PreTrainedPolicy):
    """`FastWAMCore` with its frozen Wan2.2 VAE and UMT5 text encoder.

    Model inputs (from `FastWAMProcessor`): `image` [B, 3, H, W] in [-1, 1] (cameras side by side), `proprio`
    [B, proprio_dim] normalized, `text_ids` / `text_mask` [B, text_len]; for training also `video`
    [B, 3, 1 + action_horizon / video_stride, H, W], `frame_is_pad` [B, F], `action` [B, T, A], `action_is_pad`.
    """

    config_class = FastWAMConfig
    config: FastWAMConfig

    def __init__(self, config: FastWAMConfig):
        super().__init__(config)
        self.core = FastWAMCore(config)
        self.vae = WanVAE(config.vae_dim, config.vae_dec_dim)
        self.text_encoder = WanTextEncoder(config.text_encoder)
        self.post_init()

    def frozen_modules(self) -> list[str]:
        return ["vae", "text_encoder"]

    @torch.no_grad()
    def encode_text(self, ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """T5 embeddings with padded positions zeroed (FastWAM then attends to all `text_len` positions)."""
        mask = mask.bool()
        return torch.where(mask[..., None], self.text_encoder(ids, mask), 0)

    def _dtype(self) -> torch.dtype:
        return self.core.proprio_encoder.weight.dtype

    def encode_observation(self, inputs: dict[str, torch.Tensor], *, state=None) -> dict[str, torch.Tensor]:
        with torch.no_grad():
            first = self.vae.encode(inputs["image"].to(self._dtype())[:, :, None])
        context = self.core.context(self.encode_text(inputs["text_ids"], inputs["text_mask"]), inputs["proprio"])
        return {"first_latent": first, "context": context}

    @torch.no_grad()
    def sample_actions(
        self, obs_enc, *, state=None, generator=None, trace=False, num_inference_steps: int | None = None
    ) -> ActionOutput:
        c = self.config
        first = obs_enc["first_latent"]
        noise = randn_tensor(
            (first.shape[0], c.action_horizon, c.action_dim),
            generator=generator,
            device=first.device,
            dtype=first.dtype,
        )
        shift = c.action_shift if c.action_infer_shift is None else c.action_infer_shift
        steps = num_inference_steps or c.num_inference_steps
        return ActionOutput(
            actions=self.core.sample_actions(first, obs_enc["context"], noise, num_steps=steps, shift=shift)
        )

    def forward(self, **inputs: torch.Tensor) -> PolicyOutput:
        with torch.no_grad():
            latents = self.vae.encode(inputs["video"].to(self._dtype()))
        context = self.core.context(self.encode_text(inputs["text_ids"], inputs["text_mask"]), inputs["proprio"])
        action = inputs["action"].to(latents.dtype)
        loss, parts = self.core.loss(latents, context, action, inputs["action_is_pad"], inputs["frame_is_pad"])
        return PolicyOutput(loss=loss, loss_dict={k: v.detach() for k, v in parts.items()})
