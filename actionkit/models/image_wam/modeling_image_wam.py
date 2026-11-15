# Ported from ImageWAM (github.com/yuyangalin/ImageWAM @5d4a341, MIT): src/imagewam/models/backbones/{imagewam.py
# (FLUX.2 paths: build_inputs_flux2, _append_proprio_to_context, _build_mot_attention_mask_flux2,
# _training_loss_flux2, infer_action_flux2), mot.py (_forward_flux2, prefill_flux2_video_cache,
# forward_flux2_action_with_video_cache), action_dit_flux2.py, flux2_video_expert.py}. The three MoT code paths
# (joint training, video prefix prefill, action denoising on the cached prefix K/V) are one method, `ImageWAMCore.mot`.
# Every op runs in the model dtype as in the reference, so in bf16 the RoPE positions, timesteps and Euler updates
# are bf16 too.
"""ImageWAM: a FLUX.2 [klein] image-edit expert and a small action expert joined per layer by mixture-of-transformers
attention over [text + proprio; current image; future image; actions].

Actions attend to the text and current image only (never to the future image), so inference prefills the prefix
K/V once and denoises actions on it; the future image is not generated.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from actionkit.modeling_utils import PreTrainedPolicy, randn_tensor
from actionkit.models.backbone.flux2.autoencoder import AutoEncoder
from actionkit.models.backbone.flux2.model import (
    Flux2,
    LastLayer,
    MLPEmbedder,
    Modulation,
    SelfAttention,
    SiLUActivation,
    SingleStreamBlock,
    apply_rope,
    flatten_heads,
    stream_post,
    stream_qkv,
    timestep_embedding,
)
from actionkit.models.backbone.qwen3.text_encoder import Qwen3TextEncoder
from actionkit.models.image_wam.configuration_image_wam import ImageWAMConfig
from actionkit.outputs import ActionOutput, PolicyOutput

# First RoPE axis per modality (FLUX.2 puts its first reference image at time 10, the generated image at 0).
REF_TIME, TARGET_TIME, ACTION_TIME = 10.0, 0.0, 2.0


class ActionDoubleBlock(nn.Module):
    """The image stream of a FLUX.2 double block, with hidden size != attention width."""

    def __init__(self, hidden_size: int, num_heads: int, head_dim: int, mlp_ratio: float):
        super().__init__()
        mlp_hidden_dim = int(hidden_size * mlp_ratio)
        self.img_norm1 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.img_attn = SelfAttention(hidden_size, num_heads, head_dim)
        self.img_norm2 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.img_mlp = nn.Sequential(
            nn.Linear(hidden_size, mlp_hidden_dim * 2, bias=False),
            SiLUActivation(),
            nn.Linear(mlp_hidden_dim, hidden_size, bias=False),
        )

    def qkv(self, x: Tensor, pe: Tensor, mod) -> tuple[Tensor, Tensor, Tensor]:
        q, k, v = stream_qkv(self.img_norm1, self.img_attn, x, mod[0])
        q, k = apply_rope(q, k, pe)
        return flatten_heads(q), flatten_heads(k), flatten_heads(v)

    def post(self, x: Tensor, attn_out: Tensor, mod) -> Tensor:
        return stream_post(self.img_attn, self.img_norm2, self.img_mlp, x, attn_out, *mod)


class ActionExpert(nn.Module):
    """`ActionDiTFlux2`: FLUX.2-style blocks over action tokens, one timestep per sample, bias-free except the
    action encoder. Heads, head dim and depth match the video expert."""

    def __init__(self, config: ImageWAMConfig):
        super().__init__()
        v, d = config.video, config.action_hidden_dim
        head_dim, r = v.hidden_size // v.num_heads, config.action_mlp_ratio
        self.action_encoder = nn.Linear(config.action_dim, d)
        self.time_in = MLPEmbedder(in_dim=256, hidden_dim=d, disable_bias=True)
        self.double_stream_modulation_img = Modulation(d, double=True, disable_bias=True)
        self.single_stream_modulation = Modulation(d, double=False, disable_bias=True)
        self.double_blocks = nn.ModuleList(ActionDoubleBlock(d, v.num_heads, head_dim, r) for _ in range(v.depth))
        self.single_blocks = nn.ModuleList(
            SingleStreamBlock(d, v.num_heads, head_dim, r) for _ in range(v.depth_single_blocks)
        )
        self.head = LastLayer(d, config.action_dim)


class VideoStream:
    """Video-expert tokens through the MoT layers: text and image ([current; future]) tokens, kept apart in the
    double blocks and concatenated in the single blocks; RoPE `pe` over [txt; img]; one timestep `vec` per sample."""

    stream: Tensor  # [txt; img], from the first single block on
    mlp: Tensor

    def __init__(self, expert: Flux2, txt: Tensor, img: Tensor, pe: Tensor, vec: Tensor):
        self.blocks: list[Any] = [*expert.double_blocks, *expert.single_blocks]
        self.n_double = len(expert.double_blocks)
        self.txt, self.img, self.pe, self.vec = txt, img, pe, vec
        self.mod_img = expert.double_stream_modulation_img(vec)
        self.mod_txt = expert.double_stream_modulation_txt(vec)
        self.mod_single = expert.single_stream_modulation(vec)[0]

    def qkv(self, i: int) -> tuple[Tensor, Tensor, Tensor]:
        if i < self.n_double:
            return self.blocks[i].qkv(self.img, self.txt, self.pe, self.mod_img, self.mod_txt)
        if i == self.n_double:  # first single block: text and image tokens become one stream
            self.stream = torch.cat([self.txt, self.img], dim=1)
        q, k, v, self.mlp = self.blocks[i].qkv(self.stream, self.pe, self.mod_single)
        return q, k, v

    def post(self, i: int, attn_out: Tensor) -> None:
        if i < self.n_double:
            self.img, self.txt = self.blocks[i].post(self.img, self.txt, attn_out, self.mod_img, self.mod_txt)
        else:
            self.stream = self.blocks[i].post(self.stream, attn_out, self.mlp, self.mod_single)
            self.txt, self.img = self.stream.split([self.txt.shape[1], self.img.shape[1]], dim=1)


class ActionStream:
    """Action-expert tokens through the MoT layers; one timestep `vec` per sample."""

    mlp: Tensor

    def __init__(self, expert: ActionExpert, x: Tensor, pe: Tensor, vec: Tensor):
        self.blocks: list[Any] = [*expert.double_blocks, *expert.single_blocks]
        self.n_double = len(expert.double_blocks)
        self.x, self.pe, self.vec = x, pe, vec
        self.mod_double = expert.double_stream_modulation_img(vec)
        self.mod_single = expert.single_stream_modulation(vec)[0]

    def qkv(self, i: int) -> tuple[Tensor, Tensor, Tensor]:
        if i < self.n_double:
            return self.blocks[i].qkv(self.x, self.pe, self.mod_double)
        q, k, v, self.mlp = self.blocks[i].qkv(self.x, self.pe, self.mod_single)
        return q, k, v

    def post(self, i: int, attn_out: Tensor) -> None:
        if i < self.n_double:
            self.x = self.blocks[i].post(self.x, attn_out, self.mod_double)
        else:
            self.x = self.blocks[i].post(self.x, attn_out, self.mlp, self.mod_single)


def text_ids(b: int, n: int, device, dtype) -> Tensor:
    ids = torch.zeros(b, n, 4, device=device, dtype=dtype)
    ids[..., 3] = torch.arange(n, device=device, dtype=dtype)[None, :]
    return ids


def image_ids(b: int, h: int, w: int, time: float, device, dtype) -> Tensor:
    ids = torch.zeros(h, w, 4, device=device, dtype=dtype)
    ids[..., 0] = time
    ids[..., 1] = torch.arange(h, device=device, dtype=dtype)[:, None]
    ids[..., 2] = torch.arange(w, device=device, dtype=dtype)[None, :]
    return ids.reshape(1, h * w, 4).repeat(b, 1, 1)


def action_ids(b: int, n: int, device, dtype) -> Tensor:
    ids = torch.zeros(b, n, 4, device=device, dtype=dtype)
    ids[..., 0] = ACTION_TIME
    ids[..., 1] = torch.arange(n, device=device, dtype=dtype)[None, :]
    return ids


def pack(latents: Tensor) -> Tensor:
    """AE latents [B, C, h, w] -> tokens [B, h * w, C]."""
    return latents.flatten(2).transpose(1, 2)


# Copied from actionkit.models.backbone.wan.dit.attention (mask [B, Sq, Sk] -> [B, 1, Sq, Sk], as MoT._mixed_attention)
def attention(q: Tensor, k: Tensor, v: Tensor, num_heads: int, mask: Tensor) -> Tensor:
    """q/k/v [B, S, H*D] -> [B, S, H*D]; `mask` [B, Sq, Sk] is boolean (True = attend)."""
    b, sq, _ = q.shape
    q, k, v = (t.view(b, t.shape[1], num_heads, -1).transpose(1, 2) for t in (q, k, v))
    out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask[:, None])
    return out.transpose(1, 2).reshape(b, sq, -1)


def mot_attention_mask(text_mask: Tensor, ref_len: int, target_len: int, action_len: int) -> Tensor:
    """[B, T, T] boolean mask over [txt; ref; target; action]: the [txt; ref] prefix attends to itself, the target to
    [prefix; target], actions to [prefix; actions] (never the target); padded text keys are masked for every query."""
    b, txt_len = text_mask.shape
    r0, x0 = txt_len, txt_len + ref_len
    a0 = x0 + target_len
    total = a0 + action_len
    mask = torch.zeros(b, total, total, dtype=torch.bool, device=text_mask.device)
    mask[:, :x0, :x0] = True
    mask[:, x0:a0, :a0] = True
    mask[:, a0:, :x0] = True
    mask[:, a0:, a0:] = True
    mask[:, :, :r0] &= text_mask.bool()[:, None, :]
    return mask


# Copied from actionkit.models.fast_wam.modeling_fast_wam (continuous flow matching,
# sigma = shift * u / (1 + (shift - 1) u), timestep = 1000 sigma).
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


def _masked_mean(err: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Per-sample mean of `err` [B, N] over valid entries."""
    valid = valid.to(err.dtype)
    return (err * valid).sum(dim=1) / valid.sum(dim=1).clamp(min=1.0)


# ---- end of copy -----------------------------------------------------------------------------------------------------


class ImageWAMCore(nn.Module):
    """The trainable ImageWAM network on AE latents and text embeddings (no AE / text encoder).

    Timesteps are in [0, num_train_timesteps]; the experts get `timestep / num_train_timesteps`.
    """

    def __init__(self, config: ImageWAMConfig):
        super().__init__()
        self.config = config
        self.video_expert = Flux2(config.video)
        self.action_expert = ActionExpert(config)
        self.proprio_encoder = nn.Linear(config.proprio_dim, config.video.context_in_dim)

    def context(self, text: Tensor, text_mask: Tensor, proprio: Tensor) -> tuple[Tensor, Tensor]:
        """Text embeddings [B, L, D] (right-padded, `text_mask` [B, L]) + one proprio token (current frame, [B, P])
        inserted right after the last valid text token -> context [B, L + 1, D], mask [B, L + 1]."""
        token = self.proprio_encoder(proprio.to(text.dtype).unsqueeze(1)).to(text.dtype)
        text_mask = text_mask.bool()
        b, n, d = text.shape
        valid = text_mask.sum(dim=1)
        index = torch.where(text_mask, text_mask.cumsum(1) - 1, valid[:, None] + (~text_mask).cumsum(1))
        context = text.new_zeros(b, n + 1, d).scatter(1, index[:, :, None].expand(-1, -1, d), text)
        context[torch.arange(b, device=text.device), valid] = token[:, 0]
        return context, torch.arange(n + 1, device=text.device)[None, :] <= valid[:, None]

    def video_stream(self, ref: Tensor, target: Tensor | None, timestep: Tensor, context: Tensor) -> VideoStream:
        """ref / target AE latents [B, C, h, w] (target None: prefix only), timestep [B] in [0, 1]."""
        v = self.video_expert
        (b, _, h, w), dtype, device = ref.shape, ref.dtype, ref.device
        tokens, ids = [pack(ref)], [image_ids(b, h, w, REF_TIME, device, dtype)]
        if target is not None:
            tokens.append(pack(target))
            ids.append(image_ids(b, h, w, TARGET_TIME, device, dtype))
        vec = v.time_in(timestep_embedding(timestep, 256))
        txt = v.txt_in(context)
        img = v.img_in(torch.cat(tokens, dim=1))
        pe = torch.cat([v.pe_embedder(text_ids(b, txt.shape[1], device, dtype)), v.pe_embedder(torch.cat(ids, 1))], 2)
        return VideoStream(v, txt, img, pe, vec)

    def action_stream(self, actions: Tensor, timestep: Tensor) -> ActionStream:
        """actions [B, T, A], timestep [B] in [0, 1]."""
        a = self.action_expert
        x = a.action_encoder(actions)
        vec = a.time_in(timestep_embedding(timestep, 256)).to(x.dtype)
        pe = self.video_expert.pe_embedder(action_ids(x.shape[0], x.shape[1], x.device, x.dtype))
        return ActionStream(a, x, pe, vec)

    def mot(self, streams: list[Any], mask: Tensor, cache=None) -> list[tuple[Tensor, Tensor]]:
        """Run `streams` ([video], [action] or [video, action]) through all double + single layers, in place. Each
        expert uses its own block weights; attention is joint over the concatenated tokens under `mask` (plus
        `cache[i]`, the prefix keys / values of layer i, when the prefix is not recomputed).

        Returns the per-layer (k, v) of the first stream.
        """
        c = self.config.video
        kv = []
        for i in range(c.depth + c.depth_single_blocks):
            parts = [s.qkv(i) for s in streams]
            q, k, v = (torch.cat([p[j] for p in parts], dim=1) for j in range(3))
            kv.append(parts[0][1:])
            if cache is not None:
                k, v = torch.cat([cache[i][0], k], 1), torch.cat([cache[i][1], v], 1)
            out = attention(q, k, v, c.num_heads, mask).split([p[0].shape[1] for p in parts], dim=1)
            for s, o in zip(streams, out, strict=True):
                s.post(i, o)
        return kv

    def prefill(self, ref: Tensor, timestep: Tensor, context: Tensor, mask: Tensor):
        """Run the video expert on the [txt; ref] prefix (`timestep` [B] in [0, num_train_timesteps]); return the
        per-layer (k, v). `mask` [B, P, P]."""
        return self.mot(
            [self.video_stream(ref, None, timestep / float(self.config.num_train_timesteps), context)], mask
        )

    def action_velocity(self, actions: Tensor, timestep: Tensor, cache, mask: Tensor) -> Tensor:
        """Velocity for noisy `actions` [B, T, A] attending to the cached prefix K/V; `mask` [B, T, P + T]."""
        action = self.action_stream(actions, timestep / float(self.config.num_train_timesteps))
        self.mot([action], mask, cache)
        return self.action_expert.head(action.x, action.vec)

    @torch.no_grad()
    def sample_actions(self, ref, context, context_mask, noise, *, num_steps: int, shift: float) -> Tensor:
        """Euler integration of the action flow from `noise` [B, T, A] (sigma 1) to actions (sigma 0), conditioned
        on the clean current-image latents `ref` [B, C, h, w] (prefix at timestep 0)."""
        b, ref_len, action_len = ref.shape[0], ref.shape[-2] * ref.shape[-1], noise.shape[1]
        prefix_len = context.shape[1] + ref_len
        prefix_mask = mot_attention_mask(context_mask, ref_len, 0, 0)
        cache = self.prefill(ref, torch.zeros(b, dtype=ref.dtype, device=ref.device), context, prefix_mask)
        mask = mot_attention_mask(context_mask, ref_len, 0, action_len)[:, prefix_len:]
        timesteps, deltas = inference_schedule(
            num_steps, shift, self.config.num_train_timesteps, noise.device, noise.dtype
        )
        x = noise
        for t, dt in zip(timesteps, deltas, strict=True):
            x = x + self.action_velocity(x, t.expand(b), cache, mask) * dt
        return x

    def joint_forward(self, ref, target, t_video, actions, t_action, context, context_mask):
        """Both experts on the clean current image `ref`, the noisy future image `target` (latents [B, C, h, w], the
        whole video stream at `t_video` [B]) and noisy `actions` [B, T, A] at `t_action` [B] -> velocities
        (target tokens [B, h * w, C], actions [B, T, A])."""
        n = float(self.config.num_train_timesteps)
        video = self.video_stream(ref, target, t_video / n, context)
        action = self.action_stream(actions, t_action / n)
        ref_len, target_len = ref.shape[-2] * ref.shape[-1], target.shape[-2] * target.shape[-1]
        self.mot([video, action], mot_attention_mask(context_mask, ref_len, target_len, actions.shape[1]))
        pred_video = self.video_expert.final_layer(video.img[:, ref_len:], video.vec)
        return pred_video, self.action_expert.head(action.x, action.vec)

    def loss(self, ref, target, context, context_mask, actions, action_is_pad, action_dim_is_pad):
        """Flow-matching loss on the future-image latents `target` [B, C, h, w] given the current `ref`, and on
        `actions` [B, T, A] (`action_is_pad` [B, T], `action_dim_is_pad` [B, A]). The video loss is not masked."""
        c = self.config
        b, n = actions.shape[0], c.num_train_timesteps
        x0 = pack(target)  # a permuted view: `randn_like` fills it in memory order, as the reference does
        # Same random draw order as the reference, so a seeded step reproduces its loss.
        noise_v = torch.randn_like(x0)
        t_v = sample_timesteps(b, c.video_shift, n, x0.device, x0.dtype)
        noise_a = torch.randn_like(actions)
        t_a = sample_timesteps(b, c.action_shift, n, actions.device, actions.dtype)
        noisy = add_noise(x0, noise_v, t_v, n).transpose(1, 2).reshape(target.shape)
        noisy_a = add_noise(actions, noise_a, t_a, n)

        pred_v, pred_a = self.joint_forward(ref, noisy, t_v, noisy_a, t_a, context, context_mask)

        err_v = F.mse_loss(pred_v.float(), (noise_v - x0).float(), reduction="none").flatten(1).mean(dim=1)
        loss_v = err_v * training_weight(t_v, c.video_shift, n)
        err_a = F.mse_loss(pred_a.float(), (noise_a - actions).float(), reduction="none")
        dim_valid = (~action_dim_is_pad).to(err_a.dtype)
        err_a = (err_a * dim_valid[:, None]).sum(dim=2) / dim_valid.sum(dim=1).clamp(min=1.0)[:, None]
        loss_a = _masked_mean(err_a, ~action_is_pad) * training_weight(t_a, c.action_shift, n)
        loss_v, loss_a = loss_v.mean(), loss_a.mean()
        return c.loss_lambda_video * loss_v + c.loss_lambda_action * loss_a, {"video": loss_v, "action": loss_a}


class ImageWAMPolicy(PreTrainedPolicy):
    """`ImageWAMCore` with its frozen FLUX.2 AE and Qwen3 text encoder.

    Model inputs (from `ImageWAMProcessor`): `image` [B, 3, H, W] in [-1, 1] (cameras side by side), `proprio`
    [B, proprio_dim] normalized, `text_ids` / `text_mask` [B, text_len]; for training also `target_image` (frame
    t + action_horizon, like `image`), `action` [B, T, A], `action_is_pad` [B, T], `action_dim_is_pad` [B, A].
    """

    config_class = ImageWAMConfig
    config: ImageWAMConfig

    def __init__(self, config: ImageWAMConfig):
        super().__init__(config)
        self.core = ImageWAMCore(config)
        self.ae = AutoEncoder(config.ae)
        self.text_encoder = Qwen3TextEncoder(config.text_encoder)
        self.post_init()

    def frozen_modules(self) -> list[str]:
        return ["ae", "text_encoder"]

    def _dtype(self) -> torch.dtype:
        return self.core.proprio_encoder.weight.dtype

    @torch.no_grad()
    def encode_image(self, image: Tensor) -> Tensor:
        """[B, 3, H, W] in [-1, 1] -> latents [B, C, H / 16, W / 16]."""
        return self.ae.encode(image.to(self._dtype())).to(self._dtype())

    def _context(self, inputs: dict[str, Tensor]) -> tuple[Tensor, Tensor]:
        with torch.no_grad():
            text = self.text_encoder(inputs["text_ids"], inputs["text_mask"]).to(self._dtype())
        return self.core.context(text, inputs["text_mask"], inputs["proprio"])

    def encode_observation(self, inputs: dict[str, Tensor], *, state=None) -> dict[str, Tensor]:
        context, context_mask = self._context(inputs)
        return {"ref": self.encode_image(inputs["image"]), "context": context, "context_mask": context_mask}

    @torch.no_grad()
    def sample_actions(
        self, obs_enc, *, state=None, generator=None, trace=False, num_inference_steps: int | None = None
    ) -> ActionOutput:
        c = self.config
        ref = obs_enc["ref"]
        noise = randn_tensor(
            (ref.shape[0], c.action_horizon, c.action_dim), generator=generator, device=ref.device, dtype=ref.dtype
        )
        actions = self.core.sample_actions(
            ref,
            obs_enc["context"],
            obs_enc["context_mask"],
            noise,
            num_steps=num_inference_steps or c.num_inference_steps,
            shift=c.action_shift,
        )
        return ActionOutput(actions=actions.float())

    def forward(self, **inputs: Tensor) -> PolicyOutput:
        context, context_mask = self._context(inputs)
        ref, target = self.encode_image(inputs["image"]), self.encode_image(inputs["target_image"])
        action = inputs["action"].to(self._dtype())
        loss, parts = self.core.loss(
            ref, target, context, context_mask, action, inputs["action_is_pad"], inputs["action_dim_is_pad"]
        )
        return PolicyOutput(loss=loss, loss_dict={k: v.detach() for k, v in parts.items()})
