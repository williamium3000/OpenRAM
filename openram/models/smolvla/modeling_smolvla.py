# Copied from lerobot v0.4.0 (Apache-2.0): src/lerobot/policies/smolvla/modeling_smolvla.py (VLAFlowMatching,
# create_sinusoidal_pos_embedding, make_att_2d_masks, resize_with_pad, pad_vector, SmolVLAPolicy.forward /
# prepare_images) and smolvlm_with_expert.py (apply_rope, SmolVLMWithExpertModel: the interleaved VLM / expert layers,
# eager attention). Trimmed to the released configuration: cross-attention every other layer, as many expert layers as
# VLM layers, no image special tokens, no prefix padding, no ALOHA adaptation.
"""SmolVLA (docs/models/smolvla.md): SmolVLM2 encodes images, task and state (the prefix); a smaller Llama "action
expert" denoises the action chunk (the suffix), layer by layer next to the VLM: even layers self-attention over prefix +
suffix (causal among the actions), odd layers cross-attention from the suffix to the prefix's keys / values (projected
by the expert). Flow matching with t = 1 noise, 10 Euler steps over a KV cache of the prefix.

Precision as the reference: VLM and expert in bf16, the state / action / time projections and the expert's cross k / v
projections in float32 (`to_dtype` keeps them); eager attention in float32; residual sums written into the bf16 o_proj
outputs in place. Images are resized on the device (bilinear to 512, [-1, 1]); the state and the action targets are
z-scored on the device (the reference's normalizer runs after its device step). Training randomness: noise
(`torch.normal` on the device), then t (`Beta(1.5, 1)` on the CPU), both from the global RNGs.
"""

from __future__ import annotations

import math
from typing import Any, Self, cast

import torch
import torch.nn.functional as F
from torch import nn

from openram.modeling_utils import PreTrainedPolicy, randn_tensor
from openram.models.backbone.smolvlm import DecoderLayer, RMSNorm, SmolVLMModel, SmolVLMTextConfig
from openram.models.smolvla.configuration_smolvla import SmolVLAConfig, get_intermediate_size
from openram.outputs import ActionOutput, PolicyOutput

PROJECTIONS = ("state_proj", "action_in_proj", "action_out_proj", "action_time_mlp_in", "action_time_mlp_out")


# Copied from lerobot v0.4.0 policies/smolvla/smolvlm_with_expert.py apply_rope
def apply_rope(x: torch.Tensor, positions: torch.Tensor, max_wavelength: int = 10_000) -> torch.Tensor:
    """RoPE positions [B, L] to x [B, L, H, D], computed in float32."""
    d_half = x.shape[-1] // 2
    device, dtype = x.device, x.dtype
    x = x.to(torch.float32)
    freq_exponents = (2.0 / x.shape[-1]) * torch.arange(d_half, dtype=torch.float32, device=device)
    timescale = max_wavelength**freq_exponents
    radians = positions[..., None].to(torch.float32) / timescale[None, None, :].to(torch.float32)
    radians = radians[..., None, :]
    sin, cos = torch.sin(radians), torch.cos(radians)
    x1, x2 = x.split(d_half, dim=-1)
    res = torch.empty_like(x)
    res[..., :d_half] = x1 * cos - x2 * sin
    res[..., d_half:] = x2 * cos + x1 * sin
    return res.to(dtype)


# Copied from lerobot v0.4.0 policies/smolvla/modeling_smolvla.py create_sinusoidal_pos_embedding
def create_sinusoidal_pos_embedding(time: torch.Tensor, dimension: int, min_period: float, max_period: float):
    dtype = torch.float32 if time.device.type == "mps" else torch.float64  # get_safe_dtype
    fraction = torch.linspace(0.0, 1.0, dimension // 2, dtype=dtype, device=time.device)
    period = min_period * (max_period / min_period) ** fraction
    scaling_factor = 1.0 / period * 2 * math.pi
    sin_input = scaling_factor[None, :] * time[:, None]
    return torch.cat([torch.sin(sin_input), torch.cos(sin_input)], dim=1)


# Copied from lerobot v0.4.0 policies/smolvla/modeling_smolvla.py make_att_2d_masks
def make_att_2d_masks(pad_masks: torch.Tensor, att_masks: torch.Tensor) -> torch.Tensor:
    """Token i attends token j if j is valid and cumsum(att)[j] <= cumsum(att)[i] (big_vision's mask_ar)."""
    cumsum = torch.cumsum(att_masks, dim=1)
    att_2d_masks = cumsum[:, None, :] <= cumsum[:, :, None]
    pad_2d_masks = pad_masks[:, None, :] * pad_masks[:, :, None]
    return att_2d_masks & pad_2d_masks


# Copied from lerobot v0.4.0 policies/smolvla/modeling_smolvla.py resize_with_pad
def resize_with_pad(img: torch.Tensor, width: int, height: int, pad_value: float = -1) -> torch.Tensor:
    cur_height, cur_width = img.shape[2:]
    ratio = max(cur_width / width, cur_height / height)
    resized_height, resized_width = int(cur_height / ratio), int(cur_width / ratio)
    resized_img = F.interpolate(img, size=(resized_height, resized_width), mode="bilinear", align_corners=False)
    pad_height, pad_width = max(0, int(height - resized_height)), max(0, int(width - resized_width))
    return F.pad(resized_img, (pad_width, 0, pad_height, 0), value=pad_value)  # pad on left and top


# Copied from lerobot v0.4.0 policies/smolvla/modeling_smolvla.py pad_vector
def pad_vector(vector: torch.Tensor, new_dim: int) -> torch.Tensor:
    if vector.shape[-1] == new_dim:
        return vector
    new_vector = torch.zeros(*vector.shape[:-1], new_dim, dtype=vector.dtype, device=vector.device)
    new_vector[..., : vector.shape[-1]] = vector
    return new_vector


# Copied from lerobot v0.4.0 policies/smolvla/smolvlm_with_expert.py SmolVLMWithExpertModel.eager_attention_forward
def eager_attention(mask: torch.Tensor, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, num_kv_heads: int):
    """q [B, Lq, H, D], k / v [B, Lk, num_kv_heads, D], mask [B, Lq, Lk] -> [B, Lq, H * D] in v's dtype."""
    batch_size, sequence_length = k.shape[:2]
    num_heads, head_dim = q.shape[2], q.shape[3]
    groups = num_heads // num_kv_heads
    k = k[:, :, :, None, :].expand(batch_size, sequence_length, num_kv_heads, groups, head_dim)
    k = k.reshape(batch_size, sequence_length, num_kv_heads * groups, head_dim)
    v = v[:, :, :, None, :].expand(batch_size, sequence_length, num_kv_heads, groups, head_dim)
    v = v.reshape(batch_size, sequence_length, num_kv_heads * groups, head_dim)
    q, k = q.to(dtype=torch.float32).transpose(1, 2), k.to(dtype=torch.float32).transpose(1, 2)
    att_weights = torch.matmul(q, k.transpose(2, 3))
    att_weights *= head_dim**-0.5
    att_weights = att_weights.to(dtype=torch.float32)
    big_neg = torch.finfo(att_weights.dtype).min
    probs = F.softmax(torch.where(mask[:, None, :, :], att_weights, big_neg), dim=-1).to(dtype=v.dtype)
    out = torch.matmul(probs, v.permute(0, 2, 1, 3)).permute(0, 2, 1, 3)
    return out.reshape(batch_size, -1, num_kv_heads * groups * head_dim)


def decoder_layers(model: nn.Module) -> list[DecoderLayer]:
    return cast(list[DecoderLayer], list(cast(nn.ModuleList, model.layers)))


def qkv(layer: DecoderLayer, hidden_states: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """The layer's RMSNorm then q / k / v projections, [B, L, heads, head_dim] each."""
    hidden_states = layer.input_layernorm(hidden_states)
    shape = (*hidden_states.shape[:-1], -1, layer.self_attn.head_dim)
    hidden_states = hidden_states.to(dtype=layer.self_attn.q_proj.weight.dtype)
    a = layer.self_attn
    return (
        a.q_proj(hidden_states).view(shape),
        a.k_proj(hidden_states).view(shape),
        a.v_proj(hidden_states).view(shape),
    )


class Expert(nn.Module):
    """The action expert: Llama layers (no embeddings) of width `expert_hidden_size`; odd layers' k / v projections
    map the VLM's keys / values (num_kv_heads * head_dim) instead of the expert's hidden states."""

    def __init__(self, config: SmolVLAConfig):
        super().__init__()
        t = config.backbone.text
        width = config.expert_hidden_size
        c = SmolVLMTextConfig(hidden_size=width, intermediate_size=get_intermediate_size(width), num_layers=t.num_layers,
                              num_heads=t.num_heads, num_kv_heads=t.num_kv_heads, head_dim=t.head_dim,
                              rms_norm_eps=t.rms_norm_eps)  # fmt: skip
        layers = [DecoderLayer(c) for _ in range(c.num_layers)]
        kv = t.num_kv_heads * t.head_dim
        for layer in layers[1::2]:
            layer.self_attn.k_proj = nn.Linear(kv, kv, bias=False)
            layer.self_attn.v_proj = nn.Linear(kv, kv, bias=False)
        self.layers = nn.ModuleList(layers)
        self.norm = RMSNorm(width, eps=c.rms_norm_eps)


class SmolVLAPolicy(PreTrainedPolicy):
    config_class = SmolVLAConfig
    config: SmolVLAConfig

    def __init__(self, config: SmolVLAConfig):
        super().__init__(config)
        self.vlm = SmolVLMModel(config.backbone)
        self.expert = Expert(config)
        width, expert = config.backbone.text.hidden_size, config.expert_hidden_size
        self.state_proj = nn.Linear(config.max_state_dim, width)
        self.action_in_proj = nn.Linear(config.max_action_dim, expert)
        self.action_out_proj = nn.Linear(expert, config.max_action_dim)
        self.action_time_mlp_in = nn.Linear(expert * 2, expert)
        self.action_time_mlp_out = nn.Linear(expert, expert)
        self.to_dtype(torch.bfloat16)
        self.post_init()

    def frozen_modules(self) -> list[str]:
        return ["vlm"]  # freeze_vision_encoder + train_expert_only (the VLM also stays in eval mode)

    def to_dtype(self, dtype: torch.dtype) -> Self:
        """`dtype` (bf16: the reference's) for the VLM and the expert, float32 for the projections and the expert's
        cross-attention k / v (plain `nn.Linear`s the reference builds after the bf16 expert)."""
        keep = [getattr(self, n) for n in PROJECTIONS]
        keep += [
            m for layer in decoder_layers(self.expert)[1::2] for m in (layer.self_attn.k_proj, layer.self_attn.v_proj)
        ]
        fp32 = {id(t) for m in keep for t in m.parameters()}
        for t in [*self.parameters(), *self.buffers()]:
            if t.is_floating_point():
                t.data = t.data.to(torch.float32 if id(t) in fp32 else dtype)
        return self

    # ---- the interleaved VLM / expert layers (SmolVLMWithExpertModel.forward) ------------------------------------------
    def layers_forward(self, inputs_embeds: list, mask: torch.Tensor, position_ids: torch.Tensor, cache: dict | None,
                       fill_cache: bool) -> list:  # fmt: skip
        """`inputs_embeds` = [prefix or None, suffix or None]; `cache` (prefix keys / values per layer): filled with
        `fill_cache`, read when given otherwise. Returns the final-normed suffix (or None) and fills `cache`."""
        kv_heads = self.config.backbone.text.num_kv_heads
        for i, layers in enumerate(zip(decoder_layers(self.vlm.text_model), decoder_layers(self.expert), strict=True)):
            if fill_cache or i % 2 == 0:  # self-attention over the concatenated streams
                streams = [qkv(layer, h) for layer, h in zip(layers, inputs_embeds, strict=True) if h is not None]
                q, k, v = (torch.cat(t, dim=1) for t in zip(*streams, strict=True))
                q, k = apply_rope(q, position_ids), apply_rope(k, position_ids)
                if fill_cache:
                    assert cache is not None
                    cache[i] = (k, v)
                elif cache is not None:
                    k, v = torch.cat([cache[i][0], k], dim=1), torch.cat([cache[i][1], v], dim=1)
                att_outputs = [eager_attention(mask, q, k, v, kv_heads)]
            else:  # cross-attention: the expert attends to the prefix's keys / values through its own projections
                att_outputs = []
                expert_position_ids = position_ids
                if cache is None:
                    seq_len = inputs_embeds[0].shape[1]
                    prefix_position_ids, expert_position_ids = position_ids[:, :seq_len], position_ids[:, seq_len:]
                    q, k, v = qkv(layers[0], inputs_embeds[0])
                    q, k = apply_rope(q, prefix_position_ids), apply_rope(k, prefix_position_ids)
                    att_outputs.append(eager_attention(mask[:, :seq_len, :seq_len], q, k, v, kv_heads))
                else:
                    k, v = cache[i]
                expert = layers[1]
                h = expert.input_layernorm(inputs_embeds[1])
                h = h.to(dtype=expert.self_attn.q_proj.weight.dtype)
                eq = expert.self_attn.q_proj(h).view(*h.shape[:-1], -1, expert.self_attn.head_dim)
                k_ = k.to(dtype=expert.self_attn.k_proj.weight.dtype).view(*k.shape[:2], -1)
                ek = expert.self_attn.k_proj(k_).view(*k_.shape[:-1], -1, expert.self_attn.head_dim)
                v_ = v.to(dtype=expert.self_attn.v_proj.weight.dtype).view(*v.shape[:2], -1)
                ev = expert.self_attn.v_proj(v_).view(*v_.shape[:-1], -1, expert.self_attn.head_dim)
                expert_position_ids = expert_position_ids - torch.min(expert_position_ids, dim=1, keepdim=True).values
                expert_mask = mask[:, -inputs_embeds[1].shape[1] :, : ek.shape[1]]
                att_outputs.append(eager_attention(expert_mask, apply_rope(eq, expert_position_ids), ek, ev, kv_heads))
            outputs, start = [], 0
            for j, h in enumerate(inputs_embeds):
                if h is None:
                    outputs.append(None)
                    continue
                layer, att = layers[j], att_outputs[j] if j < len(att_outputs) else att_outputs[0]
                end = start + h.shape[1]
                if att.dtype != layer.self_attn.o_proj.weight.dtype:
                    att = att.to(layer.self_attn.o_proj.weight.dtype)
                out = layer.self_attn.o_proj(att[:, start:end])
                out += h
                after_first_residual = out.clone()
                out = layer.mlp(layer.post_attention_layernorm(out))
                out += after_first_residual
                outputs.append(out)
                start = end if len(att_outputs) == 1 else 0
            inputs_embeds = outputs
        return [None if inputs_embeds[1] is None else self.expert.norm(inputs_embeds[1])]

    # ---- prefix / suffix (VLAFlowMatching) -------------------------------------------------------------------------
    def embed_prefix(self, inputs: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Images [B, V, 3, H, W] float [0, 1], `lang_tokens` / `lang_masks` [B, L], raw `state` [B, state_dim] ->
        embeddings (float32), pad mask, attention-block mask."""
        c = self.config
        s = c.image_size
        embs, pad_masks, att_masks = [], [], []
        vision_dtype = self.vlm.vision_model.embeddings.patch_embedding.weight.dtype
        for img in inputs["images"].unbind(1):
            img = resize_with_pad(img, s, s, pad_value=0) * 2.0 - 1.0
            img_emb = self.vlm.embed_image(img.to(dtype=vision_dtype))
            img_emb = img_emb * torch.tensor(img_emb.shape[-1] ** 0.5, dtype=img_emb.dtype, device=img_emb.device)
            embs.append(img_emb)
            pad_masks.append(torch.ones(img_emb.shape[:2], dtype=torch.bool, device=img_emb.device))
            att_masks += [0] * img_emb.shape[1]
        lang_emb = self.vlm.text_model.embed_tokens(inputs["lang_tokens"])
        embs.append(lang_emb * math.sqrt(lang_emb.shape[-1]))
        pad_masks.append(inputs["lang_masks"])
        att_masks += [0] * lang_emb.shape[1]
        state = self.normalize(inputs["state"], c.state_mean, c.state_std)
        state_emb = self.state_proj(pad_vector(state, c.max_state_dim))[:, None, :]
        embs.append(state_emb)
        pad_masks.append(torch.ones(state_emb.shape[:2], dtype=torch.bool, device=state_emb.device))
        att_masks += [1]
        pad_mask = torch.cat(pad_masks, dim=1)
        att_mask = torch.tensor(att_masks, dtype=torch.bool, device=pad_mask.device)[None].expand(
            pad_mask.shape[0], -1
        )
        return torch.cat(embs, dim=1), pad_mask, att_mask

    def embed_suffix(self, noisy_actions: torch.Tensor, time: torch.Tensor) -> torch.Tensor:
        c = self.config
        action_emb = self.action_in_proj(noisy_actions)
        time_emb = create_sinusoidal_pos_embedding(time, c.expert_hidden_size, c.min_period, c.max_period)
        time_emb = time_emb.type(dtype=action_emb.dtype)[:, None, :].expand_as(action_emb)
        action_time_emb = self.action_time_mlp_in(torch.cat([action_emb, time_emb], dim=2))
        return self.action_time_mlp_out(F.silu(action_time_emb))

    def normalize(self, x: torch.Tensor, mean: tuple[float, ...], std: tuple[float, ...]) -> torch.Tensor:
        m, s = (torch.tensor(v, dtype=torch.float32, device=x.device) for v in (mean, std))
        return (x - m) / (s + 1e-8)

    def forward(self, **inputs: Any) -> PolicyOutput:
        """The flow-matching loss: MSE over every step and all `max_action_dim` dims (lerobot v0.4.0 applies no padding
        mask: it reads `actions_id_pad`)."""
        c = self.config
        actions = pad_vector(self.normalize(inputs["actions"], c.action_mean, c.action_std), c.max_action_dim)
        noise = torch.normal(mean=0.0, std=1.0, size=actions.shape, dtype=torch.float32, device=actions.device)
        beta = torch.distributions.Beta(concentration1=1.5, concentration0=1.0)
        time = beta.sample((actions.shape[0],)).to(device=actions.device, dtype=torch.float32) * 0.999 + 0.001
        time_expanded = time[:, None, None]
        x_t = time_expanded * noise + (1 - time_expanded) * actions
        u_t = noise - actions
        prefix, prefix_pad, prefix_att = self.embed_prefix(inputs)
        suffix = self.embed_suffix(x_t, time)
        pad_masks = torch.cat([prefix_pad, torch.ones(suffix.shape[:2], dtype=torch.bool, device=suffix.device)], 1)
        att_masks = torch.cat([prefix_att, torch.ones(suffix.shape[:2], dtype=torch.bool, device=suffix.device)], 1)
        mask, position_ids = make_att_2d_masks(pad_masks, att_masks), torch.cumsum(pad_masks, dim=1) - 1
        (suffix_out,) = self.layers_forward([prefix, suffix], mask, position_ids, None, fill_cache=False)
        v_t = self.action_out_proj(suffix_out[:, -c.chunk_size :].to(dtype=torch.float32))
        loss = F.mse_loss(u_t, v_t, reduction="none").mean()
        return PolicyOutput(loss=loss, loss_dict={"mse": loss.detach()})

    def encode_observation(self, inputs: dict[str, Any], *, state: Any = None) -> dict[str, Any]:
        """The prefix's KV cache (every layer self-attention over the prefix)."""
        prefix, pad, att = self.embed_prefix(inputs)
        cache: dict = {}
        self.layers_forward([prefix, None], make_att_2d_masks(pad, att), torch.cumsum(pad, dim=1) - 1, cache, True)
        return {"cache": cache, "prefix_pad": pad}

    def denoise_step(self, obs_enc: dict[str, Any], x_t: torch.Tensor, time: torch.Tensor) -> torch.Tensor:
        prefix_pad = obs_enc["prefix_pad"]
        suffix = self.embed_suffix(x_t, time)
        b, n = suffix.shape[:2]
        suffix_pad = torch.ones(b, n, dtype=torch.bool, device=suffix.device)
        mask = torch.cat([prefix_pad[:, None, :].expand(b, n, prefix_pad.shape[1]),
                          make_att_2d_masks(suffix_pad, suffix_pad)], dim=2)  # fmt: skip
        position_ids = torch.sum(prefix_pad, dim=-1)[:, None] + torch.cumsum(suffix_pad, dim=1) - 1
        (out,) = self.layers_forward([None, suffix], mask, position_ids, obs_enc["cache"], fill_cache=False)
        return self.action_out_proj(out[:, -self.config.chunk_size :].to(dtype=torch.float32))

    def sample_actions(self, obs_enc: dict[str, Any], *, state=None, generator=None, trace=False, **kw):
        """Euler from t = 1 with dt = -1 / num_steps (float32 device tensors, as the reference) -> normalized actions
        [B, chunk_size, action_dim] float32."""
        c = self.config
        device = obs_enc["prefix_pad"].device
        x_t = randn_tensor((obs_enc["prefix_pad"].shape[0], c.chunk_size, c.max_action_dim), generator=generator,
                           device=device)  # fmt: skip
        dt = torch.tensor(-1.0 / c.num_steps, dtype=torch.float32, device=device)
        time = torch.tensor(1.0, dtype=torch.float32, device=device)
        while time >= -dt / 2:
            x_t += dt * self.denoise_step(obs_enc, x_t, time.expand(x_t.shape[0]))
            time += dt
        return ActionOutput(actions=x_t[:, :, : c.action_dim])
