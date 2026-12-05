"""GR00T N1.7 (docs/models/gr00t.md): the Cosmos-Reason2-2B VLM (Qwen3-VL, `models/backbone/qwen3_vl`) cut to its first
16 decoder layers, and GR00T's flow-matching action head on the last layer's output (before the final norm).

As the reference runs it (`Gr00tPolicy`: the whole model `.to(torch.bfloat16)`, no autocast) everything computes in
the weights' dtype: bf16, the RoPE `inv_freq` buffers rounded to bf16 too. Inference draws the initial noise
[B, action_horizon, max_action_dim] in bf16 from `generator` (default: the device's default generator, as the
reference) and integrates `num_inference_steps` Euler steps; it returns the normalized chunk [B, action_horizon,
max_action_dim] (the processor keeps the first `chunk` steps and `action_dim` values).
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn
from torch.distributions import Beta

from openram.modeling_utils import PreTrainedPolicy
from openram.models.backbone.qwen3_vl import Qwen3VLModel
from openram.models.gr00t.configuration_gr00t import Gr00tConfig, Gr00tHeadConfig
from openram.outputs import ActionOutput, PolicyOutput


# Copied from Isaac-GR00T @708617f (Apache-2.0) gr00t/model/modules/embodiment_conditioned_mlp.py and dit.py, with the
# diffusers 0.35.1 (Apache-2.0) modules they use (models/attention_processor.py Attention + AttnProcessor2_0 +
# Attention.prepare_attention_mask, models/attention.py FeedForward, models/activations.py GELU, models/embeddings.py
# Timesteps / TimestepEmbedding), trimmed to the configuration N1.7 runs: no positional embeddings in the blocks,
# "gelu-approximate", final dropout, AlternateVLDiT, no strict padding masks.
def swish(x: torch.Tensor) -> torch.Tensor:
    return x * torch.sigmoid(x)


# Copied from openram/models/starvla/modeling_starvla.py sinusoidal_encoding
def sinusoidal_encoding(timesteps: torch.Tensor, dim: int) -> torch.Tensor:
    """[B, T] (discretized) times -> [B, T, dim] float32 (sin, cos): GR00T's SinusoidalPositionalEncoding."""
    timesteps = timesteps.float()
    half_dim = dim // 2
    exponent = -torch.arange(half_dim, dtype=torch.float, device=timesteps.device) * (
        torch.log(torch.tensor(10000.0)) / half_dim
    )
    freqs = timesteps.unsqueeze(-1) * exponent.exp()
    return torch.cat([torch.sin(freqs), torch.cos(freqs)], dim=-1)


# Copied from openram/models/starvla/modeling_starvla.py timestep_embedding
def timestep_embedding(timesteps: torch.Tensor, dim: int) -> torch.Tensor:
    """diffusers' `Timesteps(dim, flip_sin_to_cos=True, downscale_freq_shift=1)`: [B] -> [B, dim] float32 (cos, sin)."""
    half_dim = dim // 2
    exponent = -math.log(10000) * torch.arange(start=0, end=half_dim, dtype=torch.float32, device=timesteps.device)
    exponent = exponent / (half_dim - 1)
    emb = timesteps[:, None].float() * torch.exp(exponent)[None, :]
    emb = 1 * emb
    emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)
    return torch.cat([emb[:, half_dim:], emb[:, :half_dim]], dim=-1)


class CategorySpecificLinear(nn.Module):
    """One weight [in, out] and bias per embodiment: x [B, T, in] -> bmm(x, W[id]) + b[id]."""

    def __init__(self, num_categories: int, input_dim: int, output_dim: int):
        super().__init__()
        self.W = nn.Parameter(0.02 * torch.randn(num_categories, input_dim, output_dim))
        self.b = nn.Parameter(torch.zeros(num_categories, output_dim))

    def forward(self, x: torch.Tensor, cat_ids: torch.Tensor) -> torch.Tensor:
        return torch.bmm(x, self.W[cat_ids]) + self.b[cat_ids].unsqueeze(1)


class CategorySpecificMLP(nn.Module):
    def __init__(self, num_categories: int, input_dim: int, hidden_dim: int, output_dim: int):
        super().__init__()
        self.layer1 = CategorySpecificLinear(num_categories, input_dim, hidden_dim)
        self.layer2 = CategorySpecificLinear(num_categories, hidden_dim, output_dim)

    def forward(self, x: torch.Tensor, cat_ids: torch.Tensor) -> torch.Tensor:
        return self.layer2(F.relu(self.layer1(x, cat_ids)), cat_ids)


class ActionEncoder(nn.Module):
    """MultiEmbodimentActionEncoder: noisy actions [B, T, A] and their discretized time [B] -> [B, T, dim]."""

    def __init__(self, action_dim: int, dim: int, num_embodiments: int):
        super().__init__()
        self.dim = dim
        self.W1 = CategorySpecificLinear(num_embodiments, action_dim, dim)
        self.W2 = CategorySpecificLinear(num_embodiments, 2 * dim, dim)
        self.W3 = CategorySpecificLinear(num_embodiments, dim, dim)

    def forward(self, actions: torch.Tensor, timesteps: torch.Tensor, cat_ids: torch.Tensor) -> torch.Tensor:
        a_emb = self.W1(actions, cat_ids)
        tau_emb = sinusoidal_encoding(timesteps[:, None].expand(-1, actions.shape[1]), self.dim).to(a_emb.dtype)
        return self.W3(swish(self.W2(torch.cat([a_emb, tau_emb], dim=-1), cat_ids)), cat_ids)


# Copied from openram/models/starvla/modeling_starvla.py TimestepEmbedder
class TimestepEmbedder(nn.Module):
    """diffusers' TimestepEmbedding(256, dim) (linear, SiLU, linear) on the 256-channel sinusoidal embedding, which is
    first cast to the weights' dtype (GR00T's TimestepEncoder)."""

    def __init__(self, dim: int):
        super().__init__()
        self.linear_1 = nn.Linear(256, dim)
        self.linear_2 = nn.Linear(dim, dim)

    def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
        proj = timestep_embedding(timesteps, 256).to(self.linear_1.weight.dtype)
        return self.linear_2(F.silu(self.linear_1(proj)))


# Copied from openram/models/starvla/modeling_starvla.py TimestepEncoder
class TimestepEncoder(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.timestep_embedder = TimestepEmbedder(dim)

    def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
        return self.timestep_embedder(timesteps)


# Copied from openram/models/starvla/modeling_starvla.py AdaLayerNorm
class AdaLayerNorm(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.linear = nn.Linear(dim, dim * 2)
        self.norm = nn.LayerNorm(dim, 1e-5, elementwise_affine=False)

    def forward(self, x: torch.Tensor, temb: torch.Tensor) -> torch.Tensor:
        scale, shift = self.linear(F.silu(temb)).chunk(2, dim=1)
        return self.norm(x) * (1 + scale[:, None]) + shift[:, None]


class Attention(nn.Module):
    """diffusers' Attention (biased projections) with AttnProcessor2_0: SDPA; keys / values from `context`
    (cross-attention) or the input; `mask` [B, S] (True = attend) repeated per head as `prepare_attention_mask` does."""

    def __init__(self, dim: int, heads: int, head_dim: int, dropout: float, context_dim: int | None):
        super().__init__()
        self.heads = heads
        inner = heads * head_dim
        self.to_q = nn.Linear(dim, inner)
        self.to_k = nn.Linear(context_dim or dim, inner)
        self.to_v = nn.Linear(context_dim or dim, inner)
        self.to_out = nn.ModuleList([nn.Linear(inner, dim), nn.Dropout(dropout)])

    def forward(self, x: torch.Tensor, context: torch.Tensor | None, mask: torch.Tensor | None = None) -> torch.Tensor:
        b = (x if context is None else context).shape[0]
        if mask is not None:
            mask = mask.repeat_interleave(self.heads, dim=0, output_size=mask.shape[0] * self.heads)
            mask = mask.view(b, self.heads, -1, mask.shape[-1])
        q = self.to_q(x)
        context = x if context is None else context
        k, v = self.to_k(context), self.to_v(context)
        head_dim = k.shape[-1] // self.heads
        q, k, v = (t.view(b, -1, self.heads, head_dim).transpose(1, 2) for t in (q, k, v))
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=0.0, is_causal=False)
        out = out.transpose(1, 2).reshape(b, -1, self.heads * head_dim).to(q.dtype)
        return self.to_out[1](self.to_out[0](out))


# Copied from openram/models/starvla/modeling_starvla.py GELU
class GELU(nn.Module):
    """diffusers' GELU(approximate="tanh"): a Linear, then the tanh GELU."""

    def __init__(self, dim_in: int, dim_out: int):
        super().__init__()
        self.proj = nn.Linear(dim_in, dim_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.gelu(self.proj(x), approximate="tanh")


# Copied from openram/models/starvla/modeling_starvla.py FeedForward
class FeedForward(nn.Module):
    """diffusers' FeedForward("gelu-approximate", final_dropout=True): GELU (Linear + tanh GELU), dropout, Linear,
    dropout."""

    def __init__(self, dim: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(GELU(dim, 4 * dim), nn.Dropout(dropout), nn.Linear(4 * dim, dim), nn.Dropout(dropout))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TransformerBlock(nn.Module):
    """GR00T's BasicTransformerBlock with final dropout (applied to the attention output on top of the attention's own
    dropout): `ada_norm` (the DiT: AdaLayerNorm on the time embedding, a plain LayerNorm before the feed-forward) or
    affine LayerNorms (the VL self-attention)."""

    def __init__(self, dim: int, heads: int, head_dim: int, dropout: float, context_dim: int | None, ada_norm: bool):
        super().__init__()
        self.norm1 = AdaLayerNorm(dim) if ada_norm else nn.LayerNorm(dim, eps=1e-5)
        self.attn1 = Attention(dim, heads, head_dim, dropout, context_dim)
        self.norm3 = nn.LayerNorm(dim, 1e-5, elementwise_affine=not ada_norm)
        self.ff = FeedForward(dim, dropout)
        self.final_dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        context: torch.Tensor | None = None,
        temb: torch.Tensor | None = None,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        h = self.norm1(x) if temb is None else self.norm1(x, temb)
        x = self.final_dropout(self.attn1(h, context, mask)) + x
        return self.ff(self.norm3(x)) + x


class DiT(nn.Module):
    """AlternateVLDiT: odd blocks self-attend, even blocks cross-attend the VL tokens, block i attends the text tokens
    when i % (2 * attend_text_every_n_blocks) == 0, else the image tokens (each within the attention mask)."""

    def __init__(self, c: Gr00tHeadConfig, context_dim: int):
        super().__init__()
        self.c = c
        inner = c.input_embedding_dim
        self.timestep_encoder = TimestepEncoder(inner)
        self.transformer_blocks = nn.ModuleList(
            TransformerBlock(
                inner, c.num_heads, c.attention_head_dim, c.dropout, None if i % 2 else context_dim, ada_norm=True
            )
            for i in range(c.num_layers)
        )
        self.norm_out = nn.LayerNorm(inner, eps=1e-6, elementwise_affine=False)
        self.proj_out_1 = nn.Linear(inner, 2 * inner)
        self.proj_out_2 = nn.Linear(inner, c.hidden_size)

    def forward(
        self, x: torch.Tensor, context: torch.Tensor, timesteps: torch.Tensor, image_mask: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:  # fmt: skip
        temb = self.timestep_encoder(timesteps)
        x, context = x.contiguous(), context.contiguous()
        image, text = image_mask & attention_mask, ~image_mask & attention_mask
        for i, block in enumerate(self.transformer_blocks):
            if i % 2:
                x = block(x, None, temb)
            else:
                x = block(x, context, temb, text if i % (2 * self.c.attend_text_every_n_blocks) == 0 else image)
        shift, scale = self.proj_out_1(F.silu(temb)).chunk(2, dim=1)
        return self.proj_out_2(self.norm_out(x) * (1 + scale[:, None]) + shift[:, None])


class VLSelfAttention(nn.Module):
    """SelfAttentionTransformer: affine-LayerNorm blocks over the VL tokens, no mask."""

    def __init__(self, c: Gr00tHeadConfig, dim: int):
        super().__init__()
        self.transformer_blocks = nn.ModuleList(
            TransformerBlock(dim, c.vl_num_heads, c.vl_attention_head_dim, c.dropout, None, ada_norm=False)
            for _ in range(c.vl_num_layers)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        for block in self.transformer_blocks:
            x = block(x)
        return x


class Gr00tActionHead(nn.Module):
    def __init__(self, c: Gr00tHeadConfig, context_dim: int):
        super().__init__()
        self.c = c
        n, dim = c.max_num_embodiments, c.input_embedding_dim
        self.model = DiT(c, context_dim)
        self.state_encoder = CategorySpecificMLP(n, c.max_state_dim, c.hidden_size, dim)
        self.action_encoder = ActionEncoder(c.max_action_dim, dim, n)
        self.action_decoder = CategorySpecificMLP(n, c.hidden_size, c.hidden_size, c.max_action_dim)
        self.vlln = nn.LayerNorm(context_dim)
        self.vl_self_attention = VLSelfAttention(c, context_dim)
        self.position_embedding = nn.Embedding(c.max_seq_len, dim)
        nn.init.normal_(self.position_embedding.weight, mean=0.0, std=0.02)

    def vl_features(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.vl_self_attention(self.vlln(hidden))

    def velocity(
        self, actions: torch.Tensor, timesteps: torch.Tensor, state_features: torch.Tensor, vl: torch.Tensor,
        image_mask: torch.Tensor, attention_mask: torch.Tensor, ids: torch.Tensor,
    ) -> torch.Tensor:  # fmt: skip
        """The decoder's output at the action tokens [B, T, max_action_dim]."""
        features = self.action_encoder(actions, timesteps, ids)
        features = features + self.position_embedding(torch.arange(features.shape[1], device=features.device))[None]
        x = torch.cat((state_features, features), dim=1)
        out = self.action_decoder(self.model(x, vl, timesteps, image_mask, attention_mask), ids)
        return out[:, -actions.shape[1] :]


class Gr00tPolicy(PreTrainedPolicy):
    config_class = Gr00tConfig
    config: Gr00tConfig
    _fsdp_modules = ("TextDecoderLayer", "VisionBlock")

    def __init__(self, config: Gr00tConfig):
        super().__init__(config)
        self.backbone = Qwen3VLModel(config.backbone)
        self.head = Gr00tActionHead(config.head, config.backbone.text.hidden_size)
        # Qwen3Backbone._apply_vision_patch_embed_channels_last: the patch Conv3d's input in channels_last_3d (another
        # cuDNN kernel: other bits); its weight stays contiguous after their load and bf16 cast
        self.backbone.visual.patch_embed.proj.register_forward_pre_hook(
            lambda m, a: (a[0].contiguous(memory_format=torch.channels_last_3d), *a[1:])
        )
        self.post_init()

    def frozen_modules(self) -> list[str]:
        return ["backbone"]  # tune_llm / tune_visual off; the head (projectors, DiT, vlln) is trained

    def encode_observation(self, inputs: dict[str, Any], *, state: Any = None) -> dict[str, torch.Tensor]:
        """VL features [B, L, 2048] after vlln + the VL self-attention, the masks, the state features [B, 1, dim]."""
        hidden = self.backbone(
            inputs["input_ids"], inputs["attention_mask"], inputs["pixel_values"], inputs["image_grid_thw"]
        )[-1]
        dtype = hidden.dtype
        ids = inputs["embodiment_id"]
        return {
            "vl": self.head.vl_features(hidden),
            "image_mask": inputs["input_ids"] == self.config.backbone.token_ids.image_pad,
            "attention_mask": inputs["attention_mask"] == 1,
            "state_features": self.head.state_encoder(inputs["state"].to(dtype), ids),
            "embodiment_id": ids,
        }

    def sample_actions(self, obs_enc: dict[str, Any], *, state: Any = None, generator=None, trace=False, **kw: Any):
        c, vl = self.config.head, obs_enc["vl"]
        b, device, n = vl.shape[0], vl.device, c.num_inference_steps
        noise_device = device if generator is None else generator.device
        shape = (b, c.action_horizon, c.max_action_dim)
        actions = torch.randn(shape, dtype=vl.dtype, device=noise_device, generator=generator).to(device)
        for step in range(n):
            timesteps = torch.full((b,), int(step / float(n) * c.num_timestep_buckets), device=device)
            v = self.head.velocity(
                actions, timesteps, obs_enc["state_features"], vl, obs_enc["image_mask"], obs_enc["attention_mask"],
                obs_enc["embodiment_id"],
            )  # fmt: skip
            actions = actions + 1.0 / n * v
        return ActionOutput(actions=actions)

    def forward(self, **inputs: Any) -> PolicyOutput:
        """Flow-matching loss on `inputs["action"]` [B, action_horizon, max_action_dim] where `inputs["action_mask"]`.
        Random draws as the reference, in its order: the state dropout (`torch.rand` on the device), the noise (the
        device's default generator), the times (Beta on the CPU)."""
        c = self.config.head
        enc = self.encode_observation(inputs)
        state_features, vl = enc["state_features"], enc["vl"]
        if self.training and c.state_dropout_prob > 0:
            drop = torch.rand(state_features.shape[0], device=state_features.device) < c.state_dropout_prob
            state_features = state_features * (1 - drop[:, None, None].to(state_features.dtype))
        actions = inputs["action"].to(vl.dtype)
        mask = inputs["action_mask"].to(vl.dtype)
        noise = torch.randn(actions.shape, device=actions.device, dtype=actions.dtype)
        beta = Beta(torch.tensor(float(c.noise_beta_alpha)), torch.tensor(float(c.noise_beta_beta)))  # (CPU, float32)
        t = (1 - beta.sample(torch.Size([actions.shape[0]])).to(actions.device, dtype=actions.dtype)) * c.noise_s
        t = t[:, None, None]
        noisy = (1 - t) * noise + t * actions
        timesteps = (t[:, 0, 0] * c.num_timestep_buckets).long()
        pred = self.head.velocity(
            noisy, timesteps, state_features, vl, enc["image_mask"], enc["attention_mask"], enc["embodiment_id"]
        )
        loss = (F.mse_loss(pred, actions - noise, reduction="none") * mask).sum() / (mask.sum() + 1e-6)
        return PolicyOutput(loss=loss, loss_dict={"flow": loss.detach()})
