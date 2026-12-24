"""StarVLA (docs/models/starvla.md): a VLM backbone, a feature reader and an action head chosen by the config.

Backbones: Qwen3-VL / Qwen2.5-VL (`models/backbone/qwen3_vl`, `qwen2_5_vl`); both give the reference's
`hidden_states[-1]` (Qwen3-VL: before the final norm; Qwen2.5-VL: after it, as transformers 4.57.0 records them).
The Wan2.2 world model (WM4A, `models/backbone/wan`, `WanWMConfig`): the DiT's last block output at timestep 0;
WanOFT reads its mean over the tokens (bf16) through a linear map to `chunk` queries (float32, as the reference's
`autocast(float32)` region) into the OFT head.
Heads (the regression and flow heads run, as the reference, under `autocast(float32)`: weights and inputs of matmuls /
norms upcast):
- QwenOFT ("oft"): the last hidden state at the last `chunk` action-token positions, each mapped by the MLP-ResNet to
  one action step (explicit float32 layers); L1 loss; inference: one forward.
- QwenGR00T ("gr00t"): GR00T N1.5's flow-matching DiT cross-attending the whole last hidden state; flow-matching loss
  on the batch repeated; inference: Euler from noise.
- QwenPI ("pi"): the same DiT blocks, one per VLM layer, each cross-attending that layer's output.
- QwenFast ("fast"): the VLM's own LM head generates FAST action tokens; next-token loss.
Inference returns the normalized chunk [B, chunk, action_dim] (float32), QwenFast the generated ids [B, n]; the
processor maps either to LIBERO env actions.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn
from torch.distributions import Beta

from openram.modeling_utils import PreTrainedPolicy
from openram.models.backbone.cosmos_predict2.dit import CosmosPredict2DiT
from openram.models.backbone.cosmos_predict2.text_encoder import CosmosTextEncoder
from openram.models.backbone.cosmos_predict2.tokenizer import LATENT_MEAN as MEAN21
from openram.models.backbone.cosmos_predict2.tokenizer import LATENT_STD as STD21
from openram.models.backbone.cosmos_predict2.tokenizer import Wan21VAEEncoder
from openram.models.backbone.qwen2_5_vl import Qwen2_5VLConfig, Qwen2_5VLModel
from openram.models.backbone.qwen2_5_vl.modeling_qwen2_5_vl import get_rope_index
from openram.models.backbone.qwen3_vl import Qwen3VLModel
from openram.models.backbone.wan.dit import WanVideoDiT, rope_buffers
from openram.models.backbone.wan.text_encoder import WanTextEncoder
from openram.models.backbone.wan.vae import LATENT_MEAN, LATENT_STD, WanVAE
from openram.models.starvla.configuration_starvla import (
    CosmosWMConfig,
    FASTHeadConfig,
    GR00THeadConfig,
    LayerwiseFMHeadConfig,
    StarVLAConfig,
    WanWMConfig,
)
from openram.outputs import ActionOutput, PolicyOutput


class Float32LayerNorm(nn.LayerNorm):
    def forward(self, input: torch.Tensor) -> torch.Tensor:
        b = None if self.bias is None else self.bias.float()
        return F.layer_norm(input.float(), self.normalized_shape, self.weight.float(), b, self.eps)


class Float32Linear(nn.Linear):
    def forward(self, input: torch.Tensor) -> torch.Tensor:
        b = None if self.bias is None else self.bias.float()
        return F.linear(input.float(), self.weight.float(), b)


class MLPResNetBlock(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.norm = Float32LayerNorm(dim)
        self.fc = Float32Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + F.relu(self.fc(self.norm(x)))


class OFTHead(nn.Module):
    """OpenVLA-OFT's MLPResNet (prismatic/models/action_heads.py), per action query."""

    def __init__(self, input_dim: int, hidden_dim: int, action_dim: int, num_blocks: int):
        super().__init__()
        self.norm_in = Float32LayerNorm(input_dim)
        self.fc_in = Float32Linear(input_dim, hidden_dim)
        self.blocks = nn.ModuleList(MLPResNetBlock(hidden_dim) for _ in range(num_blocks))
        self.norm_out = Float32LayerNorm(hidden_dim)
        self.fc_out = Float32Linear(hidden_dim, action_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.fc_in(self.norm_in(x)))
        for block in self.blocks:
            x = block(x)
        return self.fc_out(self.norm_out(x))


# ---- QwenGR00T's head ---------------------------------------------------------------------------------------------------
# Copied from Isaac-GR00T N1.5 (Apache-2.0) gr00t/model/action_head/flow_matching_action_head.py and
# cross_attention_dit.py, with the diffusers 0.39.0 (Apache-2.0) modules they use (models/attention_processor.py
# Attention + AttnProcessor2_0, models/attention.py FeedForward, models/activations.py GELU, models/embeddings.py
# Timesteps / TimestepEmbedding / get_timestep_embedding), trimmed to the configuration StarVLA's QwenGR00T runs
# (ada_norm, no DiT positional embedding, "gelu-approximate", final dropout, no state). StarVLA's changes to them
# (cross_attention_dim = the VLM width, every other block self-attention, a plain MLP action encoder / decoder) are
# re-implemented from docs/models/starvla.md.
def swish(x: torch.Tensor) -> torch.Tensor:
    return x * torch.sigmoid(x)


def sinusoidal_encoding(timesteps: torch.Tensor, dim: int) -> torch.Tensor:
    """[B, T] (discretized) times -> [B, T, dim] float32 (sin, cos): GR00T's SinusoidalPositionalEncoding."""
    timesteps = timesteps.float()
    half_dim = dim // 2
    exponent = -torch.arange(half_dim, dtype=torch.float, device=timesteps.device) * (
        torch.log(torch.tensor(10000.0)) / half_dim
    )
    freqs = timesteps.unsqueeze(-1) * exponent.exp()
    return torch.cat([torch.sin(freqs), torch.cos(freqs)], dim=-1)


def timestep_embedding(timesteps: torch.Tensor, dim: int) -> torch.Tensor:
    """diffusers' `Timesteps(dim, flip_sin_to_cos=True, downscale_freq_shift=1)`: [B] -> [B, dim] float32 (cos, sin)."""
    half_dim = dim // 2
    exponent = -math.log(10000) * torch.arange(start=0, end=half_dim, dtype=torch.float32, device=timesteps.device)
    exponent = exponent / (half_dim - 1)
    emb = timesteps[:, None].float() * torch.exp(exponent)[None, :]
    emb = 1 * emb
    emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)
    return torch.cat([emb[:, half_dim:], emb[:, :half_dim]], dim=-1)


class MLP(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int):
        super().__init__()
        self.layer1 = nn.Linear(input_dim, hidden_dim)
        self.layer2 = nn.Linear(hidden_dim, output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layer2(F.relu(self.layer1(x)))


class ActionEncoder(nn.Module):
    """Noisy actions [B, T, A] and their discretized time [B] -> [B, T, dim]."""

    def __init__(self, action_dim: int, dim: int):
        super().__init__()
        self.dim = dim
        self.layer1 = nn.Linear(action_dim, dim)
        self.layer2 = nn.Linear(2 * dim, dim)
        self.layer3 = nn.Linear(dim, dim)

    def forward(self, actions: torch.Tensor, timesteps: torch.Tensor) -> torch.Tensor:
        a_emb = self.layer1(actions)
        tau_emb = sinusoidal_encoding(timesteps[:, None].expand(-1, actions.shape[1]), self.dim).to(a_emb.dtype)
        return self.layer3(swish(self.layer2(torch.cat([a_emb, tau_emb], dim=-1))))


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


class TimestepEncoder(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.timestep_embedder = TimestepEmbedder(dim)

    def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
        return self.timestep_embedder(timesteps)


class AdaLayerNorm(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.linear = nn.Linear(dim, dim * 2)
        self.norm = nn.LayerNorm(dim, 1e-5, elementwise_affine=False)

    def forward(self, x: torch.Tensor, temb: torch.Tensor) -> torch.Tensor:
        scale, shift = self.linear(F.silu(temb)).chunk(2, dim=1)
        return self.norm(x) * (1 + scale[:, None]) + shift[:, None]


class Attention(nn.Module):
    """diffusers' Attention (biased projections) with AttnProcessor2_0: SDPA without a mask; keys / values from
    `context` (cross-attention) or the input."""

    def __init__(self, dim: int, heads: int, head_dim: int, dropout: float, context_dim: int | None):
        super().__init__()
        self.heads = heads
        inner = heads * head_dim
        self.to_q = nn.Linear(dim, inner)
        self.to_k = nn.Linear(context_dim or dim, inner)
        self.to_v = nn.Linear(context_dim or dim, inner)
        self.to_out = nn.ModuleList([nn.Linear(inner, dim), nn.Dropout(dropout)])

    def forward(self, x: torch.Tensor, context: torch.Tensor | None) -> torch.Tensor:
        b = (x if context is None else context).shape[0]
        q = self.to_q(x)
        context = x if context is None else context
        k, v = self.to_k(context), self.to_v(context)
        head_dim = k.shape[-1] // self.heads
        q, k, v = (t.view(b, -1, self.heads, head_dim).transpose(1, 2) for t in (q, k, v))
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False)
        out = out.transpose(1, 2).reshape(b, -1, self.heads * head_dim).to(q.dtype)
        return self.to_out[1](self.to_out[0](out))


class GELU(nn.Module):
    """diffusers' GELU(approximate="tanh"): a Linear, then the tanh GELU."""

    def __init__(self, dim_in: int, dim_out: int):
        super().__init__()
        self.proj = nn.Linear(dim_in, dim_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.gelu(self.proj(x), approximate="tanh")


class FeedForward(nn.Module):
    """diffusers' FeedForward("gelu-approximate", final_dropout=True): GELU (Linear + tanh GELU), dropout, Linear,
    dropout."""

    def __init__(self, dim: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(GELU(dim, 4 * dim), nn.Dropout(dropout), nn.Linear(4 * dim, dim), nn.Dropout(dropout))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TransformerBlock(nn.Module):
    """GR00T's BasicTransformerBlock with ada_norm and final dropout (applied to the attention output on top of the
    attention's own dropout)."""

    def __init__(self, dim: int, heads: int, head_dim: int, dropout: float, context_dim: int | None):
        super().__init__()
        self.norm1 = AdaLayerNorm(dim)
        self.attn1 = Attention(dim, heads, head_dim, dropout, context_dim)
        self.norm3 = nn.LayerNorm(dim, 1e-5, elementwise_affine=False)
        self.ff = FeedForward(dim, dropout)
        self.final_dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, context: torch.Tensor | None, temb: torch.Tensor) -> torch.Tensor:
        x = self.final_dropout(self.attn1(self.norm1(x, temb), context)) + x
        return self.ff(self.norm3(x)) + x


class DiT(nn.Module):
    def __init__(self, c: GR00THeadConfig, context_dim: int):
        super().__init__()
        self.c = c
        inner = c.num_heads * c.attention_head_dim
        self.timestep_encoder = TimestepEncoder(inner)
        self.transformer_blocks = nn.ModuleList(
            TransformerBlock(
                inner, c.num_heads, c.attention_head_dim, c.dropout, None if self.self_attention(i) else context_dim
            )
            for i in range(c.num_layers)
        )
        self.norm_out = nn.LayerNorm(inner, eps=1e-6, elementwise_affine=False)
        self.proj_out_1 = nn.Linear(inner, 2 * inner)
        self.proj_out_2 = nn.Linear(inner, c.hidden_size)

    def self_attention(self, i: int) -> bool:
        return i % 2 == 1 and self.c.interleave_self_attention

    def forward(self, x: torch.Tensor, context: torch.Tensor, timesteps: torch.Tensor) -> torch.Tensor:
        temb = self.timestep_encoder(timesteps)
        x, context = x.contiguous(), context.contiguous()
        for i, block in enumerate(self.transformer_blocks):
            x = block(x, None if self.self_attention(i) else context, temb)
        shift, scale = self.proj_out_1(F.silu(temb)).chunk(2, dim=1)
        return self.proj_out_2(self.norm_out(x) * (1 + scale[:, None]) + shift[:, None])


class FlowHead(nn.Module):
    """GR00T's flow matching around a `velocity(actions, context, timesteps)` network (QwenGR00T, QwenPI).

    `context`: the VLM features the network reads (a tensor [B, L, D], or one per VLM layer)."""

    c: GR00THeadConfig | LayerwiseFMHeadConfig

    def __init__(self, action_dim: int, chunk: int, dim: int):
        super().__init__()
        self.chunk, self.action_dim = chunk, action_dim
        self.action_encoder = ActionEncoder(action_dim, dim)
        self.future_tokens = nn.Embedding(self.c.num_future_tokens, dim)
        self.position_embedding = nn.Embedding(self.c.max_seq_len, dim)
        nn.init.normal_(self.future_tokens.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.position_embedding.weight, mean=0.0, std=0.02)

    def tokens(self, actions: torch.Tensor, timesteps: torch.Tensor) -> torch.Tensor:
        """[future tokens, the noisy actions embedded with their time and learned positions] [B, F + chunk, dim]."""
        features = self.action_encoder(actions, timesteps)
        features = features + self.position_embedding(torch.arange(features.shape[1], device=features.device))[None]
        future = self.future_tokens.weight[None].expand(actions.shape[0], -1, -1)
        return torch.cat((future, features), dim=1)

    def velocity(self, actions: torch.Tensor, context: Any, timesteps: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def loss(self, context: Any, actions: torch.Tensor) -> torch.Tensor:
        """Flow-matching loss; `actions` [B, chunk, A] in the context's dtype. Draws (as the reference, in this order)
        the noise from the actions' device's default generator and the times from the CPU's."""
        noise = torch.randn(actions.shape, device=actions.device, dtype=actions.dtype)
        beta = Beta(self.c.noise_beta_alpha, self.c.noise_beta_beta)  # (CPU; built here: the policy may live on meta)
        sample = beta.sample(torch.Size([actions.shape[0]])).to(actions.device, dtype=actions.dtype)
        t = ((self.c.noise_s - sample) / self.c.noise_s)[:, None, None]
        noisy = (1 - t) * noise + t * actions
        pred = self.velocity(noisy, context, (t[:, 0, 0] * self.c.num_timestep_buckets).long())
        return ((pred - (actions - noise)) ** 2).mean()

    def sample(self, context: Any, generator: torch.Generator | None) -> torch.Tensor:
        """Euler from noise (the context's dtype; from `generator`, else the context device's default generator, as
        the reference) to the normalized chunk [B, chunk, A] (float32 after the first step)."""
        first = context if isinstance(context, torch.Tensor) else context[0]
        b, device, n = first.shape[0], first.device, self.c.num_inference_steps
        noise_device = device if generator is None else generator.device
        shape = (b, self.chunk, self.action_dim)
        actions = torch.randn(shape, dtype=first.dtype, device=noise_device, generator=generator).to(device)
        for step in range(n):
            timesteps = torch.full((b,), int(step / float(n) * self.c.num_timestep_buckets), device=device)
            actions = actions + 1.0 / n * self.velocity(actions, context, timesteps)
        return actions


class GR00THead(FlowHead):
    def __init__(self, c: GR00THeadConfig, context_dim: int, action_dim: int, chunk: int):
        self.c = c
        super().__init__(action_dim, chunk, c.input_embedding_dim)
        self.model = DiT(c, context_dim)
        self.action_decoder = MLP(c.hidden_size, c.hidden_size, action_dim)

    def velocity(self, actions: torch.Tensor, context: torch.Tensor, timesteps: torch.Tensor) -> torch.Tensor:
        out = self.action_decoder(self.model(self.tokens(actions, timesteps), context, timesteps))
        return out[:, -actions.shape[1] :]


class LayerwiseDiT(nn.Module):
    """The parts of QwenPI's DiT it runs: the time embedding and one block per VLM layer."""

    def __init__(self, c: LayerwiseFMHeadConfig, dim: int, num_layers: int):
        super().__init__()
        heads = dim // c.attention_head_dim
        self.timestep_encoder = TimestepEncoder(dim)
        self.transformer_blocks = nn.ModuleList(
            TransformerBlock(dim, heads, c.attention_head_dim, c.dropout, dim) for _ in range(num_layers)
        )


class LayerwiseFMHead(FlowHead):
    def __init__(self, c: LayerwiseFMHeadConfig, dim: int, num_layers: int, action_dim: int, chunk: int):
        self.c = c
        super().__init__(action_dim, chunk, dim)
        self.model = LayerwiseDiT(c, dim, num_layers)
        self.action_decoder = MLP(dim, c.decoder_hidden_size, action_dim)

    def velocity(
        self, actions: torch.Tensor, context: tuple[torch.Tensor, ...], timesteps: torch.Tensor
    ) -> torch.Tensor:
        temb = self.model.timestep_encoder(timesteps)
        x = self.tokens(actions, timesteps)
        for block, layer in zip(self.model.transformer_blocks, context, strict=True):
            x = block(x, layer, temb)
        return self.action_decoder(x)[:, -actions.shape[1] :]


# ---- QwenFast ------------------------------------------------------------------------------------------------------------
# Copied from transformers 4.57.0 (Apache-2.0): loss/loss_utils.py ForCausalLMLoss, generation/utils.py
# GenerationMixin._sample, generation/logits_process.py RepetitionPenaltyLogitsProcessor / TemperatureLogitsWarper /
# TopKLogitsWarper / TopPLogitsWarper, models/qwen2_5_vl/modeling_qwen2_5_vl.py (logits_to_keep=1, the decode steps'
# position ids), trimmed to greedy-or-sampled single-sequence decoding as QwenFast's `model.generate` runs it.
def causal_lm_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """transformers' ForCausalLMLoss: float32 logits, the labels shifted left (padded with -100), mean over the
    labelled positions."""
    logits = logits.float()
    shift_labels = F.pad(labels, (0, 1), value=-100)[..., 1:].contiguous()
    return F.cross_entropy(
        logits.view(-1, logits.shape[-1]), shift_labels.view(-1).to(logits.device), ignore_index=-100
    )


def warp(scores: torch.Tensor, seq: torch.Tensor, c: FASTHeadConfig) -> torch.Tensor:
    """The logits processors of the generation config, in transformers' order, each only when active: repetition
    penalty, then (sampling) temperature, top-k, top-p (float32 scores [B, V], the sequence so far [B, L])."""
    if c.repetition_penalty != 1.0:
        score = torch.gather(scores, 1, seq)
        penalized = torch.where(score < 0, score * c.repetition_penalty, score / c.repetition_penalty)
        scores = scores.scatter(1, seq, penalized)
    if not c.do_sample:
        return scores
    if c.temperature != 1.0:
        scores = scores / c.temperature
    if c.top_k != 0:
        top_k = min(c.top_k, scores.size(-1))
        scores = scores.masked_fill(scores < torch.topk(scores, top_k)[0][..., -1, None], -float("inf"))
    if c.top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(scores, descending=False)
        remove = sorted_logits.softmax(dim=-1).cumsum(dim=-1) <= (1 - c.top_p)
        remove[..., -1:] = 0
        scores = scores.masked_fill(remove.scatter(1, sorted_indices, remove), -float("inf"))
    return scores


class FASTHead(nn.Module):
    """The VLM's language-model head (tied to its embeddings) and decoding loop."""

    def __init__(self, c: FASTHeadConfig, width: int, vocab_size: int):
        super().__init__()
        self.c = c
        self.lm_head = nn.Linear(width, vocab_size, bias=False)

    @torch.no_grad()
    def generate(
        self, backbone: Qwen2_5VLModel, inputs: dict[str, Any], generator: torch.Generator | None
    ) -> torch.Tensor:
        """The generated ids [B, n] (finished rows padded with `pad_token_id`): prefill, then one
        token per step with the KV cache (unpadded batches), sampled from the warped scores (`generator`, else the
        device's default generator, as the reference)."""
        c, lm, bc = self.c, backbone.language_model, backbone.config
        ids, mask = inputs["input_ids"], inputs["attention_mask"]
        embeds = lm.embed_tokens(ids)
        image = backbone.visual(
            inputs["pixel_values"].type(backbone.visual.patch_embed.proj.weight.dtype), inputs["image_grid_thw"]
        )
        embeds = embeds.masked_scatter((ids == bc.token_ids.image_pad)[..., None].expand_as(embeds), image.to(embeds))
        position_ids, deltas = get_rope_index(ids, inputs["image_grid_thw"], mask, bc.vision.spatial_merge_size,
                                              bc.token_ids.image_pad, bc.token_ids.vision_start)  # fmt: skip
        cache: list = [[] for _ in lm.layers]
        hidden = lm(embeds, position_ids, mask, cache, 0)
        eos = torch.tensor(c.eos_token_ids, device=ids.device)
        seq, unfinished = ids, torch.ones(len(ids), dtype=torch.bool, device=ids.device)
        while True:
            scores = warp(self.lm_head(hidden[:, -1:, :])[:, -1, :].to(copy=True, dtype=torch.float32), seq, c)
            probs = F.softmax(scores, dim=-1)
            if not c.do_sample:  # greedy
                token = torch.argmax(scores, dim=-1)
            elif generator is None:
                token = torch.multinomial(probs, num_samples=1).squeeze(1)
            else:
                token = torch.multinomial(probs.to(generator.device), 1, generator=generator).squeeze(1).to(ids.device)
            token = torch.where(unfinished, token, c.pad_token_id)
            seq = torch.cat([seq, token[:, None]], dim=-1)
            unfinished &= ~torch.isin(token, eos)
            if not unfinished.any() or seq.shape[1] >= c.max_length:
                return seq[:, ids.shape[1] :]
            past = seq.shape[1] - 1
            mask = torch.cat([mask, mask.new_ones(len(ids), 1)], dim=-1)
            position_ids = (past + deltas)[None].expand(3, -1, -1)
            hidden = lm(lm.embed_tokens(seq[:, -1:]), position_ids, mask, cache, past)


# ---- WM4A: the Wan2.2 world model -----------------------------------------------------------------------------------
class WanWorldModel(nn.Module):
    """StarVLA's Wan2 interface (`WanWMConfig`): UMT5 and the VAE frozen, the DiT run once at timestep 0."""

    def __init__(self, c: WanWMConfig):
        super().__init__()
        self.text_encoder = WanTextEncoder(c.text)
        self.vae = WanVAE(c.vae_dim, c.vae_dec_dim)
        self.dit = WanVideoDiT(c.dit)

    def forward(
        self,
        video: torch.Tensor,
        text_ids: torch.Tensor,
        text_mask: torch.Tensor,
        generator: torch.Generator | None = None,
        layers: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, ...]:
        """video [B, 3, T, H, W] in [-1, 1], the UMT5 ids / mask [B, L] -> the last block's output [B, tokens, D]
        (`layers`: every block's, WanPI's reading).
        The VAE posterior sample's noise: from `generator`, else (the reference) the video device's default generator.
        Training: the encoders under bf16 autocast, as the reference's training step runs its whole forward (its eval
        runs them without; the posterior's `exp` then runs in float32, so do the latents)."""
        autocast = torch.autocast(video.device.type, torch.bfloat16, enabled=self.training)
        with torch.no_grad(), autocast:
            context = self.text_encoder(text_ids, text_mask)  # padded positions as encoded (no zeroing)
            # diffusers' Wan VAE encodes the first 1 + 4k frames and drops the rest (LIBERO: the wrist view)
            video = video[:, :, : 1 + 4 * ((video.shape[2] - 1) // 4)]
            z = self.vae.encode(
                video.to(self.vae.conv1.weight.dtype), sample=True, generator=generator, normalize=False
            )
            # normalized as StarVLA does: the statistics cast to the latents' dtype, 1 / std computed in it
            mean, std = (torch.tensor(v).view(1, -1, 1, 1, 1).to(z.device, z.dtype) for v in (LATENT_MEAN, LATENT_STD))
            latents = (z - mean) * (1.0 / std)
        latents = latents.to(self.dit.patch_embedding.weight.dtype)  # (autocast's cast of the patch embedding input)
        timestep = torch.zeros(len(latents), dtype=torch.long, device=latents.device)
        x, _, t_mod, context, rope, _ = self.dit.prepare(latents, timestep, context)
        outputs = []
        for block in self.dit.blocks:
            x = block(x, context, t_mod, rope)
            outputs.append(x)
        return tuple(outputs) if layers else x

    def reset_buffers(self) -> None:
        """The non-persistent buffers (RoPE tables, latent statistics) computed in float32 on the CPU, as the
        reference builds them (after a build on the meta device)."""
        c, shape = self.dit.config, (1, -1, 1, 1, 1)
        self.vae.mean, self.vae.inv_std = (
            torch.tensor(LATENT_MEAN).view(shape),
            torch.tensor(LATENT_STD).reciprocal().view(shape),
        )
        if c.diffusers:
            self.dit.rope_cos, self.dit.rope_sin = rope_buffers(c.attn_head_dim, c.rope_max_seq_len)


class CosmosWorldModel(nn.Module):
    """StarVLA's Cosmos-Predict2 interface (`CosmosWMConfig`): T5 and the Wan2.1 VAE frozen, the DiT run once at
    timestep 0 with every real latent frame marked in the condition mask."""

    def __init__(self, c: CosmosWMConfig):
        super().__init__()
        self.text_encoder = CosmosTextEncoder(c.text)
        self.vae = Wan21VAEEncoder(c.vae_dim)
        self.dit = CosmosPredict2DiT(c.dit)

    def forward(
        self,
        video: torch.Tensor,
        text_ids: torch.Tensor,
        text_mask: torch.Tensor,
        generator: torch.Generator | None = None,
        layers: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, ...]:
        """video [B, 3, T, H, W] in [-1, 1], the T5 ids / mask [B, L] -> the last block's output [B, tokens, D]
        (`layers`: every block's, CosmoPredict2PI's reading).
        The VAE posterior sample's noise: from `generator`, else (the reference) the video device's default generator.
        Training: the encoders under bf16 autocast, as the reference's training step runs its whole forward (its eval
        runs them without). The DiT always runs under the interface's own bf16 autocast. Off CUDA (tests) everything
        runs in float32: the reference exists on CUDA only, and the flow head's float32 autocast is CUDA-only too."""
        cuda = video.device.type == "cuda"
        autocast = torch.autocast(video.device.type, torch.bfloat16, enabled=self.training and cuda)
        with torch.no_grad(), autocast:
            context = self.text_encoder(text_ids, text_mask)
            frames = video.shape[2]  # the VAE takes the first 1 + 4k frames (LIBERO's two views: the agentview alone)
            video = video[:, :, : 1 + 4 * ((frames - 1) // 4)]
            z = self.vae.encode(
                video.to(self.vae.conv1.weight.dtype), sample=True, generator=generator, normalize=False
            )
            # normalized as StarVLA does: the statistics in the latents' dtype, a division (x the scheduler's
            # sigma_data, 1.0: exact)
            mean, std = (torch.tensor(v).view(1, -1, 1, 1, 1).to(z.device, z.dtype) for v in (MEAN21, STD21))
            latents = (z - mean) / std
        b, _, t, h, w = latents.shape
        condition_mask = latents.new_zeros(b, 1, t, h, w)
        condition_mask[:, :, : (frames - 1) // 4 + 1] = 1.0  # real (conditioning) latent frames: here all of them
        padding_mask = latents.new_zeros(1, 1, h, w)
        timestep = torch.zeros(b, dtype=torch.long, device=latents.device)
        with torch.autocast(latents.device.type, torch.bfloat16, enabled=cuda):
            return self.dit.forward_diffusers(latents, timestep, context, condition_mask, padding_mask, layers=layers)


def build_head(config: StarVLAConfig) -> OFTHead | FlowHead | FASTHead:
    """The config's head, freshly initialized (torch's default init; the flow heads' embeddings N(0, 0.02); QwenFast's
    LM head is tied to the embeddings by the policy)."""
    width, b = config.width, config.backbone
    if config.head == "oft":
        return OFTHead(width, width * config.oft.hidden_mult, config.action_dim, config.oft.num_blocks)
    if config.head == "gr00t":
        return GR00THead(config.gr00t, width, config.action_dim, config.chunk)
    if config.head == "fast":
        assert not isinstance(b, (WanWMConfig, CosmosWMConfig))
        return FASTHead(config.fast, width, b.text.vocab_size)
    # one layerwise block per feature layer: the VLM's decoder layers, or the world model's DiT blocks
    layers = (b.dit.num_layers if isinstance(b, WanWMConfig)
              else b.dit.num_blocks if isinstance(b, CosmosWMConfig) else b.text.num_layers)  # fmt: skip
    return LayerwiseFMHead(config.pi, width, layers, config.action_dim, config.chunk)


class StarVLAPolicy(PreTrainedPolicy):
    config_class = StarVLAConfig
    config: StarVLAConfig
    # no `_keep_in_fp32_modules`: DeepSpeed's bf16 cast rounds the RoPE `inv_freq` buffers in training too
    # (scripts/parity/starvla_train.py), as the eval server's `.to(torch.bfloat16)` does
    _fsdp_modules = ("TextDecoderLayer", "DecoderLayer", "VisionBlock")  # Qwen3-VL, Qwen2.5-VL

    def __init__(self, config: StarVLAConfig):
        super().__init__(config)
        b = config.backbone
        self.backbone = (
            WanWorldModel(b)
            if isinstance(b, WanWMConfig)
            else CosmosWorldModel(b)
            if isinstance(b, CosmosWMConfig)
            else Qwen2_5VLModel(b)
            if isinstance(b, Qwen2_5VLConfig)
            else Qwen3VLModel(b)
        )
        if isinstance(b, (WanWMConfig, CosmosWMConfig)) and config.head == "oft":  # `action_query_proj`
            self.query_proj = Float32Linear(config.width, config.chunk * config.width)
        self.head = build_head(config)
        if isinstance(self.head, LayerwiseFMHead):
            # The head reads every decoder layer's output. As FSDP units the layers' inputs would pass through FSDP's
            # post-backward function, which sums a layer's own two gradient contributions (residual, norm) before the
            # head's joins: head + (residual + norm) instead of the reference's (head + residual) + norm, another bf16
            # rounding. So the decoder layers stay in the root unit (all their parameters gathered at once).
            self._fsdp_modules = ("VisionBlock",)
        if isinstance(self.head, FASTHead):
            assert not isinstance(self.backbone, (WanWorldModel, CosmosWorldModel))
            self.head.lm_head.weight = self.backbone.language_model.embed_tokens.weight
        self.post_init()

    def frozen_modules(self) -> list[str]:
        wm = isinstance(self.backbone, (WanWorldModel, CosmosWorldModel))
        return ["backbone.text_encoder", "backbone.vae"] if wm else []

    def hidden_states(self, inputs: dict[str, Any]) -> tuple[torch.Tensor, ...]:
        """The reference's `hidden_states` (`num_layers + 1` tensors [B, L, hidden], padding positions included)."""
        assert not isinstance(self.backbone, (WanWorldModel, CosmosWorldModel))
        return self.backbone(
            inputs["input_ids"], inputs["attention_mask"], inputs["pixel_values"], inputs["image_grid_thw"]
        )

    def context(self, inputs: dict[str, Any], generator: torch.Generator | None = None) -> Any:
        """What the flow head reads: QwenGR00T `hidden_states[-1]`, QwenPI the last `num_layers` (one per block),
        the world models their tokens — the last DiT block's output (gr00t) or every block's (pi) (`generator`: the
        VAE sample's)."""
        if isinstance(self.backbone, (WanWorldModel, CosmosWorldModel)):
            layers = isinstance(self.head, LayerwiseFMHead)
            return self.backbone(inputs["video"], inputs["text_ids"], inputs["text_mask"], generator, layers=layers)
        hidden = self.hidden_states(inputs)
        assert not isinstance(self.config.backbone, (WanWMConfig, CosmosWMConfig))
        return hidden[-1] if isinstance(self.head, GR00THead) else hidden[-self.config.backbone.text.num_layers :]

    def action_queries(self, inputs: dict[str, Any], generator: torch.Generator | None = None) -> torch.Tensor:
        """[B, chunk, hidden]: the last hidden state at the last `chunk` positions of `inputs["action_token_id"]` [B];
        the world models (WanOFT, CosmoPredict2OFT): their features (`generator`: the VAE sample's) averaged over
        the tokens (in their dtype), mapped to `chunk` queries."""
        if isinstance(self.backbone, (WanWorldModel, CosmosWorldModel)):
            features = self.backbone(inputs["video"], inputs["text_ids"], inputs["text_mask"], generator)
            assert isinstance(features, torch.Tensor)
            b, _, d = features.shape
            return self.query_proj(features.mean(dim=1)).view(b, self.config.chunk, d)
        hidden = self.hidden_states(inputs)[-1]
        mask = inputs["input_ids"] == inputs["action_token_id"][:, None]
        if (mask.sum(1) < self.config.chunk).any():
            raise ValueError(f"fewer than {self.config.chunk} action tokens in a prompt")
        idx = torch.arange(mask.shape[1], device=mask.device).expand_as(mask)
        pos = torch.where(mask, idx, -1).topk(self.config.chunk, dim=-1).values.sort(dim=-1).values
        return hidden.gather(1, pos[..., None].expand(-1, -1, hidden.shape[-1]))

    @staticmethod
    def float32_autocast(x: torch.Tensor) -> torch.autocast:
        """The flow heads' `torch.autocast("cuda", dtype=torch.float32)` (QwenGR00T, QwenPI): matmuls, SDPA and norms of the
        bf16 weights / inputs in float32, elementwise ops in their inputs' dtype (a no-op off CUDA)."""
        return torch.autocast(x.device.type, dtype=torch.float32, enabled=x.device.type == "cuda")

    def forward(self, **inputs: Any) -> PolicyOutput:
        if isinstance(self.head, FASTHead):  # next-token loss on the answer (the processor's `labels`)
            h = self.hidden_states(inputs)[-1]
            if isinstance(self.backbone, Qwen3VLModel):  # its `hidden_states[-1]` is before the final norm (Qwen2.5's
                h = self.backbone.language_model.norm(h)  # is after), but the reference's logits read the normed state
            loss = causal_lm_loss(self.head.lm_head(h), inputs["labels"])
            return PolicyOutput(loss=loss, loss_dict={"ce": loss.detach()})
        if isinstance(self.head, OFTHead):
            pred = self.head(self.action_queries(inputs))
            loss = F.l1_loss(pred, inputs["actions"].to(pred.device, pred.dtype))
            return PolicyOutput(loss=loss, loss_dict={"l1": loss.detach()})
        context, head = self.context(inputs), self.head
        first = context if isinstance(context, torch.Tensor) else context[-1]
        actions = inputs["actions"].to(first.device, first.dtype)  # the reference's targets in the VLM's dtype
        assert isinstance(head, FlowHead)
        r = head.c.repeated_diffusion_steps
        repeated = (
            first.repeat(r, 1, 1) if isinstance(context, torch.Tensor) else tuple(h.repeat(r, 1, 1) for h in context)
        )
        with self.float32_autocast(first):
            loss = head.loss(repeated, actions.repeat(r, 1, 1))
        return PolicyOutput(loss=loss, loss_dict={"flow": loss.detach()})

    def encode_observation(self, inputs: dict[str, Any], *, state: Any = None) -> dict[str, Any]:
        return inputs

    def sample_actions(self, obs_enc: dict[str, Any], *, state: Any = None, generator=None, trace=False, **kw: Any):
        """The normalized chunk [B, chunk, A] (QwenFast: the generated ids [B, n]). Flow heads / QwenFast's sampling and
        WanOFT's VAE sample: `generator` if given, else (the reference) the default generator of the policy's device."""
        if isinstance(self.head, OFTHead):
            return ActionOutput(actions=self.head(self.action_queries(obs_enc, generator)))
        if isinstance(self.head, FASTHead):  # model-space actions = the generated ids (the processor decodes them)
            assert isinstance(self.backbone, Qwen2_5VLModel)
            return ActionOutput(actions=self.head.generate(self.backbone, obs_enc, generator))
        context = self.context(obs_enc, generator)
        with self.float32_autocast(context if isinstance(context, torch.Tensor) else context[-1]):
            return ActionOutput(actions=self.head.sample(context, generator))
