# Copied from ginwind/VLA-JEPA @ ec90777 (MIT, Meta's V-JEPA 2 code with their action-token changes):
# starVLA/model/modules/world_model/vj2_predictor.py (VisionTransformerPredictorAC) and vj2_modules.py (ACBlock,
# ACRoPEAttention, MLP, build_action_block_causal_attention_mask, rotate_queries_or_keys). Trimmed to the LIBERO
# checkpoint's path: RoPE attention with SDPA, GELU MLP, no context masking, no extrinsics, dropout / drop-path 0,
# no activation checkpointing. The from-scratch init (trunc_normal + depth rescale) is dropped: every run of ours
# starts from a released checkpoint.
"""VLA-JEPA's latent world model: the action-conditioned V-JEPA 2 predictor.

`WorldModel(config)(x, actions)`: context features [B, T * grid^2, embed_dim] (T <= `steps`) and the VLM's action
hidden states [B, T * action_tokens, action_embed_dim] -> predicted next-step features [B, T * grid^2, embed_dim].
Each step's action tokens are interleaved before its frame tokens; a block-causal mask lets step t see steps <= t.

Arithmetic notes (as the reference): frame-token RoPE positions are floats (`1.0 * ids`, then scaled by
grid_size / grid -- the no-op is kept) so their angles compute in float32 even under bf16 autocast, while action
tokens rotate only the temporal third with **int64** positions, whose angles stay in the activation dtype; each of
the `action_tokens` per-step tokens runs its own qkv projection (the reference's loop); frequencies come from
`einsum`, sin / cos tiled (not interleaved) as in `backbone/vjepa2`; SDPA takes the sliced bool mask, no explicit
scale (head_dim's default), `dropout_p` = the proj dropout (0); unused `state_encoder` / `extrinsics_encoder`
linears stay, as the checkpoints (and the reference optimizer) carry them.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from openram.modeling_utils import ActionOutput, PolicyOutput, PreTrainedPolicy
from openram.models.backbone.qwen3_vl import Qwen3VLModel
from openram.models.backbone.vjepa2 import VJEPA2Encoder
from openram.models.starvla.configuration_starvla import GR00THeadConfig
from openram.models.starvla.modeling_starvla import MLP as HeadMLP
from openram.models.starvla.modeling_starvla import GR00THead, StarVLAPolicy
from openram.models.vla_jepa.configuration_vla_jepa import VLAJEPAConfig, WorldModelConfig


# Copied from vj2_modules.py build_action_block_causal_attention_mask (local_window_time = T: plain block causal)
def block_causal_mask(T: int, H: int, W: int, add_tokens: int) -> torch.Tensor:
    tokens_per_step = add_tokens + H * W
    mask = torch.zeros(T * tokens_per_step, T * tokens_per_step).bool()
    for t1 in range(T):
        mask[t1 * tokens_per_step : (t1 + 1) * tokens_per_step, : (t1 + 1) * tokens_per_step] = True
    return mask


# Copied from vj2_modules.py rotate_queries_or_keys (the tiled sin / cos, as backbone/vjepa2; freq via einsum)
def _rotate(x: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
    D = x.size(-1)
    omega = torch.arange(D // 2, dtype=x.dtype, device=x.device)
    omega /= D / 2.0
    omega = 1.0 / 10000**omega  # (D/2,)
    freq = torch.einsum("..., f -> ... f", pos, omega)  # (..., N, D/2), outer product
    emb_sin = freq.sin().squeeze(-1).repeat(1, 1, 1, 2)
    emb_cos = freq.cos().squeeze(-1).repeat(1, 1, 1, 2)
    y = x.unflatten(-1, (-1, 2))
    y1, y2 = y.unbind(dim=-1)
    y = torch.stack((-y2, y1), dim=-1).flatten(-2)
    return (x * emb_cos) + (y * emb_sin)


# Copied from vj2_modules.py ACRoPEAttention (mask=None path, H = W = grid_size)
class RopeAttention(nn.Module):
    def __init__(self, c: WorldModelConfig):
        super().__init__()
        self.num_heads = c.num_heads
        self.head_dim = c.hidden_size // c.num_heads
        self.qkv = nn.Linear(c.hidden_size, c.hidden_size * 3)
        self.proj = nn.Linear(c.hidden_size, c.hidden_size)
        self.grid_size = c.grid_size
        self.rope_dim = 2 * (self.head_dim // 3 // 2)  # per (step, row, column) third; any remainder unrotated

    def _qkv(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        qkv = self.qkv(x).unflatten(-1, (3, self.num_heads, -1)).permute(2, 0, 3, 1, 4)
        return qkv[0], qkv[1], qkv[2]  # each [B, num_heads, N, head_dim]

    def _rotate_thirds(self, qk: torch.Tensor, positions: tuple[torch.Tensor, ...]) -> torch.Tensor:
        thirds = [
            _rotate(qk[..., s : s + self.rope_dim], pos=pos)
            for s, pos in zip(range(0, 3 * self.rope_dim, self.rope_dim), positions, strict=True)
        ]
        if 3 * self.rope_dim < self.head_dim:
            thirds.append(qk[..., 3 * self.rope_dim :])
        return torch.cat(thirds, dim=-1)

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor, T: int, action_tokens: int) -> torch.Tensor:
        B, N, C = x.size()
        ids = torch.arange(T * self.grid_size**2, device=x.device)
        tokens_per_frame = self.grid_size**2
        step_pos = 1.0 * (ids // tokens_per_frame)  # floats, as the reference's `separate_positions`
        row_pos = 1.0 * (ids % tokens_per_frame // self.grid_size) * (self.grid_size / self.grid_size)
        column_pos = 1.0 * (ids % tokens_per_frame % self.grid_size) * (self.grid_size / self.grid_size)

        x = x.view(B, T, action_tokens + tokens_per_frame, C)
        action_q, action_k, action_v = [], [], []
        for i in range(action_tokens):  # the reference projects each per-step action token separately
            q, k, v = self._qkv(x[:, :, i, :])
            time = torch.arange(T, device=x.device)  # int64: the angles stay in the activation dtype
            q = torch.cat([_rotate(q[..., : self.rope_dim], pos=time), q[..., self.rope_dim :]], dim=-1)
            k = torch.cat([_rotate(k[..., : self.rope_dim], pos=time), k[..., self.rope_dim :]], dim=-1)
            action_q.append(q.view(B, self.num_heads, T, 1, -1))
            action_k.append(k.view(B, self.num_heads, T, 1, -1))
            action_v.append(v.view(B, self.num_heads, T, 1, -1))

        q, k, v = self._qkv(x[:, :, action_tokens:, :].flatten(1, 2))
        q = self._rotate_thirds(q, (step_pos, row_pos, column_pos))
        k = self._rotate_thirds(k, (step_pos, row_pos, column_pos))

        def merge(frames: torch.Tensor, actions: list[torch.Tensor]) -> torch.Tensor:
            frames = frames.view(B, self.num_heads, T, tokens_per_frame, -1)
            return torch.cat([torch.cat(actions, dim=3), frames], dim=3).flatten(2, 3)

        out = F.scaled_dot_product_attention(merge(q, action_q), merge(k, action_k), merge(v, action_v),
                                             attn_mask=attn_mask)  # fmt: skip
        return self.proj(out.transpose(1, 2).reshape(B, N, C))


# Copied from vj2_modules.py ACBlock (GELU MLP, drop path 0) + MLP
class PredictorBlock(nn.Module):
    def __init__(self, c: WorldModelConfig):
        super().__init__()
        self.norm1 = nn.LayerNorm(c.hidden_size)  # the reference's default eps 1e-5 (not the encoder's 1e-6)
        self.attn = RopeAttention(c)
        self.norm2 = nn.LayerNorm(c.hidden_size)
        self.mlp = MLP(c)

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor, T: int, action_tokens: int) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), attn_mask, T, action_tokens)
        return x + self.mlp(self.norm2(x))


class MLP(nn.Module):
    def __init__(self, c: WorldModelConfig):
        super().__init__()
        self.fc1 = nn.Linear(c.hidden_size, int(c.hidden_size * c.mlp_ratio))
        self.fc2 = nn.Linear(int(c.hidden_size * c.mlp_ratio), c.hidden_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(x)))


# Copied from vj2_predictor.py VisionTransformerPredictorAC (use_rope, GELU, no extrinsics / masking / checkpointing)
class WorldModel(nn.Module):
    def __init__(self, config: WorldModelConfig):
        super().__init__()
        self.config = config
        self.predictor_embed = nn.Linear(config.embed_dim, config.hidden_size)
        self.action_encoder = nn.Linear(config.action_embed_dim, config.hidden_size)
        # never used, but the checkpoints (and the reference's optimizer) carry both
        self.state_encoder = nn.Linear(config.action_embed_dim, config.hidden_size)
        self.extrinsics_encoder = nn.Linear(config.action_embed_dim - 1, config.hidden_size)
        self.predictor_blocks = nn.ModuleList(PredictorBlock(config) for _ in range(config.num_layers))
        self.predictor_norm = nn.LayerNorm(config.hidden_size)
        self.predictor_proj = nn.Linear(config.hidden_size, config.embed_dim)
        mask = block_causal_mask(config.steps, config.grid_size, config.grid_size, add_tokens=config.action_tokens)
        self.attn_mask: torch.Tensor
        self.register_buffer("attn_mask", mask, persistent=False)

    def forward(self, x: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        x = self.predictor_embed(x)
        B, N, D = x.size()
        T = N // self.config.grid_size**2
        actions = self.action_encoder(actions).view(B, T, -1, D)
        x = torch.cat([actions, x.view(B, T, -1, D)], dim=2).flatten(1, 2)
        attn_mask = self.attn_mask[: x.size(1), : x.size(1)]
        for block in self.predictor_blocks:
            x = block(x, attn_mask, T, self.config.action_tokens)
        x = x.view(B, T, -1, D)[:, :, self.config.action_tokens :, :].flatten(1, 2)
        return self.predictor_proj(self.predictor_norm(x))


# ---- the action head ------------------------------------------------------------------------------------------------------
# VLA-JEPA's FlowmatchingActionHead (GR00T_ActionHeader.py, byte-identical to starVLA @ 2318d9d, the code
# models/starvla's GR00THead reproduces bit for bit) with the state path QwenGR00T leaves unused: one state token
# (an MLP off the 8-dim state) prepended before the future tokens.
class ActionHead(GR00THead):
    """`loss` / `sample` take `context = (embodied_tokens, state)`: the VLM's `<|embodied_action|>` hidden states
    [B, 32, D] and the state [B, 1, state_dim]. The state features are recomputed per Euler step (the reference
    hoists them out of the loop: the same values)."""

    def __init__(self, c: GR00THeadConfig, context_dim: int, action_dim: int, chunk: int, state_dim: int):
        super().__init__(c, context_dim, action_dim, chunk)
        self.state_encoder = HeadMLP(state_dim, c.hidden_size, c.input_embedding_dim)

    def velocity(
        self, actions: torch.Tensor, context: tuple[torch.Tensor, torch.Tensor], timesteps: torch.Tensor
    ) -> torch.Tensor:
        embodied, state = context
        tokens = torch.cat((self.state_encoder(state), self.tokens(actions, timesteps)), dim=1)
        return self.action_decoder(self.model(tokens, embodied, timesteps))[:, -actions.shape[1] :]


# ---- the policy ------------------------------------------------------------------------------------------------------------
# Re-implements VLA_JEPA.py @ ec90777 forward / predict_action: the VLM, the frozen V-JEPA 2 encoder, the world
# model and its L1 teacher-forcing loss all under one bf16 autocast (the reference nests a second, identical one
# inside its VLM wrapper); the flow head under autocast(float32).
class VLAJEPAPolicy(PreTrainedPolicy):
    config_class = VLAJEPAConfig
    config: VLAJEPAConfig
    _fsdp_modules = ("TextDecoderLayer", "VisionBlock")

    def __init__(self, config: VLAJEPAConfig):
        super().__init__(config)
        c = config
        self.backbone = Qwen3VLModel(c.backbone)
        self.encoder = VJEPA2Encoder(c.encoder)
        self.wm = WorldModel(c.wm)
        self.head = ActionHead(c.head, c.backbone.text.hidden_size, c.action_dim, c.chunk, c.state_dim)
        self.post_init()

    def frozen_modules(self) -> list[str]:
        # The reference freezes the encoder only through `no_grad` and leaves it in the optimizer, where DeepSpeed's
        # zero gradients let its wd 1e-8 decay it every step; replicating that is the T stage's call.
        return ["encoder"]

    def hidden(self, inputs: dict[str, Any]) -> torch.Tensor:
        """The VLM's `hidden_states[-1]` (before Qwen3's final norm, as the reference reads it) [B, L, H]."""
        return self.backbone(
            inputs["input_ids"], inputs["attention_mask"], inputs["pixel_values"], inputs["image_grid_thw"]
        )[-1]

    def gather(self, hidden: torch.Tensor, where: torch.Tensor) -> torch.Tensor:
        """The hidden states at `where` [B, L], row-major (the reference's `nonzero`), as [B, per-sample count, H]."""
        return hidden[where].view(hidden.shape[0], -1, hidden.shape[-1])

    def features(self, videos: torch.Tensor) -> torch.Tensor:
        """The cameras' clips [B, V, T, 3, crop, crop] (preprocessed) -> frame tokens [B, steps x per-step tokens,
        V x encoder width], the views concatenated on channels (`no_grad`: the encoder stays frozen)."""
        b, v = videos.shape[:2]
        steps = self.config.wm.steps
        with torch.no_grad():
            features = self.encoder(videos.flatten(0, 1))
            per_step, d = features.shape[1] // steps, features.shape[2]
            features = features.view(b, v, steps, per_step, d).permute(0, 2, 3, 1, 4).contiguous()
            return features.view(b, steps * per_step, v * d)

    def forward(self, **inputs: Any) -> PolicyOutput:
        c, ids = self.config, inputs["input_ids"]
        is_action = (ids >= c.action_token_start) & (ids < c.action_token_start + c.num_action_tokens)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            hidden = self.hidden(inputs)
            action_tokens = self.gather(hidden, is_action)
            embodied_tokens = self.gather(hidden, ids == c.embodied_token_id)
            features = self.features(inputs["videos"])
            per_step = features.shape[1] // c.wm.steps
            wm_loss = F.l1_loss(self.wm(features[:, : per_step * (c.wm.steps - 1)], action_tokens),
                                features[:, per_step:])  # fmt: skip
        with StarVLAPolicy.float32_autocast(hidden):
            actions = inputs["actions"].to(hidden.device, hidden.dtype)  # the reference's targets in the VLM's dtype
            state = inputs["state"].to(hidden.device, hidden.dtype)
            r = c.head.repeated_diffusion_steps
            action_loss = self.head.loss(
                (embodied_tokens.repeat(r, 1, 1), state.repeat(r, 1, 1)), actions.repeat(r, 1, 1)
            )
        loss = action_loss + 0.1 * wm_loss  # the 0.1 is hardcoded in the reference's forward
        return PolicyOutput(loss=loss, loss_dict={"flow": action_loss.detach(), "wm": wm_loss.detach()})

    def encode_observation(self, inputs: dict[str, Any], *, state: Any = None) -> dict[str, Any]:
        return inputs

    def sample_actions(self, obs_enc: dict[str, Any], *, state: Any = None, generator=None, trace=False, **kw: Any):
        """The normalized chunk [B, chunk, A]; the videos (and the world model) play no part at inference."""
        with torch.autocast("cuda", dtype=torch.bfloat16):
            hidden = self.hidden(obs_enc)
            embodied_tokens = self.gather(hidden, obs_enc["input_ids"] == self.config.embodied_token_id)
        state_tokens = obs_enc["state"].to(hidden.device, hidden.dtype)  # cast outside the autocast, as the reference
        with StarVLAPolicy.float32_autocast(hidden):
            return ActionOutput(actions=self.head.sample((embodied_tokens, state_tokens), generator))
