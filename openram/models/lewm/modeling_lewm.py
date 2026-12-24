"""LeWorldModel (docs/models/lewm.md): a JEPA world model from pixels, trained with a next-embedding MSE + SIGReg, used
as a planner: CEM over action sequences, cost = distance of the predicted last embedding to the goal image's.

The ViT encoder is transformers 5.3.0's `ViTModel` (Apache-2.0) and the predictor / action encoder / MLPs / SIGReg /
rollout are le-wm's `module.py` / `jepa.py` (MIT) and stable-worldmodel 0.0.6's `CEMSolver` (MIT), copied with the
reference's operation order (which the per-bit parity needs: autograd sums multi-use tensors in creation order) and
trimmed to the path the released checkpoints run. Parameter names are the reference's `JEPA` state dict, so its
`weights.pt` loads as is.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from openram.modeling_utils import PreTrainedPolicy
from openram.models.lewm.configuration_lewm import EncoderConfig, LeWMConfig, PredictorConfig
from openram.outputs import ActionOutput, PolicyOutput


# ---- encoder ---------------------------------------------------------------------------------------------------------
# Copied from transformers 5.3.0 models/vit/modeling_vit.py (ViTEmbeddings, ViTPatchEmbeddings, ViTSelfAttention with
# the SDPA interface, ViTAttention, ViTLayer, ViTModel), trimmed: no mask token, no position interpolation (the input
# size is the trained one, where `interpolate_pos_encoding` returns the table as is), no p=0 dropouts (identities),
# no pooler.
class ViTPatchEmbeddings(nn.Module):
    def __init__(self, c: EncoderConfig):
        super().__init__()
        self.projection = nn.Conv2d(3, c.hidden_size, kernel_size=c.patch_size, stride=c.patch_size)

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        return self.projection(pixel_values).flatten(2).transpose(1, 2)


class ViTEmbeddings(nn.Module):
    def __init__(self, c: EncoderConfig):
        super().__init__()
        self.cls_token = nn.Parameter(torch.randn(1, 1, c.hidden_size))
        self.patch_embeddings = ViTPatchEmbeddings(c)
        num_patches = (c.image_size // c.patch_size) ** 2
        self.position_embeddings = nn.Parameter(torch.randn(1, num_patches + 1, c.hidden_size))

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        embeddings = self.patch_embeddings(pixel_values)
        cls_tokens = self.cls_token.expand(pixel_values.shape[0], -1, -1)
        embeddings = torch.cat((cls_tokens, embeddings), dim=1)
        return embeddings + self.position_embeddings


class ViTSelfAttention(nn.Module):
    def __init__(self, c: EncoderConfig):
        super().__init__()
        self.num_heads, self.head_size = c.num_heads, c.hidden_size // c.num_heads
        self.query = nn.Linear(c.hidden_size, c.hidden_size)
        self.key = nn.Linear(c.hidden_size, c.hidden_size)
        self.value = nn.Linear(c.hidden_size, c.hidden_size)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        new_shape = hidden_states.shape[0], -1, self.num_heads, self.head_size
        key = self.key(hidden_states).view(*new_shape).transpose(1, 2)
        value = self.value(hidden_states).view(*new_shape).transpose(1, 2)
        query = self.query(hidden_states).view(*new_shape).transpose(1, 2)
        out = F.scaled_dot_product_attention(query, key, value, dropout_p=0.0, scale=self.head_size**-0.5)
        out = out.transpose(1, 2).contiguous()
        return out.reshape(*out.shape[:-2], self.num_heads * self.head_size)


class ViTSelfOutput(nn.Module):
    def __init__(self, c: EncoderConfig):
        super().__init__()
        self.dense = nn.Linear(c.hidden_size, c.hidden_size)


class ViTAttention(nn.Module):
    def __init__(self, c: EncoderConfig):
        super().__init__()
        self.attention = ViTSelfAttention(c)
        self.output = ViTSelfOutput(c)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.output.dense(self.attention(hidden_states))


class ViTIntermediate(nn.Module):
    def __init__(self, c: EncoderConfig):
        super().__init__()
        self.dense = nn.Linear(c.hidden_size, c.intermediate_size)


class ViTOutput(nn.Module):
    def __init__(self, c: EncoderConfig):
        super().__init__()
        self.dense = nn.Linear(c.intermediate_size, c.hidden_size)


class ViTLayer(nn.Module):
    def __init__(self, c: EncoderConfig):
        super().__init__()
        self.attention = ViTAttention(c)
        self.intermediate = ViTIntermediate(c)
        self.output = ViTOutput(c)
        self.layernorm_before = nn.LayerNorm(c.hidden_size, eps=c.layer_norm_eps)
        self.layernorm_after = nn.LayerNorm(c.hidden_size, eps=c.layer_norm_eps)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        attention_output = self.attention(self.layernorm_before(hidden_states))
        hidden_states = attention_output + hidden_states
        layer_output = F.gelu(self.intermediate.dense(self.layernorm_after(hidden_states)))
        return self.output.dense(layer_output) + hidden_states


class ViTEncoder(nn.Module):
    def __init__(self, c: EncoderConfig):
        super().__init__()
        self.layer = nn.ModuleList([ViTLayer(c) for _ in range(c.num_layers)])


class ViTModel(nn.Module):
    """[N, 3, H, W] float pixels -> [N, 1 + patches, hidden] last hidden state (after the final LayerNorm)."""

    def __init__(self, c: EncoderConfig):
        super().__init__()
        self.embeddings = ViTEmbeddings(c)
        self.encoder = ViTEncoder(c)
        self.layernorm = nn.LayerNorm(c.hidden_size, eps=c.layer_norm_eps)

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        hidden_states = self.embeddings(pixel_values)
        for layer in self.encoder.layer:
            hidden_states = layer(hidden_states)
        return self.layernorm(hidden_states)


# ---- predictor, action encoder, projectors, SIGReg -------------------------------------------------------------------
# Copied from le-wm @bf04d3e8 module.py (MIT): Attention, FeedForward, ConditionalBlock, Transformer (its input / cond /
# output projections are identities at the released sizes and omitted), ARPredictor (emb_dropout 0 omitted), Embedder,
# MLP, SIGReg.
class FeedForward(nn.Module):
    def __init__(self, dim: int, hidden_dim: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class Attention(nn.Module):
    """Pre-LayerNorm causal self-attention."""

    def __init__(self, dim: int, heads: int, dim_head: int, dropout: float):  # dropout: probabilities and output
        super().__init__()
        self.heads, self.dropout = heads, dropout
        self.norm = nn.LayerNorm(dim)
        self.to_qkv = nn.Linear(dim, dim_head * heads * 3, bias=False)
        self.to_out = nn.Sequential(nn.Linear(dim_head * heads, dim), nn.Dropout(dropout))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.norm(x)
        drop = self.dropout if self.training else 0.0
        b, t, _ = x.shape
        q, k, v = (y.reshape(b, t, self.heads, -1).permute(0, 2, 1, 3) for y in self.to_qkv(x).chunk(3, dim=-1))
        out = F.scaled_dot_product_attention(q, k, v, dropout_p=drop, is_causal=True)
        return self.to_out(out.permute(0, 2, 1, 3).reshape(b, t, -1))


class ConditionalBlock(nn.Module):
    """Transformer block with AdaLN-zero conditioning (note: the attention / MLP keep their own pre-LayerNorm, so the
    modulated norm is normalized again)."""

    def __init__(self, dim: int, heads: int, dim_head: int, mlp_dim: int, dropout: float):
        super().__init__()
        self.attn = Attention(dim, heads, dim_head, dropout)
        self.mlp = FeedForward(dim, mlp_dim, dropout)
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        modulation = nn.Linear(dim, 6 * dim, bias=True)
        nn.init.constant_(modulation.weight, 0)
        nn.init.constant_(modulation.bias, 0)
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), modulation)

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(c).chunk(6, dim=-1)
        x = x + gate_msa * self.attn(self.norm1(x) * (1 + scale_msa) + shift_msa)
        x = x + gate_mlp * self.mlp(self.norm2(x) * (1 + scale_mlp) + shift_mlp)
        return x


class Transformer(nn.Module):
    def __init__(self, dim: int, c: PredictorConfig):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.layers = nn.ModuleList(
            [ConditionalBlock(dim, c.heads, c.dim_head, c.mlp_dim, c.dropout) for _ in range(c.depth)]
        )

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        for block in self.layers:
            x = block(x, c)
        return self.norm(x)


class ARPredictor(nn.Module):
    """Embeddings [B, T, D] + action embeddings [B, T, D] -> the next embedding at every position [B, T, D]."""

    def __init__(self, dim: int, num_frames: int, c: PredictorConfig):
        super().__init__()
        self.pos_embedding = nn.Parameter(torch.randn(1, num_frames, dim))
        self.transformer = Transformer(dim, c)

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        x = x + self.pos_embedding[:, : x.size(1)]
        return self.transformer(x, c)


class Embedder(nn.Module):
    """Action blocks [B, T, frameskip * action_dim] -> [B, T, D]."""

    def __init__(self, input_dim: int, smoothed_dim: int, emb_dim: int, mlp_scale: int):
        super().__init__()
        self.patch_embed = nn.Conv1d(input_dim, smoothed_dim, kernel_size=1, stride=1)
        self.embed = nn.Sequential(
            nn.Linear(smoothed_dim, mlp_scale * emb_dim), nn.SiLU(), nn.Linear(mlp_scale * emb_dim, emb_dim)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.patch_embed(x.float().permute(0, 2, 1)).permute(0, 2, 1)
        return self.embed(x)


class MLP(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim), nn.BatchNorm1d(hidden_dim), nn.GELU(), nn.Linear(hidden_dim, output_dim)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class SIGReg(nn.Module):
    """Sketched isotropic Gaussian regularizer: the Epps-Pulley statistic of `num_proj` random 1-d projections (drawn
    from the global RNG at every call) of the embeddings [T, B, D], averaged over projections and time."""

    t: torch.Tensor
    phi: torch.Tensor
    weights: torch.Tensor

    def __init__(self, knots: int, num_proj: int):
        super().__init__()
        self.num_proj = num_proj
        t = torch.linspace(0, 3, knots, dtype=torch.float32)
        dt = 3 / (knots - 1)
        weights = torch.full((knots,), 2 * dt, dtype=torch.float32)
        weights[[0, -1]] = dt
        window = torch.exp(-t.square() / 2.0)
        self.register_buffer("t", t, persistent=False)
        self.register_buffer("phi", window, persistent=False)
        self.register_buffer("weights", weights * window, persistent=False)

    def forward(self, proj: torch.Tensor) -> torch.Tensor:
        A = torch.randn(proj.size(-1), self.num_proj, device=proj.device)
        A = A.div_(A.norm(p=2, dim=0))
        x_t = (proj @ A).unsqueeze(-1) * self.t
        err = (x_t.cos().mean(-3) - self.phi).square() + x_t.sin().mean(-3).square()
        statistic = (err @ self.weights) * proj.size(-2)
        return statistic.mean()


# ---- policy ----------------------------------------------------------------------------------------------------------
class LeWMPolicy(PreTrainedPolicy):
    """Training: `forward(pixels [B, T, 3, H, W], action [B, T, frameskip * action_dim])` (normalized blocks).
    Planning: `predict_action({"pixels": [B, 1, 3, H, W], "goal": [B, 1, 3, H, W]}, generator=...)` -> the CEM plan,
    [B, horizon * frameskip, action_dim] normalized env actions. Each env is planned on its own (batch 1, in order,
    all noise from `generator` on its device), as the reference's solver with `batch_size=1`."""

    config_class = LeWMConfig
    config: LeWMConfig

    def __init__(self, config: LeWMConfig):
        super().__init__(config)
        c = config
        self.encoder = ViTModel(c.encoder)
        self.predictor = ARPredictor(c.embed_dim, c.history_size, c.predictor)
        self.action_encoder = Embedder(c.block_dim, c.action_smoothed_dim, c.embed_dim, c.action_mlp_scale)
        self.projector = MLP(c.encoder.hidden_size, c.projector_hidden, c.embed_dim)
        self.pred_proj = MLP(c.embed_dim, c.projector_hidden, c.embed_dim)
        self.sigreg = SIGReg(c.sigreg_knots, c.sigreg_num_proj)
        self._init_encoder()
        self.post_init()

    @torch.no_grad()
    def _init_encoder(self) -> None:
        """transformers' ViT init (`ViTPreTrainedModel._init_weights`); the rest keeps PyTorch's / le-wm's init."""
        for m in self.encoder.modules():
            if isinstance(m, nn.Linear | nn.Conv2d):
                nn.init.trunc_normal_(m.weight, std=0.02)
                nn.init.zeros_(m.bias)  # pyright: ignore[reportArgumentType]  (all have one)
        nn.init.trunc_normal_(self.encoder.embeddings.position_embeddings, std=0.02)
        nn.init.trunc_normal_(self.encoder.embeddings.cls_token, std=0.02)

    # Copied from le-wm @bf04d3e8 jepa.py (JEPA.encode / JEPA.predict)
    def encode(self, pixels: torch.Tensor) -> torch.Tensor:
        """[B, T, 3, H, W] -> [B, T, D]: the projected CLS token of each frame."""
        b = pixels.size(0)
        x = pixels.float().reshape(-1, *pixels.shape[2:])
        emb = self.projector(self.encoder(x)[:, 0])
        return emb.reshape(b, -1, emb.size(-1))

    def predict(self, emb: torch.Tensor, act_emb: torch.Tensor) -> torch.Tensor:
        preds = self.predictor(emb, act_emb)
        return self.pred_proj(preds.reshape(-1, preds.size(-1))).reshape(emb.size(0), -1, preds.size(-1))

    # Copied from le-wm @bf04d3e8 train.py (lejepa_forward)
    def forward(self, pixels: torch.Tensor, action: torch.Tensor) -> PolicyOutput:
        c = self.config
        emb = self.encode(pixels)  # [B, T, D]
        act_emb = self.action_encoder(action)
        ctx_emb, ctx_act = emb[:, : c.history_size], act_emb[:, : c.history_size]
        tgt_emb = emb[:, c.num_preds :]
        pred_emb = self.predict(ctx_emb, ctx_act)
        pred_loss = (pred_emb - tgt_emb).pow(2).mean()
        sigreg_loss = self.sigreg(emb.transpose(0, 1))
        loss = pred_loss + c.sigreg_weight * sigreg_loss
        return PolicyOutput(
            loss=loss, loss_dict={"pred_loss": pred_loss.detach(), "sigreg_loss": sigreg_loss.detach()}
        )

    # ---- planning ----------------------------------------------------------------------------------------------------
    def encode_observation(self, inputs: dict[str, Any], *, state: Any = None) -> dict[str, torch.Tensor]:
        """Embeddings of the current frame and of the goal, [B, 1, D], each image encoded alone (batch 1)."""
        device = self.predictor.pos_embedding.device
        out: dict[str, Any] = {"emb": [], "goal_emb": []}
        for b in range(inputs["pixels"].size(0)):
            out["goal_emb"].append(self.encode(inputs["goal"][b : b + 1].to(device)))
            out["emb"].append(self.encode(inputs["pixels"][b : b + 1].to(device)))
        return {k: torch.cat(v) for k, v in out.items()}

    # Copied from le-wm @bf04d3e8 jepa.py (JEPA.rollout, history_size = the config's)
    def rollout(self, emb: torch.Tensor, candidates: torch.Tensor) -> torch.Tensor:
        """emb [B, H, D] (H observed frames), candidates [B, S, T, A] -> predicted embeddings [B, S, T + 1, D]."""
        hs = self.config.history_size
        n_obs = emb.size(1)
        b, s, t = candidates.shape[:3]
        act_0, act_future = torch.split(candidates, [n_obs, t - n_obs], dim=2)
        emb = emb.unsqueeze(1).expand(b, s, -1, -1).reshape(b * s, *emb.shape[1:]).clone()
        act = act_0.reshape(b * s, *act_0.shape[2:])
        act_future = act_future.reshape(b * s, *act_future.shape[2:])
        for i in range(t - n_obs):
            act_emb = self.action_encoder(act)
            pred_emb = self.predict(emb[:, -hs:], act_emb[:, -hs:])[:, -1:]
            emb = torch.cat([emb, pred_emb], dim=1)
            act = torch.cat([act, act_future[:, i : i + 1, :]], dim=1)
        act_emb = self.action_encoder(act)
        pred_emb = self.predict(emb[:, -hs:], act_emb[:, -hs:])[:, -1:]
        emb = torch.cat([emb, pred_emb], dim=1)
        return emb.reshape(b, s, *emb.shape[1:])

    # Copied from le-wm @bf04d3e8 jepa.py (JEPA.criterion)
    def cost(self, emb: torch.Tensor, goal_emb: torch.Tensor, candidates: torch.Tensor) -> torch.Tensor:
        """Squared distance of the last predicted embedding to the goal embedding, [B, S]."""
        pred_emb = self.rollout(emb, candidates)
        goal_emb = goal_emb[..., -1:, :].unsqueeze(1).expand_as(pred_emb)
        return F.mse_loss(pred_emb[..., -1:, :], goal_emb[..., -1:, :], reduction="none").sum(
            dim=tuple(range(2, pred_emb.ndim))
        )

    # Copied from stable-worldmodel 0.0.6 solver/cem.py (CEMSolver.solve, batch_size 1, no warm start)
    def sample_actions(
        self,
        obs_enc: dict[str, torch.Tensor],
        *,
        state: Any = None,
        generator: torch.Generator | None = None,
        trace: bool = False,
        **kw: Any,
    ) -> ActionOutput:
        c = self.config
        device = obs_enc["emb"].device
        noise_device = generator.device if generator is not None else device
        plans = []
        for b in range(obs_enc["emb"].size(0)):
            mean = torch.zeros(1, c.horizon, c.block_dim, device=device)
            var = (c.var_scale * torch.ones(1, c.horizon, c.block_dim)).to(device)
            for _ in range(c.cem_steps):
                noise = torch.randn(1, c.num_samples, c.horizon, c.block_dim, generator=generator, device=noise_device)
                candidates = noise.to(device) * var.unsqueeze(1) + mean.unsqueeze(1)
                candidates[:, 0] = mean
                costs = self.cost(obs_enc["emb"][b : b + 1], obs_enc["goal_emb"][b : b + 1], candidates)
                _, topk_inds = torch.topk(costs, k=c.topk, dim=1, largest=False)
                batch_indices = torch.arange(1, device=device).unsqueeze(1).expand(-1, c.topk)
                topk_candidates = candidates[batch_indices, topk_inds]
                mean = topk_candidates.mean(dim=1)
                var = topk_candidates.std(dim=1)
            plans.append(mean)
        actions = torch.cat(plans).reshape(len(plans), c.horizon * c.frameskip, c.action_dim)
        return ActionOutput(actions=actions)
