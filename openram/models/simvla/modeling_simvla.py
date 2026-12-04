# The action transformer is copied from LUOyk1999/SimVLA @32700d0 (Apache-2.0): models/transformer_smolvlm.py (Mlp,
# Attention, TransformerBlock, timestep_embedding, SmolVLMActionTransformer in concat mode); the VLM encoding and
# flow matching from models/modeling_smolvlm_vla.py (forward_vlm_efficient, forward, generate_actions).
"""SimVLA (docs/models/simvla.md): SmolVLM-500M fuses the camera views and the instruction, a separate transformer
regresses the flow-matching velocity of the action chunk.

VLM: each view through the vision tower + connector (36 tokens at 384 px), the views' tokens then the instruction's
token embeddings (all attended, padding included) through the full text model -> its last hidden state (after the
final norm) [B, 36 * views + text, 960]. Action transformer: tokens = Linear([x_t, state, sin-cos(t)]) per action step,
then the projected VLM features, + a learned position embedding, `depth` pre-LN blocks, LayerNorm + Linear on the action
tokens -> the velocity. Flow matching with t = 1 noise: x_t = t * noise + (1 - t) * a, target noise - a, MSE.

Precision as the reference: float32 weights; training runs under bf16 autocast (`accelerate launch --mixed_precision
bf16`), the eval in plain float32. The state and the action targets are z-scored on the device inside the model (the
reference's action space), with float32 statistics from the config; the processor un-normalizes the output.
Training randomness (global RNG of the device, in this order): t (`Beta` on the device), noise (`randn_like`), the
action transformer's dropouts.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from openram.modeling_utils import PreTrainedPolicy, randn_tensor
from openram.models.backbone.smolvlm import SmolVLMModel
from openram.models.simvla.configuration_simvla import SimVLAConfig
from openram.outputs import ActionOutput, PolicyOutput


# Copied from SimVLA models/transformer_smolvlm.py Mlp (no norm, no conv)
class Mlp(nn.Module):
    def __init__(self, in_features: int, hidden_features: int, drop: float):
        super().__init__()
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = nn.GELU(approximate="tanh")
        self.drop1 = nn.Dropout(drop)
        self.fc2 = nn.Linear(hidden_features, in_features)
        self.drop2 = nn.Dropout(drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop2(self.fc2(self.drop1(self.act(self.fc1(x)))))


# Copied from SimVLA models/transformer_smolvlm.py Attention (fused SDPA path; no qk norm)
class Attention(nn.Module):
    def __init__(self, dim: int, num_heads: int, attn_drop: float):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.attn_drop = attn_drop
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(0.0)  # the reference's (a no-op)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        q, k, v = self.qkv(x).reshape(B, T, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4).unbind(0)
        x = F.scaled_dot_product_attention(q, k, v, dropout_p=self.attn_drop if self.training else 0.0)
        return self.proj_drop(self.proj(x.transpose(1, 2).reshape(B, T, C)))


# Copied from SimVLA models/transformer_smolvlm.py TransformerBlock
class TransformerBlock(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int, mlp_ratio: float, drop: float):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_size)
        self.norm2 = nn.LayerNorm(hidden_size)
        self.attn = Attention(hidden_size, num_heads, drop)
        self.mlp = Mlp(hidden_size, int(hidden_size * mlp_ratio), drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        return x + self.mlp(self.norm2(x))


# Copied from SimVLA models/transformer_smolvlm.py timestep_embedding
def timestep_embedding(t: torch.Tensor, dim: int, max_period: int = 100) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(-math.log(max_period) * torch.arange(start=0, end=half, dtype=t.dtype, device=t.device) / half)
    args = t[:, None] * freqs[None]
    embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2 == 1:
        embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
    return embedding


# Copied from SimVLA models/transformer_smolvlm.py SmolVLMActionTransformer (concat mode)
class ActionTransformer(nn.Module):
    def __init__(self, c: SimVLAConfig):
        super().__init__()
        self.dim_time = c.dim_time
        self.blocks = nn.ModuleList(
            [TransformerBlock(c.hidden_size, c.num_heads, c.mlp_ratio, c.dropout) for _ in range(c.depth)]
        )
        self.vlm_proj = nn.Linear(c.backbone.text.hidden_size, c.hidden_size)
        self.pos_emb = nn.Parameter(torch.zeros(1, c.max_len_seq, c.hidden_size))
        nn.init.normal_(self.pos_emb, std=0.02)
        self.norm = nn.LayerNorm(c.hidden_size)
        self.action_encoder = nn.Linear(c.action_dim + c.dim_time + c.state_dim, c.hidden_size)
        self.action_decoder = nn.Linear(c.hidden_size, c.action_dim)
        for m in self.modules():  # basic_init
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.constant_(m.bias, 0.0)

    def forward(self, vlm_features: torch.Tensor, x_t: torch.Tensor, proprio: torch.Tensor, t: torch.Tensor):
        B, num_actions = x_t.shape[:2]
        time_tokens = timestep_embedding(t, self.dim_time).unsqueeze(1).expand(B, num_actions, self.dim_time)
        proprio_tokens = proprio.unsqueeze(1).expand(B, num_actions, proprio.shape[-1])
        x = self.action_encoder(torch.cat([x_t, proprio_tokens, time_tokens], dim=-1))
        x = torch.cat([x, self.vlm_proj(vlm_features)], dim=1)
        x = x + self.pos_emb[:, : x.shape[1], :]
        for block in self.blocks:
            x = block(x)
        return self.action_decoder(self.norm(x[:, :num_actions]))


class SimVLAPolicy(PreTrainedPolicy):
    config_class = SimVLAConfig
    config: SimVLAConfig

    def __init__(self, config: SimVLAConfig):
        super().__init__(config)
        self.backbone = SmolVLMModel(config.backbone)
        self.head = ActionTransformer(config)
        self.post_init()

    def normalize(self, x: torch.Tensor, mean: tuple[float, ...], std: tuple[float, ...]) -> torch.Tensor:
        m, s = (torch.tensor(v, dtype=torch.float32, device=x.device) for v in (mean, std))
        return (x - m) / (s + 1e-6)

    def encode_vlm(self, pixel_values: torch.Tensor, input_ids: torch.Tensor) -> torch.Tensor:
        """`forward_vlm_efficient`: pixel_values [B, V, 3, H, W] (every view valid), input_ids [B, L] -> [B, T, 960]."""
        B = pixel_values.shape[0]
        image_features = self.backbone.embed_image(pixel_values.flatten(0, 1))  # [B * V, tokens, 960]
        image_features = image_features.reshape(B, -1, image_features.shape[-1])
        text_embeds = self.backbone.text_model.embed_tokens(input_ids)
        # their per-sample concatenation into a zero tensor of the pixels' dtype (bf16 image features under autocast)
        inputs_embeds = torch.cat([image_features, text_embeds], dim=1).to(pixel_values.dtype)
        return self.backbone.text_model(inputs_embeds)

    def forward(self, **inputs: Any) -> PolicyOutput:
        c = self.config
        with torch.autocast(inputs["pixel_values"].device.type, dtype=torch.bfloat16):
            vlm_features = self.encode_vlm(inputs["pixel_values"], inputs["input_ids"])
            B, device = inputs["input_ids"].shape[0], inputs["input_ids"].device
            beta = torch.distributions.Beta(torch.tensor(1.5, device=device), torch.tensor(1.0, device=device))
            t = beta.sample((B,)) * 0.999 + 0.001
            actions = self.normalize(inputs["actions"], c.action_mean, c.action_std)
            proprio = self.normalize(inputs["proprio"], c.state_mean, c.state_std)
            noise = torch.randn_like(actions)
            t_ = t.view(-1, 1, 1)
            x_t = t_ * noise + (1 - t_) * actions
            u_t = noise - actions
            v_t = self.head(vlm_features, x_t, proprio, t)
            loss = torch.mean(torch.square(v_t - u_t))
        return PolicyOutput(loss=loss, loss_dict={"velocity_loss": loss.detach()})

    def encode_observation(self, inputs: dict[str, Any], *, state: Any = None) -> dict[str, Any]:
        c = self.config
        vlm_features = self.encode_vlm(inputs["pixel_values"], inputs["input_ids"])
        return {"vlm_features": vlm_features, "proprio": self.normalize(inputs["proprio"], c.state_mean, c.state_std)}

    def sample_actions(self, obs_enc: dict[str, Any], *, state=None, generator=None, trace=False, **kw):
        """`generate_actions`: Euler from t = 1 in `num_inference_steps` steps (Python-float time, as the reference)
        -> normalized actions [B, num_actions, action_dim] float32."""
        c, proprio = self.config, obs_enc["proprio"]
        shape = (proprio.shape[0], c.num_actions, c.action_dim)
        x_t = randn_tensor(shape, generator=generator, device=proprio.device)
        dt = -1.0 / c.num_inference_steps
        t = 1.0
        while t > -dt / 2:
            t_tensor = torch.full((shape[0],), t, device=proprio.device, dtype=proprio.dtype)
            x_t = x_t + dt * self.head(obs_enc["vlm_features"], x_t, proprio, t_tensor)
            t = t + dt
        return ActionOutput(actions=x_t)
