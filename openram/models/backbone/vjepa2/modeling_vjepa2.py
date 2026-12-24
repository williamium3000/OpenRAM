# Copied from transformers 4.57.0 (Apache-2.0): src/transformers/models/vjepa2/modeling_vjepa2.py (the encoder), the
# SDPA call of integrations/sdpa_attention.py. Trimmed to what VLA-JEPA runs (`get_vision_features`: full videos, no
# masks, dropout and drop-path 0, SDPA). Dropped: the pretraining predictor, masking, head masks, eager / flash
# attention, pooling / classification heads.
"""V-JEPA 2 video encoder (`VJEPA2Model.get_vision_features`).

`VJEPA2Encoder(config)(pixel_values_videos)`: [B, T, 3, H, W] (normalized frames) -> [B, T / tubelet * (H / patch) *
(W / patch), hidden] — tubelet Conv3d patches, `num_layers` pre-LN blocks with 3D RoPE, the final LayerNorm.

Arithmetic notes (as the reference): pixels are cast to the Conv3d weight dtype; fewer frames than a tubelet are
repeated to fill one; RoPE splits each head into thirds of `2 * (head_dim // 3 // 2)` dims for (frame, row, column),
any remainder unrotated, angles in the activation dtype with sin / cos **tiled** (not interleaved) over the pairs —
pair (x0, x1) mixes the frequencies of positions 0 and 1 (`rotate_queries_or_keys`, Meta's original arithmetic); SDPA
runs without a mask and the output is made contiguous before the projection.
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from torch import nn

from openram.models.backbone.vjepa2.configuration_vjepa2 import VJEPA2Config


# Copied from transformers 4.57.0 models/vjepa2/modeling_vjepa2.py rotate_queries_or_keys
def rotate_queries_or_keys(x: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
    _, _, _, D = x.size()
    omega = torch.arange(D // 2, dtype=x.dtype, device=x.device)
    omega /= D / 2.0
    omega = 1.0 / 10000**omega  # (D/2,)
    freq = pos.unsqueeze(-1) * omega  # (..., N, D/2), outer product
    emb_sin = freq.sin().squeeze(-1).repeat(1, 1, 1, 2)
    emb_cos = freq.cos().squeeze(-1).repeat(1, 1, 1, 2)
    y = x.unflatten(-1, (-1, 2))
    y1, y2 = y.unbind(dim=-1)
    y = torch.stack((-y2, y1), dim=-1).flatten(-2)
    return (x * emb_cos) + (y * emb_sin)


# Copied from transformers 4.57.0 models/vjepa2/modeling_vjepa2.py VJEPA2PatchEmbeddings3D + VJEPA2Embeddings
class PatchEmbeddings3D(nn.Module):
    def __init__(self, c: VJEPA2Config):
        super().__init__()
        self.tubelet_size = c.tubelet_size
        size = (c.tubelet_size, c.patch_size, c.patch_size)
        self.proj = nn.Conv3d(3, c.hidden_size, kernel_size=size, stride=size)

    def forward(self, pixel_values_videos: torch.Tensor) -> torch.Tensor:
        pixel_values_videos = pixel_values_videos.permute(0, 2, 1, 3, 4)  # [B, 3, T, H, W]
        if pixel_values_videos.shape[2] < self.tubelet_size:  # fewer frames than a tubelet: repeat to fill one
            pixel_values_videos = pixel_values_videos.repeat(1, 1, self.tubelet_size, 1, 1)
        pixel_values_videos = pixel_values_videos.to(dtype=self.proj.weight.dtype)
        return self.proj(pixel_values_videos).flatten(2).transpose(1, 2)


# Copied from transformers 4.57.0 models/vjepa2/modeling_vjepa2.py VJEPA2RopeAttention (sdpa, no masks)
class RopeAttention(nn.Module):
    def __init__(self, c: VJEPA2Config):
        super().__init__()
        self.num_heads = c.num_heads
        self.head_dim = c.hidden_size // c.num_heads
        self.query = nn.Linear(c.hidden_size, c.hidden_size)
        self.key = nn.Linear(c.hidden_size, c.hidden_size)
        self.value = nn.Linear(c.hidden_size, c.hidden_size)
        self.proj = nn.Linear(c.hidden_size, c.hidden_size)
        self.grid_size = c.crop_size // c.patch_size
        self.rope_dim = 2 * (self.head_dim // 3 // 2)  # per (frame, row, column) third; any remainder unrotated
        self.scaling = self.head_dim**-0.5

    def get_position_ids(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        ids = torch.arange(x.size(1), device=x.device)
        tokens_per_frame = self.grid_size * self.grid_size
        frame_ids = ids // tokens_per_frame
        height_ids = ids % tokens_per_frame // self.grid_size
        width_ids = ids % tokens_per_frame % self.grid_size
        return frame_ids, height_ids, width_ids

    def apply_rotary_embeddings(self, qk: torch.Tensor, pos_ids: tuple[torch.Tensor, ...]) -> torch.Tensor:
        thirds = [
            rotate_queries_or_keys(qk[..., s : s + self.rope_dim], pos=pos)
            for s, pos in zip(range(0, 3 * self.rope_dim, self.rope_dim), pos_ids, strict=True)
        ]
        if 3 * self.rope_dim < self.head_dim:
            thirds.append(qk[..., 3 * self.rope_dim :])
        return torch.cat(thirds, dim=-1)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        batch_size, seq_length, _ = hidden_states.shape
        shape = (batch_size, seq_length, self.num_heads, self.head_dim)
        query = self.query(hidden_states).view(shape).transpose(1, 2)
        key = self.key(hidden_states).view(shape).transpose(1, 2)
        value = self.value(hidden_states).view(shape).transpose(1, 2)
        pos_ids = self.get_position_ids(hidden_states)
        key = self.apply_rotary_embeddings(key, pos_ids)
        query = self.apply_rotary_embeddings(query, pos_ids)
        attention = F.scaled_dot_product_attention(query, key, value, scale=self.scaling)
        attention = attention.transpose(1, 2).contiguous().reshape(batch_size, seq_length, -1)
        return self.proj(attention)


# Copied from transformers 4.57.0 models/vjepa2/modeling_vjepa2.py VJEPA2MLP
class MLP(nn.Module):
    def __init__(self, c: VJEPA2Config):
        super().__init__()
        self.fc1 = nn.Linear(c.hidden_size, c.hidden_size * c.mlp_ratio)
        self.fc2 = nn.Linear(c.hidden_size * c.mlp_ratio, c.hidden_size)

    def forward(self, hidden_state: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(hidden_state)))


# Copied from transformers 4.57.0 models/vjepa2/modeling_vjepa2.py VJEPA2Layer (drop path 0)
class EncoderLayer(nn.Module):
    def __init__(self, c: VJEPA2Config):
        super().__init__()
        self.norm1 = nn.LayerNorm(c.hidden_size, eps=c.layer_norm_eps)
        self.attention = RopeAttention(c)
        self.norm2 = nn.LayerNorm(c.hidden_size, eps=c.layer_norm_eps)
        self.mlp = MLP(c)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states = self.attention(self.norm1(hidden_states)) + hidden_states
        return self.mlp(self.norm2(hidden_states)) + hidden_states


class VJEPA2Encoder(nn.Module):
    def __init__(self, config: VJEPA2Config):
        super().__init__()
        self.config = config
        self.embeddings = PatchEmbeddings3D(config)
        self.layers = nn.ModuleList(EncoderLayer(config) for _ in range(config.num_layers))
        self.layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)

    def forward(self, pixel_values_videos: torch.Tensor) -> torch.Tensor:
        hidden_states = self.embeddings(pixel_values_videos)
        for layer in self.layers:
            hidden_states = layer(hidden_states)
        return self.layernorm(hidden_states)


def load_vjepa2(checkpoint: Path, config: VJEPA2Config | None = None) -> VJEPA2Encoder:
    """The encoder from a `facebook/vjepa2-*` snapshot's model.safetensors (its pretraining predictor is dropped)."""
    state = load_file(checkpoint / "model.safetensors")
    encoder = VJEPA2Encoder(config or VJEPA2Config())
    weights = {
        k.removeprefix("encoder.").replace("layer.", "layers.", 1): v
        for k, v in state.items()
        if k.startswith("encoder.")
    }
    encoder.load_state_dict({k.replace(".patch_embeddings.", "."): v for k, v in weights.items()})
    return encoder
