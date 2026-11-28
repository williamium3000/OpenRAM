# Copied from diffusers 0.30.0 (Apache-2.0): src/diffusers/models/autoencoders/{vae.py (Encoder,
# DiagonalGaussianDistribution), autoencoder_kl.py (encode)}, resnet.py (ResnetBlock2D), downsampling.py (Downsample2D),
# unets/unet_2d_blocks.py (DownEncoderBlock2D, UNetMidBlock2D), attention_processor.py (Attention + AttnProcessor2_0).
# Trimmed to what the FLUX.1 AE encoder runs (no time embedding, no quant conv, one attention head, no tiling /
# slicing / checkpointing); the decoder is left out (no consumer). Ops in the original order (ReconVLA's numerics).
"""FLUX.1 AE encoder (diffusers `AutoencoderKL` layout): image [B, 3, H, W] in [-1, 1] -> posterior mean / std
[B, z, H / 8, W / 8]. Weights: a diffusers `AutoencoderKL` checkpoint of the FLUX.1 AE (`encoder.*` keys as-is), e.g.
ModelScope `zzyzzzz699/recon_pretrained_vae` (= FLUX.1-dev's AE; licenses: THIRD_PARTY_NOTICES.md)."""

from __future__ import annotations

import dataclasses

import torch
import torch.nn.functional as F
from torch import nn


@dataclasses.dataclass(frozen=True, kw_only=True)
class AutoEncoderConfig:
    """Defaults are the FLUX.1 AE (`vae/config.json`)."""

    block_out_channels: tuple[int, ...] = (128, 256, 512, 512)
    layers_per_block: int = 2
    latent_channels: int = 16
    norm_num_groups: int = 32
    scaling_factor: float = 0.3611
    shift_factor: float = 0.1159


class ResnetBlock2D(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, groups: int):
        super().__init__()
        self.norm1 = nn.GroupNorm(groups, in_channels, eps=1e-6, affine=True)
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=1)
        self.norm2 = nn.GroupNorm(groups, out_channels, eps=1e-6, affine=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1)
        self.conv_shortcut = nn.Conv2d(in_channels, out_channels, 1) if in_channels != out_channels else None

    def forward(self, input_tensor: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(input_tensor)))
        h = self.conv2(F.silu(self.norm2(h)))  # dropout p=0
        if self.conv_shortcut is not None:
            input_tensor = self.conv_shortcut(input_tensor)
        return input_tensor + h  # output_scale_factor 1


class Downsample2D(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, kernel_size=3, stride=2, padding=0)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.conv(F.pad(h, (0, 1, 0, 1), mode="constant", value=0))


class DownEncoderBlock2D(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, num_layers: int, groups: int, downsample: bool):
        super().__init__()
        self.resnets = nn.ModuleList(
            ResnetBlock2D(in_channels if i == 0 else out_channels, out_channels, groups) for i in range(num_layers)
        )
        self.downsamplers = nn.ModuleList([Downsample2D(out_channels)]) if downsample else None

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        for resnet in self.resnets:
            h = resnet(h)
        for downsampler in self.downsamplers or []:
            h = downsampler(h)
        return h


class Attention(nn.Module):
    """Single-head spatial self-attention with group norm, residual (`_from_deprecated_attn_block` layout)."""

    def __init__(self, channels: int, groups: int):
        super().__init__()
        self.group_norm = nn.GroupNorm(groups, channels, eps=1e-6, affine=True)
        self.to_q = nn.Linear(channels, channels)
        self.to_k = nn.Linear(channels, channels)
        self.to_v = nn.Linear(channels, channels)
        self.to_out = nn.ModuleList([nn.Linear(channels, channels)])  # its [1] is a Dropout(0)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        residual = hidden_states
        b, c, height, width = hidden_states.shape
        hidden_states = hidden_states.view(b, c, height * width).transpose(1, 2)
        hidden_states = self.group_norm(hidden_states.transpose(1, 2)).transpose(1, 2)
        q, k, v = (proj(hidden_states).view(b, -1, 1, c).transpose(1, 2) for proj in (self.to_q, self.to_k, self.to_v))
        hidden_states = F.scaled_dot_product_attention(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False)
        hidden_states = self.to_out[0](hidden_states.transpose(1, 2).reshape(b, -1, c))
        hidden_states = hidden_states.transpose(-1, -2).reshape(b, c, height, width)
        return hidden_states + residual  # rescale_output_factor 1


class UNetMidBlock2D(nn.Module):
    def __init__(self, channels: int, groups: int):
        super().__init__()
        self.resnets = nn.ModuleList([ResnetBlock2D(channels, channels, groups) for _ in range(2)])
        self.attentions = nn.ModuleList([Attention(channels, groups)])

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.resnets[1](self.attentions[0](self.resnets[0](h)))


class Encoder(nn.Module):
    def __init__(self, config: AutoEncoderConfig):
        super().__init__()
        ch, g = config.block_out_channels, config.norm_num_groups
        self.conv_in = nn.Conv2d(3, ch[0], kernel_size=3, stride=1, padding=1)
        self.down_blocks = nn.ModuleList(
            DownEncoderBlock2D(ch[max(i - 1, 0)], ch[i], config.layers_per_block, g, downsample=i < len(ch) - 1)
            for i in range(len(ch))
        )
        self.mid_block = UNetMidBlock2D(ch[-1], g)
        self.conv_norm_out = nn.GroupNorm(g, ch[-1], eps=1e-6)
        self.conv_out = nn.Conv2d(ch[-1], 2 * config.latent_channels, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv_in(x)
        for block in self.down_blocks:
            h = block(h)
        h = self.mid_block(h)
        return self.conv_out(F.silu(self.conv_norm_out(h)))


class AutoEncoder(nn.Module):
    """The encoder half of the FLUX.1 AE. `encode` returns the posterior (mean, std) as `DiagonalGaussianDistribution`
    computes them (log-variance clamped to [-30, 20])."""

    def __init__(self, config: AutoEncoderConfig):
        super().__init__()
        self.encoder = Encoder(config)

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mean, logvar = torch.chunk(self.encoder(x), 2, dim=1)
        return mean, torch.exp(0.5 * torch.clamp(logvar, -30.0, 20.0))
