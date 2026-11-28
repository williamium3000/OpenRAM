"""StarVLA (docs/models/starvla.md): a VLM backbone, a feature reader and an action head chosen by the config.

Implemented: the Qwen3-VL backbone (`models/backbone/qwen3_vl`) with QwenOFT's reader and head: the last hidden state
(before the final norm, = the reference's `hidden_states[-1]`) at the last `chunk` action-token positions, each mapped
by the MLP-ResNet to one action step. The head runs in float32 (the reference's `autocast(float32)` region: weights and
inputs upcast, LayerNorm included). Training: L1 loss against the normalized targets. Inference: one forward, the
normalized chunk [B, chunk, action_dim] (float32); the processor maps it to LIBERO env actions.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from openram.modeling_utils import PreTrainedPolicy
from openram.models.backbone.qwen3_vl import Qwen3VLModel
from openram.models.starvla.configuration_starvla import StarVLAConfig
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


class StarVLAPolicy(PreTrainedPolicy):
    config_class = StarVLAConfig
    config: StarVLAConfig
    # no `_keep_in_fp32_modules`: DeepSpeed's bf16 cast rounds the RoPE `inv_freq` buffers in training too
    # (scripts/parity/starvla_train.py), as the eval server's `.to(torch.bfloat16)` does
    _fsdp_modules = ("TextDecoderLayer", "VisionBlock")

    def __init__(self, config: StarVLAConfig):
        super().__init__(config)
        self.backbone = Qwen3VLModel(config.backbone)
        width = config.backbone.text.hidden_size
        self.head = OFTHead(width, width * config.oft.hidden_mult, config.action_dim, config.oft.num_blocks)
        self.post_init()

    def action_queries(self, inputs: dict[str, Any]) -> torch.Tensor:
        """[B, chunk, hidden]: the last hidden state at the last `chunk` positions of `inputs["action_token_id"]` [B]."""
        hidden = self.backbone(
            inputs["input_ids"], inputs["attention_mask"], inputs["pixel_values"], inputs["image_grid_thw"]
        )[-1]
        mask = inputs["input_ids"] == inputs["action_token_id"][:, None]
        if (mask.sum(1) < self.config.chunk).any():
            raise ValueError(f"fewer than {self.config.chunk} action tokens in a prompt")
        idx = torch.arange(mask.shape[1], device=mask.device).expand_as(mask)
        pos = torch.where(mask, idx, -1).topk(self.config.chunk, dim=-1).values.sort(dim=-1).values
        return hidden.gather(1, pos[..., None].expand(-1, -1, hidden.shape[-1]))

    def forward(self, **inputs: Any) -> PolicyOutput:
        pred = self.head(self.action_queries(inputs))
        loss = F.l1_loss(pred, inputs["actions"].to(pred.device, pred.dtype))
        return PolicyOutput(loss=loss, loss_dict={"l1": loss.detach()})

    def encode_observation(self, inputs: dict[str, Any], *, state: Any = None) -> dict[str, Any]:
        return inputs

    def sample_actions(self, obs_enc: dict[str, Any], *, state: Any = None, generator=None, trace=False, **kw: Any):
        return ActionOutput(actions=self.head(self.action_queries(obs_enc)))
