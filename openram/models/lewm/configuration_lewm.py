"""LeWorldModel config (docs/models/lewm.md). Defaults are the released checkpoints (HF `quentinll/lewm-*`: ViT-Tiny
encoder, 6-layer AdaLN predictor, 192-d embeddings) and the reference's training / planning settings; the action
statistics come from the dataset (`openram.data.lewm`), as the reference computes them at every run."""

from __future__ import annotations

import dataclasses
from typing import ClassVar

from openram.configuration_utils import PolicyConfig
from openram.data.requirements import DataRequirements


@dataclasses.dataclass(frozen=True, kw_only=True)
class EncoderConfig:
    """HF `ViTModel` as stable-pretraining's `vit_hf("tiny", patch_size=14)` builds it; the embedding is the CLS token
    of the last layer (after the final LayerNorm)."""

    image_size: int = 224
    patch_size: int = 14
    hidden_size: int = 192
    num_layers: int = 12
    num_heads: int = 3
    intermediate_size: int = 768
    layer_norm_eps: float = 1e-12


@dataclasses.dataclass(frozen=True, kw_only=True)
class PredictorConfig:
    """Causal transformer over the last `history_size` embeddings (as many learned positions), conditioned on the action
    embeddings by AdaLN-zero."""

    depth: int = 6
    heads: int = 16
    dim_head: int = 64
    mlp_dim: int = 2048
    dropout: float = 0.1  # attention probabilities and MLP (training only)


@dataclasses.dataclass(kw_only=True, frozen=True)
class LeWMConfig(PolicyConfig):
    model_type: ClassVar[str] = "lewm"

    encoder: EncoderConfig = dataclasses.field(default_factory=EncoderConfig)
    predictor: PredictorConfig = dataclasses.field(default_factory=PredictorConfig)
    embed_dim: int = 192  # projector output = predictor width
    projector_hidden: int = 2048  # projector / pred_proj MLPs (Linear, BatchNorm1d, GELU, Linear)

    # actions: `frameskip` consecutive env actions of `action_dim` form one action block, the step of the model
    action_dim: int = 2
    frameskip: int = 5
    action_smoothed_dim: int = 10  # action encoder: Conv1d(k=1) to this width, then an MLP of `action_mlp_scale` x
    action_mlp_scale: int = 4

    # training: windows of history_size + num_preds frames; the predictor sees the first `history_size` embeddings
    # and their actions and predicts the embeddings `num_preds` frames later; loss = MSE + sigreg_weight * SIGReg
    history_size: int = 3
    num_preds: int = 1
    sigreg_weight: float = 0.09
    sigreg_knots: int = 17
    sigreg_num_proj: int = 1024

    # images: float in [0, 1], ImageNet-normalized, resized (shorter side) to encoder.image_size
    image_mean: tuple[float, ...] = (0.485, 0.456, 0.406)
    image_std: tuple[float, ...] = (0.229, 0.224, 0.225)

    # action normalization, per env-action dim. Training: the reference's z-score (float32 mean / unbiased std of the
    # dataset's non-NaN actions). Planning: sklearn's StandardScaler fitted on the same actions (float64 mean /
    # population std) maps the planned actions back to env actions. Both are the reference's.
    action_mean: tuple[float, ...]
    action_std: tuple[float, ...]
    plan_action_mean: tuple[float, ...]
    plan_action_scale: tuple[float, ...]

    # planning (MPC to a goal image): CEM over `horizon` action blocks, `num_samples` candidates per iteration,
    # `cem_steps` iterations, mean / std refitted to the `topk` cheapest; cost = squared distance of the last predicted
    # embedding to the goal embedding. The whole plan is returned (the eval executes it, then replans).
    horizon: int = 5
    num_samples: int = 300
    cem_steps: int = 30
    topk: int = 30
    var_scale: float = 1.0

    def validate(self) -> None:
        if self.embed_dim != self.encoder.hidden_size:  # le-wm then adds input / output projections (not ported)
            raise ValueError(
                f"embed_dim ({self.embed_dim}) must equal encoder.hidden_size ({self.encoder.hidden_size})"
            )
        for name in ("action_mean", "action_std", "plan_action_mean", "plan_action_scale"):
            if len(getattr(self, name)) != self.action_dim:
                raise ValueError(f"{name} must have action_dim={self.action_dim} entries")

    @property
    def num_frames(self) -> int:
        """Frames per training window."""
        return self.history_size + self.num_preds

    @property
    def block_dim(self) -> int:
        return self.frameskip * self.action_dim

    def data_requirements(self) -> DataRequirements:
        return DataRequirements(
            fps=None,
            obs_offsets=(0,),
            future_offsets=tuple(self.frameskip * k for k in range(1, self.num_frames)),
            action_horizon=self.num_frames * self.frameskip,
            camera_roles=("pixels",),
        )
