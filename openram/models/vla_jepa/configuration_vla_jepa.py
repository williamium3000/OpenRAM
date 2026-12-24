"""VLA-JEPA config (docs/models/vla_jepa.md). Defaults are the released `ginwind/VLA-JEPA` LIBERO run
(`scripts/configs/vlajepa_libero_ft.yaml` @ ec90777): Qwen3-VL-2B-Instruct VLM + a latent world model over frozen
V-JEPA 2 ViT-L features + GR00T's flow-matching action head (StarVLA's copy, with the state token)."""

from __future__ import annotations

import dataclasses
from typing import ClassVar

from openram.configuration_utils import PolicyConfig
from openram.data.requirements import DataRequirements
from openram.models.backbone.qwen3_vl import Qwen3VLConfig, Qwen3VLTextConfig, Qwen3VLVisionConfig
from openram.models.backbone.vjepa2 import VJEPA2Config
from openram.models.starvla.configuration_starvla import (
    LIBERO_ACTION_MASK,
    LIBERO_ACTION_MAX,
    LIBERO_ACTION_MIN,
    GR00THeadConfig,
)

COT_PROMPT = (
    "Your task is {instruction}. Infer the temporal dynamics from frames {actions} and produce the "
    "corresponding policy actions {e_actions}."
)


def qwen3_vl_2b() -> Qwen3VLConfig:
    """`Qwen/Qwen3-VL-2B-Instruct` (config.json; the 4B defaults with the 2B text / output widths)."""
    return Qwen3VLConfig(
        text=Qwen3VLTextConfig(hidden_size=2048, intermediate_size=6144, num_layers=28, num_heads=16),
        vision=Qwen3VLVisionConfig(out_hidden_size=2048),
    )


@dataclasses.dataclass(frozen=True, kw_only=True)
class WorldModelConfig:
    """The reference's `VisionTransformerPredictorAC(num_frames=8 // tubelet, img_size=256, tubelet_size=1, ...)`:
    `steps` is the causal mask's depth (the encoder's temporal steps), inputs may cover fewer (teacher forcing feeds
    steps - 1)."""

    embed_dim: int = 2048  # in / out width: the views' concatenated V-JEPA 2 features (2 x 1024)
    hidden_size: int = 1024  # the predictor's width (`predictor_embed_dim`)
    num_layers: int = 12
    num_heads: int = 8
    mlp_ratio: float = 4.0
    action_embed_dim: int = 2048  # the VLM hidden size the action tokens arrive in
    action_tokens: int = 8  # action tokens interleaved before each step's frame tokens
    steps: int = 4  # encoder temporal steps the causal mask is built for (num_frames // tubelet)
    grid_size: int = 16  # frame tokens per side (crop // patch)


@dataclasses.dataclass(frozen=True, kw_only=True)
class VLAJEPAConfig(PolicyConfig):
    model_type: ClassVar[str] = "vla_jepa"

    backbone: Qwen3VLConfig = dataclasses.field(default_factory=qwen3_vl_2b)
    encoder: VJEPA2Config = dataclasses.field(default_factory=VJEPA2Config)  # frozen V-JEPA 2 ViT-L
    wm: WorldModelConfig = dataclasses.field(default_factory=WorldModelConfig)
    head: GR00THeadConfig = dataclasses.field(default_factory=GR00THeadConfig)

    # actions: chunks of `chunk` steps (past 0 + 1 + future 6); the state one step of `state_dim` values
    chunk: int = 7
    action_dim: int = 7
    state_dim: int = 8
    action_min: tuple[float, ...] = LIBERO_ACTION_MIN
    action_max: tuple[float, ...] = LIBERO_ACTION_MAX
    action_mask: tuple[bool, ...] = LIBERO_ACTION_MASK

    # prompt: {actions} = the first `wm.steps - 1` action tokens, each repeated `wm.action_tokens` times (the world
    # model's conditioning, one group per predicted step); {e_actions} = `embodied_tokens` x the embodied token (the
    # action head's context). The ids follow Qwen3-VL-2B's tokenizer (len 151669) in the reference's add order; they
    # stay below the embedding size 151936, so the embedding is never resized.
    cot_prompt: str = COT_PROMPT
    action_token_start: int = 151669  # <|action_0|> .. <|action_{num_action_tokens - 1}|>
    num_action_tokens: int = 28  # action_horizon x 4 (`expand_tokenizer`); the prompt uses the first wm.steps - 1
    embodied_token_id: int = 151697  # <|embodied_action|>
    embodied_tokens: int = 32

    # images: the cameras in this order at `image_size` (the LIBERO client: cv2 INTER_AREA); videos: `num_frames`
    # frames per camera at `video_size` (the loader: cv2 INTER_LINEAR), V-JEPA 2-preprocessed by the processor
    cameras: tuple[str, ...] = ("image", "wrist_image")
    image_size: int = 224
    video_size: int = 256
    num_frames: int = 8  # the encoder's clip; tubelet 2 -> `wm.steps` temporal steps

    def validate(self) -> None:
        if not (len(self.action_min) == len(self.action_max) == len(self.action_mask) == self.action_dim):
            raise ValueError("action_min / action_max / action_mask must have action_dim entries")
        for key in ("{instruction}", "{actions}", "{e_actions}"):
            if key not in self.cot_prompt:
                raise ValueError(f"cot_prompt must contain {key}")
        if self.num_frames != self.encoder.tubelet_size * self.wm.steps:
            raise ValueError("num_frames must be tubelet_size x wm.steps")
        if self.wm.steps - 1 > self.num_action_tokens:
            raise ValueError("the prompt needs wm.steps - 1 distinct action tokens")

    def data_requirements(self) -> DataRequirements:
        return DataRequirements(
            fps=None,
            obs_offsets=(0,),
            future_offsets=tuple(range(1, self.num_frames)),
            action_horizon=self.chunk,
            camera_roles=self.cameras,
            needs_language=True,
        )
