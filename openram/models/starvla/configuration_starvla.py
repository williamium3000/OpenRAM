"""StarVLA config (docs/models/starvla.md). Every StarVLA framework is a preset of these axes (backbone: Qwen3-VL,
Qwen2.5-VL or the Wan2.2 world model, head, ...); defaults are the released `StarVLA/Qwen3-VL-OFT-LIBERO-4in1`
(framework QwenOFT) and its LIBERO eval. Re-implemented from the spec: StarVLA's code (MIT + an extra attribution
clause) is not copied (P9)."""

from __future__ import annotations

import dataclasses
from typing import ClassVar, Literal

from openram.configuration_utils import PolicyConfig
from openram.data.requirements import DataRequirements
from openram.models.backbone.cosmos_predict2.dit import CosmosPredict2DiTConfig
from openram.models.backbone.cosmos_predict2.text_encoder import CosmosTextEncoderConfig
from openram.models.backbone.qwen2_5_vl import Qwen2_5VLConfig
from openram.models.backbone.qwen3_vl import Qwen3VLConfig
from openram.models.backbone.wan.dit import WanDiTConfig
from openram.models.backbone.wan.text_encoder import WanTextEncoderConfig

# The checkpoint's dataset_statistics.json `franka.action` min / max / mask (IPEC LIBERO 4 suites): actions are
# min_max-normalized to [-1, 1] where `mask`; the gripper (open = 1, closed = 0) is left as is.
LIBERO_ACTION_MIN = (-0.9375, -0.9375, -0.9375, -0.2582142949104309, -0.375, -0.3675000071525574, 0.0)
LIBERO_ACTION_MAX = (0.9375, 0.9375, 0.9375, 0.3557142913341522, 0.375, 0.375, 1.0)
LIBERO_ACTION_MASK = (True, True, True, True, True, True, False)
COT_PROMPT = "Your task is {instruction}. To identify the key objects for your task. Locate their bounding boxes in [x1,y1,x2,y2] format."


@dataclasses.dataclass(frozen=True, kw_only=True)
class WanWMConfig:
    """WM4A's Wan2.2-TI2V-5B world model as StarVLA's `_Wan2_Interface` (36f7c19, diffusers 0.37.1) reads it: the
    instruction through UMT5 (`text_len` tokens; padded positions kept as encoded, the released checkpoint predates
    StarVLA's zero padding), the cameras stacked as video frames resized to `height` x `width` (PIL lanczos) and
    VAE-encoded by sampling the posterior; the Wan VAE encodes the first 1 + 4k frames only, so of LIBERO's two views
    the agentview alone. The DiT runs once with every token clean (timestep 0) in diffusers' arithmetic; the features
    are the last block's output [B, tokens, hidden_dim]."""

    dit: WanDiTConfig = dataclasses.field(default_factory=lambda: WanDiTConfig(diffusers=True))
    text: WanTextEncoderConfig = dataclasses.field(default_factory=WanTextEncoderConfig)
    vae_dim: int = 160
    vae_dec_dim: int = 256
    text_len: int = 512
    height: int = 480
    width: int = 832


@dataclasses.dataclass(frozen=True, kw_only=True)
class CosmosWMConfig:
    """WM4A's Cosmos-Predict2-2B world model as StarVLA's `_CosmoPredict2_Interface` (36f7c19, diffusers 0.37.1) reads
    it: the instruction through T5-11B's encoder (`text_len` tokens, transformers' padding); the cameras stacked as
    video frames resized to `height` x `width` (PIL lanczos) and encoded by the Wan2.1 VAE, which takes the first
    1 + 4k frames only (LIBERO's two views: the agentview alone), sampling the posterior; the latents normalized by
    the released statistics (a division, diffusers' pipeline arithmetic). The DiT runs once at timestep 0 in diffusers'
    arithmetic under bf16 autocast, the condition mask 1 on every real latent frame and a zero padding mask; the
    features are the last block's output [B, tokens, 2048] (`extract_layers: [-1]`, the only released setting)."""

    dit: CosmosPredict2DiTConfig = dataclasses.field(
        default_factory=lambda: CosmosPredict2DiTConfig(diffusers=True, gradient_checkpointing=False)
    )
    text: CosmosTextEncoderConfig = dataclasses.field(default_factory=CosmosTextEncoderConfig)
    vae_dim: int = 96  # the Wan2.1 VAE encoder's width
    text_len: int = 512
    height: int = 320
    width: int = 576


@dataclasses.dataclass(frozen=True, kw_only=True)
class OFTHeadConfig:
    """QwenOFT's head: OpenVLA-OFT's MLP-ResNet on each action-query hidden state (LayerNorm, Linear to `hidden_mult`
    x the backbone width, ReLU, `num_blocks` pre-LN residual blocks, LayerNorm, Linear to the action), L1 loss."""

    num_blocks: int = 2
    hidden_mult: int = 2


@dataclasses.dataclass(frozen=True, kw_only=True)
class GR00THeadConfig:
    """QwenGR00T's head: GR00T N1.5's flow-matching action head. A DiT (AdaLayerNorm on the flow time, cross-attention
    to the VLM's whole last hidden state, every other block self-attention when `interleave_self_attention`) over
    [`num_future_tokens` learned tokens, the noisy action chunk embedded with the discretized time]; the action decoder
    reads the velocity off the last `chunk` outputs. Training: t = (s - Beta(alpha, beta)) / s, MSE on the velocity,
    the batch repeated `repeated_diffusion_steps` times. Inference: `num_inference_steps` Euler steps from noise.
    Defaults: the released LIBERO run (DiT-B, 16 layers)."""

    input_embedding_dim: int = 768  # DiT-B: 12 heads x 64
    attention_head_dim: int = 64
    num_heads: int = 12
    num_layers: int = 16
    hidden_size: int = 1024  # the DiT's output width = the action decoder's
    dropout: float = 0.2  # attention output (twice: the processor's and the block's final dropout) and feed-forward
    interleave_self_attention: bool = True
    max_seq_len: int = 1024  # learned positions of the action tokens
    num_future_tokens: int = 32
    noise_beta_alpha: float = 1.5
    noise_beta_beta: float = 1.0
    noise_s: float = 0.999
    num_timestep_buckets: int = 1000
    num_inference_steps: int = 4
    # QwenGR00T reads `trainer.repeated_diffusion_steps` (default 4); the released config's
    # `action_model.repeated_diffusion_steps` (8) is unused
    repeated_diffusion_steps: int = 4


@dataclasses.dataclass(frozen=True, kw_only=True)
class LayerwiseFMHeadConfig:
    """QwenPI's head (LayerwiseFM): GR00T's flow-matching DiT blocks at the VLM's width (heads of `attention_head_dim`),
    one per VLM layer, block i cross-attending the output of VLM layer i (every block: the "self-attention" blocks of
    the interleaved layout get the VLM states too, as the reference runs them); the action decoder reads the last
    block's output (the DiT's own output layers are unused). Training repeats the batch `repeated_diffusion_steps`
    times (QwenPI hard-codes 2). Defaults: the released LIBERO run."""

    attention_head_dim: int = 64
    decoder_hidden_size: int = 1024
    dropout: float = 0.2
    max_seq_len: int = 1024
    num_future_tokens: int = 32
    noise_beta_alpha: float = 1.5
    noise_beta_beta: float = 1.0
    noise_s: float = 0.999
    num_timestep_buckets: int = 1000
    num_inference_steps: int = 4
    repeated_diffusion_steps: int = 2


@dataclasses.dataclass(frozen=True, kw_only=True)
class FASTHeadConfig:
    """QwenFast: actions as FAST tokens (physical-intelligence/fast: the chunk's DCT over time, x `scale`, rounded,
    shifted by `min_token`, BPE-coded into `vocab_size` tokens), which are the VLM's added tokens `<robot_action_i>` =
    `action_token_min + i`. Training: the VLM's next-token loss on the answer; inference: the VLM's `generate` with
    the base VLM's generation config (sampling with a repetition penalty, temperature, top-k and top-p: top_k 1 makes
    it greedy), its action tokens decoded. Defaults: the released LIBERO run (Qwen2.5-VL-3B-Instruct-Action)."""

    action_token_min: int = 151665
    vocab_size: int = 2048
    scale: float = 10.0
    min_token: int = -354
    do_sample: bool = True
    repetition_penalty: float = 1.05
    temperature: float = 0.1
    top_k: int = 1
    top_p: float = 0.001
    max_length: int = 4096  # prompt + generated
    eos_token_ids: tuple[int, ...] = (151645, 151643)
    pad_token_id: int = 151643


@dataclasses.dataclass(kw_only=True, frozen=True)
class StarVLAConfig(PolicyConfig):
    model_type: ClassVar[str] = "starvla"

    # WanWMConfig (WanOFT): the head reads the mean-pooled features through a linear map to `chunk` queries;
    # CosmosWMConfig (CosmoPredict2GR00T): the gr00t head cross-attends the world model's tokens
    backbone: Qwen3VLConfig | Qwen2_5VLConfig | WanWMConfig | CosmosWMConfig = dataclasses.field(
        default_factory=Qwen3VLConfig
    )
    head: Literal["oft", "gr00t", "pi", "fast"] = "oft"
    oft: OFTHeadConfig = dataclasses.field(default_factory=OFTHeadConfig)
    gr00t: GR00THeadConfig = dataclasses.field(default_factory=GR00THeadConfig)
    pi: LayerwiseFMHeadConfig = dataclasses.field(default_factory=LayerwiseFMHeadConfig)
    fast: FASTHeadConfig = dataclasses.field(default_factory=FASTHeadConfig)

    # actions: chunks of `chunk` steps (StarVLA past 0 + 1 + future `chunk - 1`) of `action_dim` values
    chunk: int = 8
    action_dim: int = 7
    action_min: tuple[float, ...] = LIBERO_ACTION_MIN
    action_max: tuple[float, ...] = LIBERO_ACTION_MAX
    action_mask: tuple[bool, ...] = LIBERO_ACTION_MASK
    # training targets past the episode end: the last valid step ("first_last": starVLA f18fbc2 / 4924ce3, the Qwen3-VL
    # releases) or zeros before normalization ("zero": 2318d9d, the Qwen2.5-VL releases)
    action_padding: Literal["first_last", "zero"] = "first_last"

    # prompt: `cot_prompt` with {instruction} = the task, for "oft" + " Please predict the next {chunk} robot actions:
    # <action>{action_token * chunk}<action>." (its head reads the last hidden states at the last `chunk` positions of
    # the action token's (first) id); "gr00t" / "pi" cross-attend all positions; "fast" generates the answer
    cot_prompt: str = COT_PROMPT
    action_token: str = "🔍"

    # images: the cameras in this order, each resized to `image_size` (the LIBERO client: cv2 INTER_AREA)
    cameras: tuple[str, ...] = ("image", "wrist_image")
    image_size: int = 224

    def validate(self) -> None:
        if not (len(self.action_min) == len(self.action_max) == len(self.action_mask) == self.action_dim):
            raise ValueError("action_min / action_max / action_mask must have action_dim entries")
        if "{instruction}" not in self.cot_prompt:
            raise ValueError("cot_prompt must contain {instruction}")
        if isinstance(self.backbone, (WanWMConfig, CosmosWMConfig)) and self.head == "fast":
            raise ValueError("the reference has no world-model FAST framework")

    @property
    def width(self) -> int:
        """The backbone's feature width (the heads' input)."""
        b = self.backbone
        if isinstance(b, WanWMConfig):
            return b.dit.hidden_dim
        return b.dit.model_channels if isinstance(b, CosmosWMConfig) else b.text.hidden_size

    def prompt(self, task: str) -> str:
        if isinstance(self.backbone, (WanWMConfig, CosmosWMConfig)):  # (the world models read the instruction as is)
            return task
        if self.head == "oft":
            task += f" Please predict the next {self.chunk} robot actions: <action>{self.action_token * self.chunk}<action>."
        return self.cot_prompt.replace("{instruction}", task)

    def data_requirements(self) -> DataRequirements:
        return DataRequirements(
            fps=None, obs_offsets=(0,), action_horizon=self.chunk, camera_roles=self.cameras, needs_language=True
        )
