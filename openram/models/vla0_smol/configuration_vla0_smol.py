"""VLA-0-Smol config (docs/models/vla0_smol.md). Defaults are the released `Robot-Learning-Collective/VLA-0-Smol`
LIBERO checkpoint (lerobot-experiments `vla0_smol`, commit 6eabe24) and its eval."""

from __future__ import annotations

import dataclasses
from typing import ClassVar

from openram.configuration_utils import PolicyConfig
from openram.data.requirements import DataRequirements
from openram.models.backbone.smolvlm import SmolVLMConfig, SmolVLMTextConfig

# the checkpoint's LeRobot MIN_MAX normalizer (policy_preprocessor_step_3_normalizer_processor.safetensors):
# HuggingFaceVLA/libero statistics
LIBERO_STATE_MIN = (-0.4828203022480011, -0.3255046010017395, 0.008128180168569088, 0.35277295112609863,
                    -3.641430377960205, -1.842738389968872, -0.0013586411951109767, -0.042040832340717316)  # fmt: skip
LIBERO_STATE_MAX = (0.21031762659549713, 0.39128610491752625, 1.3660105466842651, 3.6714255809783936,
                    3.560650587081909, 1.386339545249939, 0.04233968257904053, 0.0013633022317662835)  # fmt: skip
LIBERO_ACTION_MIN = (-0.9375, -0.9375, -0.9375, -0.2582142949104309, -0.375, -0.3675000071525574, -1.0)
LIBERO_ACTION_MAX = (0.9375, 0.9375, 0.9375, 0.3557142913341522, 0.375, 0.375, 1.0)


@dataclasses.dataclass(frozen=True, kw_only=True)
class TokenIds:
    """Special ids of the SmolVLM2 tokenizer the model relies on."""

    pad: int = 2  # <|im_end|>, the tokenizer's pad token (also its eos)
    end_of_utterance: int = 49279  # ends each chat turn; the loss starts at the user turn's (`start_actions_token`)
    fake_around_image: int = 49189  # <fake_token_around_image>
    global_img: int = 49152  # <global-img>
    image: int = 49190  # <image>
    mask_action: int = 49280  # <MASK_ACT>, the one row the reference's resize added


@dataclasses.dataclass(kw_only=True, frozen=True)
class VLA0SmolConfig(PolicyConfig):
    model_type: ClassVar[str] = "vla0_smol"

    # SmolVLM2-500M-Video-Instruct with one extra embedding row (<MASK_ACT>)
    backbone: SmolVLMConfig = dataclasses.field(
        default_factory=lambda: SmolVLMConfig(text=SmolVLMTextConfig(vocab_size=49281))
    )
    token_ids: TokenIds = dataclasses.field(default_factory=TokenIds)

    # actions: `chunk` steps x `action_dim` values, min-max normalized to [-1, 1] then bucketized into `num_bins`
    # integers written as text (states too); decoding maps ints back to bin centers
    chunk: int = 8
    action_dim: int = 7
    state_dim: int = 8
    num_bins: int = 512
    use_state: bool = True
    state_min: tuple[float, ...] = LIBERO_STATE_MIN
    state_max: tuple[float, ...] = LIBERO_STATE_MAX
    action_min: tuple[float, ...] = LIBERO_ACTION_MIN
    action_max: tuple[float, ...] = LIBERO_ACTION_MAX

    # images: these dataset cameras in this order, random-cropped (train) / center-cropped (eval) to `crop`, then the
    # processor's resize_for_vision_encoder to `image_size` (the backbone vision grid)
    cameras: tuple[str, ...] = ("image", "image2")
    crop: int = 230

    # training-time action masking: with probability `mask_skip` none; else `int(chunk * action_dim * U(0, mask_aug))`
    # random ints replaced by <MASK_ACT> (whole numbers; excluded from the loss)
    mask_aug: float = 0.15
    mask_skip: float = 0.1

    max_decoding_steps: int = 512

    # eval-time temporal ensembling (the blog's protocol; the released config trains with 0): a chunk is generated
    # every env step and the aligned steps of the last `ensemble` chunks are averaged into one action
    ensemble: int = 0
    # generation under float16 autocast on CUDA, as the reference eval (`use_amp: true` and lerobot-eval's dtype-less
    # `torch.autocast(device_type)`; its bf16 `amp_dtype` is read by training only)
    amp: bool = True

    @property
    def image_tokens(self) -> int:
        """Text tokens per (unsplit) image."""
        v = self.backbone.vision
        return (v.image_size // v.patch_size) ** 2 // self.backbone.scale_factor**2

    def validate(self) -> None:
        if not (len(self.action_min) == len(self.action_max) == self.action_dim):
            raise ValueError("action_min / action_max must have action_dim entries")
        if not (len(self.state_min) == len(self.state_max) == self.state_dim):
            raise ValueError("state_min / state_max must have state_dim entries")

    def data_requirements(self) -> DataRequirements:
        return DataRequirements(
            fps=None, obs_offsets=(0,), action_horizon=self.chunk, camera_roles=self.cameras, needs_language=True
        )
