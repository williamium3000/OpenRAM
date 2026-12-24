# Ported from LingBot-VA (github.com/Robbyant/lingbot-va @7c6ffa9, Apache-2.0): wan_va/wan_va_server.py
# (`_encode_obs`, `_get_t5_prompt_embeds`).
"""LingBot-VA processor: canonical samples -> `LingBotVAPolicy` inputs.

Inference: the frames observed since the previous call, per camera uint8 [T, H, W, 3] -> float32, bilinear resize to
`image_size` (the identity when the env renders at that size), / 255 * 2 - 1, cameras stacked as the VAE batch ->
`frames` [1, n_cameras, 3, T, H, W]; the task and the empty prompt (the CFG negative) tokenized to `text_len` (the
reference's `prompt_clean` minus ftfy, a no-op on LIBERO's ASCII instructions). Actions come out of the policy in env
units (`postprocess_actions` is the identity). Training: the reference's latent-dataset samples (VAE latents, UMT5
embedding, normalized 30-channel actions and their mask), stacked.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import torch
import torch.nn.functional as F

from openram.data.stats import NormStats
from openram.models.backbone.wan.text_encoder import WanTokenizer
from openram.models.lingbot_va.configuration_lingbot_va import LingBotVAConfig
from openram.processing_utils import PolicyProcessor

TOKENIZER_NAME = "tokenizer.json"


class LingBotVAProcessor(PolicyProcessor):
    config_class = LingBotVAConfig
    config: LingBotVAConfig

    def __init__(self, config: LingBotVAConfig, stats: NormStats | None = None, *, tokenizer_file: str | Path):
        super().__init__(config, stats)
        self.tokenizer = WanTokenizer(tokenizer_file, config.text_len)

    def frames(self, s: dict[str, Any]) -> torch.Tensor:
        """[n_cameras, 3, T, H, W] float32 in [-1, 1]."""
        views = []
        for cam in self.config.cameras:
            x = torch.as_tensor(s[f"observation.images.{cam}"]).float().permute(3, 0, 1, 2)  # [3, T, H, W]
            views.append(F.interpolate(x, size=self.config.image_size, mode="bilinear", align_corners=False)[None])
        return torch.cat(views, dim=0) / 255.0 * 2.0 - 1.0

    def __call__(self, samples: list[dict[str, Any]], mode: Literal["train", "infer"]) -> Any:
        if mode == "train":  # the latent-dataset samples (`LingBotLatentDataset`), one pass each (episodes differ in
            # length; the reference trains on batches of one, accumulating gradients)
            return [{k: s[k][None] for k in ("latents", "text_emb", "actions", "actions_mask")} for s in samples]
        if len(samples) != 1:
            raise ValueError("LingBot-VA inference runs one episode per call")
        ids, mask = self.tokenizer([samples[0]["task"]])
        null_ids, null_mask = self.tokenizer([""])
        return {"frames": self.frames(samples[0])[None], "text_ids": ids, "text_mask": mask,
                "null_text_ids": null_ids, "null_text_mask": null_mask}  # fmt: skip

    def postprocess_actions(self, actions: torch.Tensor, samples: list[dict[str, Any]]) -> torch.Tensor:
        return actions

    def save_extra(self, save_directory: Path) -> None:
        self.tokenizer.tokenizer.save(str(save_directory / TOKENIZER_NAME))

    @classmethod
    def load_extra_kwargs(cls, path: Path) -> dict[str, Any]:
        return {"tokenizer_file": path / TOKENIZER_NAME}
