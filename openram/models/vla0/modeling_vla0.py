# The network is `openram.models.backbone.qwen2_5_vl` with attn_implementation "sdpa" (transformers 4.51.3, VLA-0's
# reference); greedy decoding as 4.51.3's `GenerationMixin._sample` with `RepetitionPenaltyLogitsProcessor`
# (generation/logits_process.py). The VLA-0 parts (prompt, action codec, masking, ensembling) are re-implemented from
# the paper and docs/models/vla0.md: the reference code is CC BY-NC 4.0.
"""VLA-0 (arXiv 2510.13054, docs/models/vla0.md): Qwen2.5-VL-3B used as is; actions are generated as text.

Inference (`sample_actions`, one observation at a time like the reference): greedy decoding with the checkpoint's
repetition penalty over digits / space / <|im_end|>, the text parsed into a [horizon, action_dim] chunk (float32);
with `ensemble` > 1 the policy is stateful and returns one action per call, the ensemble of the newest chunk's first
action with the matching actions of the previous chunks. Model-space actions are LIBERO env actions (the processor
binarizes the gripper). Training (`forward`): token cross entropy on the answer (float32 logits, mean over the
labelled tokens of the batch).
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from openram.modeling_utils import PreTrainedPolicy
from openram.models.backbone.qwen2_5_vl.modeling_qwen2_5_vl import (  # noqa: F401 (causal_mask: re-exported)
    TextModel,
    TextRotaryEmbedding,
    VisionRotaryEmbedding,
    VisionTransformer,
    causal_mask,
    get_rope_index,
)
from openram.models.vla0.configuration_vla0 import VLA0Config
from openram.models.vla0.processing_vla0 import IGNORE_INDEX, parse_action_text
from openram.outputs import ActionOutput, PolicyCapabilities, PolicyOutput


# Copied from transformers 4.51.3 generation/logits_process.py RepetitionPenaltyLogitsProcessor.__call__
def repetition_penalty(input_ids: torch.Tensor, scores: torch.Tensor, penalty: float) -> torch.Tensor:
    """Scores of every id already in the sequence: / penalty if > 0, * penalty otherwise."""
    score = torch.gather(scores, 1, input_ids)
    score = torch.where(score < 0, score * penalty, score / penalty)
    return scores.scatter(1, input_ids, score)


# ---- policy -----------------------------------------------------------------------------------------------------------
class VLA0Policy(PreTrainedPolicy):
    config_class = VLA0Config
    config: VLA0Config
    _keep_in_fp32_modules = (
        "visual.rotary_pos_emb",
        "model.rotary_emb",
    )  # inv_freq stays float32 (as from_pretrained)
    _fsdp_modules = ("DecoderLayer", "VisionBlock")

    def __init__(self, config: VLA0Config):
        super().__init__(config)
        self.visual = VisionTransformer(config.vision, "sdpa")
        self.model = TextModel(config.text, "sdpa")
        self.lm_head = nn.Linear(config.text.hidden_size, config.text.vocab_size, bias=False)
        if config.text.tie_word_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight
        self.post_init()

    @property
    def capabilities(self) -> PolicyCapabilities:
        return PolicyCapabilities(stateful=self.config.ensemble > 1, supports_language=True)

    def embed(self, input_ids: torch.Tensor, pixel_values: torch.Tensor | None, image_grid_thw: torch.Tensor | None):
        """Token embeddings with the image features scattered over the <|image_pad|> tokens."""
        inputs_embeds = self.model.embed_tokens(input_ids)
        if pixel_values is not None:
            image_embeds = self.visual(pixel_values.type(self.visual.patch_embed.proj.weight.dtype), image_grid_thw)
            mask = (input_ids == self.config.token_ids.image_pad).unsqueeze(-1).expand_as(inputs_embeds)
            inputs_embeds = inputs_embeds.masked_scatter(
                mask, image_embeds.to(inputs_embeds.device, inputs_embeds.dtype)
            )
        return inputs_embeds

    def rope_index(self, input_ids, image_grid_thw, attention_mask) -> tuple[torch.Tensor, torch.Tensor]:
        c, t = self.config.vision, self.config.token_ids
        return get_rope_index(
            input_ids, image_grid_thw, attention_mask, c.spatial_merge_size, t.image_pad, t.vision_start
        )

    def logits(self, input_ids, attention_mask, pixel_values, image_grid_thw) -> torch.Tensor:
        inputs_embeds = self.embed(input_ids, pixel_values, image_grid_thw)
        position_ids, _ = self.rope_index(input_ids, image_grid_thw, attention_mask)
        return self.lm_head(self.model(inputs_embeds, position_ids, attention_mask, None, 0))

    # ---- training ----------------------------------------------------------------------------------------------------
    def forward(self, input_ids, attention_mask, pixel_values, image_grid_thw, labels, **_: Any) -> PolicyOutput:
        logits = self.logits(input_ids, attention_mask, pixel_values, image_grid_thw).float()
        loss = F.cross_entropy(
            logits[..., :-1, :].reshape(-1, logits.shape[-1]),
            labels[..., 1:].reshape(-1).to(logits.device),
            ignore_index=IGNORE_INDEX,
        )
        return PolicyOutput(loss=loss, loss_dict={"ce": loss.detach()})

    # ---- inference ---------------------------------------------------------------------------------------------------
    def encode_observation(self, inputs: dict[str, Any], *, state: Any = None) -> dict[str, Any]:
        return inputs

    @torch.no_grad()
    def generate(
        self, input_ids: torch.Tensor, pixel_values: torch.Tensor, image_grid_thw: torch.Tensor
    ) -> torch.Tensor:
        """Greedy decoding of one prompt [1, L] (`GenerationMixin._sample` with the repetition penalty and the
        allow-list): the generated ids, <|im_end|> included."""
        tid, c = self.config.token_ids, self.config
        allowed = torch.tensor([*tid.digits, tid.space, tid.im_end], device=input_ids.device)
        attention_mask = torch.ones_like(input_ids)
        position_ids, rope_deltas = self.rope_index(input_ids, image_grid_thw, attention_mask)
        cache: list = [[] for _ in self.model.layers]
        hidden = self.model(
            self.embed(input_ids, pixel_values, image_grid_thw), position_ids, attention_mask, cache, 0
        )
        seq = input_ids
        for _ in range(c.max_new_tokens):
            scores = self.lm_head(hidden)[:, -1, :].to(copy=True, dtype=torch.float32)
            scores = repetition_penalty(seq, scores, c.repetition_penalty)
            mask = torch.full_like(scores, float("-inf"))
            mask[:, allowed] = 0
            next_token = torch.argmax(scores + mask, dim=-1)
            seq = torch.cat([seq, next_token[:, None]], dim=-1)
            if next_token.item() in (tid.im_end, tid.endoftext):
                break
            past = seq.shape[1] - 1
            attention_mask = torch.ones_like(seq)
            position_ids = (past + rope_deltas)[None].expand(3, -1, -1)  # [3, 1, 1]: the text position after `past`
            hidden = self.model(self.model.embed_tokens(seq[:, -1:]), position_ids, attention_mask, cache, past)
        return seq[0, input_ids.shape[1] :]

    def text(self, ids: torch.Tensor) -> str:
        """Generated ids -> text (only digits, spaces and the final <|im_end|>, which is dropped)."""
        tid = self.config.token_ids
        chars = {**{d: str(i) for i, d in enumerate(tid.digits)}, tid.space: " "}
        return "".join(chars[i] for i in ids.tolist() if i in chars)

    def init_state(self, batch_size: int, *, device: Any = None, dtype: torch.dtype | None = None) -> Any:
        return [[] for _ in range(batch_size)] if self.config.ensemble > 1 else None

    def reset_state(self, state: Any, done: torch.Tensor) -> Any:
        if state is not None:
            for i in done.nonzero().flatten().tolist():
                state[i] = []
        return state

    def ensemble(self, chunks: list[torch.Tensor], chunk: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """Temporal ensembling of the docs (eval_run's version 1 with action_horizon 1): the previous chunks, each
        advanced by one step, are averaged into the new chunk with `ensemble_weight` against 1; a chunk with one step
        left drops out. Elementwise float32, in the reference's order: older chunks first, the new one last."""
        acc, count = torch.zeros_like(chunk), torch.zeros_like(chunk)
        kept = []
        for old in chunks[-(self.config.ensemble - 1) :] if self.config.ensemble > 1 else []:
            if len(old) <= 1:
                continue
            old = old[1:]
            kept.append(old)
            acc[: len(old)] += self.config.ensemble_weight * old
            count[: len(old)] += self.config.ensemble_weight
        acc += chunk
        count += 1
        return acc / count, [*kept, chunk]

    def sample_actions(self, obs_enc: dict[str, Any], *, state: Any = None, generator=None, trace=False, **kw: Any):
        input_ids, attention_mask = obs_enc["input_ids"], obs_enc["attention_mask"]
        grid = obs_enc["image_grid_thw"]
        rows = torch.cat([grid.new_zeros(1), grid.prod(-1).cumsum(0)]).tolist()
        out, new_state = [], None if state is None else list(state)
        for b in range(len(input_ids)):
            ids = input_ids[b][attention_mask[b].bool()][None]
            generated = self.generate(ids, obs_enc["pixel_values"][rows[b] : rows[b + 1]], grid[b : b + 1])
            chunk = parse_action_text(self.text(generated.cpu()), self.config)
            if new_state is None:
                out.append(chunk)
            else:
                ensembled, new_state[b] = self.ensemble(new_state[b], chunk)
                out.append(ensembled[:1])
        return ActionOutput(actions=torch.stack(out).to(input_ids.device), state=new_state)
