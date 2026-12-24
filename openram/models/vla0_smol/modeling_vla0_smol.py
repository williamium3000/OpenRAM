# The network is `openram.models.backbone.smolvlm` (transformers 4.57's SmolVLM, sdpa); the VLA-0-Smol parts mirror
# lerobot-experiments@6eabe24 `policies/vla0_smol` (Apache-2.0): the inputs_merger (with its AMP dtype patch), the
# fp32 token cross entropy over the loss mask, and greedy decoding under the xgrammar constraint "exactly 56
# space-separated integers", re-implemented as a character DFA over the token strings.
"""VLA-0-Smol (docs/models/vla0_smol.md): SmolVLM2-500M generating discretized actions as text.

Training (`forward`): one pass over prompt + answer, float32 logits, per-token cross entropy summed over the
processor's `loss_mask` / its count. Inference (`sample_actions`, one observation per call): greedy decoding
constrained to the action grammar, the 56 ints mapped to bin centers = the normalized chunk [1, chunk, action_dim]
(a malformed answer becomes bin 0 everywhere, as the reference); the ensembling of the blog's protocol lives in the
eval runner (`ActionOutput.state` as VLA-0's).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from openram.modeling_utils import PreTrainedPolicy
from openram.models.backbone.smolvlm import SmolVLMModel
from openram.models.vla0_smol.configuration_vla0_smol import VLA0SmolConfig
from openram.models.vla0_smol.processing_vla0_smol import TOKENIZER_FILE, VLA0SmolProcessor, bin_centers
from openram.outputs import ActionOutput, PolicyCapabilities, PolicyOutput

# the grammar's character DFA: sub-states between characters of "( -?\d+){56}"
NEED_SPACE, INT_START, NEED_DIGIT, IN_DIGITS, DEAD = range(5)


def token_effect(text: str, sub: int) -> tuple[int, int]:
    """Consume `text` from `sub`: (end sub-state, integers completed); DEAD when any character cannot follow.
    Digits are the reference EBNF's ASCII `[0-9]` — `str.isdigit` would also admit Unicode digits like `³`, which
    xgrammar forbids and whose text the parse's `int()` then rejects after its `isdigit` guard passed."""
    done = 0
    for ch in text:
        digit = "0" <= ch <= "9"
        if sub == NEED_SPACE:
            sub = INT_START if ch == " " else DEAD
        elif sub == INT_START:
            sub = NEED_DIGIT if ch == "-" else IN_DIGITS if digit else DEAD
        elif sub == NEED_DIGIT:
            sub = IN_DIGITS if digit else DEAD
        elif sub == IN_DIGITS:
            if digit:
                pass
            elif ch == " ":
                sub, done = INT_START, done + 1
            else:
                sub = DEAD
        if sub == DEAD:
            return DEAD, done
    return sub, done


class ActionGrammar:
    """The reference's xgrammar mask (`build_exact_n_numbers_grammar`): a token is allowed when its characters extend
    the match and no integer past `total` completes; eos only once the last integer has a digit."""

    def __init__(self, token_texts: list[str], special: set[int], total: int, eos: int, vocab: int):
        self.total, self.eos, self.vocab = total, eos, vocab
        # per start sub-state, per integers-completed count d: the ids consumable there (valid while done + d < total)
        self.masks: dict[int, dict[int, torch.Tensor]] = {}
        for sub in (NEED_SPACE, INT_START, NEED_DIGIT, IN_DIGITS):
            by_d: dict[int, torch.Tensor] = {}
            for tid, text in enumerate(token_texts):
                if tid in special or not text:
                    continue
                end, d = token_effect(text, sub)
                if end != DEAD:
                    by_d.setdefault(d, torch.zeros(vocab, dtype=torch.bool))[tid] = True
            self.masks[sub] = by_d

    def allowed(self, sub: int, done: int, device: torch.device) -> torch.Tensor:
        """Bool [vocab]: the ids that may follow with `done` integers already completed."""
        mask = torch.zeros(self.vocab, dtype=torch.bool)
        for d, m in self.masks[sub].items():
            if done + d <= self.total - 1:  # each completed integer must still be one of the `total`
                mask |= m
        if sub == IN_DIGITS and done == self.total - 1:  # all integers have digits: the grammar may end
            mask[self.eos] = True
        return mask.to(device)

    def advance(self, sub: int, done: int, text: str) -> tuple[int, int]:
        end, d = token_effect(text, sub)
        return end, done + d


class VLA0SmolPolicy(PreTrainedPolicy):
    config_class = VLA0SmolConfig
    config: VLA0SmolConfig
    _keep_in_fp32_modules = ("backbone.text_model.rotary_emb",)  # inv_freq stays float32 (as from_pretrained)
    _fsdp_modules = ("DecoderLayer", "VisionEncoderLayer")

    def __init__(self, config: VLA0SmolConfig):
        super().__init__(config)
        self.backbone = SmolVLMModel(config.backbone)
        self.lm_head = nn.Linear(config.backbone.text.hidden_size, config.backbone.text.vocab_size, bias=False)
        self.token_texts: list[str] | None = None  # set by the eval entry (the processor's): generation needs them
        self._grammar: ActionGrammar | None = None
        self.post_init()

    @property
    def capabilities(self) -> PolicyCapabilities:
        return PolicyCapabilities(stateful=self.config.ensemble > 1, supports_language=True)

    def embed(self, input_ids: torch.Tensor, pixel_values: torch.Tensor) -> torch.Tensor:
        """Token embeddings with the image features merged over the <image> tokens (the reference's `inputs_merger`
        with its AMP patch: features cast to the embeddings' dtype)."""
        c = self.config
        inputs_embeds = self.backbone.text_model.embed_tokens(input_ids)
        b, n = pixel_values.shape[:2]
        pixels = pixel_values.view(b * n, *pixel_values.shape[2:]).type(self.dtype_of_vision())
        image_hidden_states = self.backbone.embed_image(pixels).to(inputs_embeds.dtype)
        patch_size = image_hidden_states.shape[1]
        image_mask = input_ids == c.token_ids.image
        blocks_per_sample = image_mask.sum(dim=1) // patch_size
        offsets = F.pad(blocks_per_sample.cumsum(dim=0), (1, 0), value=0)
        row_cum = image_mask.cumsum(dim=-1)
        chunk_idx = (row_cum - 1) // patch_size
        local_idx = (row_cum - 1) % patch_size
        block_idx = offsets[:-1].unsqueeze(1) + chunk_idx
        image_embeds = torch.zeros_like(inputs_embeds)
        image_embeds[image_mask] = image_hidden_states[block_idx[image_mask], local_idx[image_mask], :]
        return torch.where(image_mask.unsqueeze(-1), image_embeds, inputs_embeds)

    def dtype_of_vision(self) -> torch.dtype:
        return self.backbone.vision_model.embeddings.patch_embedding.weight.dtype

    # ---- training ----------------------------------------------------------------------------------------------------
    def forward(self, input_ids, attention_mask, pixel_values, loss_mask, **_: Any) -> PolicyOutput:
        hidden = self.backbone.text_model(self.embed(input_ids, pixel_values), attention_mask)
        logits = self.lm_head(hidden).to(torch.float32)
        targets = input_ids[:, 1:]
        token_loss = F.cross_entropy(
            logits[:, :-1].reshape(-1, logits.shape[-1]), targets.reshape(-1), reduction="none"
        )
        mask = loss_mask[:, 1:].reshape(-1).to(token_loss.dtype)
        loss = (token_loss * mask).sum() / torch.clamp(mask.sum(), min=1)
        return PolicyOutput(loss=loss, loss_dict={"ce": loss.detach()})

    # ---- inference ---------------------------------------------------------------------------------------------------
    @classmethod
    def from_pretrained(cls, path, *, dtype: torch.dtype | None = None, device: Any = "cpu"):
        """As the base, plus `token_texts` from the tokenizer saved beside the weights (the processor's)."""
        policy = super().from_pretrained(path, dtype=dtype, device=device)
        file = Path(path) / TOKENIZER_FILE
        if file.exists():
            policy.token_texts = VLA0SmolProcessor(policy.config, tokenizer_file=file).token_texts()
        return policy

    def encode_observation(self, inputs: dict[str, Any], *, state: Any = None) -> dict[str, Any]:
        return inputs

    def grammar(self, token_texts: list[str]) -> ActionGrammar:
        c = self.config
        special = {c.token_ids.pad, c.token_ids.end_of_utterance, c.token_ids.mask_action}
        return ActionGrammar(token_texts, special, c.chunk * c.action_dim, c.token_ids.end_of_utterance,
                             c.backbone.text.vocab_size)  # fmt: skip

    @torch.no_grad()
    def generate(self, input_ids: torch.Tensor, pixel_values: torch.Tensor, grammar: ActionGrammar,
                 token_texts: list[str]) -> torch.Tensor:  # fmt: skip
        """Greedy decoding of one prompt [1, L] under the grammar: the generated ids (eos excluded)."""
        c = self.config
        cache: list[list[torch.Tensor]] = [[] for _ in self.backbone.text_model.layers]
        attention_mask = torch.ones_like(input_ids)
        hidden = self.backbone.text_model(self.embed(input_ids, pixel_values), attention_mask, cache, 0)
        sub, done, out = NEED_SPACE, 0, []
        for _ in range(c.max_decoding_steps):
            scores = self.lm_head(hidden)[:, -1, :].to(copy=True, dtype=torch.float32)
            mask = grammar.allowed(sub, done, scores.device)
            scores = scores.masked_fill(~mask, float("-inf"))
            token = int(torch.argmax(scores, dim=-1).item())
            if token == c.token_ids.end_of_utterance:
                break
            out.append(token)
            sub, done = grammar.advance(sub, done, token_texts[token])
            past = input_ids.shape[1] + len(out) - 1
            step = torch.tensor([[token]], device=input_ids.device)
            hidden = self.backbone.text_model(
                self.backbone.text_model.embed_tokens(step), torch.ones(1, past + 1, device=step.device), cache, past
            )
        return torch.tensor(out, device=input_ids.device)

    @torch.no_grad()
    def generate_batch(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, pixel_values: torch.Tensor,
                       grammar: ActionGrammar, token_texts: list[str]) -> list[torch.Tensor]:  # fmt: skip
        """`generate` over left-padded prompts [B, L] in lockstep (the reference's batched eval; a finished row keeps
        stepping on discarded tokens until every row is done): the generated ids per row (eos excluded)."""
        c = self.config
        (b, n), device = input_ids.shape, input_ids.device
        cache: list[list[torch.Tensor]] = [[] for _ in self.backbone.text_model.layers]
        mask, lens = attention_mask, attention_mask.sum(dim=-1)
        positions = (attention_mask.cumsum(dim=-1) - 1).clamp(min=0)
        hidden = self.backbone.text_model(self.embed(input_ids, pixel_values), mask, cache, 0, positions)
        subs, dones = [NEED_SPACE] * b, [0] * b
        out: list[list[int]] = [[] for _ in range(b)]
        done = [False] * b
        for step in range(c.max_decoding_steps):
            scores = self.lm_head(hidden)[:, -1, :].to(copy=True, dtype=torch.float32)
            free = torch.ones(scores.shape[-1], dtype=torch.bool, device=device)  # a finished row decodes unmasked
            allowed = torch.stack([free if done[i] else grammar.allowed(subs[i], dones[i], device) for i in range(b)])
            tokens = scores.masked_fill(~allowed, float("-inf")).argmax(dim=-1).tolist()
            for i, token in enumerate(tokens):
                if done[i]:
                    continue
                if token == c.token_ids.end_of_utterance:
                    done[i] = True
                else:
                    out[i].append(token)
                    subs[i], dones[i] = grammar.advance(subs[i], dones[i], token_texts[token])
            if all(done):
                break
            mask = torch.cat([mask, torch.ones(b, 1, dtype=mask.dtype, device=device)], dim=-1)
            hidden = self.backbone.text_model(
                self.backbone.text_model.embed_tokens(torch.tensor(tokens, device=device)[:, None]),
                mask, cache, n + step, (lens + step)[:, None],
            )  # fmt: skip
        return [torch.tensor(ids, device=device) for ids in out]

    def decode_actions(self, ids: torch.Tensor, token_texts: list[str]) -> torch.Tensor:
        """Generated ids -> the normalized chunk [chunk, action_dim] (the reference's parse: a malformed answer, wrong
        count or non-digit or >= num_bins, becomes all zeros = bin 0)."""
        c = self.config
        text = "".join(token_texts[int(t)] for t in ids)
        parts = text.strip().split()
        n = c.chunk * c.action_dim
        if len(parts) != n or not all(p.isdigit() and 0 <= int(p) < c.num_bins for p in parts):
            idx = torch.zeros(n, dtype=torch.long)
        else:
            idx = torch.tensor([int(p) for p in parts])
        centers = bin_centers(c)
        return centers[idx.clamp(0, c.num_bins - 1)].view(c.chunk, c.action_dim)

    def init_state(self, batch_size: int, *, device: Any = None, dtype: torch.dtype | None = None) -> Any:
        return [[] for _ in range(batch_size)] if self.config.ensemble > 1 else None

    def reset_state(self, state: Any, done: torch.Tensor) -> Any:
        if state is not None:
            for i in done.nonzero().flatten().tolist():
                state[i] = []
        return state

    def ensemble(self, chunks: list[torch.Tensor], chunk: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """The reference's `VLA0TemporalEnsembler.update`: the last `ensemble` chunks (the new one included), the
        chunk appended i steps ago contributing its step i, the [k, 1, dim] stack's plain mean — on the chunks'
        device, in that shape (a [k, dim] CPU mean differs by an ulp from the 7th chunk on)."""
        kept = [*chunks, chunk][-self.config.ensemble :]
        steps = [c[None, i] for i, c in enumerate(reversed(kept)) if i < len(c)]
        return torch.stack(steps).mean(dim=0)[0], kept

    def sample_actions(self, obs_enc: dict[str, Any], *, state: Any = None, generator=None, trace=False, **kw: Any):
        """The normalized chunk [B, chunk, action_dim], or with `ensemble` > 1 one ensembled action [B, 1, action_dim]
        per call (greedy grammar-constrained decoding: one unpadded generation at B = 1, the batched lockstep over the
        left-padded prompts past it; `token_texts` must be set first: `policy.token_texts = processor.token_texts()`)."""
        if self.token_texts is None:
            raise ValueError("set policy.token_texts = processor.token_texts() before sampling")
        if self._grammar is None:
            self._grammar = self.grammar(self.token_texts)
        input_ids, attention_mask = obs_enc["input_ids"], obs_enc["attention_mask"]
        out, new_state = [], None if state is None else list(state)
        device = input_ids.device
        # the reference eval runs under a dtype-less `torch.autocast(device_type)` (`use_amp`): float16 on CUDA
        with torch.autocast(device.type, torch.float16, enabled=self.config.amp and device.type == "cuda"):
            if len(input_ids) > 1:  # batched lockstep decoding (the reference evals 50 envs per forward)
                generated = self.generate_batch(input_ids, attention_mask, obs_enc["pixel_values"], self._grammar,
                                                self.token_texts)  # fmt: skip
            else:  # one prompt, padding stripped: the bit-exact path of the closed-loop parity gates
                ids = input_ids[0][attention_mask[0].bool()][None]
                generated = [self.generate(ids, obs_enc["pixel_values"][:1], self._grammar, self.token_texts)]
            for b, gen in enumerate(generated):
                chunk = self.decode_actions(gen.cpu(), self.token_texts)
                if new_state is None:
                    out.append(chunk)
                else:  # the reference keeps the decoded chunks (and so the ensemble mean) on the model's device
                    action, new_state[b] = self.ensemble(new_state[b], chunk.to(device))
                    out.append(action[None])
        return ActionOutput(actions=torch.stack(out).to(device), state=new_state)
