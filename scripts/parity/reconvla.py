"""ReconVLA inference parity: our processor + policy (released CALVIN checkpoint, float32) vs the reference eval server,
on the calls it recorded (scripts/parity/reconvla_ref_server.py), stage by stage and bit for bit:
prompt ids and pixels (processor); SigLIP features, projector output, embedded prompt (each also fed the reference's
own upstream tensor); per-step logits along the reference's tokens; generated ids; the float64 actions returned.
Runs in the openram env on the server, from ~/openram/repo:
  CUDA_VISIBLE_DEVICES=3 python scripts/parity/reconvla.py --calls ~/openram/runs/reconvla_cl/ref_calls
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch
import torch.nn.functional as F

from openram.models.reconvla.convert_reconvla_checkpoint import load_released_policy, qwen2_tokenizer
from openram.models.reconvla.modeling_reconvla import causal_mask
from openram.models.reconvla.processing_reconvla import ReconVLAProcessor

MODELS = Path(os.path.expanduser("~/openram/models"))
CKPT = MODELS / "zzyzyzy/ReconVLA/checkpoint-5554"


def sample(rec: dict) -> dict:
    return {
        "observation.images.static": rec["static"][None],
        "observation.images.gripper": rec["gripper"][None],
        "observation.state": rec["robot_obs"][None],
        "observation.state_dim_mask": torch.ones(15, dtype=torch.bool),
        "observation.is_pad": torch.zeros(1, dtype=torch.bool),
        "action.dim_mask": torch.ones(7, dtype=torch.bool),
        "task": rec["instruction"],
        "embodiment": "calvin",
    }


@torch.no_grad()
def forced_logits(policy, embeds: torch.Tensor, tokens: list[int]) -> torch.Tensor:
    """`ReconVLAPolicy.generate`'s forward passes along given tokens: the logits it computes at every step [T, V]."""
    lm_head = policy.lm_head.weight[: policy.config.inference_vocab_size]
    n = embeds.shape[1]
    caches: list[list] = [[] for _ in policy.llm.layers]
    mask = causal_mask(torch.ones(1, n, dtype=torch.bool, device=embeds.device), embeds.dtype)
    hidden = policy.llm(embeds, torch.arange(n, device=embeds.device)[None], mask, caches, eager=True)
    out = [F.linear(hidden, lm_head).float()[:, -1, :]]
    for i, token in enumerate(tokens[:-1]):
        x = policy.llm.embed_tokens(torch.tensor([[token]], device=embeds.device))
        hidden = policy.llm(x, torch.tensor([[n + i]], device=embeds.device), None, caches, eager=True)
        out.append(F.linear(hidden, lm_head).float()[:, -1, :])
    return torch.cat(out)


def same(a: torch.Tensor, b: torch.Tensor) -> bool:
    return a.shape == b.shape and torch.equal(a.cpu(), b.cpu())


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--calls", type=Path, required=True)
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()
    tok_file = args.calls.parent / "tokenizer.json"
    qwen2_tokenizer(CKPT).save(str(tok_file))
    policy = load_released_policy(CKPT, MODELS / "google/siglip-so400m-patch14-384",
                                  MODELS / "zzyzzzz699/recon_pretrained_vae")  # fmt: skip
    processor = ReconVLAProcessor(policy.config, tokenizer_file=tok_file)
    counts: dict[str, list[int]] = {}

    def tally(name: str, ok: bool) -> None:
        counts.setdefault(name, [0, 0])
        counts[name][0] += ok
        counts[name][1] += 1

    files = sorted(args.calls.glob("*.pt"))[: args.limit]
    for f in files:
        rec = torch.load(f)
        inputs = processor([sample(rec)], mode="infer")
        ids = inputs["input_ids"][0][inputs["attention_mask"][0]]
        tally("input_ids", same(ids, rec["input_ids"]))
        tally("pixel_values", same(inputs["pixel_values"][0], rec["pixel_values"]))
        inputs = {k: v.cuda() for k, v in inputs.items()}
        if "vision" in rec:
            pix16 = rec["pixel_values"][None].cuda().to(torch.float16)
            vision = policy.vision(pix16.float()).to(torch.float16)
            tally("vision", same(vision[0], rec["vision"]))
            tally(
                "projector (ref vision in)",
                same(policy.mm_projector(rec["vision"][None].cuda().float())[0], rec["projector"]),
            )
            embeds = policy.embed(rec["input_ids"].cuda(), rec["projector"].cuda())[0]
            tally("inputs_embeds (ref projector in)", same(embeds, rec["inputs_embeds"]))
            tally("inputs_embeds (ours)", same(policy.encode_observation(inputs)[0][0], rec["inputs_embeds"]))
            ref_tokens = rec["sequence"].tolist()
            logits = forced_logits(policy, rec["inputs_embeds"][None].cuda(), ref_tokens)
            tally("logits (ref embeds + tokens in)", same(logits, rec["logits"]))
            if not same(logits, rec["logits"]):
                d = (logits.cpu() - rec["logits"]).abs().amax(-1)
                print(f"{f.name}: logits max |diff| per step {d.tolist()[:8]}")
        out = policy.predict_action(inputs)
        if "sequence" in rec:
            tally("generated ids", out.aux["tokens"][0] == rec["sequence"].tolist())
        actions = processor.postprocess_actions(out.actions, []).flatten()
        ref = torch.zeros(35, dtype=torch.float64)
        ref[: min(35, len(rec["actions"]))] = rec["actions"][:35]
        ok = same(actions, ref)
        tally("actions", ok)
        if not ok:
            print(f"{f.name}: actions differ at {(actions != ref).nonzero().flatten().tolist()}")
    print(json.dumps({k: f"{a}/{n}" for k, (a, n) in counts.items()}, indent=1))


if __name__ == "__main__":
    main()
