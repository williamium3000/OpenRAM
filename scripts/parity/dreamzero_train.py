"""DreamZero training-step parity: the reference `VLA.forward` (WANPolicyHead flow-matching loss, teacher forcing) vs
`DreamZeroPolicy.forward`, on a cut DreamZero-DROID model (the first `--layers` DiT blocks; the full UMT5, CLIP and
VAE), both in bf16 as DeepSpeed runs it, on the same batch and seeds: loss, every gradient, then `--steps` AdamW
steps on float32 masters (DeepSpeed's bf16 ZeRO update: lr 1e-5, betas 0.95 / 0.999, eps 1e-8, wd 1e-5, grad clip
1.0) and the updated weights.

The batch is the reference collator's format (uint8 2x2-tiled 33-frame clip, 4 chunk states, 96 relative normalized
actions, UMT5 ids), built from a DROID episode with our processor's view tiling; the reference dataset's sampling and
augmentations are not part of this check.

Run in the `dreamzero_ref` env from ~/openram/repo:
  PYTHONPATH=.:$OPENRAM_ROOT/third_party/dreamzero/ab790c1 python scripts/parity/dreamzero_train.py \
      --model ~/openram/models/GEAR-Dreams/DreamZero-DROID --data ~/openram/data/GEAR-Dreams/DreamZero-DROID-Data \
      --tokenizer <umt5 dir> --out ~/openram/runs/dreamzero_t/report.json
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path

import torch
from safetensors import safe_open

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dreamzero_data import load_episode
from dreamzero_ref import patch_component_loading

from openram.models.backbone.wan.text_encoder import WanTokenizer
from openram.models.dreamzero import DreamZeroConfig, DreamZeroPolicy, DreamZeroProcessor
from openram.models.dreamzero.convert_dreamzero_checkpoint import rename
from openram.models.dreamzero.processing_dreamzero import CAMERAS


def checkpoint_tensors(model_dir: Path, layers: int) -> dict[str, torch.Tensor]:
    index = json.loads((model_dir / "model.safetensors.index.json").read_text())["weight_map"]
    out = {}
    for shard in sorted(set(index.values())):
        with safe_open(str(model_dir / shard), "pt") as f:
            for key in f.keys():  # noqa: SIM118
                if ".model.blocks." in key and int(key.split(".model.blocks.")[1].split(".")[0]) >= layers:
                    continue
                out[key] = f.get_tensor(key)
    return out


def reference_model(model_dir: Path, layers: int, weights):
    from groot.vla.model.dreamzero.base_vla import VLA, VLAConfig

    cfg = json.loads((model_dir / "config.json").read_text())
    cfg["action_head_cfg"]["config"]["diffusion_model_cfg"]["num_layers"] = layers
    restore = patch_component_loading()
    model = VLA(VLAConfig(**cfg))
    restore()
    missing, unexpected = model.load_state_dict(weights, strict=False)
    assert not missing and not unexpected, (missing[:5], unexpected[:5])
    return model.to(device="cuda", dtype=torch.bfloat16).train()


def make_batch(data: Path, tokenizer_dir: Path, episode: int, start: int = 0):
    """Frames start .. start + 32 of the episode, random states / actions seeded by episode + start."""
    ep = load_episode(data, episode)
    config = DreamZeroConfig()
    stats = {"oxe_droid": {}}
    proc = DreamZeroProcessor(config, stats, tokenizer_file=tokenizer_dir / "tokenizer.json")
    frames = {c: torch.from_numpy(ep.frames[c][start : start + 33]) for c in CAMERAS}
    images = proc.tile_views(frames)[None]  # [1, 33, 352, 640, 3]
    tok = WanTokenizer(tokenizer_dir / "tokenizer.json", 512)
    ids, mask = tok([config.prompt.format(task=ep.task.lower())])
    g = torch.Generator().manual_seed(episode + start)
    state = torch.zeros(1, 4, 64)
    state[..., :8] = torch.rand(1, 4, 8, generator=g) * 2 - 1
    action = torch.zeros(1, 96, 32)
    action[..., :8] = torch.rand(1, 96, 8, generator=g) * 2 - 1
    action_mask = torch.zeros(1, 96, 32, dtype=torch.bool)
    action_mask[..., :8] = True
    return {"images": images, "text": ids, "text_attention_mask": mask, "state": state, "action": action,
            "action_mask": action_mask, "has_real_action": torch.ones(1, dtype=torch.bool),
            "embodiment_id": torch.tensor([17])}  # fmt: skip


def ref_inputs(batch):
    return {k: v.cuda() if torch.is_tensor(v) else v for k, v in batch.items()}


def our_inputs(batch):
    b = ref_inputs(batch)
    return {"images": b["images"], "text_ids": b["text"], "text_mask": b["text_attention_mask"], "state": b["state"],
            "action": b["action"], "action_mask": b["action_mask"], "has_real_action": b["has_real_action"]}  # fmt: skip


class MasterAdamW:
    """DeepSpeed bf16 update: float32 masters of the bf16 weights, fp32 grads, global-norm clip, torch AdamW."""

    def __init__(self, params, lr=1e-5, clip=1.0):
        self.params = params
        self.master = [p.detach().float().clone() for p in params]
        self.opt = torch.optim.AdamW(self.master, lr=lr, betas=(0.95, 0.999), eps=1e-8, weight_decay=1e-5)
        self.clip = clip

    def step(self):
        grads = [p.grad.float() for p in self.params]
        norm = torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(g) for g in grads]))
        coef = torch.clamp(self.clip / (norm + 1e-6), max=1.0)
        for m, g in zip(self.master, grads, strict=True):
            m.grad = g * coef
        self.opt.step()
        self.opt.zero_grad()
        for p, m in zip(self.params, self.master, strict=True):
            p.data.copy_(m.to(p.dtype))
            p.grad = None
        return float(norm)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--tokenizer", type=Path, required=True)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--steps", type=int, default=3)
    ap.add_argument("--episode", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--deterministic", action="store_true", help="deterministic kernels on both sides (see doc)")
    args = ap.parse_args()
    if args.deterministic:  # flash-attn's backward (the reference passes deterministic=False) and torch's kernels
        import flash_attn

        varlen = flash_attn.flash_attn_varlen_func
        flash_attn.flash_attn_varlen_func = lambda *a, **k: varlen(*a, **(k | {"deterministic": True}))
        torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True  # HF `tf32: true`

    weights = checkpoint_tensors(args.model, args.layers)
    ref = reference_model(args.model, args.layers, weights)
    config = dataclasses.replace(
        DreamZeroConfig(), dit=dataclasses.replace(DreamZeroConfig().dit, num_layers=args.layers)
    )
    with torch.device("meta"):
        ours = DreamZeroPolicy(config)
    sd = {n: t for k, t in weights.items() if (n := rename(k)) is not None}
    ours.load_state_dict(sd, strict=True, assign=True)
    ours.train_schedule.__init__(config.train_shift, config.num_train_timesteps)
    ours = ours.to(device="cuda", dtype=torch.bfloat16).train()
    del weights, sd

    batch = make_batch(args.data, args.tokenizer, args.episode)
    ref_params = {k: p for k, p in ref.named_parameters() if p.requires_grad}
    named = dict(ours.named_parameters())
    pairs = [(p, named[rename(k)]) for k, p in ref_params.items()]
    assert all(rename(k).startswith("dit.") for k in ref_params) and len(pairs) == sum(
        p.requires_grad for p in named.values()
    )
    opt_ref = MasterAdamW([a for a, _ in pairs])
    opt_ours = MasterAdamW([b for _, b in pairs])
    # the reference's own repeatability: two forward / backward passes with the same seed
    grads = []
    for _ in range(2):
        torch.manual_seed(0)
        ref(ref_inputs(batch))["loss"].backward()
        grads.append([a.grad.clone() for a, _ in pairs])
        ref.zero_grad(set_to_none=True)
    repeat = sum(torch.equal(x, y) for x, y in zip(*grads, strict=True))
    print(json.dumps({"reference_repeat_grads_equal": f"{repeat}/{len(pairs)}"}), flush=True)
    del grads
    report = []
    for step in range(args.steps):
        torch.manual_seed(step)
        loss_ref = ref(ref_inputs(batch))["loss"]
        loss_ref.backward()
        torch.manual_seed(step)
        out = ours(**our_inputs(batch))
        out.loss.backward()
        grads_equal = sum(torch.equal(a.grad, b.grad) for a, b in pairs)
        grad_max = max(float((a.grad.float() - b.grad.float()).abs().max()) for a, b in pairs)
        norm_ref, norm_ours = opt_ref.step(), opt_ours.step()
        params_equal = sum(torch.equal(a, b) for a, b in pairs)
        row = {"step": step, "loss_ref": float(loss_ref.detach()), "loss_ours": float(out.loss),
               "loss_equal": bool(torch.equal(loss_ref.detach(), out.loss.detach())),
               "grads_equal": f"{grads_equal}/{len(pairs)}", "grad_max_abs": grad_max,
               "grad_norm": [norm_ref, norm_ours], "params_equal": f"{params_equal}/{len(pairs)}"}  # fmt: skip
        print(json.dumps(row), flush=True)
        report.append(row)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
