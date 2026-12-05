"""DreamZero inference parity, our side: replay the calls recorded by scripts/parity/dreamzero_ref.py through our
processor + policy and compare every recorded stage (prompt embeddings, CLIP tokens, I2V conditioning, VAE latents,
each DiT step's video / action velocity per prompt, the denoised video latents, the final joint actions).

Run in the `dreamzero_ref` env (same torch / flash-attn as the reference):
  PYTHONPATH=. python scripts/parity/dreamzero.py --ckpt <converted policy dir> --ref <run>/ref.pt [--eager]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

from openram.models.dreamzero import DreamZeroConfig, DreamZeroPolicy, DreamZeroProcessor
from openram.models.dreamzero.processing_dreamzero import CAMERAS, RoboArenaFrames

CLIENT_KEYS = {
    "observation/exterior_image_0_left": "exterior_image_1_left",
    "observation/exterior_image_1_left": "exterior_image_2_left",
    "observation/wrist_image_left": "wrist_image_left",
}


def load_policy(path: Path) -> DreamZeroPolicy:
    config = DreamZeroConfig.from_pretrained(path)
    with torch.device("meta"):
        policy = DreamZeroPolicy(config)
    policy.load_state_dict(load_file(str(path / "model.safetensors")), strict=True, assign=True)
    policy.train_schedule.__init__(config.train_shift, config.num_train_timesteps)  # CPU tensors, not on meta
    return policy.to("cuda").eval()


def record(policy: DreamZeroPolicy, rec: dict):
    def wrap(obj, name, fn):
        orig = getattr(obj, name)
        setattr(obj, name, lambda *a, **k: fn(orig, *a, **k))

    def encode_text(orig, *a):
        out = orig(*a)
        rec["prompt"].append(out.cpu())
        return out

    def first_frame(orig, *a):
        clip, y, first = orig(*a)
        rec["clip"].append(clip.cpu())
        rec["y"].append(y.cpu())
        return clip, y, first

    def vae(orig, *a):
        out = orig(*a)
        rec["vae"].append(out.cpu())
        return out

    def dit(orig, *a, **k):
        v, act, caches = orig(*a, **k)
        if len(a) > 8 and a[8] is not None:
            rec["dit"].append((v.cpu(), act.cpu()))
        return v, act, caches

    wrap(policy, "encode_text", encode_text)
    wrap(policy, "encode_first_frame", first_frame)
    wrap(policy.vae, "forward", vae)
    wrap(policy.dit, "forward_cached", dit)
    return lambda: [
        d.pop(n)
        for d, n in (
            (policy.__dict__, "encode_text"),
            (policy.__dict__, "encode_first_frame"),
            (policy.vae.__dict__, "forward"),
            (policy.dit.__dict__, "forward_cached"),
        )
    ]


def diff(a, b) -> dict:
    a, b = torch.as_tensor(a), torch.as_tensor(b)
    if a.shape != b.shape:
        return {"shape": [list(a.shape), list(b.shape)]}
    return {"equal": bool(torch.equal(a, b)), "max_abs": float((a.double() - b.double()).abs().max())}


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--ref", type=Path, required=True)
    ap.add_argument("--eager", action="store_true", help="no torch.compile (against a --eager reference run)")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    ref = torch.load(args.ref, weights_only=False)
    policy = load_policy(args.ckpt)
    if not args.eager:
        policy.compile_like_reference()
    processor = DreamZeroProcessor.from_pretrained(args.ckpt)
    report, frames, state, episode = [], None, None, None
    for r in ref:
        if r["episode"] != episode:
            episode, frames, state = r["episode"], RoboArenaFrames(), None
        obs = r["obs"]
        clip_frames = frames({cam: torch.from_numpy(obs[k]) for k, cam in CLIENT_KEYS.items()})
        joints = np.concatenate([obs["observation/joint_position"], obs["observation/gripper_position"]])
        sample = {**{f"observation.images.{c}": clip_frames[c] for c in CAMERAS},
                  "observation.state": torch.from_numpy(joints)[None], "task": obs["prompt"]}  # fmt: skip
        inputs = {k: v.cuda() for k, v in processor([sample], "infer").items()}
        rec = {k: [] for k in ("prompt", "clip", "y", "vae", "dit")}
        undo = record(policy, rec)
        out = policy.predict_action(inputs, state=state)
        undo()
        state = out.state
        actions = processor.postprocess_actions(out.actions, [sample])[0].numpy()
        row = {"episode": episode, "call": r["call"], "action": diff(actions, r["action"]),
               "video": diff(out.aux["video"].cpu(), r["video"])}  # fmt: skip
        for key in ("prompt", "clip", "y", "vae"):
            row[key] = [diff(a, b) for a, b in zip(rec[key], r[key], strict=True)]
        ref_steps = [p for step in r["pred"] for p in step]  # (cond, uncond) per step
        row["dit_steps"] = [(diff(v, rv), diff(a, ra)) for (v, a), (rv, ra) in zip(rec["dit"], ref_steps, strict=True)]
        ok = all(x["equal"] for x in [row["action"], row["video"]])
        print(json.dumps({"episode": episode, "call": r["call"], "bit_equal": ok, "action": row["action"],
                          "video": row["video"]}), flush=True)  # fmt: skip
        report.append(row)
    n_ok = sum(r["action"].get("equal", False) and r["video"].get("equal", False) for r in report)
    print(f"bit-identical calls: {n_ok} / {len(report)}")
    if args.out:
        args.out.write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
