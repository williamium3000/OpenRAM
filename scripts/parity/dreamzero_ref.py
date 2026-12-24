"""DreamZero reference run: the released server's policy (`socket_test_optimized_AR.py`: `GrootSimPolicy` behind
`ARDroidRoboarenaPolicy`) on DROID episodes, called as the DROID sim-eval client calls it (one frame per camera every
`--stride` steps), with the reference's intermediates recorded.

Run in the `dreamzero_ref` env from ~/openram/repo (one GPU, a world of one process as `torchrun --nproc_per_node=1`):
  PYTHONPATH=$OPENRAM_ROOT/third_party/dreamzero/ab790c1 python scripts/parity/dreamzero_ref.py \
      --model ~/openram/models/GEAR-Dreams/DreamZero-DROID --data ~/openram/data/GEAR-Dreams/DreamZero-DROID-Data \
      --episodes 0 1 --calls 6 --out ~/openram/runs/dreamzero_e/ref.pt

Server settings kept: ATTENTION_BACKEND=TE (no Transformer Engine here, so FlashAttention-2 as on H100),
`torch._dynamo.config.recompile_limit = 800`, the encoders' and UniPC's torch.compile (`--eager` disables torch.compile
for a debugging run). Harness-only changes: the Wan2.1 component weights the head loads in `__init__` (then overwritten
by the checkpoint, which holds every parameter: asserted) are not downloaded, and the tokenizer is a local copy.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dreamzero_data import load_episode


def patch_component_loading():
    """Skip the head's Wan2.1 component loads (`ensure_file` downloads + `load_state_dict`), keep everything else."""
    import groot.vla.model.dreamzero.action_head.wan_flow_matching_action_tf as ah

    init = ah.WANPolicyHeadConfig.__init__

    def config_init(self, **kwargs):
        init(self, **kwargs)
        self.skip_component_loading = True

    ah.WANPolicyHeadConfig.__init__ = config_init
    ah.ensure_file = lambda path, name, repo_id=None: f"SKIP:{name}"
    load, module_load = torch.load, torch.nn.Module.load_state_dict

    def torch_load(path, *a, **k):
        return {"__skip__": True} if str(path).startswith("SKIP:") else load(path, *a, **k)

    def load_state_dict(self, state_dict, *a, **k):
        return None if "__skip__" in state_dict else module_load(self, state_dict, *a, **k)

    torch.load, torch.nn.Module.load_state_dict = torch_load, load_state_dict  # pyright: ignore[reportAttributeAccessIssue]
    return lambda: setattr(torch, "load", load) or setattr(torch.nn.Module, "load_state_dict", module_load)


def assert_full_coverage(policy, model_dir: Path):
    import json

    keys = set(json.loads((model_dir / "model.safetensors.index.json").read_text())["weight_map"])
    params = {n for n, _ in policy.trained_model.named_parameters()}
    missing = params - keys
    assert not missing, f"parameters not in the checkpoint: {sorted(missing)[:10]}"


def recorders(head, rec):
    """Wrap the action head's stages to record their outputs per call."""

    def wrap(obj, name, fn):
        orig = getattr(obj, name)
        setattr(obj, name, lambda *a, **k: fn(orig, *a, **k))

    def encode_prompt(orig, ids, mask):
        out = orig(ids, mask)
        rec["prompt"].append(out.cpu())
        return out

    def encode_image(orig, *a, **k):
        print("encode_image input", tuple(a[0].shape), a[0].stride(), flush=True)
        clip, ys, image = orig(*a, **k)
        rec["clip"].append(clip.cpu())
        rec["y"].append(ys.cpu())
        return clip, ys, image

    def vae_encode(orig, *a, **k):
        out = orig(*a, **k)
        rec["vae"].append(out.cpu())
        return out

    def run_steps(orig, **k):
        preds = orig(**k)
        meta = k["kv_cache_metadata"]
        if not meta["update_kv_cache"]:
            rec["pred"].append([(v.cpu(), a.cpu()) for v, a in preds])
        else:
            rec["prefill"].append((meta["start_frame"], k["noisy_input"].cpu()))
        return preds

    wrap(head, "encode_prompt", encode_prompt)
    wrap(head, "encode_image", encode_image)
    wrap(head.vae, "encode", vae_encode)
    wrap(head, "_run_diffusion_steps", run_steps)


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--tokenizer", type=Path, required=True)
    ap.add_argument("--episodes", type=int, nargs="+", required=True)
    ap.add_argument("--calls", type=int, default=6)
    ap.add_argument("--stride", type=int, default=8)
    ap.add_argument("--eager", action="store_true")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    os.environ["ATTENTION_BACKEND"] = "TE"
    torch._dynamo.config.recompile_limit = 800
    if args.eager:
        torch.compile = lambda *a, **k: (lambda fn: fn) if not a else a[0]  # pyright: ignore[reportAttributeAccessIssue]
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29517")
    dist.init_process_group("nccl", rank=0, world_size=1)
    torch.cuda.set_device(0)
    from torch.distributed.device_mesh import init_device_mesh

    mesh = init_device_mesh(device_type="cuda", mesh_shape=(1,), mesh_dim_names=("ip",))
    signal_group = dist.new_group(backend="gloo")

    from groot.vla.data.schema import EmbodimentTag
    from groot.vla.model.n1_5.sim_policy import GrootSimPolicy
    from socket_test_optimized_AR import ARDroidRoboarenaPolicy

    restore = patch_component_loading()
    policy = GrootSimPolicy(
        embodiment_tag=EmbodimentTag("oxe_droid"),
        model_path=str(args.model),
        device="cuda",
        device_mesh=mesh,
        tokenizer_path_override=str(args.tokenizer),
    )
    restore()
    assert_full_coverage(policy, args.model)
    head = policy.trained_model.action_head
    results = []
    for ep in args.episodes:
        episode = load_episode(args.data, ep)
        wrapper = ARDroidRoboarenaPolicy(groot_policy=policy, signal_group=signal_group, output_dir=None)
        session = f"episode-{ep}"
        for call in range(args.calls):
            t = call * args.stride
            obs = episode.roboarena_obs(t, session)
            rec = {k: [] for k in ("prompt", "clip", "y", "vae", "pred", "prefill")}
            recorders(head, rec)
            action = wrapper.infer(obs)
            video = wrapper.video_across_time[-1]
            (
                head.__dict__.pop("encode_prompt"),
                head.__dict__.pop("encode_image"),
                head.__dict__.pop("_run_diffusion_steps"),
            )
            head.vae.__dict__.pop("encode")
            results.append({"episode": ep, "call": call, "t": t, "obs": obs, "action": np.asarray(action),
                            "video": video.cpu(), **rec})  # fmt: skip
            print(f"episode {ep} call {call} t={t} action[0]={np.asarray(action)[0]}", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(results, args.out)
    print("saved", args.out)


if __name__ == "__main__":
    main()
