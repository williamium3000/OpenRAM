"""LingBot-VA open-loop inference parity (docs/models/lingbot_va.md): the reference server's own `VA_Server.infer`
(lingbot-va @7c6ffa9, `--config-name libero`, single-process torch.distributed + FSDP as `launch_server.sh` runs it) vs
`LingBotVAPolicy` on one episode of `--chunks` chunks fed with the frames of a LIBERO-Long training video (the
observations do not follow the predicted actions; the protocol does: first frame, then 12 and 16 frames per chunk).

Compared bit for bit: every transformer call's output (each video / action denoising step and the cache writes), the
prompt embeddings, the first latent, every block's KV cache (keys, values, valid mask, ids, predicted flags) after
each call, and the actions. Both sides draw their noise from the global CUDA RNG, seeded alike before each chunk.

  CUDA_VISIBLE_DEVICES=5 HF_HUB_OFFLINE=1 PYTHONPATH=. ~/openram/envs/lingbot_ref/bin/python \\
      scripts/parity/lingbot_va.py --out ~/openram/runs/lingbot_parity/open_loop.json
"""

from __future__ import annotations

import argparse
import importlib.machinery
import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

OPENRAM = Path(os.path.expanduser("~/openram"))
RELEASE = OPENRAM / "models/robbyant/lingbot-va-posttrain-libero-long"
DATA = OPENRAM / "data/robbyant/libero-long-lerobot"
REF = OPENRAM / "third_party/lingbot-va"
CAMS = ("agentview_rgb", "eye_in_hand_rgb")


def reference_server(save_root: Path):
    """`wan_va_server.run` up to the server loop: the `libero` config with the release's path."""
    # flash_attn is only imported (the server runs attn_mode="torch"): a stub with a spec, so that diffusers' and
    # transformers' availability probes (find_spec, then the package version) see it as absent
    stub = importlib.util.module_from_spec(importlib.machinery.ModuleSpec("flash_attn", None))
    stub.flash_attn_func = None  # type: ignore[attr-defined]
    sys.modules.setdefault("flash_attn", stub)
    sys.path[:0] = [str(REF), str(REF / "wan_va")]
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", str(29500 + os.getpid() % 1000))
    os.environ.setdefault("RANK", "0")
    os.environ.setdefault("WORLD_SIZE", "1")
    from configs import VA_CONFIGS
    from distributed.util import init_distributed
    from wan_va_server import VA_Server

    config = VA_CONFIGS["libero"]
    config.wan22_pretrained_model_name_or_path = str(RELEASE)
    config.save_root = str(save_root)
    config.rank, config.local_rank, config.world_size = 0, 0, 1
    init_distributed(1, 0, 0)
    return VA_Server(config)


def video_frames(episode: int) -> dict[str, np.ndarray]:
    """The episode's camera videos, uint8 [T, H, W, 3]."""
    import imageio.v3 as iio

    return {
        cam: np.stack(list(iio.imiter(DATA / f"videos/chunk-000/observation.images.{cam}/episode_{episode:06d}.mp4")))
        for cam in CAMS
    }


def task_of(episode: int) -> str:
    for line in (DATA / "meta/episodes.jsonl").read_text().splitlines():
        e = json.loads(line)
        if e["episode_index"] == episode:
            return e["tasks"][0]
    raise KeyError(episode)


def max_diff(a: torch.Tensor, b: torch.Tensor) -> float:
    return (a.float() - b.float()).abs().max().item()


class Recorder:
    """Collects a module's forward outputs."""

    def __init__(self, module: torch.nn.Module):
        self.outputs: list[torch.Tensor] = []
        module.register_forward_hook(lambda m, i, o: self.outputs.append(o.detach().clone()))

    def pop(self) -> list[torch.Tensor]:
        out, self.outputs = self.outputs, []
        return out


def ref_cache(server, i: int) -> dict[str, torch.Tensor]:
    return server.transformer.blocks[i].attn1.attn_caches[server.cache_name]


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--episode", type=int, default=0)
    ap.add_argument("--chunks", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out_dir = Path(args.out).parent
    out_dir.mkdir(parents=True, exist_ok=True)

    server = reference_server(out_dir / "ref_save")
    ref_rec = Recorder(server.transformer)

    from openram.models.lingbot_va.convert_lingbot_va_checkpoint import load_release
    from openram.models.lingbot_va.processing_lingbot_va import LingBotVAProcessor

    policy = load_release(RELEASE).to_dtype(torch.bfloat16).to("cuda").eval()
    processor = LingBotVAProcessor(policy.config, tokenizer_file=RELEASE / "tokenizer/tokenizer.json")
    our_rec = Recorder(policy.transformer)

    frames, task = video_frames(args.episode), task_of(args.episode)
    report: dict = {"task": task, "frames": {k: list(v.shape) for k, v in frames.items()}, "calls": []}
    ok = True

    def check(name: str, a: torch.Tensor, b: torch.Tensor) -> None:
        nonlocal ok
        same = a.shape == b.shape and a.dtype == b.dtype and torch.equal(a, b)
        ok &= same
        if not same:
            d = max_diff(a, b) if a.shape == b.shape else "shape"
            print(f"MISMATCH {name}: {tuple(a.shape)} {a.dtype} vs {tuple(b.shape)} {b.dtype}, max diff {d}")
        report["calls"][-1]["checks"][name] = same

    def check_calls(kind: str) -> None:
        r, o = ref_rec.pop(), our_rec.pop()
        report["calls"][-1]["transformer_calls"] = len(r)
        if len(r) != len(o):
            raise AssertionError(f"{kind}: {len(r)} reference transformer calls vs {len(o)}")
        for j, (a, b) in enumerate(zip(r, o, strict=True)):
            check(f"{kind}.transformer[{j}]", a, b)

    def check_caches(kind: str, state) -> None:
        for i in range(len(policy.transformer.blocks)):
            rc, oc = ref_cache(server, i), state.caches[i]
            check(f"{kind}.cache[{i}].mask", rc["mask"], oc.mask)
            check(f"{kind}.cache[{i}].id", rc["id"][rc["mask"]], oc.id[oc.mask])
            check(f"{kind}.cache[{i}].is_pred", rc["is_pred"][rc["mask"]], oc.is_pred[oc.mask])
            check(f"{kind}.cache[{i}].k", rc["k"][:, rc["mask"]], oc.k[:, oc.mask])
            check(f"{kind}.cache[{i}].v", rc["v"][:, rc["mask"]], oc.v[:, oc.mask])

    # the client's protocol: the first frame, then the frames of the executed steps (12 in the first chunk, then 16)
    t, state, prev_ref_actions = 0, None, None
    server.infer(dict(reset=True, prompt=task))
    for chunk in range(args.chunks):
        report["calls"].append({"chunk": chunk, "checks": {}})
        if chunk == 0:
            idx = [0]
            obs = {f"observation.images.{c}": frames[c][0] for c in CAMS}
        else:
            n = 12 if chunk == 1 else 16
            idx = list(range(t + 1, t + 1 + n))
            obs_list = [{f"observation.images.{c}": frames[c][j] for c in CAMS} for j in idx]
            server.infer(dict(obs=obs_list, compute_kv_cache=True, imagine=False, state=prev_ref_actions))
            t = idx[-1]
        sample = {f"observation.images.{c}": frames[c][idx] for c in CAMS} | {"task": task}
        inputs = {k: v.cuda() for k, v in processor([sample], mode="infer").items()}
        state = policy.encode_observation(inputs, state=state)
        if chunk > 0:
            check_calls("write_observation")
            check_caches("write_observation", state)
        else:
            check("prompt_embeds", torch.cat([server.prompt_embeds, server.negative_prompt_embeds]), state.prompt)

        torch.manual_seed(args.seed + chunk)
        ref_actions = server.infer(dict(obs=obs, prompt=task))["action"]  # [7, F, N]
        if chunk == 0:
            check("init_latent", server.init_latent, state.init_latent)
        torch.manual_seed(args.seed + chunk)
        out = policy.sample_actions(state)
        state = out.state
        check_calls("chunk")
        check_caches("chunk", state)
        check("actions", torch.from_numpy(ref_actions), torch.from_numpy(state.actions))
        prev_ref_actions = ref_actions
        print(f"chunk {chunk}: {sum(report['calls'][-1]['checks'].values())}/{len(report['calls'][-1]['checks'])} "
              f"identical; first actions {ref_actions[:, 1 if chunk == 0 else 0, 0]}", flush=True)  # fmt: skip

    report["parity"] = ok
    Path(args.out).write_text(json.dumps(report, indent=1) + "\n")
    print("PARITY_PASS" if ok else "PARITY_FAIL")


if __name__ == "__main__":
    main()
