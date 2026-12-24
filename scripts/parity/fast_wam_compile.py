"""FastWAM compiled-inference parity: the reference eval runs `infer_action(compile_action_infer=True)` (its LIBERO
default, configs/sim_libero.yaml). Compares, per sample, on the same inputs and noise seed:
  ref compiled vs ref eager; ours eager vs ref eager; ours with the reference's compiled regions vs ref compiled.
Runs in the `fastwam_ref` env (imports both):
  python scripts/parity/fast_wam_compile.py ref --inputs ~/openram/runs/parity/libero_inputs.pt --ref-out X.pt
  python scripts/parity/fast_wam_compile.py ours --inputs ... --ref-out X.pt   (two processes: one model per GPU fits)
"""

from __future__ import annotations

import argparse
import os

import torch
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate

from openram.models.backbone.wan.text_encoder import WanTokenizer
from openram.models.backbone.wan.vae import WanVAE
from openram.models.fast_wam.configuration_fast_wam import FastWAMConfig
from openram.models.fast_wam.convert_fast_wam_checkpoint import released_policy_state_dict
from openram.models.fast_wam.modeling_fast_wam import FastWAMPolicy
from scripts.eval_libero import compile_like_reference

CKPT = os.path.expanduser("~/openram/models/yuanty/fastwam/libero_optional_idm_2cam224.pt")


def max_diff(a: torch.Tensor, b: torch.Tensor) -> float:
    return (a.float() - b.float()).abs().max().item()


def cases(data):
    """Per sample: the reference's image tensor (uint8 -> bf16 -> x * 2/255 - 1), raw state, prompt."""
    from fastwam.datasets.lerobot.robot_video_dataset import DEFAULT_PROMPT

    for i, task in enumerate(data["task"]):
        image = data["image"][i : i + 1].cuda().to(torch.bfloat16) * (2.0 / 255.0) - 1.0
        yield image, data["state"][i : i + 1].float(), DEFAULT_PROMPT.format(task=task)


@torch.no_grad()
def run_ref(data) -> dict[str, list[torch.Tensor]]:
    from fastwam.datasets.lerobot.utils.normalizer import load_dataset_stats_from_json

    with initialize_config_dir(
        config_dir=f"{os.environ['OPENRAM_ROOT']}/third_party/FastWAM/configs", version_base="1.3"
    ):
        cfg = compose("sim_libero.yaml", overrides=["task=libero_optional_idm_2cam224_1e-4"])
    ref = instantiate(cfg.model, model_dtype=torch.bfloat16, device="cuda")
    ref.load_checkpoint(CKPT)
    ref.eval()
    processor = instantiate(cfg.data.train.processor).eval()
    processor.set_normalizer_from_stats(load_dataset_stats_from_json(CKPT.replace(".pt", "_dataset_stats.json")))
    key = processor.shape_meta["state"][0]["key"]
    out: dict[str, list[torch.Tensor]] = {"proprio": [], "ref eager": [], "ref compiled": []}
    for image, state, prompt in cases(data):
        proprio = processor.normalizer.forward(processor.action_state_transform({"state": {key: state}}))["state"][key]
        kw = dict(prompt=prompt, input_image=image, action_horizon=32, proprio=proprio.cuda(), num_inference_steps=10,
                  sigma_shift=1.0, seed=42, action_infer_mode="first_frame")  # fmt: skip
        out["proprio"].append(proprio)
        out["ref eager"].append(ref.infer_action(**kw, compile_action_infer=False)["action"])
        out["ref compiled"].append(ref.infer_action(**kw, compile_action_infer=True)["action"])
    return out


@torch.no_grad()
def run_ours(data, ref_out) -> dict[str, list[torch.Tensor]]:
    models = os.environ["DIFFSYNTH_MODEL_BASE_PATH"]
    config = FastWAMConfig(action_infer_shift=1.0)
    with torch.device("meta"):
        policy = FastWAMPolicy(config)
    policy.vae = WanVAE(config.vae_dim, config.vae_dec_dim)
    policy.load_state_dict(released_policy_state_dict(CKPT, models), strict=True, assign=True)
    policy.to_dtype(torch.bfloat16).to("cuda").eval()
    tok = WanTokenizer(f"{models}/Wan-AI/Wan2.1-T2V-1.3B/google/umt5-xxl/tokenizer.json", config.text_len)
    inputs = []
    for (image, _, prompt), proprio in zip(cases(data), ref_out["proprio"], strict=True):
        ids, mask = tok([prompt])
        inputs.append({"image": image, "proprio": proprio.cuda(), "text_ids": ids.cuda(), "text_mask": mask.cuda()})
    out: dict[str, list[torch.Tensor]] = {"ours eager": [], "ours compiled": []}
    for name in out:
        if name == "ours compiled":
            compile_like_reference(policy.core)
        for x in inputs:
            out[name].append(policy.predict_action(x, generator=torch.Generator().manual_seed(42)).actions[0].cpu())
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("side", choices=["ref", "ours"])
    ap.add_argument("--inputs", required=True)
    ap.add_argument("--ref-out", required=True, help="written by `ref`, read by `ours`")
    args = ap.parse_args()
    data = torch.load(args.inputs)
    if args.side == "ref":
        torch.save(run_ref(data), args.ref_out)
        return
    out = torch.load(args.ref_out) | run_ours(data, torch.load(args.ref_out))
    for a, b in [("ref compiled", "ref eager"), ("ours eager", "ref eager"), ("ours compiled", "ref compiled")]:
        d = [max_diff(x, y) for x, y in zip(out[a], out[b], strict=True)]
        print(f"{a} vs {b}: max {max(d):.3g}, bit-equal {sum(x == 0 for x in d)}/{len(d)}", flush=True)


if __name__ == "__main__":
    main()
