"""FastWAM training-init parity (CPU), in the `fastwam_ref` env.

  weights: our `init_policy_from_wan` vs the reference's from-scratch init: its video expert as loaded by
           `load_wan22_ti2v_5b_components` (bf16) and its action backbone as written by
           `scripts/preprocess_action_dit_backbone.py` (run it first, as in the FastWAM README but on CPU:
           `--model-config configs/model/fastwam.yaml --device cpu --dtype bfloat16 --output <backbone.pt>`).
  stats:   `compute_min_max` over the four LIBERO suites (LeRobot v3) vs a released `<ckpt>_dataset_stats.json`.

  python scripts/parity/fast_wam_train_init.py weights <backbone.pt> <report.json>
  python scripts/parity/fast_wam_train_init.py stats <lerobot_v30 dir> <dataset_stats.json> <report.json>
Exit 1 unless every tensor is bit-identical.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import torch

SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")  # the reference's dataset order


def weights(backbone_path: str) -> dict:
    from fastwam.models.wan22.helpers.loader import load_wan22_ti2v_5b_components
    from omegaconf import OmegaConf

    from actionkit.models.fast_wam import FastWAMConfig, FastWAMPolicy
    from actionkit.models.fast_wam.convert_fast_wam_checkpoint import DEFAULT_INIT_PREFIXES, init_policy_from_wan

    models = os.environ["DIFFSYNTH_MODEL_BASE_PATH"]
    policy = FastWAMPolicy(FastWAMConfig())
    init_policy_from_wan(policy, models)
    ours = policy.core.state_dict()

    cfg = OmegaConf.load(f"{os.environ['AK_ROOT']}/third_party/FastWAM/configs/model/fastwam_optional_idm.yaml")
    video_cfg = OmegaConf.to_container(cfg.video_dit_config, resolve=False)
    assert isinstance(video_cfg, dict)
    video_cfg |= {"use_gradient_checkpointing": False, "action_dim": 7}
    ref_video = load_wan22_ti2v_5b_components(
        device="cpu", torch_dtype=torch.bfloat16, dit_config=video_cfg, load_text_encoder=False
    ).dit.state_dict()
    ref_action = torch.load(backbone_path, map_location="cpu")["backbone_state_dict"]

    report = {"mismatched": [], "checked": 0}
    pairs = [(f"video_expert.{k}", v) for k, v in ref_video.items()] + [
        (f"action_expert.{k}", v) for k, v in ref_action.items()
    ]
    for name, ref in pairs:
        report["checked"] += 1
        if ref.dtype != torch.bfloat16 or not torch.equal(ours[name].to(torch.bfloat16), ref):
            report["mismatched"].append(name)
    covered = {name for name, _ in pairs}
    report["not_from_wan"] = sorted(k for k in ours if k not in covered)  # must be exactly the default-init ones
    assert all(f"core.{k}".startswith(DEFAULT_INIT_PREFIXES) for k in report["not_from_wan"])
    return report


def stats(data: str, released: str) -> dict:
    from actionkit.data.stats import compute_min_max
    from actionkit.models.fast_wam.convert_fast_wam_checkpoint import released_norm_stats

    roots = [Path(data) / f"{s}_no_noops_lerobot" for s in SUITES]
    ours = compute_min_max(roots, ["observation.state", "action"])
    ref = released_norm_stats(released, "libero")["libero"]
    report = {"num_frames": sum(json.loads((r / "meta/info.json").read_text())["total_frames"] for r in roots)}
    report["released_num_transition"] = json.loads(Path(released).read_text())["num_transition"]
    for feature, named in ours.items():
        for k, v in named.items():
            report[f"{feature}.{k}.max_abs_diff"] = (v - ref[feature][k]).abs().max().item()
    report["mismatched"] = [k for k, v in report.items() if k.endswith("max_abs_diff") and v != 0]
    return report


def main() -> None:
    cmd, *args, out = sys.argv[1:]
    report = weights(*args) if cmd == "weights" else stats(*args)
    print(json.dumps(report, indent=1))
    Path(out).write_text(json.dumps(report, indent=1))
    sys.exit(1 if report["mismatched"] else 0)


if __name__ == "__main__":
    main()
