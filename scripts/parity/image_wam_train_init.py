"""ImageWAM training-init parity (CPU), in the `imagewam_ref` env: our `init_policy_from_flux2` vs the reference's
from-scratch init, i.e. its video expert as loaded by `Flux2VideoExpert.from_pretrained` (bf16) and its action expert
as loaded by `ActionDiTFlux2.from_pretrained` (bf16) from the `scripts/flux2/preprocess_action_dit_flux2.py` output.
Run that first, as the reference's `run_train_flux2_klein_imagewam.sh` does (from the ImageWAM repo):
  python scripts/flux2/preprocess_action_dit_flux2.py --model-config configs/model/imagewam_flux2_klein_4b_base.yaml \
    --flux2-src-path $OPENRAM_ROOT/third_party/flux2 --flux2-model-path <klein-base-4b.safetensors> \
    --variant klein-base-4b --action-dim 7 --output <action_dit_flux2_4b_libero_init.pt> --apply-alpha-scaling true

  python scripts/parity/image_wam_train_init.py <action_dit_flux2_4b_libero_init.pt> <report.json>
Exit 1 unless every tensor is bit-identical. (Norm stats: `fast_wam_train_init.py stats` against the released
ImageWAM `dataset_stats.json`, same format.)
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import torch
from imagewam.models.backbones.action_dit_flux2 import ActionDiTFlux2
from imagewam.models.backbones.flux2_video_expert import Flux2VideoExpert
from omegaconf import OmegaConf

from openram.models.image_wam import ImageWAMConfig, ImageWAMPolicy
from openram.models.image_wam.convert_image_wam_checkpoint import (
    DEFAULT_INIT_PREFIXES,
    KLEIN_FILE,
    init_policy_from_flux2,
)


def main() -> None:
    init_file, out = sys.argv[1:]
    torch.set_num_threads(16)  # shared server
    models = os.environ["DIFFSYNTH_MODEL_BASE_PATH"]
    root = f"{os.environ['OPENRAM_ROOT']}/third_party"
    policy = ImageWAMPolicy(ImageWAMConfig())
    init_policy_from_flux2(policy, models)
    ours = policy.core.state_dict()

    video = Flux2VideoExpert.from_pretrained(
        f"{models}/{KLEIN_FILE}", "klein-base-4b", f"{root}/flux2", device="cpu", torch_dtype=torch.bfloat16
    )
    cfg = OmegaConf.load(f"{root}/ImageWAM/configs/model/imagewam_flux2_klein_4b_base.yaml").action_dit_config
    cfg = OmegaConf.to_container(cfg, resolve=False)
    assert isinstance(cfg, dict)
    cfg |= {"action_dim": 7, "use_gradient_checkpointing": False}  # the two interpolations; the others are as here
    action = ActionDiTFlux2.from_pretrained(cfg, init_file, device="cpu", torch_dtype=torch.bfloat16)

    report = {"mismatched": [], "checked": 0}
    pairs = [(f"video_expert.{k}", v) for k, v in video.transformer.state_dict().items()]
    pairs += [(f"action_expert.{k}", v) for k, v in action.state_dict().items()]
    for name, ref in pairs:
        if f"core.{name}".startswith(DEFAULT_INIT_PREFIXES):
            continue  # random in both (the reference does not seed its init)
        report["checked"] += 1
        if ref.dtype != torch.bfloat16 or not torch.equal(ours[name].to(torch.bfloat16), ref):
            report["mismatched"].append(name)
    report["not_checked"] = sorted(k for k in ours if f"core.{k}".startswith(DEFAULT_INIT_PREFIXES))
    report["unmatched_ours"] = sorted(set(ours) - {n for n, _ in pairs} - set(report["not_checked"]))
    payload = torch.load(init_file, map_location="cpu")
    report["init_file"] = {"tensors": len(payload["state_dict"]), **payload["meta"]}
    print(json.dumps(report, indent=1))
    Path(out).write_text(json.dumps(report, indent=1))
    sys.exit(1 if report["mismatched"] or report["unmatched_ours"] else 0)


if __name__ == "__main__":
    main()
