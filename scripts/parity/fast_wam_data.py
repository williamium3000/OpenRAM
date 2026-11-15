"""FastWAM data parity: the reference RobotVideoDataset + FastWAMProcessor (LeRobot v2.1 copy, configs/data/
libero_2cam.yaml) vs our LeRobotDataset + `actionkit.data.libero` + FastWAMProcessor (v3 copy), on fixed
(suite, episode, frame) samples. Exit 1 unless every model input is bit-identical.

Two steps, because torchcodec does not load in the fastwam_ref env (and `tokenizers` is missing in the actionkit env):
  source ~/actionkit/env.sh             && python scripts/parity/fast_wam_data.py dump    <data> <out.pt>
  source ~/actionkit/env.sh fastwam_ref && python scripts/parity/fast_wam_data.py compare <data> <out.pt> <stats.json>
`<data>` holds lerobot_v30/<suite>_no_noops_lerobot (v3) and <suite>_no_noops_lerobot (v2.1); `dump` writes our
canonical samples, `compare` runs both processors. `compare` also reports (no pass / fail) the reference LIBERO eval
preprocessing (PIL resize, bf16 scaling) vs ours on a 256x256 stand-in for a simulator render.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import torch

from actionkit.data import libero
from actionkit.data.requirements import DataRequirements
from actionkit.data.schema import strip_targets, validate_sample

# (suite, episode, frame); a negative frame counts from the episode end. Covers episode start / end and padding of
# actions and future frames (-33: none, -32: only the last video frame, -1: everything after t).
SAMPLES = [
    ("libero_spatial", 0, 0),
    ("libero_spatial", 5, 37),
    ("libero_spatial", 20, -1),
    ("libero_object", 3, 50),
    ("libero_object", 11, -20),
    ("libero_object", 40, -33),
    ("libero_goal", 2, 10),
    ("libero_goal", 30, -32),
    ("libero_10", 1, 100),
    ("libero_10", 25, -5),
]
# = FastWAMConfig().data_requirements(), checked in `compare` (actionkit.models.fast_wam needs `tokenizers`).
REQ = DataRequirements(
    fps=None,
    obs_offsets=(0,),
    future_offsets=tuple(range(4, 33, 4)),
    action_horizon=32,
    camera_roles=("image", "wrist_image"),
    needs_language=True,
)


def dump(data: str, out: str) -> None:
    from actionkit.data.lerobot import LeRobotDataset

    records, datasets = [], {}
    for suite, episode, frame in SAMPLES:
        if suite not in datasets:
            root = Path(data) / "lerobot_v30" / f"{suite}_no_noops_lerobot"
            datasets[suite] = LeRobotDataset(root, libero.delta_indices(REQ))
        ds = datasets[suite]
        lengths = ds.episodes["length"]
        assert ds.episodes["episode_index"] == list(range(len(lengths)))
        frame %= lengths[episode]
        item = ds[int(ds.ep_from[episode]) + frame]
        assert (item["episode_index"], item["frame_index"]) == (episode, frame)
        sample = libero.to_canonical(item, REQ)
        validate_sample(sample, requirements=REQ, state_dim=8, action_dim=7, mode="train")
        records.append({"suite": suite, "episode": episode, "frame": frame, "lengths": lengths, "sample": sample})
    torch.save(records, out)
    print(f"wrote {len(records)} samples to {out}")


# Copied from FastWAM experiments/libero/eval_libero_single.py (importing it needs the LIBERO simulator).
def _center_crop_resize(image, width: int, height: int):
    import numpy as np
    from PIL import Image

    pil_image = Image.fromarray(image)
    src_w, src_h = pil_image.size
    scale = max(width / src_w, height / src_h)
    resized = pil_image.resize((round(src_w * scale), round(src_h * scale)), resample=Image.BILINEAR)
    rw, rh = resized.size
    left = max((rw - width) // 2, 0)
    top = max((rh - height) // 2, 0)
    cropped = resized.crop((left, top, left + width, top + height))
    return np.asarray(cropped, dtype=np.uint8)


def eval_image_diffs(processor, sample, config) -> dict[str, float]:
    """Reference eval image (`_obs_to_model_input`: PIL resize per camera, concat, bf16, * 2 / 255 - 1) vs ours."""
    import numpy as np
    from PIL import Image

    obs = strip_targets(sample)
    views = []
    for cam in config.cameras:
        raw = sample[f"observation.images.{cam}"][0].numpy()
        sim = np.asarray(Image.fromarray(raw).resize((256, 256), resample=Image.BILINEAR))  # a 256x256 render
        views.append(_center_crop_resize(sim, *config.image_size[::-1]))
        obs[f"observation.images.{cam}"] = torch.from_numpy(views[-1])[None]  # the env adapter resizes, as the ref
    rgb = torch.tensor(np.concatenate(views, axis=1)).permute(2, 0, 1)[None]
    ref_fp32 = rgb.float() * (2.0 / 255.0) - 1.0
    ref = rgb.to(torch.bfloat16) * (2.0 / 255.0) - 1.0
    ours = processor([obs], mode="infer")["image"]
    return {
        "eval_image_vs_ref_fp32_order": (ours - ref_fp32).abs().max().item(),
        "eval_image_bf16_vs_ref": (ours.to(torch.bfloat16).float() - ref.float()).abs().max().item(),
        "eval_image_bf16_vs_ref_mean": (ours.to(torch.bfloat16).float() - ref.float()).abs().mean().item(),
    }


@torch.no_grad()
def compare(data: str, dump_path: str, stats_json: str) -> None:
    from fastwam.models.wan22.wan_video_text_encoder import HuggingfaceTokenizer
    from fastwam.utils import misc
    from hydra.utils import instantiate
    from omegaconf import OmegaConf

    from actionkit.models.fast_wam import FastWAMConfig, FastWAMProcessor
    from actionkit.models.fast_wam.convert_fast_wam_checkpoint import released_norm_stats

    config = FastWAMConfig()
    assert config.data_requirements() == REQ
    umt5 = f"{os.environ['DIFFSYNTH_MODEL_BASE_PATH']}/Wan-AI/Wan2.1-T2V-1.3B/google/umt5-xxl"
    stats = released_norm_stats(stats_json, libero.EMBODIMENT)
    processor = FastWAMProcessor(config, stats, tokenizer_file=f"{umt5}/tokenizer.json")
    ref_tokenizer = HuggingfaceTokenizer(umt5, seq_len=config.text_len, clean="whitespace")
    misc.register_work_dir(str(Path(dump_path).parent / "fastwam_ref_work"))  # RobotVideoDataset writes stats here
    cfg = OmegaConf.create(
        {"data": OmegaConf.load(f"{os.environ['AK_ROOT']}/third_party/FastWAM/configs/data/libero_2cam.yaml")}
    )

    datasets, worst, failed = {}, {}, False
    for r in torch.load(dump_path, weights_only=False):
        suite, sample = r["suite"], r["sample"]
        if suite not in datasets:
            datasets[suite] = instantiate(
                cfg.data.train,
                dataset_dirs=[str(Path(data) / f"{suite}_no_noops_lerobot")],
                pretrained_norm_stats=stats_json,
                use_text_embed_cache=False,
                video_backend="pyav",  # what the default (torchcodec) falls back to in this env
            )
        ds = datasets[suite]
        index = ds.lerobot_dataset.episode_data_index
        if (index["to"] - index["from"]).tolist() != r["lengths"]:
            print(f"{suite}: v2.1 and v3 episode lengths differ")
            sys.exit(1)
        ref = ds._get(int(index["from"][r["episode"]]) + r["frame"])  # _get: __getitem__ hides errors
        ours = {k: v[0] for k, v in processor([sample], mode="train").items()}
        ref_ids, ref_mask = ref_tokenizer(ref["prompt"], return_mask=True)
        d = {
            "video": (ours["video"] - ref["video"]).abs().max().item(),
            "proprio": (ours["proprio"] - ref["proprio"][0]).abs().max().item(),
            "action": (ours["action"] - ref["action"]).abs().max().item(),
            "action_is_pad": float(not torch.equal(ours["action_is_pad"], ref["action_is_pad"])),
            "frame_is_pad": float(not torch.equal(ours["frame_is_pad"], ref["image_is_pad"])),
            "prompt": float(config.prompt.format(task=sample["task"]) != ref["prompt"]),
            "text_ids": float(not torch.equal(ours["text_ids"], ref_ids[0])),
            "text_mask": float(not torch.equal(ours["text_mask"], ref_mask[0])),
        }
        failed |= any(v != 0 for v in d.values())
        d |= eval_image_diffs(processor, sample, config)
        where = f"{suite} ep {r['episode']} frame {r['frame']}/{r['lengths'][r['episode']]}"
        pads = f"pad a{int(ref['action_is_pad'].sum())} v{int(ref['image_is_pad'].sum())}"
        print(where, pads, json.dumps({k: f"{v:.3g}" for k, v in d.items()}), flush=True)
        worst = {k: max(v, worst.get(k, 0.0)) for k, v in d.items()}
    print("WORST", json.dumps(worst))
    print("FAIL" if failed else "PASS: model inputs are bit-identical")
    sys.exit(int(failed))


if __name__ == "__main__":
    {"dump": dump, "compare": compare}[sys.argv[1]](*sys.argv[2:])
