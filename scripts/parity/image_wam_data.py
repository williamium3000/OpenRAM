"""ImageWAM data parity: the reference training data pipeline (RobotVideoDataset over the four LIBERO suites,
configs/data/libero_omnigen2_pair.yaml, LeRobot v2.1 copy, released `dataset_stats.json`) vs ours
(`recipes/image_wam_libero.py`: LeRobotDataset + `actionkit.data.libero` per suite, concatenated, + ImageWAMProcessor,
v3 copy). Exit 1 unless every check is bit-identical:
  1. samples: at fixed (suite, episode, frame), incl. padded actions / target frame, our sample at the same global
     index as the reference's: current / target image, proprio, actions and pads, prompt; augmentation off.
  2. augmentation: the same samples with `VideoAugmentation` on (p = 0.65), each under several seeds of the global
     torch RNG set right before the reference `_get` and our processor call.
  3. order: the reference sampler (`ResumableEpochSampler`, batch 10 per rank, behind accelerate's
     `BatchSamplerShard` for 8 processes) vs our `ResumableSampler`, every step of epochs 0 and 1 on every rank.

Two steps, because torchcodec does not load in the imagewam_ref env:
  source ~/actionkit/env.sh              && python scripts/parity/image_wam_data.py dump    <data> <out.pt>
  source ~/actionkit/env.sh imagewam_ref && python scripts/parity/image_wam_data.py compare <data> <out.pt> <stats.json>
`<data>` holds lerobot_v30/<suite>_no_noops_lerobot (v3) and <suite>_no_noops_lerobot (v2.1).
"""

from __future__ import annotations

import dataclasses
import json
import os
import sys
from pathlib import Path

import torch

from actionkit.data import libero
from actionkit.data.requirements import DataRequirements
from actionkit.data.schema import validate_sample

SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")  # the reference's order
# (suite, episode, frame); a negative frame counts from the episode end. -17: nothing padded, -16: only the target
# frame t + 16, -1: the target frame and every action after t.
SAMPLES = [
    ("libero_spatial", 0, 0),
    ("libero_spatial", 5, 37),
    ("libero_spatial", 20, -1),
    ("libero_object", 3, 50),
    ("libero_object", 11, -17),
    ("libero_object", 40, -16),
    ("libero_goal", 2, 10),
    ("libero_goal", 30, -9),
    ("libero_10", 1, 100),
    ("libero_10", 25, -5),
]
SEEDS = range(8)
# = ImageWAMConfig().data_requirements(), checked in `compare` (actionkit.models.image_wam needs `tokenizers`).
REQ = DataRequirements(
    fps=None,
    obs_offsets=(0,),
    future_offsets=(16,),
    action_horizon=16,
    camera_roles=("image", "wrist_image"),
    needs_language=True,
)


def dump(data: str, out: str) -> None:
    from actionkit.data.lerobot import LeRobotDataset

    records, offset, n = [], {}, 0
    datasets = {s: LeRobotDataset(Path(data) / "lerobot_v30" / f"{s}_no_noops_lerobot", libero.delta_indices(REQ))
                for s in SUITES}  # fmt: skip
    for s, ds in datasets.items():  # global index = index into the ConcatDataset over SUITES
        offset[s], n = n, n + len(ds)
    for suite, episode, frame in SAMPLES:
        ds = datasets[suite]
        lengths = ds.episodes["length"]
        assert ds.episodes["episode_index"] == list(range(len(lengths)))
        frame %= lengths[episode]
        item = ds[int(ds.ep_from[episode]) + frame]
        assert (item["episode_index"], item["frame_index"]) == (episode, frame)
        sample = libero.to_canonical(item, REQ)
        validate_sample(sample, requirements=REQ, state_dim=8, action_dim=7, mode="train")
        index = offset[suite] + int(ds.ep_from[episode]) + frame
        records.append({"suite": suite, "episode": episode, "frame": frame, "index": index, "sample": sample})
    torch.save({"records": records, "num_samples": n}, out)
    print(f"wrote {len(records)} samples to {out}")


def order(n: int) -> dict:
    """Every step of epochs 0 and 1 on each of 8 ranks: the reference sampler behind accelerate vs ours."""
    from accelerate.data_loader import BatchSamplerShard
    from imagewam.utils.samplers import ResumableEpochSampler
    from torch.utils.data import BatchSampler

    from actionkit.trainer.sampler import ResumableSampler

    batch, world, report = 10, 8, {"steps_per_epoch": None, "mismatched_ranks": []}
    sampler = ResumableEpochSampler(range(n), seed=42, batch_size=batch, num_processes=world)
    for epoch in (0, 1):
        sampler.set_epoch(epoch)
        for rank in range(world):
            shard = BatchSamplerShard(BatchSampler(sampler, batch, drop_last=False), world, rank, even_batches=True)
            ref = [i for b in shard for i in b]
            ours = ResumableSampler(n, seed=42, batch_size=batch, rank=rank, world_size=world)
            ours.start_step = epoch * ours.steps_per_epoch
            report["steps_per_epoch"] = ours.steps_per_epoch
            if list(ours) != ref:
                report["mismatched_ranks"].append((epoch, rank))
    return report


@torch.no_grad()
def compare(data: str, dump_path: str, stats_json: str) -> None:
    from hydra.utils import instantiate
    from imagewam.utils import misc
    from omegaconf import OmegaConf

    from actionkit.models.image_wam import ImageWAMConfig, ImageWAMProcessor
    from actionkit.models.image_wam.convert_image_wam_checkpoint import released_norm_stats

    config = ImageWAMConfig()
    assert config.data_requirements() == REQ
    stats = released_norm_stats(stats_json, libero.EMBODIMENT)
    tokenizer = f"{os.environ['DIFFSYNTH_MODEL_BASE_PATH']}/Qwen/Qwen3-4B/tokenizer.json"
    plain = ImageWAMProcessor(dataclasses.replace(config, augment_p=0.0), stats, tokenizer_file=tokenizer)
    augmenting = ImageWAMProcessor(config, stats, tokenizer_file=tokenizer)
    misc.register_work_dir(str(Path(dump_path).parent / "imagewam_ref_work"))  # RobotVideoDataset writes stats here
    data_cfg = f"{os.environ['AK_ROOT']}/third_party/ImageWAM/configs/data/libero_omnigen2_pair.yaml"
    cfg = OmegaConf.create({"data": OmegaConf.load(data_cfg)})
    ds = instantiate(
        cfg.data.train,
        dataset_dirs=[str(Path(data) / f"{s}_no_noops_lerobot") for s in SUITES],
        pretrained_norm_stats=stats_json,
        qwen_text_cache_dir=None,
    )
    for d in ds.lerobot_dataset.multi_dataset._datasets:
        d.video_backend = "pyav"  # what torchcodec (it does not load in this env) falls back to
    augmentation = ds.video_augmentation
    assert augmentation is not None and augmentation.p == config.augment_p

    dumped = torch.load(dump_path, weights_only=False)
    report: dict = {"num_samples": {"ours": dumped["num_samples"], "reference": len(ds)}}
    worst, failed, augmented = {}, report["num_samples"]["ours"] != len(ds), 0
    for r in dumped["records"]:
        sample = r["sample"]
        ds.video_augmentation = None
        ref = ds._get(r["index"])  # _get: __getitem__ hides errors
        ours = {k: v[0] for k, v in plain([sample], mode="train").items()}
        d = {
            "image": (ours["image"] - ref["video"][:, 0]).abs().max().item(),
            "target_image": (ours["target_image"] - ref["video"][:, 1]).abs().max().item(),
            "proprio": (ours["proprio"] - ref["proprio"][0]).abs().max().item(),
            "action": (ours["action"] - ref["action"]).abs().max().item(),
            "action_is_pad": float(not torch.equal(ours["action_is_pad"], ref["action_is_pad"])),
            "action_dim_is_pad": float(not torch.equal(ours["action_dim_is_pad"], ref["action_dim_is_pad"])),
            "image_is_pad": float(
                not torch.equal(
                    torch.cat([sample["observation.is_pad"], sample["future.is_pad"]]), ref["image_is_pad"]
                )
            ),
            "prompt": float(config.prompt.format(task=sample["task"]) != ref["prompt"]),
        }
        ds.video_augmentation = augmentation
        for seed in SEEDS:
            torch.manual_seed(seed)
            ref_aug = ds._get(r["index"])["video"]
            torch.manual_seed(seed)
            ours_aug = augmenting([sample], mode="train")
            augmented += not torch.equal(ref_aug, ref["video"])
            diff = max(
                (ours_aug[k][0] - ref_aug[:, i]).abs().max().item() for i, k in enumerate(("image", "target_image"))
            )
            d["augmented"] = max(d.get("augmented", 0.0), diff)
        failed |= any(v != 0 for v in d.values())
        where = f"#{r['index']} {r['suite']} ep {r['episode']} frame {r['frame']}"
        pads = f"pad a{int(ref['action_is_pad'].sum())} v{int(ref['image_is_pad'].sum())}"
        print(where, pads, json.dumps({k: f"{v:.3g}" for k, v in d.items()}), flush=True)
        worst = {k: max(v, worst.get(k, 0.0)) for k, v in d.items()}
    report["worst"] = worst
    report["augmented_draws"] = f"{augmented} / {len(SEEDS) * len(dumped['records'])}"
    report["order"] = order(len(ds))
    failed |= bool(report["order"]["mismatched_ranks"])
    print(json.dumps(report, indent=1))
    print("FAIL" if failed else "PASS: samples, augmentation and order are bit-identical")
    sys.exit(int(failed))


if __name__ == "__main__":
    {"dump": dump, "compare": compare}[sys.argv[1]](*sys.argv[2:])
