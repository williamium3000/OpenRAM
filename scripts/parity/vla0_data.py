"""VLA-0 training data parity: `physical-intelligence/libero` read by `openram.data.libero_openpi` (`LeRobotDataset`
on its v3.0 FFV1 copy) + `VLA0Processor` vs the reference's loader on the v2.0 PNG original (LeRobot 0.1.0
`LeRobotRV` + RoboVerse `Image_Unifier`, the released config `img_libero_aug.yaml` + `IMAGE.crop_img:0.875:IMAGE.img_size:224:IMAGE.cam_list:('3p1','3p2')`).

At fixed frames (episode starts / ends included): the raw camera values (uint8 vs the reference's float `x * 255`),
the instruction, the 8-step action targets (edge-padded past the episode end), and the augmented 224x224 crops (random
crop per camera + one ColorJitter draw, uint8) under the same torch seed per frame. All exact.
  ref:     cd ~/openram/third_party/vla0 && HF_DATASETS_CACHE=~/openram/cache/hf_datasets \\
             ~/openram/envs/vla0_ref/bin/sim-python ~/openram/repo/scripts/parity/vla0_data.py ref ref.pt
  ours:    python scripts/parity/vla0_data.py ours ours.pt
  compare: python scripts/parity/vla0_data.py compare ref.pt ours.pt
"""

import json
import os
import sys
from pathlib import Path

import torch

ROOT = os.path.expanduser("~/openram/data/lerobot/physical-intelligence/libero")  # v2.0: the frame choice
V30 = os.path.expanduser("~/openram/data/lerobot/physical-intelligence/libero_v30_ffv1")
SEED = 1000


def frames() -> list[int]:
    lines = Path(f"{ROOT}/meta/episodes.jsonl").read_text().splitlines()
    lengths = [json.loads(x)["length"] for x in lines if x]
    ends = torch.tensor(lengths).cumsum(0).tolist()
    picked = [0, 1, 5, 1000, 50000, 150000, 273464]
    for e in (0, 17, 400, 900, 1692):  # the last 3 frames of a few episodes (padded action steps) and the next start
        picked += [ends[e] - 3, ends[e] - 1, ends[e] % ends[-1]]
    return sorted(set(picked))


def ref(out: str) -> None:
    import roboverse

    ds = roboverse.get_unified_dataset(
        cfg_path="libs/RoboVerse/roboverse/configs/img_libero_aug.yaml",
        cfg_opts="IMAGE.crop_img:0.875:IMAGE.img_size:224:IMAGE.cam_list:('3p1','3p2')",
    )
    lerobot = ds.datasets["lerobot"]
    rows = {}
    for i in frames():
        raw = lerobot[i]  # before the unifier's crop / jitter
        torch.manual_seed(SEED + i)
        aug = ds[i]
        rows[i] = {
            "raw": torch.from_numpy(raw["rgb"]),  # [1, 2, 256, 256, 3] float, = decoded / 255 * 255
            "aug": torch.from_numpy(aug["rgb"]),  # [1, 2, 224, 224, 3] uint8
            "instr": aug["instr"],
            "actions": torch.as_tensor(aug["out_ori_act"]),
        }
    torch.save(rows, out)


def ours(out: str) -> None:
    from openram.data.libero_openpi import LiberoOpenpiDataset
    from openram.models.vla0.configuration_vla0 import VLA0Config
    from openram.models.vla0.processing_vla0 import VLA0Processor

    config = VLA0Config()
    data = LiberoOpenpiDataset(V30, config.data_requirements())
    processor = VLA0Processor(config, tokenizer_file=os.path.expanduser(
        "~/openram/models/ankgoyal/vla0-libero/model_last/tokenizer.json"))  # fmt: skip
    rows = {}
    for i in frames():
        s = data[i]
        torch.manual_seed(SEED + i)
        tile = processor.tile(s, train=True)  # [224, 448, 3]
        rows[i] = {
            "raw": torch.stack([s[f"observation.images.{c}"] for c in config.cameras], dim=1),  # [1, 2, 256, 256, 3]
            "aug": torch.stack(tile.split(config.crop_size, dim=1))[None],
            "instr": s["task"],
            "actions": processor.target_actions(s),
        }
    torch.save(rows, out)


def compare(a: str, b: str) -> None:
    r, o = torch.load(a), torch.load(b)
    counts = {k: 0 for k in ("raw", "aug", "instr", "actions")}
    for i in r:
        counts["raw"] += torch.equal(r[i]["raw"], o[i]["raw"].float())
        counts["aug"] += torch.equal(r[i]["aug"], o[i]["aug"])
        counts["instr"] += r[i]["instr"] == o[i]["instr"]
        counts["actions"] += torch.equal(r[i]["actions"].float(), o[i]["actions"])
    print(f"frames {len(r)}: identical {counts}")


if __name__ == "__main__":
    {"ref": ref, "ours": ours, "compare": compare}[sys.argv[1]](*sys.argv[2:])
