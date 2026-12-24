"""LeWM data parity (CPU, in envs/lewm_ref with PYTHONPATH=~/openram/repo): our reader + processor vs le-wm's
training data path, per env (stable-worldmodel 0.0.6 `HDF5Dataset` + le-wm's `get_img_preprocessor` / `get_column_normalizer`
transforms) and its planning normalizer (sklearn `StandardScaler`), all exact:
- the number of windows and the training subset (`spt.data.random_split`, seed 3072);
- the four action statistics;
- pixels [4, 3, 224, 224] and action blocks [4, 5 x action dim] of windows at fixed and random indices (episode starts / ends).
  STABLEWM_HOME=~/openram/data/lewm python scripts/parity/lewm_data.py <model_dir> [name=pusht_expert_train] [n=64]
(name: a key of KEYS; model_dir: the env's converted checkpoint, for its statistics)
"""

import json
import os
import sys
from pathlib import Path

import numpy as np
import stable_pretraining as spt
import stable_worldmodel as swm
import torch
from sklearn import preprocessing
from utils import get_column_normalizer, get_img_preprocessor  # le-wm's utils.py

from openram.data.lewm import LeWMDataset, action_stats, train_split
from openram.models.lewm import LeWMConfig, LeWMProcessor

KEYS = {  # le-wm config/train/data/*.yaml keys_to_load (pusht, tworoom, dmc, ogb)
    "pusht_expert_train": ["pixels", "action", "proprio", "state"],
    "tworoom": ["pixels", "action", "proprio"],
    "reacher": ["pixels", "action", "observation"],
    "ogbench/cube_single_expert": ["pixels", "action", "observation"],
}


def main(model_dir: str, name: str = "pusht_expert_train", n: str = "64") -> None:
    config = LeWMConfig.from_pretrained(model_dir)
    keys = KEYS[name]
    ref = swm.data.HDF5Dataset(name, num_steps=4, frameskip=5, keys_to_load=keys, keys_to_cache=keys[1:])
    transforms = [get_img_preprocessor(source="pixels", target="pixels", img_size=224)]
    transforms += [get_column_normalizer(ref, col, col) for col in keys[1:]]
    ref.transform = spt.data.transforms.Compose(*transforms)
    path = Path(os.environ["STABLEWM_HOME"]) / f"{name}.h5"
    ours = LeWMDataset(path, config.data_requirements())
    processor = LeWMProcessor(config)
    out: dict = {"windows": [len(ref), len(ours)]}

    gen = torch.Generator().manual_seed(3072)
    subset = spt.data.random_split(ref, lengths=[0.9, 1 - 0.9], generator=gen)[0]
    out["train_subset_identical"] = list(subset.indices) == train_split(len(ours), 3072)

    stats = action_stats(path)
    col = ref.get_col_data("action")
    col = col[~np.isnan(col).any(axis=1)]
    t = torch.from_numpy(np.array(col))
    scaler = preprocessing.StandardScaler().fit(col)
    want = {"action_mean": t.mean(0).tolist(), "action_std": t.std(0).tolist(),
            "plan_action_mean": scaler.mean_.tolist(), "plan_action_scale": scaler.scale_.tolist()}  # fmt: skip
    out["stats_identical"] = {k: list(stats[k]) == want[k] == list(getattr(config, k)) for k in want}

    g = np.random.default_rng(0)
    idx = [0, 1, len(ours) - 1, *g.choice(len(ours), int(n) - 3, replace=False).tolist()]
    same = {"pixels": 0, "action": 0}
    for i in idx:
        r = ref[i]
        mine = processor([ours[i]], mode="train")
        r_action = torch.nan_to_num(r["action"], 0.0)
        same["pixels"] += torch.equal(mine["pixels"][0], r["pixels"].as_subclass(torch.Tensor))
        same["action"] += torch.equal(mine["action"][0], r_action)
    out["windows_identical"] = {k: f"{v}/{len(idx)}" for k, v in same.items()}
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:])
