"""Cosmos Policy training-data parity (docs/models/cosmos_policy.md): the reference's `LIBERODataset` with the
`cosmos_predict2_2b_480p_libero` arguments on the whole `nvidia/LIBERO-Cosmos-Policy` set vs our `CosmosLiberoDataset`.

- Structure: the epoch's part sizes, and every part's steps as (file, demo, step) in index order (both walk the files
  in `os.walk` order: equal lists mean every index of an epoch is the same step on both sides).
- Samples: N indices per part (evenly spread, plus each part's first / last index and episode ends), the same index
  on both sides (it must locate the same step), Python's and
  torch's RNGs seeded with the index before each item (the world-model / value coin, the augmentation), then through
  each trainer's collation: the reference's `default_collate` of one sample with floats cast to bf16 (its
  `LowPrecisionCallback`), ours `CosmosPolicyProcessor(mode="train")`. Every key bit-identical (bytes, dtype, shape).
- The tables the eval reads (the release's `libero_dataset_statistics.json` / `libero_t5_embeddings.pkl`) against the
  dataset's (`dataset_statistics.json` / `t5_embeddings.pkl`).

  envs/cosmos_ref, from the reference checkout:  python ~/openram/repo/scripts/parity/cosmos_policy_data.py ref OUT
  envs/cosmos_parity, from ~/openram/repo:       PYTHONPATH=. python scripts/parity/cosmos_policy_data.py ours OUT
"""

from __future__ import annotations

import json
import os
import pickle
import random
import sys
from pathlib import Path

import torch

OPENRAM = Path(os.environ.get("OPENRAM_ROOT", Path.home() / "openram"))
DATA = OPENRAM / "data/LIBERO-Cosmos-Policy"
RELEASE = OPENRAM / "models/nvidia/Cosmos-Policy-LIBERO-Predict2-2B"
N = int(os.environ.get("N", 200))  # samples per part
# reference key -> ours
KEYS = {"video": "video", "t5_text_embeddings": "text_embeddings", "actions": "actions", "proprio": "proprio",
        "future_proprio": "future_proprio", "value_function_return": "value", "world_model_sample_mask": "world_model",
        "value_function_sample_mask": "value_sample"}  # fmt: skip


def picks(count: int, ends: list[int]) -> list[int]:
    spread = [round(i * (count - 1) / (N - 1)) for i in range(N)]
    return sorted({0, count - 1, *spread, *ends[: N // 4]})


def ref(out: str) -> None:
    sys.path.insert(0, os.getcwd())
    from cosmos_policy.datasets.dataset_utils import get_hdf5_files
    from cosmos_policy.datasets.libero_dataset import LIBERODataset
    from torch.utils.data import default_collate

    d = LIBERODataset(
        data_dir=str(DATA / "success_only"), t5_text_embeddings_path=str(DATA / "success_only/t5_embeddings.pkl"),
        chunk_size=16, use_image_aug=True, use_wrist_images=True, use_proprio=True, normalize_proprio=True,
        normalize_actions=True, num_duplicates_per_image=4, use_stronger_image_aug=True,
        rollout_data_dir=str(DATA / "all_episodes"), demonstration_sampling_prob=0.5, success_rollout_sampling_prob=0.5,
        return_value_function_returns=True, gamma=0.99,
    )  # fmt: skip
    import h5py

    demos = []  # episode index -> (file, demo key), in the order the reference loaded them
    for file in get_hdf5_files(str(DATA / "success_only")):
        with h5py.File(file, "r") as f:
            demos += [(file, f"data/{k}") for k in sorted(f["data"], key=lambda x: int(x.split("_")[1]))]
    assert len(demos) == d.num_episodes
    rollouts = {i: (m["file_path"], None) for i, m in d.rollout_episode_metadata.items()}
    maps = {"demo": (d._step_to_episode_map, demos), "success": (d._rollout_success_step_to_episode_map, rollouts),
            "failure": (d._rollout_failure_step_to_episode_map, rollouts)}  # fmt: skip
    counts = (d.adjusted_demo_count, d.adjusted_success_rollout_count, d.adjusted_failure_rollout_count)
    parts = {p: [(*eps[e], t) for e, t in (m[i] for i in range(len(m)))] for p, (m, eps) in maps.items()}
    samples, offset = [], 0
    for (part, steps), count in zip(parts.items(), counts, strict=True):
        ends = [i for i in range(min(count, len(steps))) if i + 1 == len(steps) or steps[i + 1][2] == 0]
        for i in picks(count, ends):
            random.seed(offset + i)
            torch.manual_seed(offset + i)
            b = default_collate([d[offset + i]])
            b = {k: v.to(torch.bfloat16) if v.is_floating_point() else v for k, v in b.items() if k in KEYS}
            samples.append({"part": part, "where": steps[i % len(steps)], "seed": offset + i, "batch": b})
        offset += count
    torch.save({"len": len(d), "counts": counts, "parts": parts, "samples": samples}, out)
    print(f"saved {len(samples)} samples, len {len(d)}, counts {counts}")


def ours(out: str) -> None:
    from openram.models.cosmos_policy import CosmosPolicyConfig, CosmosPolicyProcessor
    from openram.models.cosmos_policy.dataset_cosmos_policy import CosmosLiberoDataset

    r = torch.load(out, weights_only=False)
    d = CosmosLiberoDataset(DATA)
    processor = CosmosPolicyProcessor(CosmosPolicyConfig(), text_embeddings={})
    ok = True

    def check(name: str, good: bool) -> None:
        nonlocal ok
        ok &= good
        print(f"{'OK  ' if good else 'FAIL'} {name}", flush=True)

    check(f"len {len(d)} vs {r['len']}", len(d) == r["len"])
    check(f"counts {d.counts} vs {r['counts']}", d.counts == r["counts"])
    where = lambda e, t: (str(d.episodes[e][0]), d.episodes[e][1], t)  # noqa: E731
    for part, steps in d.parts.items():
        ours_steps = [where(e, t) for e, t in steps]
        check(
            f"{part}: {len(steps)} steps, the same (file, demo, step) at every index",
            ours_steps == [tuple(x) for x in r["parts"][part]],
        )
    bad = 0
    for s in r["samples"]:
        part, w, i = s["part"], tuple(s["where"]), s["seed"]  # (the reference's index of the sample)
        found = d.locate(i)
        if (found[0], where(*found[1:])) != (part, w):
            bad += 1
            print(f"FAIL index {i}: ours {found} vs the reference's {part} {w}", flush=True)
        random.seed(s["seed"])
        torch.manual_seed(s["seed"])
        b = processor([d[i]], mode="train")
        for rk, ok_key in KEYS.items():
            a, c = s["batch"][rk].contiguous(), b[ok_key].contiguous()
            a = a.reshape(c.shape) if rk.endswith("mask") or rk == "value_function_return" else a
            if not (
                a.shape == c.shape and a.dtype == c.dtype and torch.equal(a.view(torch.uint8), c.view(torch.uint8))
            ):
                bad += 1
                print(f"FAIL {part} {w} {rk}: {a.dtype}{tuple(a.shape)} vs {c.dtype}{tuple(c.shape)}", flush=True)
    check(f"{len(r['samples'])} samples x {len(KEYS)} keys bit-identical ({bad} mismatches)", bad == 0)
    stats = json.loads((DATA / "success_only/dataset_statistics.json").read_text())
    check(
        "release statistics = the dataset's",
        json.loads((RELEASE / "libero_dataset_statistics.json").read_text()) == stats,
    )
    with open(RELEASE / "libero_t5_embeddings.pkl", "rb") as f:
        release_text = pickle.load(f)
    same = release_text.keys() == d.text.keys() and all(
        torch.equal(release_text[k].reshape(d.text[k].shape), d.text[k]) for k in d.text
    )
    check(f"release T5 table = the dataset's ({len(d.text)} instructions)", same)
    print("DATA_PARITY_PASS" if ok else "DATA_PARITY_FAIL")


if __name__ == "__main__":
    {"ref": ref, "ours": ours}[sys.argv[1]](sys.argv[2])
