"""The training data of recipes/reconvla_calvin.py as a smaller CALVIN split: every frame of the windows in a boxes file
(scripts/calvin_gaze_crops.py), its npz cut to the arrays `CalvinDataset` reads, unchanged (each written file is read
back and compared array by array, dtype and shape included), plus the language annotations and the boxes.
`CalvinDataset` reads the cut split as the original one (checked at the end on random samples: equal). Skips files
already written (rerunning resumes).
  python scripts/calvin_cut_npz.py <src_split> <dst_split> <boxes.json> <status.json>
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch

KEYS = ("rgb_static", "rgb_gripper", "robot_obs", "rel_actions")  # CalvinDataset's


def frames(split: Path, boxes: dict) -> list[int]:
    ann = np.load(split / "lang_annotations/auto_lang_ann.npy", allow_pickle=True).item()
    return sorted(
        {f for w in boxes for f in range(ann["info"]["indx"][int(w)][0], ann["info"]["indx"][int(w)][1] + 1)}
    )


def cut(job: tuple[Path, Path]) -> int:
    src, dst = job
    if dst.exists():
        return 0
    z = np.load(src)
    arrays = {k: z[k] for k in KEYS}
    tmp = dst.with_name("tmp_" + dst.name)
    np.savez(tmp, **arrays)
    back = np.load(tmp)
    assert sorted(back.files) == sorted(KEYS), (dst, back.files)
    for k, v in arrays.items():
        assert back[k].dtype == v.dtype and back[k].shape == v.shape and np.array_equal(back[k], v), (dst, k)
    os.replace(tmp, dst)
    return 1


def main() -> None:
    src, dst, boxes_file, status = (Path(a) for a in sys.argv[1:5])
    boxes = json.loads(boxes_file.read_text())
    (dst / "lang_annotations").mkdir(parents=True, exist_ok=True)
    shutil.copy2(src / "lang_annotations/auto_lang_ann.npy", dst / "lang_annotations/auto_lang_ann.npy")
    copy = dst.parent / boxes_file.name
    if not (copy.exists() and copy.samefile(boxes_file)):
        shutil.copy2(boxes_file, copy)
    status.parent.mkdir(parents=True, exist_ok=True)
    todo = frames(src, boxes)
    jobs = [(src / f"episode_{f:07d}.npz", dst / f"episode_{f:07d}.npz") for f in todo]
    t0, done = time.time(), 0
    with Pool(32) as pool:
        for i, _ in enumerate(pool.imap_unordered(cut, jobs, chunksize=64), 1):
            done = i
            if i % 5000 == 0 or i == len(jobs):
                status.write_text(json.dumps({"state": "cutting", "files": i, "total": len(jobs),
                                              "elapsed_s": round(time.time() - t0)}) + "\n")  # fmt: skip
    n = sum(1 for _ in dst.glob("episode_*.npz"))
    assert n == len(jobs), (n, len(jobs))
    from openram.data.calvin import CalvinDataset

    a, b = CalvinDataset(src, boxes), CalvinDataset(dst, boxes)
    assert a.items == b.items
    for k in np.random.default_rng(0).choice(len(a), 300, replace=False):
        x, y = a[int(k)], b[int(k)]
        assert x.keys() == y.keys() and all(
            torch.equal(x[f], y[f]) if isinstance(x[f], torch.Tensor) else x[f] == y[f] for f in x
        ), k
    print(f"CUT_DONE {done} files, {n} in {dst}; 300 samples equal to the original split's")


if __name__ == "__main__":
    main()
