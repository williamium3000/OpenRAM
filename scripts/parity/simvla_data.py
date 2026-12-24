"""SimVLA data parity (docs/models/simvla.md): our `openram.data.libero_hdf5.LiberoHdf5Dataset` vs SimVLA's
`LiberoHDF5Handler` (datasets/domain_handler/libero_hdf5.py @32700d0, its frames before the image transform, with
`action_slice`; its frames passed through as uint8) on the original LIBERO hdf5: per sampled demo, every sample frame's two uint8 views, the float32 state,
the float32 action chunk and the task identical; sample counts equal per demo. CPU, envs/simvla_ref:
  OPENRAM_ROOT=~/openram PYTHONPATH=. ~/openram/envs/simvla_ref/bin/python scripts/parity/simvla_data.py [demos]
"""

import os
import random
import sys
from pathlib import Path

import numpy as np
import torch

OPENRAM = Path(os.path.expanduser("~/openram"))
REF = OPENRAM / "third_party/SimVLA/32700d0"
DATA = OPENRAM / "data/LIBERO-datasets"


def main(n: int = 40) -> int:
    sys.path.insert(0, str(REF))
    from datasets.domain_handler.libero_hdf5 import LiberoHDF5Handler  # pyright: ignore[reportMissingImports]
    from datasets.utils import action_slice  # pyright: ignore[reportMissingImports]

    from openram.data.libero_hdf5 import LiberoHdf5Dataset

    ours = LiberoHdf5Dataset(DATA)
    meta = {"datalist": [{"path": str(f), "task": None} for f in ours.files]}
    handler = LiberoHDF5Handler(meta=meta, num_views=3)
    handler.task_names = [None] * len(ours.files)  # filled per file below from their parser
    ok, checked = True, 0
    for d in random.Random(0).sample(range(len(ours.demos)), n):
        f, key, _ = ours.demos[d]
        import h5py  # pyright: ignore[reportMissingImports]

        with h5py.File(ours.files[f], "r") as h:
            task = handler._parse_task_from_filename(str(ours.files[f]))
            ref = list(handler._iter_demo(h["data"][key], task, num_actions=10, training=False,
                                          image_aug=lambda im: torch.from_numpy(np.array(im)),  # the raw uint8 frame
                                          action_mode="libero_joint", lang_aug_map=None))  # fmt: skip
        start, end = int(ours.demo_start[d]), int(ours.demo_start[d + 1])
        same = len(ref) == end - start
        for t, r in enumerate(ref):
            s = ours[start + t]
            action = action_slice(r["abs_trajectory"])["action"]
            same &= all(torch.equal(r["image_input"][j], s[f"observation.images.{c}"][0])
                        for j, c in enumerate(("image", "wrist_image")))  # fmt: skip
            same &= torch.equal(r["proprio"], s["observation.state"][0]) and torch.equal(action, s["action"])
            same &= r["language_instruction"] == s["task"]
        checked += len(ref)
        ok &= same
        if not same:
            print(f"demo {d} ({ours.files[f].name} {key}): DIFFERENT")
    print(f"{n} demos, {checked} sample frames; dataset length {len(ours)} (demos {len(ours.demos)})")
    print("DATA_PARITY_PASS" if ok else "DATA_PARITY_FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(*map(int, sys.argv[1:])))
