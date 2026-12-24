"""π0.5 training-data parity: openpi's `pi05_libero` data pipeline (its LeRobot dataset = the v2.0 PNG original +
`transform_dataset`: repack, `LiberoInputs`, quantile `Normalize`, `ResizeImages(224)`, `TokenizePrompt`,
`PadStatesAndActions(32)`) vs ours (`LiberoOpenpiDataset` on the v3.0 FFV1 copy + `Pi05Processor(mode="train")`), at
fixed frame indices incl. episode ends: images, image masks, prompt tokens / mask, the 32-d normalized actions.
`ref` saves the reference's outputs, in envs/pi05_ref from openpi's root; `ours` compares ours to them, in envs/pi05
(torchcodec, Pillow 13; openpi's env has Pillow 11.2.1 and no torchcodec):
  cd ~/openram/third_party/openpi && HF_LEROBOT_HOME=~/openram/data/lerobot OPENPI_DATA_HOME=~/openram/models \\
      ~/openram/envs/pi05_ref/bin/python ~/openram/repo/scripts/parity/pi05_data.py ref ref.npz [n=200]
  ~/openram/envs/pi05/bin/python scripts/parity/pi05_data.py ours ref.npz
"""

from __future__ import annotations

import dataclasses
import json
import os
import sys
from pathlib import Path

import numpy as np

OPENRAM = Path(os.path.expanduser("~/openram"))
V20 = OPENRAM / "data/lerobot/physical-intelligence/libero"
DATA = OPENRAM / "data/lerobot/physical-intelligence/libero_v30_ffv1"
TOKENIZER = OPENRAM / "models/big_vision/paligemma_tokenizer.json"
SLOTS = ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")


def ref(out: str, n: str = "200") -> None:
    import jax
    from openpi.shared import normalize
    from openpi.training import config as _config
    from openpi.training import data_loader as _data

    cfg = _config.get_config("pi05_libero")
    # the released checkpoint's statistics (pi05_libero's own; our processor's defaults)
    stats = normalize.load(
        OPENRAM / "models/openpi-assets/checkpoints/pi05_libero/assets/physical-intelligence/libero"
    )
    data_config = dataclasses.replace(cfg.data.create(cfg.assets_dirs, cfg.model), norm_stats=stats)
    ds = _data.transform_dataset(
        _data.create_torch_dataset(data_config, cfg.model.action_horizon, cfg.model), data_config
    )
    lines = (V20 / "meta" / "episodes.jsonl").read_text().splitlines()
    lengths = [e["length"] for e in sorted((json.loads(x) for x in lines if x), key=lambda e: e["episode_index"])]
    ends = (np.cumsum(lengths) - 1)[:: max(1, len(lengths) // 20)]
    rng = np.random.default_rng(0)
    indices = sorted({*rng.choice(len(ds), int(n), replace=False).tolist(), *ends.tolist(), *(ends - 3).tolist()})
    rows = [ds[i] for i in indices]
    np.savez_compressed(
        out, indices=np.array(indices), total=len(ds),
        image_0=np.stack([np.asarray(r["image"][SLOTS[0]]) for r in rows]),
        image_1=np.stack([np.asarray(r["image"][SLOTS[1]]) for r in rows]),
        image_masks=np.stack([[bool(r["image_mask"][k]) for k in SLOTS] for r in rows]),
        tokens=np.stack([np.asarray(r["tokenized_prompt"]) for r in rows]),
        token_mask=np.stack([np.asarray(r["tokenized_prompt_mask"]) for r in rows]),
        action=np.stack([np.asarray(r["actions"]).astype(np.float32) for r in rows]),  # the JAX trainer gets float32
    )  # fmt: skip
    print(f"jax backend {jax.default_backend()}; {len(indices)} frames (incl. {len(ends)} episode ends) -> {out}")


def ours(path: str) -> None:
    import PIL

    from openram.data.libero_openpi import LiberoOpenpiDataset
    from openram.models.pi05 import Pi05Config, Pi05Processor

    r = np.load(path)
    config = Pi05Config()
    data = LiberoOpenpiDataset(str(DATA), config.data_requirements())
    processor = Pi05Processor(config, tokenizer_file=TOKENIZER)
    assert len(data) == int(r["total"]), (len(data), int(r["total"]))
    keys = ("image_0", "image_1", "image_masks", "tokens", "token_mask", "action")
    counts, pixels_off = dict.fromkeys(keys, 0), 0
    for j, i in enumerate(r["indices"].tolist()):
        o = processor([data[i]], mode="train")
        for k in keys:
            counts[k] += np.array_equal(o[k][0].numpy(), r[k][j])
        pixels_off += sum(int((o[k][0].numpy() != r[k][j]).sum()) for k in ("image_0", "image_1"))
    print(f"Pillow {PIL.__version__}; {len(r['indices'])} frames")
    for k, v in counts.items():
        print(f"{k:>12}: {v} / {len(r['indices'])} identical")
    print(f"image values differing: {pixels_off} of {r['image_0'].size + r['image_1'].size}")


if __name__ == "__main__":
    {"ref": ref, "ours": ours}[sys.argv[1]](*sys.argv[2:])
