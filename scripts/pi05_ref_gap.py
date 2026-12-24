"""Open-loop gap between openpi's two pi0.5 implementations (docs/models/pi05.md, "JAX vs the PyTorch port").

The released `pi05_libero` (JAX, bf16 serving) and its PyTorch conversion (eager: `pytorch_compile_mode=None`) get
the same LIBERO dataset frames (`physical-intelligence/libero`, prepared as the LIBERO client prepares env frames:
PIL-bilinear 224²) and the same noise, through openpi's own `Policy.infer`. Reports per-frame max |Δ| between the
two (unnormalized actions [10, 7]), each one's run-to-run repeatability, and each one's MSE to the dataset actions.
Run in envs/pi05_ref on one GPU, from openpi's root (scripts/setup_pi05_ref.sh):
    CUDA_VISIBLE_DEVICES=2 XLA_PYTHON_CLIENT_PREALLOCATE=false OPENPI_DATA_HOME=~/openram/models \\
        python ~/openram/repo/scripts/pi05_ref_gap.py --out ~/openram/runs/pi05_gap/gap.json
"""

import argparse
import dataclasses
import io
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download
from openpi.policies import policy_config
from openpi.training import config as _config
from openpi_client import image_tools
from PIL import Image

CKPTS = os.path.expanduser("~/openram/models/openpi-assets/checkpoints")
REPO, REV = "physical-intelligence/libero", "a4336d589d589045d1c56423ffdf3b88a0e19b1f"


def frames(episodes: list[int], stride: int):
    meta = Path(hf_hub_download(REPO, "meta/tasks.jsonl", repo_type="dataset", revision=REV)).read_text()
    tasks = {t["task_index"]: t["task"] for t in (json.loads(x) for x in meta.splitlines() if x)}
    for ep in episodes:
        name = f"data/chunk-{ep // 1000:03d}/episode_{ep:06d}.parquet"
        df = pd.read_parquet(hf_hub_download(REPO, name, repo_type="dataset", revision=REV))
        for i in range(0, len(df) - 10, stride):
            row = df.iloc[i]

            def img(col, row=row):
                im = np.asarray(Image.open(io.BytesIO(row[col]["bytes"])).convert("RGB"))
                return image_tools.convert_to_uint8(image_tools.resize_with_pad(im, 224, 224))

            obs = {
                "observation/image": img("image"),
                "observation/wrist_image": img("wrist_image"),
                "observation/state": np.asarray(row["state"], dtype=np.float32),
                "prompt": tasks[int(row["task_index"])],
            }
            yield ep, i, obs, np.stack(df["actions"].iloc[i : i + 10].to_numpy())


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--episodes", type=int, nargs="+", default=[0, 450, 900, 1350])
    p.add_argument("--stride", type=int, default=25)
    p.add_argument("--out", required=True)
    args = p.parse_args()

    cfg = _config.get_config("pi05_libero")
    jax_policy = policy_config.create_trained_policy(cfg, f"{CKPTS}/pi05_libero")
    eager = dataclasses.replace(cfg, model=dataclasses.replace(cfg.model, pytorch_compile_mode=None))
    pt_policy = policy_config.create_trained_policy(eager, f"{CKPTS}/pi05_libero_pytorch", pytorch_device="cuda")

    rows = []
    for k, (ep, i, obs, gt) in enumerate(frames(args.episodes, args.stride)):
        noise = np.random.default_rng(k).standard_normal((10, 32), dtype=np.float32)
        a = [jax_policy.infer(dict(obs), noise=noise)["actions"] for _ in range(2)]
        b = [pt_policy.infer(dict(obs), noise=noise)["actions"] for _ in range(2)]
        rows.append({
            "episode": ep, "frame": i,
            "jax_vs_pt_max": float(np.abs(a[0] - b[0]).max()), "jax_vs_pt_mean": float(np.abs(a[0] - b[0]).mean()),
            "jax_repeat_max": float(np.abs(a[0] - a[1]).max()), "pt_repeat_max": float(np.abs(b[0] - b[1]).max()),
            "jax_mse_gt": float(((a[0] - gt) ** 2).mean()), "pt_mse_gt": float(((b[0] - gt) ** 2).mean()),
        })  # fmt: skip
        print(rows[-1], flush=True)
    summary = {k: float(np.mean([r[k] for r in rows])) for k in rows[0] if k not in ("episode", "frame")}
    summary["jax_vs_pt_max_over_frames"] = max(r["jax_vs_pt_max"] for r in rows)
    summary["frames"] = len(rows)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({"summary": summary, "rows": rows}, indent=1))
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
