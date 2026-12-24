"""Compare a reference VLA-0 LIBERO eval run (scripts/vla0_ref_smoke.sh) with the authors' shipped run of the same
checkpoint (HF ankgoyal/vla0-libero @6c62a51, model_last.pth_ah_1_ens_pred_8_eval_libero/), episode by episode.

Per episode: outcome (from the file names), policy steps (= video frames: the eval appends one agentview frame per env
step after the 10 settle steps), mp4 sha256 (both sides write with imageio-ffmpeg 0.4.7 at fps 10, so identical frames
give identical bytes), the first frame whose decoded pixels differ and the mean |diff| there, and our wall time per
episode (from the outcome json mtimes; the first episode of a task includes model loading and compilation). Shipped
videos of the compared episodes are downloaded into <run_dir>/shipped. Run on the server in envs/vla0_ref:
  HF_HUB_DISABLE_XET=1 ~/openram/envs/vla0_ref/bin/python scripts/vla0_ref_compare.py ~/openram/runs/vla0_smoke_a [...]
"""

import glob
import hashlib
import json
import os
import re
import sys
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from huggingface_hub import hf_hub_download, list_repo_files

REPO, REV = "ankgoyal/vla0-libero", "6c62a511ad56042b2b3ea0a90c4def33e1ea3b96"
EVAL = "model_last.pth_ah_1_ens_pred_8_eval_libero"
NAME = re.compile(r"run(\d+)__(success|failure)__(.*)\.mp4$")


def frames(path):
    return np.stack(list(imageio.mimread(path, memtest=False)))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def shipped(run_dir, suite, task, i, listing):
    for path in listing:
        m = NAME.search(path)
        if path.startswith(f"{EVAL}/{suite}/{task}/") and m and int(m[1]) == i:
            return m[2], hf_hub_download(REPO, path, revision=REV, local_dir=f"{run_dir}/shipped")
    raise FileNotFoundError(f"{suite}/{task}/run{i}")


def main():
    listing = [f for f in list_repo_files(REPO, revision=REV) if f.startswith(EVAL) and f.endswith(".mp4")]
    rows = []
    for run_dir in sys.argv[1:]:
        for task_dir in sorted(glob.glob(f"{run_dir}/ckpt/{EVAL}/*/*")):
            suite, task = task_dir.split("/")[-2:]
            ends = {
                int(NAME.search(js[:-5] + ".mp4")[1]): os.path.getmtime(js)
                for js in glob.glob(f"{task_dir}/run*.json")
            }
            prev = int(re.search(rf"start {suite} {task} (\d+)", Path(f"{run_dir}/train.log").read_text())[1])
            for mp4 in sorted(glob.glob(f"{task_dir}/run*.mp4"), key=lambda p: int(NAME.search(p)[1])):
                i, outcome = int(NAME.search(mp4)[1]), NAME.search(mp4)[2]
                ref_outcome, ref_mp4 = shipped(run_dir, suite, task, i, listing)
                a, b = frames(mp4), frames(ref_mp4)
                n = min(len(a), len(b))
                diff = np.abs(a[:n].astype(np.int16) - b[:n].astype(np.int16)).reshape(n, -1).mean(1)
                first = int(np.argmax(diff > 0)) if (diff > 0).any() else None
                rows.append(
                    {
                        "suite": suite,
                        "task": task,
                        "episode": i,
                        "outcome": outcome,
                        "shipped_outcome": ref_outcome,
                        "steps": len(a),
                        "shipped_steps": len(b),
                        "sha_equal": sha(mp4) == sha(ref_mp4),
                        "first_diff_frame": first,
                        "diff_at_first": None if first is None else float(diff[first]),
                        "diff_last_common": float(diff[n - 1]),
                        "wall_s": round(ends[i] - prev, 1),
                    }
                )
                prev = ends[i]
    for r in rows:
        print(json.dumps(r))
    same = sum(r["outcome"] == r["shipped_outcome"] for r in rows)
    same_steps = sum(r["outcome"] == r["shipped_outcome"] and r["steps"] == r["shipped_steps"] for r in rows)
    print(
        f"episodes {len(rows)}: same outcome {same}, same outcome and steps {same_steps}, "
        f"identical mp4 {sum(r['sha_equal'] for r in rows)}, "
        f"success ours {sum(r['outcome'] == 'success' for r in rows)} / shipped "
        f"{sum(r['shipped_outcome'] == 'success' for r in rows)}"
    )
    Path(f"{sys.argv[1]}/compare.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
