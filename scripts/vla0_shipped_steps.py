"""Policy steps per episode of the authors' shipped VLA-0 LIBERO run (HF ankgoyal/vla0-libero @6c62a51,
<eval_dir>/<suite>/<task>/run<i>__<outcome>__*.mp4: one frame per policy step), for the eval cost estimate.
Downloads the ~240 MB of videos into <out>/ on the server (missing files only). Run in envs/vla0_ref
with ~/openram/env.sh sourced (HF_ENDPOINT), e.g.
  scripts/run.sh <host> vla0_shipped ~/openram/envs/vla0_ref/bin/python scripts/vla0_shipped_steps.py ~/openram/runs/vla0_shipped
Writes <out>/steps.json ([suite, task, episode, outcome, steps]) and prints per-suite totals.
"""

import json
import os
import re
import subprocess
import sys
import urllib.parse
from collections import defaultdict
from pathlib import Path

import imageio.v2 as imageio
from huggingface_hub import list_repo_files

REPO, REV = "ankgoyal/vla0-libero", "6c62a511ad56042b2b3ea0a90c4def33e1ea3b96"
out = Path(sys.argv[1])
eval_dir = sys.argv[2] if len(sys.argv) > 2 else "model_last.pth_ah_1_ens_pred_8_eval_libero"
# Plain resolve URLs, one at a time: hf-mirror rate-limits API calls (10k / 5 min per IP, shared with other jobs) and
# its /api/resolve-cache path (used by hf_hub_download) returned 503s for these files.
for path in list_repo_files(REPO, revision=REV):
    dst = out / path
    if path.startswith(f"{eval_dir}/") and path.endswith(".mp4") and not dst.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        url = f"{os.environ['HF_ENDPOINT']}/{REPO}/resolve/{REV}/{urllib.parse.quote(path)}"
        subprocess.run(["curl", "-fsSL", "--retry", "5", "-o", f"{dst}.part", url], check=True)
        os.rename(f"{dst}.part", dst)
rows = []
for mp4 in sorted((out / eval_dir).glob("*/*/*.mp4")):
    m = re.match(r"run(\d+)__(success|failure)__", mp4.name)
    assert m, mp4
    reader = imageio.get_reader(mp4)
    rows.append([mp4.parent.parent.name, mp4.parent.name, int(m[1]), m[2], reader.count_frames()])
    reader.close()
(out / "steps.json").write_text(json.dumps(rows))
tot = defaultdict(lambda: [0, 0, 0])
for suite, _, _, outcome, n in rows:
    tot[suite][0] += 1
    tot[suite][1] += n
    tot[suite][2] += outcome == "success"
for suite, (eps, steps, succ) in sorted(tot.items()):
    print(f"{suite}: {eps} episodes, {succ} successes, {steps} steps, {steps / eps:.1f} per episode")
print("total steps", sum(t[1] for t in tot.values()))
