#!/usr/bin/env bash
# pi0.5's LIBERO training data (docs/models/pi05.md, "Data"): HF `physical-intelligence/libero` at the revision openpi's
# lerobot (@0cf8648, CODEBASE_VERSION v2.1 -> the newest compatible branch) resolves to: branch v2.0 = 9dfa695.
# LeRobot v2.0, 1693 episodes, 273,465 frames, PNG images inside the parquet files, ~35 GB. Shared with VLA-0 (same data,
# same revision) at ~/openram/data/lerobot/physical-intelligence/libero. Every LFS file is checked against the hub's
# sha256. Run on the server:
#   scripts/run.sh <host> pi05_data bash scripts/download_pi05_data.sh
set -euxo pipefail
source "$HOME/openram/env.sh"
export HF_HUB_DISABLE_XET=1  # through hf-mirror the xet path asks huggingface.co for a token
REV=9dfa69510ea9e1613fc54112bc706444b686a231
D=$OPENRAM_ROOT/data/lerobot/physical-intelligence/libero
# Shared with the VLA-0 agent: whoever downloads marks it.
if [ -f "$D/DOWNLOADING" ]; then echo "another download is running into $D"; exit 1; fi
mkdir -p "$D" && touch "$D/DOWNLOADING"
trap 'rm -f "$D/DOWNLOADING"' EXIT
hf download physical-intelligence/libero --repo-type dataset --revision "$REV" --local-dir "$D" --max-workers 8
python - "$D" "$REV" <<'EOF'
import hashlib, sys
from pathlib import Path
from huggingface_hub import HfApi
root, rev = Path(sys.argv[1]), sys.argv[2]
files = [f for f in HfApi().list_repo_tree("physical-intelligence/libero", repo_type="dataset", revision=rev,
                                           recursive=True) if getattr(f, "lfs", None)]
for f in files:
    h = hashlib.sha256()
    with (root / f.path).open("rb") as fh:
        while chunk := fh.read(1 << 24):
            h.update(chunk)
    assert h.hexdigest() == f.lfs.sha256, f.path
print(f"{len(files)} LFS files match their sha256")
EOF
echo DOWNLOAD_DONE
