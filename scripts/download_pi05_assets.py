"""Download what the pi0.5 reference needs from Google Cloud Storage (public, anonymous) into ~/openram/models,
pinned by object generation and checked against the size and crc32c recorded below (docs/models/pi05.md).

Layout: models/<bucket>/<object name>, i.e. OPENPI_DATA_HOME=~/openram/models makes openpi's `maybe_download` find
every gs:// path below without network access. Called by scripts/setup_pi05_ref.sh (in envs/pi05_ref):
    python scripts/download_pi05_assets.py
"""

import base64
import concurrent.futures
import os
import time
import urllib.parse
import urllib.request
from pathlib import Path

import google_crc32c

ROOT = Path(os.environ.get("OPENRAM_ROOT", Path.home() / "openram")) / "models"

# bucket, object, generation, size, crc32c; listed 2026-11-18 (all openpi-assets objects uploaded 2025-09-08).
MANIFEST = """
big_vision paligemma_tokenizer.model 1711547605575873 4264023 cKDEzw==
openpi-assets checkpoints/pi05_libero/assets/physical-intelligence/libero/norm_stats.json 1757354341826612 1914 l595yA==
openpi-assets checkpoints/pi05_libero/params/_METADATA 1757354341847223 23493 Pv6Rvg==
openpi-assets checkpoints/pi05_libero/params/_sharding 1757354341829429 17952 LEfJOw==
openpi-assets checkpoints/pi05_libero/params/array_metadatas/process_0 1757354341837422 9062 PlgOXQ==
openpi-assets checkpoints/pi05_libero/params/d/98a77a52a8eb845ae4830eb7fe983979 1757354341898666 42307 SGdLxw==
openpi-assets checkpoints/pi05_libero/params/manifest.ocdbt 1757354341840925 120 SGdLxw==
openpi-assets checkpoints/pi05_libero/params/ocdbt.process_0/d/0eaaecefaa9720d30a32cc56e65fd345 1757354342041664 2449323387 RnXVZg==
openpi-assets checkpoints/pi05_libero/params/ocdbt.process_0/d/155391c1cbf93a1be16266de052e5b48 1757354341926731 2307885530 Zdn1CA==
openpi-assets checkpoints/pi05_libero/params/ocdbt.process_0/d/2b6985f48e9da86f68627a7608c5bc25 1757354341840735 1077 SGdLxw==
openpi-assets checkpoints/pi05_libero/params/ocdbt.process_0/d/475fab3ee8821662585a8cde3eb32e22 1757354341938583 2150232827 yuEuTQ==
openpi-assets checkpoints/pi05_libero/params/ocdbt.process_0/d/6c54da5a6f62c20a09c0f3f8c3329e00 1757354341906218 1608436908 gpmyhg==
openpi-assets checkpoints/pi05_libero/params/ocdbt.process_0/d/896bf93c5cf2e8ddd274a6ea0a2feec0 1757354341915025 2240080987 4+0XtA==
openpi-assets checkpoints/pi05_libero/params/ocdbt.process_0/d/bc613ff288a162563e622d01bb60622a 1757354341886074 217 SGdLxw==
openpi-assets checkpoints/pi05_libero/params/ocdbt.process_0/d/bda87d9791f23df771cd2d15293780cc 1757354341848154 2926522 Ibt0iQ==
openpi-assets checkpoints/pi05_libero/params/ocdbt.process_0/d/efbb46173882cb35ed41ffe0c2db8a5e 1757354341921326 1680102856 nhZ3lQ==
openpi-assets checkpoints/pi05_libero/params/ocdbt.process_0/manifest.ocdbt 1757354341843968 322 SGdLxw==
openpi-assets checkpoints/pi05_base/assets/arx/norm_stats.json 1757354310096104 3476 6nyXHA==
openpi-assets checkpoints/pi05_base/assets/arx_mobile/norm_stats.json 1757354310086315 3677 3XZHoA==
openpi-assets checkpoints/pi05_base/assets/droid/norm_stats.json 1757354310090122 2062 sr4eWw==
openpi-assets checkpoints/pi05_base/assets/fibocom_mobile/norm_stats.json 1757354310088094 3951 Fh5IlA==
openpi-assets checkpoints/pi05_base/assets/franka/norm_stats.json 1757354310090331 2081 LDm8qg==
openpi-assets checkpoints/pi05_base/assets/trossen/norm_stats.json 1757354310095901 3394 ej6a+A==
openpi-assets checkpoints/pi05_base/assets/trossen_mobile/norm_stats.json 1757354310090749 3699 l2F3EA==
openpi-assets checkpoints/pi05_base/assets/ur5e/norm_stats.json 1757354310089361 1851 o9bKwg==
openpi-assets checkpoints/pi05_base/assets/ur5e_dual/norm_stats.json 1757354310089903 3459 X5QwQA==
openpi-assets checkpoints/pi05_base/params/_CHECKPOINT_METADATA 1757354310086279 258 3q5lUQ==
openpi-assets checkpoints/pi05_base/params/_METADATA 1757354310086139 21402 frXw2w==
openpi-assets checkpoints/pi05_base/params/_sharding 1757354310089508 11420 4PKBJg==
openpi-assets checkpoints/pi05_base/params/array_metadatas/process_0 1757354310090622 8856 CS/yRg==
openpi-assets checkpoints/pi05_base/params/commit_success.txt 1757354310089792 0 AAAAAA==
openpi-assets checkpoints/pi05_base/params/d/1c4302d2d2000b5f3eb4fa1350fdef9a 1757354310119002 2132 SGdLxw==
openpi-assets checkpoints/pi05_base/params/manifest.ocdbt 1757354310086335 117 SGdLxw==
openpi-assets checkpoints/pi05_base/params/ocdbt.process_0/d/0832cad6c37f82d4eedd897dcbb8da9d 1757354310220587 2240590484 4YAIHA==
openpi-assets checkpoints/pi05_base/params/ocdbt.process_0/d/247d4b7c814d8b1a23fa8a20f36a88f7 1757354310092980 34945019 ceM1dg==
openpi-assets checkpoints/pi05_base/params/ocdbt.process_0/d/35a545f74995e511808d4f94dfbef3b6 1757354310090576 70041571 Iq8YUA==
openpi-assets checkpoints/pi05_base/params/ocdbt.process_0/d/73bbae8a4deba6498bf07d96b215a574 1757354310087457 2935855 2IEHcA==
openpi-assets checkpoints/pi05_base/params/ocdbt.process_0/d/7bc9d3296d23a6fb83a6b3778ac6e964 1757354310232242 2240315383 R6AiOQ==
openpi-assets checkpoints/pi05_base/params/ocdbt.process_0/d/7d78f38c5d8be1eea31406644dde9bd6 1757354310097613 133821 3ljcDg==
openpi-assets checkpoints/pi05_base/params/ocdbt.process_0/d/828bee85475e37c61e1cc19e32d1c5ef 1757354310090811 929 SGdLxw==
openpi-assets checkpoints/pi05_base/params/ocdbt.process_0/d/8c5d7070ea57bdce2f0a19f95b8a21b4 1757354310234847 3077149148 gQSvJQ==
openpi-assets checkpoints/pi05_base/params/ocdbt.process_0/d/b4349aaadb7dfa45c3a53fc67c04b8f6 1757354310188883 1120156687 FlwBrA==
openpi-assets checkpoints/pi05_base/params/ocdbt.process_0/d/caf01a82962cbd4651563d2ac1063e0b 1757354310098105 27445152 Yosa6g==
openpi-assets checkpoints/pi05_base/params/ocdbt.process_0/d/deefd3c43390a50472cbcd317b0fff58 1757354310196805 2393670849 JyiHIA==
openpi-assets checkpoints/pi05_base/params/ocdbt.process_0/d/ec484cf8f02dcf59e1892180f0862e40 1757354310192419 1234292390 TP2sFA==
openpi-assets checkpoints/pi05_base/params/ocdbt.process_0/manifest.ocdbt 1757354310097331 458 SGdLxw==
"""


def crc32c(path: Path) -> str:
    c = google_crc32c.Checksum()
    with path.open("rb") as f:
        while chunk := f.read(1 << 24):
            c.update(chunk)
    return base64.b64encode(c.digest()).decode()


def fetch(bucket: str, name: str, generation: str, size: str, crc: str) -> str:
    out = ROOT / bucket / name
    if out.exists() and out.stat().st_size == int(size) and crc32c(out) == crc:
        return f"ok   {bucket}/{name}"
    url = (
        f"https://storage.googleapis.com/download/storage/v1/b/{bucket}/o/{urllib.parse.quote(name, safe='')}"
        f"?generation={generation}&alt=media"
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".partial")
    tmp.touch()
    for attempt in range(20):  # resumed from the partial file (HTTP range) after a dropped connection
        done = tmp.stat().st_size
        if done == int(size):
            break
        try:
            req = urllib.request.Request(url, headers={"Range": f"bytes={done}-"})
            with urllib.request.urlopen(req, timeout=120) as r, tmp.open("ab") as f:
                while chunk := r.read(1 << 24):
                    f.write(chunk)
        except OSError as e:
            print(f"retry {attempt + 1} {name} at {done}: {e}", flush=True)
            time.sleep(10)
    if tmp.stat().st_size != int(size) or crc32c(tmp) != crc:
        raise RuntimeError(f"size / crc32c mismatch: {bucket}/{name}")
    tmp.rename(out)
    return f"got  {bucket}/{name}"


if __name__ == "__main__":
    rows = [line.split() for line in MANIFEST.strip().splitlines()]
    with concurrent.futures.ThreadPoolExecutor(8) as pool:
        for msg in pool.map(lambda r: fetch(*r), rows):
            print(msg, flush=True)
    print("DOWNLOAD_DONE")
