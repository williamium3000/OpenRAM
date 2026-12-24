"""StarVLA QwenOFT data parity on the full LIBERO data (docs/models/starvla.md): the reference's data pipeline
(starVLA @ f18fbc2: `get_vla_dataset` on IPEC-COMMUNITY's four AV1 suites with the released run's `vla_data` config, its
DataLoader sharded by accelerate's `prepare_data_loader` over WORLD processes of BATCH) vs ours (`LiberoIpecMixture`
on the FFV1 v3.0 copies, `ResumableSampler(shuffle=False)`, `StarVLAProcessor`). Three checks:
  order:   every rank's item sequence (epoch, index, suite, frame) for EPOCHS epochs plus a few steps; the reference's
           `__getitem__` replaced by its `sample_step` (the epoch reaches it through accelerate's `set_epoch` and the
           DataLoader's 2 workers, as in training);
  samples: SAMPLES items (the first two global steps, the epoch boundary, random ones): their 256x256 frames, the
           frames after the 224 training resize, the float16 targets, the task;
  frames:  every frame of every episode of both cameras: the reference's `get_frames_by_timestamps` (torchvision_av,
           one call per episode with all its timestamps; at 2318d9d one call per frame, as its training reads) vs
           `LeRobotDataset` (at 2318d9d: its keyframe rows, `keyframe_images`).
At 2318d9d (the Qwen2.5-VL releases) ours runs with its data: `delete_pause_frames`, `keyframe_images` and zero action
padding (openram/data/libero_ipec.py).
  ref:     cd ~/openram/third_party/starVLA/f18fbc2 && envs/starvla_ref/bin/python starvla_data.py ref <ref.pt>
  ours:    python starvla_data.py ours <ref.pt> <ours.pt>       (envs/openram)
  compare: python starvla_data.py compare <ref.pt> <ours.pt>
  Qwen2.5-VL (2318d9d), for ref and ours: STARVLA_REF=2318d9d STARVLA_RUN=Qwen2.5-VL-OFT-LIBERO-4in1
  STARVLA_BASE=Qwen2.5-VL-3B-Instruct (ref: cd ~/openram/third_party/starVLA/2318d9d)
"""

from __future__ import annotations

import dataclasses
import hashlib
import multiprocessing
import os
import sys
from pathlib import Path

import numpy as np
import torch

OPENRAM = Path(os.path.expanduser("~/openram"))
# the released run, the starVLA commit before its upload, its base VLM (docs/models/starvla.md; as scripts/parity/starvla.py)
REF = OPENRAM / "third_party/starVLA" / os.environ.get("STARVLA_REF", "f18fbc2")
RUN = OPENRAM / "models/StarVLA" / os.environ.get("STARVLA_RUN", "Qwen3-VL-OFT-LIBERO-4in1")
BASE = OPENRAM / "models/Qwen" / os.environ.get("STARVLA_BASE", "Qwen3-VL-4B-Instruct")
DATA = OPENRAM / "data/lerobot/IPEC-COMMUNITY"
WORLD, BATCH, EPOCHS, EXTRA_STEPS, RANDOM = 8, 16, 2, 4, 2000
Q25 = REF.name == "2318d9d"


def sha(a) -> str:
    return hashlib.sha1(np.ascontiguousarray(np.asarray(a)).tobytes()).hexdigest()


def four_suites() -> None:
    """The released runs trained on LIBERO's four suites (model cards; `dataset_statistics.json`: 1693 trajectories);
    at 2318d9d the `libero_all` mixture also lists libero_90 (commented out by f18fbc2): drop it. Call after REF is on
    sys.path."""
    from starVLA.dataloader.gr00t_lerobot.mixtures import DATASET_NAMED_MIXTURES

    DATASET_NAMED_MIXTURES["libero_all"] = [m for m in DATASET_NAMED_MIXTURES["libero_all"] if "libero_90" not in m[0]]


def ref_mixture():
    os.chdir(REF)
    sys.path.insert(0, str(REF))
    from omegaconf import OmegaConf
    from starVLA.dataloader.lerobot_datasets import get_vla_dataset

    four_suites()
    cfg = OmegaConf.load(RUN / "config.yaml")
    cfg.datasets.vla_data.data_root_dir = str(DATA)
    return get_vla_dataset(data_cfg=cfg.datasets.vla_data)


def _episode_frames(job):
    """Frame hashes of one episode video; at 2318d9d, or if the reader raises on the whole episode, per frame as
    training calls it (None where it raises)."""
    path, ts = job
    from starVLA.dataloader.gr00t_lerobot.video import get_frames_by_timestamps

    if not Q25:
        try:
            return [sha(f) for f in get_frames_by_timestamps(path, ts, video_backend="torchvision_av")]
        except Exception:
            pass
    out = []
    for i in range(len(ts)):
        try:
            out.append(sha(get_frames_by_timestamps(path, ts[[i]], video_backend="torchvision_av")[0]))
        except Exception:
            out.append(None)
    return out


def ref(out: str) -> None:
    from accelerate.data_loader import prepare_data_loader
    from torch.utils.data import DataLoader

    mix = ref_mixture()
    names = [d.dataset_name for d in mix.datasets]
    pos = [{s: k for k, s in enumerate(d.all_steps)} for d in mix.datasets]
    n = len(mix)
    rec: dict = {"n": n, "names": names, "lengths": [len(d) for d in mix.datasets]}

    # order: their DataLoader (build_dataloader: batch per device, 2 workers, no sampler) through accelerate's sharding
    real_getitem = type(mix).__getitem__

    def identity(self, index):
        d, t, b = self.sample_step(index)
        k = [x.dataset_name for x in self.datasets].index(d.dataset_name)
        return self.epoch, index, k, pos[k][(t, b)]

    type(mix).__getitem__ = identity
    spe = -(-n // (BATCH * WORLD))
    rec["order"] = []
    for r in range(WORLD):
        dl = prepare_data_loader(DataLoader(mix, batch_size=BATCH, num_workers=2, collate_fn=list),
                                 num_processes=WORLD, process_index=r, put_on_device=False)  # fmt: skip
        items = []
        for _ in range(EPOCHS):
            batches = list(dl)
            assert len(batches) == spe, (len(batches), spe)
            items += [x for b in batches for x in b]
        it = iter(dl)
        items += [x for _ in range(EXTRA_STEPS) for x in next(it)]
        rec["order"].append(items)
        print("order rank", r, len(items), flush=True)
    type(mix).__getitem__ = real_getitem

    # samples: (epoch, index) of the first two global steps, around the epoch boundary, random ones
    rng = np.random.default_rng(0)
    picks = (
        [(0, i) for i in range(2 * BATCH * WORLD)] + [(0, n - 1 - i) for i in range(8)] + [(1, i) for i in range(8)]
    )
    picks += [(int(e), int(i)) for e, i in zip(rng.integers(0, 25, RANDOM), rng.integers(0, n, RANDOM), strict=True)]
    rec["samples"] = []
    for e, i in picks:
        mix.set_epoch(e)
        d, t, b = mix.sample_step(i)
        raw = d.get_step_data(t, b)
        ex = mix[i]
        rec["samples"].append({
            "epoch": e, "index": i, "suite": names.index(d.dataset_name), "episode": int(t), "frame": int(b),
            "raw": [sha(raw[k][0]) for k in d.modality_keys["video"]],
            "resized": [sha(np.asarray(im)) for im in ex["image"]],
            "action": sha(ex["action"]), "lang": ex["lang"],
        })  # fmt: skip
    print("samples", len(rec["samples"]), flush=True)

    # frames: every episode, both cameras, one reference call per episode
    jobs, keys = [], []
    for k, d in enumerate(mix.datasets):
        for t in d.trajectory_ids:
            ts = d.get_trajectory_data(t)["timestamp"].to_numpy()
            for v in d.modality_keys["video"]:
                jobs.append((d.get_video_path(t, v.replace("video.", "")).as_posix(), ts))
                keys.append((k, int(t), v))
    # spawn: forking this process (its DataLoader / decoder threads above) deadlocks the workers
    with multiprocessing.get_context("spawn").Pool(48) as pool:
        rec["frames"] = dict(zip(keys, pool.map(_episode_frames, jobs, chunksize=4), strict=True))
    print("frames", sum(len(v) for v in rec["frames"].values()), flush=True)
    torch.save(rec, out)


def ours(ref_pt: str, out: str) -> None:
    import json

    from openram.data.lerobot import LeRobotDataset
    from openram.data.libero_ipec import CAMERAS, LiberoIpecMixture, draw
    from openram.models.starvla import StarVLAProcessor
    from openram.models.starvla.convert_starvla_checkpoint import config_from_run
    from openram.trainer.sampler import ResumableSampler

    r = torch.load(ref_pt, weights_only=False)
    config = config_from_run(RUN, BASE)
    if Q25:
        config = dataclasses.replace(config, action_padding="zero")
    mix = LiberoIpecMixture(str(DATA), config.data_requirements(), delete_pause_frames=Q25, keyframe_images=Q25)
    n = len(mix)
    rec: dict = {"n": n, "lengths": mix.lengths, "order": []}
    for rank in range(WORLD):
        s = ResumableSampler(n, seed=42, batch_size=BATCH, rank=rank, world_size=WORLD, shuffle=False)
        idx = []
        for e in range(EPOCHS + 1):
            s.start_step = e * s.steps_per_epoch
            idx += list(s)[: None if e < EPOCHS else EXTRA_STEPS * BATCH]
        rec["order"].append([(e, i, *draw(e, i, mix.lengths)) for e, i in (divmod(x, n) for x in idx)])

    processor = StarVLAProcessor(config, tokenizer_file=BASE / "tokenizer.json")
    rec["samples"] = []
    for p in r["samples"]:
        s = mix[p["epoch"] * n + p["index"]]
        frames = [s[f"observation.images.{c}"][-1] for c in config.cameras]
        targets = processor([s], mode="train")["actions"][0].numpy().astype(np.float16)
        rec["samples"].append({
            "epoch": p["epoch"], "index": p["index"], "suite": draw(p["epoch"], p["index"], mix.lengths)[0],
            "episode": int(s["meta.episode_index"]),
            "frame": int(s["meta.frame_index"]), "raw": [sha(f.numpy()) for f in frames],
            "resized": [sha(processor.resize(f, train=True).numpy()) for f in frames], "action": sha(targets),
            "lang": s["task"],
        })  # fmt: skip
    print("samples", len(rec["samples"]), flush=True)

    rec["frames"] = {}
    cams = {"video.primary_image": CAMERAS["image"], "video.wrist_image": CAMERAS["wrist_image"]}
    for k, suite in enumerate(mix.suites):
        ds = LeRobotDataset(suite.root, {v: [0] for v in cams.values()})
        eps, path = ds.episodes, ds.root / "meta" / "unreadable_frames.json"
        bad = {tuple(x) for x in json.loads(path.read_text())} if path.is_file() and not Q25 else set()
        for e, a, b in zip(eps["episode_index"], eps["dataset_from_index"], eps["dataset_to_index"], strict=True):
            items = [ds[i] for i in range(a, b)]
            for name, key in cams.items():
                rows = [items[2 * (i // 2)] if Q25 else x for i, x in enumerate(items)]
                rec["frames"][(k, int(e), name)] = [
                    None if (key, int(e), i) in bad else sha(x[key][0].numpy()) for i, x in enumerate(rows)
                ]
    print("frames", sum(len(v) for v in rec["frames"].values()), flush=True)
    torch.save(rec, out)


def compare(ref_pt: str, ours_pt: str) -> None:
    r, o = torch.load(ref_pt, weights_only=False), torch.load(ours_pt, weights_only=False)
    ok = r["n"] == o["n"] and list(r["lengths"]) == list(o["lengths"])
    print("length", r["n"], o["n"], "suites", r["lengths"], o["lengths"])
    for rank, (a, b) in enumerate(zip(r["order"], o["order"], strict=True)):
        a = [tuple(int(v) for v in x) for x in a]
        same = sum(x == y for x, y in zip(a, b, strict=False))
        first = next((i for i, (x, y) in enumerate(zip(a, b, strict=False)) if x != y), None)
        print(f"order rank {rank}: {same} / {len(a)} items identical (ours {len(b)}); first difference {first}")
        ok &= same == len(a) == len(b)
    fields = ("suite", "episode", "frame", "raw", "resized", "action", "lang")
    for f in fields:
        same = sum(x[f] == y[f] for x, y in zip(r["samples"], o["samples"], strict=True))
        print(f"samples {f}: {same} / {len(r['samples'])} identical")
        ok &= same == len(r["samples"])
    keys = r["frames"].keys() | o["frames"].keys()
    same = sum(r["frames"].get(k) == o["frames"].get(k) for k in keys)
    total = sum(len(v) for v in r["frames"].values())
    print(f"frames: {same} / {len(keys)} episode videos identical ({total} frames)")
    ok &= same == len(keys) == len(r["frames"])
    print("DATA_PARITY_PASS" if ok else "DATA_PARITY_FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    {"ref": ref, "ours": ours, "compare": compare}[sys.argv[1]](*sys.argv[2:])
