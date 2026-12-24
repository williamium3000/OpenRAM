"""VLA-JEPA data parity on the full LIBERO data (docs/models/vla_jepa.md): the reference's pipeline (VLA-JEPA @
ec90777 `get_vla_dataset` with the released run's `vla_data` config: the `libero_all` no_noops 1.0.0 AV1 suites,
`delete_pause_frame=True`, video indices range(8), its DataLoader sharded by accelerate's `prepare_data_loader` over
WORLD processes of BATCH) vs ours (`LiberoIpecMixture(delete_pause_frames=True)` on the FFV1 v3.0 copies — every
frame of which scripts/parity/starvla_data.py already verified against the AV1 originals bit for bit —
`ResumableSampler(shuffle=False)`, `VLAJEPAProcessor`). Three checks:
  steps:   each suite's pause-filtered (trajectory, frame) list, whole (the draws index these);
  order:   every rank's item sequence (epoch, index, suite, step) for EPOCHS epochs plus a few steps;
  samples: SAMPLES items (the first two global steps, draws whose action chunk crosses its episode's end — the zero
           padding — and random ones): the [V, 8, 256, 256, 3] clips, the 224 PIL images, the float16 actions and
           state, the task.
  ref:     cd ~/openram/third_party/jepa/VLA-JEPA && envs/vlajepa_ref/bin/python vla_jepa_data.py ref <ref.pt>
  ours:    python vla_jepa_data.py ours <ours.pt>                (envs/openram)
  compare: python vla_jepa_data.py compare <ref.pt> <ours.pt>
"""

from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path

import numpy as np
import torch

OPENRAM = Path(os.path.expanduser("~/openram"))
RUN = OPENRAM / "models/ginwind/VLA-JEPA/LIBERO"
DATA = OPENRAM / "data/lerobot/IPEC-COMMUNITY"
WORLD, BATCH = 8, 8  # the run: 8 ranks, per_device_batch_size 8
EPOCHS, EXTRA_STEPS, RANDOM = 1, 3, 96


def sha(a: np.ndarray) -> str:
    return hashlib.sha1(np.ascontiguousarray(a)).hexdigest()


def ref_mixture():
    from omegaconf import OmegaConf
    from starVLA.dataloader.lerobot_datasets import get_vla_dataset

    cfg = OmegaConf.load(str(RUN / "config.yaml"))
    cfg.datasets.vla_data.data_root_dir = str(DATA)
    return get_vla_dataset(data_cfg=cfg.datasets.vla_data, action_horizon=cfg.framework.action_model.action_horizon,
                           video_horizon=cfg.framework.vj2_model.num_frames)  # fmt: skip


def picks_of(n: int, ends: list[list[tuple[int, int]]], lengths: dict[int, dict[int, int]]) -> list[tuple[int, int]]:
    """(epoch, index) to dump: the first two global steps, the first draws whose 7-step action chunk crosses its
    episode's end (the zero padding), and random ones. `ends[suite][step] = (trajectory, frame)`,
    `lengths[suite][trajectory]` = episode length; identical on both sides once `steps` match."""
    picks = [(0, i) for i in range(2 * BATCH * WORLD)]
    padded, i = [], 0
    while len(padded) < 16 and i < n:
        suite, step = draw_item(0, i, [len(e) for e in ends])
        t, b = ends[suite][step]
        if b + 7 > lengths[suite][t]:
            padded.append((0, i))
        i += 1
    rng = np.random.default_rng(0)
    rand = [(int(e), int(k)) for e, k in zip(rng.integers(0, 25, RANDOM), rng.integers(0, n, RANDOM), strict=True)]
    return picks + padded + rand


# Copied from openram/data/libero_ipec.py safe_hash / draw (itself from VLA-JEPA's sample_step: the same math)
def draw_item(epoch: int, index: int, lengths: list[int], seed: int = 42) -> tuple[int, int]:
    h = int(hashlib.sha256(repr((epoch, index, seed)).encode("utf-8")).hexdigest(), 16)
    rng = np.random.default_rng(h & 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFF)
    suite = int(rng.choice(len(lengths), p=np.full(len(lengths), 1 / len(lengths))))
    return suite, int(rng.choice(lengths[suite]))


def ref(out: str) -> None:
    from accelerate.data_loader import prepare_data_loader
    from torch.utils.data import DataLoader

    mix = ref_mixture()
    n = len(mix)
    steps = [[(int(t), int(b)) for t, b in d.all_steps] for d in mix.datasets]
    ep_len = [{int(t): int(x) for t, x in zip(d.trajectory_ids, d.trajectory_lengths, strict=True)}
              for d in mix.datasets]  # fmt: skip
    rec: dict = {"n": n, "lengths": [len(s) for s in steps], "steps": [sha(np.array(s)) for s in steps]}

    # order: their DataLoader (build_dataloader: batch per device, 4 workers, no sampler) through accelerate's sharding
    real_getitem = type(mix).__getitem__
    pos = [{s: k for k, s in enumerate(d.all_steps)} for d in mix.datasets]

    def identity(self, index):
        d, t, b = self.sample_step(index)
        k = [id(x) for x in self.datasets].index(id(d))
        return self.epoch, index, k, pos[k][(t, b)]

    type(mix).__getitem__ = identity
    spe = -(-n // (BATCH * WORLD))
    rec["order"] = []
    for r in range(WORLD):
        dl = prepare_data_loader(DataLoader(mix, batch_size=BATCH, num_workers=4, collate_fn=list),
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

    rec["samples"] = []
    for e, i in picks_of(n, steps, ep_len):
        mix.set_epoch(e)
        d, t, b = mix.sample_step(i)
        ex = mix[i]
        rec["samples"].append({
            "epoch": e, "index": i, "suite": [id(x) for x in mix.datasets].index(id(d)), "episode": int(t),
            "frame": int(b), "video": sha(ex["video"]), "images": [sha(np.asarray(im)) for im in ex["image"]],
            "action": sha(ex["action"]), "state": sha(ex["state"]), "lang": ex["lang"],
        })  # fmt: skip
    print("samples", len(rec["samples"]), flush=True)
    torch.save(rec, out)


def ours(out: str) -> None:
    from PIL import Image

    from openram.data.libero_ipec import LiberoIpecMixture, draw
    from openram.models.vla_jepa import VLAJEPAConfig, VLAJEPAProcessor
    from openram.trainer.sampler import ResumableSampler

    config = VLAJEPAConfig()
    mix = LiberoIpecMixture(str(DATA), config.data_requirements(), delete_pause_frames=True)
    n = len(mix)
    steps = []
    for suite, frames in zip(mix.suites, mix.steps, strict=True):
        ep_from, ids = suite.ep_from.numpy(), np.asarray(suite.episodes["episode_index"])
        episode = np.searchsorted(ep_from, frames, side="right") - 1
        steps.append(np.stack([ids[episode], frames - ep_from[episode]], 1))
    ep_len = [{int(t): int(b - a) for t, a, b in zip(np.asarray(d.episodes["episode_index"]), d.ep_from.tolist(),
                                                     d.ep_to.tolist(), strict=True)} for d in mix.suites]  # fmt: skip
    rec: dict = {"n": n, "lengths": mix.lengths, "steps": [sha(s) for s in steps], "order": []}
    for rank in range(WORLD):
        s = ResumableSampler(n, seed=42, batch_size=BATCH, rank=rank, world_size=WORLD, shuffle=False)
        idx = []
        for e in range(EPOCHS + 1):
            s.start_step = e * s.steps_per_epoch
            idx += list(s)[: None if e < EPOCHS else EXTRA_STEPS * BATCH]
        rec["order"].append([(e, i, *draw(e, i, mix.lengths)) for e, i in (divmod(x, n) for x in idx)])

    processor = VLAJEPAProcessor(config, tokenizer_file=OPENRAM / "models/converted/vla_jepa_libero/tokenizer.json")
    rec["samples"] = []
    ends = [[(int(t), int(b)) for t, b in s] for s in steps]
    for e, i in picks_of(n, ends, ep_len):
        s = mix[e * n + i]
        suite, _ = draw(e, i, mix.lengths)
        clips = [processor.clip(s, c) for c in config.cameras]
        images = [np.asarray(Image.fromarray(c[0]).resize((config.image_size, config.image_size))) for c in clips]
        action = processor.normalize(processor.target_actions(s)).numpy().astype(np.float16)
        state = s["observation.state"][-1:].numpy().astype(np.float16)
        rec["samples"].append({
            "epoch": e, "index": i, "suite": suite, "episode": int(s["meta.episode_index"]),
            "frame": int(s["meta.frame_index"]), "video": sha(np.stack(clips)), "images": [sha(x) for x in images],
            "action": sha(action), "state": sha(state), "lang": s["task"],
        })  # fmt: skip
    print("samples", len(rec["samples"]), flush=True)
    torch.save(rec, out)


def compare(ref_pt: str, ours_pt: str) -> None:
    r, o = torch.load(ref_pt, weights_only=False), torch.load(ours_pt, weights_only=False)
    ok = r["n"] == o["n"] and r["lengths"] == o["lengths"] and r["steps"] == o["steps"]
    print(f"n {r['n']} vs {o['n']}; lengths {r['lengths']} vs {o['lengths']}; steps equal: {r['steps'] == o['steps']}")
    same = sum(a == b for ra, oa in zip(r["order"], o["order"], strict=True)
               for a, b in zip(ra, oa, strict=True))  # fmt: skip
    total = sum(len(x) for x in r["order"])
    ok &= same == total
    print(f"order: {same} / {total} identical")
    same_s, shown = 0, 0
    for a, b in zip(r["samples"], o["samples"], strict=True):
        if a == b:
            same_s += 1
        elif (shown := shown + 1) <= 10:
            diff = sorted(k for k in a if a[k] != b[k])
            print(f"  sample (epoch {a['epoch']}, index {a['index']}) differs in {diff}")
    ok &= same_s == len(r["samples"])
    print(f"samples: {same_s} / {len(r['samples'])} identical")
    print("VLA_JEPA_DATA_PARITY_PASS" if ok else "VLA_JEPA_DATA_PARITY_FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    {"ref": ref, "ours": ours, "compare": compare}[sys.argv[1]](*sys.argv[2:])
