"""GR00T N1.7 fine-tuning data parity (docs/models/gr00t.md, P): the reference's LIBERO data pipeline as
`launch_finetune.py` builds it from the base model (Isaac-GR00T @708617f: `generate_stats`, their fast loader's
`FastShardedSingleStepDataset` over the IPEC suite with modality.json (and for libero_goal the episode-82 wrist patch),
`FastShardedMixtureDataset` setting the merged statistics on the base model's processor with the fine-tune's overrides,
training mode) vs ours (`LiberoIpecSuite` over the v3.0 FFV1 copy, `ipec_statistics`, `Gr00tProcessor` from the base
checkpoint with those statistics). Compared: the set of trainable frames (every (episode, step) in their shards vs
ours), the q01 / q99 of every state / action key, and for N items of their first shards (the same (episode, step) on
both sides) the collated model inputs, Python's / NumPy's RNGs seeded with SEED + item before each is processed (the
augmentation and the state dropout draw from them).

  ref  <view dir> <out.pt>        (envs/gr00t_ref; the view: the v2.1 suite with meta/modality.json, patches applied)
  ours <v3.0 dir> <ref.pt>        (envs/gr00t_ref, PYTHONPATH=.: prints DATA_PARITY_PASS / FAIL)
"""

from __future__ import annotations

import os
import random
import sys
from pathlib import Path

import numpy as np
import torch

OPENRAM = Path(os.path.expanduser("~/openram"))
BASE = OPENRAM / "models/nvidia/GR00T-N1.7-3B"
VLM = OPENRAM / "models/nvidia/Cosmos-Reason2-2B"
N, SEED = 64, 1234
KEYS = ("input_ids", "attention_mask", "pixel_values", "image_grid_thw", "state", "action", "action_mask",
        "embodiment_id")  # fmt: skip


def seed(item: int) -> None:
    random.seed(SEED + item)
    np.random.seed(SEED + item)


def ref(view: str, out: str) -> None:
    import gr00t.model  # noqa: F401  (registers the processor)
    from gr00t.configs.data.embodiment_configs import MODALITY_CONFIGS
    from gr00t.data.dataset.fast_sharded_dataset import FastShardedMixtureDataset, FastShardedSingleStepDataset
    from gr00t.data.embodiment_tags import EmbodimentTag
    from gr00t.data.stats import generate_rel_stats, generate_stats
    from gr00t.data.types import MessageType
    from transformers import AutoProcessor

    tag = EmbodimentTag.LIBERO_PANDA
    generate_stats(view)
    generate_rel_stats(view, tag)
    modality = MODALITY_CONFIGS["libero_sim"]
    # Gr00tN1d7Pipeline._create_dataset's overrides as launch_finetune.py / examples/finetune.sh set them
    processor = AutoProcessor.from_pretrained(
        BASE, modality_configs={"libero_sim": modality}, color_jitter_params={"brightness": 0.3, "contrast": 0.4,
        "saturation": 0.5, "hue": 0.08}, state_dropout_prob=0.2, use_relative_action=True, model_name=str(VLM),
        random_rotation_angle=None, trust_remote_code=True, local_files_only=True,
    )  # fmt: skip
    ds = FastShardedSingleStepDataset(dataset_path=view, embodiment_tag=tag, modality_configs=modality,
                                      shard_size=1024, episode_sampling_rate=0.1, seed=42)  # fmt: skip
    mix = FastShardedMixtureDataset(datasets=[ds], weights=[1.0], processor=processor, seed=42, training=True,
                                    num_shards_per_epoch=100_000, override_pretraining_statistics=True)  # fmt: skip
    processor.train()
    frames = sorted((int(e), int(s)) for shard in ds.sharded_episodes for e, steps in shard for s in steps)
    items, inputs = [], []
    for split in (sp for shard in ds.sharded_episodes for sp in shard):
        for step, data in zip(split[1], ds.load_split(split), strict=True):
            if len(items) == N:
                break
            seed(len(items))
            processed = processor([{"type": MessageType.EPISODE_STEP.value, "content": data}])
            inputs.append({k: v for k, v in processor.collator([processed])["inputs"].items() if k in KEYS})
            items.append((int(split[0]), int(step)))
    stats = mix.global_stats["libero_sim"]
    stats = {m: {k: {q: list(map(float, v[q])) for q in ("q01", "q99")} for k, v in stats[m].items()}
             for m in ("state", "action")}  # fmt: skip
    torch.save({"frames": frames, "stats": stats, "items": items, "inputs": inputs}, out)
    print(f"{len(frames)} trainable frames in {len(ds)} shards; {len(items)} items recorded")


def ours(root: str, ref_file: str) -> None:
    from openram.data.libero_ipec import LiberoIpecSuite, to_canonical
    from openram.models.gr00t import Gr00tConfig
    from openram.models.gr00t.convert_gr00t_checkpoint import ipec_statistics, load_processor

    r = torch.load(ref_file, weights_only=False)
    suite = LiberoIpecSuite(root, Gr00tConfig().data_requirements())
    data, episodes = suite.data, suite.data.episodes["episode_index"]
    ep = np.searchsorted(data.ep_to.numpy(), suite.frames, side="right")
    frames = sorted((int(episodes[i]), int(f - data.ep_from[i])) for i, f in zip(ep, suite.frames, strict=True))
    start = dict(zip(episodes, data.ep_from.tolist(), strict=True))
    stats = ipec_statistics(data)
    processor = load_processor(BASE, VLM, statistics=stats)
    same = []
    for j, ((e, s), ri) in enumerate(zip(r["items"], r["inputs"], strict=True)):
        seed(j)
        oi = processor([to_canonical(data[start[e] + s], suite.req)], mode="train")
        diff = [k for k in KEYS if not (oi[k].dtype == ri[k].dtype and torch.equal(oi[k], ri[k]))]
        same.append(not diff)
        if diff:
            print(f"item {j} (episode {e}, step {s}): differs in {diff}")
    ok = {"frames": frames == r["frames"], "stats": stats == r["stats"], "inputs": all(same)}
    print(f"trainable frames: ours {len(frames)}, ref {len(r['frames'])}; q01 / q99 identical {ok['stats']}; "
          f"model inputs identical {sum(same)} / {len(same)}")  # fmt: skip
    if not ok["stats"]:
        print("ours", stats, "\nref ", r["stats"])
    print("DATA_PARITY_PASS" if all(ok.values()) else f"DATA_PARITY_FAIL {ok}")
    sys.exit(0 if all(ok.values()) else 1)


if __name__ == "__main__":
    {"ref": ref, "ours": ours}[sys.argv[1]](*sys.argv[2:])
