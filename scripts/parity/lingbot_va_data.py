"""LingBot-VA post-training data parity (docs/models/lingbot_va.md): the reference's `MultiLatentLeRobotDataset`
(lingbot-va @7c6ffa9 wan_va/dataset/lerobot_latent_dataset.py, the `libero_train` config with cfg_prob 0.1) vs our
`LingBotLatentDataset` on every index of the released LIBERO-Long set, torch's RNG seeded alike before each item (the
text-dropout coin), then through the collation each trainer applies (theirs: a DataLoader batch of one,
`default_collate`; ours: `LingBotVAProcessor(mode="train")`, one pass per sample). Each tensor must be bit-identical
(bytes, so -0.0 vs 0.0 counts) with equal shape, dtype and stride-independent values.
  envs/lingbot_ref, from ~/openram/repo: PYTHONPATH=.:scripts/parity python scripts/parity/lingbot_va_data.py
"""

from __future__ import annotations

import sys

import torch
from lingbot_va_train import DATA, EMPTY_EMB, RELEASE, ref_config  # pyright: ignore[reportMissingImports]

KEYS = ("latents", "text_emb", "actions", "actions_mask")


def same(a: torch.Tensor, b: torch.Tensor) -> bool:
    a, b = a.contiguous(), b.contiguous()
    return a.shape == b.shape and a.dtype == b.dtype and torch.equal(a.view(torch.uint8), b.view(torch.uint8))


def main() -> None:
    config = ref_config()
    config.cfg_prob = 0.1  # (the recipe's; ref_config sets 0 for the training-step check)
    from dataset import MultiLatentLeRobotDataset  # pyright: ignore[reportMissingImports]
    from torch.utils.data import default_collate

    from openram.models.lingbot_va import LingBotVAConfig
    from openram.models.lingbot_va.dataset_lingbot_va import LingBotLatentDataset
    from openram.models.lingbot_va.processing_lingbot_va import LingBotVAProcessor

    ref = MultiLatentLeRobotDataset(config=config, num_init_worker=8)
    ours = LingBotLatentDataset(DATA, LingBotVAConfig(), torch.load(EMPTY_EMB, weights_only=False), cfg_prob=0.1)
    processor = LingBotVAProcessor(LingBotVAConfig(), tokenizer_file=RELEASE / "tokenizer/tokenizer.json")
    print(f"lengths: reference {len(ref)}, ours {len(ours)}", flush=True)
    bad, dropped, negzero = [], 0, 0
    for i in range(len(ref)):
        torch.manual_seed(1000 + i)
        a = ref[i]
        torch.manual_seed(1000 + i)
        b = ours[i]
        batch, (pass_,) = default_collate([a]), processor([b], mode="train")
        ok = all(same(a[k], b[k]) and same(batch[k], pass_[k]) for k in KEYS)
        dropped += int(torch.equal(a["text_emb"], ours.empty_emb))
        negzero += int(torch.signbit(a["actions"]).logical_and(a["actions"] == 0).any())
        if not ok:
            bad.append(i)
            print(f"item {i}: differs in {[k for k in KEYS if not same(a[k], b[k])]}", flush=True)
    n = len(ref)
    print(f"items identical {n - len(bad)} / {n} (each also as its trainer's batch); text dropped on {dropped}; -0.0 in the "
          f"masked action channels on {negzero}")  # fmt: skip
    print("DATA_PARITY_PASS" if not bad and len(ours) == n else "DATA_PARITY_FAIL")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
