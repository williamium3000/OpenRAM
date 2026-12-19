"""Cosmos Policy weights (github.com/NVlabs/cosmos-policy): a released checkpoint (`{"net.<name>": tensor}`, the
DiT) plus the Wan2.1 VAE it was trained with, as `CosmosPolicy` weights; the release's
`libero_dataset_statistics.json` as `NormStats` and its `libero_t5_embeddings.pkl` as the processor's text table."""

from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import torch

from openram.data.stats import NormStats
from openram.models.cosmos_policy.configuration_cosmos_policy import CosmosPolicyConfig
from openram.models.cosmos_policy.modeling_cosmos_policy import CosmosPolicy
from openram.models.cosmos_policy.processing_cosmos_policy import CosmosPolicyProcessor

EMBODIMENT = "libero"
# Not weights: training counters, and the RoPE tables (`pos_embedder`; recomputed, as bf16-rounded as these) and
# Transformer Engine's per-module metadata.
_SKIP = ("net.accum_", "net.pos_embedder.")


def convert_state_dict(ckpt: dict[str, torch.Tensor], vae: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    out = {k: v for k, v in ckpt.items() if not k.startswith(_SKIP) and not k.endswith("._extra_state")}
    out |= {f"vae.{k}": v.clone() for k, v in vae.items() if k.startswith(("encoder.", "conv1."))}  # unshare views
    return out


def released_norm_stats(path: str | Path) -> NormStats:
    """min / max (and mean / std) of actions and of `meta.robot_states` (gripper qpos, eef position, eef
    quaternion). The values are float32 numbers (computed on float32 data), so the float32 store is exact."""
    data = json.loads(Path(path).read_text())
    stats = {}
    for feature, prefix in (("action", "actions"), ("meta.robot_states", "proprio")):
        stats[feature] = {}
        for name in ("min", "max", "mean", "std"):
            v64 = torch.tensor(data[f"{prefix}_{name}"], dtype=torch.float64)
            if not torch.equal(v64.float().double(), v64):
                raise ValueError(f"{prefix}_{name} is not float32-exact")
            stats[feature][name] = v64.float()
    return {EMBODIMENT: stats}


def released_text_embeddings(path: str | Path) -> dict[str, torch.Tensor]:
    with open(path, "rb") as f:
        table = pickle.load(f)
    return {k: v.reshape(v.shape[-2:]).cpu() for k, v in table.items()}


def convert_policy(ckpt_path: str | Path, vae_path: str | Path, out_dir: str | Path) -> CosmosPolicyConfig:
    """A DiT checkpoint (the release, or the base `nvidia/Cosmos-Predict2-2B-Video2World` `model-480p-16fps.pt`: the
    same keys and shapes) + the Wan2.1 VAE -> `CosmosPolicy` in `out_dir`. Every policy weight must come from the files
    (the reference loads with strict=False)."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    vae = torch.load(vae_path, map_location="cpu", weights_only=True)
    config = CosmosPolicyConfig()
    with torch.device("meta"):
        expected = CosmosPolicy(config).state_dict()
    sd = convert_state_dict(ckpt, vae)
    if sorted(sd) != sorted(expected):
        raise ValueError(f"missing {sorted(set(expected) - set(sd))}, unexpected {sorted(set(sd) - set(expected))}")
    policy = CosmosPolicy(config)
    policy.load_state_dict(sd, strict=True, assign=True)
    policy.save_pretrained(out_dir)
    return config


def convert_release(release_dir: str | Path, vae_path: str | Path, out_dir: str | Path) -> None:
    """`nvidia/Cosmos-Policy-LIBERO-Predict2-2B` + the Wan2.1 VAE -> `CosmosPolicy` + `CosmosPolicyProcessor` in
    `out_dir`."""
    release_dir, out_dir = Path(release_dir), Path(out_dir)
    config = convert_policy(release_dir / "Cosmos-Policy-LIBERO-Predict2-2B.pt", vae_path, out_dir)
    processor = CosmosPolicyProcessor(
        config,
        released_norm_stats(release_dir / "libero_dataset_statistics.json"),
        text_embeddings=released_text_embeddings(release_dir / "libero_t5_embeddings.pkl"),
    )
    processor.save_pretrained(out_dir)


def main(src: str, vae_path: str, out_dir: str) -> None:
    """`src`: the release's folder, or a bare DiT `.pt` (the base model: policy only, no processor)."""
    convert_policy(src, vae_path, out_dir) if src.endswith(".pt") else convert_release(src, vae_path, out_dir)


if __name__ == "__main__":
    main(*sys.argv[1:])
