"""Released LeWM checkpoints (HF `quentinll/lewm-<env>`: `weights.pt` = the reference `JEPA`'s state dict, `config.json`
= its hydra config) + the env's dataset (for the action statistics the reference computes from it at every run) ->
`LeWMPolicy` / `LeWMProcessor`:
  python -m openram.models.lewm.convert_lewm_checkpoint <model_dir> <dataset.h5> <out_dir>
"""

from __future__ import annotations

import dataclasses
import json
import sys
from pathlib import Path

import torch

from openram.data.lewm import action_stats
from openram.models.lewm.configuration_lewm import EncoderConfig, LeWMConfig, PredictorConfig
from openram.models.lewm.modeling_lewm import LeWMPolicy
from openram.models.lewm.processing_lewm import LeWMProcessor

VIT_TINY = {"hidden_size": 192, "num_layers": 12, "num_heads": 3, "intermediate_size": 768}  # vit_hf("tiny")


def config_from_hf(model_dir: str | Path, dataset: str | Path) -> LeWMConfig:
    hf = json.loads((Path(model_dir) / "config.json").read_text())
    enc, pred, act = hf["encoder"], hf["predictor"], hf["action_encoder"]
    if pred.get("emb_dropout", 0.0) != 0.0:  # LeWMConfig has none: a silent difference in training
        raise ValueError(f"{model_dir}: predictor emb_dropout is not supported")
    stats = action_stats(dataset)
    action_dim = len(stats["action_mean"])
    return LeWMConfig(
        encoder=EncoderConfig(image_size=enc["image_size"], patch_size=enc["patch_size"], **VIT_TINY),
        predictor=PredictorConfig(
            depth=pred["depth"],
            heads=pred["heads"],
            dim_head=pred["dim_head"],
            mlp_dim=pred["mlp_dim"],
            dropout=pred["dropout"],
        ),
        embed_dim=pred["hidden_dim"],
        projector_hidden=hf["projector"]["hidden_dim"],
        action_dim=action_dim,
        frameskip=act["input_dim"] // action_dim,
        history_size=pred["num_frames"],
        **stats,
    )


def load_policy(model_dir: str | Path, config: LeWMConfig) -> LeWMPolicy:
    sd = torch.load(Path(model_dir) / "weights.pt", map_location="cpu", weights_only=True)
    policy = LeWMPolicy(config)
    policy.load_state_dict(sd, strict=True)
    return policy.eval()


def main(model_dir: str, dataset: str, out_dir: str) -> None:
    config = config_from_hf(model_dir, dataset)
    load_policy(model_dir, config).save_pretrained(out_dir)
    LeWMProcessor(config).save_pretrained(out_dir)
    print(json.dumps(dataclasses.asdict(config), indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:])
