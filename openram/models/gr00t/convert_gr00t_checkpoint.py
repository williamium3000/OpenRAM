"""A released GR00T N1.7 checkpoint folder (`nvidia/GR00T-N1.7-LIBERO/<suite>`: config.json, processor_config.json,
statistics.json, embodiment_id.json, sharded bf16 safetensors) + the VLM folder (`nvidia/Cosmos-Reason2-2B`, or
`Qwen/Qwen3-VL-2B-Instruct`, whose config / tokenizer / processor files are byte-identical) -> `Gr00tPolicy` /
`Gr00tProcessor`. Names: `backbone.model.model.{visual,language_model}.*` -> `backbone.*`, `action_head.*` -> `head.*`;
`backbone.model.lm_head.weight` (tied to the embeddings, unused) is dropped. The configs' settings this port
hard-codes are checked. The base model (`nvidia/GR00T-N1.7-3B`) has no LIBERO modality config or statistics: their
fine-tuning takes the modality config from their code (`LIBERO_SIM`) and the statistics from the dataset
(`ipec_statistics`). Convert to an openram checkpoint:
  python -m openram.models.gr00t.convert_gr00t_checkpoint <ckpt_dir> <vlm_dir> <out_dir> [<embodiment_tag>]
"""

from __future__ import annotations

import dataclasses
import json
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

from openram.data.lerobot import LeRobotDataset
from openram.models.backbone.qwen3_vl.modeling_qwen3_vl import check_hf_config
from openram.models.gr00t.configuration_gr00t import Gr00tConfig, Gr00tHeadConfig, cosmos_reason2_2b
from openram.models.gr00t.modeling_gr00t import Gr00tPolicy
from openram.models.gr00t.processing_gr00t import Gr00tProcessor

TAG = "libero_sim"
# Copied from Isaac-GR00T (708617f) gr00t/configs/data/embodiment_configs.py MODALITY_CONFIGS["libero_sim"]
_KEYS = ["x", "y", "z", "roll", "pitch", "yaw", "gripper"]
LIBERO_SIM = {"video": {"delta_indices": [0], "modality_keys": ["image", "wrist_image"]},
              "state": {"delta_indices": [0], "modality_keys": _KEYS},
              "action": {"delta_indices": list(range(16)), "modality_keys": _KEYS, "action_configs": None}}  # fmt: skip
# Copied from Isaac-GR00T (708617f) examples/LIBERO/modality.json: the keys' slices of the IPEC columns
IPEC_SLICES = {"state": dict(zip(_KEYS, [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 8)], strict=True)),
               "action": dict(zip(_KEYS, [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 7)], strict=True))}  # fmt: skip


def rename(key: str) -> str | None:
    if key == "backbone.model.lm_head.weight":
        return None
    if key.startswith("backbone.model.model."):
        return "backbone." + key.removeprefix("backbone.model.model.")
    assert key.startswith("action_head."), key
    return "head." + key.removeprefix("action_head.")


def ipec_statistics(data: LeRobotDataset) -> dict:
    """q01 / q99 per state / action key of an IPEC LIBERO suite as their fine-tuning computes them
    (`calculate_dataset_statistics`: numpy quantiles over every frame's float32 row, then sliced per key by
    modality.json; one dataset, so `merge_statistics` keeps them). `data` must hold both columns."""
    out: dict = {}
    for modality, column in (("state", "observation.state"), ("action", "action")):
        rows = data.columns[column].numpy().astype(np.float32)
        q01, q99 = np.quantile(rows, 0.01, axis=0).tolist(), np.quantile(rows, 0.99, axis=0).tolist()
        out[modality] = {k: {"q01": q01[a:b], "q99": q99[a:b]} for k, (a, b) in IPEC_SLICES[modality].items()}
    return out


def config_from_checkpoint(
    ckpt_dir: str | Path, vlm_dir: str | Path, tag: str = TAG, statistics: dict | None = None
) -> Gr00tConfig:
    """`statistics` ({state / action: {key: {q01, q99}}}): instead of the checkpoint's (fine-tuning on a dataset)."""
    ckpt_dir = Path(ckpt_dir)
    m = json.loads((ckpt_dir / "config.json").read_text())
    p = json.loads((ckpt_dir / "processor_config.json").read_text())["processor_kwargs"]
    stats = statistics or json.loads((ckpt_dir / "statistics.json").read_text())[tag]
    embodiment_id = json.loads((ckpt_dir / "embodiment_id.json").read_text())[tag]
    backbone = cosmos_reason2_2b(m["select_layer"])
    check_hf_config(vlm_dir, dataclasses.replace(backbone, text=dataclasses.replace(backbone.text, num_layers=28)))
    d, v = m["diffusion_model_cfg"], m["vl_self_attention_cfg"]
    head = Gr00tHeadConfig(
        hidden_size=m["hidden_size"], num_heads=d["num_attention_heads"], attention_head_dim=d["attention_head_dim"],
        input_embedding_dim=m.get("input_embedding_dim", 1536), num_layers=d["num_layers"],
        attend_text_every_n_blocks=m.get("attend_text_every_n_blocks", 2), vl_num_layers=v["num_layers"],
        vl_num_heads=v["num_attention_heads"], vl_attention_head_dim=v["attention_head_dim"], dropout=d["dropout"],
        max_seq_len=m["max_seq_len"], max_state_dim=m["max_state_dim"], max_action_dim=m["max_action_dim"],
        action_horizon=m["action_horizon"], max_num_embodiments=m["max_num_embodiments"],
        state_dropout_prob=m["state_dropout_prob"], noise_beta_alpha=m["noise_beta_alpha"],
        noise_beta_beta=m["noise_beta_beta"], noise_s=m["noise_s"], num_timestep_buckets=m["num_timestep_buckets"],
        num_inference_steps=m["num_inference_timesteps"],
    )  # fmt: skip
    # what the port hard-codes (Isaac-GR00T's switches as the released checkpoints set them)
    fixed = {"use_alternate_vl_dit": True, "add_pos_embed": True, "use_vlln": True, "use_future_tokens": False,
             "state_history_length": 1, "strict_vl_padding_mask": None, "strict_action_padding_mask": None,
             "backbone_embedding_dim": backbone.text.hidden_size, "tune_top_llm_layers": 0}  # fmt: skip
    # (`tune_llm` / `tune_visual`: the base model's are True, fine-tuning sets both False; the port freezes the VLM)
    absent = {"strict_vl_padding_mask": None, "strict_action_padding_mask": None, "state_history_length": 1}
    got = {k: m.get(k, absent.get(k)) for k in fixed}
    pfixed = {"use_percentiles": True, "use_mean_std": False, "use_albumentations": True, "letter_box_transform": False,
              "apply_sincos_state_encoding": False, "exclude_state": False}  # fmt: skip
    pgot = {k: p.get(k) for k in pfixed}
    dfixed = {"norm_type": "ada_norm", "interleave_self_attention": True, "final_dropout": True,
              "positional_embeddings": None, "output_dim": m["hidden_size"]}  # fmt: skip
    dgot = {k: d.get(k) for k in dfixed}
    if (got, pgot, dgot) != (fixed, pfixed, dfixed) or v.get("positional_embeddings") is not None:
        raise ValueError(f"{ckpt_dir}: unsupported settings {got} {pgot} {dgot} {v}")
    mc = p["modality_configs"].get(tag) or {TAG: LIBERO_SIM}[tag]
    keys = ("state", "action")
    names = {k: mc[k]["modality_keys"] for k in keys}
    if any(a["rep"] != "ABSOLUTE" for a in mc["action"]["action_configs"] or []):
        raise ValueError("relative actions are not implemented")
    lo = {k: [x for n in names[k] for x in stats[k][n]["q01"]] for k in keys}
    hi = {k: [x for n in names[k] for x in stats[k][n]["q99"]] for k in keys}
    return Gr00tConfig(
        backbone=backbone, head=head, embodiment_id=embodiment_id, chunk=len(mc["action"]["delta_indices"]),
        state_dim=len(lo["state"]), action_dim=len(lo["action"]), state_min=tuple(lo["state"]),
        state_max=tuple(hi["state"]), action_min=tuple(lo["action"]), action_max=tuple(hi["action"]),
        state_dropout_prob=p["state_dropout_prob"], cameras=tuple(mc["video"]["modality_keys"]),
        image_size=p["shortest_image_edge"], crop_fraction=p["crop_fraction"],
        formalize_language=p["formalize_language"],
    )  # fmt: skip


def load_policy(
    ckpt_dir: str | Path, vlm_dir: str | Path, tag: str = TAG, statistics: dict | None = None
) -> Gr00tPolicy:
    """The checkpoint's tensors (bf16 as stored) in a `Gr00tPolicy` built on the meta device (strict); the RoPE
    `inv_freq` buffers computed on the CPU in float32, as `from_pretrained` leaves them."""
    ckpt_dir = Path(ckpt_dir)
    index = json.loads((ckpt_dir / "model.safetensors.index.json").read_text())["weight_map"]
    sd: dict[str, torch.Tensor] = {}
    for shard in sorted(set(index.values())):
        for k, t in load_file(str(ckpt_dir / shard)).items():
            if (name := rename(k)) is not None:
                sd[name] = t
    with torch.device("meta"):
        policy = Gr00tPolicy(config_from_checkpoint(ckpt_dir, vlm_dir, tag, statistics))
    policy.load_state_dict(sd, strict=True, assign=True)
    policy.backbone.reset_rotary()
    return policy.eval()


def load_processor(
    ckpt_dir: str | Path, vlm_dir: str | Path, tag: str = TAG, statistics: dict | None = None
) -> Gr00tProcessor:
    return Gr00tProcessor(
        config_from_checkpoint(ckpt_dir, vlm_dir, tag, statistics), tokenizer_file=Path(vlm_dir) / "tokenizer.json"
    )


def main(ckpt_dir: str, vlm_dir: str, out_dir: str, tag: str = TAG) -> None:
    load_policy(ckpt_dir, vlm_dir, tag).save_pretrained(out_dir)
    load_processor(ckpt_dir, vlm_dir, tag).save_pretrained(out_dir)


if __name__ == "__main__":
    main(*sys.argv[1:])
