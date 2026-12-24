"""A released `ginwind/VLA-JEPA` run folder (`config.yaml` dump in `config.json`, `dataset_statistics.json`,
`checkpoints/*.pt` — `accelerator.get_state_dict`, all bf16) -> `VLAJEPAPolicy` / `VLAJEPAProcessor`. Names:
`qwen_vl_interface.model.model.*` -> `backbone.*` (the unused `lm_head` dropped), `action_model.*` -> `head.*`,
`vj_predictor.*` -> `wm.*` (1:1), `vj_encoder.encoder.*` -> `encoder.*` (the HF renames of `load_vjepa2`; the HF
model's own `predictor.*` dropped). Tensors keep their stored bf16, as the reference eval server runs them. The
tokenizer: the base Qwen3-VL-2B `tokenizer.json` with the reference's added action / embodied tokens
(`expand_tokenizer`; they stay below the embedding size, which is never resized).
  python -m openram.models.vla_jepa.convert_vla_jepa_checkpoint <run_dir> <qwen3_vl_dir> <out_dir> [<ckpt_name>]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
from tokenizers import AddedToken, Tokenizer

from openram.models.vla_jepa.configuration_vla_jepa import VLAJEPAConfig
from openram.models.vla_jepa.modeling_vla_jepa import VLAJEPAPolicy, block_causal_mask
from openram.models.vla_jepa.processing_vla_jepa import VLAJEPAProcessor


def rename(key: str) -> str | None:
    """The reference's tensor name -> ours (None: not loaded)."""
    if key == "qwen_vl_interface.model.lm_head.weight" or key.startswith("vj_encoder.predictor."):
        return None
    if key.startswith("qwen_vl_interface.model.model."):
        return "backbone." + key.removeprefix("qwen_vl_interface.model.model.")
    if key.startswith("vj_encoder.encoder."):
        key = "encoder." + key.removeprefix("vj_encoder.encoder.")
        return key.replace("encoder.layer.", "encoder.layers.", 1).replace(".patch_embeddings.", ".")
    for old, new in (("action_model.", "head."), ("vj_predictor.", "wm.")):
        if key.startswith(old):
            return new + key.removeprefix(old)
    raise ValueError(f"unexpected tensor {key}")


def config_from_run(run_dir: str | Path) -> VLAJEPAConfig:
    """Our config (its defaults are the released LIBERO run) checked against the run's `config.json` dump and
    `dataset_statistics.json`."""
    run_dir = Path(run_dir)
    dump = json.loads((run_dir / "config.json").read_text())
    config = VLAJEPAConfig(cot_prompt=dump["datasets"]["vla_data"]["CoT_prompt"])
    a, v = dump["framework"]["action_model"], dump["framework"]["vj2_model"]
    h = config.head
    expected = {
        "action_model_type": "DiT-B", "hidden_size": h.hidden_size, "action_dim": config.action_dim,
        "state_dim": config.state_dim, "future_action_window_size": config.chunk - 1, "add_pos_embed": True,
        "max_seq_len": h.max_seq_len, "noise_beta_alpha": h.noise_beta_alpha, "noise_beta_beta": h.noise_beta_beta,
        "noise_s": h.noise_s, "num_timestep_buckets": h.num_timestep_buckets,
        "num_inference_timesteps": h.num_inference_steps, "num_target_vision_tokens": h.num_future_tokens,
    }  # fmt: skip
    if wrong := {k: a[k] for k, v_ in expected.items() if a[k] != v_}:
        raise ValueError(f"action_model differs from the defaults: {wrong}")
    d = a["diffusion_model_cfg"]
    if (d["num_layers"], d["dropout"], d["interleave_self_attention"]) != (h.num_layers, h.dropout, True):
        raise ValueError(f"diffusion_model_cfg differs from the defaults: {d}")
    if (v["num_frames"], v["depth"], v["num_heads"], v["num_action_tokens_per_timestep"],
            v["num_embodied_action_tokens_per_instruction"]) != (
            config.num_frames, config.wm.num_layers, config.wm.num_heads, config.wm.action_tokens,
            config.embodied_tokens):  # fmt: skip
        raise ValueError(f"vj2_model differs from the defaults: {v}")
    stats = json.loads((run_dir / "dataset_statistics.json").read_text())
    ((_, stats),) = stats.items()
    action = stats["action"]
    if (tuple(action["min"]), tuple(action["max"]), tuple(action["mask"])) != (
            config.action_min, config.action_max, config.action_mask):  # fmt: skip
        raise ValueError(f"dataset_statistics differ from the defaults: {action}")
    return config


def load_policy(run_dir: str | Path, ckpt_name: str | None = None) -> VLAJEPAPolicy:
    """The checkpoint's tensors (bf16, as stored) in a `VLAJEPAPolicy` built on the meta device (strict)."""
    config = config_from_run(run_dir)
    (ckpt,) = (
        [Path(run_dir) / "checkpoints" / ckpt_name] if ckpt_name else (Path(run_dir) / "checkpoints").glob("*.pt")
    )
    sd = {}
    for key, value in torch.load(ckpt, map_location="cpu", weights_only=True).items():
        if (ours := rename(key)) is not None:
            sd[ours] = value
    with torch.device("meta"):
        policy = VLAJEPAPolicy(config)
    policy.load_state_dict(sd, strict=True, assign=True)
    policy.backbone.reset_rotary()  # non-persistent buffers stay meta after an assign load
    c = config.wm
    mask = block_causal_mask(c.steps, c.grid_size, c.grid_size, add_tokens=c.action_tokens)
    policy.wm.register_buffer("attn_mask", mask, persistent=False)
    return policy.eval()


def write_tokenizer(qwen3_vl_dir: str | Path, out_dir: str | Path, config: VLAJEPAConfig) -> Path:
    """The base `tokenizer.json` with the action and embodied tokens appended in the reference's order (sequential
    ids from the base length; asserted against the config's)."""
    tokenizer = Tokenizer.from_file(str(Path(qwen3_vl_dir) / "tokenizer.json"))
    tokens = [f"<|action_{i}|>" for i in range(config.num_action_tokens)] + ["<|embodied_action|>"]
    tokenizer.add_special_tokens([AddedToken(t, normalized=False, special=True) for t in tokens])
    ids = [tokenizer.token_to_id(t) for t in tokens]
    if ids != list(range(config.action_token_start, config.action_token_start + len(tokens))):
        raise ValueError(f"added token ids {ids[0]}..{ids[-1]} differ from the config's")
    if config.embodied_token_id != ids[-1]:
        raise ValueError("embodied_token_id differs from the config's")
    out = Path(out_dir) / "tokenizer.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    tokenizer.save(str(out))
    return out


def main(run_dir: str, qwen3_vl_dir: str, out_dir: str, ckpt_name: str | None = None) -> None:
    config = config_from_run(run_dir)
    tokenizer_file = write_tokenizer(qwen3_vl_dir, out_dir, config)
    load_policy(run_dir, ckpt_name).save_pretrained(out_dir)
    VLAJEPAProcessor(config, tokenizer_file=tokenizer_file).save_pretrained(out_dir)


if __name__ == "__main__":
    main(*sys.argv[1:])
