"""A StarVLA run directory (`config.yaml`, `dataset_statistics.json`, `checkpoints/steps_N_pytorch_model.pt`: the
full bf16 state dict) -> `StarVLAPolicy` / `StarVLAProcessor`. Supported frameworks: QwenOFT, QwenGR00T, QwenPI,
QwenFast on Qwen3-VL or Qwen2.5-VL (the base VLM's config.json `model_type`), and WanOFT (the base model:
Wan2.2-TI2V-5B-Diffusers). Names: `qwen_vl_interface.model.model.{visual,language_model}.*` -> `backbone.*`; the
head's `action_model.*` -> `head.*` (QwenOFT / WanOFT: renamed per `HEAD_NAMES`; the flow heads: as is, the unused
`state_encoder` (and QwenPI's DiT output layers) dropped); `qwen_vl_interface.model.lm_head.weight` (= the tied
embeddings; the hidden states do not use it) is dropped. WanOFT: `backbone.{text_encoder,transformer,vae}.*`
(transformers' UMT5, diffusers' Wan DiT and VAE) -> `backbone.{text_encoder,dit,vae}.*` per `WAN_NAMES` (the tied
`encoder.embed_tokens` dropped), `action_query_proj.*` -> `query_proj.*`.
The base folder supplies the configs (checked) and the tokenizer.json. Convert to an openram checkpoint:
  python -m openram.models.starvla.convert_starvla_checkpoint <run_dir> <base_dir> <out_dir> [<fast_dir>]
"""

from __future__ import annotations

import dataclasses
import json
import re
import sys
from pathlib import Path
from typing import Literal

import torch
import yaml
from safetensors.torch import load_file

from openram.models.backbone.qwen2_5_vl import Qwen2_5VLConfig, load_qwen2_5_vl
from openram.models.backbone.qwen2_5_vl import modeling_qwen2_5_vl as m25
from openram.models.backbone.qwen3_vl import Qwen3VLConfig, load_qwen3_vl
from openram.models.backbone.qwen3_vl import modeling_qwen3_vl as m3
from openram.models.backbone.wan.vae import LATENT_MEAN, LATENT_STD
from openram.models.starvla.configuration_starvla import (
    CosmosWMConfig,
    FASTHeadConfig,
    GR00THeadConfig,
    LayerwiseFMHeadConfig,
    StarVLAConfig,
    WanWMConfig,
)
from openram.models.starvla.modeling_starvla import (
    CosmosWorldModel,
    FASTHead,
    Float32Linear,
    StarVLAPolicy,
    WanWorldModel,
    build_head,
)
from openram.models.starvla.processing_starvla import StarVLAProcessor

HEAD_NAMES = [
    (r"^layer_norm1\.", "norm_in."),
    (r"^fc1\.", "fc_in."),
    (r"^mlp_resnet_blocks\.(\d+)\.ffn\.0\.", r"blocks.\1.norm."),
    (r"^mlp_resnet_blocks\.(\d+)\.ffn\.1\.", r"blocks.\1.fc."),
    (r"^layer_norm2\.", "norm_out."),
    (r"^fc2\.", "fc_out."),
]


# WanOFT's world model, applied in order to `backbone.*` minus the prefix (transformers' UMT5, diffusers' Wan)
WAN_NAMES = [
    (r"^text_encoder\.shared\.", "text_encoder.token_embedding."),
    (r"^text_encoder\.encoder\.final_layer_norm\.", "text_encoder.norm."),
    (r"^text_encoder\.encoder\.block\.(\d+)\.layer\.0\.SelfAttention\.relative_attention_bias\.",
     r"text_encoder.blocks.\1.pos_embedding.embedding."),
    (r"^text_encoder\.encoder\.block\.(\d+)\.layer\.0\.SelfAttention\.", r"text_encoder.blocks.\1.attn."),
    (r"^text_encoder\.encoder\.block\.(\d+)\.layer\.0\.layer_norm\.", r"text_encoder.blocks.\1.norm1."),
    (r"^text_encoder\.encoder\.block\.(\d+)\.layer\.1\.layer_norm\.", r"text_encoder.blocks.\1.norm2."),
    (r"^text_encoder\.encoder\.block\.(\d+)\.layer\.1\.DenseReluDense\.", r"text_encoder.blocks.\1.ffn."),
    (r"\.ffn\.wi_0\.", ".ffn.gate.0."), (r"\.ffn\.wi_1\.", ".ffn.fc1."), (r"\.ffn\.wo\.", ".ffn.fc2."),
    (r"^transformer\.", "dit."),
    (r"^dit\.condition_embedder\.text_embedder\.linear_(\d)\.", lambda m: f"dit.text_embedding.{2 * int(m[1]) - 2}."),
    (r"^dit\.condition_embedder\.time_embedder\.linear_(\d)\.", lambda m: f"dit.time_embedding.{2 * int(m[1]) - 2}."),
    (r"^dit\.condition_embedder\.time_proj\.", "dit.time_projection.1."),
    (r"\.attn1\.", ".self_attn."), (r"\.attn2\.", ".cross_attn."),
    (r"_attn\.to_([qkv])\.", r"_attn.\1."), (r"_attn\.to_out\.0\.", "_attn.o."),
    (r"^(dit\.blocks\.\d+)\.norm2\.", r"\1.norm3."),
    (r"\.ffn\.net\.0\.proj\.", ".ffn.0."), (r"\.ffn\.net\.2\.", ".ffn.2."),
    (r"^(dit\.blocks\.\d+)\.scale_shift_table$", r"\1.modulation"),
    (r"^dit\.proj_out\.", "dit.head.head."), (r"^dit\.scale_shift_table$", "dit.head.modulation"),
    (r"(resnets\.\d+)\.norm1\.", r"\1.residual.0."), (r"(resnets\.\d+)\.conv1\.", r"\1.residual.2."),
    (r"(resnets\.\d+)\.norm2\.", r"\1.residual.3."), (r"(resnets\.\d+)\.conv2\.", r"\1.residual.6."),
    (r"(resnets\.\d+)\.conv_shortcut\.", r"\1.shortcut."),
    (r"^vae\.quant_conv\.", "vae.conv1."), (r"^vae\.post_quant_conv\.", "vae.conv2."),
    (r"(coder)\.conv_in\.", r"\1.conv1."), (r"(coder)\.norm_out\.", r"\1.head.0."), (r"(coder)\.conv_out\.", r"\1.head.2."),
    (r"\.down_blocks\.(\d+)\.resnets\.", r".downsamples.\1.downsamples."),
    (r"\.down_blocks\.(\d+)\.downsampler\.", r".downsamples.\1.downsamples.2."),
    (r"\.up_blocks\.(\d+)\.resnets\.", r".upsamples.\1.upsamples."),
    (r"\.up_blocks\.(\d+)\.upsampler\.", r".upsamples.\1.upsamples.3."),
    (r"\.mid_block\.resnets\.0\.", ".middle.0."), (r"\.mid_block\.attentions\.0\.", ".middle.1."),
    (r"\.mid_block\.resnets\.1\.", ".middle.2."),
]  # fmt: skip


# CosmoPredict2GR00T's world model, applied in order to `backbone.*` minus the prefix (transformers' T5,
# diffusers' CosmosTransformer3DModel and AutoencoderKLWan with Wan2.1's flat `down_blocks`; the VAE's decoder and
# `post_quant_conv` are dropped: our encoder has no decoder)
COSMOS_NAMES = [
    (r"^text_encoder\.shared\.", "text_encoder.token_embedding."),
    (r"^text_encoder\.encoder\.final_layer_norm\.", "text_encoder.norm."),
    (r"^text_encoder\.encoder\.block\.(\d+)\.layer\.0\.SelfAttention\.relative_attention_bias\.",
     r"text_encoder.blocks.\1.pos_embedding.embedding."),
    (r"^text_encoder\.encoder\.block\.(\d+)\.layer\.0\.SelfAttention\.", r"text_encoder.blocks.\1.attn."),
    (r"^text_encoder\.encoder\.block\.(\d+)\.layer\.0\.layer_norm\.", r"text_encoder.blocks.\1.norm1."),
    (r"^text_encoder\.encoder\.block\.(\d+)\.layer\.1\.layer_norm\.", r"text_encoder.blocks.\1.norm2."),
    (r"^text_encoder\.encoder\.block\.(\d+)\.layer\.1\.DenseReluDense\.", r"text_encoder.blocks.\1.ffn."),
    (r"\.ffn\.wi\.", ".ffn.fc1."), (r"\.ffn\.wo\.", ".ffn.fc2."),
    (r"^transformer\.", "dit."),
    (r"^dit\.patch_embed\.proj\.", "dit.x_embedder.proj.1."),
    (r"^dit\.time_embed\.t_embedder\.", "dit.t_embedder.1."),
    (r"^dit\.time_embed\.norm\.", "dit.t_embedding_norm."),
    (r"^dit\.transformer_blocks\.", "dit.blocks."),
    (r"^(dit\.blocks\.\d+)\.norm1\.linear_(\d)\.", r"\1.adaln_modulation_self_attn.\2."),
    (r"^(dit\.blocks\.\d+)\.norm2\.linear_(\d)\.", r"\1.adaln_modulation_cross_attn.\2."),
    (r"^(dit\.blocks\.\d+)\.norm3\.linear_(\d)\.", r"\1.adaln_modulation_mlp.\2."),
    (r"\.attn1\.", ".self_attn."), (r"\.attn2\.", ".cross_attn."),
    (r"_attn\.to_([qkv])\.", r"_attn.\1_proj."), (r"_attn\.to_out\.0\.", "_attn.output_proj."),
    (r"_attn\.norm_([qk])\.", r"_attn.\1_norm."),
    (r"\.ff\.net\.0\.proj\.", ".mlp.layer1."), (r"\.ff\.net\.2\.", ".mlp.layer2."),
    (r"^dit\.norm_out\.linear_(\d)\.", r"dit.final_layer.adaln_modulation.\1."),
    (r"^dit\.proj_out\.", "dit.final_layer.linear."),
    (r"^vae\.quant_conv\.", "vae.conv1."),
    (r"^vae\.encoder\.conv_in\.", "vae.encoder.conv1."),
    (r"^vae\.encoder\.norm_out\.", "vae.encoder.head.0."), (r"^vae\.encoder\.conv_out\.", "vae.encoder.head.2."),
    (r"^vae\.encoder\.down_blocks\.", "vae.encoder.downsamples."),
    (r"^vae\.encoder\.mid_block\.resnets\.0\.", "vae.encoder.middle.0."),
    (r"^vae\.encoder\.mid_block\.attentions\.0\.", "vae.encoder.middle.1."),
    (r"^vae\.encoder\.mid_block\.resnets\.1\.", "vae.encoder.middle.2."),
    (r"^(vae\.encoder\.(?:downsamples\.\d+|middle\.[02]))\.norm1\.", r"\1.residual.0."),
    (r"^(vae\.encoder\.(?:downsamples\.\d+|middle\.[02]))\.conv1\.", r"\1.residual.2."),
    (r"^(vae\.encoder\.(?:downsamples\.\d+|middle\.[02]))\.norm2\.", r"\1.residual.3."),
    (r"^(vae\.encoder\.(?:downsamples\.\d+|middle\.[02]))\.conv2\.", r"\1.residual.6."),
    (r"^(vae\.encoder\.downsamples\.\d+)\.conv_shortcut\.", r"\1.shortcut."),
]  # fmt: skip


HEADS: dict[str, Literal["oft", "gr00t", "pi", "fast"]] = {
    "QwenOFT": "oft", "QwenGR00T": "gr00t", "QwenPI": "pi", "QwenFast": "fast",
    "WanOFT": "oft", "WanGR00T": "gr00t", "WanPI": "pi",
    "CosmoPredict2OFT": "oft", "CosmoPredict2GR00T": "gr00t", "CosmoPredict2PI": "pi",
}  # fmt: skip
WM_NAMES = tuple(n for n in HEADS if n.startswith(("Wan", "CosmoPredict2")))


def rename(key: str, head: str = "oft", wm: Literal["wan", "cosmos"] = "wan") -> str | None:
    """The reference's tensor name -> ours (None: not loaded). `head`: the config's (QwenPI's DiT output layers are
    unused); `wm`: the world model's name table for `backbone.*` keys."""
    if key in ("qwen_vl_interface.model.lm_head.weight", "backbone.text_encoder.encoder.embed_tokens.weight"):
        return None  # (tied to the embeddings)
    if wm == "cosmos" and re.match(r"backbone\.vae\.(decoder|post_quant_conv)\.", key):
        return None  # our Wan2.1 VAE is encoder-only
    if key.startswith("backbone."):  # a world model (WanOFT / CosmoPredict2GR00T)
        k = key.removeprefix("backbone.")
        for pattern, repl in WAN_NAMES if wm == "wan" else COSMOS_NAMES:
            k = re.sub(pattern, repl, k)
        return "backbone." + k
    if key.startswith("action_query_proj."):
        return "query_proj." + key.removeprefix("action_query_proj.")
    if head == "pi" and key.startswith("action_model.model.proj_out_"):
        return None
    if key.startswith("qwen_vl_interface.model.model."):
        return "backbone." + key.removeprefix("qwen_vl_interface.model.model.")
    if key.startswith("action_model.model."):  # QwenOFT's MLP-ResNet
        k = key.removeprefix("action_model.model.")
        for pattern, repl in HEAD_NAMES:
            k, n = re.subn(pattern, repl, k)
            if n:
                return "head." + k
    if key.startswith("action_model.state_encoder."):  # the flow heads', unused: LIBERO runs feed no state
        return None
    if re.match(
        r"action_model\.(model\.(timestep_encoder|transformer_blocks|proj_out_)|action_encoder\.|"
        r"action_decoder\.|future_tokens\.|position_embedding\.)",
        key,
    ):  # QwenGR00T's flow-matching head
        return "head." + key.removeprefix("action_model.")
    raise ValueError(f"unexpected tensor {key}")


def wan_config(base: Path) -> WanWMConfig:
    """`WanWMConfig()`, checked against the Wan2.2-TI2V-5B-Diffusers folder's component configs."""
    c = WanWMConfig()
    d, t = c.dit, c.text
    want = {
        "transformer": {"in_channels": d.in_dim, "out_channels": d.out_dim, "num_attention_heads": d.num_heads,
                        "attention_head_dim": d.attn_head_dim, "ffn_dim": d.ffn_dim, "freq_dim": d.freq_dim,
                        "text_dim": d.text_dim, "num_layers": d.num_layers, "patch_size": list(d.patch_size),
                        "eps": d.eps, "rope_max_seq_len": d.rope_max_seq_len, "cross_attn_norm": True,
                        "qk_norm": "rms_norm_across_heads", "image_dim": None, "added_kv_proj_dim": None},
        "text_encoder": {"vocab_size": t.vocab, "d_model": t.dim, "d_kv": t.dim_attn // t.num_heads, "d_ff": t.dim_ffn,
                         "num_heads": t.num_heads, "num_layers": t.num_layers,
                         "relative_attention_num_buckets": t.num_buckets, "relative_attention_max_distance": 128,
                         "dense_act_fn": "gelu_new", "is_gated_act": True, "layer_norm_epsilon": 1e-6},
        "vae": {"base_dim": c.vae_dim, "decoder_base_dim": c.vae_dec_dim, "z_dim": 48, "dim_mult": [1, 2, 4, 4],
                "num_res_blocks": 2, "temperal_downsample": [False, True, True], "is_residual": True, "patch_size": 2,
                "attn_scales": [], "latents_mean": LATENT_MEAN, "latents_std": LATENT_STD},
    }  # fmt: skip
    for sub, fields in want.items():
        got = json.loads((base / sub / "config.json").read_text())
        bad = {k: got.get(k) for k, v in fields.items() if got.get(k) != v}
        if bad:
            raise ValueError(f"{base}/{sub}/config.json: {bad} differ from WanWMConfig")
    return c


def cosmos_config(base: Path) -> CosmosWMConfig:
    """`CosmosWMConfig()`, checked against the Cosmos-Predict2-2B-Video2World folder's component configs."""
    from openram.models.backbone.cosmos_predict2.tokenizer import LATENT_MEAN as MEAN21
    from openram.models.backbone.cosmos_predict2.tokenizer import LATENT_STD as STD21

    c = CosmosWMConfig()
    d, t = c.dit, c.text
    want = {
        "transformer": {"in_channels": d.in_channels + 1, "out_channels": d.out_channels,
                        "num_attention_heads": d.num_heads, "attention_head_dim": d.model_channels // d.num_heads,
                        "num_layers": d.num_blocks, "mlp_ratio": d.mlp_ratio,
                        "text_embed_dim": d.crossattn_emb_channels, "adaln_lora_dim": d.adaln_lora_dim,
                        "max_size": [d.max_frames, d.max_img_h, d.max_img_w],
                        "patch_size": [d.patch_temporal, d.patch_spatial, d.patch_spatial],
                        "rope_scale": [d.rope_t_extrapolation_ratio, d.rope_h_extrapolation_ratio,
                                       d.rope_w_extrapolation_ratio],
                        "concat_padding_mask": True, "extra_pos_embed_type": None},
        "text_encoder": {"vocab_size": t.vocab, "d_model": t.dim, "d_kv": t.dim_attn // t.num_heads,
                         "d_ff": t.dim_ffn, "num_heads": t.num_heads, "num_layers": t.num_layers,
                         "relative_attention_num_buckets": t.num_buckets, "relative_attention_max_distance": 128,
                         "feed_forward_proj": "relu", "is_gated_act": False, "layer_norm_epsilon": 1e-6},
        "vae": {"base_dim": 96, "z_dim": 16, "dim_mult": [1, 2, 4, 4], "num_res_blocks": 2,
                "temperal_downsample": [False, True, True], "attn_scales": [], "latents_mean": MEAN21,
                "latents_std": STD21},
        "scheduler": {"sigma_data": 1.0},
    }  # fmt: skip
    for sub, fields in want.items():
        name = "scheduler_config.json" if sub == "scheduler" else "config.json"
        got = json.loads((base / sub / name).read_text())
        bad = {k: got.get(k) for k, v in fields.items() if got.get(k) != v}
        if bad:
            raise ValueError(f"{base}/{sub}/{name}: {bad} differ from CosmosWMConfig")
    return c


def backbone_config(base_vlm: str | Path) -> Qwen3VLConfig | Qwen2_5VLConfig:
    """The backbone of the base VLM folder (its config.json `model_type`), checked against the folder's config.json."""
    hf = json.loads((Path(base_vlm) / "config.json").read_text())
    model_type = hf["model_type"]
    if model_type == "qwen2_5_vl":  # (vocab: -Action adds QwenFast's tokens)
        c = Qwen2_5VLConfig()
        vocab = hf.get("text_config", hf)["vocab_size"]
        c = dataclasses.replace(c, text=dataclasses.replace(c.text, vocab_size=vocab))
        m25.check_hf_config(base_vlm, c.text, c.vision, c.token_ids.image_pad, c.token_ids.vision_start)
        return c
    if model_type == "qwen3_vl":
        c = Qwen3VLConfig()
        vocab = hf.get("text_config", hf)["vocab_size"]
        c = dataclasses.replace(c, text=dataclasses.replace(c.text, vocab_size=vocab))
        m3.check_hf_config(base_vlm, c)
        return c
    raise ValueError(f"{base_vlm}: unsupported model_type {model_type!r}")


def config_from_run(run_dir: Path, base_vlm: str | Path) -> StarVLAConfig:
    """Our config from the run's config.yaml (framework, chunk, CoT prompt: absent = the bare instruction, as the
    reference), `dataset_statistics.json` (one embodiment: min / max / mask) and the base VLM's backbone."""
    cfg = yaml.safe_load((run_dir / "config.yaml").read_text())
    fw, data = cfg["framework"], cfg["datasets"]["vla_data"]
    am = fw["action_model"]
    if fw["name"] not in HEADS or am.get("past_action_window_size", 0) != 0 or "image_size" in data:
        raise ValueError(f"{run_dir}/config.yaml: only {sorted(HEADS)} without past actions or a server-side resize")
    (stats,) = json.loads((run_dir / "dataset_statistics.json").read_text()).values()
    a = stats["action"]
    gr00t = GR00THeadConfig()
    if HEADS[fw["name"]] == "gr00t":
        dit = am["diffusion_model_cfg"]
        if (am["action_model_type"], dit["norm_type"], dit.get("positional_embeddings"), dit["final_dropout"],
                am["add_pos_embed"]) != ("DiT-B", "ada_norm", None, True, True):  # fmt: skip
            raise ValueError(f"{run_dir}/config.yaml: only the released DiT-B gr00t-head configuration")
        # the repeat count: the world-model frameworks read it from action_model (default 4), QwenGR00T from trainer
        repeats = (am if fw["name"] in WM_NAMES else cfg["trainer"]).get("repeated_diffusion_steps", 4)
        gr00t = GR00THeadConfig(
            hidden_size=am["hidden_size"], num_layers=dit["num_layers"], dropout=dit["dropout"],
            interleave_self_attention=dit["interleave_self_attention"], max_seq_len=am["max_seq_len"],
            num_future_tokens=am["num_target_vision_tokens"], noise_beta_alpha=am["noise_beta_alpha"],
            noise_beta_beta=am["noise_beta_beta"], noise_s=am["noise_s"], num_timestep_buckets=am["num_timestep_buckets"],
            num_inference_steps=am["num_inference_timesteps"], repeated_diffusion_steps=repeats,
        )  # fmt: skip
    pi = LayerwiseFMHeadConfig()
    if HEADS[fw["name"]] == "pi":
        dit = am["diffusion_model_cfg"]
        if (dit["norm_type"], dit.get("positional_embeddings"), dit["final_dropout"], am["add_pos_embed"]) != (
            "ada_norm",
            None,
            True,
            True,
        ):
            raise ValueError(f"{run_dir}/config.yaml: only QwenPI's released configuration")
        pi = LayerwiseFMHeadConfig(
            dropout=dit["dropout"], max_seq_len=am["max_seq_len"], num_future_tokens=am["num_target_vision_tokens"],
            noise_beta_alpha=am["noise_beta_alpha"], noise_beta_beta=am["noise_beta_beta"], noise_s=am["noise_s"],
            num_timestep_buckets=am["num_timestep_buckets"], num_inference_steps=am["num_inference_timesteps"],
            # QwenPI hardcodes 2 in its forward ("NO repeat for big action FM"), ignoring the config; the
            # world-model PI frameworks read action_model's (default 2)
            repeated_diffusion_steps=am.get("repeated_diffusion_steps", 2) if fw["name"] in WM_NAMES else 2,
        )  # fmt: skip
    fast = FASTHeadConfig()
    if fw["name"] == "QwenFast":  # the base VLM's generation config and added action tokens
        g = json.loads((Path(base_vlm) / "generation_config.json").read_text())
        first = json.loads((Path(base_vlm) / "added_tokens.json").read_text())["<robot_action_0>"]
        fast = FASTHeadConfig(action_token_min=first, do_sample=g.get("do_sample", False),
                              repetition_penalty=g.get("repetition_penalty", 1.0),
                              temperature=g["temperature"], top_k=g["top_k"], top_p=g["top_p"],
                              eos_token_ids=tuple(g["eos_token_id"]), pad_token_id=g["pad_token_id"])  # fmt: skip
    backbone = (wan_config(Path(base_vlm)) if fw["name"].startswith("Wan")
                else cosmos_config(Path(base_vlm)) if fw["name"].startswith("CosmoPredict2")
                else backbone_config(base_vlm))  # fmt: skip
    return StarVLAConfig(backbone=backbone, head=HEADS[fw["name"]], gr00t=gr00t, pi=pi, fast=fast,
                         chunk=am["future_action_window_size"] + 1, action_dim=am["action_dim"],
                         cot_prompt=data.get("CoT_prompt", "{instruction}"), action_min=tuple(a["min"]),
                         action_max=tuple(a["max"]), action_mask=tuple(a["mask"]))  # fmt: skip


def load_policy(run_dir: str | Path, base_vlm: str | Path) -> StarVLAPolicy:
    """The run's weights (bf16, as stored) in a `StarVLAPolicy` built on the meta device (strict); RoPE `inv_freq`
    computed in float32, as `from_pretrained` leaves it. Both the reference's LIBERO server (`.to(torch.bfloat16)`) and
    its DeepSpeed bf16 training then round `inv_freq` too: eval = `policy.to(torch.bfloat16)`, training = `to_dtype`."""
    run_dir = Path(run_dir)
    config = config_from_run(run_dir, base_vlm)
    (ckpt,) = (run_dir / "checkpoints").glob("steps_*_pytorch_model.pt")
    sd = torch.load(ckpt, map_location="cpu", mmap=True, weights_only=True)
    wm: Literal["wan", "cosmos"] = "cosmos" if isinstance(config.backbone, CosmosWMConfig) else "wan"
    sd = {n: v for k, v in sd.items() if (n := rename(k, config.head, wm)) is not None}
    if config.head == "fast":  # the LM head, tied to the embeddings (the stored copy is dropped)
        sd["head.lm_head.weight"] = sd["backbone.language_model.embed_tokens.weight"]
    with torch.device("meta"):
        policy = StarVLAPolicy(config)
    policy.load_state_dict(sd, strict=True, assign=True)
    if isinstance(policy.backbone, WanWorldModel):
        policy.backbone.reset_buffers()
        return policy.eval()
    if isinstance(policy.backbone, CosmosWorldModel):  # (no buffers: its RoPE tables are built per forward)
        return policy.eval()
    if isinstance(policy.head, FASTHead):
        policy.head.lm_head.weight = policy.backbone.language_model.embed_tokens.weight
    policy.backbone.reset_rotary()
    return policy.eval()


def load_wan(base: Path, config: WanWMConfig) -> WanWorldModel:
    """The Wan2.2-TI2V-5B-Diffusers folder's UMT5, DiT and VAE (`from_pretrained(torch_dtype=torch.bfloat16)`: bf16) in
    a `WanWorldModel` built on the meta device (strict)."""
    sd = {}
    for sub in ("text_encoder", "transformer", "vae"):
        for f in sorted((base / sub).glob("*.safetensors")):
            sd |= {n: v.bfloat16() for k, v in load_file(str(f)).items() if (n := rename(f"backbone.{sub}.{k}"))}
    with torch.device("meta"):
        model = WanWorldModel(config)
    model.load_state_dict({k.removeprefix("backbone."): v for k, v in sd.items()}, strict=True, assign=True)
    model.reset_buffers()
    return model


def load_cosmos(base: Path, config: CosmosWMConfig) -> CosmosWorldModel:
    """The Cosmos-Predict2-2B-Video2World folder's T5, DiT and Wan2.1 VAE (bf16, as the reference loads them) in a
    `CosmosWorldModel` built on the meta device (strict; the VAE's decoder keys are dropped)."""
    sd = {}
    for sub in ("text_encoder", "transformer", "vae"):
        for f in sorted((base / sub).glob("*.safetensors")):
            sd |= {n: v.bfloat16() for k, v in load_file(str(f)).items()
                   if (n := rename(f"backbone.{sub}.{k}", wm="cosmos"))}  # fmt: skip
    with torch.device("meta"):
        model = CosmosWorldModel(config)
    model.load_state_dict({k.removeprefix("backbone."): v for k, v in sd.items()}, strict=True, assign=True)
    return model


def init_policy(base_vlm: str | Path, config: StarVLAConfig | None = None) -> StarVLAPolicy:
    """The training start (`build_framework`): the base VLM's weights (bf16, as `from_pretrained(dtype=torch.bfloat16)`
    loads them; WanOFT: the Wan2.2-TI2V-5B-Diffusers folder's) and a freshly initialized head (float32, torch's default
    init; GR00T's embeddings N(0, 0.02); WanOFT's `query_proj` too)."""
    config = config or StarVLAConfig()
    with torch.device("meta"):
        policy = StarVLAPolicy(config)
    b = config.backbone
    policy.head = build_head(config)
    if isinstance(b, WanWMConfig):
        policy.backbone = load_wan(Path(base_vlm), b)
    elif isinstance(b, CosmosWMConfig):
        policy.backbone = load_cosmos(Path(base_vlm), b)
    else:
        policy.backbone = (
            load_qwen2_5_vl(base_vlm, b) if isinstance(b, Qwen2_5VLConfig) else load_qwen3_vl(base_vlm, b)
        )
        if isinstance(policy.head, FASTHead):
            policy.head.lm_head.weight = policy.backbone.language_model.embed_tokens.weight
    if isinstance(b, (WanWMConfig, CosmosWMConfig)) and config.head == "oft":  # `action_query_proj`, freshly drawn
        policy.query_proj = Float32Linear(config.width, config.chunk * config.width)
    policy.post_init()  # (the frozen modules of the new backbone)
    return policy


def load_processor(run_dir: str | Path, base_vlm: str | Path, fast: str | Path | None = None) -> StarVLAProcessor:
    """`fast`: the FAST tokenizer folder (physical-intelligence/fast), used for QwenFast only."""
    config = config_from_run(Path(run_dir), base_vlm)
    fast_file = Path(fast) / "tokenizer.json" if fast is not None and config.head == "fast" else None
    wm = isinstance(config.backbone, (WanWMConfig, CosmosWMConfig))
    tokenizer = Path(base_vlm) / ("tokenizer" if wm else "") / "tokenizer.json"
    return StarVLAProcessor(config, tokenizer_file=tokenizer, fast_tokenizer_file=fast_file)


def main(run_dir: str, base_vlm: str, out_dir: str, fast: str | None = None) -> None:
    load_policy(run_dir, base_vlm).save_pretrained(out_dir)
    load_processor(run_dir, base_vlm, fast).save_pretrained(out_dir)


if __name__ == "__main__":
    main(*sys.argv[1:])
