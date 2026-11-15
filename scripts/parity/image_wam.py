"""ImageWAM inference parity: reference ImageWAM vs actionkit `ImageWAMPolicy` on the released checkpoint, stage by stage.

Runs on a GPU server in the `imagewam_ref` env, where both `imagewam` and `actionkit` import:
  python scripts/parity/image_wam.py --inputs ~/actionkit/runs/parity/libero_inputs.pt \
      --ckpt ~/actionkit/models/yuyangalin/ImageWAM-FLUX.2-4B-LIBERO/model.pt --out report.json
`--inputs` holds `image` uint8 [N, 3, 224, 448] (main | wrist, 224x224 each), `state` float [N, 8], `task` list[str]
(scripts/parity/dump_libero_inputs.py): the same layout ImageWAM's LIBERO eval feeds (`_obs_to_model_input`).
The reference is built and loaded as `experiments/libero/eval_libero_single.py` does (config `sim_libero_omnigen2`,
task `libero_flux2_klein_4b_base_imagewam`, bf16, online Qwen3); weights and Qwen3 come from
$DIFFSYNTH_MODEL_BASE_PATH. Each stage is fed the reference's own upstream tensors, so a mismatch is isolated:
  1. Qwen3 text embedding (reference token ids) and the context with the proprio token (reference text embedding)
  2. current-image AE latents / tokens and their RoPE ids
  3. prefix K/V cache of all 25 layers (reference context and tokens)
  4. 10-step sampled actions, seed 42 (reference context and tokens), as the eval samples them
  5. end to end from the prompt: our tokenizer, Qwen3, AE and network
"""

from __future__ import annotations

import argparse
import inspect
import json
import os
from pathlib import Path

import torch
from hydra import compose, initialize_config_dir
from hydra.utils import get_method, instantiate
from omegaconf import OmegaConf

from actionkit.models.backbone.qwen3.text_encoder import Qwen3Tokenizer
from actionkit.models.image_wam.configuration_image_wam import ImageWAMConfig
from actionkit.models.image_wam.convert_image_wam_checkpoint import released_policy_state_dict
from actionkit.models.image_wam.modeling_image_wam import ImageWAMPolicy, image_ids, mot_attention_mask, pack

SEED = 42  # the eval passes cfg.seed to every infer_action call


def max_diff(a: torch.Tensor, b: torch.Tensor) -> float:
    if a.shape != b.shape:
        return float("inf")
    return (a.float() - b.float()).abs().max().item()


def build_reference(models: str, ckpt: str):
    """`eval_single_process`: compose the eval config, resolve / filter the model config, instantiate, load."""
    root = f"{os.environ['AK_ROOT']}/third_party"
    overrides = [
        "task=libero_flux2_klein_4b_base_imagewam",
        f"model.flux2_src_path={root}/flux2",
        f"model.flux2_model_path={models}/black-forest-labs/FLUX.2-klein-base-4B/flux-2-klein-base-4b.safetensors",
        f"model.ae_model_path={models}/black-forest-labs/FLUX.2-dev/ae.safetensors",
        "model.variant=klein-base-4b",
        f"model.qwen3_model_spec={models}/Qwen/Qwen3-4B",  # local copy of Qwen/Qwen3-4B (no hub access)
        "model.load_text_encoder=true",
        "model.pack_proprio_after_text=true",
        "model.proprio_dim=8",
        "data.train.qwen_context_len=512",
        "data.train.qwen_text_cache_format=qwen3_flux2",
    ]
    with initialize_config_dir(config_dir=f"{root}/ImageWAM/configs", version_base="1.3"):
        cfg = compose("sim_libero_omnigen2.yaml", overrides=overrides)
    model_cfg = OmegaConf.to_container(cfg.model, resolve=True)
    assert isinstance(model_cfg, dict)
    params = inspect.signature(get_method(str(model_cfg["_target_"]))).parameters
    model_cfg = {k: v for k, v in model_cfg.items() if k == "_target_" or k in params}  # _filter_model_cfg_for_target
    model = instantiate(OmegaConf.create(model_cfg), model_dtype=torch.bfloat16, device="cuda")
    payload = model.load_checkpoint(ckpt)  # MoT loaded with strict=False: check nothing was missed
    missing, unexpected = model.mot.load_state_dict(payload["mot"], strict=False)
    assert not missing and not unexpected, (missing[:5], unexpected[:5])
    model = model.to("cuda").eval()
    processor = instantiate(cfg.data.train.processor).eval()
    return model, processor, cfg


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", default=None, help="write the per-sample report as JSON")
    args = ap.parse_args()

    from imagewam.datasets.lerobot.robot_video_dataset import DEFAULT_PROMPT
    from imagewam.datasets.lerobot.utils.normalizer import load_dataset_stats_from_json

    models = os.environ["DIFFSYNTH_MODEL_BASE_PATH"]
    ref, processor, cfg = build_reference(models, args.ckpt)
    processor.set_normalizer_from_stats(
        load_dataset_stats_from_json(str(Path(args.ckpt).parent / "dataset_stats.json"))
    )
    steps, horizon = int(cfg.eval_num_inference_steps), 16  # EVALUATION.action_horizon=16 in the run script
    hf_tokenizer = ref.text_encoder.tokenizer

    config = ImageWAMConfig()
    with torch.device("meta"):
        policy = ImageWAMPolicy(config)
    policy.load_state_dict(released_policy_state_dict(args.ckpt, models, config), strict=True, assign=True)
    policy.to_dtype(torch.bfloat16).to("cuda").eval()
    ours = policy.core
    tokenizer = Qwen3Tokenizer(f"{models}/Qwen/Qwen3-4B/tokenizer.json", config.text_len)

    data = torch.load(args.inputs)
    state_key = processor.shape_meta["state"][0]["key"]
    report = []
    for i, task in enumerate(data["task"]):
        prompt = DEFAULT_PROMPT.format(task=task)
        # `_obs_to_model_input` / `_normalize_proprio`
        image = data["image"][i : i + 1].to("cuda", torch.bfloat16) * (2.0 / 255.0) - 1.0
        batch = {"state": {state_key: data["state"][i : i + 1].float()}}
        proprio = processor.normalizer.forward(processor.action_state_transform(batch))["state"][state_key]
        r: dict[str, float] = {}

        # 1. text: token ids (as `_encode_flux2_prompts` tokenizes), Qwen3 on the reference ids, proprio context
        text = hf_tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        enc = hf_tokenizer(text, return_tensors="pt", padding="max_length", truncation=True, max_length=512)
        ids, ids_mask = tokenizer(prompt)
        r["token_ids"] = max_diff(ids, enc["input_ids"]) + max_diff(ids_mask, enc["attention_mask"])
        ref_text, ref_text_mask = ref._encode_flux2_prompts([prompt])
        text_emb = policy.text_encoder(enc["input_ids"].cuda(), enc["attention_mask"].cuda())
        r["text_embedding"] = max_diff(text_emb, ref_text)
        ref_ctx, ref_mask = ref._append_proprio_to_context_if_enabled(ref_text, ref_text_mask, proprio, "parity")
        ctx, mask = ours.context(ref_text, ref_text_mask, proprio.cuda())
        r["context"] = max_diff(ctx, ref_ctx) + float(not torch.equal(mask, ref_mask))

        # 2. current-image latents (AE) -> tokens, RoPE ids
        ref_tokens, ref_ids = ref._encode_flux2_image_tokens(image, time_value=10.0)
        latents = policy.encode_image(image)
        h, w = latents.shape[-2:]
        r["image_tokens"] = max_diff(pack(latents), ref_tokens)
        r["image_ids"] = max_diff(image_ids(1, h, w, 10.0, "cuda", torch.bfloat16), ref_ids)
        ref_latents = ref_tokens.transpose(1, 2).reshape(latents.shape)  # reference tokens for the next stages

        # 3. prefix K/V cache at t = 0 (`infer_action_flux2`)
        zero = torch.zeros(1, dtype=torch.bfloat16, device="cuda")
        video_pre = ref.video_expert.pre_dit(
            x=ref_tokens.new_zeros(1, 0, ref_tokens.shape[-1]), timestep=zero, context=ref_ctx, context_mask=ref_mask,
            ref_image_hidden_states=ref_tokens, target_img_ids=ref_ids.new_zeros(1, 0, 4), ref_img_ids=ref_ids,
        )  # fmt: skip
        prefix_mask = ref._build_mot_attention_mask_flux2(
            1, video_pre["txt_len"], 0, video_pre["cond_len"], 0, torch.device("cuda"), video_pre["text_mask"]
        )
        ref_cache = ref.mot.prefill_flux2_video_cache(
            video_pre["tokens"], video_pre["freqs"], video_pre["t_mod"], prefix_mask
        )
        ref_kv = [(c["k"], c["v"]) for c in ref_cache["double"] + ref_cache["single"]]
        cache = ours.prefill(ref_latents, zero, ref_ctx, mot_attention_mask(ref_mask, h * w, 0, 0))
        r["prefix_k"] = max(max_diff(k, rk) for (k, _), (rk, _) in zip(cache, ref_kv, strict=True))
        r["prefix_v"] = max(max_diff(v, rv) for (_, v), (_, rv) in zip(cache, ref_kv, strict=True))

        # 4. sampled actions: same CPU-generator noise (the reference draws it inside infer_action)
        sample = {"action_horizon": horizon, "num_inference_steps": steps, "sigma_shift": None, "seed": SEED}
        out = ref.infer_action(
            prompt=None, input_image=image, proprio=proprio, context=ref_text, context_mask=ref_text_mask, **sample
        )["action"]
        noise = torch.randn((1, horizon, 7), generator=torch.Generator().manual_seed(SEED)).to("cuda", torch.bfloat16)
        actions = ours.sample_actions(
            ref_latents, ref_ctx, ref_mask, noise, num_steps=steps, shift=config.action_shift
        )
        r["actions"] = max_diff(actions[0].float().cpu(), out)

        # 5. end to end from the prompt
        ref_out = ref.infer_action(prompt=prompt, input_image=image, proprio=proprio, **sample)["action"]
        inputs = {"image": image, "proprio": proprio.cuda(), "text_ids": ids.cuda(), "text_mask": ids_mask.cuda()}
        e2e = policy.predict_action(inputs, generator=torch.Generator().manual_seed(SEED)).actions
        r["end_to_end"] = max_diff(e2e[0].cpu(), ref_out)
        r["actions_scale"] = ref_out.abs().max().item()
        print(i, data["where"][i], task, json.dumps({k: f"{v:.3g}" for k, v in r.items()}), flush=True)
        report.append(r)

    worst = {k: max(r[k] for r in report) for k in report[0]}
    peak_gb = torch.cuda.max_memory_allocated() / 2**30
    print("WORST", json.dumps(worst))
    print(f"peak GPU memory {peak_gb:.1f} GiB (reference + ours resident)")
    if args.out:
        Path(args.out).write_text(json.dumps({"per_sample": report, "worst": worst, "peak_gb": peak_gb}, indent=1))


if __name__ == "__main__":
    main()
