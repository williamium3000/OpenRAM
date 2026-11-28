"""FastWAM inference parity: reference FastWAM vs openram `FastWAMCore` on a released checkpoint, stage by stage.

Runs on the server in the `fastwam_ref` env, where both `fastwam` and `openram` import:
  python scripts/parity/fast_wam.py --inputs ~/openram/runs/parity/libero_inputs.pt \
      --task libero_uncond_2cam224_1e-4 --ckpt ~/openram/models/yuanty/fastwam/libero_uncond_2cam224.pt \
      --sigma-shift 5.0
`--inputs` holds `image` uint8 [N, 3, 224, 448] (two cameras side by side), `state` float [N, 8], `task` list[str]
(scripts/parity/dump_libero_inputs.py). Stages fed with the reference's own upstream tensors isolate each port:
stages 1-3 take the text context and first-frame latents from the reference; stage 4 runs our whole policy.
"""

from __future__ import annotations

import argparse
import inspect
import json
import os
from pathlib import Path

import torch
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate

from openram.models.backbone.wan.text_encoder import WanTokenizer
from openram.models.backbone.wan.vae import WanVAE
from openram.models.fast_wam.configuration_fast_wam import FastWAMConfig
from openram.models.fast_wam.convert_fast_wam_checkpoint import released_policy_state_dict
from openram.models.fast_wam.modeling_fast_wam import FastWAMPolicy, mot_attention_mask


def max_diff(a: torch.Tensor, b: torch.Tensor) -> float:
    return (a.float() - b.float()).abs().max().item()


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", required=True)
    ap.add_argument("--task", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--sigma-shift", type=float, required=True)
    ap.add_argument("--out", default=None, help="write the per-sample report as JSON")
    args = ap.parse_args()

    from fastwam.datasets.lerobot.robot_video_dataset import DEFAULT_PROMPT
    from fastwam.datasets.lerobot.utils.normalizer import load_dataset_stats_from_json

    with initialize_config_dir(
        config_dir=f"{os.environ['OPENRAM_ROOT']}/third_party/FastWAM/configs", version_base="1.3"
    ):
        cfg = compose("sim_libero.yaml", overrides=[f"task={args.task}"])
    ref = instantiate(cfg.model, model_dtype=torch.bfloat16, device="cuda")
    ref.load_checkpoint(args.ckpt)
    ref.eval()
    # optional-IDM checkpoints: compare the first-frame mode (the reported LIBERO numbers); IDM mode is not ported
    mode = (
        {"action_infer_mode": "first_frame"}
        if "action_infer_mode" in inspect.signature(ref.infer_action).parameters
        else {}
    )
    processor = instantiate(cfg.data.train.processor).eval()
    processor.set_normalizer_from_stats(load_dataset_stats_from_json(args.ckpt.replace(".pt", "_dataset_stats.json")))

    config = FastWAMConfig(action_infer_shift=args.sigma_shift)
    with torch.device("meta"):
        policy = FastWAMPolicy(config)
    policy.vae = WanVAE(config.vae_dim, config.vae_dec_dim)  # real: its latent mean/std buffers are not in the file
    models = os.environ["DIFFSYNTH_MODEL_BASE_PATH"]
    policy.load_state_dict(released_policy_state_dict(args.ckpt, models), strict=True, assign=True)
    policy.to_dtype(torch.bfloat16).to("cuda").eval()
    ours = policy.core
    tokenizer = WanTokenizer(f"{models}/Wan-AI/Wan2.1-T2V-1.3B/google/umt5-xxl/tokenizer.json", config.text_len)

    data = torch.load(args.inputs)
    state_key = processor.shape_meta["state"][0]["key"]
    report = []
    for i, task in enumerate(data["task"]):
        image = data["image"][i : i + 1].cuda().to(torch.bfloat16) * (2.0 / 255.0) - 1.0
        batch = {"state": {state_key: data["state"][i : i + 1].float()}}
        proprio = processor.normalizer.forward(processor.action_state_transform(batch))["state"][state_key]
        proprio = proprio.to("cuda", torch.bfloat16)
        text, text_mask = ref.encode_prompt(DEFAULT_PROMPT.format(task=task))
        r: dict[str, float] = {}

        # 1. context = text + proprio token
        ref_ctx, ref_mask = ref._append_proprio_to_context(text, text_mask, proprio)
        ctx = ours.context(text, proprio)
        r["context"] = max_diff(ctx, ref_ctx)

        # 2. video K/V cache of the first frame
        latent = ref._encode_input_image_latents_tensor(image)
        zero = torch.zeros(1, dtype=latent.dtype, device=latent.device)
        tokens, _, t_mod, vctx, vctx_mask, freqs, *_, tpf = ref.video_expert.prepare(
            x=latent, timestep=zero, context=ref_ctx, context_mask=ref_mask, fuse_vae_embedding_in_latents=True
        )
        mask = ref._build_mot_attention_mask(tokens.shape[1], 32, tpf, tokens.device)
        ref_k, ref_v = ref.mot.prefill_video_cache_tensor(tokens, freqs, t_mod, vctx, vctx_mask, mask[:tpf, :tpf])
        ours_mask = mot_attention_mask(tokens.shape[1], 32, tpf, tokens.device)
        assert torch.equal(ours_mask, mask)
        cache = ours.prefill_video(latent, ctx, ours_mask[:tpf, :tpf])
        r["video_k"] = max(max_diff(k, rk) for (k, _), rk in zip(cache, ref_k, strict=True))
        r["video_v"] = max(max_diff(v, rv) for (_, v), rv in zip(cache, ref_v, strict=True))

        # 3. actions: 10 Euler steps from the same CPU-generator noise (the reference draws it inside infer_action)
        seed = 1000 + i
        out = ref.infer_action(
            prompt=None, context=text, context_mask=text_mask, input_image=image, proprio=proprio,
            action_horizon=32, num_inference_steps=10, sigma_shift=args.sigma_shift, seed=seed, **mode,
        )  # fmt: skip
        noise = torch.randn((1, 32, 7), generator=torch.Generator().manual_seed(seed)).to("cuda", torch.bfloat16)
        actions = ours.sample_actions(latent, ctx, noise, num_steps=10, shift=args.sigma_shift)
        r["actions"] = max_diff(actions[0].cpu(), out["action"])

        # 4. end to end: our tokenizer, T5, VAE and network vs the reference from the prompt
        ref_out = ref.infer_action(
            prompt=DEFAULT_PROMPT.format(task=task), input_image=image, proprio=proprio,
            action_horizon=32, num_inference_steps=10, sigma_shift=args.sigma_shift, seed=seed, **mode,
        )  # fmt: skip
        ids, ids_mask = tokenizer(DEFAULT_PROMPT.format(task=task))
        inputs = {"image": image, "proprio": proprio, "text_ids": ids.cuda(), "text_mask": ids_mask.cuda()}
        e2e = policy.predict_action(inputs, generator=torch.Generator().manual_seed(seed)).actions
        r["end_to_end"] = max_diff(e2e[0].cpu(), ref_out["action"])
        r["actions_scale"] = out["action"].abs().max().item()
        print(i, task, json.dumps({k: f"{v:.3g}" for k, v in r.items()}), flush=True)
        report.append(r)

    worst = {k: max(r[k] for r in report) for k in report[0]}
    print("WORST", json.dumps(worst))
    if args.out:
        Path(args.out).write_text(json.dumps({"per_sample": report, "worst": worst}, indent=1))


if __name__ == "__main__":
    main()
