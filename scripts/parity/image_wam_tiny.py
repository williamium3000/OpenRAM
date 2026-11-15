"""ImageWAM port check without GPUs or weight downloads, in the `imagewam_ref` env (has `imagewam`, `transformers` and
`actionkit`):
    source ~/actionkit/env.sh imagewam_ref && CUDA_VISIBLE_DEVICES= python scripts/parity/image_wam_tiny.py

1. Qwen3 text encoder: tiny random transformers `Qwen3ForCausalLM` (saved, reloaded through our loader) vs ours.
2. Tokenizer + chat template on the real Qwen3-4B tokenizer.json, vs the reference `_encode_flux2_prompts` code.
3. FLUX.2 AE: tiny random `flux2.autoencoder.AutoEncoder` vs ours (encode / decode).
4. ImageWAM: tiny random reference model (ImageWAM's and FLUX.2's own classes) vs `ImageWAMCore` with the same
   weights: context packing, image tokens, joint forward, seeded training loss, prefix K/V cache, sampled actions.
5. Released checkpoints: key / shape layout from safetensors headers and an mmap'd `torch.load` (no tensor data
   read), loaded strictly into a meta-device `ImageWAMPolicy` through `released_policy_state_dict`.
Stages 1, 3, 4 run in float64, float32 and bf16 on CPU. Exits 1 unless every diff is exactly 0.
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

import torch
from imagewam.models.backbones.flux2_imports import ensure_flux2_importable

ensure_flux2_importable()

from flux2.autoencoder import AutoEncoder as RefAE  # noqa: E402
from flux2.autoencoder import AutoEncoderParams  # noqa: E402
from flux2.model import Flux2 as RefFlux2  # noqa: E402
from flux2.model import Flux2Params  # noqa: E402
from imagewam.models.backbones.action_dit_flux2 import ActionDiTFlux2  # noqa: E402
from imagewam.models.backbones.flux2_video_expert import Flux2VideoExpert  # noqa: E402
from imagewam.models.backbones.imagewam import ImageWAM  # noqa: E402
from imagewam.models.backbones.mot import MoT  # noqa: E402
from safetensors import safe_open  # noqa: E402
from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM  # noqa: E402

import actionkit.models.backbone.qwen3.text_encoder as qwen3_module  # noqa: E402
import actionkit.models.image_wam.convert_image_wam_checkpoint as convert_module  # noqa: E402
from actionkit.modeling_utils import randn_tensor  # noqa: E402
from actionkit.models.backbone.flux2.autoencoder import AutoEncoder, AutoEncoderConfig  # noqa: E402
from actionkit.models.backbone.flux2.model import Flux2Config  # noqa: E402
from actionkit.models.backbone.qwen3.text_encoder import (  # noqa: E402
    Qwen3TextEncoder,
    Qwen3TextEncoderConfig,
    Qwen3Tokenizer,
    load_qwen3_state_dict,
)
from actionkit.models.image_wam.configuration_image_wam import ImageWAMConfig  # noqa: E402
from actionkit.models.image_wam.convert_image_wam_checkpoint import convert_state_dict  # noqa: E402
from actionkit.models.image_wam.modeling_image_wam import (  # noqa: E402
    ImageWAMCore,
    ImageWAMPolicy,
    image_ids,
    mot_attention_mask,
    pack,
)

torch.set_num_threads(8)  # shared server
MODELS = Path(os.environ["DIFFSYNTH_MODEL_BASE_PATH"])
DTYPES = (torch.float64, torch.float32, torch.bfloat16)
failed = []


def report(name, a, b):
    diff = (a.double() - b.double()).abs().max().item() if a.shape == b.shape else float("inf")
    print(f"{name:44s} {tuple(a.shape)!s:20s} max|diff| = {diff:.3g}", flush=True)
    if diff != 0:
        failed.append(name)


def dname(dtype):
    return str(dtype).removeprefix("torch.")


# ---- 1. Qwen3 text encoder ---------------------------------------------------------------------------------------
@torch.no_grad()
def qwen3():
    hf = Qwen3Config(
        vocab_size=1000, hidden_size=64, intermediate_size=128, num_hidden_layers=5, num_attention_heads=4,
        num_key_value_heads=2, head_dim=16, rope_theta=1000000.0, max_position_embeddings=512,
        tie_word_embeddings=True,
    )  # fmt: skip
    ours_cfg = Qwen3TextEncoderConfig(
        vocab_size=1000, hidden_size=64, intermediate_size=128, num_heads=4, num_kv_heads=2, head_dim=16,
        output_layers=(1, 2, 4),
    )  # fmt: skip
    torch.manual_seed(0)
    ref32 = Qwen3ForCausalLM(hf)
    for name, p in ref32.named_parameters():
        if "norm" in name:
            p.data.uniform_(0.5, 1.5)
    g = torch.Generator().manual_seed(1)
    ids = torch.randint(0, 1000, (3, 40), generator=g)
    mask = (torch.arange(40)[None] < torch.tensor([[40], [25], [7]])).long()
    with tempfile.TemporaryDirectory(dir=os.environ["AK_ROOT"] + "/cache") as tmp:
        ref32.save_pretrained(tmp, max_shard_size="200KB")  # sharded + index, like Qwen/Qwen3-4B
        sd = load_qwen3_state_dict(tmp, ours_cfg)
        for dtype in DTYPES:
            # from_pretrained(torch_dtype=...) as ImageWAM loads it: the rotary inv_freq buffer stays float32
            ref = Qwen3ForCausalLM.from_pretrained(tmp, torch_dtype=dtype, attn_implementation="sdpa").eval()
            assert ref.model.rotary_emb.inv_freq.dtype == torch.float32
            out = ref(input_ids=ids, attention_mask=mask, output_hidden_states=True, use_cache=False)
            want = torch.cat([out.hidden_states[k] for k in ours_cfg.output_layers], dim=-1)
            ours = Qwen3TextEncoder(ours_cfg)
            ours.load_state_dict(sd)
            got = ours.to(dtype).eval()(ids, mask)
            report(f"qwen3 hidden {dname(dtype)} (all positions)", want, got)


# ---- 2. tokenizer + chat template ----------------------------------------------------------------------------------
def tokenizer():
    path = MODELS / "Qwen/Qwen3-4B"
    prompt = "A video recorded from a robot's point of view executing the following instruction: {}"
    prompts = [
        prompt.format(t)
        for t in [
            "put the bowl on the plate",
            "pick up the black bowl between the plate and the ramekin and place it on the plate",
            "  open the top drawer\nand put the bowl inside ",
            "café ünïcode 你好 &amp; <tag> 'quotes' \"double\"",
            "turn on the stove " * 120,  # truncated at 512
        ]
    ]
    hf = AutoTokenizer.from_pretrained(path)
    ref_ids, ref_mask = [], []
    for p in prompts:  # imagewam.py:_encode_flux2_prompts
        text = hf.apply_chat_template(
            [{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        assert text == qwen3_module.CHAT_TEMPLATE.format(p), repr(text)
        enc = hf(text, return_tensors="pt", padding="max_length", truncation=True, max_length=512)
        ref_ids.append(enc["input_ids"])
        ref_mask.append(enc["attention_mask"])
    ids, mask = Qwen3Tokenizer(path / "tokenizer.json", 512)(prompts)
    report("token ids (5 prompts, 1 truncated)", torch.cat(ref_ids), ids)
    report("token mask", torch.cat(ref_mask), mask)
    print("  valid tokens:", mask.sum(1).tolist())


# ---- 3. AE ---------------------------------------------------------------------------------------------------------
def tiny_ref_ae():
    ae = RefAE(AutoEncoderParams(ch=32, ch_mult=[1, 2], num_res_blocks=1, z_channels=4))
    ae.bn.running_mean.normal_()
    ae.bn.running_var.uniform_(0.5, 2.0)
    ae.bn.num_batches_tracked.fill_(7)
    return ae


@torch.no_grad()
def autoencoder():
    torch.manual_seed(0)
    ref32 = tiny_ref_ae()
    x = torch.rand(2, 3, 32, 64, generator=torch.Generator().manual_seed(2)) * 2 - 1
    for dtype in DTYPES:
        ref = tiny_ref_ae().eval()
        ref.load_state_dict(ref32.state_dict())
        ref = ref.to(dtype)
        ours = AutoEncoder(AutoEncoderConfig(ch=32, ch_mult=(1, 2), num_res_blocks=1, z_channels=4))
        ours.load_state_dict(ref32.state_dict(), strict=True)
        ours = ours.to(dtype).eval()
        z = ref.encode(x.to(dtype))
        report(f"ae encode {dname(dtype)}", z, ours.encode(x.to(dtype)))
        report(f"ae decode {dname(dtype)}", ref.decode(z), ours.decode(z))


# ---- 4. ImageWAM ---------------------------------------------------------------------------------------------------
CONFIG = ImageWAMConfig(
    video=Flux2Config(
        in_channels=16, context_in_dim=48, hidden_size=64, num_heads=2, depth=2, depth_single_blocks=2,
        axes_dim=(8, 8, 8, 8), mlp_ratio=3.0,
    ),
    action_hidden_dim=32, action_mlp_ratio=4.0, action_dim=7, proprio_dim=8, action_horizon=16,
    ae=AutoEncoderConfig(ch=32, ch_mult=(1, 2), num_res_blocks=1, z_channels=4),
)  # fmt: skip


def randomize(module):
    """Larger-than-default weights and non-unit norm scales, so every path contributes."""
    for p in module.parameters():
        if p.ndim > 1:
            p.data.normal_(0, 0.1)
        else:
            p.data.uniform_(0.5, 1.5)


def build_ref(dtype) -> ImageWAM:
    torch.manual_seed(0)
    v = CONFIG.video
    transformer = RefFlux2(
        Flux2Params(
            in_channels=v.in_channels, context_in_dim=v.context_in_dim, hidden_size=v.hidden_size,
            num_heads=v.num_heads, depth=v.depth, depth_single_blocks=v.depth_single_blocks,
            axes_dim=list(v.axes_dim), theta=v.theta, mlp_ratio=v.mlp_ratio, use_guidance_embed=False,
        )
    )  # fmt: skip
    randomize(transformer)
    video = Flux2VideoExpert(transformer, variant="klein-base-4b")
    action = ActionDiTFlux2(
        action_dim=CONFIG.action_dim, hidden_dim=CONFIG.action_hidden_dim, num_heads=v.num_heads,
        attn_head_dim=v.hidden_size // v.num_heads, num_layers_double=v.depth, num_layers_single=v.depth_single_blocks,
        mlp_ratio=CONFIG.action_mlp_ratio,
    )  # fmt: skip
    randomize(action)
    mot = MoT({"video": video, "action": action}, mot_checkpoint_mixed_attn=False)
    model = ImageWAM(
        video_expert=video, action_expert=action, mot=mot, vae=tiny_ref_ae(), text_dim=v.context_in_dim,
        proprio_dim=CONFIG.proprio_dim, device="cpu", torch_dtype=dtype, loss_lambda_video=CONFIG.loss_lambda_video,
        loss_lambda_action=CONFIG.loss_lambda_action, stack="flux2", pack_proprio_after_text=True,
    )  # fmt: skip
    return model.to(dtype).eval()


def build_ours(ref: ImageWAM, dtype):
    core = ImageWAMCore(CONFIG)
    sd = convert_state_dict({"mot": ref.mot.state_dict(), "proprio_encoder": ref.proprio_encoder.state_dict()})
    core.load_state_dict(sd, strict=True)
    ae = AutoEncoder(CONFIG.ae)
    ae.load_state_dict(ref.vae.state_dict(), strict=True)
    return core.to(dtype).eval(), ae.to(dtype).eval()


def ref_joint(ref: ImageWAM, inputs, noisy_latent, t_v, noisy_action, t_a):
    """`_training_loss_flux2` from pre_dit to post_dit, on given noisy inputs."""
    video_pre = ref.video_expert.pre_dit(
        x=noisy_latent,
        timestep=ref._scheduler_timestep_to_unit(t_v, ref.train_video_scheduler),
        context=inputs["text_hidden_states"],
        context_mask=inputs["text_attention_mask"],
        ref_image_hidden_states=inputs["ref_image_latents"],
        target_img_ids=inputs["target_img_ids"],
        ref_img_ids=inputs["ref_img_ids"],
    )
    action_pre = ref.action_expert.pre_dit(
        action_tokens=noisy_action, timestep=ref._scheduler_timestep_to_unit(t_a, ref.train_action_scheduler)
    )
    mask = ref._build_mot_attention_mask_flux2(
        batch_size=noisy_latent.shape[0],
        txt_len=video_pre["txt_len"],
        target_len=video_pre["target_len"],
        cond_len=video_pre["cond_len"],
        action_len=action_pre["tokens"].shape[1],
        device=noisy_latent.device,
        text_attention_mask=video_pre["text_mask"],
    )
    out = ref.mot(
        embeds_all={"video": video_pre["tokens"], "action": action_pre["tokens"]},
        attention_mask=mask,
        freqs_all={"video": video_pre["freqs"]},
        context_all={"video": None, "action": {"ids": action_pre["ids"]}},
        t_mod_all={"video": video_pre["t_mod"], "action": action_pre["t_mod"]},
    )
    return ref.video_expert.post_dit(out["video"], video_pre), ref.action_expert.post_dit(out["action"], action_pre)


@torch.no_grad()
def image_wam(dtype):
    name = dname(dtype)
    ref = build_ref(dtype)
    core, ae = build_ours(ref, dtype)
    b, n_txt = 2, 20
    g = torch.Generator().manual_seed(3)
    video = torch.rand(b, 3, 2, 32, 64, generator=g) * 2 - 1  # frames t and t + 16
    text = torch.randn(b, n_txt, CONFIG.video.context_in_dim, generator=g).to(dtype)
    text_mask = torch.arange(n_txt)[None] < torch.tensor([[n_txt], [9]])
    proprio = torch.randn(b, CONFIG.proprio_dim, generator=g)
    action = torch.randn(b, 16, CONFIG.action_dim, generator=g)
    action_is_pad = torch.arange(16)[None] >= torch.tensor([[16], [11]])
    sample = {
        "video": video, "text_hidden_states": text, "text_attention_mask": text_mask, "proprio": proprio,
        "action": action, "action_is_pad": action_is_pad, "action_dim_is_pad": torch.zeros(b, 7, dtype=torch.bool),
    }  # fmt: skip

    # inputs
    inputs = ref.build_inputs_flux2(sample)
    ctx, cmask = core.context(text, text_mask, proprio.to(dtype))
    report(f"context + proprio {name}", inputs["text_hidden_states"], ctx)
    report(f"context mask {name}", inputs["text_attention_mask"], cmask)
    ref_lat = ae.encode(video[:, :, 0].to(dtype)).to(dtype)
    target_lat = ae.encode(video[:, :, -1].to(dtype)).to(dtype)
    report(f"ref image tokens {name}", inputs["ref_image_latents"], pack(ref_lat))
    report(f"target image tokens {name}", inputs["target_latent"], pack(target_lat))
    h, w = ref_lat.shape[-2:]
    report(f"ref image ids {name}", inputs["ref_img_ids"], image_ids(b, h, w, 10.0, "cpu", dtype))

    # joint forward on fixed noisy inputs (bf16 timesteps, as the reference samples them)
    noisy = torch.randn(inputs["target_latent"].shape, generator=g).to(dtype)
    noisy_a = torch.randn(action.shape, generator=g).to(dtype)
    t_v, t_a = torch.tensor([310.7, 960.2]).to(dtype), torch.tensor([555.5, 23.4]).to(dtype)
    rv, ra = ref_joint(ref, inputs, noisy, t_v, noisy_a, t_a)
    ov, oa = core.joint_forward(ref_lat, noisy.transpose(1, 2).reshape(ref_lat.shape), t_v, noisy_a, t_a, ctx, cmask)
    report(f"joint video velocity {name}", rv, ov)
    report(f"joint action velocity {name}", ra, oa)

    # seeded training loss (same global RNG draws)
    torch.manual_seed(5)
    ref_total, ref_parts = ref._training_loss_flux2(sample)
    torch.manual_seed(5)
    total, parts = core.loss(
        ref_lat, target_lat, ctx, cmask, action.to(dtype), action_is_pad, sample["action_dim_is_pad"]
    )
    report(f"loss {name}", ref_total, total)
    report(
        f"loss video (x0.5) {name}", torch.tensor(ref_parts["loss_video"]), CONFIG.loss_lambda_video * parts["video"]
    )
    report(f"loss action {name}", torch.tensor(ref_parts["loss_action"]), parts["action"])

    # prefix cache at t = 0
    zero = torch.zeros(b, dtype=dtype)
    video_pre = ref.video_expert.pre_dit(
        x=inputs["ref_image_latents"][:, :0], timestep=zero, context=inputs["text_hidden_states"],
        context_mask=inputs["text_attention_mask"], ref_image_hidden_states=inputs["ref_image_latents"],
        target_img_ids=inputs["ref_img_ids"][:, :0], ref_img_ids=inputs["ref_img_ids"],
    )  # fmt: skip
    prefix_mask = ref._build_mot_attention_mask_flux2(
        b, video_pre["txt_len"], 0, video_pre["cond_len"], 0, torch.device("cpu"), video_pre["text_mask"]
    )
    ref_cache = ref.mot.prefill_flux2_video_cache(
        video_pre["tokens"], video_pre["freqs"], video_pre["t_mod"], prefix_mask
    )
    cache = core.prefill(ref_lat, zero, ctx, mot_attention_mask(cmask, h * w, 0, 0))
    ref_kv = [(c["k"], c["v"]) for c in ref_cache["double"] + ref_cache["single"]]
    report(
        f"prefix cache k (all layers) {name}", torch.stack([k for k, _ in ref_kv]), torch.stack([k for k, _ in cache])
    )
    report(
        f"prefix cache v (all layers) {name}", torch.stack([v for _, v in ref_kv]), torch.stack([v for _, v in cache])
    )

    # sampled actions, one sample at a time (the reference infers batch 1), seed 42 as in the LIBERO eval
    for i in range(b):
        want = ref.infer_action_flux2(
            prompt=None, input_image=video[i : i + 1, :, 0], action_horizon=16, proprio=proprio[i : i + 1],
            context=text[i : i + 1], context_mask=text_mask[i : i + 1], num_inference_steps=10, seed=42,
        )["action"]  # fmt: skip
        # encoded at batch 1 like the reference (CPU fp32 conv / GEMM results can depend on the batch size)
        ctx_i, cmask_i = core.context(text[i : i + 1], text_mask[i : i + 1], proprio[i : i + 1].to(dtype))
        ref_i = ae.encode(video[i : i + 1, :, 0].to(dtype)).to(dtype)
        noise = randn_tensor((1, 16, 7), generator=torch.Generator().manual_seed(42), dtype=dtype)
        got = core.sample_actions(ref_i, ctx_i, cmask_i, noise, num_steps=10, shift=5.0)
        report(f"sampled actions sample {i} {name}", want[None], got.float())


# ---- 5. released checkpoints (headers only) ------------------------------------------------------------------------
_ST_DTYPES = {"BF16": torch.bfloat16, "F32": torch.float32, "F16": torch.float16, "I64": torch.int64}


def header_only_load_file(path, device="cpu"):
    """safetensors `load_file` returning meta tensors built from the header."""
    with safe_open(str(path), "pt") as f:
        slices = {k: f.get_slice(k) for k in f.keys()}  # noqa: SIM118 (not a dict)
        return {
            k: torch.empty(s.get_shape(), dtype=_ST_DTYPES[s.get_dtype()], device="meta") for k, s in slices.items()
        }


def released():
    convert_module.load_file = header_only_load_file
    qwen3_module.load_file = header_only_load_file
    config = ImageWAMConfig()
    ckpt = MODELS / "yuyangalin/ImageWAM-FLUX.2-4B-LIBERO/model.pt"
    sd = convert_module.released_policy_state_dict(ckpt, MODELS, config)
    with torch.device("meta"):
        policy = ImageWAMPolicy(config)
    try:
        policy.load_state_dict(sd, strict=True, assign=True)
        print(f"released ImageWAMPolicy state dict: {len(sd)} tensors, strict load OK")
    except RuntimeError as e:
        print("released ImageWAMPolicy state dict: strict load FAILED\n", e)
        failed.append("released keys")
    # The klein base weights load into our video expert as-is.
    flux = header_only_load_file(MODELS / "black-forest-labs/FLUX.2-klein-base-4B/flux-2-klein-base-4b.safetensors")
    try:
        policy.core.video_expert.load_state_dict(flux, strict=True, assign=True)
        print(f"flux-2-klein-base-4b: {len(flux)} tensors, strict load OK")
    except RuntimeError as e:
        print("flux-2-klein-base-4b: strict load FAILED\n", e)
        failed.append("klein keys")
    # The block aliases in model.pt share storage with the transformer's tensors.
    mot = torch.load(ckpt, map_location="cpu", mmap=True, weights_only=True)["mot"]
    aliases = [k for k in mot if k.startswith(("mixtures.video.double_blocks.", "mixtures.video.single_blocks."))]
    same = all(
        mot[k].untyped_storage().data_ptr()
        == mot[k.replace("video.", "video.transformer.", 1)].untyped_storage().data_ptr()
        for k in aliases
    )
    print(f"model.pt: {len(aliases)} alias keys, all share storage with mixtures.video.transformer.*: {same}")
    if not same:
        failed.append("aliases")


qwen3()
tokenizer()
autoencoder()
for dtype in DTYPES:
    image_wam(dtype)
released()
print("FAILED: " + ", ".join(failed) if failed else "ALL BIT-EXACT")
sys.exit(1 if failed else 0)
