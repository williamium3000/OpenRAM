"""Cosmos Policy open-loop inference parity (docs/models/cosmos_policy.md): the reference's `get_action` vs ours on the
same LIBERO observations, every intermediate compared bitwise.

  ref      (envs/cosmos_ref/bin/sim-python, cwd = the reference repo): per (suite, task), trial 0, the observations of
           the first `--calls` policy calls of the reference's own episode (DETERMINISTIC eval, seed 195), with the VAE
           latents, every denoise call (input, sigma, network input / output, x0), the final latent and the actions
           -> --out (.pt), raw observations included.
  convert  (envs/cosmos_parity): the released checkpoint -> `CosmosPolicy` + `CosmosPolicyProcessor` in --out.
  ours     (envs/cosmos_parity): the same raw observations through `CosmosPolicyProcessor` + `CosmosPolicy` -> --out.
  compare  ref.pt ours.pt: bitwise, per tensor.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import torch

OPENRAM = Path(os.environ.get("OPENRAM_ROOT", Path.home() / "openram"))
MODELS = OPENRAM / "models"
CKPT_DIR = MODELS / "nvidia/Cosmos-Policy-LIBERO-Predict2-2B"
CKPT = CKPT_DIR / "Cosmos-Policy-LIBERO-Predict2-2B.pt"
VAE = MODELS / "Wan-AI/Wan2.1-T2V-1.3B/Wan2.1_VAE.pth"  # = Cosmos-Predict2's tokenizer.pth (same sha256)
SEED = 195
TASKS = [("libero_spatial", 0), ("libero_object", 3), ("libero_goal", 5), ("libero_10", 8)]


def patch_hf() -> None:
    """The reference resolves `hf://nvidia/...` checkpoints when its experiment configs are imported. The tokenizer
    (`Cosmos-Predict2-2B-Video2World`, gated; no access) is the Wan2.1 VAE; the others (the base DiT, the RoboCasa /
    ALOHA policies) are only default `checkpoint.load_path`s, replaced by the LIBERO policy checkpoint."""
    import huggingface_hub

    original = huggingface_hub.hf_hub_download

    def hf_hub_download(repo_id, filename, **kw):
        if (repo_id, filename) == ("nvidia/Cosmos-Predict2-2B-Video2World", "tokenizer/tokenizer.pth"):
            return str(VAE)
        if repo_id.startswith(("nvidia/Cosmos-Predict2", "nvidia/Cosmos-Policy")) and filename.endswith(".pt"):
            return str(CKPT)
        return original(repo_id=repo_id, filename=filename, **kw)

    huggingface_hub.hf_hub_download = hf_hub_download


def ref(args) -> None:
    patch_hf()
    sys.path.insert(0, os.getcwd())
    import numpy as np
    from cosmos_policy._src.predict2.utils.model_loader import load_model_from_checkpoint
    from cosmos_policy.experiments.robot import cosmos_utils as cu
    from cosmos_policy.experiments.robot.libero import run_libero_eval as rle
    from cosmos_policy.experiments.robot.libero.libero_utils import get_libero_dummy_action, get_libero_env
    from cosmos_policy.utils.utils import set_seed_everywhere
    from libero.libero import benchmark

    cfg = rle.PolicyEvalConfig(
        config="cosmos_predict2_2b_480p_libero__inference_only", ckpt_path=str(CKPT),
        dataset_stats_path=str(CKPT_DIR / "libero_dataset_statistics.json"),
        t5_text_embeddings_path=str(CKPT_DIR / "libero_t5_embeddings.pkl"), seed=SEED, deterministic=True,
    )  # fmt: skip
    os.environ["DETERMINISTIC"] = "True"
    set_seed_everywhere(cfg.seed)
    cu.init_t5_text_embeddings_cache(cfg.t5_text_embeddings_path)
    stats = cu.load_dataset_stats(cfg.dataset_stats_path)
    model, _ = load_model_from_checkpoint(cfg.config, str(CKPT), cfg.config_file, load_ema_to_reg=False)
    model.eval()
    model = model.to(cu.DEVICE)
    sd = torch.load(CKPT, map_location="cpu", weights_only=False)
    sd = sd.get("model", sd)
    ours = {k for k in model.state_dict() if not k.endswith("_extra_state")}
    missing = sorted(k for k in ours if k not in sd)
    print("checkpoint keys", len(sd), "model keys", len(ours), "missing", missing[:20])
    assert not missing, "the reference loads the checkpoint with strict=False: every model weight must come from it"

    rec: dict[str, list] = {}

    def keep(name, x):
        rec.setdefault(name, []).append(x.detach().cpu().clone() if torch.is_tensor(x) else x)

    encode, denoise, net_forward = model.encode, model.denoise, model.net.forward

    def encode_hook(state):
        keep("video_in", state)
        out = encode(state)
        keep("latents", out)
        return out

    def denoise_hook(xt, sigma, condition):
        keep("xt", xt)
        keep("sigma", sigma)
        keep("gt", condition.gt_frames)
        keep("mask", condition.condition_video_input_mask_B_C_T_H_W)
        out = denoise(xt, sigma, condition)
        keep("x0", out.x0)
        return out

    def net_hook(**kw):
        for k in ("x_B_C_T_H_W", "timesteps_B_T", "crossattn_emb", "fps", "padding_mask"):
            keep(f"net.{k}", kw[k])
        out = net_forward(**kw)
        keep("net.out", out)
        return out

    model.encode, model.denoise, model.net.forward = encode_hook, denoise_hook, net_hook
    calls = []
    for suite, task_id in TASKS:
        task_suite = benchmark.get_benchmark_dict()[suite]()
        env, task = get_libero_env(task_suite.get_task(task_id), cfg.model_family, resolution=cfg.env_img_res)
        env.reset()
        obs = env.set_init_state(task_suite.get_task_init_states(task_id)[0])
        t, queue = 0, []
        while len(calls) < args.calls * (TASKS.index((suite, task_id)) + 1):
            set_seed_everywhere(0)  # the DETERMINISTIC eval reseeds before every env step
            if t < 10:
                obs, _, done, _ = env.step(get_libero_dummy_action(cfg.model_family))
                t += 1
                continue
            if not queue:
                observation = rle.prepare_observation(obs, 224, cfg.flip_images)
                out = cu.get_action(cfg, model, stats, observation, task, seed=cfg.seed, num_denoising_steps_action=5)
                raw = {k: np.array(obs[k]) for k in ("agentview_image", "robot0_eye_in_hand_image",
                       "robot0_gripper_qpos", "robot0_eef_pos", "robot0_eef_quat")}  # fmt: skip
                calls.append({"suite": suite, "task_id": task_id, "t": t, "task": task, "raw": raw,
                              "actions": np.stack(out["actions"]), "value": out["value_prediction"],
                              "latent": out["generated_latent"].cpu()})  # fmt: skip
                queue = list(out["actions"])
            obs, _, done, _ = env.step(queue.pop(0).tolist())
            t += 1
            if done:
                break
        env.close()
    torch.save({"calls": calls, "rec": rec}, args.out)
    print("saved", len(calls), "calls to", args.out)


def _load_dit_module():
    """Our DiT module by file path: the reference env is Python 3.10, openram's package needs 3.11."""
    import importlib.util

    path = Path(__file__).resolve().parents[2] / "openram/models/backbone/cosmos_predict2/dit.py"
    spec = importlib.util.spec_from_file_location("cosmos_dit", path)
    module = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
    sys.modules["cosmos_dit"] = module
    spec.loader.exec_module(module)  # type: ignore[union-attr]
    return module


def te(args) -> None:
    """Transformer Engine's RMSNorm and fused RoPE (reference env) vs their torch re-expressions in our DiT."""
    import transformer_engine as te_
    from transformer_engine.pytorch.attention import apply_rotary_pos_emb

    dit = _load_dit_module()
    torch.manual_seed(0)
    dev = "cuda"
    for dim, rows in ((128, (3, 1764 * 16)), (128, (3, 512 * 16)), (2048, (3, 9))):
        norm = te_.pytorch.RMSNorm(dim, eps=1e-6).to(dev, torch.bfloat16)
        with torch.no_grad():
            norm.weight.copy_(1 + 0.1 * torch.randn(dim))
        x = (torch.randn(*rows, dim, device=dev) * 3).to(torch.bfloat16).requires_grad_()
        dz = (torch.randn(*rows, dim, device=dev) * 1e-3).to(torch.bfloat16)
        a = norm(x)
        a.backward(dz)
        ta = (x.grad, norm.weight.grad)
        x.grad = None
        w = norm.weight.detach().clone().requires_grad_()
        b = dit.rms_norm(x, w)
        b.backward(dz)
        print(
            f"rmsnorm dim {dim} rows {rows}: out {(a != b).sum().item()} / {a.numel()} differ, dx "
            f"{(ta[0] != x.grad).sum().item()}, dgamma {(ta[1] != w.grad).sum().item()} / {dim}"
        )
    c = dit.CosmosPredict2DiTConfig()
    fps = torch.tensor([16.0], dtype=torch.bfloat16, device=dev)
    freqs = dit.rope_angles(c, 9, 14, 14, fps, dev)
    for dtype in (torch.float32, torch.bfloat16):
        q = torch.randn(2, freqs.shape[0], 16, 128, device=dev).to(dtype)
        a = apply_rotary_pos_emb(q, freqs, tensor_format="bshd", fused=True)
        f = freqs.view(1, -1, 1, 128)
        qf = q.float()
        rot = torch.cat([-qf[..., 64:], qf[..., :64]], dim=-1)
        variants = {
            "ours": dit.rope_apply(q, freqs),
            "plain": (qf * f.cos() + rot * f.sin()).to(dtype),
            "fma(rot*sin)": dit._fma(rot, f.sin(), qf * f.cos()).to(dtype),
        }
        for name, b in variants.items():
            print(f"rope {dtype} {name}: {(a != b).sum().item()} / {a.numel()} differ")
        q.requires_grad_()
        g = torch.randn_like(q)
        (ga,) = torch.autograd.grad(apply_rotary_pos_emb(q, freqs, tensor_format="bshd", fused=True), q, g)
        (gb,) = torch.autograd.grad(dit.rope_apply(q, freqs), q, g)
        print(f"rope {dtype} backward: {(ga != gb).sum().item()} / {ga.numel()} differ")
    one = torch.zeros(1, freqs.shape[0], 1, 128, device=dev)
    one[..., :64] = 1.0
    cs = apply_rotary_pos_emb(one, freqs, tensor_format="bshd", fused=True)  # = cos on the first half
    print("TE cos == torch cos:", torch.equal(cs[0, :, 0, :64], freqs[:, 0, 0, :64].cos()))


def ours(args) -> None:
    import dataclasses

    import numpy as np

    from openram.models.cosmos_policy import CosmosPolicy, CosmosPolicyProcessor

    # As the reference at its VAE encode / DiT calls: its loader enables TF32, the DETERMINISTIC eval reseeds with
    # set_seed_everywhere (cuDNN deterministic, no benchmark).
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
    data = torch.load(args.ref, weights_only=False)
    policy = CosmosPolicy.from_pretrained(args.ckpt, dtype=torch.bfloat16, device="cuda")
    policy.config = dataclasses.replace(policy.config, noise_seed=SEED)
    processor = CosmosPolicyProcessor.from_pretrained(args.ckpt)
    rec: dict[str, list] = {}

    def keep(name, x):
        rec.setdefault(name, []).append(x.detach().cpu().clone())

    encode_video, denoise, net_forward = policy.encode_video, policy.denoise, policy.net.forward

    def encode_hook(video, **kw):
        out = encode_video(video, **kw)
        keep("latents", out)
        return out

    def denoise_hook(xt, sigma, gt, mask, context, fps, padding_mask):
        keep("xt", xt)
        keep("sigma", sigma)
        keep("gt", gt)
        keep("mask", mask)
        out = denoise(xt, sigma, gt, mask, context, fps, padding_mask)
        keep("x0", out)
        return out

    def net_hook(x, timesteps, context, mask, padding_mask, fps):
        for k, v in (("x_B_C_T_H_W", x), ("timesteps_B_T", timesteps), ("crossattn_emb", context), ("fps", fps),
                     ("padding_mask", padding_mask)):  # fmt: skip
            keep(f"net.{k}", v)
        out = net_forward(x, timesteps, context, mask, padding_mask, fps)
        keep("net.out", out)
        return out

    policy.encode_video, policy.denoise, policy.net.forward = encode_hook, denoise_hook, net_hook
    calls = []
    for call in data["calls"]:
        raw = call["raw"]
        state = np.concatenate([raw["robot0_gripper_qpos"], raw["robot0_eef_pos"], raw["robot0_eef_quat"]])
        sample = {
            "observation.images.image": torch.from_numpy(np.ascontiguousarray(raw["agentview_image"][::-1, ::-1]))[
                None
            ],
            "observation.images.wrist_image": torch.from_numpy(
                np.ascontiguousarray(raw["robot0_eye_in_hand_image"][::-1, ::-1])
            )[None],
            "meta.robot_states": torch.from_numpy(state)[None],
            "task": call["task"],
            "embodiment": "libero",
        }
        inputs = {k: v.cuda() for k, v in processor([sample], mode="infer").items()}
        keep("video_in", inputs["video"])
        out = policy.predict_action(inputs)
        actions = processor.postprocess_actions(out.actions, [sample])[0].numpy()
        calls.append({"actions": actions, "value": out.aux["value"][0].item(), "latent": out.aux["latent"].cpu()})
    torch.save({"calls": calls, "rec": rec}, args.out)
    print("saved", len(calls), "calls to", args.out)


def vae(args) -> None:
    """Debug: the VAE encoder's per-layer outputs on the first recorded video, reference (cwd = its repo) or ours."""
    data = torch.load(args.ref, weights_only=False)
    video = data["rec"]["video_in"][0].cuda()  # the reference's normalized bf16 video
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
    if args.side == "ref":
        patch_hf()
        sys.path.insert(0, os.getcwd())
        from cosmos_policy.tokenizers.wan2pt1 import Wan2pt1VAEInterface

        tok = Wan2pt1VAEInterface(chunk_duration=33, vae_pth=str(VAE), temporal_window=16)
        model, encode = tok.model.model, tok.encode
    else:
        from openram.models.cosmos_policy import CosmosPolicy

        policy = CosmosPolicy.from_pretrained(args.ckpt, dtype=torch.bfloat16, device="cuda")
        model = policy.vae

        def encode(v):
            return policy.vae.encode(v, 16)

    rec: dict[str, list] = {}
    for name, m in model.encoder.named_modules():
        if name and name.count(".") <= 1:
            m.register_forward_hook(lambda mod, i, o, n=name: rec.setdefault(n, []).append(o.detach().cpu()))
    with torch.no_grad():
        out = encode(video)
    rec["out"] = [out.cpu()]
    torch.save(rec, args.out)


def compare_vae(args) -> None:
    a, b = torch.load(args.ref, weights_only=False), torch.load(args.ours, weights_only=False)
    for k in a:
        if k not in b:
            print(k, "missing in ours")
            continue
        same = [x.shape == y.shape and torch.equal(x, y) for x, y in zip(a[k], b[k], strict=False)]
        print(k, len(a[k]), len(b[k]), same)


def compare(args) -> None:
    import numpy as np

    a, b = torch.load(args.ref, weights_only=False), torch.load(args.ours, weights_only=False)
    bad = 0
    for i, (ca, cb) in enumerate(zip(a["calls"], b["calls"], strict=True)):
        for k in ("actions", "latent"):
            x, y = np.asarray(ca[k]), np.asarray(cb[k])
            eq = x.dtype == y.dtype and np.array_equal(x, y)
            bad += not eq
            if not eq:
                print(f"call {i} {k}: DIFF max {np.abs(x.astype(np.float64) - y.astype(np.float64)).max():.3e}")
        bad += ca["value"] != cb["value"]
    for k in a["rec"]:
        if k not in b["rec"]:
            print(f"{k}: not recorded by ours")
            continue
        n_diff = 0
        for x, y in zip(a["rec"][k], b["rec"][k], strict=True):
            if k == "video_in":  # the reference records it after its [-1, 1] normalization
                y = y.to(torch.bfloat16) / 127.5 - 1.0
            if k == "latents":  # the reference records the VAE's bf16 output, ours its float32 copy
                x = x.float()
            if x.shape != y.shape or x.dtype != y.dtype or not torch.equal(x, y):
                n_diff += 1
                if n_diff == 1:
                    d = (x.double() - y.double()).abs().max().item() if x.shape == y.shape else float("nan")
                    print(f"{k}: first diff {x.shape} {x.dtype} vs {y.shape} {y.dtype}, max |diff| {d:.3e}")
        print(f"{k}: {len(a['rec'][k]) - n_diff}/{len(a['rec'][k])} bit-identical")
        bad += n_diff
    print(f"{len(a['calls'])} calls, {'ALL BIT-IDENTICAL' if not bad else f'{bad} mismatches'}")


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("ref")
    r.add_argument("--out", required=True)
    r.add_argument("--calls", type=int, default=2, help="policy calls per task")
    sub.add_parser("te")
    d = sub.add_parser("vae")
    d.add_argument("--side", choices=["ref", "ours"], required=True)
    d.add_argument("--ref", required=True)
    d.add_argument("--ckpt")
    d.add_argument("--out", required=True)
    cv = sub.add_parser("compare_vae")
    cv.add_argument("ref")
    cv.add_argument("ours")
    v = sub.add_parser("convert")
    v.add_argument("--out", required=True)
    o = sub.add_parser("ours")
    o.add_argument("--ref", required=True)
    o.add_argument("--ckpt", required=True)
    o.add_argument("--out", required=True)
    c = sub.add_parser("compare")
    c.add_argument("ref")
    c.add_argument("ours")
    args = p.parse_args()
    if args.cmd == "convert":
        from openram.models.cosmos_policy.convert_cosmos_policy_checkpoint import convert_release

        convert_release(CKPT_DIR, VAE, Path(args.out))
        return
    {"ref": ref, "ours": ours, "compare": compare, "te": te, "vae": vae, "compare_vae": compare_vae}[args.cmd](args)


if __name__ == "__main__":
    main()
