"""Parity of actionkit's Wan2.2 VAE / UMT5 text encoder + tokenizer with FastWAM's, loaded by FastWAM's own loader.

Run on a GPU server in the reference env (has both `fastwam` and `actionkit`):
    source ~/actionkit/env.sh fastwam_ref && python scripts/parity/wan_components.py
Weights come from $DIFFSYNTH_MODEL_BASE_PATH (<repo_id>/<file>). Exits 1 unless every diff is exactly 0.
"""

import sys
from pathlib import Path

import torch
from fastwam.models.wan22.helpers.loader import _load_registered_model, _resolve_configs
from fastwam.models.wan22.wan_video_text_encoder import HuggingfaceTokenizer
from safetensors.torch import load_file

from actionkit.models.backbone.wan.text_encoder import WanTextEncoder, WanTextEncoderConfig, WanTokenizer
from actionkit.models.backbone.wan.vae import WanVAE

PROMPTS = [
    f"A video recorded from a robot's point of view executing the following instruction: {task}"
    for task in [
        "put the bowl on the plate",
        "pick up the black bowl between the plate and the ramekin and place it on the plate",
        "  open the top drawer\nand put the bowl inside ",
        "turn on the stove " * 40,  # truncated
    ]
]
MAX_LEN = 128  # FastWAM's tokenizer_max_len for LIBERO
failed = []


def report(name, a, b):
    diff = (a.float() - b.float()).abs().max().item() if a.shape == b.shape else float("inf")
    print(f"{name:32s} {tuple(a.shape)!s:24s} max|diff| = {diff:.3g}", flush=True)
    if diff != 0:
        failed.append(name)


_, text_cfg, vae_cfg, tok_cfg = _resolve_configs("Wan-AI/Wan2.2-TI2V-5B", "Wan-AI/Wan2.1-T2V-1.3B")
for cfg in (text_cfg, vae_cfg, tok_cfg):
    cfg.download_if_necessary()  # resolves paths; DIFFSYNTH_SKIP_DOWNLOAD=true on the servers
print("files:", text_cfg.path, vae_cfg.path, tok_cfg.path, sep="\n  ")
dtype = torch.bfloat16

# --- tokenizer + text encoder (bf16 only: two fp32 UMT5-XXL copies would need ~46 GB) ---
ref_tok = HuggingfaceTokenizer(name=tok_cfg.path, seq_len=MAX_LEN, clean="whitespace")
ref_ids, ref_mask = ref_tok(PROMPTS, return_mask=True, add_special_tokens=True)
ids, mask = WanTokenizer(Path(tok_cfg.path) / "tokenizer.json", MAX_LEN)(PROMPTS)
report("token ids", ref_ids, ids)
report("token mask", ref_mask, mask)

ids, mask = ref_ids.cuda(), ref_mask.cuda().bool()  # as FastWAM.encode_prompt passes them
with torch.no_grad():
    ref_te = _load_registered_model(text_cfg.path, "wan_video_text_encoder", torch_dtype=dtype, device="cuda").eval()
    ref_emb = ref_te(ids, mask)
    del ref_te
    with torch.device("meta"):
        te = WanTextEncoder(WanTextEncoderConfig())
    te.load_state_dict(load_file(text_cfg.path, device="cuda"), assign=True)
    report("text embedding bf16", ref_emb, te.to(dtype).eval()(ids, mask))
    del te, ref_emb
torch.cuda.empty_cache()

# --- VAE: a 9-frame video and its first frame alone; both decoders get the reference latents ---
video = torch.rand(1, 3, 9, 224, 448, generator=torch.Generator().manual_seed(0)) * 2 - 1
vae_sd = load_file(vae_cfg.path)
for dtype in (torch.bfloat16, torch.float32):
    name = str(dtype).removeprefix("torch.")
    ref_vae = _load_registered_model(vae_cfg.path, "wan_video_vae", torch_dtype=dtype, device="cuda").eval()
    vae = WanVAE()
    vae.load_state_dict(vae_sd)
    vae = vae.to("cuda", dtype).eval()
    x = video.to("cuda", dtype)
    with torch.no_grad():
        ref_z = ref_vae.model.encode(x, ref_vae.scale)
        report(f"latents {name}", ref_z, vae.encode(x))
        report(
            f"first-frame latents {name}", ref_vae.model.encode(x[:, :, :1], ref_vae.scale), vae.encode(x[:, :, :1])
        )
        report(f"decoded video {name}", ref_vae.decode(ref_z, device="cuda"), vae.decode(ref_z))
    del ref_vae, vae
    torch.cuda.empty_cache()

print("FAILED: " + ", ".join(failed) if failed else "ALL BIT-EXACT")
sys.exit(1 if failed else 0)
