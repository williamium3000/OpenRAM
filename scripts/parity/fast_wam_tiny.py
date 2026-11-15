"""Quick FastWAM port check without downloads: a tiny randomly initialized reference MoT (its own classes) vs our
`FastWAMCore` with the same weights, on GPU in bf16 (inference path; the training forward and loss are checked by
fast_wam_train_tiny.py). Runs in the `fastwam_ref` env:
  python scripts/parity/fast_wam_tiny.py
"""

from __future__ import annotations

from types import SimpleNamespace

import torch
from fastwam.models.wan22.action_dit import ActionDiT as RefActionDiT
from fastwam.models.wan22.fastwam import FastWAM as RefFastWAM
from fastwam.models.wan22.mot import MoT
from fastwam.models.wan22.wan_video_dit import WanVideoDiT as RefVideoDiT

from actionkit.models.backbone.wan.dit import WanDiTConfig
from actionkit.models.fast_wam.configuration_fast_wam import FastWAMConfig
from actionkit.models.fast_wam.convert_fast_wam_checkpoint import convert_state_dict
from actionkit.models.fast_wam.modeling_fast_wam import FastWAMCore

V = WanDiTConfig(hidden_dim=256, ffn_dim=512, text_dim=64, num_heads=2, attn_head_dim=128, num_layers=3)
C = FastWAMConfig(video=V, action_hidden_dim=128, action_ffn_dim=256, action_dim=7, proprio_dim=8)


@torch.no_grad()
def main() -> None:
    torch.manual_seed(0)
    video = RefVideoDiT(
        hidden_dim=V.hidden_dim, in_dim=V.in_dim, ffn_dim=V.ffn_dim, out_dim=V.out_dim, text_dim=V.text_dim,
        freq_dim=V.freq_dim, eps=V.eps, patch_size=V.patch_size, num_heads=V.num_heads,
        attn_head_dim=V.attn_head_dim, num_layers=V.num_layers, has_image_input=False, seperated_timestep=True,
        video_attention_mask_mode="first_frame_causal",
    )  # fmt: skip
    action = RefActionDiT(
        hidden_dim=C.action_hidden_dim, action_dim=C.action_dim, ffn_dim=C.action_ffn_dim, text_dim=V.text_dim,
        freq_dim=V.freq_dim, eps=V.eps, num_heads=V.num_heads, attn_head_dim=V.attn_head_dim, num_layers=V.num_layers,
    )  # fmt: skip
    mot = MoT({"video": video, "action": action})
    proprio = torch.nn.Linear(C.proprio_dim, V.text_dim)
    ref = SimpleNamespace(video_expert=video, action_expert=action, mot=mot)
    for m in (mot, proprio):
        m.to("cuda", torch.bfloat16).eval()

    ours = FastWAMCore(C)
    ours.load_state_dict(convert_state_dict({"mot": mot.state_dict(), "proprio_encoder": proprio.state_dict()}))
    ours.to("cuda", torch.bfloat16).eval()

    g = torch.Generator().manual_seed(1)
    bf = {"device": "cuda", "dtype": torch.bfloat16}
    latents = torch.randn(2, V.in_dim, 3, 14, 28, generator=g).to(**bf)
    actions = torch.randn(2, 32, C.action_dim, generator=g).to(**bf)
    ctx = torch.randn(2, 11, V.text_dim, generator=g).to(**bf)
    ctx_mask = torch.ones(2, 11, dtype=torch.bool, device="cuda")
    t_a = torch.tensor([500.0, 50.0], **bf)

    first = latents[:, :, :1]
    tokens, _, t_mod, vctx, vmask, freqs, *_, tpf1 = video.prepare(
        first, torch.zeros(2, **bf), ctx, ctx_mask, None, True
    )
    m1 = RefFastWAM._build_mot_attention_mask(ref, tpf1, 32, tpf1, torch.device("cuda"))
    k, v = mot.prefill_video_cache_tensor(tokens, freqs, t_mod, vctx, vmask, m1[:tpf1, :tpf1])
    ra = RefFastWAM._denoise_action_with_video_cache(ref, actions, t_a, ctx, ctx_mask, k, v, m1[tpf1:])
    cache = ours.prefill_video(first, ctx, m1[:tpf1, :tpf1])
    oa = ours.action_velocity(actions, t_a, ctx, cache, m1[tpf1:])
    print("cache k", max((a - b).abs().max().item() for (a, _), b in zip(cache, k, strict=True)))
    print("cached action", (oa - ra).abs().max().item())


if __name__ == "__main__":
    main()
