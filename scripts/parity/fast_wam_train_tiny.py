"""Quick FastWAM training-loss parity without downloads: a tiny randomly initialized reference `FastWAMOptionalIDM`
(its own classes and `training_loss`, with `build_inputs` replaced by given latents / text) vs our `FastWAMCore.loss`
with the same weights, same seed, on GPU in bf16. Checks loss parts and every gradient for exact equality, for
`action_idm_prob` 0, 0.5 and 1. Runs in the `fastwam_ref` env:
  CUDA_VISIBLE_DEVICES=0 python scripts/parity/fast_wam_train_tiny.py
"""

from __future__ import annotations

import dataclasses
import sys

import torch
from fastwam.models.wan22.action_dit import ActionDiT as RefActionDiT
from fastwam.models.wan22.fastwam_optional_idm import FastWAMOptionalIDM
from fastwam.models.wan22.mot import MoT
from fastwam.models.wan22.wan_video_dit import WanVideoDiT as RefVideoDiT
from torch import nn

from actionkit.models.backbone.wan.dit import WanDiTConfig
from actionkit.models.fast_wam.configuration_fast_wam import FastWAMConfig
from actionkit.models.fast_wam.convert_fast_wam_checkpoint import convert_state_dict
from actionkit.models.fast_wam.modeling_fast_wam import FastWAMCore

V = WanDiTConfig(hidden_dim=256, ffn_dim=512, text_dim=64, num_heads=2, attn_head_dim=128, num_layers=3)
C = FastWAMConfig(video=V, action_hidden_dim=128, action_ffn_dim=256, action_dim=7, proprio_dim=8)
B, F, H, W, L = 4, 3, 6, 12, 11  # latents [B, 48, F, H, W]; 9 video frames


class _VAE(nn.Module):  # the loss only reads the temporal factor
    temporal_downsample_factor = 4


def reference(idm_prob: float) -> FastWAMOptionalIDM:
    video = RefVideoDiT(
        hidden_dim=V.hidden_dim, in_dim=V.in_dim, ffn_dim=V.ffn_dim, out_dim=V.out_dim, text_dim=V.text_dim,
        freq_dim=V.freq_dim, eps=V.eps, patch_size=V.patch_size, num_heads=V.num_heads,
        attn_head_dim=V.attn_head_dim, num_layers=V.num_layers, has_image_input=False, seperated_timestep=True,
        fuse_vae_embedding_in_latents=True, video_attention_mask_mode="first_frame_causal",
    )  # fmt: skip
    action = RefActionDiT(
        hidden_dim=C.action_hidden_dim, action_dim=C.action_dim, ffn_dim=C.action_ffn_dim, text_dim=V.text_dim,
        freq_dim=V.freq_dim, eps=V.eps, num_heads=V.num_heads, attn_head_dim=V.attn_head_dim, num_layers=V.num_layers,
    )  # fmt: skip
    ref = FastWAMOptionalIDM(
        video_expert=video, action_expert=action, mot=MoT({"video": video, "action": action}), vae=_VAE(),
        text_dim=V.text_dim, proprio_dim=C.proprio_dim, device="cuda", torch_dtype=torch.bfloat16,
        video_train_shift=C.video_shift, action_train_shift=C.action_shift,
    )  # fmt: skip
    ref.action_idm_prob, ref.video_cond_noise_prob = idm_prob, 0.0
    return ref


def main() -> None:
    g = torch.Generator().manual_seed(1)
    bf = {"device": "cuda", "dtype": torch.bfloat16}
    latents = torch.randn(B, V.in_dim, F, H, W, generator=g).to(**bf)
    actions = torch.randn(B, 32, C.action_dim, generator=g).to(**bf)
    text = torch.randn(B, L, V.text_dim, generator=g).to(**bf)
    proprio = torch.randn(B, C.proprio_dim, generator=g).to(**bf)
    action_is_pad = (torch.arange(32) >= torch.tensor([32, 32, 20, 3])[:, None]).cuda()
    frame_is_pad = (torch.arange(9) >= torch.tensor([9, 9, 6, 1])[:, None]).cuda()
    failed = False
    for idm_prob in (0.0, 0.5, 1.0):
        torch.manual_seed(0)
        ref = reference(idm_prob).to("cuda", torch.bfloat16)
        ours = FastWAMCore(dataclasses.replace(C, action_idm_prob=idm_prob))
        ours.load_state_dict(
            convert_state_dict({"mot": ref.mot.state_dict(), "proprio_encoder": ref.proprio_encoder.state_dict()})
        )
        ours.to("cuda", torch.bfloat16)

        def build_inputs(sample, tiled=False, ref=ref):
            context, mask = ref._append_proprio_to_context(
                text, torch.ones(B, L, dtype=torch.bool, device="cuda"), proprio
            )
            return {
                "input_latents": latents, "first_frame_latents": latents[:, :, :1], "context": context,
                "context_mask": mask, "fuse_vae_embedding_in_latents": True, "action": actions,
                "action_is_pad": action_is_pad, "image_is_pad": frame_is_pad,
            }  # fmt: skip

        ref.build_inputs = build_inputs
        torch.manual_seed(42)
        ref_loss, ref_parts = ref.training_loss({})
        ref_loss.backward()
        idm, joint_forward = [], ours.joint_forward
        ours.joint_forward = lambda *a, f=joint_forward, idm=idm: idm.append(a[-1].tolist()) or f(*a)
        torch.manual_seed(42)
        loss, parts = ours.loss(latents, ours.context(text, proprio), actions, action_is_pad, frame_is_pad)
        loss.backward()

        ref_grads = convert_state_dict(
            {
                "mot": {n: p.grad for n, p in ref.mot.named_parameters()},
                "proprio_encoder": {n: p.grad for n, p in ref.proprio_encoder.named_parameters()},
            }
        )
        grad_diff = max((p.grad.float() - ref_grads[n].float()).abs().max().item() for n, p in ours.named_parameters())
        r = {
            "loss": (loss - ref_loss).abs().item(),
            "video": abs(parts["video"].item() - ref_parts["loss_video"]),
            "action": abs(parts["action"].item() - ref_parts["loss_action"]),
            "max_grad_diff": grad_diff,
        }
        print(f"action_idm_prob={idm_prob}: idm per sample {idm[0]}, loss={loss.item():.6f}", r, flush=True)
        failed |= any(v != 0 for v in r.values())
    print("FAIL" if failed else "PASS: bit-identical loss and gradients")
    sys.exit(int(failed))


if __name__ == "__main__":
    main()
