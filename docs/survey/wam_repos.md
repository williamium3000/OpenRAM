# WAM repo survey (Nov 2026): implementation notes for a representation-vs-imagination framework

All repos are shallow clones under `scratchpad/repos/` and were read only (no install, run or import). Tags: **[V]** means verified in code (file:line given in the sections), **[P]** means from paper, README or issue, **[I]** means inferred. Sections 2-6 are the detailed per-repo notes. Section 1 is the cross-repo synthesis.

## 1. Synthesis

### 1.1 Comparison table

| Repo (URL) | License | Released | Video backbone / wrapper | Action attachment | Mask impl. | Action sees future video? | Per-stream t | Test-time future handling |
|---|---|---|---|---|---|---|---|---|
| OpenWAM-Official (github.com/OpenWAM-Official/OpenWAM) | Apache-2.0 | train+deploy+evals, ckpts, data | Wan2.2-5B / Wan2.1 VACE / Wan2.1-I2V-14B (vendored DiffSynth), Cosmos-Predict2.5, Cosmos3 | single (shared DiT, opt. MoE FFN), dual (MoT joint-SA, cross-attn bridge, IDM), tri (MoT+Qwen3-VL) | dense bool + SDPA | configurable: mutual / a-sees-v / v-sees-a / isolated | independent, uniform over shifted grid | 2-D (t_v,t_a) schedule incl. lead/lag async; no explicit drop-future path [V] |
| FastWAM (yuantianyuan01/FastWAM) | MIT | train+infer, uncond+optional-IDM ckpts | Wan2.2-5B (DiffSynth-style vendored) | MoT, narrow expert | dense bool SDPA | uncond: frame-0 only; joint: all; IDM: clean cond copy | independent, shift v5 / a1 | uncond drops future exactly (KV of frame 0 only) [V] |
| LingBot-VA (Robbyant/lingbot-va) + LeRobot port | Apache-2.0 [P] | train (no latent extractor), ckpts | Wan2.2-5B (diffusers fork) | shared 30-block DiT, separate embed/head (paper says 2-stream) | FlexAttention, packed noisy+clean copies | yes, clean GT same-chunk video (teacher forcing) | independent per latent frame | cannot drop; `video_exec_step` truncation only |
| DreamZero (dreamzero0/dreamzero) | Apache-2.0 | train+infer, 14B ckpts, DROID data | Wan2.1-I2V-14B (own fork) | action tokens in same DiT (AR chunks) | loops of flash-attn calls | yes, noisy same-chunk video, bidirectional | shared per chunk (decoupled mode off) | AR, real obs replace predicted in KV; cos-sim step skipping |
| Cosmos Policy (NVlabs/cosmos-policy) | Apache-2.0 | train+ckpts+data | Cosmos-Predict2 (imaginaire) | actions/value as injected latent frames, no new params | full bidirectional | yes | one t per sample | cannot drop; joint denoise |
| GigaWorld-Policy (open-gigaai/giga-world-policy) | no LICENSE file (HF card Apache, paper NC) | finetune code + 0.5 ckpt, open-loop eval only | Wan2.2-TI2V-5B via diffusers (re-implemented blocks) | MoT | dense float mask SDPA | **no** (state+frame0+action only) | v0.5 independent (v shift 2, a shift 5) | drop is exact; KV cache of state+frame0 |
| Motus (thu-ml/Motus) | Apache-2.0 | train+ckpts | Wan2.2-5B + Qwen3-VL-2B | tri-MoT | **no mask** | yes (and VLM padding attended) | independent train, tied inference | always denoises video |
| Genie Envisioner GE-Act (AgibotTech/Genie-Envisioner) | split: core CC BY-NC-SA, LTX/diffusers parts Apache | train+ckpts | LTX-Video 2B | per-layer one-way cross-attn, ~512-wide | structural | future pinned to pure noise t=1 in training | n/a (future fixed at t=1) | one video pass, cached for all action steps |
| UVA (ShuangLI59/unified_video_action) | MIT | train+ckpts | MAR (small, from scratch) | joint tokens + diffusion heads | MAR masking | partially: up to 30% GT future visible in joint mode (leak) | mode-dependent | policy mode skips video decode |
| UWM (WEIRDLabUW/unified-world-model) | none | train | small DiT from scratch | joint tokens | none | yes (via t pinning) | **independent uniform**, global embedding | modes via pinning t (policy = future at max noise) |
| VPP (roboterax/video-prediction-policy) | MIT | train+ckpts | SVD (frozen, diffusers) | features to diffusion action head | n/a | one-step noisy features only | n/a | one truncated forward at max noise |
| Stanford OpenWAM (OpenWAM/OpenWAM) | **AGPL-3.0** | train+infer, video-pretrain weights only | Wan2.2-TI2V-5B in LingBot-VA transformer format (converted from diffusers) | `dual_expert` MoT (2B, 2048-wide) or `parallel_stream` | single visibility fn drives FlexAttention (train) and dense (infer) | per "program": joint/VTA/ATV/decoupled/noisy variants | independent per frame; clean video re-noised p=0.5 to sigma in [0.5,1] | `--action-only-rollout` prunes unreachable tokens (exact for decoupled) |
| Faster-WAM (hustvl/FasterWAM) | Apache-2.0 | train+infer | Wan2.2-5B (FastWAM fork) | MoT, KV cache at 8/30 layers | dense | yes (joint training) | random t_v in training | **future latents at max noise, one pass** [V, re-checked `jointwam.py:264-430`] |
| Efficient-WAM / AHA-WAM / Streaming-WAM / Flash-WAM | Apache / MIT / Apache / CC BY-NC | various (see s.6) | sliced Wan2.2 1B / Wan / Wan / LingBot-VA | see s.6 | see s.6 | AHA: never; Streaming: 1-step noisy; Flash: clean generated | see s.6 | Efficient: `video_refresh_steps`; Flash: distilled few-step |

### 1.2 Implementation choices that affect the representation-vs-imagination ablation

1. **"Inference-time future conditioning" in the released code mostly isn't imagination.** Faster-WAM [V], GE-Act [V], VPP [V], Streaming-WAM [V] and UWM policy mode [V] all feed future-video slots at pure noise (sigma=1) or near it, in one pass, then cache. Faster-WAM's own ablation [P] shows OOD *drops* with more video denoising (LIBERO-Plus 73.6 at 1 pass vs 68.3 at 10 steps), and its "current-only" control (51.0) is close to Fast-WAM (49.1). Simple-WAM [P] reaches the same conclusion ("preparing, not generating the future"). The study therefore needs at least three test-time arms, not two:
   - (a) future tokens deleted;
   - (b) future slots present at sigma=1 (extra positions and compute, no content);
   - (c) future denoised k of N steps, up to fully denoised.

   Add (d) corrupted, shuffled or other-episode future, (e) ground-truth oracle future (as in Cosmos Policy's clean-frame roles), and (f) a placebo with the same token count and no future semantics (registers). (a) and (b) differ because of positions, registers and the backbone prior.
2. **Train/test-visibility mismatch confounds "drop future at test time".**
   - Exact drop is valid only where action never attended to future tokens in training: FastWAM-uncond [V], GigaWorld [V], AHA-WAM [V], OpenWAM-Official `isolated`/`video_sees_action` [V], Stanford `decoupled` [V].
   - Dropping elsewhere is OOD: LingBot-VA, DreamZero, Cosmos Policy, Motus, Efficient-WAM's 86.7 -> 65.8 "remove future" [P].
   - Fix: FastWAM Optional-IDM (p=0.5 per-sample mask switch, one checkpoint, both modes: 98.55 vs 97.75 LIBERO [P]) or Flex-pi's random per-sample visibility dropout with all streams still supervised.
   - The framework should train with stochastic visibility so a single checkpoint serves all arms.
3. **Training-time mask results disagree across repos and must be reproduced under one recipe.**
   - OpenWAM-Official (issue #32, RoboTwin from scratch [P]): isolated 87.4, video-sees-action 87.6, action-sees-video 92.4, mutual 92.2. Mutual wins after pretraining.
   - GigaWorld v0 [P]: action-sees-future 0.81 vs blind 0.83.
   - Stanford OpenWAM LIBERO [P]: VTA 98.6, decoupled 98.0, joint 97.6.
   - FastWAM's future is only 2 latent frames for 32 actions [V]; OpenWAM-Official RoboTwin has 3 latent frames [V]. Horizon length is an uncontrolled variable everywhere, so sweep it.
4. **Clean first-frame / context conditioning.**
   - Correct in OpenWAM-Official [V]: clean latent replaced after noising, per-token t=0 adaLN, frame 0 excluded from the loss, frame-0 rows blocked from future and action (`first_frame_causal`). FastWAM and Faster-WAM [V] do the same.
   - Broken in Motus [V]: the clean frame gets the same noisy t embedding, and there is no mask.
   - Leak in UVA [V]: GT future is partially visible to action in joint mode.
   - With full-bidirectional v<->v (default in most), noisy future frames do influence *later* frames but not frame 0. Check this if history >1 frame.
   - Padding tokens are not masked in attention in OpenWAM-Official [V] or Motus (VLM padding) [V].
5. **Per-stream timesteps.**
   - Independent in OpenWAM-Official, FastWAM, LingBot-VA (per frame), GigaWorld-0.5, UWM, Stanford [V].
   - Shared or tied in DreamZero (default), Cosmos Policy, Motus inference [V].
   - Pitfalls:
     - FastWAM `sigma_shift` override applies to both streams (README IDM command runs video at shift 1 vs trained 5) [V].
     - Motus trains on shift-5 but infers on unshifted linspace [V].
     - Faster-WAM tests at sigma=1, where its video loss weight is exactly 0 [P/V per notes]. Simple-WAM fixes this by putting 50% of samples at pure-noise future.
     - Oversample t_v in {0,1} if inverse-dynamics and policy corners are arms.
6. **History noise augmentation** is rare.
   - LingBot-VA: p=0.5, one coin per batch, sigma down to ~0.83.
   - Stanford: p=0.5, sigma in [0.5,1], coin broadcast from rank 0.
   - OpenWAM-Official IDM: cond branch noised p=0.5.
   - No augmentation in DreamZero, Cosmos Policy, GigaWorld [V]. This matters for arm (c): partially denoised futures fed back are OOD unless trained.
7. **Hidden inference defaults that confound ablations.**
   - OpenWAM-Official deploy enables a DiT velocity cache (cos>0.99, up to 3 skips) and torch.compile by default [V].
   - DreamZero step-skipping at cos>0.95 [V].
   - LingBot-VA code uses 25/50 steps vs paper 3/10 [V/P].
   - Faster-WAM LIBERO-Plus headline uses 15% of tasks, 1 trial [P].
   - Pin all of these in the eval config and log them.

### 1.3 Lessons to copy
- **Backbone-agnostic block-loop protocol** (`pre_attn_at_layer`/`post_attn_at_layer`/`finalize`) so MoT, cross-attn, IDM and single-stream compose over Wan/Cosmos (OpenWAM-Official `video_backbone/base.py`, `mot_driver.py`).
- **One visibility function, two backends:** FlexAttention block mask for training, dense or KV-pruned for inference, plus `--action-only-rollout` that prunes everything action can't reach and refuses when invalid (Stanford OpenWAM `chunked_attention_visibility.py`). Enumerated mask knobs with unit tests (OpenWAM-Official `mask_modes.py`, `tests/test_mask_modes.py`).
- **Equivalence self-checks:** FastWAM `infer_joint` re-runs `infer_action` with the same seed and warns if |delta|>1e-2. OpenWAM-Official `tests/test_train_deploy_consistency.py` (train 3-branch IDM == deploy KV-cache path).
- **2-D (t_v, t_a) schedule objects** with lead/lag (OpenWAM-Official `deploy/denoise_schedule.py`). UWM-style "mode = pinned per-stream t".
- **Per-sample stochastic visibility** (FastWAM Optional-IDM, Flex-pi) so one checkpoint serves all test-time arms.
- **Cache-valid masks:** if video can't see action, video K/V of context (or the whole sigma=1 future) is computed once per control step (FastWAM, GigaWorld, Faster-WAM, GE-Act).
- **Systems:**
  - LingBot-VA: FSDP2 + per-block checkpointing + FlexAttention; offline latent + text caches; action tokens at fractional times in the video 3D RoPE; random chunk/window sizes.
  - Stanford: rank-0-broadcast randomness to avoid FSDP hangs.
  - FastWAM: action-expert init by interpolating video weights and scaling sqrt(d_v/d_a).
- **Deploy:**
  - DreamZero: CFG split across 2 GPUs.
  - AHA-WAM: gated zero-init K/V edits to refresh a stale cache.
  - Streaming-WAM: inpaint committed actions as a clean prefix.
  - OpenWAM-Official: async depth-1 prefetch executor.

### 1.4 Mistakes to avoid
- **Silent pretrained-weight skip:** Cosmos Policy's checkpointer skips `.pt` paths (`dcp.py:493`), likely the cause of the RoboCasa 42% vs 67% gap (#7) [V path, I cause]. Assert that loaded-key coverage is 100%.
- **Masks:**
  - None at all (Motus).
  - Dense materialized masks with an SDPA fallback that disables FA (OpenWAM-Official `attention.py`, FastWAM, GigaWorld).
  - Python loops of flash-attn calls (DreamZero).
  - Unmasked padding.
- **Data correctness:**
  - BGR/RGB swap between loaders that went unnoticed because evals "looked fine" (OpenWAM-Official #13).
  - Identical shuffle seed on every rank/worker, giving duplicate samples per global batch (DreamZero #91).
- **On-the-fly VAE + T5 every step** (OpenWAM-Official, FastWAM, DreamZero, Cosmos Policy VAE): precompute offline, but release the extractor (LingBot-VA didn't).
- **Paper vs code drift:**
  - LingBot-VA architecture, steps and loss.
  - GigaWorld loss weight 1:1 vs paper 5x.
  - Motus IDM/VLA modes absent.
  - OpenWAM-Official "paper takes precedence over yaml" (#49).

  Ship exact configs per reported number.
- **Reproducibility cliffs:**
  - FastWAM needs global batch 1024 (64xH20, ~50 h); 256 fails (#65).
  - LingBot LIBERO-Long 77.8 from scratch vs 97 released (#121).
  - Motus RoboTwin <60 vs 87 (#11).
  - VPP 4.0 vs 4.37 (#19).

  Budget for seeds and report variance.
- **Storage and serving:**
  - LoRA checkpoints that save the frozen 14B backbone (DreamZero #90, ~95 GB).
  - Train/infer state-token attention mismatch (DreamZero #61).
  - Text-CFG at inference without text dropout in training (DreamZero, LeRobot LingBot port).
- **Licensing:** Stanford OpenWAM is AGPL-3.0; GE-Act and Flash-WAM are non-commercial. Copy ideas, not code.

---

# 2. OpenWAM-Official (detailed notes)

## OpenWAM (OpenWAM-Official/OpenWAM, arXiv 2609.07398)

- URL: https://github.com/OpenWAM-Official/OpenWAM (cloned at HEAD a00c4ba, 2026-11-02). Project page openwam-official.github.io; HF org `OpenWAM`.
- License: Apache-2.0 (vendored Wan code keeps its LICENSE/NOTICE under `openwam/model/video_backbone/wan/license/`; tri-system code is ported from thu-ml/Motus, Apache-2.0, header in `tri_system/joint_self_attn.py`).
- Released: full training code (Hydra + torchrun + Accelerate/DeepSpeed), deploy server, eval clients for RoboTwin2.0 (50 tasks), LIBERO, LIBERO-plus, RoboCasa365, RoboCasa-GR1, VLABench, EBench(GenManip), RoboDojo (via XPolicyLab). Pretrained OpenWAM-alpha (518.5M frames / ~6,400 h of ego human + robot data) and OpenWAM-Study ablation checkpoints on HF; cleaned pretraining datasets (AgiBotWorld-Beta, RoboCOIN, InternData-A1, DROID, released 2026-10-25). Huge test suite (~100 test files incl. mask, train/deploy-consistency, cache, compile tests).
- Stated hardware: 8x80GB recommended for Wan2.2-5B finetune; per issue #49, SFT used 16/32/64 GPUs, all pretraining runs used 128 GPUs. `batch_size` in yaml = per-GPU (default 16).

### Backbones and wrapping
- Video backbones (Hydra group `configs/model/video_backbone/`): Wan2.2-TI2V-5B (default), Wan2.1-VACE-1.3B, Wan2.1-I2V-14B-480P, Cosmos-Predict2.5-2B (via upstream cosmos packages, submodule `third_party/cosmos-predict2.5`, needs transformer-engine), Cosmos3-Edge (vendored `cosmos3/_vendor/transformer_cosmos3.py`).
- Wan code is a trimmed vendored copy of DiffSynth-Studio (`openwam/model/video_backbone/wan/shared/...`: model loader, state-dict converters, vram management, `flow_match.py`). Wrapper `wan_backbone.py` exposes a *block-loop protocol*: `prepare() -> BlockLoopState`, `run_block(i)`, `pre_attn_at_layer(i) -> (q,k,v,post)`, `post_attn_at_layer(i, attn_out)`, `finalize()`. Every backbone (Wan, Cosmos-Predict2.5, Cosmos3) implements this, which is what makes MoT backbone-agnostic. Variant differences (TI2V first-frame fusion, I2V `y` channel + CLIP, VACE context) are in `wan/variants/{ti2v,i2v,vace}.py`.
- Optional external encoders replace the VAE latent space (`from_scratch=true` re-inits the DiT): DINOv3 ViT-B/16, V-JEPA 2.1 ViT-G, FLUX.2 VAE, S-VAE (`encoder/svae`, a "semantic VAE" trained with `scripts/svae_train`). Wan2.2 VAE default.
- VLM: Qwen3-VL-2B (tri-system only, frozen).

### Architecture variants (`openwam/model/architectures/`, registry `registry.py`, selected by `model=<framework> model.architecture.variant=...`)
| framework | variant | mechanism |
|---|---|---|
| single_system | vanilla | action (+state) tokens appended to the video sequence in the same Wan DiT; small MLP decoder on the action tail (`single_system/vanilla.py`) |
| single_system | moe | same but expert FFN for action tokens on bridge layers (`moe.py`) |
| dual_system | joint_self_attn | separate ActionDiT (dim 1024, ffn 4096, same #layers/heads/head_dim as video, i.e. 30x24x128 for Wan2.2-5B) - per-layer MoT joint attention (`mot_driver.py`) |
| dual_system | joint_cross_attn | video DiT runs to completion; ActionDiT cross-attends to bridge features of chosen layers; `detach_bridge` true/false controls gradient flow to video |
| dual_system | idm | FastWAM-IDM-style: training = 3 branches [noisy video, teacher-forced cond video, action] in one MoT forward with a block mask; inference = stage 1 video-only denoise, stage 2 action denoise against frozen video K/V cache (`idm.py`) |
| tri_system | joint_self_attn | [video + action + understanding] MoT; Understanding expert reads frozen Qwen3-VL hidden states (port of Motus) |

- MoT implementation (`dual_system/mot_driver.py`): per layer each backbone produces its own Q/K/V from its own residual stream (widths may differ; only heads x head_dim must match, enforced at construction). Q/K/V concatenated along sequence, **one `F.scaled_dot_product_attention` with a dense bool mask**, split, each stream runs its own post-attn (o-proj, cross-attn to text, FFN, adaLN). Driver has no params. Grad checkpointing wraps the pre->mixed->post triplet with shallow-copied state (careful invariant documented in `_step_impl`). Action side: 1-D RoPE (`rope_apply_1d`), own adaLN modulation (6 params/block), cross-attn to T5 text context + an appended proprio "context token".
- `bridge_layers`/`bridge_interval` lets ActionDiT be shallower than the video DiT (cross-attn variant) - but for joint_self_attn, depth must equal video depth.

### Attention visibility (`architectures/utils/mask_modes.py`) - directly relevant
- Two orthogonal knobs:
  - `attention_mask_mode` (video<->action): `mutual` | `action_sees_video` | `video_sees_action` | `isolated`. In `video_sees_action`/`isolated` action rows see **only first-frame (clean) video tokens** ("FastWAM-style"). In modes where video sees action, **first-frame rows never see action** (keeps the clean conditioning frame uncontaminated). a<->a always full.
  - `video_attention_mask_mode` (video<->video, built in `wan_backbone.build_video_to_video_mask`): `first_frame_causal` (default; frame-0 tokens see only frame 0, later frames see everything bidirectionally), `per_frame_causal` (block-causal over latent frames), `bidirectional`.
  - Read-only tail (tri-system und tokens / single-system state tokens): everyone sees the tail, the tail sees only itself.
- Mask is a dense `[S,S]` bool tensor built once per forward and reused across layers; Cosmos3 prefix-text K/V handled by `widen_mask_for_prefix_kv`.
- Kernel: with any mask, attention falls back to torch SDPA (`wan/shared/core/attention/attention.py::attention_forward`: `if attn_mask is not None: torch_sdpa`). FA2/FA3/Sage only used for unmasked pure-video blocks. So MoT training runs on SDPA mem-efficient/math kernels with materialized masks (verified). Train (masked SDPA) vs pure-video inference (FA3/Sage) kernels can differ numerically (inferred risk).
- Padding: `compute_loss` explicitly drops `action_is_pad`/`video_is_pad` from the forward ("attention itself does not consume sample-level padding", base.py ~L1140); padded frames/actions are masked out of the loss only, so padded tokens remain visible keys (verified; leakage is benign-ish but real).
- Default mask in config is `mutual` (`configs/model/dual_system.yaml`), driver default `action_sees_video`.
- **Mask ablation result (issue #32, from-scratch RoboTwin2.0-Full)**: Isolated 87.41 avg, Video-sees-Action 87.63, Action-sees-Video 92.39, Mutual 92.15. After embodied pretraining Mutual > one-way on Full and Clean2Random. Authors read this as contradicting Fast-WAM; they cite Flex-pi (flex-pi.github.io) where action-only inference from a jointly trained ckpt drops 83.0->76.4 ID, 76.1->70.8 OOD, and the gap widens at 50% data. NB: OpenWAM's "isolated" is a *training-time* mask, not Fast-WAM's train-with-video / test-without-future protocol - different ablation.

### Timesteps, noise, conditioning (`architectures/base.py::compute_loss`, ~L1044-1196)
- **Independent per-stream timesteps**: video `randint` over the discretized shifted scheduler grid (shift_video=5.0), action `randint` over its own grid (shift_action=5.0). Per-sample scalar t for the whole video (no per-frame diffusion-forcing t). `min/max_timestep_boundary` can restrict video t range.
- Flow matching: `x_t = (1-s)x0 + s*eps`, target `eps - x0`; loss weight `linear_timesteps_weights` ("BSMNTW", DiffSynth's bell-shaped weight) per timestep, for both streams (`action_backbone/scheduler.py`).
- First-frame conditioning (TI2V): after noising, `latents[:,:,0:1] = first_frame_latents` (clean), with `zero_clean_prefix_t_mod=True` and `force_per_token_t_mod=True` so frame-0 tokens get t=0 adaLN modulation; frame 0 excluded from video loss (`needs_first_frame_skip`). I2V/VACE variants carry the condition in side channels (frame 0 stays noisy and supervised). Only one clean context frame (no multi-frame history).
- No noise augmentation of the clean first frame in joint variants. IDM variant: teacher-forced cond-video branch is noised with prob `idm_video_cond_noise_prob=0.5` (Bernoulli per sample, independent t), frame 0 always clean.
- Loss weights `lambda_video=1.0`, `lambda_action=1.0`; `lambda_video=0` supported (action-only training). Ego/human data: zero actions + all-false action_mask, action tokens still present in attention (issue #53).

### Inference
- Joint denoising loop `BaseWAMArchitecture.generate` consumes a **2-D schedule: list of `(t_video, t_action)` pairs** (`deploy/denoise_schedule.py`): `sync` (lockstep, each on own shifted grid) or `async` (Latent-Forcing-style: `lead_modality` video|action reaches clean earlier via alpha-shift `variance_shift_alpha`, `linear_offset` delays the lag stream). A frozen stream skips its update. Justified because training sampled independent (t_v, t_a). This is exactly the hook needed for "denoise action first, video later / never" ablations.
- Default deploy: `denoise_steps: 10`, `dit_cache.enabled: true` (DreamZero-inspired cosine-similarity velocity cache: reuse previous velocity if cos>0.99, max 3 skips), `compile.enabled: true` (torch.compile of the MoT loop, fixed shapes, reduce-overhead for IDM/tri), `decode_video: false`, prompt-embedding LRU cache (had a KeyError-on-eviction bug, issue #36). **Caution: velocity cache and compile are ON by default - an ablation confound unless pinned.**
- CFG optional (disables dit_cache).
- Dropping future tokens: no explicit "action-only, first frame only" fast path for joint_self_attn; in `isolated` mode actions are mathematically independent of future video tokens (first_frame_causal + action sees only frame 0) but the full video sequence is still computed. Engine accepts per-request `video_num_frames` which could be set to 1 (inferred, untested). IDM stage 2 uses frozen video K/V cache (prefill once, reuse across action steps).
- Async execution: `deploy/executors/async_executor.py` (DreamZero-sense depth-1 background prefetch thread; `inference_horizon`, `inference_delay_steps`). WebSocket policy server on :8848 (`deploy/server.py`).

### Data / systems
- Training preprocessing is **on the fly**: T5 text encoding and Wan VAE encoding executed every step inside `prepare_inputs -> preprocess_input_for_train` (`wan_backbone.py` L755+); no offline latent cache, no train-time text cache (verified). Frozen T5/VAE on GPU.
- Multi-view: 3-camera L-shaped canvas tiled into one frame (`dataloader/transforms/multiview.py`; RoboTwin 384x320: head 256x320 on top, two wrist 128x160 below). Unified 80-D action space with per-dim masks across embodiments (`unify_action_map`).
- Clips: RoboTwin `num_frames=33`, `video_stride=4` (video at 1/4 rate -> 9 frames -> 3 latent frames), action horizon 32.
- Distributed: torchrun + HF Accelerate + DeepSpeed ZeRO-1/2 (`train/openwam_trainer.py`), bf16, gradient checkpointing (optional CPU offload of checkpoints), optimizer-state offload option. No FSDP, no sequence parallel.
- Per-module LR (`action_lr`, `video_lr`), AdamW (0.9,0.95), cosine.
- Resume: full state only if `save_full_states_for_resume` (off by default); `keep_last_k_ckpts: 1`.

### Pain points (issues)
- #13: RoboDojo vs RoboTwin JPEG decode had opposite channel order (BGR/RGB); trained on swapped colours; evals looked fine so nobody noticed -> re-running. Lesson: assert colour/geometry contracts with preview videos.
- #12: unvalidated `DIFFSYNTH_ATTENTION_IMPLEMENTATION` env var -> NameError at dispatch.
- #36: prompt-embed LRU cache KeyError.
- #47/#48/#49/#57: many requests for exact ablation hyperparameters & mixtures; "paper takes precedence over yaml" - configs in repo don't fully reproduce paper.
- #32: mask ablation contradicts Fast-WAM.

### Good ideas to copy
- Backbone-agnostic block-loop protocol (`pre_attn_at_layer`/`post_attn_at_layer`) so MoT/IDM/cross-attn can be composed over any DiT.
- Mask expressed as two orthogonal, enumerated knobs with a single builder, plus unit tests (`tests/test_mask_modes.py`, `test_single_system_attention_mask.py`).
- 2-D (t_v, t_a) inference schedule object; async/lead-lag schedules.
- Train<->deploy numerical-consistency tests (`tests/test_train_deploy_consistency.py`).
- Unified action space with per-dim loss masks; analytic noise path for inactive action dims at inference.

### Bad ideas / risks to avoid
- Dense materialized bool mask + SDPA fallback (no flex-attention / block-sparse); slow at long sequences.
- On-the-fly T5+VAE in the training step (wastes GPU, makes epochs non-deterministic w.r.t. VAE sampling if posterior sampled).
- Deploy-time optimizations (velocity cache, compile) on by default; dangerous for controlled ablations.
- Paper-vs-yaml drift; hyperparameters only in the paper.
- Padding tokens not masked in attention.

---

# 3. FastWAM, LingBot-VA, LeRobot port (detailed notes)

## Survey slice: FastWAM, LingBot-VA, LingBot-VA in LeRobot

Notes written 2026-11-05. Legend: **[V]** = verified in code, with file:line where useful. **[P]** = from paper, README or issue text. **[I]** = my inference, not verified.
Repos (read-only, nothing executed):
- `scratchpad/repos/FastWAM` @ `7faa711` (2026-08-20)
- `scratchpad/repos/lingbot-va` @ `7c6ffa9` (2026-07-10, shallow clone)
- `scratchpad/repos/lerobot` @ `9e5ee98` (2026-11-04)

Unless absolute, paths below are relative to each repo's root.

---

## 0. TL;DR for the representation-vs-imagination ablation

| Question | FastWAM (uncond, `fastwam.yaml`) | FastWAM-IDM / Optional-IDM | LingBot-VA (released code) |
|---|---|---|---|
| Can action tokens see future video tokens in training? | **No**. Action sees only first-frame tokens plus its own tokens. [V] `fastwam.py:398-417` | IDM: action sees **all frames of a separate "cond" video copy**. That copy is clean GT, or noised with p=0.5 at an independent t. [V] `fastwam_idm.py:27-66, 213-233` | **Yes**. Noisy action chunk c sees the clean GT video of chunk c (its "future" frames) and all earlier chunks. [V] `wan_va/modules/model.py:150-191` |
| Can video see action? | No (block is all-False). [V] | No. [V] | Video chunk c sees clean actions of chunks < c, so the world model is conditioned on past actions. It does not see the current chunk's actions. [V] |
| First-frame tokens see future? | No (`first_frame_causal`: first frame attends only to itself). [V] `wan_video_dit.py:517-521` | Same. [V] | N/A. Chunks are block-causal. |
| Can test-time drop future tokens without train/test mismatch? | **Yes, exactly.** Dropping them is mathematically identical to the training forward for the action branch, because the first frame never attends to future tokens and action never sees them. `infer_action` only prefills first-frame K/V. [V] `fastwam.py:1036-1199` | Optional-IDM: yes. It is trained with p=0.5 on first-frame-only masks (`action_idm_prob`), and `action_infer_mode=first_frame` is selectable at test time. [V] `fastwam_optional_idm.py:24-57, 101-118` | **No clean switch.** The action never trained without its same-chunk video. The only knob is `video_exec_step` (truncated or partial video denoising). History noise augmentation (p=0.5, σ up to ~0.83) makes partially denoised video in-distribution. [V] `wan_va_server.py:470-505`, `train.py:186-197` |
| Clean first frame? | Yes. Latent frame 0 is replaced with the clean VAE latent, per-token t=0 is set for frame 0, and frame 0 is excluded from the video loss. [V] `fastwam.py:536-537, 576-579`, `wan_video_dit.py:560-571` | Same. The cond branch also has clean frame 0. [V] | At inference only: the first latent frame of chunk 0 is set to the observed latent with t=0. In training, frame 0 is just another noisy frame with random per-frame t. [V] `wan_va_server.py:306-309`, `train.py:170-176` |
| Per-stream timesteps | Independent: one t per sample for video, one for action. Shifted-uniform (u~U(0,1), σ = s·u/(1+(s-1)u)) with video s=5 and action s=1. [V] `scheduler_continuous.py:31-37`, `fastwam.py:529-545` | IDM adds a third t (cond video) when noise aug fires. [V] | Independent per-stream and **per latent frame**: each frame gets its own t, shared across the batch. Shifted-uniform. Video shift 5. Action shift 1.0 (RoboTwin) or 0.05 (LIBERO). [V] `train.py:166-176`, `va_*_cfg.py` |

**Bottom line:** FastWAM's uncond model is a "representation-only" design by construction. Its future-video loss can only shape shared weights, and inference without future tokens is exact. That makes it a clean "representation" arm. Its IDM and Optional-IDM classes give the "imagination" arm in the same codebase and weights family. The Optional-IDM checkpoint is the closest thing to a paired, single-model ablation in the wild: 98.55% (IDM) vs 97.75% (first-frame) on LIBERO. LingBot-VA is an "imagination-required" AR design. Its action stream is trained as an IDM on same-chunk clean future video, so removing the video at test time is out of distribution.

---

## 1. FastWAM

### 1.1 Basics
- URL: https://github.com/yuantianyuan01/FastWAM. Paper: arXiv 2603.16666 ("Fast-WAM: Do World Action Models Need Test-time Future Imagination?").
- License: **MIT** [V] `LICENSE`. The vendored `third_party/RoboTwin` has its own license.
- Released [P/V]:
  - Full **training and eval code**.
  - Checkpoints on HF `yuanty/fastwam`: `libero_uncond_2cam224.pt`, `libero_optional_idm_2cam224.pt`, `robotwin_uncond_3cam_384.pt`, plus dataset-stats JSONs.
  - Preprocessed datasets: `yuanty/LIBERO-fastwam` (LeRobot 2.1 and 3.0) and `yuanty/robotwin2.0-fastwam`.
  - **Joint and IDM checkpoints are NOT released**. This is a recurring request: issues #40, #57, #63, #78, #82, #85. So the paper's Joint and IDM numbers can't be checked without retraining.
- Stack: torch 2.7.1 + cu128, accelerate + DeepSpeed, Hydra configs [V] `README.md`, `scripts/train_zero1.sh`.

### 1.2 Backbone loading
- **Vendored, DiffSynth-derived Wan2.2 code**: `src/fastwam/models/wan22/wan_video_dit.py`, `wan_video_vae.py`, `wan_video_text_encoder.py`. Weights load via hash-based registry matching ("follows DiffSynth hash-based loading"). [V] `helpers/loader.py:34-110`
- The registry uses `load_state_dict(strict=False)`, which can silently miss keys. [V] `loader.py:~118`
- Backbone is Wan2.2-TI2V-5B: hidden 3072, 30 layers, 24 heads × 128, ffn 14336, in/out 48 channels, patch (1,2,2). [V] `configs/model/fastwam.yaml`
- Tokenizer comes from Wan2.1-T2V-1.3B. T5 len is 128 here, versus 512 in Wan. [V]
- The Conv3d patch embedding is kept.
- `fuse_vae_embedding_in_latents=true` plus `seperated_timestep=true`. This is the TI2V-style per-token timestep with frame 0 at t=0. [V] `wan_video_dit.py:560-571, 682-693`
- The text encoder is not loaded during training (`load_text_encoder: false`); a T5 embedding cache is used instead (§1.8).

### 1.3 Variants (all share one MoT core)
- `FastWAM` (`fastwam.py`): "uncond". The paper's Fast-WAM.
- `FastWAMJoint` (`fastwam_joint.py`): action sees all (noisy) video tokens. Video and action are jointly denoised at inference.
- `FastWAMIDM` (`fastwam_idm.py`): adds a second "cond video" copy, giving three groups (noisy video, cond video, action). At inference it runs two stages: generate the video with the video expert alone, then denoise action against the prefilled K/V of the generated video at t=0.
- `FastWAMOptionalIDM` (`fastwam_optional_idm.py`): IDM, but with probability `1-action_idm_prob`=0.5 the action→cond mask is restricted to the first frame. One model, two inference modes. Defaults `video_cond_noise_prob=0.0` (clean GT cond) [V] `configs/model/fastwam_optional_idm.yaml`.
- A "w/o video co-train" variant is just `lambda_video=0` with the same graph. Per the maintainer in #16, the video DiT is still trained through the action loss. [P]
- Entry points: `src/fastwam/runtime.py` (`create_fastwam*`).

### 1.4 Action expert attachment (MoT)
- `ActionDiT` (`action_dit.py`):
  - 30 Wan `DiTBlock`s with **hidden 1024**, ffn 4096, and the **same 24 heads × 128 head_dim** as video. So attention width is 3072 inside a 1024-wide residual stream: q/k/v map 1024→3072 and o maps 3072→1024. [V] `fastwam.yaml`, `action_dit.py:44-98`
  - Has its own text cross-attention (its own `text_embedding` MLP), its own time embedding, `action_encoder = Linear(a_dim, 1024)`, and `head = Linear(1024, a_dim)`.
  - Uses 1D RoPE over the full head_dim, positions 0..T-1. [V] `action_dit.py:98-110`
  - Roughly 1B params [P].
- **MoT joint attention** (`mot.py:580-708`): at every layer, each expert computes q/k/v with its own weights, QK-RMSNorm and RoPE. Q/K/V are concatenated along the sequence, one SDPA call runs with a 2D boolean mask, and the output is split back. Each expert then applies its own o-proj, cross-attn and FFN. Layer counts and head geometry must match exactly [V] `mot.py:38-52`.
- **RoPE mismatch [V/I]:** video tokens use 3D (f,h,w)-split RoPE and action tokens use plain 1D RoPE over the full head_dim. Their relative phases are therefore not meaningful across streams; the model just learns around it.
  - The LeRobot port adds a `retracted_1d_rope` option for the Faster-WAM variant that fixes this (§3.3).
- **Action expert init:** `scripts/preprocess_action_dit_backbone.py`.
  - Takes every Wan DiT weight except `action_encoder.` and `head.`.
  - Linearly interpolates any mismatched dims (1D `F.interpolate`, align_corners) and scales by α=√(d_v/d_a) when the last dim shrinks.
  - Output file: `ActionDiT_linear_interp_Wan22_alphascale_1024hdim.pt` [V].
  - LingBot-VA's paper describes the same trick (§2.4).
- Proprio: `Linear(proprio_dim → text_dim=4096)` creates a single token appended to the text context. Both experts cross-attend to it. Only `proprio[:,0]` (current state) is used. [V] `fastwam.py:60-63, 216-240, 381-393`

### 1.5 Attention masks (exact) [V]
- Implementation: dense **boolean `[S,S]` mask passed to `F.scaled_dot_product_attention`**. There is no flex attention and no varlen (`wan_video_dit.py:13-22`; the function is misleadingly named `flash_attention`).
  - The LeRobot port has `fp32_attention=True` by default.
  - Sequences are tiny, so dense masks are fine. LIBERO 224×448 → latent 14×28 → 7×14 = 98 tokens per latent frame × 3 latent frames + 32 action tokens.
- Video→video modes (`wan_video_dit.py:489-523`):
  - `first_frame_causal` (default): frame-0 rows see frame-0 columns only, while frames ≥1 see everything, including frame 0 and each other bidirectionally.
  - `per_frame_causal` and `bidirectional` also exist.
- **Uncond** (`fastwam.py:398-417`):
  - V→V: first_frame_causal.
  - A→A: full.
  - A→V: **first frame only**.
  - V→A: none.
  - So the action branch's computation graph never touches future noisy tokens.
- **Joint** (`fastwam_joint.py:29-49`): A→all video (noisy future included). V→A still none, which confused users in issue #51. Paper "joint" means action reads the full video, not bidirectional.
- **IDM** (`fastwam_idm.py:27-66`):
  - Sequence is [noisy video | cond video | action].
  - Noisy video attends to itself (first_frame_causal) and the cond video attends to itself (first_frame_causal).
  - Action attends to itself and to the **whole cond video only**.
  - Noisy and cond video copies are mutually invisible, so the noisy branch is a plain video-generation objective.
- **Optional-IDM** (`fastwam_optional_idm.py:24-57`): per-sample `torch.where` between the full-cond mask and an A→cond-frame-0-only mask, giving a `[B,1,S,S]` mask.
- Leak check: in uncond, the first-frame tokens are clean (replaced latent, t=0) and attend only to themselves, so **no noisy-token leak into the context**. In IDM, cond-video frame 0 is also clean [V] `fastwam_idm.py:231-233`.
- Optional action-conditioned video (`action_conditioned`, off by default): actions are injected into **video cross-attention context** with a group-diagonal mask (latent frame k sees action group k). [V] `wan_video_dit.py:63-143, 577-606`. Not used in the released configs.

### 1.6 Timesteps, noise, loss [V]
- Sampler (`scheduler_continuous.py:31-37`): u~U(0,1) and σ = s·u/(1+(s−1)u), i.e. shifted uniform, **not** a true logit-normal. The maintainer confirms in #32 that the paper's "logit-normal" wording just follows Wan.
  - Video: train/infer shift 5.
  - Action: shift now **1.0** (was 5.0). README says shifts of 1–3 perform similarly. Old checkpoints need `EVALUATION.sigma_shift=5.0`.
- Per-stream t: **independent** draws for video and action (`fastwam.py:529-545`), one scalar per sample per stream. Video frame 0 is forced to t=0 via the per-token timestep.
- Loss weight (`scheduler_continuous.py:39-47`): Wan "bsmntw" Gaussian bump centred at t=500, normalised. Applied per sample to both streams.
- Total loss = `λ_v·L_video + λ_a·L_action`, with **λ_v = λ_a = 1**.
- Video loss excludes frame 0 and masks padded tail frames via `image_is_pad` folded by the VAE temporal factor of 4 (`fastwam.py:420-457`). Action loss masks `action_is_pad`.
- Target is velocity `noise − x0`.
- **IDM noise augmentation on context:** `video_cond_noise_prob=0.5`. Per sample, the cond video is noised with an independent t from the video scheduler. Frame 0 stays clean (`fastwam_idm.py:213-233`). Optional-IDM uses 0.0.
- No EMA (#15). AdamW β=(0.9, 0.95), wd 1e-2, lr 1e-4, cosine with 5% warmup, grad clip 1.0, bf16 autocast via accelerate. [V] `trainer.py:82-103`, `configs/train.yaml`, task yamls.
- Trainable: the whole MoT (video expert + action expert) plus the proprio encoder. VAE and T5 are frozen. [V] `trainer.py:303-319`

### 1.7 Data and batch construction [V]
- LeRobot 2.1 (`datasets/lerobot/`) or 3.0 (`datasets/lerobot3/`) readers with a FastWAM processor (normalization, delta-action masks, rotation transforms).
- Window: `num_frames=33` raw steps, `action_video_freq_ratio=4`. That gives **32 actions and 9 video frames, i.e. 3 latent frames (1 clean + 2 future)**. So the "future" being predicted is tiny: 2 latent frames.
- **Multi-view = pixel-space tiling into one frame** (`robot_video_dataset.py:168-202`):
  - LIBERO: two 224×224 views side-by-side → 224×448.
  - RoboTwin "robotwin" layout: head resized to 256×320 on top, two wrists at 128×160 below → 384×320.
- No image augmentation (issue #35). [P]
- Text: prompt template plus a **precomputed T5 cache** keyed by sha256 of the prompt (`scripts/precompute_text_embeds.py`; `robot_video_dataset.py:249-262`). Padding is zeroed and the mask is set to all-ones (Wan quirk; `FIXME` at `fastwam.py:210-213`). On-the-fly T5 is also supported at about 10% lower throughput [P].
- **VAE latents computed on the fly** every step under `torch.compile(backend="cudagraphs")` (`fastwam.py:242-255`). There is no offline latent cache.
- `pretrained_norm_stats`: the first run computes `dataset_stats.json` on rank 0 and broadcasts it.

### 1.8 Distributed and memory [V]
- accelerate + **DeepSpeed ZeRO-1** (ZeRO-2 script also present), no offload. Multi-node via env vars with TCPStore run-id sync (`scripts/train_zero1.sh`).
- **Gradient checkpointing is not supported in the MoT path**: it raises if enabled (`mot.py:28-62`). It is feasible only because sequences are about 330 tokens.
- Optional `compile_training_denoise` uses `torch.compile(fullgraph)` per joint layer (about 10% faster on H20) [P/V].
- Batch: 16 per GPU.
  - LIBERO: 8 GPUs (global 128), 10 epochs.
  - RoboTwin: **64 H20 GPUs, global 1024, about 50 h** for ~30k steps (#22, #65).
  - Real world uses the same recipe as RoboTwin (#77).

### 1.9 Inference [V]
- `infer_action` (uncond):
  - Encode only frame 0, then prefill the video expert **once** at t=0 to cache per-layer K/V for frame-0 tokens (`mot.py:474-526`).
  - Run N action denoising steps that attend to cached video K/V plus their own K/V (`mot.py:528-578`). Action-only ODE Euler.
  - **Future video tokens are never instantiated.**
  - With `compile_action_infer`, prefill and the denoise step are compiled `mode="reduce-overhead"` (CUDA graphs) (`fastwam.py:1144-1162`).
- Latency [P]:
  - 190 ms on RTX 5090D at 384×320, 10 steps (paper).
  - Updated README numbers, end-to-end with T5 and VAE: H20 470→210 ms, 4090 190→110 ms.
  - IDM: 810 ms [paper].
- `infer_joint` jointly denoises video and action with the same number of steps. It also runs `infer_action` with the same seed and warns if the actions differ by more than 1e-2. This works as a built-in consistency test that uncond actions don't depend on future tokens; a nice idea (`fastwam.py:796-958`).
- **IDM inference:**
  - Stage 1: N video steps with the video expert alone.
  - Stage 2: prefill the generated video at t=0 as cond, then N action steps.
  - The same `num_inference_steps` drives both.
- **Pitfall [V]:** `sigma_shift` override applies to **both** video and action schedules (`fastwam_idm.py:488-493, 567-572`; `fastwam.py:927-938`). The README's Optional-IDM command passes `EVALUATION.sigma_shift=1.0`, so in IDM mode the video is sampled with shift 1.0 despite being trained with 5.0. A framework should keep per-stream inference shifts.
- Default 10 denoising steps (`eval_num_inference_steps`), CFG 1.0. LIBERO SR barely changes with NFE: 95.75% at 1 step vs 96.95% at 10 (#73). RoboTwin at NFE=1 drops to about 74% (#73). [P]
- Replanning:
  - LIBERO: `replan_steps=10` of the 32-action chunk, action ensembler available but off.
  - RoboTwin: `replan_steps=24`, plus `skip_get_obs_within_replan` (skips rendering) [V] `configs/sim_*.yaml`.
  - No async, no KV reuse across replans, single-frame observation (no history).

### 1.10 Eval harness [V/P]
- LIBERO: `experiments/libero/run_libero_manager.py`, with a multi-GPU persistent worker pool, dynamic task scheduling, bad-GPU quarantine and resumable results. Needs mujoco==3.3.2 (#25: low LIBERO-Spatial with other mujoco versions).
- RoboTwin: vendored `third_party/RoboTwin` plus a policy symlink, evaluated with **unseen** instructions. LingBot-VA uses **seen** (README note). Sensitive to sapien version (#23 needs `sapien==3.0.0b1`). cuRobo fails on H800 (#54).
- Results [P]:

  | Variant | LIBERO avg | RoboTwin clean/rand |
  |---|---|---|
  | Fast-WAM | 97.6 | 91.88 / 91.78 |
  | Joint | 98.5 | 90.8 / 90.3 |
  | IDM | 98.0 | 91.2 / 91.3 |
  | w/o co-train | 93.5 | 82.8 / 84.8 |
  | Optional-IDM (released ckpt), IDM mode | 98.55 | – |
  | Optional-IDM (released ckpt), first-frame mode | 97.75 | – |

  - Real-world towel folding: no co-train drops to 10% success.
  - No embodied pretraining is used.

### 1.11 Pain points (issues)
- **Reproducibility of RoboTwin from scratch** (#65): global batch 256 for 117k steps gives far lower SR than the paper (global 1024 for ~30k steps). The maintainer suggests grad accumulation to reach 1024. Several people could not reproduce. Eval of the released checkpoint does reproduce (#23: 91.74 vs 91.88).
- Missing Joint/IDM/no-co-train checkpoints (#39, #40, #57, #63, #78, #82, #85).
- OOD: a user reports FastWAM underperforms imagination-at-inference models on LIBERO-plus (#42, via EasyWAM). This is the motivating observation for the imagination arm. [P, third-party]
- The video and action futures are inconsistent by design, since the streams don't interact (#62). Even GigaWorld-style one-way V→A attention didn't fix it (user report).
- Latency reproduction (#14, #26, #56): numbers are hardware-specific (5090D) and exclude preprocessing.
- Inference memory: about 23 GB of bf16 weights including T5. Fails on 24 GB without T5 offload (#74).
- Multi-node launch confusion (#58). No training curves were published until asked (#31, #65).

### 1.12 Copy / avoid
- **Copy:**
  - The mask-as-the-whole-ablation design. A single `_build_mot_attention_mask` override switches uncond, joint and IDM with identical weights and data.
  - The first-frame-causal mask, which makes test-time future removal exact.
  - The `infer_joint` vs `infer_action` same-seed consistency assertion.
  - Prefill-once video K/V plus a cached action loop with CUDA graphs.
  - The Optional-IDM per-sample mask mixing, which yields a single model with both modes.
  - The α-scaled interpolation init for a narrow action expert.
  - Per-stream schedulers.
  - Stats JSON stored alongside the checkpoint.
- **Avoid:**
  - Dense `[S,S]` boolean SDPA masks, which won't scale to long or AR sequences.
  - Making gradient checkpointing impossible.
  - A shared `sigma_shift` override across streams.
  - Un-aligned RoPE between streams.
  - `strict=False` loads.
  - Only 2 future latent frames. That is a very weak test of "imagination"; our ablation should vary the future horizon.
  - Reliance on global batch 1024 with no documented scaling rule.

---

## 2. LingBot-VA (Robbyant/lingbot-va)

### 2.1 Basics
- URL: https://github.com/Robbyant/lingbot-va. Paper: arXiv 2601.21998 ("Causal World Modeling for Robot Control"). The repo also ships `LingBot_VA2_paper.pdf` (LingBot-VA 2.0, arXiv 2607.08639; code not released, #114).
- License: **Apache-2.0** [V] `LICENSE.txt`.
- Released [P/V]:
  - Inference server and **post-training code** (`wan_va/train.py`).
  - Checkpoints on HF/ModelScope: `robbyant/lingbot-va-base` (pretrained), `-posttrain-robotwin`, `-posttrain-libero-long`.
  - Datasets: RoboTwin clean+aug LeRobot set, LIBERO-Long LeRobot set.
  - **No pretraining code or config** (#43, #101). **No latent-extraction script** (#31, #34, #37, #38, #47; README just says "use Wan VAE").
- **The released model is the "shared backbone" version, NOT the paper's MoT** [V/P]:
  - One `WanTransformer3DModel` whose 30 blocks (same q/k/v/FFN weights) process both video and action tokens. Hidden is 3072 for actions too.
  - Separate only: `action_embedder` (Linear 30→3072), `action_proj_out`, and a deep-copied `condition_embedder_action` (time embedding) [V] `wan_va/modules/model.py:565-620`.
  - The paper describes a dual-stream MoT with a 768-wide action stream (~350M), α-scaled interpolated init, and MLP action encoders. The README says "separated version, stay tuned". Users flagged this in #48, #92, #94, #105.
- Stack: torch 2.9, diffusers 0.36, transformers 4.55.2, flash-attn. Post-training needs `lerobot==0.3.3`, which conflicts with torch 2.9 (#117).

### 2.2 Backbone loading
- Uses **diffusers** throughout:
  - `WanTransformer3DModel(ModelMixin, ConfigMixin)` is a custom fork of diffusers' Wan transformer: Conv3d patch embedding replaced by `patch_embedding_mlp` Linear, plus action heads.
  - VAE is `AutoencoderKLWan`; text encoder is `UMT5EncoderModel` (`wan_va/modules/utils.py`).
- `attn_mode` lives in the checkpoint's `transformer/config.json`, so you must **hand-edit the json** to switch between flex (train) and torch/flashattn (infer) (README warning). This is bad UX. The train script overrides it anyway (`train.py:84-89`).
- Streaming causal VAE encoder wrapper with a `feat_cache` for chunk-by-chunk encoding of observed frames (`modules/utils.py:WanVAEStreamingWrapper`).

### 2.3 Sequence layout and masks (training) [V] `model.py:97-191, 680-790`
- Packing: the whole batch is flattened into one sequence (B=1, `seq_ids` per sample), padded to a multiple of 128, and run with **FlexAttention** using `create_block_mask` compiled. Cross-attention has its own block mask restricting text to the same sample, with 512 text tokens.
- Training sequence = `[noisy video | clean video | noisy action | clean action]`, i.e. teacher forcing with a clean copy of every stream.
- `frame_id`: video chunk c gets `2c`, action chunk c gets `2c+1`, where chunk = latent_frame // `chunk_size`. So the order interleaves V_c then A_c.
- Mask = OR of three terms, then AND with same-sample and AND with a window `|Δframe_id| ≤ window_size`:
  - clean→clean: `frame_id_kv ≤ frame_id_q` (block-causal, bidirectional within block).
  - noisy→clean: `frame_id_kv < frame_id_q` (strictly earlier blocks).
  - noisy→noisy: same block only.
- Consequences:
  - Noisy **video** chunk c sees clean video < c, clean actions < c, and itself. It does not see the current or future actions.
  - Noisy **action** chunk c sees **clean video ≤ c (including the current chunk's future frames)**, clean actions < c, and itself. So the action stream is trained as an **inverse-dynamics model on GT future video** of the chunk. It is never trained without it, since the window is always ≥ 4 ≥ 2.
  - Noisy video and noisy action of the same chunk can't see each other (different frame_ids, noise2noise needs the same id).
  - No leak of a token's own clean copy (exclude-self).
- `chunk_size ~ randint(1,4)` and `window_size ~ randint(4,64)` are resampled every step (`train.py:229-234`), so a single model covers many chunk sizes and context lengths. Inference fixes `frame_chunk_size` (RoboTwin 2, LIBERO 4) and `attn_window` (72 / 30, in frame_id units = 2 per chunk).
- RoPE: 3D (f,h,w) with `get_mesh_id` (`wan_va/utils/utils.py:40-61`).
  - Action tokens get **fractional temporal positions** (f + k/(N+1) for the k-th action in a frame) and h=w=−1.
  - So actions sit in the same 3D RoPE space as video, between latent frames. This is **a nice idea to copy**; contrast FastWAM's unaligned 1D RoPE.

### 2.4 Timesteps and noise [V] `train.py:166-235`, `utils/scheduler.py`
- `sample_timestep_id(batch_size=F)` draws **one t per latent frame**, shared across the batch (B=1 anyway). Draws are separate for video and action, so streams are independent and per-frame. This is Diffusion-Forcing-like.
- Shifted-uniform via `FlowMatchScheduler(shift=…)`, with a discrete 1000-step table plus argmin lookup.
  - Video shift 5.0.
  - Action shift 1.0 (RoboTwin) / **0.05** (LIBERO, which concentrates near low noise; README warns this was changed).
- Loss weights: per-frame bsmntw weights. Loss = `latent_loss + action_loss` (equal weights, per-frame mean, action channel mask) [V] `train.py:244-276`.
- The paper's FDM loss (L_fdm) is **not implemented** (#86) [V: only two losses in `train.py`].
- **History/context noise augmentation:** with p=0.5 (a single coin for the whole batch), the *clean video copy* is noised with per-frame t whose id is in [500,1000). With shift 5, σ runs from about 0.83 down to 0. The corresponding `cond_timesteps` are fed to the time embedding so the model knows the context noise level. Actions never get this augmentation (`noisy_cond_prob=0.0`). Paper: p=0.5, s_aug~U[0.5,1] [P].
- **First frame:** training doesn't force frame 0 clean. At inference chunk 0, frame 0 is set to the observed latent with t=0 (`wan_va_server.py:302-309`).
  - Actions for latent frame 0 are zero-padded **before** normalization, so the targets are a non-zero constant in normalized space (`lerobot_latent_dataset.py:256-285`). At inference chunk 0, frame-0 actions are set to 0 in *normalized* space with t=0 (`wan_va_server.py:536-560`).
  - This is a minor train/infer inconsistency [V: code; impact I]. The client skips frame-0 actions (`start_idx=1`).
- Text CFG dropout: 10% swap to an `empty_emb` (`lerobot_latent_dataset.py:246-248`).

### 2.5 Data [V]
- Requires **offline VAE latent precompute** per episode segment (`latents/chunk-xxx/<cam>/episode_{i}_{start}_{end}.pth`), containing the latent plus **T5 text embedding**, frame_ids and fps.
  - The extraction script is not released, which is a top pain point.
  - Video is about 256×256 at 5–15 fps.
- **Each training sample = a whole episode segment** (all latent frames), so batch_size must be 1. `batch_size=2` crashes on variable lengths (#46, #63). The maintainers' answer is to pad plus mask, which you'd need to implement yourself. Use grad accumulation for global batch: 64 recommended, 32–64 suggested.
- **Multi-view = separate VAE encodes, then tiled in latent space**:
  - `robotwin_tshape`: two half-resolution wrist latents side-by-side on top, full-resolution head latent below.
  - Otherwise: width concat.
  - (`lerobot_latent_dataset.py:225-254`; `wan_va_server.py:331-375`)
- Actions: a fixed **30-d multi-embodiment layout** (L/R EEF 7+7, L/R joints 7+7, L/R gripper), masked by `used_action_channel_ids`, q01/q99 normalised to [-1,1] and clipped at ±1.5.
  - RoboTwin EEF poses are **relative to the segment's first pose** (`get_relative_pose`), and the client recomposes with the initial pose (#64).
  - Action rate: `action_per_frame` actions per latent frame (RoboTwin 16, LIBERO 4).

### 2.6 Distributed and memory [V]
- **FSDP2 (`fully_shard`)** per attn1, attn2, FFN and block, plus the whole model. MixedPrecisionPolicy is bf16 params with fp32 reduce. Master weights are loaded as fp32. (`distributed/fsdp.py`)
- **Activation checkpointing on every block** (`apply_ac`).
- `expandable_segments`, periodic `empty_cache` + `gc`.
- AdamW fused, lr 1e-5, β (0.9, 0.95), wd 0.1, 10 warmup steps then constant, clip 2.0.
  - RoboTwin: 50k steps.
  - LIBERO: 5k steps with GA 10 (`configs/va_*_train_cfg.py`).
- Cost: not stated officially.
  - A user reproduced RoboTwin with 8 GPUs, GA 8 (global 64), 50k steps → 91.2% on demo_clean (comment on issue #27).
  - Paper pretraining: 1.4T tokens over about 16k hours of robot data [P]. No GPU-hours given (#83).

### 2.7 Inference and serving [V] `wan_va/wan_va_server.py`
- Websocket policy server (`utils/Simple_Remote_Infer/deploy/websocket_policy_server.py`). Multi-GPU is FSDP-sharded with rank-0 broadcast (`utils/sever_utils.py`). Optional CPU offload of VAE and T5 (about 24 GB VRAM). VAE offload makes latency unusable (#99).
- Per chunk:
  1. **Video loop:** `num_inference_steps` (RoboTwin 25, LIBERO 20) plus a final t=0 pass. CFG 5 (batch 2: cond + empty prompt). The last pass at t=0 writes the predicted video chunk's K/V into the cache, flagged `is_pred`.
  2. **Action loop:** `action_num_inference_steps`=50 plus a final t=0 pass that writes action K/V. Action attends to the cache (history plus the *predicted* current-chunk video).
  3. The client executes the **whole chunk open-loop**, collects keyframes, then calls `compute_kv_cache`. That call drops all `is_pred` K/V and writes the **real observed latents** (streaming VAE) plus the **executed actions** (the predicted actions, passed as `state`) as persistent cache.
- So imagination is grounded by real observations every chunk. This is the "closed-loop" story. There's an open question (#100) on whether to feed predicted or actual actions; the code feeds predicted.
- KV cache: a custom slot allocator per layer (`model.py:333-424`) with an `attn_window//2` chunk capacity, evicting the oldest by id. At inference there's no mask: the full cache is visible, consistent with block-causal.
- **Paper vs code mismatches [V/P]:**
  - Paper: video **3** steps + action **10**, partial video denoising s≈0.5–0.6, async execution plus FDM grounding.
  - Code: 25/50 steps (26/51 with the t=0 pass) and **no async/FDM**. The `imagine` flag sent by the client is never read (#86, #92).
  - `video_exec_step` (default −1 = full) is the only partial-denoising knob. It truncates the video schedule, and the last truncated step writes **noisy** K/V with its t into the cache. That is consistent with the history noise augmentation in training.
- Can inference drop future video? Not supported. Setting `video_exec_step` small (e.g. 1) gives almost-pure-noise video context for the action, which is out of distribution unless σ ≤ ~0.83 [I]. **For our ablation, LingBot-style models would need training-time dropout of same-chunk video for the action stream** (a FastWAM Optional-IDM-style mask mix) to make "no imagination" a valid test condition.
- Latency: not reported in code. First-chunk cold start is very slow (#93, ~1000 s, probably compile and allocation [I]).

### 2.8 Eval harness [V/P]
- RoboTwin: client `evaluation/robotwin/eval_polict_client_openpi.py`. RoboTwin pinned at commit `2eeec322`, sapien 3.0.0b1, uses **seen** instructions (line 308). Multi-GPU runs 50 tasks padded to 56, in 7 groups.
- LIBERO: `evaluation/libero/client.py` (LIBERO-Long only checkpoint).
- Results [P]: RoboTwin 92.9 (easy) / 91.6 (hard); LIBERO 98.5 avg; six real-world tasks beat π0.5.

### 2.9 Pain points (issues)
- **Reproduction gaps:**
  - LIBERO-Long from scratch with the provided recipe: 77.8% vs 97% for the released weights (#121).
  - RoboTwin clean-only training plateaus around 80% (#96).
  - Released-checkpoint eval varies with transformers and sapien versions (#53, #70, #104, #112).
  - LIBERO-Plus: 19.4% (#115), i.e. poor OOD on that benchmark for the official checkpoint. Relevant counter-evidence to "imagination ⇒ OOD robustness".
- Code/paper mismatch: MoT vs shared backbone, step counts, FDM/async missing (#48, #86, #92, #94, #105).
- Data tooling missing: VAE latent extraction, q01/q99 stats (#31, #33, #47, #60). Channel mismatch in the LIBERO post-train (#81).
- Batch>1 unsupported (#46, #63). `construct_lerobot_multi_processor` hangs (#32). Flex attention compile errors on some setups (#82, #87) and AMD memory problems (#56). `frame_chunk_size=2` VAE temporal-conv failure (#97).
- Torch 2.9 vs lerobot 0.3.3 dependency conflict (#117).

### 2.10 Copy / avoid
- **Copy:**
  - **Clean-copy teacher forcing with a flex block mask** (noisy↔clean groups) for AR chunked WAM training.
  - Randomized `chunk_size`/`window_size` per step.
  - **Noise augmentation of history plus feeding the context timestep** (enables partial denoising).
  - Per-frame independent timesteps.
  - Fractional-time 3D RoPE for action tokens.
  - KV cache with `is_pred` flags so imagined K/V can be swapped for real observations.
  - Sample packing with `seq_ids` instead of padding.
  - A fixed multi-embodiment action layout with channel masks.
  - Latent tiling of separately-encoded views.
  - FSDP2 per-submodule sharding plus block-level activation checkpointing.
- **Avoid:**
  - Configuration via hand-edited checkpoint json.
  - A whole-episode-per-sample loader (B=1 only, unbalanced compute).
  - Offline latent caches without a released extractor.
  - A global (not per-sample) noise-aug coin.
  - Raw-zero-pad-then-normalize first-frame actions.
  - Shipping code that differs from the paper's architecture.
  - Hiding the important inference knobs (step counts, partial denoise) behind defaults that differ from the paper.

---

## 3. LingBot-VA (and FastWAM) in LeRobot

### 3.1 Location and docs
- `src/lerobot/policies/lingbot_va/`:
  - `configuration_lingbot_va.py` (183 lines)
  - `modeling_lingbot_va.py` (936)
  - `processor_lingbot_va.py`
  - `utils.py` (1135; vendored transformer/scheduler/flex code)
  - `README.md`, a symlink to `docs/source/lingbot_va.mdx`
- The hosted docs at https://huggingface.co/docs/lerobot/lingbot_va match the local mdx, except for the PEFT CLI. The hosted page uses `--policy.use_peft=true`; the local main uses `--peft.method_type=LORA --peft.target_modules=...`. [V/P]
- Hub checkpoints (converted): `lerobot/lingbot_va_libero_long`, `lerobot/lingbot_va_robotwin`, `lerobot/lingbot_va_base`. Only the 5B transformer is in `model.safetensors`. VAE, UMT5 and tokenizer are lazily pulled from `wan_pretrained_path` (default `robbyant/lingbot-va-base`). UMT5 runs on CPU by default.

### 3.2 Behaviour vs upstream [V]
- Same shared-backbone architecture. The docs call it "dual-stream MoT", but it's a shared-block design.
- Same flex mask construction (`utils.py:368-470`).
- Same training noise logic, including `noisy_cond_prob=0.5` for video, 0 for action, and random `chunk_size` 1–4 / `window_size` 4–64 (`modeling_lingbot_va.py:214-330`).
- Differences from upstream:
  - **Training samples are short windows** (`frame_chunk_size` latent frames, `observation_delta_indices` at keyframe stride) instead of whole episodes. Batch>1 works because the shapes are fixed.
  - **VAE and UMT5 encoding happen on the fly** in `forward` (`_build_training_streams`, `_encode_training_latents`), so there's no offline latent cache.
  - **No text-CFG dropout** in the LeRobot training path. I found no `cfg_prob`/`empty_emb` in `modeling_lingbot_va.py` [V by grep], yet inference still uses guidance_scale 5 [I: fine-tuning may slowly erode the unconditional branch].
  - No first-frame action padding quirk; actions come straight from the dataset window [V/I].
  - Optimizer preset differs from upstream: wd 1e-4 vs 0.1, clip 1.0 vs 2.0, warmup 1000 vs 10. LoRA via PEFT is recommended because the full 5B doesn't fit 24–32 GB, and the user must supply target modules.
  - Inference: `select_action` runs the same chunked AR loop with KV cache and observed-keyframe feedback. Only `--eval.batch_size=1` is supported. Opt-in `save_predicted_video` / `return_predicted_video` decode the imagined frames.
- Defaults are LIBERO-specific: 128×128, `frame_chunk_size` 4, `action_per_frame` 4, 20/50 steps, shift 5/0.05, window 30.

### 3.3 Bonus: LeRobot `fastwam` policy (relevant to our ablation)
- `src/lerobot/policies/fastwam/` with `docs/source/fastwam.mdx`. Checkpoint `lerobot/fastwam_libero_uncond_2cam224` gives 96.4% avg on LIBERO in LeRobot eval [P].
- The config adds **Faster-WAM (arXiv 2608.02365) options** (`configuration_fastwam.py:180-253`):
  - `action_expert_layers` (e.g. a 1-layer, 28.6M-param action expert)
  - `lite_kv_fusion` (per-head softmax mixture over K/V from *all* video layers)
  - `retracted_1d_rope` (re-encodes video keys onto the action's 1D time axis)
  - `world_model_only_conditioning` (the action expert has no text cross-attention)
  - `freeze_video_expert`
- Also `use_gradient_checkpointing` and `fp32_attention`. The default action shift here is still 5.0, versus 1.0 upstream now [V].
- Faster-WAM is probably covered in another slice. Flagged here because it's already wired into LeRobot.

---

## 4. Cross-cutting takeaways for our framework
1. **Make the attention mask the ablation axis**, as FastWAM does: uncond, joint, IDM and optional-IDM differ only in the mask, with the same data and weights.
   - Represent masks as *group-level rules* (stream × clean/noisy × chunk index) compiled to FlexAttention block masks (LingBot style). FastWAM's dense SDPA masks won't scale.
2. **Representation arm must be exact:** context (first-frame/history) tokens must not attend to future noisy tokens. Otherwise "drop future at test time" changes the context K/V.
   - FastWAM's `first_frame_causal` and LingBot's noisy→clean-only-earlier rules both satisfy this.
   - Add a unit test like FastWAM's `infer_joint` vs `infer_action` seed check.
3. **Imagination arm needs a train-time story for degraded futures:**
   - Noise-augment the conditioning video and pass its timestep: LingBot p=0.5 with σ≤0.83; FastWAM-IDM p=0.5 with the full range.
   - Mix in first-frame-only masks (Optional-IDM p=0.5) so a single model supports both modes. That allows "corrupt or remove future tokens at test time" as a within-model intervention.
4. **Per-stream everything:** samplers, shifts (action shift ≪ video shift in both repos), inference steps and schedule overrides. FastWAM's shared `sigma_shift` override is a footgun.
5. **Future horizon matters:** FastWAM predicts only 2 future latent frames (8 raw frames ≈ 32 actions). LingBot predicts 1–4 latent-frame chunks autoregressively. Our study should sweep the horizon.
6. **Positional alignment between streams:** LingBot's fractional-time 3D RoPE for actions is principled; FastWAM's independent 1D RoPE isn't.
7. **Reproducibility hazards in both repos:** global batch dependence (FastWAM 1024), sim library versions (sapien, mujoco, transformers), seen vs unseen RoboTwin instructions, and missing extraction/stats tooling. Ship stats with checkpoints and pin eval environments in containers.

---

# 4. DreamZero, Cosmos Policy, GigaWorld-Policy (detailed notes)

## WAM survey slice: DreamZero, Cosmos Policy, GigaWorld-Policy (+ Isaac-GR00T check)

Surveyed 2026-11-05. All three repos were shallow-cloned and read only. Nothing was installed, imported, or run.

Legend: **[V]** = verified in code (file:line); **[P]** = stated in the paper (not checked in code); **[GH]** = from GitHub issues; **[I]** = my inference.

Clone root: `/private/tmp/claude-501/-Volumes-disk1-project-wam-future/6efca87a-bd8f-4230-8472-f70f1f50810e/scratchpad/repos/`

| Repo | URL | Commit | License |
|---|---|---|---|
| DreamZero | https://github.com/dreamzero0/dreamzero | ab790c1 (2026-04-19) | Apache-2.0 |
| Cosmos Policy | https://github.com/NVlabs/cosmos-policy | 18a2acc (2026-01-22) | Apache-2.0 |
| GigaWorld-Policy | https://github.com/open-gigaai/giga-world-policy | f3d5a88 (2026-07-21) | No LICENSE file in the repo. The HF card says Apache-2.0; the arXiv paper is CC BY-NC-SA. |

**Isaac-GR00T check.** I grepped the local clone (7b304f9, 2026-11-04) for `dreamzero|world model|CausalWan|wan_video|video diffusion`. It has **no DreamZero or world-model code**. It holds GR00T N1.7 with a Cosmos-Reason2-2B VLM backbone. The only hit is a FAQ mention of DreamGen. DreamZero ships its own trimmed fork of the older GR00T codebase under `dreamzero/groot/vla/...`, which is the N1.5 action-head base class plus the data stack.

---

## 0. TL;DR for the representation-vs-imagination ablation

| | DreamZero | Cosmos Policy | GigaWorld-Policy (0 / 0.5) |
|---|---|---|---|
| Can action tokens see future video tokens? | **Yes.** They see the *noisy current-chunk* video block, bidirectionally. Past chunks are clean. | **Yes.** Full bidirectional attention over all latent frames. | **No.** Action sees only state, current frame, and action. Future video sees everything, including action. |
| Can video see action? | Yes (same chunk) | Yes | Yes (an action-conditioned world-model role) |
| Per-stream timesteps | Coupled by default: one t per chunk, shared by video and action. A decoupled mode exists: video ~ Beta biased to high noise, action ~ U. | Single sigma for all generated frames. Conditioning frames get sigma≈0. | v0: coupled. v0.5: **independent** U(0,1), with shift 2 for video and 5 for action. |
| Skip future at test time? | Not natively. A knob keeps video noisy (`video_inference_final_noise`). Flash (paper) does 1-step with mostly-noisy video. | No. Future frames are always jointly denoised. | **Yes, and exact by construction.** Action-only decoding is the default. |
| Evidence on "does future help" | Paper: 1-step Flash 74% vs 1-step standard 52% vs 4-step 83% (table bussing). Video quality is said to correlate with success (no number given). | Without auxiliary future/value losses: LIBERO 97.0 vs 98.5. From scratch (no video pretrain): 94.6. | **No video loss (Δ=0): 0.60 vs 0.83 SR.** Causal mask (action blind to future) 0.83 vs full self-attention 0.81. |

---

## 1. DreamZero (NVIDIA GEAR, arXiv 2602.15922)

### 1.1 What is released
- **[V]** Full training code: Hydra + HF Trainer + DeepSpeed, under `groot/vla/experiment/experiment.py`. Scripts are in `scripts/train/*.sh`: DROID full-FT / LoRA (Wan2.1-14B), Wan2.2-5B LoRA, AgiBot, and YAM.
- **[V]** Inference: a WebSocket server (`socket_test_optimized_AR.py`, `eval_utils/policy_server.py`) and a test client.
- **[V]** A TensorRT engine builder (`scripts/inference/build_trt_engine.{py,sh}`, `groot/control/tensorrt_utils.py`). NVFP4 TRT is GB200-only.
- Checkpoints:
  - DreamZero-DROID (14B) at HF `GEAR-Dreams/DreamZero-DROID`.
  - DreamZero-AgiBot (~45 GB) for post-training.
- Data: the preprocessed DROID LeRobot dataset (~131 GB) at `GEAR-Dreams/DreamZero-DROID-Data`.
- **Not released:**
  - AgiBot pretraining data ([GH] #67).
  - DreamZero-Flash training and checkpoints. Maintainers say "no plans to support Flash in codebase" ([GH] #31, #33). The decoupled-noise knobs do exist in code; see 1.6.
  - The YAM play data ([GH] #54).

### 1.2 Backbone and wrapping
- **[V]** Wan2.1-I2V-14B-480P is the default. Wan2.2-TI2V-5B is also supported (`docs/WAN22_BACKBONE.md`).
- **[V]** Wan is re-implemented in a DiffSynth-style local module, not loaded through diffusers or official Wan:
  - `groot/vla/model/dreamzero/modules/wan_video_dit_action_casual_chunk.py::CausalWanModel` subclasses diffusers `ModelMixin` and `ConfigMixin` only for config plumbing.
  - Weights load from Wan safetensors with `strict=False` (`action_head/wan_flow_matching_action_tf.py:260-311`).
- **[V]** Other modules are local re-implementations:
  - T5 (umt5-xxl), the CLIP image encoder (open-clip xlm-roberta ViT-H), and the VAE (`WanVideoVAE` 16-ch, `WanVideoVAE38` 48-ch).
  - All are frozen (`set_trainable_parameters`, around line 340).
- **[V]** 14B i2v channel-concatenates the first-frame latent and mask `y` (in_dim=36). 5B uses latent only, with the first frame conditioned via CLIP cross-attn context (`concat_first_frame_latent=False`).
- **[V]** The CLIP image encoder for 5B is borrowed from Wan2.1, since Wan2.2-5B has none.

### 1.3 Architecture: single stream, action-as-tokens ("action register")
- **[V]** There is no separate action expert. All tokens pass through the same Wan DiT blocks, with one shared set of weights (not MoT). New parameters are small:
  - `state_encoder`: CategorySpecificMLP.
  - `action_encoder`: MultiEmbodimentActionEncoder, i.e. W1(a), concat sinusoidal(t), then W2, swish, W3. It projects straight to DiT width (5120 / 3072).
  - `action_decoder`: MLP from DiT width to action_dim.
  - Location: `wan_video_dit_action_casual_chunk.py:1361-1377`.
  - `max_num_embodiments` is hard-overridden to 1 (line 1359).
- **[V]** Sequence (training, teacher forcing) is `[clean video tokens (all frames) | noisy video tokens (all frames) | action tokens (num_blocks×num_action_per_block) | state tokens (num_blocks×num_state_per_block)]` (`_forward_train`, around 2097-2104; attention split around 818-905).
- **[V]** RoPE:
  - Video uses 3D RoPE, and clean and noisy copies get identical RoPE.
  - Action and state use separate 1D RoPE tables (`freqs_action` with 10240 positions, `freqs_state`) (line 1407).
- **[V]** Per-token adaLN timestep embedding. Video t is per frame and expanded to tokens; action t and state t are appended (`_forward_train`, around 2076-2085).
  - Clean context tokens get t=0 (`aug_t` defaults to zeros, around 2106-2108).
  - **There is no noise augmentation of history.** `aug_t` is never passed from the action head [V].
- **[V]** Defaults for DROID 14B (`scripts/train/droid_training_full_finetune.sh`):
  - Video: 33 raw frames → 9 latent frames = 1 first frame + 4 blocks × `num_frame_per_block=2`.
  - Action: `num_action_per_block=24`, one state per block, `max_chunk_size=4`, which gives `local_attn_size=4*2+1=9` latent frames.
  - Resolution: 176×320 per view, tiled 2×2 into 352×640 (`frame_seqlen=880`).
  - Paper: AgiBot H=48 at 30 Hz; DROID H=24 at 15 Hz. Each chunk is about 1.6 s and K=2 latent frames [P].

### 1.4 Attention visibility (who sees whom)

Implemented as **loops of dense flash-attention calls over concatenated K/V slices**, not as a mask.
- `flex_attention` is imported and `_prepare_blockwise_causal_attn_mask` (flex BlockMask) exists, but the teacher-forcing path uses explicit Python loops: `_process_clean_image_only` (555), `_process_noisy_image_blocks` (661), `_process_noisy_action_blocks` (727), `_process_state_blocks` (626).
- The attention backend is FA3 on Hopper, FA2 otherwise, TransformerEngine cuDNN on GB200, with an SDPA fallback (`modules/wan2_1_attention.py`).

Training (teacher forcing) [V]:
- **Clean first frame** sees only itself.
- **Clean block i** sees the first frame plus clean blocks 0..i, as block-causal with a local window.
- **Noisy first frame** sees only itself. It is still included in the dynamics loss [V, around 780]. That is a quirk: for 14B it is trivially given by the y-concat; for 5B it is predicted from text and CLIP only.
- **Noisy video block i** sees `clean[0 : 1+i*K]` (first frame plus *previous* clean blocks), plus noisy block i, action block i, and state block i.
- **Noisy action block i** sees the same thing: clean history, **noisy video block i (the future frames of its own chunk)**, action i, and state i.
- **State block** sees only itself. With one state token per block this is a no-op attention (output = V).
- **Mismatch [GH #61, #55, V]:** at inference, state tokens are bundled into the action register and attend to the full context. Training and inference therefore differ for state.

Visibility summary:
- Action sees future video? **Yes.** It sees the current chunk's noisy frames, at the same timestep in coupled mode.
- Video sees action? **Yes** (same chunk).
- Noisy leakage into context? No. History is always the clean copy, and the noisy copies of earlier blocks are not visible to later blocks.
- [GH #74] claims the code disagrees with the paper figure, which shows a per-chunk condition frame. In code there is only a single first-frame condition plus clean previous blocks.

Inference (KV cache) [V, attention forward around 1016-1093]:
- The new block's video tokens plus the action register attend **unmasked** (plain `self.attn`) to `[cached K/V of all prior clean frames | new block | action register]`.
- The KV cache stores **video tokens only** (actions are not cached).
- Cache truncation is `new_k[:, -max_attention_size:]`. In practice the action head **hard-resets** the context (`current_start_frame=0`) when `current_start_frame >= local_attn_size` (`action_head/...py:1042`), when the language changes, or on a 1-frame input.
- Why a reset and not a sliding window: re-encoding CLIP would be needed ([GH #47]).
- `sink_size` is a parameter but is not used.

### 1.5 Timestep sampling and loss [V, `action_head/wan_flow_matching_action_tf.py:600-800`]
- Scheduler: `FlowMatchScheduler(shift=5, sigma_min=0, extra_one_step=True)` with 1000 training timesteps.
- **STANDARD (default config):**
  - `timestep_id ~ randint(0,1000)` is drawn per latent frame, then tied within each block of K frames (diffusion-forcing style: each chunk gets its own t).
  - The action t is **copied from its video block's t** (COUPLED).
- **`use_high_noise_emphasis`:** Beta(3,1) for both streams together (coupled).
- **`decouple_video_action_noise`:**
  - Video timestep index from Beta(3,1), mapped as `(1-ratio)*1000`. Since index 0 is the highest noise, video is biased toward **high noise**.
  - Action: independent `randint` (uniform).
  - Paper Flash uses Beta(7,1) [P]. The code default is 3.0 and is flagged off in released configs.
- Loss: `MSE(video_pred, target).mean(c,h,w) * scheduler.training_weight(t)` plus `MSE(action) * action_mask * has_real_action * training_weight(t_action)`, summed with weight 1:1.
- `has_real_action=False` disables the action loss for video-only samples, which allows co-training on human or no-action video [V].
- Text dropout: `language_dropout_prob=0.0` (`configs/model/dreamzero/transform/dreamzero_cotrain.yaml:30`). Inference still uses CFG=5 with Wan's default negative prompt; see 1.7. **[I]** The unconditional branch therefore relies on Wan pretraining, with no robot-specific uncond training.

### 1.6 Inference schedule and real-time tricks

`lazy_joint_video_action`, lines 975-1300 [V]:
1. On a new episode, encode the first frame (CLIP plus y), then prefill the KV cache with the clean first-frame latent at t=0.
2. On each later call, VAE-encode the **real** observed frames for the just-executed chunk and prefill them into the KV cache at t=0. **Predicted video is discarded and replaced by real observations** [V, P].
3. Denoise the new block of noise video and noise action jointly. Settings:
   - `num_inference_steps=16` (hardcoded), FlowUniPC multistep, `sigma_shift=5`.
   - Video and action use **separate scheduler objects on the same timestep grid**.
   - **CFG=5 applies to video only.** The action uses the *conditional* prediction (`flow_pred_cond_action`, around 1222).
4. **CFG parallelism:**
   - Device mesh `("ip",)` of size 2: rank 0 runs cond, rank 1 runs uncond.
   - Predictions are exchanged with `dist.batch_isend_irecv` (`_exchange_predictions`).
   - This is why the minimum is 2 GPUs. Paper: −47% per-step latency [P].
5. **DiT caching (velocity reuse):**
   - Static mask `dit_step_mask` runs 8 of 16 steps by default; `NUM_DIT_STEPS` ∈ {5,6,7,8}.
   - Or dynamic: `DYNAMIC_CACHE_SCHEDULE=true` skips 4 or 2 subsequent steps when the cosine similarity of the last two **action** velocities is above 0.95 or 0.93 (`should_run_model`, around 935-963).
   - Skipped steps reuse the last velocity for both video and action. Paper: 16 → about 4 DiT steps [P].
6. **Decoupled inference:**
   - `decouple_inference_noise` rescales the video sigmas so video ends at `video_inference_final_noise=0.8` while the action fully denoises (around 1185-1192). **This is the in-code hook for "don't fully imagine the future."**
   - It is off by default.
7. Compile: `torch.compile(mode="reduce-overhead", fullgraph=True)` on the T5, CLIP-visual, and VAE encoders (`post_initialize`). The DiT blocks are **not** compiled (shape variation). The TRT engine replaces the DiT for non-cache-update steps.
8. Paper optimization stack, cumulatively 38× on GB200 from 5.7 s to ~150 ms, about 7 Hz on 2×GB200 [P]:
   - async execution, CFG-parallel, DiT caching, Flash 1-step (~350 → 150 ms);
   - torch.compile + CUDA graphs (8.9× H100 / 10.9× GB200);
   - kernel and scheduler work (cuDNN attention, scheduler moved to GPU);
   - NVFP4 with QKV and softmax kept in FP8;
   - action smoothing (2× upsample, Savitzky-Golay, downsample).
   - README: ~0.6 s on GB200 and ~3 s on H100 with the released code.

### 1.7 Data, multi-view, batches
- **[V]** Multi-view is **tiled into one frame**, with the prompt describing the layout (`transform/dreamzero_cotrain.py:110-150, 318-380`).
  - DROID: wrist view stretched 2× wide on the top row; left and right exterior views on the bottom row.
  - AgiBot / others: 2×2 grid [head, right; left, black].
  - The view-dropout code for exterior views is commented out.
- **[V]** VAE latents are computed **on the fly** in `forward` (no caching). T5 text is also encoded on the fly (`encode_prompt`).
- **[V]** Dataset: `ShardedLeRobot...DROID`, with `dataset_shard_sampling_rate=0.1` and a decord backend.
  - Relative joint-position actions.
  - `max_state_dim=64`; actions are padded to `max_action_dim`.
  - Actions are asserted to lie in [-1, 1].
- Batch: per-device bs=1, DeepSpeed ZeRO-2 (with offload for 14B full FT).
  - Paper: 100K steps, global batch 128, for both AgiBot and DROID; 50K steps per post-train task [P]. GPU count and hours are not reported.
  - LoRA is reported to be worse than full FT [P]. The released Wan2.2 script uses LoRA ([GH #79]).

### 1.8 Distributed and memory
- **[V]** Training: DeepSpeed ZeRO-2 or ZeRO-2-offload (ZeRO-3 config shipped), bf16 + tf32, gradient checkpointing per block.
  - No sequence or context parallelism.
- Inference: only CFG parallelism (2 GPUs). No sequence parallelism.
- Memory: 14B full FT needs ZeRO-2 offload. Wan2.2-5B full FT OOMs on a 96 GB H20 ([GH #79]).

### 1.9 Eval harness
- **[V]** `eval_utils/run_sim_eval.py`: the DROID sim (`arhanjain/sim-evals`, Isaac) against a hosted API or a local server.
- RoboArena / MolmoSpaces integration through the WebSocket server.
- PolaRiS and Genie Sim 3.0 are "coming soon"; a user reports odd PolaRiS video ([GH #66]).
- No LIBERO, RoboTwin, or RoboCasa support ([GH #39, #60, #68]).
- Paper results [P]:
  - AgiBot seen 62.2% vs best VLA 27.4%; unseen 39.5% vs 16.3%.
  - DROID unseen: 49% progress and 22.5% success.
  - 14B 50% vs 5B 21% on PnP Easy.
  - AR vs bidirectional: same success, but AR is smoother and 3-4× faster.

### 1.10 Pain points (issues)
- **Train/infer mismatches.** State-token attention differs ([GH #61, #55]). The causal-mask semantics are questioned against the paper ([GH #74]). Batch size > 1 broke the action loss (fixed, [GH #25, #43]).
- **Data loader:** the sharded loader seeds the within-shard shuffle identically on every rank and worker, so global batches contain duplicate samples ([GH #91]). This silently shrinks the effective batch.
- **Checkpoints:** LoRA checkpoints are ~95 GB because DeepSpeed saves the frozen backbone; `exclude_frozen_parameters` is never passed since the model is not a PeftModel ([GH #90]). `load_lora` composes onto raw Wan instead of the AgiBot base ([GH #82]).
- **Losses are uninformative:** video loss oscillates around 0.05 while action loss reaches about 0.01 ([GH #57]). Real-robot failures were mainly infrastructure: timing, control loop, latency ([GH #57]).
- **Release gaps:** Flash is unsupported ([GH #31, #33]). Longer video generation is not supported (33 frames are hard-wired, [GH #21]).
- **Dependencies and crashes:** a stray PyPI dep `gear` ([GH #95]). The training forward crashes under no_grad ([GH #85]). A trailing incomplete batch crashes ([GH #80]).
- **Asked but unanswered: [GH #72]** asks whether the action branch under 1-step Flash is "guessing blindly." It requests an ablation that masks the current-chunk video branch. Unanswered, and exactly our question.

### 1.11 Copy / avoid
- **Copy:**
  - Teacher forcing with a clean-copy plus noisy-copy sequence, which gives every chunk its own t in one forward.
  - Real-observation KV replacement at inference.
  - The `has_real_action` mask for action-free video.
  - Separate video and action schedulers on the same grid, plus the `video_inference_final_noise` knob, a cheap test-time "partial imagination" dial.
  - Velocity-similarity DiT caching.
  - CFG on video only, with action read from the conditional branch.
  - CFG-parallel over 2 GPUs.
- **Avoid:**
  - Python-loop attention per block, which is O(blocks) kernel launches. Use flex attention or varlen instead.
  - The state-token mismatch.
  - Hard KV reset at the window limit.
  - The first noisy frame included in the loss.
  - Hardcoded `num_inference_steps=16` and step masks set by env vars.
  - Uncond CFG without text dropout.
  - Duplicated sharded shuffles.
  - On-the-fly T5 + VAE for a 14B model (wasted compute; cache offline).

---

## 2. Cosmos Policy (NVIDIA + Stanford, arXiv 2601.16163, ICLR 2026)

### 2.1 Released
- **[V]** Full train and eval code in a vendored imaginaire / cosmos-predict2 framework (`cosmos_policy/_src/{imaginaire,predict2,reason1}`).
  - Train entry: `cosmos_policy/scripts/train.py`. Configs: `cosmos_policy/config/experiment/cosmos_policy_experiment_configs.py`.
- Checkpoints and data are in the HF collection `nvidia/cosmos-policy`: LIBERO, RoboCasa, and ALOHA checkpoints, plus training data with demos and rollouts.
- Docker / uv setup.
- Eval harnesses:
  - LIBERO (`experiments/robot/libero/run_libero_eval.py`)
  - RoboCasa (`.../robocasa/run_robocasa_eval.py`)
  - ALOHA real (`.../aloha/deploy.py`, `run_aloha_eval.py`)
  - Planning (best-of-N) code.
- Inference VRAM per README: 6-9 GB.
- Training compute (README and paper):
  - LIBERO: 64 H100 × 48 h (bs 1920, 40K steps).
  - RoboCasa: 32 H100 × 48 h (bs 800, 45K steps).
  - ALOHA: 8 H100 × 48 h (bs 200, 50K steps).

### 2.2 Backbone and wrapping
- **[V]** Cosmos-Predict2-2B-Video2World, 480p / 16 fps (`checkpoint.load_path=hf://nvidia/Cosmos-Predict2-2B-Video2World/model-480p-16fps.pt`, config line ~150).
  - Network: `MiniTrainDIT` (`_src/predict2/networks/minimal_v4_dit.py`), with **full self-attention** (`attn_mask_type="no_mask"`, line 475).
  - Tokenizer: Wan2.1 VAE (`policy_wan2pt1_tokenizer`).
  - EDM preconditioning with `HybridEDMSDE`.
  - Uses the imaginaire trainer, FSDP (`policy_fsdp`), and the DCP checkpointer.
- **Reproducibility red flag [V + GH #7]:**
  - `DistributedCheckpointer.keys_to_resume_during_load` only loads `load_path` if it does **not** end in `.pt` (`_src/predict2/checkpointer/dcp.py:493`).
  - The released configs point to `...model-480p-16fps.pt`, so the pretrained video weights are **skipped**, and the run effectively trains from scratch.
  - Users confirmed this explained low reproduction: RoboCasa 42% vs 67% ([GH #7]).
  - I verified the code path but did not trace every Hydra default to 100%; the base experiment overrides `ckpt_type` to `dcp`. Paper "from scratch" LIBERO is 94.6 vs 98.5 [P]. **Anyone building on this repo must fix the pretrained load.**

### 2.3 Architecture: latent frame injection (no new parameters)
- **[V]** Every modality is one *latent frame* in a T'-frame latent video. Images are duplicated 4× (`num_duplicates_per_image=4`) so that the Wan VAE's 4× temporal compression maps one image to one latent frame.
- A blank first frame absorbs the causal VAE's single-frame first latent.
- LIBERO layout, `state_t=9` (config line 116):
  - `[blank, proprio, wrist, primary | action, future proprio, future wrist, future primary, value]`
- RoboCasa and ALOHA use 11 frames: two third-person images or two wrists.
- **[V]** Actions, proprio, and value are written directly into the latent tensor (`replace_latent_with_action_chunk`, `replace_latent_with_proprio` in `models/policy_text2world_model.py:45-175`):
  - The vector is flattened, tiled to fill C'×H'×W' (16×28×28 at 224 px), and **overwrites** the latent frame. Value fills the whole volume.
  - Decoding averages the copies.
  - No action encoder, decoder, or width projection; the DiT's patch embed sees it as "image latent."
- **[V]** Multi-view: **each view is a separate latent frame**, not tiled. Resolution is 224×224 per view.

### 2.4 Conditioning, masks, timesteps
- **[V]** Conditioning strategy is `frame_replace` (`models/policy_video2world_model.py:395-450`):
  - `condition_video_input_mask` selects which latent frames are clean conditioning. GT is substituted for x_t and c_noise is set to `sigma_conditional` (0.0 in configs).
  - `denoise_replace_gt_frames=True` replaces x0_pred on conditioning frames with GT, so there is no loss on them.
- **Per-sample roles via the conditioning mask:** the same network acts as policy, world model, or value function (`get_data_and_condition`, lines 100-340).
  - **Policy (demo):** conditions on blank + current state frames (`min/max_num_conditional_frames=4` for LIBERO). Action, future state, and value are all noised and predicted.
  - **World model (rollout):** the action frame is also clean conditioning; future state is the target.
  - **Value (rollout):** everything except the value frame is conditioning. Optional V(s′) masks current state and action; Q(s,a) masks future state.
  - The batch split is 50% policy / 25% WM / 25% value via the dataloader (`demonstration_sampling_prob=0.5`) ([GH #9]). For ALOHA planning fine-tunes it is 10/90.
- **Attention:** full bidirectional. **Action can see the noisy future images and value, and vice versa.** There is no block mask at all.
- **Timesteps [V]:**
  - One sigma per sample, shared by all generated frames (`draw_training_sigma_and_epsilon`, `_src/predict2/models/text2world_model.py:452-464`).
  - Conditioning frames effectively get sigma=0. There are **no independent video and action timesteps**.
  - `HybridEDMSDE` (`modules/hybrid_edm_sde.py`) samples 70% log-normal (P_mean=1.386, P_std=1.2) and 30% U[1, 85], with sigma_max=200 and sigma_min=0.01 in training.
  - Inference uses **sigma_max=80, sigma_min=4** (`__inference_only` configs). Sampling stops at sigma 4 and takes x0.
  - Author anecdote: this change took LIBERO-Long from 58% to 87% ([GH #2]).
- Loss [V]:
  - EDM-weighted x0 MSE over all non-conditioning frames: `(x0 - x0_pred)^2 * weights_per_sigma` (`policy_text2world_model.py:552`).
  - Optional loss masks (`mask_loss_for_action_future_state_prediction`) are used only for the paper's "w/o auxiliary losses" ablation ([GH #9]).
  - `action_loss_multiplier` defaults to 1.
- No history beyond the current frame.
- No noise augmentation of conditioning frames. Image augmentation and JPEG compression augmentation are on.

### 2.5 Inference
- **[V]** `experiments/robot/cosmos_utils.py::get_action` (around 851-1236):
  - The direct policy generates **actions, future images, and value jointly in one pass** (`generate_future_state_and_value_in_parallel=True`).
  - 5 denoising steps for LIBERO and RoboCasa; 10 for ALOHA [P].
  - Solver: EDM "2ab" multistep with `sample_clean`.
  - Guidance is 0 (no CFG; text dropout is 0).
- Planning mode is autoregressive:
  - actions (10 steps), then future state conditioned on clean action (5 steps), then value (5 steps);
  - ensembles of 3 WM × 5 V predictions per proposal; best-of-N over N GPUs;
  - about 5 s per chunk [P].
- **Can it skip future video?** Not supported. The future frames are part of the fixed latent sequence and are jointly denoised with full attention. **[I]** Dropping them would change T' and the RoPE layout, out of distribution for the model.
- Latency: reported as 1413 ms on A100 in the GWP paper's comparison table [P, third-party].

### 2.6 Data and engineering
- **[V]** T5 embeddings are **precomputed** into a pkl (`datasets/save_*_t5_text_embeddings.py`, `t5_embeddings.pkl`).
- **[I]** VAE encoding is online (`resize_online=True`; I did not trace further).
- **[V]** FSDP, `context_parallel_size=1`, per-GPU batch 25-30 at 224 px (~9-11 latent frames × 196 tokens ≈ 2K tokens).
- LR 1e-4, warmup 1K, then decay.
- **[V]** The dataset (`datasets/libero_dataset.py`) samples from demos plus rollouts (success and failure). Value return uses γ=0.99.

### 2.7 Pain points (issues)
- **Pretrained weights silently not loaded** ([GH #7]); see 2.2. Biggest issue.
- **Demo-only training is "very poor"** without rollouts or value ([GH #17, #9]): LIBERO 94.8 / 88 / 78 / 66 reported by a user. **[I]** This suggests the auxiliary WM and value data matter, though confounded by the missing pretrained load.
- **Jittery actions on real robots** ([GH #20]).
- **No diversity for best-of-N** across seeds ([GH #12]).
- Infrastructure:
  - Large RAM ([GH #25]).
  - The gated base tokenizer is needed even for the anonymous checkpoint ([GH #26]).
  - `.distcp` vs `.pt` checkpoint confusion ([GH #16]).
  - Slow validation ([GH #23]).
  - `max_iter=1e6` default ([GH #14]).
  - No LoRA support ([GH #6]).

### 2.8 Copy / avoid
- **Copy:**
  - **Per-sample role switching via a conditioning mask.** It gives a policy, an action-conditioned WM, and a value function in one network. It is a perfect probe for our study: condition on the *GT* future frame vs noisy future vs no future, with the same weights.
  - Hybrid high-sigma training noise with early-stop sigma_min at inference.
  - Precomputed T5.
  - Separate latent frames per view, which keeps the view structure.
- **Avoid:**
  - Tiling actions into VAE-latent volumes. It wastes ~6K latent elements on a 112-dim chunk and inherits image patch embed and RoPE. There are no width or embodiment heads.
  - Single shared sigma, with no per-stream timestep.
  - Full attention, which makes test-time future removal impossible.
  - Imaginaire framework weight; the DCP `.pt` load bug.

---

## 3. GigaWorld-Policy 0 / 0.5 (GigaAI; arXiv 2603.17240 and 2607.13960)

### 3.1 Released
- **[V]** Post-training (fine-tune) code for both variants:
  - `configs/giga_world_policy_0_agilex_finetune.py` uses the single-stream `CasualWATrainer`.
  - `configs/giga_world_policy_0_5_agilex_finetune.py` uses the MoT `CasualWATrainerMoT`.
- A pretrain trainer (`trainer/wa_casual_trainer_pretrain.py`).
- Open-loop server and client inference (`scripts/inference_openloop{,_gwp0}.py`).
- Preprocessing: norm stats and T5 embeddings.
- Checkpoint: HF `open-gigaai/Giga-World-Policy-0.5` (~6B parameters, fp32 shards, transformer only). The GWP-0 checkpoint was not found.
- C++ / ggml runtime: separate repo `GigaAI-research/wam.cpp` (not cloned).
- **No sim eval harness.** It is open-loop dataset replay only.
  - Paper GWP-0 reports RoboTwin 2.0 (0.87 / 0.85 clean / random; Motus 0.89 / 0.87) and real AgileX [P].
  - GWP-0.5 reports real PiPER tasks only [P].
- Pretraining data and recipe are not released.
  - v0 paper: about 10K h of data, 6000 GPU-hours, global batch 256, AdamW [P].
  - v0.5: about 2K h of robot data plus GigaWorld-1 visual init; compute not stated [P].

### 3.2 Backbone and wrapping
- **[V]** Wan2.2-TI2V-5B via **diffusers**:
  - `AutoencoderKLWan`, `FlowMatchEulerDiscreteScheduler`.
  - Transformer re-implemented on diffusers `WanAttention` / `WanTransformerBlock` (`world_action_model/models/transformer_wa_casual.py`, `transformer_wa_casual_mot.py`).
- Official-Wan code is vendored in `third_party/wan`, including Ulysses sequence parallelism and FSDP utilities. I did not see it used by the trainers.
- Training stack: in-house `giga_train` (accelerate + DeepSpeed ZeRO-2), CAME8Bit optimizer, EMA, bf16, no gradient checkpointing; 8 GPUs × bs 16.

### 3.3 Architecture
- **GWP-0 (single stream, shared weights)** [V `transformer_wa_casual.py`]:
  - Sequence `[state | ref (current frame) tokens | action tokens | future video tokens]`.
  - Action and state go through `EmbodimentSpecificActionEncoder` MLPs to DiT width (3072) (`models/action_projectors.py`), with 1D RoPE for state and action and 3D for video.
- **GWP-0.5 (MoT, "dual-system" with 2 experts)** [V `transformer_wa_casual_mot.py`]:
  - Each layer `WanMoTTransformerBlock` = `ActionExpertBlock` (width 1024, FFN 4096) + `visual_expert` (Wan block, 3072 / 14336).
  - There is **one global self-attention** over the concatenated `[action stream (state, action) | visual stream (ref, future)]`.
  - Action-expert Q/K/V project 1024 → 24 heads × 128 = 3072 attention space; outputs project back to 1024. This is the width projection.
  - Separate per-expert adaLN timestep embedders (`action_condition_embedder` vs `condition_embedder`).
  - Separate text cross-attention per expert, and separate norms, FFNs, and out heads.
  - Action expert init: sliced or interpolated from Wan weights (`load_from_wan_pretrained_state_dict`, around line 650).
- Video horizon [V config]:
  - 48 action steps; image offsets `[0, 12, 24, 36, 48]`.
  - 5 frames → Wan2.2 VAE (4× temporal) → **1 ref latent + 1 future latent frame**.
  - Paper describes K=4 future frames at Δ=12 [P]. In the latent this is a single 4-frame latent [I].
- Multi-view: [V] T-shape tiling (high camera on top, left and right wrists on the bottom) at dst 320×384 (`transforms/wa_transforms_lerobot_pretrain.py:235-265`, `scripts/inference_openloop.py:679`).

### 3.4 Attention mask (the key design)
- [V] `build_mot_attention_mask` (`transformer_wa_casual_mot.py:99-140`); same semantics in GWP-0 (`transformer_wa_casual.py:1335-1341`).
  - **state and ref rows → {state, ref}** only.
  - **action rows → {state, ref, action}**. They are **blocked from future video**.
  - **future-video rows → everything** (state, ref, action, future).
- Video therefore sees action, making it an action-conditioned world model in the same pass. Action never sees future video, so **action-only decoding at test time is exactly equal** to joint decoding. There is no train/test mismatch.
- The only route by which video prediction can help action is **training-time gradient** through shared and attended K/V: future rows attend to action, state, and ref keys and values, and the video loss backprops into them. That is a pure "representation" mechanism; "imagination" is impossible by construction.
- Implementation: a dense additive float mask of shape (B, H, L, L) passed to diffusers `dispatch_attention_fn` with an SDPA-style `attn_mask`. **[I]** This likely disables flash kernels and costs O(L²) memory. Fine at their sequence lengths: (1+1) latent frames × (320/16 × 384/16)/4·... ≈ a few hundred tokens.
- Paper ablation (v0, Table 6) [P]: causal (action blind to future) SR 0.83, PSNR 28.41 vs **full self-attention SR 0.81**, PSNR 27.87. Letting action see future tokens did not help.

### 3.5 Timesteps and loss
- [V] **GWP-0** (`wa_casual_trainer.py:54-120`): a single sigma ~ shifted U (shift 5) shared by video and action (coupled). Ref and state t=0.
- [V] **GWP-0.5** (`wa_casual_trainer_mot.py:66-140`): **independent** `visual_sigma` (shift 2.0) and `action_sigma` (shift 5.0), each U(0,1) then shifted. Per-token timestep vector is [state=0, ref=0, action=t_a, future=t_v].
- First frame: clean ref latent via `expand_timesteps` (Wan2.2-TI2V style), t=0. Visual loss is masked on frame 0.
- Loss: plain velocity MSE (`noise - x0`), with visual and action summed **1:1** by `giga_train.parse_losses` (trainer.py:918-930).
  - The v0 paper says λ_action=5, λ_video=1 [P], but the released code uses equal weights [V].
  - The pretrain trainer supports per-dim and per-time action masks (`masked_mse`).
- No history (single ref frame) and no noise augmentation.
- [P v0.5] Pretraining mixes AC-WM (video conditioned on clean actions) with WAM. Ratio unspecified; claims faster convergence.

### 3.6 Inference
- [V] `scripts/inference_openloop.py`:
  - `num_inference_steps=10`, guidance 0 (no CFG), FlowMatchEuler shift 5.
  - **Action-only** path (`action_only=True`).
- [V] **Prefix KV cache:** state and ref K/V per layer are computed once per control step and reused across all denoising steps (`_get_or_build_action_only_prefix_cache`, around 1270-1343). This is valid because state and ref rows never attend to action.
- [V] `torch.compile(mode="reduce-overhead")` on the cached action blocks (CUDA graphs), enabled by default. Server and client over sockets (`giga_models.sockets`).
- [P] Latency:
  - GWP-0.5: 189 ms on A100 / 110 ms on RTX 4090; with C++ runtime 140 / 85 ms.
  - GWP-0: 360 ms on A100. FastWAM: 229 ms on A100. Cosmos-Policy: 1413 ms. Motus: 3231 ms.
- Optional video generation still exists (`_forward_inference`) but cannot change actions.

### 3.7 Paper evidence relevant to us
- v0 Table 5, future-frame interval, real-robot SR [P]:
  - Δ=0 (**no video**) 0.60 (the text says 0.65)
  - Δ=4: 0.76; Δ=8: 0.78; **Δ=12: 0.83**; Δ=24: 0.80; Δ=48: 0.76
  - Large gain from *training-time* future supervision with zero test-time imagination.
- v0 Table 7, initialization:
  - scratch 0.45; video-pretrain only 0.57; embodied pretrain only 0.73; both 0.83.
- v0 Table 6: causal 0.83 vs full self-attention 0.81 (see 3.4).
- v0.5: MoT gives latency gains. There is **no** MoT-vs-shared quality ablation and no video-loss ablation.

### 3.8 Pain points
- Few issues overall (9).
- [GH #9] shape mismatch [8,32] vs [8,16] in the state encoder. **[I]** `in_action_channels=16` vs `model_action_dim=32` in the config.
- [GH #7] asks whether Table 5 is a training-time interval and whether action-only equals joint inference. The answer is yes by mask, per my reading.
- [GH #5] contrasts this with FastWAM: there, video cannot see action and action sees only the first frame.
- [GH #4, #8] compute details and execution window are unanswered.
- **[V]** Code smells:
  - `world_action_model/__init__.py` lazily imports `from . import transformers` but the package is `transforms`. Broken if accessed that way.
  - The config key is misspelled `nrom_path`.
  - No LICENSE file in the repo.

### 3.9 Copy / avoid
- **Copy:**
  - The **3-way mask** (state/ref ↔ state/ref; action → state/ref/action; future → all). This is the cleanest "representation-only" arm for our ablation.
  - Independent per-stream timesteps with different shifts.
  - MoT action expert with narrow width and Q/K/V projection into the shared attention dim.
  - Prefix KV cache for denoising steps, plus compile with CUDA graphs on action blocks.
  - Precomputed T5 embeddings.
  - Sparse future keyframes (Δ=12) that are cheap: 1 latent frame.
- **Avoid:**
  - A dense (B,H,L,L) float mask; use flex or block-sparse.
  - Code/paper loss-weight mismatch.
  - Open-loop-only evaluation.
  - No released pretraining recipe.

---

## 4. Cross-repo notes for the framework design

1. **There are three distinct visibility regimes in the wild:**
   - DreamZero and Cosmos Policy: action ↔ noisy future, bidirectional. This allows "imagination at test time," but the action is entangled with video denoising.
   - GWP: action blind to future, future sees action. Representation-only, and test-time future removal is exactly free.
   - FastWAM, from issue #5: action sees only the first frame, and video does not see action.

   A framework should express all three as mask configs over the same token layout `[text-xattn | state | context frames | action | future frames]`, with flex-attention block masks.

2. **Per-stream timesteps are needed for the ablation.**
   - Only GWP-0.5 has independent t by default. DreamZero has it behind `decouple_video_action_noise`, with video biased to high noise.
   - Cosmos Policy has none.
   - The DreamZero Flash result (paper) is the best existing evidence that action can be decoded with *mostly-noisy* future video: 74% vs 83% at full steps and 52% for 1-step coupled. Training with high-noise-biased video is what makes this possible.

3. **Test-time future corruption knobs already exist:**
   - DreamZero `video_inference_final_noise` (end the video at σ=0.8).
   - GWP `action_only=True`.
   - Cosmos Policy's conditioning mask could inject GT future frames as clean conditioning, giving an oracle-imagination upper bound with the same weights.

   Our harness should support: {no future tokens, pure-noise future, partially denoised future (σ_end ∈ [0,1]), GT future (oracle), and shuffled/other-episode future (corruption)}.

4. **Context handling:**
   - All three use clean context (t=0). None uses history noise augmentation.
   - DreamZero replaces predicted video with real observations in the KV cache. That design should be the default for closed-loop evaluation.

5. **Caching:**
   - T5 is precomputed in Cosmos Policy and GWP, and computed on the fly in DreamZero.
   - VAE is on the fly in all three. **[I]** Offline latent caching is a clear win for our controlled study (fixed resolution, fixed frame offsets).

6. **Reproducibility traps found:**
   - Cosmos Policy `.pt` pretrained-load skip.
   - DreamZero duplicate-sample sharded loader and 95 GB LoRA checkpoints.
   - GWP loss-weight mismatch with the paper.
   - DreamZero state-token train/infer mismatch.

---

# 5. Motus, GE-Act, UVA, UWM, VPP (detailed notes)

## Survey part: Motus, Genie Envisioner (GE-Act), UVA, UWM, VPP

Survey date: 2026-11-05. All repos were shallow-cloned to
`/private/tmp/claude-501/-Volumes-disk1-project-wam-future/6efca87a-bd8f-4230-8472-f70f1f50810e/scratchpad/repos/<name>`
and read only (nothing installed, imported, or run).
Labels: **[V]** = verified in code (file:line given). **[I]** = inferred, or taken from README/issues/paper without a code check.

Commit HEADs read:
- Motus `88f6fe3` (2026-10-10)
- Genie-Envisioner `d41358f` (2026-09-10)
- unified_video_action `fe3dec8` (2026-08-20)
- unified-world-model `b7d4067` (2025-10-08)
- video-prediction-policy `75cf37a` (2025-05-17)

---

## TL;DR for the representation-vs-imagination ablation

| Repo | Video→action coupling | Does action see future video tokens? | Does video see action? | Per-stream t | What the action path sees about the future at inference |
|---|---|---|---|---|---|
| Motus | MoT joint self-attn inside every Wan2.2-5B block (plus a VLM "und" expert) | Yes. Full bidirectional attention with no mask, so action attends to *noisy* future video at the same denoise step | Yes | Independent t_video and t_action during training. At inference both use the same t, Euler, 10 steps | Video is jointly denoised with action. The code has no skip-video mode |
| GE-Act (v1 code) | Separate 160M-class action DiT. Each of its 28 blocks cross-attends to the hidden states of the matching LTX block (layer-wise bridge) | Yes, but with `noisy_video: true` those tokens are **pure noise at t=1** during both training and inference. Only the 4 clean memory frames carry information | No (one-way) | Training: action t from logit-normal/uniform. Video t is pinned to sigma=1 (noisy_video) | **1 video forward at t=1. Its 28-layer hidden states are cached and reused for all 5 action steps.** No video is ever denoised, so this is essentially the Fast-WAM regime |
| UVA | One MAR (MAE-style) bidirectional transformer. Video, history and action are **channel-concatenated per spatial token**, then separate small diffusion heads for video and action | In `full_dynamic_model` mode, the action head reads z computed from partially *unmasked GT future* latents (mask ratio 0.7–1.0). In `policy_model` mode the future input is all fake tokens | Shared trunk | Per-token DDPM t inside each MLP head (independent). Training also samples one of 5 task modes uniformly per batch | `policy_model`: one trunk forward, then the action MLP diffusion head runs (100 DDPM steps). No video generated (decoupled decoding) |
| UWM | Single DiT over [action tokens, future-obs latent patches, registers]. Current obs goes in as global AdaLN cond | Yes, full attention | Yes | **Independent uniform t_a, t_o** (DDIM, 100 train steps). A dual-timestep embedding feeds a global AdaLN | Marginal policy: future obs is held at t=T (pure noise) for all 10 action steps. Also offers IDM (clean obs, t=0), forward dynamics, and joint sampling |
| VPP | SVD UNet frozen. Features from a **single forward at the highest noise level** go through a Perceiver ("Video-Former") into an MDT-style diffusion transformer | Action sees only one-step "predictive" UNet up-block features (16 frames) | No | Video unused at train time (frozen). Action uses EDM log-logistic sigma | 1 truncated UNet forward (stops at up-block idx 1), then 10 DDIM action steps |

Main takeaways:
1. **GE-Act and VPP already run the "representation only" arm.** Neither ever denoises future video at test time. GE-Act even *trains* the action expert against pure-noise future tokens. Both report strong CALVIN/LIBERO results (GE-Act CALVIN 4.26, LIBERO 96.5%; VPP CALVIN 4.33). This is evidence that a pretrained video backbone helps mostly through learned features, consistent with Fast-WAM.
2. **UWM is the cleanest template for per-stream timesteps.** Independent t_a and t_o, with inference modes chosen just by pinning one stream's t: t_o=T gives policy, t_o=0 with clean obs gives IDM, t_a=0 gives forward dynamics, and equal t gives joint. With one model you can compare "future noised away" (representation) against "future denoised, then IDM" (imagination). UWM's conditioning is global AdaLN, though, not per-token, and it uses no pretrained video model.
3. **Motus is the closest architectural match (Wan2.2-5B MoT)** but has no attention mask at all and no inference mode other than joint. It samples independent t per stream in training (UniDiffuser-style), yet the released inference ties them together. The README claims VLA/IDM/WM modes, but they are not in the code (issues #22 and #44).
4. **Leakage hazards to avoid:** UVA's joint mode lets the action head use partially-revealed GT future. Motus lets action attend to noisy future video at every step, and also to padded VLM tokens (no mask, issue #37). Motus also gives the clean first frame the same (noisy) timestep embedding as the rest of the clip.

---

## 1. Motus (thu-ml/Motus)

- **URL:** https://github.com/thu-ml/Motus. Paper arXiv 2512.13030. HF org `motus-robotics`.
- **License:** Apache-2.0 [V `LICENSE`].
- **Released:**
  - Stage-3 fine-tune training code (`train/train.py`), plus stage-2 latent-action pretraining through the same trainer with `configs/latent_action.yaml`/`lerobot.yaml` [V].
  - Checkpoints: Stage-1 VGM (`Motus_Wan2_2_5B_pretrain`), Stage-2 (`Motus`), Stage-3 RoboTwin (`Motus_robotwin2`) [I README].
  - **Not released** [I issue #9]: Stage-1 Wan training code, latent-action VAE/optical-flow training code, IDM/VLA/WM inference modes (#22, #44), LIBERO code (#39, #40).
- **Backbone & loading:**
  - Wan2.2-TI2V-5B through a vendored copy of the **official Wan repo** (`bak/wan/...`). It is wrapped by `models/wan_model.py` (`WanModel`, `Wan2_2_VAE`) and strips any `dit.` prefix [V].
  - Qwen3-VL-2B (HF transformers, frozen) [V `models/motus.py:488-509`].
  - Totals: about 8B params; action expert about 641M, und expert about 253M [I README].
- **Architecture:** a "trimodal MoT".
  - Each of the 30 Wan blocks runs **one joint self-attention** over concat[video tokens (with Wan 3D RoPE), action tokens (no RoPE), und tokens (no RoPE)] [V `bak/wan/modules/model.py:198-262`].
  - Action and und experts own their own QKV, projected *into Wan head space* (24 heads × 128) with a per-head einsum parameter `wan_action_qkv[3, n_heads, D_a, 128]`, their own RMSNorm on Q/K, and their own output projection back to D_a=1024 [V `models/action_expert.py:218-262`].
  - Each stream keeps its own FFN and AdaLN. Only video tokens get Wan cross-attn to T5 text [V `motus.py:860-878`].
  - Und expert: the last-layer hidden states of the frozen VLM (under no_grad) go through a 3-layer SiLU MLP adapter to 512-d tokens. These tokens then run 30 small blocks that join the joint attention. Und tokens have **no AdaLN/time conditioning** [V `motus.py:300-345`, `models/und_expert.py`].
  - Action tokens: [state token (separate MLP encoder), action chunk, 4 learnable registers]. Registers are used only in finetune. Fixed sin-cos position embedding is added [V `action_expert.py:89-172`]. The author says registers and the separate state encoder are "just a habit" (#17) [I].
- **Attention mask [V]:**
  - `flash_attention(q_cat,k_cat,v_cat,k_lens=seq_lens)` with `seq_lens = L_v+L_a+L_u` for every sample, so **there is no mask at all**. Every token sees every token.
  - So: action sees *noisy future video* tokens. Video sees action and und tokens. Und tokens see noisy video and action. VLM padding tokens are attended to (issue #37, unanswered).
  - There is no causal/block structure, even though `ActionExpertConfig.causal` exists and is set to False.
- **Timesteps [V `motus.py:806-832`]:**
  - Video and action each draw an **independent** `randint(0,1000)` index into a `FlowMatchScheduler(shift=5.0, extra_one_step=True)` schedule. In effect this is uniform-over-index of a shift-5 (high-noise-biased) sigma table.
  - The YAML `time_distribution: logit_normal` is **ignored**: `get_t_distribution` is imported but never called.
  - The time embedding is a per-sample scalar expanded over all tokens, so **the clean first-frame latent tokens get the same t as the noisy frames**. Official Wan TI2V instead gives first-frame tokens t=0.
- **First-frame conditioning [V]:**
  - The first frame is encoded separately by the VAE, and its latent overwrites latent frame 0 of the noisy clip (teacher forcing) [V line 816].
  - The video target is zeroed at frame 0, and the pred is zeroed before MSE. The mean still includes those zeros, which dilutes the loss.
  - There is no noise augmentation of the conditioning frame.
- **Losses:** `video_loss_weight*MSE + action_loss_weight*MSE` with weights 1/1 and flow target `noise - x0` [V lines 883-900].
- **Data:**
  - Single "image" = 3 cameras **concatenated into a T-shape** (head on top, two wrists at half size below) [V `data/utils/multi_camera_concat.py`]. Multi-view is therefore pixel-level tiling, not separate views.
  - RoboTwin config: 8 predicted frames at 384×320, `video_action_freq_ratio=2`, so a 16-step action chunk. Issue #46 points out that the paper/model card claims 48 actions [V `configs/robotwin.yaml`, I #46].
- **Caching:**
  - T5 (umT5-xxl) embeddings are **pre-encoded offline** per episode (`umt5_wan/*.pt`; `data/lerobot/add_t5_cache_to_lerobot_dataset.py`) [V].
  - VAE is encoded **on the fly** in `training_step` under no_grad, run twice: once for the full clip and once for the first frame [V lines 795-799].
  - VLM is run on the fly (frozen) [V].
- **Distributed:** `accelerate` + DeepSpeed ZeRO-1 (`configs/zero1.json`; zero2 also provided), bf16, grad-clip 0.5, LR 5e-5, separate Wan LR group possible [V `train/train.py:478-491,600`].
  - **No gradient checkpointing** [V grep]. OOM at bs=1 on H100-80GB is reported (#26).
  - Speed: 6–7 s/step on 4090s vs 1.5 s/step on H200 once deepspeed==0.17.5 was installed (#30) [I].
- **Inference [V `motus.py:911-1029`]:**
  - Euler with `linspace(1,0)` (shift 1, **mismatched** with training's shift-5 sigma table). 10 steps on RoboTwin (`num_inference_timesteps: 10`).
  - Video and action use the same t and are denoised jointly. Frame 0 is re-clamped after each step.
  - The VLM is re-run on *every* denoise step (wasteful). DPM++/UniPC alternatives exist only as commented-out code.
  - There is **no option to skip video**. VRAM: >24 GB with pre-encoded T5, about 41 GB without.
- **Eval:** RoboTwin 2.0 (`inference/robotwin/Motus/deploy_policy.py`, `auto_eval.sh`) and a real-world example script [V].
- **Cost:** 64 GPUs (8×8) for pretraining (#2, #9) [I]. The paper trains RoboTwin at bs 32×8 for 40k steps (#11) [I].
- **Reproducibility issues (issues):**
  - The released checkpoint gives 82.7–85.6% vs the reported 87.02% (#41), and adjust_bottle gets 68% vs 93% (#46).
  - **Retraining from the released code gives <60% randomized** (#11, several users, batch 256, 40k steps).
  - Single-task finetuning gets 20% vs 88% (#11).
  - Action-chunk config does not match the paper (#46). `current_state_norm` is computed but unused in deploy (#32). Scripts are broken (#3, #4, #23, #27).
- **Copy:** MoT with per-head QKV parameters that project a narrow expert (1024) into backbone head space, which lets the expert stay small while sharing Wan attention. Independent per-stream t in training. Offline T5 cache.
- **Avoid:** an unmasked joint attention that includes padding. Uniform t for clean context tokens. Train/infer schedule mismatch. Config knobs that do nothing (`logit_normal`). Re-running the VLM per step. No grad checkpointing. Advertising modes (IDM/VLA/WM) that the code does not implement.

---

## 2. Genie Envisioner / GE-Act (AgibotTech/Genie-Envisioner)

- **URL:** https://github.com/AgibotTech/Genie-Envisioner. Paper arXiv 2508.05635.
- **License:** **split** [V README §License]. Code under `models/ltx_models`, `models/cosmos_models`, `models/pipeline`, `web_infer_utils/openpi_client` is Apache-2.0 (Diffusers/LTX/Cosmos/openpi derived). **Everything else is CC BY-NC-SA 4.0** (non-commercial). There is no LICENSE file.
- **Released:**
  - GE-Base video weights, slow and fast variants (HF `agibot-world/Genie-Envisioner`).
  - GE-Act CALVIN weights (ModelScope).
  - GE-Sim (Cosmos2-based) weights.
  - Training code for video pretraining, video adaptation and action post-training [V `runner/ge_trainer.py`].
  - CALVIN/LIBERO eval scripts [V `experiments/eval_*.py`] and an openpi-style websocket server [V `web_infer_scripts`, `web_infer_utils/MVActor.py`].
  - **Not released:** a general GE-Act action-expert checkpoint (#12 says this is a deliberate choice because of embodiment-specific dims). The trainer and pipeline do not support joint video+action training/prediction (`train_mode: all` exists but is "not supported", #37).
- **GE-Act 2.0** (2026-09, https://ge-act-v2.github.io, arXiv 2609.05588) [I, project page]:
  - A completely different design: control-oriented AE (24 tokens/frame), a single-step MeanFlow visual planner, and an IDM with 5 action steps. 104 ms per 52-action chunk on an RTX 5090.
  - It does **not** use a pretrained video generator. Code is "coming soon", so it is not in this repo.
- **Backbone & loading [V]:**
  - LTX-Video 2B (diffusers `LTXVideoTransformer3DModel`, copied and modified into `models/ltx_models/transformer_ltx_multiview.py`) with 28 blocks, dim 2048, the LTX VAE (128-ch latents, 32× spatial), and T5 text encoder.
  - A Cosmos2 (Wan-VAE) variant is used only for GE-Sim.
- **Multi-view [V]:**
  - Views are folded into the batch (`(b v)`). A learnable view embedding plus `view_ada` is added to temb.
  - **Cross-view attention runs in every 3rd block** (`cross_view_attn = block_idx%3==0`). There, Q/K/V are re-arranged to `b (v l)`, so all views attend jointly. Other blocks are per-view [V lines 552, 586, 71-111].
  - 3 cameras at 192×256 (AgiBot) or 2 at 256×256 (CALVIN).
- **Action expert attachment [V `models/action_patches/patches.py`]:**
  - `add_action_expert` creates 28 `ActionTransformerBlock`s (dim 16×32=512) that run *in lockstep* with the video blocks.
  - Each block does self-attn over action tokens (1-D RoPE, base_seq_len 57), then **cross-attn to that layer's video hidden states (all views flattened)**, then FFN, with AdaLN from its own action timestep embed.
  - The state token is optionally prepended with t=0 (`history_action_state`, `add_state: True`) [V transformer lines 498-502].
  - Width bridging is handled by the cross-attn `cross_attention_dim=inner_dim` (2048→512 via K/V projections).
  - **Video never attends to action** (one-way).
- **Attention mask [V]:** `video_attention_mask = None` always (trainer line ~562, pipeline). SDPA is used everywhere, so self-attn within (and every 3rd layer across) views is full bidirectional over memory and future frames. Action cross-attn has no mask, so action sees memory + future video tokens.
- **Memory/history [V `ge_trainer.py:537-561`, `data_utils.gen_noise_from_condition_frame_latent`]:**
  - `n_previous=4` sparse memory frames, each **VAE-encoded independently as a single frame**, are prepended to the future chunk latents.
  - Memory tokens get **t=0** (pixel-wise timestep × (1-conditioning_mask)). Their latents are blended with a small amount of noise: up to `noise_to_first_frame` (0.1 on AgiBot, 0.01 on CALVIN), so slight noise augmentation of context while still labeled t=0.
  - Memories are randomly sampled from history in training and evenly spaced at inference (#19).
- **Timesteps & the key `noisy_video` trick [V `ge_trainer.py:573-643`]:**
  - The action t comes from `compute_density_for_timestep_sampling` (scheme `none` = uniform here) → index → sigma.
  - If `noisy_video` (true in all action configs), the video index is forced to 0 → sigma=1, and `ss` is set to 1.0. **Future video latents become pure noise at t=1000** while the action learns.
  - The future-video frames are also replaced by copies of the first future frame (`future_video[:,:,:1].repeat`). This only matters for shapes, since they are fully noised.
  - Otherwise (video-only training) video and action would **share the same t** (`weights = action_weights`). There are no independent per-stream timesteps.
  - In `action_full` mode only the action loss is computed, but **all params (incl. video DiT) are trainable**. So the video backbone is fine-tuned through the action loss alone [V lines 400-417, 669-689].
- **Inference [V `models/pipeline/custom_pipeline.py:771-860`]:**
  - Sigmas are `linspace(1, 1/N, N)` with LTX dynamic shift `mu` (from video seq length) applied to both schedulers. N=5 (lerobot) or 10 (CALVIN/LIBERO).
  - At step 0 (`compute_video = i==0`, `store_buffer = i==0 and not return_video`) the video transformer runs once on pure-noise future + clean memory, and the **per-layer hidden states are stored in `video_states_buffer`**.
  - Steps 1..N-1 run only the action blocks against the cached buffer. **The video is never denoised and no future frame is ever generated for control.** CFG is off for action (`guidance_scale=1.0`, `MVActor.py:323`).
  - This is the "slow-fast" mechanism in code: 1 heavy pass plus N cheap passes.
  - The GE-Base "slow/fast" checkpoints refer instead to **video frame rate**: slow = 57 video frames aligned to 57 actions, fast = 9 frames vs 54 actions [V diff of `video_model_infer_slow.yaml` vs `_fast.yaml`].
- **Losses:** flow-matching MSE with SD3-style weights (none). The video loss is masked on conditioning tokens. `action_loss_scale` is 1.0.
- **Caching:** none. VAE and T5 (`get_text_conditions`) run every step on the fly [V lines 555, 567-569]. Caption dropout is used for CFG. Color jitter is applied per view.
- **Distributed/memory:** accelerate + DeepSpeed (`use_deepspeed: true`), bf16, gradient checkpointing (video and action blocks via `torch.utils.checkpoint`), LR 3e-5–5e-5 constant with warmup [V configs].
- **Eval/serving:** CALVIN ABC-D (avg len 4.26), LIBERO (96.5% avg) [I `experiments/RUN.md`]. openpi-client websocket server, `execution_step` chunk execution, real AgiBot robot.
- **Issues/pain points:**
  - NaN loss when a joint is motionless, from zero std; fixed with +1e-6 (#18).
  - `add_state` default changed to True after a user question (#38).
  - State-dict key mismatch vs LTX (#22). Long-horizon video drift at n_chunk=12 (#32).
  - Users cannot afford AgiBotWorld (40 TB) action pretraining and the Action-DiT pretrain checkpoint is not provided (#21). GE-Sim is incomplete (#41).
- **Copy:**
  - Cache the per-layer video features once per control step and reuse them across action denoising steps (big speedup, clean "representation" arm).
  - Pixel-wise timesteps with t=0 for memory plus light noise on context.
  - Sparse memory frames encoded per frame.
  - Cross-view attention only every k layers.
- **Avoid:**
  - A non-commercial license on the core.
  - Coupled (shared) video/action t when video is trained.
  - Hard-coded `block_idx%3`.
  - No ability to train or infer jointly.
  - Replacing future frames with repeats, which is a silent semantic change.

---

## 3. UVA — Unified Video Action model (ShuangLI59/unified_video_action)

- **URL:** https://github.com/ShuangLI59/unified_video_action. arXiv 2503.00200 (Stanford).
- **License:** MIT [V].
- **Released:**
  - Full training and eval code (hydra + accelerate).
  - Checkpoints on Google Drive: PushT, PushT-M, Libero10, UMI multitask. Stage-1 video-only weights are not released (#15).
  - Real-robot (ARX X5 + UMI) serving via `eval_real.py`.
- **Backbone:** **MAR-base** (Masked Autoregressive image model with per-token diffusion loss, LTH14/mar) plus a KL-16 VAE (MAR's `kl16.ckpt`, 16-ch latents, 256 px → 16×16 tokens per frame) [V `config/model/uva.yaml`]. It is not a video-diffusion foundation model, and it is small.
- **Architecture [V `model/autoregressive/mar_con_unified.py:445-660`]:**
  - Inputs per spatial token: [future-frame latent (masked → `fake_latent_x`), history-frame latent `cond`, history action embedding (repeated 64× per action), action embedding or `fake_action_latent` (16 actions × 64 = 1024 = 4 frames × 256 tokens), proprio].
  - These are **channel-concatenated** and projected (`proj_cond_x_layer`). Channel concat beat sequence concat according to the author (#11).
  - Text (CLIP) is prepended as 64 repeated tokens.
  - MAE encoder → decoder (full bidirectional attention, no masks), then:
    - `diffloss` (per video token, MLP-AdaLN DDPM, cosine, 1000 train steps, 100 sample steps)
    - `diffactloss` (conv+fc over z → 16 action tokens → MLP-AdaLN DDPM) [V `diffusion_action_loss.py`].
- **Task modes [V `policy/unified_video_action_policy.py:122-136, 408`]:**
  - One mode is chosen uniformly per batch from {video_model, dynamic_model (action given → video), policy_model (no future input → action), inverse_model (GT future given → action), full_dynamic_model (masked future → video + action)}.
  - No ablation over the mixture was done (#7). Two-stage training: video-only first, then the joint mode. One user found two-stage worse than from-scratch (#31).
- **Visibility/leakage:** in `full_dynamic_model` the future frames are masked with ratio ~truncnorm[0.7,1.0], with the **same spatial mask across all frames** (`random_masking`). The action head is trained on z that includes up to 30% **clean GT future tokens**, so the joint action loss is partly IDM. In `policy_model` all future inputs are fake tokens [V lines 424-443, 460-489].
- **Timesteps:** independent per token, per head. Video and action noise levels are fully decoupled by construction, since each MLP head samples its own t [V `diffusion_action_loss.py:150-160`]. No flow matching (DDPM ε/vlb, `learn_sigma`).
- **Inference [V `sample_tokens` ~line 990-1048, policy `predict_action` line 298]:**
  - `task_mode="policy_model"`, `num_iter=1`. One encoder+decoder pass, then the action diffusion head samples (100 respaced DDPM steps on a tiny MLP), and it **returns before any video decoding** ("decoupled decoding").
  - Video generation (MaskGIT-style cosine schedule over `num_iter` rounds, each with a per-token diffusion sample) is only run for visualization/FVD.
  - Reported 0.23 s/step, but a user measures about 2.2 s (#30) [I].
- **Caching:** VAE on the fly (frozen, no_grad) [V `utils/data_utils.get_vae_latent`]. Image augmentation runs on CPU and is a bottleneck (#5).
- **Distributed:** accelerate (DeepSpeed zero2 json provided), EMA model. A forced `loss += 0*param.sum()` hack handles unused params [V policy line ~420].
- **Eval:** PushT, PushT-M, ToolHang, Libero10, real UMI tasks. Uses `different_history_freq` augmentation for real-robot frequency mismatch.
- **Cost:** 8×H100, about 20 min/epoch for 1,500 UMI episodes (#5). Epochs are listed as 3050 but training is stopped early on FVD (#16) [I].
- **Copy:**
  - Decoupled heads, so the action path never needs video sampling.
  - A multi-task mode mixture (policy/IDM/FDM/video) as a cheap way to get all conditionals from one model.
  - History-frequency augmentation.
- **Avoid:** using MAR-scale, which is too small for video foundation transfer. Partial GT-future exposure in the joint mode, which confounds "representation" claims. Channel-concat with 64× repetition, which is hacky and hard to scale. The DDP unused-param hack.

---

## 4. UWM — Unified World Models (WEIRDLabUW/unified-world-model)

- **URL:** https://github.com/WEIRDLabUW/unified-world-model. RSS 2025, arXiv 2504.02792.
- **License:** **none.** No LICENSE file and no license field in `pyproject.toml` [V], so all rights reserved by default.
- **Released:**
  - Training and eval code (Robomimic, LIBERO, DROID).
  - Baselines: DP, GR-1, PAD [V `models/`].
  - Checkpoints: LIBERO-90 pretrain and DROID pretrain/cotrain (Google Drive).
- **Backbone:** **no pretrained video model.**
  - SDXL VAE (`stabilityai/sdxl-vae`, frozen) downsamples the *future* obs to 4-ch latents, with fixed shift 0 and scale 3 [V `models/common/transforms.py:72-100`].
  - Current obs goes through a ResNet (or ViT) feature vector used as **global conditioning** [V `models/uwm/obs_encoder.py`].
  - The DiT is 12 layers, 768-d, trained from scratch.
- **Architecture [V `models/uwm/uwm.py:83-205`]:**
  - Tokens are [action tokens (MLP-encoded, len 16) | next-obs 3-D patches (Conv3d 2×4×4 over V views × T × H × W latents) | registers (8, or 24 in robomimic configs)], with a learned absolute position embedding.
  - AdaLN-DiT blocks with full attention (no mask). Condition = concat(global obs feature, **DualTimestepEncoder(t_a, t_o)**), which is per-sample and global, not per-token.
  - Multi-view: views are stacked in the patch sequence `(v t h w)`.
- **Per-stream timesteps (core idea) [V `uwm.py:276-302`]:**
  - `action_t ~ U{0..99}` and `next_obs_t ~ U{0..99}` are drawn **independently** per sample.
  - Both streams use the same DDIM scheduler (squaredcos_cap_v2, 100 train steps, `clip_sample=True`), with ε-prediction MSE on both and equal weights.
  - **Action-free data** (web video, DROID cotraining): `action_t[~action_mask] = T-1`, so the action is pure noise. The action loss is still computed on those samples (they are not masked out of `F.mse_loss`). That is an inconsistency, since it is then regressing noise on noise [V].
- **Inference modes [V `uwm.py:326-443`]:**
  - `sample_marginal_action` (policy): t_o fixed at timesteps[0] (max noise), next_obs stays pure noise, 10 DDIM action steps. **This is "drop future video" exactly.**
  - `sample_inverse_dynamics`: next_obs clean with t_o = timesteps[-1] (≈0).
  - `sample_forward_dynamics`: action clean.
  - `sample_marginal_next_obs` and `sample_joint` (equal t).
  - Eval in training logs MSE for marginal vs inverse actions [V `experiments/uwm/train.py:81-111`].
  - Note: the obs encoder for the current frame is computed once. There is no KV cache (small model).
- **Data/batching:** Zarr compressed buffers with an on-disk cache [V `datasets/utils/buffer.py`]. Users report the dataloader slows with num_workers>0 (#9). Clip: `num_frames=19`, `obs_num_frames=2`, curr obs = frames 0-1, next obs = last 2 frames, action = middle chunk (#4, #19). Mixture datasets for cotraining (`datasets/utils/mixture.py`).
- **Distributed:** plain DDP (`static_graph=True`), optional bf16 autocast (`use_amp: False` default) [V `experiments/uwm/train.py`]. Pretrain batch was 36×4 GPUs (#13) [I].
- **Eval:** Robomimic, LIBERO (single-task finetune; UWM is **not multi-task**, and language is off by default, #20), DROID real robot. robosuite 1.4.1 is required (#13).
- **Issues:** finetune reproduction gaps were reduced by commit b7d4067 ("reduces variance"). The paper table used other configs (#17, #18). No low-dim proprio (#11).
- **Copy:** independent per-stream t with a dual timestep embedding. Selecting the inference mode by pinning t per stream. Cotraining on action-free video by setting t_a=T.
- **Avoid:** global (not per-token) timestep conditioning, which cannot express per-frame t or history-clean/future-noisy. Computing an action loss on action-free samples. No license. No language. A tiny from-scratch model, so it is not evidence about pretrained-backbone transfer.

---

## 5. VPP — Video Prediction Policy (roboterax/video-prediction-policy)

- **URL:** https://github.com/roboterax/video-prediction-policy. ICML 2025 spotlight, arXiv 2412.14803.
- **License:** MIT [V].
- **Released:**
  - Stage-1 SVD finetuning code (`step1_train_svd.py`) and offline latent extraction (`step1_prepare_latent.py`, with latents on HF `yjguo/vpp_svd_latent`).
  - Stage-2 action training (CALVIN, X-bot) and real deployment (`step3_deploy_real_xbot.py`).
  - Checkpoints: `svd-robot`, `svd-robot-calvin`, `dp-calvin`.
- **Backbone:** **Stable Video Diffusion** (img2vid) UNet via diffusers pipeline.
  - The image-CLIP conditioning is replaced by **CLIP-text tokens** (ViT-B/32, 20 tokens, 512 duplicated to 1024) [V `diffusion_extract.py:encode_text`].
  - Training: EDM (P_mean 0.7, P_std 1.6), cond-frame noise aug `exp(N(-3,0.5))`, 16 frames at 256 px, mix of sthv2/bridge/rt1/calvin by per-batch sampling ratio [V `step1_train_svd.py:402-460`, `video_conf/train_calvin_svd.yaml`].
- **Action attachment [V `policy_models/VPP_policy.py:123-347`, `module/diffusion_extract.py`]:**
  - The SVD UNet is **frozen** (requires_grad False) and run under `torch.no_grad`.
  - `Diffusion_feature_extractor` sets a 20-step schedule and runs **only the first step (`step_time=1`, highest noise, pure-noise latents + cond-image latents)**.
  - It **truncates the UNet at up-block `extract_layer_idx=1`** (`complete=False` → break) and, with `use_all_layer`, concatenates up-block features interpolated to a common resolution (16 frames).
  - Static and gripper cameras are run as separate batch items and then concatenated along feature channels.
  - The features go to `Video_Former_3D` (Perceiver-resampler, 224 latents, depth 6), then an MDT-style diffusion transformer action head (EDM, log-logistic sigma sampling, 10 DDIM steps, 10-action chunk executed fully, `multistep=10`).
  - The video model sees no actions. The action sees only predictive features and never decoded frames.
- **Timesteps:** decoupled by construction. The video is frozen at max noise and the action uses EDM sigma.
- **Caching:** stage-1 uses **offline VAE latents** (`pre_encode: True`). Stage-2 encodes on the fly through the frozen pipeline.
- **Distributed:** accelerate. Stage-1 on 8×A800/H100 with xformers/SDPA and grad checkpointing options. Stage-2 on 4×A100-80GB at global bs 128 (#5) [I].
- **Eval:** CALVIN ABC→D avg len 4.33 (a later checkpoint around 60k steps; selection-sensitive, #17). Real X-bot/X-hand dexterous tasks. MetaWorld script requested (#21).
- **Issues:**
  - Reproducing stage-1 from scratch gives 4.0 vs 4.37 with the released stage-1 (#19), and `position_encode` differs between configs (train_svd vs train_svd_calvin).
  - Execution horizon 10 vs 6 changes results 4.3 vs 3.7 (#12).
  - Latent-prep stride bug suspected (#22). New-epoch bug (#10). pyhash install failure (#20).
  - Extractor uses fps=4 vs training fps=7 [V `diffusion_extract.py:80` vs yaml, likely minor].
- **Copy:** one-step, max-noise feature extraction from a truncated backbone (cheap). Perceiver resampler to compress spatiotemporal features. Mixture sampling per batch.
- **Avoid:** a fully frozen backbone, which removes any "joint training shapes the representation" effect. A UNet-specific layer-truncation API. Config mismatches between stages.

---

## Cross-cutting notes for our framework design

1. **The "future tokens at t=1" convention is the de facto Fast-WAM test-time drop.** GE-Act (train and infer), UWM marginal policy and VPP (infer) all condition action on future video *at maximum noise* rather than deleting the tokens. Our ablation should separate three conditions:
   - (a) delete future tokens via the attention mask
   - (b) keep them at t=1 pure noise
   - (c) denoise them k steps (imagination)

   (a) and (b) differ because of positional and register effects and backbone priors.
2. **Per-stream t:**
   - UWM: independent uniform, global embed.
   - Motus: independent shifted, per-stream AdaLN.
   - GE: coupled, or video pinned to 1.
   - UVA: per-token heads.

   Recommendation: per-token t (so history = 0, future video = t_v, action = t_a), sampled independently with some probability of t_v∈{0,1} to cover the IDM and policy corners (a UWM + GE hybrid).
3. **Masks:** none of the five repos implement a non-trivial joint mask. Everything is full attention (flash/SDPA), with the asymmetry implemented structurally (GE cross-attn one-way; VPP and UVA via heads). If we want "action sees history only" vs "action sees future", we need our own flex-attention block mask. No reference implementation exists here.
4. **Feature caching across action steps** (GE `video_states_buffer`) is the key inference trick for the representation arm. Combine it with a per-layer K/V cache if we use MoT joint attention instead of cross-attn. With MoT, video K/V depends on action tokens unless video→action attention is masked, so making the video stream blind to action enables caching.
5. **Reproducibility red flags:** in Motus and VPP, results from the released checkpoint are reproducible, but retraining from released code is not. Motus RoboTwin retrain gives <60% vs 87%. VPP stage-1 retrain gives 4.0 vs 4.37. Budget for this risk if using either as a baseline.

Sources (web): https://ge-act-v2.github.io/ , https://arxiv.org/abs/2508.05635v1 , GitHub issue trackers via `gh` for each repo.

---

# 6. Stanford OpenWAM, Faster/Efficient/AHA/Streaming/Flash-WAM, other 2026 code (detailed notes)

## Stanford OpenWAM + Efficient / AHA / Faster / Streaming / Flash-WAM (+ other 2026 WAM code)

Survey slice notes, written 2026-11-05. Every repo was read only (nothing was installed or run). Clones are in `scratchpad/repos/`:
- `OpenWAM-stanford`, `FasterWAM`, `Efficient-WAM`, `AHA-WAM`, `Streaming-WAM`, `Flash-WAM`
- plus `Simple-WAM`, `flex-pi`, `ImageWAM`

Tags:
- **VERIFIED** / [CODE]: read in code.
- PAPER: from the arXiv text or abstract.
- INFERRED: my reasoning.

All five named papers have released code. None is "no code".

## 0. Cross-cutting synthesis (decision-relevant)

### 0.1 What "test-time future conditioning" actually means in released code

| Repo | What the action attends to at test time | Future-video state seen by action | Video steps at test | Trained to match? |
|---|---|---|---|---|
| Fast-WAM | first-frame tokens only | none | 0 (video skipped) | yes; action never sees future video |
| **Faster-WAM** (hustvl) | first frame + **future tokens at σ=1** (8 of 30 layers, interval-fused K/V) | **pure noise + clean current frame, one pass** | **1 pass, no ODE step** | **no**: τ_v random in training, and the video loss weight is 0 at σ=1 |
| **Simple-WAM** | same idea (σ=1 future, one pass, cached video K/V) | pure noise | 1 pass | **yes**: 50% of samples at σ=1 with nonzero loss weight |
| **Efficient-WAM** | video K/V cached from a joint forward | σ≈0.833 (after 1 of 2 video steps) | 2 | partially; independent τ |
| **Streaming-WAM** | noisy z1/z2 in the same forward | σ≈1, one consistency step | 1 (CD) | CD-distilled |
| **AHA-WAM** | current-frame K/V (+ memory, OVCR-edited) | **none** (future is a loss only) | 0 | yes |
| **Flash-WAM / LingBot-VA** | **clean predicted video** (VTA-style, K/V rewritten at t=0) | fully denoised imagined video | 1 (distilled) to 25 | trained on clean GT video |
| **Stanford OpenWAM** | program-dependent: decoupled = none; noisy-to-action = noisy; VTA = clean generated | configurable | 20 | trained per program (teacher-forced) |

**Main finding.** The two strongest OOD claims, Faster-WAM (LIBERO-Plus 49→73.6) and Simple-WAM ("benefit comes from the first denoising step"), do **not** use imagined video at all. They condition the action on the video DiT's activations over **[clean current frame + pure-noise future slots]**, computed in one pass.
- Faster-WAM's own ablation: *more* video denoising steps monotonically *hurt* OOD (1 step 73.6 → 10 steps 68.3).
- Its "current-only" control (future slots removed) scores 51.0, close to Fast-WAM's 49.1.

So the OOD gain looks like **"extra future-indexed query slots / compute that the video expert learned to fill with predictive features"**. That is neither Fast-WAM's "pure training-time representation" nor real imagination. It is a third arm. The team's ablation should separate at least these arms:

| Arm | Action's view of the future at test time |
|---|---|
| (a) | No future tokens (Fast-WAM) |
| (b) | Future slots at σ=1, one pass (Faster / Simple-WAM) |
| (c) | Future slots after k of N steps (Efficient-WAM's `video_refresh_steps`) |
| (d) | Fully denoised future (Joint / VTA) |
| (e) | **Corrupted / mismatched** future: shuffled, other-episode, or wrong-task clean video, or ground-truth future as an oracle |
| (f) | **Compute-matched placebo:** the same number of extra tokens with no future positional or temporal meaning (e.g. duplicated current-frame tokens or learned registers). Arm (e) shows whether the content matters; arm (f) shows whether merely having extra tokens/compute explains the gain. |

### 0.2 Train/test-mismatch confounds to control
- Fast-WAM-style "drop future at test" is OOD for a model trained with future visibility.
  - Efficient-WAM's "FastMask" falls from 86.7 to 65.8 only because the model was never trained without the future.
  - Fix: train with **random future-visibility dropout** (Flex-π's `m_out`), so one checkpoint is in-distribution for every arm.
  - Stanford OpenWAM achieves this differently: separate programs with identical recipes, plus an `action-only` dependency-pruned rollout.
- σ=1 future at test vs random τ_v in training (Faster-WAM), and a zero video-loss weight at σ=1. Simple-WAM's `mixed` / `video_full_noise_prob` + `video_full_noise_loss_weight` is the fix.
- VTA/LingBot-style programs train action on **clean GT** future video but test on generated video. Stanford OpenWAM's `noisy_video_condition_prob=0.5` re-noises the condition copy to σ ∈ [0.5, 1] half the time, which partly bridges this gap.
- **Eval protocol:** Faster-WAM's LIBERO-Plus number uses a 15% task subset × 1 trial (`configs/sim_libero_plus.yaml`). Use full LIBERO-Plus / RoboTwin-randomized with multiple seeds.

### 0.3 Best building blocks to copy
1. **Stanford OpenWAM's visibility law plus stage resolution:**
   - one predicate shared by flex and dense backends (`chunked_attention_visibility.py`);
   - six programs that differ by one YAML line;
   - `requested`-output dependency-closure pruning, which gives Fast-WAM inference from any program where it is legal (`video_action_inference.py`, `denoising.py`).
   Note it is AGPL: reimplement, don't copy.
2. Faster-WAM / Simple-WAM **one-way video→action visibility**, which makes the video K/V cacheable and action-independent.
3. Efficient-WAM `video_refresh_steps` (partial-denoise knob) and low-resolution future latents.
4. Flex-π per-sample `m_in` / `m_out` stream-visibility dropout.
5. Streaming-WAM clean committed-prefix inpainting (per-token t=0) for async control, plus its compile/CUDA-graph runtime.
6. AHA-WAM gated, zero-initialized K/V editing for refreshing stale planner caches.
7. Flash-WAM per-modality consistency parametrization (x₀-linear for action), with CFG absorbed.

### 0.4 Common pain points
- Dense SDPA boolean masks: Faster, AHA and Streaming-WAM all use them, and OpenWAM does at inference.
- Online VAE encoding: Faster-WAM, Streaming-WAM.
- Headline latencies from unreleased stacks: AHA-WAM's TensorRT path.
- Partial training releases: Streaming-WAM Stage-2/CD; Flash-WAM has no server or train script; OpenWAM has no policy checkpoints.
- License hazards: OpenWAM is AGPL; Flash-WAM is CC BY-NC; Faster-WAM's HF card and repo disagree (MIT vs Apache).
- bf16 and DeepSpeed NaNs: AHA-WAM #7.
- Paper/code drift: Flash-WAM ablation modes, AHA-WAM Flash step count.

## 1. Stanford OpenWAM — "An Open Framework for Composable World-Action Models"

- **Paper:** arXiv 2610.07922 (Oct 2026), Yu, Yuan, Zhang, …, Fei-Fei Li, Jiajun Wu, Ehsan Adeli (Stanford). **Not** the same as OpenWAM-Official (arXiv 2609.07398, `repos/OpenWAM`).
- **Code:** https://github.com/OpenWAM/OpenWAM → cloned to `repos/OpenWAM-stanford` (commit 030da76, 2026-10-10). Docs: openwam.github.io/OpenWAM. PyPI: `openwam`. 243 stars.
- **License:** **AGPL-3.0-only** (`LICENSE`, `NOTICE`, `LICENSES/`). This is copyleft: copying code into a closed or permissively-licensed framework is a legal problem. Read it for ideas; don't copy verbatim.
- **What's released (VERIFIED, README roadmap):**
  - Full training and eval framework (train, resume, eval, sim rollout, realtime sandbox).
  - Causal robot-video pretrained weights: HF `OpenWAM-Stanford/OpenWAM-Pretraining`. These are `model_state_dict` only, with no optimizer state. The HF card says the current revision is chunk-causal; earlier bidirectional revisions are in the repo history.
  - **Not released yet:** LIBERO policy checkpoints, the LIBERO-Long-CF counterfactual dataset, IDM checkpoints. `docs/experiment_cards.md` shows every architecture card as "scaffolded; public checkpoint pending". So none of the paper's policy numbers can be reproduced from released weights today.
- **Code style:** about 31k LOC in `src/open_wam/models` alone. It is heavily contract-driven: typed configs, frozen dataclasses, enums, and "law" functions. It has an unusually large test suite (`tests/`, >150 files) with numerical goldens (`tests/characterization/goldens`). Labelled "alpha-stage research software".

### 1.1 Backbone and loading (VERIFIED)
- **Video DiT:** Wan2.2-TI2V-5B transformer (30 layers, hidden 3072, 24 heads × 128, ffn 14336). It is held in **LingBot-VA's transformer format**: `backbone.pretrained_model_name_or_path: ${paths.models.lingbot_va_base}`. The weights go through a Wan2.2-diffusers → LingBot conversion (`scripts/convert_wan22_diffusers_to_lingbot_init.py`, `docs/video_only_training.md`).
- **Assets:** Wan2.2 VAE (48 channels, 16× spatial / 4× temporal) and UMT5 text encoder and tokenizer, taken from `robbyant/lingbot-va-base` (`docs/pretraining/training.md`).
- **Vendored LingBot code:** `src/open_wam/third_party/lingbot/model.py`, plus a `lingbot_va_baseline_libero10.md` doc.
- **Pretraining stage (paper + `docs/pretraining/`):**
  - Causal (chunk-causal teacher-forcing) video-only training: `causal_video_prediction` policy + `video_only_decoder`.
  - About 3.34M trajectories / 14.6k source hours from 9 sources: LIBERO, UMI, AgiBot, RoboMind (including failure data), InternData, RoboCOIN, FastUMI, EgoExo4D RGB, EgoExo4D SLAM.
  - Video at 15 FPS, aspect-bin letterboxing (128², 256², 352×256, 352×192).
  - Multiview inputs are composed in **RGB space before the VAE**, as one canvas of about 256² area.
  - Batch 36 per rank × 8 ranks. **Cost: 32×B200 for 14 days.**
  - Ablation (paper App. D, LIBERO-Long): random init gives 20.0 (VTA) / 27.2 (Joint); raw Wan2.2 gives 68.4 / 62.2; robot-pretrained causal gives 97.8 / 96.6. **Causal robot-video adaptation is the biggest single lever in the paper.**
- **Downstream video wrapping:** `VisualTower` (`models/visual_tower/tower.py`, `replica_core.py`, `frontend.py`) owns the VAE frontend, text, and transformer runtime. `reference_assets_device_policy: cpu_offload` keeps the VAE and text encoder off the GPU.

### 1.2 Composability mechanism (VERIFIED)
- **Pipeline:** `ExperimentConfig → VariantPipeline → VisualTower → PolicyVariant → ActionDecoder` (`docs/architecture.md`). There are four orthogonal axes: **architecture** (parameter topology), **program** (video/action dependency semantics), **sequence contract** (prefix, history, proprio alignment) and **decoder** (outputs and losses).
- **Architectures:**
  - `parallel_stream`: one shared DiT; action tokens are packed into the same transformer, LingBot-VA style.
  - `dual_expert`: MoT, with a separate action expert running paired blocks.
  - `causal_video_prediction`: video only.
- **Programs** (`configs/enums.py`, `models/common/attention_contracts.py`):
  - The six standard programs: `video_then_action` (VTA), `action_then_video` (ATV), `joint`, `decoupled_same_step`, `video_noisy_to_action`, `action_noisy_to_video`.
  - `generalist_joint_denoising` (GJD): per-sample routing among joint / FDM / IDM.
  - Fixed `forward_dynamics` and `inverse_dynamics`.
- **Switching programs is a one-line change:** `--set policy_variant.program=video_then_action`. The shipped `configs/experiments/dual_expert_libero_{joint,video_then_action,decoupled_same_step,video_noisy_to_action,...}.yaml` files **differ only in the `program:` line** (verified by `diff`). This is a genuinely controlled ablation harness.
- **Composing separate models:** independent video and action models are composed through canonical artifacts, namely **VAE video latents, not hidden states or caches** (`docs/video_action_composition.md`, `--action-route generated_video_then_action`). The IDM consumer is "local-context": one clean boundary frame plus future video, with no task text and no pre-start history.

### 1.3 Action expert attachment (VERIFIED)
- **Code:** `models/policy_variants/dual_expert/{variant.py,packed_block.py,modules.py}`, `models/action_decoders/video_conditioned_expert.py`.
- **Size:** the action expert has 30 layers, hidden **2048**, ffn 8192, and **the same 24 heads × 128 head dim** as the video DiT, so attention inner dim is 3072. This is about 2B parameters, versus 5B for video.
- **Pairing:** `DualExpertPackedBlock` pairs video block *i* with action block *i*. Each stream computes its own Q/K/V, with separate norms, projections, FFN and adaLN tables. **K/V are concatenated across streams, and each stream's queries attend to the joint K/V** (`packed_block.py` ~L240-262). The block runs either one flex-attention call with a block mask, or one SDPA call per stream with a dense mask. Text and proprio cross-attention stay per stream.
- **Init:** `action_expert_init_mode: video_weight_interpolate` resizes the video block weights to the action width, FastWAM style (`init_conditioned_action_expert_from_video_core`). Head count and head dim must match.
- **FSDP ownership:** the video and action blocks are moved into one `DualExpertPackedBlockStack`, so each pair is one FSDP unit with no shared-module aliasing.
- **MoT vs shared DiT (paper App. D, LIBERO-Long):** MoT scores 97.8 (VTA) / 96.6 (Joint); shared DiT scores 92.8 / 93.6.

### 1.4 Token layout and attention visibility (VERIFIED — the most reusable part)
- **Packed layout** (`models/common/packed_token_layout.py`): **`[V_noisy, V_clean, A_noisy, A_clean]`**. This is LingBot-VA-style teacher forcing over a whole trajectory window: every chunk has both a noisy copy and a clean copy. Each token carries metadata `seq_id, frame_id, chunk_id, block_id, stream_id (VIDEO=0, ACTION=1), noise_id (0 = noisy, 1 = clean), valid_as_query, valid_as_kv, valid_for_loss`.
- **block_id** sets the order within a chunk:
  - For VTA / joint / decoupled: video block = 2c, action block = 2c+1.
  - For ATV / action_noisy_to_video the order is reversed.
- **The single visibility law** is `_build_chunked_self_attention_visibility` in `models/common/chunked_attention_visibility.py`. One predicate is used for both dense SDPA masks and FlexAttention block masks, which "prevents the two backends from acquiring different semantics". The training default is flex (`train_attn_mode: flex`); inference uses dense SDPA (`infer_attn_mode: torch`).
- **History visibility** (`history_stream_visibility`): for keys in earlier chunks, the **default is `video_only`**, so past *action* tokens are invisible: "Historical action K/V is opt-in" (`configs/policy_video_action.py`). The options are `full`, `video_queries_video_only` and `video_only`.
- **Visibility by query type and program:**
  - **clean → clean:** earlier chunks (filtered by history visibility), plus the same chunk with `block_id ≤` (or same stream only in prefix / decoupled modes).
  - **noisy → clean:**
    - In joint-like programs (joint, decoupled, both noisy-to programs): history only.
    - In VTA / ATV: history **plus the clean copy of the earlier block in the same chunk**. So in VTA, noisy action tokens see the **clean (teacher-forced, ground-truth) current-chunk future video** during training.
  - **noisy → noisy (same chunk):**

    | Program | Noisy-to-noisy visibility within the chunk |
    |---|---|
    | joint | all streams |
    | video_noisy_to_action | action→video allowed, video→action not |
    | action_noisy_to_video | the reverse |
    | VTA / ATV / decoupled | same block only, i.e. same stream |

  - **Window:** `|q_block − kv_block| ≤ window_size` (train 64; inference `attention_window_size: 30` blocks = 15 chunks = 60 latent frames).
  - **Singleton t0 cutoff:** used for conditional FDM/IDM.
- **Cross-attention visibility** (`_build_chunked_cross_attention_visibility`): every token sees the base text. Proprio is a per-chunk token that only chunk *c* may see (`proprio_index == q_chunk`). Proprio is aligned to the previous chunk boundary, so there is no future-state leak (`align_frame_context_to_previous_chunk_boundary`).
- **Bearing on the representation-vs-imagination question:**
  - In **`decoupled_same_step`**, action never attends to any future video token, clean or noisy. The video loss still shapes the shared attention / K/V space through history tokens. This is the **Fast-WAM-style "representation only"** arm.
  - In **`video_noisy_to_action`**, action sees noisy future video. This is the **Faster-WAM / Simple-WAM-style** arm.
  - In **VTA**, action sees clean future video (GT during training, generated at test). This is the explicit-imagination / IDM arm.
  - **All three share identical parameters, data and recipe.** This is the closest existing harness to the controlled study the team wants.

### 1.5 Timesteps, noise and augmentation (VERIFIED)
- **Per-frame timesteps:** `build_video_flow_match_train_artifacts` (`models/common/flow_training.py`) samples one timestep per latent frame, diffusion-forcing style. Sampling is uniform over the 1000-index grid (`sample_timestep_id`). The shift is 5.0 for video and 1.0 for action (`video_sigma_shift`, `action_sigma_shift`).
- **Joint timestep coupling** (`joint_timestep_coupling`, `models/common/flow_noise_plan.py`): `independent` is the default for all maintained configs. The alternatives are `match_sigma` (action timestep mapped onto the video sigma), `match_index` and `shared_video_schedule`. At inference, interacting streams in one stage must have equal step counts.
- **History noise augmentation:** `noisy_video_condition_prob: 0.5`.
  - With probability 0.5 per step, the **entire V_clean conditioning copy** is re-noised, with per-frame timesteps drawn from the **upper half [0.5, 1.0]** of the grid (`flow_training.py` L218-240).
  - The coin flip is **broadcast from rank 0** so that FSDP graphs stay identical across ranks. Otherwise NCCL hangs (comment at L219-223). This is a useful gotcha to copy.
  - In VTA this also corrupts the GT current-chunk video that action conditions on. The action head is therefore trained half the time on heavily-noised future video, which plausibly helps robustness to bad generated video at test time. *(INFERRED; there is no ablation in the paper.)*
- **First-frame / prefix conditioning:** `video_prefix_frames: 1` with `sequence_contract: legacy_prefix_single_frame_perchunk_proprio`. The prefix frames stay clean in both streams, have timestep 0, and are excluded from the loss.
- **Losses:** `latent_loss_weight: 1.0`, `action_loss_weight: 1.0`, `text_condition_dropout_prob: 0.1`, `sample_loss_weight_mode: none`. Validity masks come from the layout (`valid_for_loss` is 1 only on the noisy copies).
- **GJD conditional modes:** a clean modality is placed in the *noisy slot* with timestep 0 and its loss masked. Coupling stays JOINT, so conditional regimes use "clean-in-noisy-slot + t=0 + loss masking, not directional attention masks" (`dual_expert_libero_generalist_joint_denoising.yaml` header). Routes are 0.6 joint plus 0.1 each for real/CF × FDM/IDM. There is an optional mode text token.

### 1.6 Inference (VERIFIED)
- **Shared denoiser:** `denoise_video_action` (`models/common/video_action_inference.py`). Programs resolve to **stages** (`models/common/denoising.py:resolve_denoising_stages`):
  - VTA: `[video]`, then `[action | clean video]`.
  - ATV: the reverse.
  - decoupled: `[video]`, `[action]`.
  - joint and the noisy-to programs: one stage `[video+action]`.
- **Selective outputs / test-time video removal:** `requested={ACTION}` (CLI `--action-only-rollout`) prunes stages whose outputs are not needed. A **dependency closure over the attention law** (`denoising_cache.attention_dependency_closure`) then drops every token the requested queries cannot reach. The effect by program:
  - **decoupled, ATV, action_noisy_to_video:** action-only drops future video completely. This is the **exact Fast-WAM inference**, from the same checkpoint.
  - **joint, video_noisy_to_action:** video is forcibly co-denoised. `resolve_denoising_stages` adds video back for those couplings.
  - **VTA:** must generate video first.
  - A comment notes "Output pruning removes work, not the original program's noise clock."
- **Missing knobs (VERIFIED absent):**
  - There is **no** built-in "partial video denoising" (stop video at step k) and no "freeze future video at σ=1" mode. `video_exec_step` exists but is validated to −1 for the LingBot reference profile.
  - DreamZero-style step-skipping and prediction-reuse knobs exist in `configs/inference.py` (`joint_dit_step_mask`, `joint_enable_prediction_reuse`). In `src` they are only referenced by `runtime_controls.py`, not by the shared denoiser. Treat them as not wired up.
- **Steps (paper App. A.4 + configs):** 20 video + 20 action steps. CFG 5.0 on video only; action is unguided (`action_cfg_mode: conditioned`). Per-stream CFG modes are `guided`, `conditioned` and `unconditioned`.
- **Caching:** `use_cache: true` means **call-local invariant K/V reuse** (`InvariantTokenCache`). The K/V and outputs of tokens whose attention dependencies don't change across denoising steps (clean history) are computed once per denoising call. There is **no persistent cross-chunk KV cache**: each replan re-packs the observed-history window. That is safer, since history is always real observations, but slower than LingBot-VA's rolling KV cache.
- **Timing:** no latency numbers in the paper. Flex attention and block-mask creation are `torch.compile`d. There are no CUDA graphs.
- **Rollout runtime** (`runtime/rollout_engine.py`, `realtime_*`, `docs/rollout_contracts.md`):
  - Observed history = executed controls + actual observations. Predictions are speculative and never enter history.
  - Partial execution (`--execute-prefix-actions 8`) leads to reconciliation.
  - There is an async-capable planner interface, but the LIBERO streaming-VAE planner is blocking.
  - Stale candidates are rejected atomically.

### 1.7 Data, multi-view, distributed (VERIFIED)
- **LIBERO policy data:** `dataset_type: lerobot_v2_latent_local`, i.e. **pre-encoded VAE latents**, plus a cached UMT5 prompt cache (`models/visual_tower/prompt_cache`).
  - Two views, agentview and wrist, are tiled side by side into a **128×256 canvas** (`view_layout`). That is low resolution.
  - 4 latent frames per chunk, 16 actions per chunk (4 per latent frame), action dim 7, state dim 8.
  - Whole-trajectory segments (`segment_min_frames: 1000`) with randomized chunk/window geometry. Batch size 1 per GPU.
- **Training setup:** FSDP (`strategy: fsdp`), bf16-mixed, activation checkpointing, AdamW lr 1e-5, β2 0.95, wd 0.1, grad accumulation 10, 10k steps. Characterized on **4×48 GB GPUs (L40S)**. The comment says "dual-expert runs may need FSDP CPU offload".
- **Provenance:** results include git commit, argv, config hashes and checkpoint hashes (`docs/reproducibility.md`).

### 1.8 Eval harness (VERIFIED)
- **Simulators:** LIBERO (`evals/libero_*`, `integrations/libero_*`), RoboTwin (`integrations/robotwin_env.py`), CALVIN (`integrations/calvin_env.py`) and a generic `openwam-sim-rollout` simulator registry. There are three LIBERO entry scripts: `scripts/run_libero_policy{,_batch}.py` and `run_libero_realtime_sandbox.py`.
- **Real robot:** bimanual (Toast / Cube / Cups); the code is not obviously released.
- **Paper LIBERO averages:** VTA 98.6, Decoupled 98.0, Joint 97.6, ATV 96.8. Long: VTA 97.8, Decoupled 97.0, Joint 96.6. The video_noisy_to_action / action_noisy_to_video results are **not reported**. **No OOD benchmarks** (LIBERO-Plus etc.); issue #35 asks for exactly this and is unanswered.
- **Real bimanual:** VTA 92.1, Joint 91.9.
- **IDM transfer (LIBERO-90 held-out):** local-context IDM trained on CF + demo data reaches 84.0 versus 47.0 for full-context. Full-context IDM learns shortcuts from text and history.

### 1.9 Issues and pain points
- Only 2 issues: #23 "what resources are required (8×V100 32G?)" and #35 "OOD results for VTA/ATV/Joint/Decoupled", both unanswered.
- No policy checkpoints yet.
- Compute is heavy: 4×48 GB for LIBERO even at 128×256.
- The backbone depends on the LingBot-VA asset format.
- AGPL license.
- The config system is powerful but verbose: many "managed override keys" and static validation rules (`configs/static_validation_rules.py`). The learning curve is steep.

### 1.10 Copy / avoid
- **Copy (ideas):**
  1. A single representation-neutral visibility predicate driving both flex and dense backends.
  2. Program vs architecture separation, with experiment YAMLs differing in one line.
  3. Stage resolution plus attention-dependency-closure output pruning, which gives a principled "drop future video at test time" for *any* program where it is legal, and refuses it where it isn't.
  4. Clean/noisy dual copies with `noise_id` / `block_id` metadata.
  5. History action K/V off by default.
  6. Rank-0-broadcast augmentation decisions under FSDP.
  7. Observed-vs-speculative history discipline in rollout.
  8. Per-chunk proprio aligned to the previous boundary.
  9. Provenance envelopes.
- **Avoid:**
  1. Dense SDPA masks at inference (O(L²) memory and no flash kernels).
  2. No persistent KV cache.
  3. The tight coupling to LingBot-VA weight format.
  4. Contract-heavy indirection for a small team.
  5. No partial-denoise or σ=1 future mode. You'd have to add it, but the stage abstraction makes that easy.
## 2. Faster-WAM (hustvl) — "Efficient Inference-Time Future Conditioning for Robust WAMs"

- **Paper:** arXiv 2608.04404 (HUST / Horizon / D-Robotics, Aug 2026).
- **Code:** https://github.com/hustvl/FasterWAM → `repos/FasterWAM` (commit 8366781, 2026-08-31).
- **License:** **Apache-2.0** in the repo, but the HF card says MIT. Mismatch. It is a fork of FastWAM (MIT).
- **Checkpoints:** HF `hustvl/FasterWAM`: `libero/step_021700.pt` (LIBERO + LIBERO-Plus) and `robotwin/step_029355.pt`, plus `dataset_stats.json`. No real-robot checkpoint.
- **Released code:** full training, eval for LIBERO / LIBERO-Plus / RoboTwin2, and a latency benchmark. Real-robot (Piper) code is not released.
- **Fork base:** forked from an **older** FastWAM snapshot. The current FastWAM has torch.compile / cudagraph inference that FasterWAM lacks, so a naive diff shows phantom "removals".
- **Baselines in-repo:** `configs/model/{fastwam,jointwam,fasterwam}.yaml`, in a class hierarchy `FasterWAM(JointWAM(FastWAM))` (`fasterwam.py`, `jointwam.py`). These are the authors' own controlled re-implementations on one recipe.
- **Data:** reuses FastWAM's preprocessed `yuanty/LIBERO-fastwam` and `yuanty/robotwin2.0-fastwam`.

### 2.1 Architecture (VERIFIED)
- **Backbone:** Wan2.2-TI2V-5B (30 layers, 3072 hidden, 24×128 heads, 48-channel VAE), loaded by `helpers/loader.py:load_wan22_ti2v_5b_components`.
  - `seperated_timestep=true` with `fuse_vae_embedding_in_latents=true`: per-token timesteps, with frame 0 forced to t=0 (`wan_video_dit.py:pre_dit` ~L537-547).
  - T5 text, `tokenizer_max_len=128`.
  - The whole MoT (video and action) is fine-tuned along with the proprio encoder. VAE and T5 are frozen.
- **Action expert `SparseActionDiT`** (`sparse_action_dit.py`): 30 layers, hidden 1024, ffn 4096, about 0.55B parameters (INFERRED arithmetic; FastWAM's dense expert is about 1B).
  - **Condition layers `[0,4,8,12,16,20,24,28]`** (`DEFAULT_SPARSE_MOT_CONDITION_LAYERS`) are full DiT blocks with 24×128 heads and q/k/v 1024→3072, so they share attention with video, plus text/proprio cross-attention.
  - **The other 22 layers** are `ActionOnlyDiTBlock` (8 heads × 128, self-attention + FFN, no cross-attention).
- **Init:** `scripts/preprocess_sparse_action_dit_backbone.py` linearly interpolates the Wan weights and applies alpha-scale √(d_src/d_tgt). This is the FastWAM recipe.
- **Interval KV-Fusion** (`sparse_mot.py:_fuse_video_kv` L182-211):
  - At condition layer j_m, action attends to a softmax-weighted sum of the video K/V from all video layers in (j_{m−1}, j_m].
  - The learnable logits start at −6 except the current layer (0).
  - Video layer 29 is never read by action.
  - The fused K/V is concatenated with the action K/V.
  - Video K carries 3D RoPE while action carries 1D RoPE; the mixed RoPE spaces are inherited from FastWAM.
- **Proprio:** `Linear(proprio_dim, 4096)` produces one token appended to the T5 context, and both experts cross-attend to it. Only `proprio[:,0]` is used.

### 2.2 The key mechanism: "sparse future conditioning" at inference (VERIFIED, re-checked by me)
- **Code path:** `JointWAM.infer_action_one_pass_future_cache` (`jointwam.py` L263-426) → `SparseMoT.prefill_video_cache` (`sparse_mot.py` L494-569) → loop over `FastWAM._predict_action_noise_with_cache` → `SparseMoT.forward_action_with_video_cache`. It is selected by `default_action_infer_mode: one_pass_future_cache`.
- **Video setup:**
  - The video latent is 9 latent frames (1 current + 8 future; 33 raw frames).
  - All 9 are `randn`, then frame 0 is overwritten with the clean VAE latent of the current observation.
  - `timestep_video = infer_timesteps_video[0]`. `build_inference_schedule` uses `u = linspace(1, 0)` and `φ(1) = 1`, so this is **t = 1000 (σ = 1, pure noise)**.
- **One pass, no imagination:** **One video-only forward pass with every future token at pure Gaussian noise.** There is no video ODE step and no VAE decode. The only frame carrying information is the clean frame 0. The "future representation" is simply the video DiT's activations on [clean current frame + pure-noise future slots].
- **Caching:** the interval-fused K/V at the 8 condition layers are cached. Then 10 action Euler steps (shift 5) run with action Q over [cached video K/V ; action K/V]. The video expert never runs again.
- **Runtime extras:** no CFG, no compile, no CUDA graphs.

**How the three in-repo baselines differ:**

| Model | Action's view of video | Inference |
|---|---|---|
| Fast-WAM | Only the first-frame tokens (`fastwam.py:_build_mot_attention_mask` L454-470). Future tokens are dropped at test time. | Prefill K/V from the first frame alone, then 10 action steps |
| Joint-WAM | All video at all 30 layers | 10 joint steps re-running both experts |
| Faster-WAM | All video tokens, but only at the 8 condition layers | One σ=1 video pass, cached, reused for all action steps |

### 2.3 Training (VERIFIED) — no train/test matching
- `FasterWAM`/`JointWAM` do not override `FastWAM.training_loss` (`fastwam.py` L527-650).
- τ_v and τ_a are **independent** per sample, with σ = 5u/(1+4u). There is no fixed σ_v=1 training, no future-token dropout and no stop-grad. Action loss back-propagates into the video K/V.
- The shift-5 distribution puts about 36% of samples at σ_v > 0.9 (INFERRED arithmetic). That is probably why σ=1 at test time isn't catastrophically out of distribution.
- **Gotcha:** the Gaussian-bump loss weight `exp(−2((t−500)/1000)²) − y_min` is **exactly 0 at t=1000**. The video loss is never supervised at the very noise level used at inference. Simple-WAM explicitly fixes this (§7.1).
- **Loss:** λ_v = λ_a = 1. Flow target is noise − x0. Frame 0 is excluded from the video loss. Pad masks apply.
- **Mask:** dense boolean `[S,S]` masks passed to `F.scaled_dot_product_attention` (the function is named `flash_attention` but isn't flash). One mask per layer.
- **Visibility:**
  - First frame sees only itself (`first_frame_causal`).
  - Future video sees first frame + future, bidirectionally.
  - **Video never sees action**, which is what makes the video cache action-independent.
  - Action sees all video (condition layers only), action and text.
- **No multi-frame history** and no history noise augmentation.
- **Multi-view:** camera tiling into one image. LIBERO uses 2 views (224×448); RoboTwin uses 3 views (384×320).
- **Data and caching:** 32 actions per sample, min/max normalization. T5 embeddings are precomputed. **VAE latents are encoded online every step** (no latent cache).
- **Training setup:** Accelerate + DeepSpeed ZeRO-1, bf16, AdamW lr 1e-4 cosine, wd 1e-2, batch 16/GPU.
- **Compute (PAPER):** LIBERO on 8×A800 (global batch 128). RoboTwin and real on 32×A800 (global batch 1024 / 512).

### 2.4 Results and ablations (PAPER-ONLY)

| Model | LIBERO | RoboTwin2 | LIBERO-Plus | Real OOD |
|---|---|---|---|---|
| Faster-WAM | 99.0 | 92.6 | **73.57** | 71.1 |
| Joint-WAM | 98.5 | 90.6 | 66.27 | 55.6 |
| Fast-WAM | 97.6 | 91.9 | 49.14 | 45.6 |

- **Video denoising steps (LIBERO-Plus):** 1 → 73.57, 2 → 73.24, 5 → 70.72, 10 → 68.33. **More imagination hurts OOD.**
- **"Current-only" variant** (future slots removed but the rest kept): 51.00. So the gain needs the extra noisy future slots.
- **Interaction stride:** dense 69.78, stride-2 71.65, **stride-4 73.57**, stride-7 71.05, stride-14 70.05.
- **Component ablations:** no KV-Fusion 69.99; no SparseMoT 69.78.
- The C-O variant and the multi-step video ablation are **not in the code**.
- **Latency (L20, bf16, 10 steps):**
  - Joint 559.8 ms.
  - Fast-WAM 321.0 ms (visual 27.7, action 276.6).
  - Faster-WAM 253.0 ms (visual 43.0, action 192.1).
  - The speedup over Fast-WAM comes from the thin action-only layers, not from caching.
  - `experiments/latency/measure_latency.py` uses random weights.

### 2.5 Eval and reproducibility
- **LIBERO:** `experiments/libero/run_libero_manager.py`, 50 trials, executes 10 of 32 actions.
- **LIBERO-Plus:** `configs/sim_libero_plus.yaml` evaluates **only a 15% random subset of tasks (`task_sample_ratio: 0.15`, seed 42), with 1 trial each**. This is a big caveat on the headline 73.57.
- **RoboTwin:** `experiments/robotwin/fasterwam_policy/deploy_policy.py`.
- **Environments:** a separate uv environment per benchmark. No async serving.
- **Issues:** only 2, both closed: #1 (RoboTwin clean/random settings), #2 (latency method). There is an Ascend port (`ht030406/FasterWAM-NPU`).
- **Copy:**
  - Video never attends to action, which gives a cacheable video K/V.
  - Interval-softmax KV fusion with init near the current layer.
  - Thin action-only layers between condition layers.
  - Width-interpolated action-expert init.
  - Three baselines under one class hierarchy.
- **Avoid:**
  - Mismatch between random τ_v in training and fixed σ=1 at test.
  - A video loss weight of 0 at σ=1.
  - Dense SDPA masks.
  - Online VAE encoding.
  - Mixed 3D/1D RoPE.
  - The 15%-subset OOD eval.

### 2.6 The *other* "Faster-WAM" (arXiv 2608.02365, "Do WAMs Need Deep Action Modules?", attributed to Huawei Noah's Ark)
- **Claim:** a 1-layer action head on a full-depth video backbone. 32-step chunk in 66.5 ms vs 211.7 ms for Fast-WAM. LIBERO 98.50, RoboTwin 89.17, LIBERO-Plus 75.0, with no embodied pretraining.
- **Code appears to be** https://github.com/TeamFasterwam/FasterWAM (0 stars, PolyForm Noncommercial 1.0.0, built on FastWAM). The README describes:
  - a "Dock of Transformers" single-layer action expert;
  - Lite KV-Fusion (a learned per-head mixture of all video layers' K/V);
  - language and proprio conditioning only the video expert;
  - "Retracted 1D-RoPE", which strips 3D RoPE from the video keys and re-applies 1D.
- Only the README was read; affiliation is unconfirmed (INFERRED). **Not cloned.**
## 3. Efficient-WAM — "A 1B-Parameter WAM with Low-Cost Future Imagination"

- **Paper and code:** arXiv 2606.10040 (PKU-led). https://github.com/jiajun613/Efficient-WAM → `repos/Efficient-WAM` (5851bae, 2026-08-27).
- **License:** **Apache-2.0**.
- **Released (VERIFIED):**
  - Full 3-stage training code, including the **compact-expert distillation**: `train/stage{1,2,3}.py`, `train/video_action_trainer.py`, `scripts/train.sh`.
  - RoboTwin conversion and offline latent packing: `data/robotwin2/*`, `scripts/robotwin/build_train_dataset.py`.
  - PCA prep: `scripts/robotwin/prepare_stage1_pca.py`.
  - RoboTwin eval policy: `inference/robotwin/EfficientWAM/`.
  - Real-robot template: `inference/real/`.
  - Checkpoint: HF `jiajun0613/Efficient-WAM_RoboTwin`.
  - **No LIBERO.**

### 3.1 Compact video expert (VERIFIED)
- **Size:** Wan2.2-TI2V-5B (30L / 3072 / 24 heads / ffn 14336) is reduced to **12L / 2048 / 16 heads / ffn 8192**. That is about 0.8B for video plus about 0.2B for action (PAPER).
- **Slicing** (`models/wan_model.py:_build_structured_sliced_wan_state_dict`):
  - Depth: teacher layers `[1,2,4,6,8,11,14,17,20,23,26,30]` (`configs/robotwin/stage1_video_distill.yaml`).
  - Width: evenly spaced **head groups** (16 of 24, `_select_head_group_indices`) and FFN neurons (`_select_ffn_indices`).
  - Embeddings, time_projection rows, head and modulation are sliced consistently.
- **Init ablation (PAPER):** random init gives 69/68, sliced 82/81, sliced + distilled 87/86.
- **Stage-1 distillation** (`models/stage1_distill_teacher.py`, `stage1_distill_heads.py`):
  - The frozen 5B teacher sees the *same multiscale input*, a layout it was never trained on (INFERRED).
  - **GT flow loss** on future latents.
  - **Hidden loss:** 1 − cos between a student LN+Linear(2048→256) and a teacher feature projected through a **fixed PCA**. Student layers `[1,3,5,7,9,12]` map to teacher `[1,4,8,14,20,30]`.
  - **Motion loss:** cosine on frame-pooled temporal differences.
  - λ_hidden and λ_motion step through 0.2 → 0.1 → 0, so training ends on pure GT loss.
  - "sigma_aware" Gaussian-mixture timestep sampler plus σ-gated loss weights.
  - 80k steps, lr 5e-5, batch 16×8.

### 3.2 Action expert and attention (VERIFIED)
- **Action expert** (`models/action_expert.py`, `models/small_wam.py`): 12 layers (1:1 with video), width 768, ffn 3072, its own AdaLN, time embedding and FFN.
  - A per-head `wan_action_qkv[3,16,768,128]` maps action tokens into the Wan head space; RMSNorm on q/k; `wan_action_o` 2048→768.
  - **No RoPE on action**, only a sinusoidal absolute position embedding.
  - Tokens: 1 state + 16 noisy actions + 4 registers = 21.
  - Text conditions only the video stream.
- **Attention:** `SmallWAMActionModel._joint_attention` concatenates [cond video | future video | action] and calls Wan `flash_attention` with only `k_lens`. **There is no mask: everything is fully bidirectional.**
  - Video also sees the noisy actions.
  - No causal chunking, no history, no cross-chunk KV cache.
- **Multiscale layout** (`prepare_multiscale_video_tokens`, `train_dataset_packer.py`):

  | Part | Pixels | Latent | Tokens |
  |---|---|---|---|
  | Current frame (condition) | 384×320, T-layout of 3 cams (`data/common/image_composition.py`) | 24×20 | **120** |
  | 8 future frames | 192×160, encoded with a low-res copy of frame 0, first latent dropped | 2 latents × 6×5 | **60** (vs 240 at full resolution) |

  - Total is about 201 tokens.
  - RoPE restarts at index 0 for both grids, and low-res indices are not rescaled. Treat this as a quirk.
- **Timesteps and loss:**
  - Independent uniform timesteps over the shift-5 grid for video and action.
  - The scalar `video_t` is broadcast over **all** video tokens, including the clean condition tokens. This differs from TI2V's t=0 first frame.
  - Loss = action MSE + **0.01** × video MSE.
- **Training stages:**
  - Stage 2: video frozen, lr 5e-5.
  - Stage 3: joint, action lr 5e-5 / video lr 1e-5.
  - 80k steps per stage, AdamW wd 1e-3, cosine, Accelerate + DeepSpeed ZeRO 0/1/2.

### 3.3 Inference: asymmetric denoising (VERIFIED)
- **Code:** `inference/robotwin/EfficientWAM/runner.py:_sample_action_chunk`, `deploy_policy.yml`.
- **Steps:** 10 action steps; `video_refresh_steps: [0,1]` gives **2 video steps** (σ 1.0 → 0.833 → 0).
  - Steps 0–1 are joint forwards that also store each layer's video K/V. These already carry action influence, because the mask is bidirectional.
  - Steps 2–9 use `forward_action_with_video_cache`, with action queries over [cached video K/V | action K/V].
  - **The cached K/V come from the σ≈0.833 video forward.** The final σ=0 video is decoded only for visualization and never fed to the action (CODE + INFERRED).
- **Step sweep (PAPER, [video, action] steps):** [10,10] 87.1; [2,10] 86.3; [1,10] 79.3; [2,2] 84.1; [1,1] 77.2.
  - Latency: [2,10] 139 ms vs [10,10] 430 ms on A800.
  - Efficient-WAM-RT: 98 ms per 16-action chunk on an RTX 4090.
- **Dropping the future ("FastMask", PAPER):** 86.7/85.7 falls to 65.8/65.6; for WAM-5B, 86.4 → 76.9. **No FastMask code in the repo**, and the model was *not trained* to run without the future, so the 20-point drop confounds "need" with "train/test mismatch".
- **Optional knobs (off by default):** TeaCache, a cosine early-stop for the video branch, action-velocity reuse, and `torch.compile(mode="reduce-overhead")` (CUDA graphs) on the action-cache path.
- **Execution:** all 16 actions run open-loop.
- **Caching:** VAE latents and T5 are pre-packed into shards; T5 is cached per instruction at inference.
- **Cost (issue #1):** 8×A800, batch 16×8, 80k steps per stage. With the latent cache (1–2 TB), Stages 1/2/3 take 11/8/8 h; without it, about 16/12/12 h.
- **Results (PAPER):** RoboTwin2 86.7/85.7 (RT 83.1/82.0) vs Fast-WAM 91.9/91.8. Real robot (Astribot S1 + UMI towel): RT 65.0 vs Motus 64.0 and π0.5 60.0.
- **Issue #2 (RGB/BGR):** a double swap compensates for RoboTwin's HDF5 encoding. Don't "fix" `robotwin_converter.py` L369.
- **Copy:**
  - Head/FFN structured slicing plus PCA-anchored feature distillation, as a cheap small Wan.
  - Low-resolution future latents with a high-resolution current frame.
  - `video_refresh_steps` as an explicit test-time knob, **which is ideal for the imagination-vs-representation sweep**.
  - Video-K/V caching for action-only steps.
- **Avoid:**
  - RoPE restarting per grid.
  - Noisy-t AdaLN on clean condition tokens.
  - Fully bidirectional masks, which entangle video features with noisy actions.
  - No history.
  - Placeholder paths in configs.

## 4. Flash-WAM — "Modality-Aware Distillation for WAMs"

- **Paper and code:** arXiv 2606.05254 (Northwestern). https://github.com/NU-World-Model-Embodied-AI/Flash-WAM → `repos/Flash-WAM` (5b8df13, 2026-06-30).
- **License:** **CC BY-NC 4.0** for Flash-WAM code; the bundled `wan_va/` stays Apache-2.0. Non-commercial.
- **Released:**
  - Distillation code (`distillation/`) with LCM ablation modes.
  - A copy of the LingBot-VA model and dataset code.
  - Distilled RoboTwin checkpoint: HF `NU-World-Model-Embodied-AI/FlashWAM-RoboTwin`.
- **Not released:**
  - **No inference server or train script.** `diff -rq` vs `repos/lingbot-va` shows `wan_va_server.py`, `train.py`, `evaluation/` and the LIBERO/Franka configs removed. You need LingBot-VA's server.
  - No G1 / LIBERO weights (issue #2).

### 4.1 Model (VERIFIED, inherited from LingBot-VA)
- **Backbone:** `WanTransformer3DModel` (Wan2.2-5B size). **One shared set of blocks** for video and action, i.e. a shared-DiT, not MoT. Action has only `action_embedder` (Linear 30→3072), `condition_embedder_action` and `action_proj_out`.
- **RoboTwin setup** (`configs/va_robotwin_cfg.py`): 3 cameras encoded separately and tiled T-shape in latent space; 256×320; chunk = 2 latent frames; 16 actions per latent frame; 30-D action (14 used); quantile normalization.
- **Mask:** FlexAttention block mask (`FlexAttnFunc._get_mask_mod`) over [noisy video | clean video | noisy action | clean action]. Frame ids: video chunk c → 2c, action → 2c+1.
  - **clean → clean:** frame_id ≤.
  - **noisy → clean:** strictly earlier. Noisy action at c therefore sees the **clean GT video of chunk c** (inverse-dynamics teacher forcing).
  - **noisy → noisy:** same frame_id only, so noisy video and noisy action never see each other.
  - Window of 72 frame ids.
- **New `fdm` flag** (`modules/model.py`): shifts action frame_id to 2c−1 so video sees the clean current-chunk action. Unused by the distillation.
- **Other changes:** the `np.clip(action, ±1.5)` was removed.
- **Timesteps:** independent per-latent-frame uniform indices; video shift 5, action shift 1.
  - The teacher was trained with `noisy_cond_prob=0.5` (`lingbot-va/wan_va/train.py:229`).
  - The distillation sets it to **0.0** and `cfg_prob=0`.

### 4.2 Distillation (VERIFIED, `distillation/step.py`, `consistency.py`)
- **Consistency functions,** with x̂₀ = x_σ − σ·v:

  | Stream | Parametrization | Formula |
  |---|---|---|
  | Video | VP / Karras | f_v = c_skip·x_σ + c_out·x̂₀, c_skip = σ_d²/(σ²+σ_d²), c_out = σσ_d/√(σ²+σ_d²), σ_d = 0.5, flow σ ∈ [0,1] used directly (at σ=1: c_skip 0.2, c_out 0.447) |
  | Action (`action_distill_mode="x0"`, "linear scaling") | x₀ estimate | f_a = x_σ − σ·v, which is trivially consistent with Euler inference |

  - Paper rationale: under LCM, |b(σ)| ≈ σ² near 0, which starves the low-σ action signal.
- **Models:** teacher, online student and EMA target are all full FSDP2 copies, i.e. **three 5B models**.
  - The student's master weights are **bf16**, with fp32 gradient reduction.
  - EMA decay is 0.995, also bf16.
- **Timestep pairs:** start = sampled index; end = index + 500 (k = 1000/num_ddim_timesteps), clamped at 999. Issue #3: about 50% collapse onto 999, and the stride is in index space, not σ space.
- **Teacher target:** one Euler step with CFG on video only, w ∼ U[2,10]. **CFG is absorbed**, so inference must use `GUIDANCE_SCALE=1`.
- **Loss:** Huber with c = 1e-3. L = L_v + L_a + **0.01·L_FM-action** in `flashwam` mode. That regularizer is *not* in paper Eq. 8.
- **Optimization:** lr 5e-6, batch 1 × accumulation 8 × 4 GPUs. The paper uses 2k steps, about 24 h on 4×H100.
- **Ablation caveat:** `DISTILL_MODE=joint` ("naive joint LCM") uses the global `action_distill_mode="x0"`, so the paper's naive ablation is not reproducible as described without editing `config.py`. There is also an undocumented `action` mode.

### 4.3 Inference (CODE in the lingbot-va server + issues)
- **Sequence per chunk:** N_v video Euler steps → an extra t=0 forward with `update_cache=1` writing the predicted-video K/V → N_a action steps → a t=0 cache pass. After execution, `compute_kv_cache` replaces the predicted video with real-observation K/V (autoregressive, closed loop).
- **Pass count:** "1v/1a" is about 4 transformer passes, plus 2 cache passes per chunk (INFERRED).
- **Train/inference mismatch:** inference is plain Euler, while c_skip/c_out are train-only (author, issue #7). Video training and inference therefore mismatch.
- **Checkpoint gotcha:** the released checkpoint at default CFG 5 gives 11.75/29.75% instead of 73.5/63.25 (issue #7).
- **Results (PAPER):**
  - Teacher (25v/50a) takes 8.1 s per chunk on an L40S; 1v/1a takes 347 ms (23×).
  - RoboTwin: teacher 91.25; 1v/2a 85.54; 1v/1a 81.41; naive joint LCM 23.97; video-only distillation 78.79.
  - LIBERO: 98.6 → 96.05 / 95.1.
  - G1: 60.0 vs 66.7.
  - LIBERO-Plus-Long (issue #9): about 74 vs teacher 75–78.
- **Relevance:** action is conditioned on an **explicit, fully denoised imagined video** (VTA-like). Users report 1 video step gives about 12% vs about 74% for 2 steps, with the CFG misconfiguration in play. So in this design action quality really does depend on the imagined video. This contrasts with Faster-WAM / Simple-WAM, where σ=1 suffices. The difference is consistent with **training-time visibility**: LingBot-VA's action trains on *clean GT* video, so it expects clean video at test time.
- **Copy:**
  - Pick the consistency parametrization per modality by noise regime; the linear x₀ form for action.
  - Absorb CFG during distillation.
  - The `fdm` frame-id toggle as a dynamics/IDM switch.
- **Avoid:**
  - Video train/inference mismatch.
  - Index-space stride with clamp collapse.
  - bf16 master weights and EMA.
  - Three full model copies.
  - Silent paper/code divergence.
  - Shipping without a server.
## 5. AHA-WAM — "Asynchronous Horizon-Adaptive WAM with Observation-Guided Context Routing"

- **Paper and code:** arXiv 2606.09811. https://github.com/serene-sivy/AHA-WAM → `repos/AHA-WAM` (471b981, 2026-07-24).
- **License:** **MIT**.
- **Released (VERIFIED):**
  - Full training: Hydra + accelerate / DeepSpeed ZeRO-1/2, `scripts/train_zero{1,2}.sh`.
  - RoboTwin eval: `experiments/robotwin/run_robotwin_manager.py`.
  - ODE-distillation ("Flash") training: `src/ahawam/models/wan22/distill/*`.
  - Deploy server and client: `deploy/`.
  - Checkpoints: `SereneC/AHA-WAM-RoboTwin2.0`, and `SereneC/AHA-WAM-Pretrained`, which holds AHA-WAM *and* a Fast-WAM reproduction, each 45k steps on a RoboCOIN subset (24.6k trajectories, about 165 h).
- **Not released (issues #4, #6):** the TensorRT + CUDA-graph production stack behind the headline 41.37 ms / 24 Hz. The public eager path is about 415.77 ms per chunk.
- **Lineage:** fork of an older Fast-WAM; `src/fastwam` was renamed to `src/ahawam`. The IDM/joint variants and LIBERO were removed.

### 5.1 Architecture and visibility (VERIFIED)
- **Video expert:** Wan2.2-TI2V-5B with a `per_frame_causal` video mask, `seperated_timestep`, and the TI2V fused first frame (`configs/model/ahawam.yaml`).
- **Action expert:** FastWAM-style `ActionDiT`, 1024 hidden, 30 layers with 24×128 attention width, interpolation init.
- **Parameter counts (PAPER):** 4.99B video + 1.02B action + **1.22B routing/memory** = 7.23B.
- **Key finding:** `AHAWAMChunkBase._build_mot_attention_mask` sets `mask[action, :first_frame_tokens]=True` only. **Action never attends to future video tokens, in training or inference.** Future video is purely an auxiliary loss on frames 1..T, which makes this a stricter Fast-WAM. Because the video mask is per-frame causal, the first-frame K/V depend only on history + current frame.
- **Slow planner at inference** (`AHAWAM.prefill_video`): **one video forward on the current frame at t=0**. There are **no future latents and no denoising** at all.
  - Rolling memory: up to `num_history_frames=6` past prefills' K/V are kept (`self._history_kv_entries`) and prepended (`prefill_video_cache_with_prefix`).
  - Sample-global temporal RoPE ids (stride 8).
  - In training, history frames are spaced 64 steps apart, VAE-encoded and prefilled under `torch.no_grad`, then detached.
  - **Train/test spacing mismatch (INFERRED):** eval prefills every 2 chunks (32 steps), advancing RoPE by 4 rather than 8 per entry.
- **OVCR** (observation-guided context routing; `mot.py:LayerwiseChunkKVCacheEditor`, `ahawam_chunk_base.py:MultiQueryChunkObsEncoder`), once per 16-step chunk:
  1. The chunk-start image is VAE-encoded and turned into tokens by an MLP (48→4096), plus a proprio token.
  2. 32 learned queries cross-attend to these tokens.
  3. Per layer, the queries attend to the cached first-frame planner K, first-frame tokens attend back, and an MLP outputs ΔK, ΔV (zero-initialized).
  4. Update: `K̃ = K + sigmoid(g_l)·ΔK`, with g initialized to −4.
  5. The action chunk attends to [K̃, Ṽ ; own chunk K/V].
  6. Chunks are block-diagonal. Cross-attention uses text + current-chunk proprio only.
  7. In training, the query image is the GT frame at i·16.
- **"Horizon-adaptive"** is not online horizon selection. It means `max_action_offset=15`: the action window is shifted by a random δ ∈ [0,15] relative to the planner frame, so the executor tolerates stale context (`configs/task/robotwin_ahawam_offset.yaml`). The released checkpoint is the *non-offset* config, but `configs/deploy.yml` defaults to the offset task.
- **Ablations (PAPER):** naive async 88.6 → +KV memory 91.0 → +OVCR 91.47 → full model 92.80.

### 5.2 Training, inference and deploy (VERIFIED unless noted)
- **Timesteps:** video uses one t per sample (uniform → shift 5, FastWAM bump weighting; the paper says logit-normal). Action uses `per_chunk`, an independent t per 16-step chunk.
- **Loss and augmentation:** λ_v = λ_a = 1. No history noise augmentation.
- **Attention implementation:** dense SDPA boolean masks everywhere. RoPE was rewritten in real arithmetic for Inductor.
- **Multi-view:** 3 cameras tiled to 384×320. The real robot uses the front camera only (issue #8).
- **Caching:** precomputed T5; optional video-latent cache (`base_wam._load_or_compute_video_latents`).
- **Deploy:**
  - `deploy/server/async_runtime.py`: one GPU thread with a priority loop (action before prefill); `StateBuffer` versions the KV state and rejects requests older than 500 ms.
  - Dual-GPU mode moves the **KV cache through CPU via pickled multiprocessing queues**. Expensive. TCP pickle transport.
- **AHA-WAM-Flash** (`distill/ahawam_ode.py`, `ahawam_student.py`):
  - ODE distillation of the action expert only; video state under `no_grad`.
  - Teacher: 16-step rollout capturing states at {0,1,2,4,8,12,16}. The student regresses the final x₀ from a random anchor.
  - lr 2e-5, global batch 512.
  - The config default is 1 step; the paper says 2.
  - Result (PAPER): 17.56 ms per chunk (57 Hz), RoboTwin 90.20 vs 92.80.
- **Compute (issue #5):** 4–5 days on 8×H200, about 1000 GPU-h for the final checkpoint (27.5k trajectories).
- **Results:** RoboTwin2 92.80. Real (Piper, 4 tasks) 78.3 vs Fast-WAM 68.3 and π0.5 76.7.
- **Pain points:**
  - Unreproducible latency (#4, #6).
  - NaN under DeepSpeed + bf16 in the history-KV path; the maintainer suggests DDP (#7).
  - 0.7 step/s for one user.
  - Missing real-robot stats (#10).
  - Paper/code mismatches.
- **Copy:**
  - Zero-initialized, gated per-layer K/V editing to refresh a stale cache from a new observation without rerunning the video DiT.
  - Phase-offset augmentation for planner staleness.
  - Clean-frame-only action visibility.
  - Sample-global RoPE for memory.
  - Staleness-versioned state buffer.
- **Avoid:**
  - Block-diagonal chunks.
  - A 1.22B router.
  - CPU-pickled KV transfer.
  - Benchmarking on an unreleased stack.
  - History spacing mismatch.

## 6. Streaming-WAM — "Action-Conditioned WAM for Asynchronous Robot Manipulation"

- **Paper and code:** arXiv 2609.28927 (SJTU DENG Lab). https://github.com/SJTU-DENG-Lab/Streaming-WAM → `repos/Streaming-WAM` (ff36d6e, 2026-10-10).
- **License:** **Apache-2.0**.
- **Code structure:** a **clean re-implementation**, not a FastWAM fork.
  - `streamingwam/backbone/wan22.py` (about 2.3k lines) plus a Cosmos-Predict2 adapter.
  - Checkpoint converters for FastWAM and StarWAM formats (`checkpointing/{fastwam,starwam}_format.py`).
  - A test suite.
- **Checkpoints:** HF `SJTU-DENG-Lab/Streaming-WAM`, **LIBERO only** (`joint-cd/`, `ac-stream/`). RoboTwin and RoboCasa checkpoints are requested (#3).
- **Training code is partial (VERIFIED):**
  - Released: standard joint flow-matching training for MoT / Shared-DiT / feature-conditioned variants (`wam/mot_wam.py:training_step`, accelerate + ZeRO-2).
  - **Not released:** Stage-1/2 action-conditioned training and the consistency-distillation (CD) training. `ACStreamingWAM` overrides only `infer_action`, so the slot encoder / condition stream would never be trained by the released code.
  - Despite the README's ✅ for training code.

### 6.1 Mechanism (VERIFIED: `wam/ac_stream_wam.py`, `modules/ac_stream.py`, `inference/ac_stream.py`)
- **Streams:** 3-stream MoT. Video is Wan2.2-5B; policy and condition streams share the *same* ActionDiT weights (hidden 1024).
- **Fixed, validated geometry:** H=32, delay d=8, stride 16, 3 latents z0/z1/z2, 16 condition slots, batch 1, fixed image size.
- **Committed actions are injected in two ways:**
  1. **Hard inpainting prefix:** `apply_ac_stream_hard_prefix_` copies the committed 8 actions into policy latents 0..7 with **per-token t=0**, and clamps them back after the forward.
  2. **Condition stream:** 16 slots aligned to z1's span (8 committed + 8 unknown). They are encoded at t=0 with a learned known/unknown embedding (`ACStreamSlotEncoder`). z1 queries get a **separate attention over condition K/V with its own softmax**, summed into the z1 output. This is disabled at cold start. Extending it to z2 cost −1.5 pts (PAPER).
- **RTC-AC is not guidance-style RTC.** It is a hard prefix plus a learned condition stream.
- **Visibility:**
  - Video is first-frame causal and never sees action.
  - The committed prefix sees z0 + prefix only.
  - The remaining action tokens see **everything, including the noisy z1/z2** (LIBERO variant). The RoboTwin variant sees only z0 at cold start.
- **Inference: 1 consistency step** for both video and action, from pure noise. The action reads the future-video hidden states inside the same forward pass, and the decoded video is discarded. So again the future representation is a **σ≈1 single-pass representation**.
- **Quirk:** video and action noise come from identically seeded CPU generators (correlated), inherited from "FastWAM Joint CD".
- **Async controller** (`ACStreamController`):
  1. One `ThreadPoolExecutor` worker.
  2. Cold start is blocking.
  3. At cursor 8, the next inference is launched with the commit = current[8:16].
  4. At cursor 16, it blocks (`block_on_miss=True` required), installs the new chunk and skips the shared prefix.
  - The delay is a **fixed 8 steps**, not measured; on a miss the robot holds.
  - The env steps unpaced in sim, so the delay isn't stressed (INFERRED).
  - RoboTwin uses a TCP pickle policy server.
- **Acceleration:** `torch.compile(mode="reduce-overhead", fullgraph=True, dynamic=False)` with CUDA-graph trees, plus static text cross-attention K/V caching (only the proprio token is re-projected), cached masks and schedules (`ACStreamAccelerationRuntime`).
- **Training (released joint stage):**
  - Independent per-sample t_v and t_a (shift 5, bump weight). First latent pinned clean.
  - `action_video_conditioning ∈ {first_frame, full_video}`. **This is a ready-made representation-vs-imagination switch at training time.**
  - Online VAE; cached text. LIBERO uses 2 cameras at 224×448.
- **Unreleased Stage-1/2 recipe (PAPER):**
  - Start from a one-step-CD joint WAM.
  - Stage 1: freeze action, train video on z1/z2.
  - Stage 2: freeze video, train action + 0.1·L_video.
  - Huber losses; demo prefixes stand in for A_c.
  - Order matters: CD before the stages gives 98.35, CD after gives 94.50.
- **Results (PAPER):**
  - LIBERO 98.35 (Joint-CD 98.85, Joint 98.60). Without action conditioning 95.50 (LIBERO-Long −6.6); without the slot encoder 96.35.
  - RoboTwin 91.74 vs Joint 87.0. RoboCasa 75.35.
  - Chunk time: 41 ms on LIBERO (H100) vs Fast-WAM 493 ms and Joint-CD 114 ms. RoboTwin 54.4 ms.
  - Real (5090, 30 Hz): 122.6 ms vs 682 ms; Stamp task 90 s → 38 s.
- **Copy:**
  - Clean committed prefix with per-token t=0 plus a known/unknown slot embedding.
  - Condition only the near-future latent on committed actions, through a switchable branch.
  - Cursor/stride controller with overlap telemetry.
  - Static text-KV caching plus fullgraph compile.
  - Checkpoint-format adapters.
- **Avoid:**
  - Hard-coded geometry.
  - Fixed delay with block-on-miss.
  - Correlated noise seeds.
  - Partial training release labelled complete.
## 7. Other notable 2026 WAM codebases found while searching

### 7.1 Directly relevant to the representation-vs-imagination ablation (cloned)
- **Simple-WAM:** "What Makes World Action Models Generalize? An Empirical Study of Test-Time Future Modeling" (Tsinghua LeapLab, arXiv 2609.34981). https://github.com/LeapLabTHU/Simple-WAM → `repos/Simple-WAM`. MIT (FastWAM-derived). Checkpoints on HF `rpzhou/Simple-WAM` plus a precompute-cache dataset.
  - **Claim (PAPER abstract):** with matched backbone, data and compute, "Latent WAMs" (no future at test time) match "Explicit WAMs" in-distribution but lose OOD, few-shot and task-generalization benefits. The gap comes "almost entirely from the first denoising step": *"the benefit comes from preparing the future, not generating it."*
  - **What Simple-WAM does:** one forward pass on **fully-noised** future tokens, with the training noise schedule changed to match.
  - **Training side (VERIFIED, `src/simplewam/models/wan22/fastwam.py` ~L679-760; `configs/model/simplewam.yaml`):**
    - `video_training_noise_mode ∈ {sampled, mixed, full}`. Default is `mixed` with `video_full_noise_prob: 0.5`: half of the samples put every future latent at exactly σ=1, with the first frame clean.
    - `video_full_noise_loss_weight: 1.0` explicitly "replaces the scheduler's zero endpoint weight", fixing the Faster-WAM gotcha.
    - `lambda_video: 3.0`, `lambda_action: 1.0`.
  - **Inference side (VERIFIED, `fastwam_joint.py` ~L115-275):** `EVALUATION.freeze_future_video_noise=true` puts frame 0 clean and future slots at their initial noise, with the video timestep fixed at max noise. The video branch is prefetched once into a per-layer K/V cache; then only the action branch runs, with `torch_compile_action`.
  - **Eval:** LIBERO, LIBERO-Plus, RoboTwin (clean + randomized), few-shot (5/10) and task-generalization checkpoints (`_taskgen_*`, `_taskgen_video_*`).
  - **Takeaway:** this is essentially the team's research question, already run on the FastWAM codebase. Read the paper's full tables before designing the study.
- **Flex-π:** "A Multi-Stream WAM with Compute Flexibility" (UW / AI2, arXiv 2608.10860). https://github.com/geyan21/flex-pi → `repos/flex-pi`. MIT.
  - **Model:** 6B MoT on Wan2.2 that co-denoises future RGB, 3D pointmaps (via the Wan VAE), DINOv3 features and actions.
  - **Two per-sample masks (`docs/OVERVIEW.md`, `src/flexpi/models/helpers/flex_joint.py`):**
    - `m_in`: which streams are present as input.
    - `m_out`: which future streams action may *read*. This is a visibility mask, **not a loss mask**; every stream is always denoised and supervised.
  - **Result:** **one checkpoint deploys action-only (VLA, about 60 ms on an RTX 5090) up to full joint (193 ms)**. Action→visual attention is one-way.
  - **HBridge:** stream-private bottom and top 25% of layers, joint attention in the middle 16.
  - **Cross-modality forcing:** removing it costs 21% on RoboTwin (PAPER).
  - **Relevance:** random `m_out` dropout during training is the right way to make the "drop future at test time" arm not out-of-distribution.
  - HF checkpoints: `flexpi-libero` (stream dropout at every p) vs `flexpi-libero-fulljoint-star` (no dropout, always joint).
- **ImageWAM:** "Do WAMs Really Need Video Generation, or Just Image Editing?" (SJTU / Tencent, CoRL 2026, arXiv 2606.19531). https://github.com/yuyangalin/ImageWAM → `repos/ImageWAM`. MIT.
  - WAMs on image-editing backbones: FLUX.2 [klein] 4B/9B, OmniGen2, Ovis-U1 (1.1B).
  - Eval on LIBERO, LIBERO-Plus and RoboTwin.
  - A counterpoint: a single future frame may be enough.

### 7.2 Frameworks / codebases (not cloned; metadata from GitHub)
- **StarWAM:** https://github.com/shaohua-pan/StarWAM (Apache-2.0).
  - Typed-dataclass recipe framework with Wan2.2 and **Cosmos-Predict2** adapters.
  - Families: `mot_wam` (FastWAM/Motus-style), `shared_dit_wam` (DreamZero/LingBot-style) and `feature_conditioned_action_model` (Video-IDM, Mimic-Video, WM4A).
  - LIBERO and RoboTwin recipes (89.5 MoT / 92.6 Shared-DiT). Streaming-WAM ships a StarWAM checkpoint converter.
- **EasyWAM:** https://github.com/OpenMOSS/EasyWAM (custom license).
  - Hydra framework with FlashAttention 2/3/4, LoRA, sparse video decoding, indexed text caches and dynamic batched eval.
  - Benchmarks: LIBERO, LIBERO-Pro, RoboTwin clean/random, RoboCasa365, RoboDojo, VLABench.
  - Has a FLUX.2-Klein backbone across five architectures.
- **NVlabs/LongLive:** https://github.com/NVlabs/LongLive (Apache-2.0). Long-video / world-model / WAM infrastructure: causal AR video with KV-cache streaming. A useful reference for AR rollout.
- **Zero-WAM:** https://github.com/robbyant-research/Zero-WAM (Apache-2.0, Robbyant / LingBot team). In-context WAM from human videos for open-ended task generalization.
- **X-WAM:** https://github.com/sharinka0715/X-WAM (Apache-2.0, arXiv 2604.26694).
  - Unified 4D WAM: video + depth branch made of replicated final DiT blocks.
  - **Asynchronous Noise Sampling:** few steps for action, full steps for video.
  - Post-training code and checkpoints; RoboCasa and RoboTwin.
- **MemoryWAM:** https://github.com/yangsizhe/MemoryWAM (Apache-2.0). Hybrid persistent memory (recent frames + event anchors + gist tokens), O(N) → O(N/d). Mostly a README so far.
- **InternW0-Δ:** https://github.com/InternRobotics/InternW0-Delta. World–action MoT with masked self-attention, "Causal Imprint" queries learning action-relevant future changes, and train-only Track4World 4D distillation. 20k+ hours of open data. HF weights "coming soon".
- **FLUX 3 Action** (Black Forest Labs): https://github.com/black-forest-labs/flux-action (Apache-2.0). Open-weights 7B WAM; separate train / inference-bf16 / inference-fp8 transformer files; DROID and SO-101 checkpoints; LeRobot integration.
- **GigaWorld-Policy:** https://github.com/open-gigaai/giga-world-policy (already in `repos/giga-world-policy`). Action-centred WAM.
- **UniWAM:** https://github.com/UniWAM/UniWAM (Apache-2.0). Unified world-action model.
- **PrismWAM:** https://github.com/THUSI-Lab/PrismWAM. Decoupling state representations in WAMs.
- **FACT:** https://github.com/Bariona/FACT (Apache-2.0, CoRL 2026). Failure-aware causal training for WAMs.
- **Light-WAM:** https://github.com/L1ziang/Light-WAM (CoRL 2026). Wan2.1-1.3B backbone with state-fusion action decoding; FastWAM-based.
- **StreamingWAM (staircase):** https://github.com/renshaojie233/StreamingWAM. Chunk-wise staircase flow matching with a rolling action buffer. A different project from SJTU's Streaming-WAM.
- **RePIC:** https://github.com/H-EmbodVis/RePIC. Training-free reuse of the previous replan's solver trajectory (2.66–2.75× faster Fast-WAM); also for π0.5 and GR00T.
- **CompAct-WAM:** https://github.com/new-being/CompAct-WAM. Compression-centric, built on Efficient-WAM.
- **WAM-Adapter:** https://github.com/ldx825/WAM-Adapter. Adapting video-DiT world representations to actions.
- **CKT-WAM:** https://github.com/YuhuaJiang2002/CKT-WAM. Parameter-efficient context-knowledge transfer between WAMs.
- **Other WAMs:** LiLa-WAM (`teee000/LiLa-WAM`, latent reasoning), RepWAM (`wdrink/RepWAM`, representation visual-action tokenizers), Agentic-WAM (`ZhuoyangLiu2005/agentic-wam`), N0-TWAM (`neoteai/N0-TWAM`, tactile), UNITAS (`DexForce/UNITAS`, 3D-native), ViGAR (`DAGroup-PKU/ViGAR`).
- **Driving and games:** SimWAM, DriveWAM, DriveDreamer-Policy, WA-JEPA, GameWAM.
- **Awesome lists:** `OpenMOSS/Awesome-WAM`, `DravenALG/awesome-vla-wam`, `world-action-models/awesome-world-action-models`, `tanklee0104/awesome-efficient-WAMs`.
