# StarVLA WM4A / VM4A code + released checkpoints (notes, 2026-11-26)

Repo: `ref/starVLA` (= `/private/tmp/claude-501/-Volumes-disk1-project-wam-future/6efca87a-bd8f-4230-8472-f70f1f50810e/scratchpad/ref/starVLA`), branch `starVLA_dev`, HEAD `fcb0075` (2026-11-26).
Paths below are relative to the repo root. HF metadata was fetched from `https://huggingface.co/api/...` (reachable, no mirror needed);
raw dumps are in `scratchpad/hfapi/` (`models/`, `tree/`, `cfg/` = every config.yaml, `readme/`, `small/` = WM4A small files incl. wandb metadata, `trees.txt` = all file lists with sizes).
No weights were downloaded.

---------------------------------------------------------------------------------------------------
## TL;DR for bit-parity reproduction

1. Only **two** WM4A checkpoints are officially released by StarVLA (collection `StarVLA/world-model-to-vla-69f457fd514f83bba441e05f`):
   - `StarVLA/WM4A-CosmoPredict-GR00T-LIBERO-4in1` (rev c62f04bf; `checkpoints/steps_50000_pytorch_model.pt`, 14,272,798,935 B, sha256 ff891646…a108a5): framework `CosmoPredict2GR00T`.
   - `StarVLA/WM4A-Wan2d2-OFT-LIBERO-4in1` (rev 4bdf523c; `checkpoints/steps_60000_pytorch_model.pt`, 25,211,532,540 B, sha256 bb535519…bc80948): framework `WanOFT`.
   - plus a third-party one in the same collection: `JackAILab/StarVLA_WM4A` (CosmoPredict2GR00T, different file/hash, different recipe).
   - Later (2026-09-27) `StarVLA/Wan2.2-5B-PI-SIMPLE` (WanPI on the SIMPLE humanoid benchmark, trained with the separate starVLA-WBC repo).
2. The checkpoints are **full tensor-only state dicts** (backbone T5/UMT5 + VAE + DiT + head). Loading is `torch.load` + `load_state_dict(strict=True)` (`starVLA/model/framework/base_framework.py:301-306`); the Evo-DexBench extension builds the model under `init_empty_weights` and assigns everything from the ckpt, which confirms the backbone weights are inside the ckpt. So the HF base weights are only needed for config/tokenizer.
3. Training code commits (from the ckpts' wandb-metadata.json): Cosmos run `94b25d09207c…` (**not in public history**; run started 2026-04-05 01:37 +0800, between public commits `64c232e` 00:12 and `3d8c224`); Wan run `36f7c1917a…` ("[fix] add adaptive num_frame for Wan2", 2026-04-14) — present on both `starVLA_dev` and `starVLA`.
   Env: torch 2.6.0+cu124 (2.5.1+cu121 also listed), diffusers **0.37.1**, transformers 4.57.0, accelerate 1.5.2, deepspeed 0.16.9, Python 3.10.20, H800 GPUs (Cosmos: 4 GPUs; Wan: 8 GPUs), DeepSpeed ZeRO-2 bf16.
4. Semantics that differ from HEAD and matter for parity:
   - Wan text: released Wan ckpt (36f7c19) used **UMT5 hidden states at padded positions as-is** (non-zero); HEAD zero-pads (commit f8e365e, 2026-08-07; comment in `Wan2.py:186-189` says pre-change ckpts keep the legacy behavior). The stable `starVLA` branch still has the legacy (non-zero-pad) code.
   - Cosmos text: padded T5 positions are never zeroed and the text attention mask is **not** passed to the DiT (`CosmoPredict2.py:148-165, 321-327`) — unlike diffusers' Cosmos2 pipeline which zeroes them. Still the case at HEAD.
   - **Multi-view → "video" frames**: the sample's image list (LIBERO: [primary, wrist]) is stacked along *time* and VAE-encoded as a 2-frame video. The Wan VAE (`AutoencoderKLWan._encode`, diffusers: `iter_ = 1 + (num_frame-1)//4`, first chunk = frame 0 only) produces T_lat = 1 from 2 frames, i.e. **the wrist image is silently discarded**; only the primary (agentview) image reaches the DiT. (Evo-DexBench extension comment: "no camera is discarded by temporal VAE compression" in its fix.)
   - VAE uses `latent_dist.sample()` (stochastic, consumes CUDA RNG) in both training and inference (`Wan2.py:260`, `CosmoPredict2.py:229`).
   - `trainer.freeze_modules` was passed empty → parsed as bool `true` → nothing frozen by the trainer (`trainer_tools.py:211`, `build_param_lr_groups` ignores non-str). So the **video DiT was fully fine-tuned** at the base LR 2.5e-5 in both releases; T5/UMT5 and VAE have `requires_grad_(False)` in the wrapper (and run under no_grad). (Between 0acbf07 and fcb0075 the Wan freeze lines were commented out; not relevant to the released ckpt.)

---------------------------------------------------------------------------------------------------
## Part A — WM4A code

### A.1 Registry / factory
- `starVLA/model/modules/world_model/__init__.py:1-34` `get_world_model(config)`: reads `framework.world_model.base_wm` (falls back to `framework.qwenvl.base_vlm`); substring dispatch: `cosmos-reason2` → `vlm/CosmosReason2` (Qwen3-VL arch, used by `VLM4A/CosmosGR00T.py`, not WM4A), `cosmos-predict2` → `_CosmoPredict2_Interface`, `wan2`/`ti2v` → `_Wan2_Interface`.
- Frameworks register with `@FRAMEWORK_REGISTRY.register("<Name>")`: `CosmoPredict2GR00T`, `CosmoPredict2OFT`, `CosmoPredict2PI`, `WanGR00T`, `WanOFT`, `WanPI`. (`WM4A_OFT.py` mentioned in docs/WM4A.md:56,134 was deleted.)
- Config merge: dataclass defaults merged under YAML (`share_tools.py:186`), then `apply_config_compat` (`share_tools.py:418-520`): `action_horizon = future_action_window_size + 1` (canonical), `diffusion_model_cfg.output_dim ← action_model.hidden_size`, `cross_attention_dim ← qwenvl.vl_hidden_dim` if missing, `action_hidden_dim ← hidden_size`, `past_action_window_size ← 0`.

### A.2 Video models / weights
| | Cosmos-Predict2 (`CosmoPredict2.py`) | Wan2.2 TI2V (`Wan2.py`) |
|---|---|---|
| HF base | `nvidia/Cosmos-Predict2-2B-Video2World` (diffusers layout; Evo pins rev `f50c09f5d8ab…`) | `Wan-AI/Wan2.2-TI2V-5B-Diffusers` (Evo pins rev `b8fff7315c76…`) |
| Components loaded (`from_pretrained`, bf16) | `T5TokenizerFast`, `T5EncoderModel` (dim 1024), `CosmosTransformer3DModel`, `AutoencoderKLWan` (16 ch, /8 spatial, /4 temporal), `FlowMatchEulerDiscreteScheduler` (`:71-85`) | `T5TokenizerFast`, `UMT5EncoderModel` (dim 4096), `WanTransformer3DModel`, `AutoencoderKLWan` (48 ch, /16 spatial, /4 temporal), `UniPCMultistepScheduler` (`:76-96`) |
| DiT | 28 blocks (`transformer_blocks`), hidden 16×128 = **2048** (docstring/README "4096" is wrong) | 30 blocks (`blocks`), hidden 24×128 = **3072** |
| Frozen | `vae`, `text_encoder` `.requires_grad_(False)` (`:94-95`) | same (`:108-109`) |
| Image res for VAE | **320×576** (H×W) hard-coded (`:188`) | **480×832** hard-coded (`:226`) |
| Text | `max_length=512`, `padding="max_length"`, truncation; output `last_hidden_state` [B,512,1024]; padded positions kept; mask returned but unused by DiT | UMT5 [B,512,4096]; HEAD: zero-pad beyond real length (`:186-201`); **released ckpt: no zeroing** (legacy); output cast to bf16 |

### A.3 Frame / image encoding (`_encode_images` / `_encode_images_vae`)
- Each sample's `example["image"]` (list of PIL) is passed to `diffusers.video_processor.VideoProcessor(vae_scale_factor=spatial).preprocess_video(imgs, height, width)` → [1,3,n,H,W] in [-1,1] (resize from the dataloader's 224×224 to 320×576 / 480×832, aspect distorted).
- Two-pass pad/truncate to `num_frames` or batch max with last-frame repetition (`CosmoPredict2.py:190-224`, `Wan2.py:228-257`).
- `vae.encode(video).latent_dist.sample()`; normalization: Cosmos `(z - mean)/std * scheduler.sigma_data` (`:232-244`); Wan `(z - mean) * (1/std)` (`:262-274`).
- Token count for LIBERO (2 views → 1 latent frame): Cosmos 40×72 latent, patch (1,2,2) → **720 tokens**; Wan 30×52, patch 2 → **390 tokens** (assert seq_len ≤ 1024, `Wan2.py:307`).

### A.4 Timestep / sigma
- "Feature extraction at σ≈0": no noise is added; clean latents.
- Cosmos (`CosmoPredict2.py:274-304`): `timestep = zeros(B, long)`; `condition_mask` [B,1,T,H,W] = 1 on the first `(n_cond-1)//4+1` latent frames (all frames for LIBERO); `padding_mask = zeros(1,1,h_lat,w_lat)`; DiT in_channels 16+1(+1 padding) = 18. Note diffusers' Cosmos2 pipeline uses t = σ/(σ+1), so t=0 ↔ σ=0 (clean), consistent; latents not scaled by c_in (c_in=1 at t=0).
- Wan (`Wan2.py:301-312`): TI2V `expand_timesteps` mode → per-token `timestep = zeros(B, seq_len, long)` (all tokens clean).
- No scheduler step is ever used (only in the unused `generate()`).

### A.5 Feature extraction (`forward`)
- Forward hooks on blocks listed in `world_model.extract_layers` (default `[-1]` = last block) capture `output[0]` (`_register_hooks`/`_capture_hook`, Cosmos `:126-146`, Wan `:143-162`). The **full** DiT forward still runs (final norm/proj_out computed and discarded).
- Forward under `torch.autocast("cuda", bf16)` (`Cosmos :320`, `Wan :334`). Block outputs are already [B,N,C]; the 5-D reshape branch is dead code. Returns `_WMOutput(hidden_states=tuple(extracted), loss=None)`.
- PI frameworks register their own hooks on **all** blocks (`WanPI.py:141-159`), so `hidden_states` list = 28 (Cosmos) / 30 (Wan) per-block outputs, in block order.
- **No video loss** anywhere: `_WMOutput.loss=None` with a TODO (`Wan2.py:364`); only `action_loss` is returned. (JackAILab's config has `enable_video_loss: false`, a key absent from this repo.)

### A.6 How features feed the heads (frameworks)
Common: `forward(examples)` → `build_inputs(images, instructions)` → backbone under bf16 autocast → head under `torch.autocast("cuda", dtype=torch.float32)`; `predict_action` does `to_pil_preserve`, optional `resize_images` to `datasets.vla_data.obs_image_size` (null for the LIBERO ckpts) (`WanGR00T.py:190-222`).
Note: under DeepSpeed bf16 the whole module (incl. heads) is bf16; the fp32 autocast region upcasts autocast-eligible ops (linear/matmul) to fp32 (torch ≥2.x CUDA allows fp32 autocast; verify on torch 2.6). GR00T targets are built with `dtype=last_hidden.dtype` (bf16) (`WanGR00T.py:170`).

| Framework | Feature path | Head | Defaults (dataclass) |
|---|---|---|---|
| `CosmoPredict2GR00T` (`CosmoPredict2GR00T.py`) | last block [B,720,2048]; **no projector**: sets `diffusion_model_cfg.cross_attention_dim = 2048` | `GR00T_ActionHeader.FlowmatchingActionHead`: DiT-B (in 768, 12×64), 16 layers, interleaved self-attn (odd blocks), ada_norm, dropout 0.2, output_dim 1024; state_encoder MLP(state_dim→1024→768) if state given; ActionEncoder; 32 learned `future_tokens`; pos-emb (1024); action_decoder MLP(1024→1024→7); loss MSE on velocity `actions - noise`; t ~ (0.999 − clamp(Beta(1.5,1),≤0.999))/0.999, 1000 buckets; batch repeated `repeated_diffusion_steps=8` for the head only; inference 4 Euler steps (t = 0, .25, .5, .75) from randn (`GR00T_ActionHeader.py:195-410`) | action_dim 7, state_dim 7, horizon 8 |
| `WanGR00T` | last block [B,390,3072] → `wm_projector = Linear(3072, 512)` | same head with cross_attention_dim 512 | added in `0acbf07` (after the Wan LIBERO run) |
| `CosmoPredict2OFT` / `WanOFT` | last block → **mean-pool over tokens** → `action_query_proj = Linear(C, chunk·C)` → view [B,8,C] (`WanOFT.py:111-120`) | `MLP_ActionHeader.L1RegressionActionHead` (from openvla-oft): MLPResNet(LN, fc1 C→2C, ReLU, 2× [LN,Linear,ReLU]+res, LN, fc2 2C→7) per chunk step; `nn.L1Loss` (`MLP_ActionHeader.py:12-115`). Wan: fc2 weight (7, 6144) (confirmed by Evo code). State (if present) is discretised into the instruction text: `"<instr> [STATE] <256-bin ids> [ACTION]"` (`share_tools.py:544-559`); LIBERO ckpts had no state. | horizon 8 |
| `CosmoPredict2PI` / `WanPI` | all 28/30 block outputs; Wan: shared `wm_projector Linear(3072, 1024)` applied to every layer; Cosmos: none, `vl_hidden_dim = 2048` | `LayerwiseFM_ActionHeader.LayerwiseFlowmatchingActionHead`: DiT block i cross-attends to WM layer i (`cross_attention_dit.py:288-318`); defaults when unset: num_layers 36, input 2048, 32×64 heads (`LayerwiseFM_ActionHeader.py:189-194`) — the WM PI frameworks do **not** set num_layers, so a YAML must (e.g. SIMPLE ckpt: 30 layers, interleaved → 15 cross + 15 self); LayerwiseFM `sample_time` has **no clamp** (`:281-283`); repeated_diffusion_steps 2; horizon 16 default | |

Config keys used: `framework.name`, `framework.world_model.{base_wm, extract_layers}`, `framework.qwenvl.{base_vlm, vl_hidden_dim, num_vl_layers}` (legacy compat), `framework.action_model.{action_model_type, action_dim, state_dim, action_horizon/future_action_window_size, hidden_size, action_hidden_dim, repeated_diffusion_steps, num_inference_timesteps, num_target_vision_tokens, noise_beta_alpha/beta, noise_s, num_timestep_buckets, add_pos_embed, max_seq_len, diffusion_model_cfg.{cross_attention_dim, num_layers, input_embedding_dim, attention_head_dim, num_attention_heads, interleave_self_attention, norm_type, dropout, final_dropout, output_dim, positional_embeddings}}`, `datasets.vla_data.obs_image_size`, `trainer.{freeze_modules, learning_rate.{base, action_model, wm_projector, …}}`.

### A.7 Training infrastructure relevant to the WM ckpts
- Param groups (`trainer_tools.py:92-148`): one group per `learning_rate.<module>` key that resolves (`qwen_vl_interface` doesn't exist in WM frameworks → ignored); everything else → `base` LR (includes the DiT, `wm_projector`, `action_query_proj`). Frozen-by-requires_grad params are still listed, DeepSpeed ZeRO drops them.
- DeepSpeed (`starVLA/config/deepseeds/ds_config.yaml`): ZeRO-2, bf16, grad clip 1.0; optimizer AdamW β (0.9, 0.95), eps 1e-8, wd 1e-8; `cosine_with_min_lr` (min 1e-6), warmup 5000.
- Checkpoint save: full `state_dict` via `accelerator.get_state_dict` → `torch.save(..._pytorch_model.pt)` (`train_starvla.py:62-65, 282-288`).
- LIBERO data (`examples/simBenchmarks/LIBERO/train_files/data_registry/data_config.py:12-60`): `libero_all` = IPEC `libero_{object,goal,spatial,10}_no_noops_1.0.0_lerobot` equal weight, video keys [primary_image, wrist_image] (PIL `.resize((224,224))`, `gr00t_lerobot/datasets.py:1401-1405`), 7-D action min_max-normalised, 8-step chunk, no state (`include_state` unset). Eval client sends [agentview, wrist] (both flipped `[::-1,::-1]`) at 224×224 (`eval_files/eval_libero.py:145-168`, `model2libero_interface.py:115-128`).

### A.8 docs/WM4A.md claims vs code
- Table says "Wan2.2-T2V 5B"; code uses TI2V-5B. Says VAE latents [B,16,T,H/8,W/8] — Wan is 48 ch /16. Says "7 combinations incl. WM4A_OFT" — file removed. Recommended: CosmoPredict2OFT, bs 16 (OFT)/8 (GR00T), 80k steps, `future_action_window_size 7` (docs/WM4A.md:81-109). `timestep=0` trick, bf16 DiT / fp32 head (docs/WM4A.md:144-156).
- Model cards' "32 target vision tokens are extracted" (Cosmos card) is wrong: those are the head's learned future tokens.

### A.9 VM4A (`starVLA/model/framework/VM4A/`, added in c00b8e1, 2026-07-20; docs/VM4A.md)
- From-scratch visuomotor baselines (no VLM/WM), real-robot (Realman) validated, **no public checkpoints** ("TBD"), no benchmark numbers (docs/model_zoo.md VM4A section).
- `ACT.py` (230 lines): thin wrapper around **LeRobot `ACTPolicy`/`ACTConfig`** (old LeRobot API: `lerobot.constants`, `normalize_inputs`/`unnormalize_outputs` attrs, i.e. LeRobot ≤0.3.x). Defaults `chunk_size 50` (= n_action_steps), `n_obs_steps 1`, action/state dim 8, `image_keys (cam0_rgb, cam1_rgb)`, 224×224, `ResNet18_Weights.IMAGENET1K_V1` (`ACT.py:27-37`). All other ACT hyper-params = LeRobot defaults (CVAE, kl_weight 10, dim_model 512, …). Differences from the original: LeRobot normalizers set to identity (`:97-114`) — StarVLA normalises state/action; **images are fed in [0,1] without ImageNet mean/std** (identity visual normaliser); target = last `chunk_size` actions (`:195`); `action_is_pad` all False; inference under autocast in model dtype; no temporal ensembling.
- `DiffusionPolicy.py` (488 lines) + `_dp_vendor/` (trimmed copy of real-stanford/diffusion_policy, MIT): `DiffusionUnetImagePolicy` + `MultiImageObsEncoder` (separate ResNet-18 per camera, ImageNet weights, GroupNorm, imagenet_norm=True, **no crop / no random crop**, no resize) + diffusers `DDPMScheduler(100 steps, squaredcos_cap_v2, clip_sample, epsilon)`; ConditionalUnet1D down_dims (256,512,1024), kernel 5, n_groups 8, cond_predict_scale, global obs cond; horizon 16, n_obs_steps 2, n_action_steps 8 (`:57-77, 108-140`). Upstream `EMAModel` defaults; EMA weights persisted under `ema_averaged.*` and used for inference. Close to the original DP "CNN image" config except crop augmentation. Quirks: a single frame is duplicated to fill `n_obs_steps`; training target is `action[:horizon]` starting at the current step while the vendored `predict_action` returns `action_pred[:, To-1 : To-1+Ta]` (`diffusion_unet_image_policy.py:178-180`) → returned chunk starts one step later than the training window origin (upstream assumes the window starts at t−To+1).

---------------------------------------------------------------------------------------------------
## Part B — Released checkpoints (HF API, fetched 2026-11-26)

`https://huggingface.co/api/models?author=StarVLA&limit=200` → 45 repos. Collections (`/api/collections?owner=StarVLA`) → 10.

### B.1 WM4A (World Model to VLA collection: `StarVLA/world-model-to-vla-69f457fd514f83bba441e05f`)

**StarVLA/WM4A-CosmoPredict-GR00T-LIBERO-4in1** — created 2026-05-01, rev c62f04bf, total 14.31 GB
- Files: `checkpoints/steps_50000_pytorch_model.pt` 14,272.8 MB; `config.yaml`; `dataset_statistics.json` (2.9 KB); `summary.jsonl` (steps 10k…50k); `run_libero_train.sh`; `slurm_script`; `logs/libero_{10,goal,object,spatial}/…steps_{30,40,50}000….log` (0.3–0.4 MB each); `wandb/` (runs 2026-04-05; largest .wandb 30.9 MB).
- config.yaml: `framework.name CosmoPredict2GR00T`; `world_model.base_wm ./playground/Pretrained_models/nvidia/Cosmos-Predict2-2B-Video2World`, `extract_layers [-1]`; `qwenvl.base_vlm` = a Qwen3-VL-4B path (ignored); action_model: DiT-B, action_dim 7, state_dim 7, horizon 8 (future 7), hidden_size 1024, diffusion_model_cfg {cross_attention_dim 2048, dropout 0.2, final_dropout, interleave_self_attention, ada_norm, num_layers 16, output_dim 1024}, repeated_diffusion_steps 8, num_inference_timesteps 4, num_target_vision_tokens 32, Beta(1.5,1), s 0.999, 1000 buckets, max_seq_len 1024; `obs_image_size null`; data `libero_all`, per_device_bs 8; trainer: max 80k, warmup 5k, save 10k, LR base 2.5e-5 / action_model 1e-4 / qwen_vl_interface 1e-5, cosine_with_min_lr min 1e-6, AdamW (0.9,0.95) eps 1e-8 wd 1e-8, grad clip 1.0, `freeze_modules: true` (= nothing), seed 42. wandb args: 4×H800, commit 94b25d09, `--framework.qwenvl.attn_implementation sdpa`, yaml `./examples/LIBERO/train_files/starvla_cotrain_libero.yaml` (old path).
- Reported (card, 50 trials/task): 30k goal .908 / object .980 / spatial .880 (avg3 .923); 40k .948/.990/.884 (.941); **50k .944 / .990 / .906 → avg(3) 94.7%**; libero_10 at 50k incomplete (413/500 episodes, server closed) and excluded.

**StarVLA/WM4A-Wan2d2-OFT-LIBERO-4in1** — created 2026-05-01, rev 4bdf523c, total 25.30 GB
- Files: `checkpoints/steps_60000_pytorch_model.pt` 25,211.5 MB; `config.yaml`; `config.full.yaml`; `dataset_statistics.json`; `summary.jsonl` (10k…60k); `run_libero_train.sh`; `logs/libero_*/…steps_{10..60}000….log`; `wandb/` (run 2026-04-15, .wandb 69.9 MB).
- config: `WanOFT`, `world_model.base_wm ./playground/Pretrained_models/Wan-AI/Wan2.2-TI2V-5B-Diffusers`, extract [-1]; action_model MLP, action_dim 7, state_dim 7, action_hidden_dim 3072, horizon 8; per_device_bs 8; max_train_steps **800000** (so cosine LR has barely decayed at 60k), warmup 5k, LR base 2.5e-5 / action_model 1e-4; `freeze_modules: true`; config.full: `action_type delta_qpos`, `default_image_resolution [3,224,224]`, `obs: [image_0]`, `enable_gradient_checkpointing true`. wandb: 8×H800, commit 36f7c19.
- Reported (card): 10k avg .732; 20k .872; 30k .876; 40k .893; 50k .885; **60k libero_10 .860 / goal .954 / object .978 / spatial .874 → avg(4) 91.6%**.

**JackAILab/StarVLA_WM4A** (third party, in the WM collection) — created 2026-04-15, total 14.27 GB: `starvla_wm4a_libero.pt` 14,272,801,720 B (sha256 aa9f5c69…, ≠ StarVLA's file), `config.yaml`, `dataset_statistics.json`, README. Config: CosmoPredict2GR00T, `vl_hidden_dim/cross_attention_dim 4096` (wrong for 2B), `freeze_modules backbone.text_encoder,backbone.vae`, LR base 1e-5, warmup 3000, `obs: [image_0]`, `enable_video_loss: false`. Reported LIBERO-Goal only: **92.0% (184/200, 20 trials/task)**.

**StarVLA/Wan2.2-5B-PI-SIMPLE** (not in a collection) — created 2026-09-27, total 28.34 GB: `checkpoints/steps_100000_pytorch_model.pt.parts/part-0000…0007` (7×3,984.6 MB + 449.1 MB; reassemble with `merge_checkpoint.py`, manifest sha256 d042e0eb…), `config.yaml`, `config.full.yaml`, `checkpoint_manifest.json`, `SHA256SUMS`, `dataset_statistics.json`. Framework `StarVLA-WM-Wan-PI` (= WanPI) from **starVLA-WBC** repo; LayerwiseFM 30 layers (input 2048, 32×64, cross 1024, interleaved), Wan projector → 1024, horizon 30, action 36 / state 32, obs_image_size [832,480], one ego RGB, freeze text_encoder+vae, LR base 1e-5 / wm_projector 1e-4 / action 1e-4, 120k configured, zero-padded UMT5. SIMPLE (Unitree G1, 10-task subset, 3 levels × 10): **90/300 (30.0%)**; 12-task total 120/360.

**MINT-SJTU/Evo-DexBench_StarVLA_checkpoints** (linked from `examples/simBenchmarks/EvoDexBench/README.md:13`), 94.24 GB: `wan-{single,dual}/final_model/pytorch_model.pt` (~23.45 GB each), `cosmos-{single,dual}/…` (~14.52 GB), `qwenoft-{single,dual}/…` (~9.14 GB), `model_extension/evodex_wm4a/{wan_oft,cosmos_groot,…}.py`, `base_configs/{wan,Cosmos-Predict2-2B-Video2World}/…` (configs+tokenizers only), `recipes/*.yaml`. EvoWanOFT/EvoCosmosGR00T are initialised from the two StarVLA LIBERO ckpts (hash-pinned: `configs/*_official_assets.json`), encode 3 cameras as independent VAE latents with posterior **mean**, frozen backbone. Results (Evo-DexBench SR 15 tasks): Wan-OFT single .121 / dual .005; Cosmos-GR00T single .129 / dual .037; QwenOFT single .157 / dual .018.

### B.2 LIBERO collection — `StarVLA/libero-6901bb79e423f8492084bf92` (title "LIBERO")
(README links `collections/StarVLA/bench-libero` → **404**; LIBERO-plus README links `collections/StarVLA/libero`.) Members:
| Repo | Framework / backbone | ckpt (size) | Score (source) |
|---|---|---|---|
| StarVLA/Qwen2.5-VL-OFT-LIBERO-4in1 | QwenOFT, Qwen2.5-VL-3B-Instruct, bs 3, 80k cfg | steps_30000 (8,215.9 MB) + config.json/.yaml, stats, summary | repo LIBERO README: 97.4/98.0/96.8/92.0 avg 96.1 (card: no logs) |
| StarVLA/Qwen2.5-VL-FAST-LIBERO-4in1 | QwenFast, Qwen2.5-VL-3B-Instruct-Action | steps_30000 (8,146.4 MB) | README: 97.3/97.2/96.1/90.2 avg 95.2 |
| StarVLA/Qwen2.5-VL-GR00T-LIBERO-4in1 | QwenGR00T, Qwen2.5-VL-3B-Instruct | steps_30000 (8,442.3 MB) | README: 97.8/98.2/94.6/90.8 avg 95.4 (card: logs missing) |
| StarVLA/Qwen3-VL-PI-LIBERO-4in1 | QwenPI (legacy LayerwiseFM; eval with `USE_CANONICAL_FORWARD=false`, LIBERO README:78-93), Qwen3-VL-4B | steps_100000 (16,363.3 MB) + slurm_script | card 100k: goal .962 / object .986 / spatial .992 / 10 .960 → .975 |
| StarVLA/Qwen3-VL-OFT-LIBERO-4in1 | QwenOFT, Qwen3-VL-4B, bs 16, 80k cfg | steps_50000 (9,785.1 MB) + run_libero_train.sh | card 50k: object .996 / spatial .990 / goal .986 / 10 .948 → .980 |
| IPEC-COMMUNITY/libero-benchmark-dataset (nested collection) | datasets | – | – |
| LiamLian0727/LangForce_LIBERO (3rd party) | LangForceV5, Qwen3-VL-4B-…-Action-Query | steps_50000 (9,820.5 MB) + log_and_video.zip (218.6 MB) | LangForce card |
Not in the collection but LIBERO: StarVLA/Qwen3-VL-30B-A3B-OFT-LIBERO (QwenOFT MoE, 50k as 16 parts, 62.2 GB; 10k 95.85, 20k 95.60, 30k 95.80, 50k 95.4/99.0/97.4/91.0 = 95.70), the two WM4A ckpts above, VLAct_Qwen3PI_Libero_Plus_Finetune.

### B.3 RoboTwin 2.0 collection — `StarVLA/robotwin-20-69b409692d5d2bc51b015ef3` ("RGB-only input, predicting abs joint directly; official dataset, no pretraining")
| Repo | Framework | ckpt | Score |
|---|---|---|---|
| StarVLA/Qwen3-VL-OFT-RoboTwin2-All | QwenOFT, Qwen3-VL-4B, `robotwin_all_50`, horizon 50 (future 49), bs 4, 150k cfg | steps_140000 (9,785.1 MB) | 50 tasks, clean 50 + random 500 demos/task: **Easy 88.18 / Hard 88.32** |
| StarVLA/Qwen3-VL-OFT-Robotwin2 | QwenOFT, Qwen3-VL-4B, `robotwin`, horizon 16, bs 8 | steps_40000 (9,785.1 MB) | 50 demos/task setting: README **50.38 Easy** (card: not verified as this exact ckpt) |
VLAct RoboTwin ckpts (VLAct collection): `VLAct_Qwen3{OFT,PI,GR00T}_Robotwin{,_all}_Finetune` (QwenOFT / QwenPI_v4 / QwenGR00T on Qwen3-VL-4B-Instruct-Action(VLAct), horizon 32, 50k/100k, 9.8–11.3 GB); README VLAct columns: OFT 93.1/93.5, GR00T 91.0/91.4, PI 93.4/94.2 (Clean/Random, data-scaling); VLAct-OFT Base-Clean 80.5.

### B.4 Other StarVLA repos (framework | backbone | benchmark | main file | score)
- SimplerEnv collection (`StarVLA/simplerenv-68f0cedc992967682da82c14`): Qwen-FAST-Bridge-RT-1 (QwenFast, Qwen2.5-VL-3B-Action, steps_10000 8,146.4 MB; card mean .5859; model_zoo 58.6) · Qwen-OFT-Bridge-RT-1 (QwenOFT, Qwen2.5-VL-3B; steps_10000 8,215.9 MB; card .4256; zoo 41.8) · Qwen-GR00T-Bridge-RT-1 (framework_py `QwenFM`, base `nora`; steps_30000 8,456.9 MB; card .6198) · Qwen-PI-Bridge-RT-1 (QwenPI, `DiT-Qwen`; steps_30000 10,103.1 MB; card .6250) · Qwen-GR00T-Bridge (QwenGR00T DiT-L, bridge only; steps_45000 9,270.0 MB; card .7135; zoo 71.4) · Qwen3VL-GR00T-Bridge-RT-1 (steps_20000 9,976.8 MB; 63.28% micro / zoo 65.3) · Qwen3VL-OFT-Bridge-RT-1 (steps_5000 9,785.1 MB; 42.71%; zoo 42.7) · Qwen3-VL-GR00T-Robocasa-gr1 · Qwen3VL-PI_v3-Bridge-RT_1 (QwenPI_v3; steps_50000 10,922.6 MB; 50k avg .698; zoo 69.8). Model-zoo link bug: "QWen2.5-PI" row links `StarVLA/Qwen-FM-Bridge-RT-1` (does not exist) and "QWen2.5-GR00T" row links `Qwen-PI-Bridge-RT-1` (docs/model_zoo.md:33-34).
- Florence-GR00T-Bridge-RT-1 (QwenGR00T on Florence-2-large; 2.15 GB; best 10k avg .500).
- Qwen3-VL-30B-A3B-OFT-Bridge-RT1 (steps_40000 in 16 parts, 62.2 GB; 30k/40k 47.92%).
- RoboCasa-G1 collection: Qwen3-VL-OFT-Robocasa (steps_90000 9,785.3 MB; 48.8%/24 tasks) · Qwen3-VL-GR00T-Robocasa-gr1 (steps_90000 10,003.5 MB; 47.8%).
- BEHAVIOR-1K collection: 1120_…_taskall / 1117_…_task1 / 1115_…task6_40k / BEHAVIOR-qwendual-… (QwenDual, Qwen3-VL-4B, horizon 50, ~10.0 GB each; no scores).
- RoboDojo collection: StarVLA-Qwen3vl4b-PIv3-RoboDojo (QwenPI_v3, 10.92 GB; avg SR/score 6.19/9.60) · Qwen3vl4b-GR00T-RoboDojo (steps_130000, 3.81/7.35) · Qwen3vl4b-OFT-RoboDojo (4.86/8.01).
- VLAct collection (`StarVLA/vlact-6a903c2e0c176179da425c96`, paper 2608.27550): VLAct_Qwen3_Pretrain (QwenHybrid_xrobot_padding, 11.74 GB) · VLAct-Qwen3VL4B-OFT-RoboDojo (8.17 SR / 11.28 score) · the 6 RoboTwin finetunes · VLAct_Qwen3PI_Libero_Plus_Finetune (QwenPI_v4; LIBERO-Plus 82.6) · VLAct_Qwen3OFT_Domino_Finetune (18.50 SR / 34.20 MS) · VLAct_Qwen3PI_VLA_Arena_Finetune (54.8).
- Action-token VLMs: Qwen3-VL-4B-Instruct-Action, Qwen2.5-VL-3B-Instruct-Action (safetensors).
- Qwen3-VL-4B-PI-SIMPLE (QwenPI_v3; 10-task SIMPLE 245/300 = 81.67%); `StarVLA/pi-fast` = empty placeholder.
- Third-party links in README/docs: `Simplicissimus-S/StarVLA-QwenGR00T_Qwen2.5-VL-3B-Instruct-Action_calvin_D_D` (QwenGR00T, Qwen2.5-VL-3B-Instruct-Action, `calvin_task_D_D`, bs 4, 30k; `checkpoints/steps_30000_pytorch_model.pt` 8,456.9 MB + `final_model/pytorch_model.pt` 8,456.9 MB (different sha), `run_calvin_train_qwen2_5_gr00t.sh`, empty README; **CALVIN D→D avg len 3.786**); `tenstep/pi_model_starvla` (pi0/pi05 base+libero converted to StarVLA, fp32+bf16 safetensors, 98.5 GB); `Ricky06662/StarVLA-VLNCE-Qwen3VL-4B`; `MINT-SJTU/starvla_metaworld_qwenpiv3_{baseline,la}_finetune` (QwenPI_v3 Qwen2.5-VL-3B, MetaWorld MT50 59.1% / 70.9%).

---------------------------------------------------------------------------------------------------
## Part C — README / docs result tables (text)

### C.1 LIBERO (README image `assets/starvla_LIBERO.png` = tech-report Table 2; one policy for 4 suites; 500 trials/suite)
| Model | Steps | Epochs | Spatial | Object | Goal | Long | Avg |
|---|---|---|---|---|---|---|---|
| π0+FAST | - | - | 96.4 | 96.8 | 88.6 | 60.2 | 85.5 |
| OpenVLA-OFT | 175K | 223 | 97.6 | 98.4 | 97.9 | 94.5 | 97.1 |
| π0 | - | - | 96.8 | 98.8 | 95.8 | 85.2 | 94.1 |
| GR00T-N1.5 | 20K | 203 | 92.0 | 92.0 | 86.0 | 76.0 | 86.5 |
| Qwen3-VL-4B: StarVLA-FAST | 30K | 9.54 | 97.3 | 97.4 | 96.3 | 90.6 | 95.4 |
| StarVLA-OFT | 30K | 9.54 | 97.8 | 98.6 | 96.2 | 93.8 | 96.6 |
| StarVLA-π | 30K | 9.54 | 98.8 | 99.6 | 95.8 | 88.4 | 95.7 |
| StarVLA-GR00T | 30K | 9.54 | 97.8 | 98.8 | 97.4 | 92.0 | 96.5 |
| **Cosmos-Predict2-2B: StarVLA-OFT** | 30K | 9.54 | 98.6 | 97.6 | 95.0 | 91.8 | 95.8 |
| **Cosmos-Predict2-2B: StarVLA-π** | 30K | 9.54 | 98.9 | 98.3 | 94.4 | 90.4 | 95.5 |
| **Cosmos-Predict2-2B: StarVLA-GR00T** | 30K | 9.54 | 97.4 | 98.0 | 95.1 | 90.4 | 95.2 |
(The Cosmos rows are 30K-step runs; **none** of these Cosmos-OFT/PI runs is released, and the released Cosmos-GR00T is a 50K ckpt with different numbers. No Wan row in the paper tables.)
`examples/simBenchmarks/LIBERO/README.md:23-37` adds: VLAct 94.6/100.0/97.6/94.8/96.7; Qwen2.5-VL FAST 97.3/97.2/96.1/90.2/95.2, OFT 97.4/98.0/96.8/92.0/96.1, π 98.2/99.2/95.6/88.4/95.4, GR00T 97.8/98.2/94.6/90.8/95.4; Qwen3-VL rows as above.

### C.2 SimplerEnv WidowX Visual Matching (`assets/starvla_simpleEnv.png`, Table 3; spoon / carrot / block / eggplant / avg)
Baselines: RT-1-X 0.0/4.2/0.0/0.0/1.1; Octo-Base 15.8/12.5/0.0/41.7/17.5; Octo-Small 41.7/8.2/0.0/56.7/26.7; OpenVLA 4.2/0.0/0.0/12.5/4.2; CogACT 71.7/50.8/15.0/67.5/51.3; SpatialVLA 16.7/25.0/29.2/100.0/42.7; π0 29.1/0.0/16.6/62.5/27.1; π0-FAST 29.1/21.9/10.8/66.6/48.3; GR00T N1.5 75.3/54.3/57.0/61.3/61.9; Magma 37.5/31.0/12.7/60.5/35.8.
Qwen3-VL-4B: FAST (15K) 18.8/31.3/4.2/71.9/31.6; OFT (65K) 90.3/38.5/29.7/100.0/64.6; π (40K) 78.1/46.9/30.2/88.5/60.9; GR00T (20K) 83.0/59.4/18.8/100.0/65.3.
**Cosmos-Predict2-2B**: OFT (30K) 66.8/62.6/25.3/90.2/61.2; π (30K) 81.4/55.2/25.1/73.0/58.7; GR00T (30K) 80.4/65.4/20.0/80.6/61.6 (unreleased).
model_zoo WidowX: Qwen2.5 FAST 58.6, OFT 41.8, PI 62.5, GR00T 63.6, GR00T-Bridge-only 71.4; Qwen3VL OFT 42.7, GR00T 65.3, PI_v3 69.8.

### C.3 RoboTwin 2.0 (`examples/simBenchmarks/Robotwin/README.md`)
- 50 tasks, one model, data-scaling (50 clean + 500 random demos/task) — Average row (:76): VLAct-OFT 93.1/93.5, VLAct-GR00T 91.0/91.4, VLAct-PI 93.4/94.2 (Clean/Random); **StarVLA-OFT (Qwen3-VL-OFT-RoboTwin2-All) Easy 88.18 / Hard 88.32**; π0 65.92/58.40; π0.5 82.74/76.76; X-VLA 72.80/72.84; Motus 88.66/87.02; lingbot-vla w/o depth 86.50/85.34, w/ depth 88.56/86.68. Per-task table :26-75 (e.g. Adjust Bottle 100/99, Hanging Mug 34/29, Open Microwave 28/39, Click Bell 23/27 for StarVLA-OFT).
- 50 demos/task setting (:87-139) Average: VLAct-OFT Clean 80.5; RDT 34.50/13.72; Pi0 46.42/16.34; ACT 29.74/1.74; DP 28.04/0.64; DP3 55.24/4.96; **StarVLA-OFT Easy 50.38** (Qwen3-VL-OFT-Robotwin2).

### C.4 CALVIN D→D (`assets/calvin.png` = `examples/simBenchmarks/calvin/README.md:12-21`; avg len, task1..5)
PI0* 2.954 (84.8/70.4/55.9/46.6/37.7); PI0.5* 3.885 (92.5/84.0/76.6/71.0/64.4); qwenpi qwen2.5-vl-3B-instruct-action 3.576; qwenpi qwen3-vl-4B-instruct 3.472; qwengr00t qwen2.5-vl-3B-instruct 3.697; **qwengr00t qwen2.5-vl-3B-instruct-action 3.786 (92.5/83.9/74.4/67.9/59.9) = released Simplicissimus-S ckpt**; qwengr00t qwen3-vl-4B-instruct 3.645; qwengr00t qwen3-vl-4B-instruct-action 3.757. (* = trained by them.) Experiments by the UNT team (README.md:83).

### C.5 LIBERO-Plus (zero-shot from LIBERO ckpts; `examples/simBenchmarks/LIBERO-plus/README.md:20-32`; Camera/Robot/Language/Light/Background/Noise/Layout/Total)
OpenVLA 0.8/3.5/23.0/8.1/34.8/15.2/28.5/15.6; OpenVLA-OFT 56.4/31.9/79.5/88.7/93.3/75.8/74.2/69.6; π0 13.8/6.0/58.8/85.0/81.4/79.0/68.9/53.6; π0-Fast 65.1/21.6/61.0/73.2/73.2/74.4/68.8/61.6; ABot-M0 60.4/67.9/86.4/96.2/91.6/86.4/82.6/80.5; VLAct 73.9/68.4/81.5/96.7/96.7/86.0/83.3/82.6; Qwen2.5-VL-FAST 19.6/27.6/74.5/75.2/71.0/27.4/62.7/48.9; Qwen2.5-VL-GR00T 32.9/50.8/86.3/96.2/85.7/62.0/73.6/66.4; Qwen2.5-VL-OFT 34.4/63.7/82.1/86.9/88.8/53.3/74.6/67.2; Qwen3-VL-OFT 47.0/60.1/87.0/96.3/95.3/73.1/79.2/75.0; Qwen3-VL-PI 64.3/57.2/82.8/94.2/94.0/79.6/78.2/77.0. (No WM rows.)

### C.6 Branch ↔ checkpoints
- README.md:42: "`starVLA_dev` … may be temporarily unstable. **For verified results, use the stable `starVLA` branch.**" `docs/branching_strategy.md`: `starVLA` = stable release; `starVLA_dev` = dev; squash-merge PRs into dev. No doc maps individual released ckpts to a branch/commit.
- origin/starVLA tip = 3422b9f (2026-05-13); merge-base with dev = 61ea142 (2026-05-22); dev is 58 commits ahead. origin/starVLA contains the WM4A code at essentially the Wan-run state (36f7c19: legacy UMT5 padding) except the VAE/T5 freeze lines are absent there.
- Per-ckpt evidence: Cosmos LIBERO ← commit 94b25d09 (unpublished, ≈64c232e); Wan LIBERO ← 36f7c19 (in both branches); Qwen3-VL-PI-LIBERO ← "historical LayerwiseFM semantics" (pre-PR #373; use `USE_CANONICAL_FORWARD=false`); `cross_attention_dit.py` notes "Released checkpoints may come from an older repository snapshot; use the checkpoint-time code/config when exact reproduction matters". Model cards link `blob/starVLA_dev/docs/model_zoo.md` and `tree/starVLA_dev/examples/...`.

---------------------------------------------------------------------------------------------------
## Open items / suggestions
- To confirm state-dict key names/dtypes without downloading weights, one could range-read the `data.pkl` entry of the zip `.pt` (pickletools, no unpickling) — not done (instruction: no weight downloads).
- Verify on torch 2.6 that `torch.autocast("cuda", dtype=torch.float32)` is enabled (affects head numerics) — torch 2.8 source has no CUDA dtype check.
- Verify diffusers 0.37.1 `VaeImageProcessor` resize filter (default `resample="lanczos"`) and Wan VAE `_encode` loop (checked in diffusers 0.42.1 locally: `autoencoder_kl_wan.py:1147-1154`).
