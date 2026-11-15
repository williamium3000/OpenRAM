# FastWAM spec (port target)

Source: `yuantianyuan01/FastWAM` @ `7faa711` (MIT). Paths below are relative to `src/fastwam/`.

## Architecture
- **Video expert**: Wan2.2-TI2V-5B DiT (`models/wan22/wan_video_dit.py`), initialized from `Wan-AI/Wan2.2-TI2V-5B`,
  fine-tuned. `video_attention_mask_mode="first_frame_causal"` is required for action inference.
- **Action expert**: `ActionDiT` (`action_dit.py`), same `num_heads`, `attn_head_dim`, `num_layers` as the video
  expert (checked), so the two can share attention per layer.
- **MoT** (`mot.py`): per layer, each expert computes its own QKV / FFN / modulation; attention is joint over the
  concatenated [video; action] tokens with a boolean mask (`fastwam.py:_build_mot_attention_mask`):
  video→video by the video expert's mask, action→action full, **action→first-frame video tokens only**.
- **Conditioning**: UMT5-XXL text context (`encode_prompt`: tokens past the true length are zeroed and the mask is
  set to all-ones, a known quirk kept for parity) + one proprio token `Linear(proprio_dim → text_dim)` appended to
  the context (proprio of the first frame only).
- **VAE**: Wan2.2 VAE (frozen), temporal downsample 4; `fuse_vae_embedding_in_latents` puts the clean first-frame
  latent into the noisy video latents.
- **Schedulers** (`schedulers/scheduler_continuous.py`): continuous flow matching, separate video / action
  schedulers, `num_train_timesteps=1000`. Video shift 5. Action shift **1.0** in the current configs; the inference
  shift is overridable (`sigma_shift`): the uncond release ckpt is evaluated with 5.0 (it was trained with 5), the
  optional-IDM release ckpt with 1.0.
- **From-scratch init** (`FastWAM.from_wan22_pretrained`; ours: `init_policy_from_wan`): video expert = the Wan2.2
  DiT (float32 file, loaded in bf16). Action expert = `scripts/preprocess_action_dit_backbone.py` output
  (`ActionDiT_linear_interp_Wan22_alphascale_1024hdim.pt`, README: `--dtype bfloat16`): every action-expert tensor is
  the bf16 video tensor of the same name, linearly interpolated (align_corners) along each resized dim in turn in
  float32, rounded to bf16, and, for 2+-dim tensors whose last dim changed, scaled by sqrt(old/new last dim) and
  rounded again (ours: `resize_like`; CPU and CUDA give identical results). `action_encoder`, `head` and
  `proprio_encoder` keep PyTorch's default `nn.Linear` init (float32, then bf16). The reference does not seed it (the
  default CPU seed is random per process; DeepSpeed broadcasts rank 0's weights), so it matches in distribution only;
  this is why the one-step parity loss differs between launches (1.41 / 1.46 / 1.36) while ours equals the
  reference's within each launch.

## Inference (`FastWAM.infer_action`, first-frame mode)
1. Noise `randn((1, H_a, action_dim), generator=CPU Generator(seed), float32)` → device / dtype.
2. Encode the first frame (`[1,3,H,W]` in [-1,1]) with the VAE → `first_frame_latents`.
3. Context = T5(prompt) (+ proprio token).
4. Video expert `prepare` at timestep 0 → prefill per-layer video K/V once (`mot.prefill_video_cache_tensor`).
5. For each of `num_inference_steps` (10 for LIBERO) action steps: action expert attends to [video cache; action]
   (`_denoise_action_with_video_cache`), Euler step (`scheduler.step`).
6. Output `[H_a, action_dim]` (model space, normalized).

Optional-IDM variant (`fastwam_optional_idm.py`): `action_infer_mode="idm"` jointly denoises the future video and
conditions actions on it (`FastWAMIDM.infer_action`); `"first_frame"` = the base path above.

## Training (`FastWAMOptionalIDM.training_loss` = `FastWAMIDM.training_loss`; ours: `FastWAMCore.loss`)
- Random draws, in this order (global CUDA RNG): video noise `randn_like(latents)`, video t (`rand(B)`, shift 5),
  action noise, action t (`rand(B)`, shift 1), `rand(B)` for noising the clean video copy (`video_cond_noise_prob`
  = 0, so unused), `rand(B) < action_idm_prob` (0.5) for the per-sample IDM mask. Timesteps are cast to bf16.
- Teacher forcing: the video expert runs on one sequence [noisy video (first latent frame clean, t=0); clean video
  (all t=0)]; each copy attends within itself (first-frame causal); actions attend to themselves and to the clean
  copy: all of it (IDM) or its first frame (identical to the inference conditioning). Only the noisy copy's
  prediction enters the loss. With `action_idm_prob=0` this is the uncond model up to rounding and random draws.
- Video loss: MSE on latents excluding the first (clean) latent frame, masked by `image_is_pad` aggregated per
  latent step (all 4 frames padded → step padded), weighted by `training_weight(t)`.
- Action loss: MSE averaged over dims, masked by `action_is_pad`, weighted by `training_weight(t)`.
- `loss = λ_video · loss_video + λ_action · loss_action` (both 1).

## Data (LIBERO, `configs/data/libero_2cam.yaml`)
- Dataset `yuanty/LIBERO-fastwam` (LeRobot 2.1 for their training; v3.0 copy under `lerobot_v30/`).
- Cameras `image` + `wrist_image` (512² raw) → each resized to 224², concatenated horizontally → `[224, 448]`.
- `num_frames=33`, `action_video_freq_ratio=4`: 32 actions (t … t+31), 9 video frames (t, t+4, …, t+32).
- Action 7-d (6 delta EEF + gripper), proprio 8-d; min/max normalization (`FastWAMProcessor`); delta dims
  `[T,T,T,T,T,T,F]`.
- Norm stats (`base_lerobot_dataset.py:get_dataset_stats`): computed over the 4 suites pooled; the processor uses
  only `global_min` / `global_max`, which are the per-dim min / max over every frame (the sliding action windows
  replicate edge frames, adding no values). Ours: `compute_min_max`; bit-equal to the released
  `libero_optional_idm_2cam224_dataset_stats.json` on our v3 data (277,713 frames, 1712 episodes).
- Prompt: `"A video recorded from a robot's point of view executing the following instruction: {task}"`,
  text embeddings precomputed by `scripts/precompute_text_embeds.py` (bf16 UMT5, `context_len=128`; the loader zeroes
  padded positions and sets the mask to all ones, as `encode_prompt`). The text encoder is not loaded for training.

## Training recipe (`libero_optional_idm_2cam224_1e-4`, `runtime.py`, `trainer.py`, `scripts/train_zero1.sh`)
- 8 GPUs, accelerate + DeepSpeed ZeRO-1 (`ds_zero1_config.json`), batch 16 / GPU (global 128), no grad accumulation.
- Precision: the whole model (incl. VAE) is built in bf16; no autocast (accelerate disables native AMP under
  DeepSpeed). Gradients bf16 (reduced across ranks in bf16), float32 master weights (initialized from the bf16
  weights), torch `AdamW` (betas 0.9/0.95, eps 1e-8, wd 1e-2 on every trainable tensor, one param group) on the
  masters, rounded back to bf16. **No gradient clipping**: `max_grad_norm=1.0` is only passed to
  `accelerator.clip_grad_norm_`, which under DeepSpeed returns the norm; the DS config has no `gradient_clipping`
  (default 0). Verified on DeepSpeed 0.18.7 / accelerate 1.12 (`scripts/parity/fast_wam_train_ds.py`).
- Trainable: `dit` (= the MoT: video + action experts) and `proprio_encoder`, 6.02 B parameters; VAE frozen, eval.
- Schedule: steps/epoch = ceil(277,713 / 128) = 2170, total = 21,700 (10 epochs), warmup = int(0.05 · total) = 1085:
  `LinearLR(1/1085 → 1)` then `CosineAnnealingLR(T_max=20,615, eta_min=1e-6)`, stepped once per optimizer step;
  lr at step 0 = 1e-4 / 1085.
- Data order: `ResumableEpochSampler`: `randperm(N, generator=seed 42 + epoch)` over the concatenated suites
  (spatial, object, goal, 10), cut into batches of 16 dealt round-robin to the ranks (accelerate `BatchSamplerShard`;
  the last round is completed by cycling from the epoch start). Global seed `42 + rank` (torch / numpy / random).
- Every 200 steps `evaluate()` runs `training_loss` + inference on one training sample (consumes the CUDA RNG
  stream; no weight change); weights saved every 2000 steps (`{"mot", "proprio_encoder"}` in bf16).

## Evaluation (LIBERO)
- `experiments/libero/eval_libero_single.py:_predict_action_chunk`; 50 trials per task, `replan_steps=10`,
  `num_steps_wait=30`, max steps 400 (700 for libero_10), seed 42, 10 inference steps.
- Reported (optional_idm ckpt, `sigma_shift=1.0`): IDM 98.55 avg, first-frame 97.75 avg
  (Spatial / Goal / Object / Long = 98.2 / 97.8 / 99.2 / 95.8).
- Optional-IDM in first-frame mode calls the base `FastWAM.infer_action`, so one port of the base inference path
  covers both released LIBERO checkpoints.

## Evaluation (LIBERO-Plus)
- FastWAM has no LIBERO-Plus eval and its paper reports none; the ImageWAM paper reports FastWAM at 16.4 / 44.5 /
  68.9 / 78.2 / 53.7 / 37.7 / 60.7 (camera / robot / language / light / background / noise / layout), avg 51.5.
- Protocol (`scripts/eval_libero.py --libero-plus`): ImageWAM's 2008-task sample and categories
  (docs/models/image_wam.md, "Evaluation (LIBERO-Plus)"), 1 trial each, FastWAM's own eval otherwise (replan 10 per
  its `configs/sim_libero.yaml`, first-frame mode, `sigma_shift` 1.0), sim env `libero_plus` (FastWAM's pins).
- Reference for parity: FastWAM's `eval_libero_single.py` with the one change ImageWAM's fork of it makes that
  LIBERO-Plus needs: init states via `task_suite.get_task_init_states` (its own path-based `torch.load` finds no file
  for perturbed tasks). The rest of the eval is unchanged; the overlay lives in `scripts/parity/libero_closed_loop.py`
  (`fast_wam_reference`, `--libero-plus`). Closed-loop parity on 28 episodes (osmesa): identical in success, steps
  and every replan's inputs / actions (docs/models/image_wam.md, "LIBERO-Plus closed-loop parity").
- Full runs (docs/models/image_wam.md, "LIBERO-Plus full runs"), category mean: optional-IDM released 62.9 (replan
  12: 61.3), ours trained 66.2; uncond released (`sigma_shift` 5.0) 51.0, which matches the ImageWAM paper's FastWAM
  row (51.5): that row is most likely the uncond ckpt.

## Released checkpoints (`yuanty/fastwam`)
`libero_uncond_2cam224.pt`, `libero_optional_idm_2cam224.pt`, `robotwin_uncond_3cam_384.pt` (+ `_dataset_stats.json`).
Payload: `{"mot": state_dict, "proprio_encoder": state_dict, ...}`; VAE and T5 come from the Wan base weights.

## Parity (`scripts/parity/`)
1. **Inference** (`fast_wam.py`): both released LIBERO ckpts, first-frame mode, bit-exact per stage.
2. **Data** (`fast_wam_data.py`): reference `RobotVideoDataset` + processor vs ours, bit-identical.
3. **Training init** (`fast_wam_train_init.py`): `init_policy_from_wan` vs the reference loader and its preprocessing
   script (CPU, bf16): all 1645 video / action-backbone tensors bit-equal; norm stats bit-equal.
4. **Training loss** (`fast_wam_train_tiny.py`): tiny random reference `FastWAMOptionalIDM.training_loss` vs ours,
   GPU bf16, `action_idm_prob` 0 / 0.5 / 1: loss parts and all gradients bit-identical (incl. the random draws).
5. **Optimizer semantics** (`fast_wam_train_ds.py`): the reference's accelerate + DeepSpeed step vs a plain-PyTorch
   emulation (bf16 weights / grads, float32 master AdamW, no clipping): bit-identical over 4 steps.
6. **One real step** (`fast_wam_train.py`): real from-scratch init, 4 LIBERO samples (3 IDM-mode), same seed, one
   GPU, bf16, ours with gradient checkpointing. Loss (total / video / action), VAE latents, all 1651 gradient tensors
   and the weights after one AdamW step (fp32 masters and bf16) bit-equal. Gradients are bit-equal only under
   `torch.use_deterministic_algorithms(True)` (the script sets it on both sides): by default the backward of the
   action expert's cross-attention (memory-efficient SDPA, 32 queries x 129 masked context keys) accumulates dQ with
   atomics, so the reference differs from itself run to run (and so do we: 1014-1343 of 1651 gradient tensors differ
   between two identical runs); it then spreads backwards from the last layers (93 / 1651 tensors equal, relative L2
   6.5e-3 in the non-deterministic run). Deterministic mode costs ~5% per step; training does not need it.

7. **Ten real steps on 4 GPUs** (`fast_wam_train_multi.py`): the reference's accelerate + DeepSpeed ZeRO-1
   `Wan22Trainer` vs our torchrun + FSDP2 `train`, from one init (incl. the default-init layers), 4 samples / GPU,
   seed 42 + rank, the real data order, the reference's T5 cache on both sides. Step 1: loss, video and action loss
   bit-identical on every rank. The step-1 gradients after the cross-rank reduction are not: DeepSpeed pre-divides
   and sums each bucket with NCCL `reduce` in bf16, FSDP2 uses `reduce_scatter` in bf16; 29% of the reduced values
   differ (79% of those by one bf16 ulp; larger gaps where the ranks' gradients cancel). From there both trainers
   drift as each one drifts from itself in default mode. Final fp32 masters, relative L2 (real warmup: lr ~1e-8 to
   1e-7, so masters move ~1e-7 / constant lr 1e-4): ours vs ref deterministic 8.6e-7 / 5.8e-3, default 9.0e-7 /
   9.9e-3; ref vs ref 1.2e-6 / 5.2e-3; ours vs ours 9.6e-7 / 9.9e-3. Also: LinearLR's recursive lr differs from our
   closed form by 1 ulp at some steps; gradient checkpointing on / off is bit-identical over 10 steps; our UMT5 at
   batch 4 differs from the reference cache (batch 16) in up to 25% of values (bf16 GEMM batch dependence).
8. **Full training run** (`recipes/fast_wam_libero.py`, `runs/fastwam_libero_r1`): optional-IDM from scratch, 4
   A100s, global batch 128, 21,700 steps (10 epochs), final loss 0.073 (video 0.062, action 0.011). The exported
   policy (`policy/step_021700`) evaluated as the released ckpt (`scripts/eval_libero.py --model fast_wam
   --sigma-shift 1.0`, 2000 episodes, default rendering): **97.5** avg, Spatial / Goal / Object / Long = 98.6 / 96.4
   / 99.2 / 95.8, vs reported 97.75 (98.2 / 97.8 / 99.2 / 95.8).

## Gradient checkpointing (`FastWAMConfig.gradient_checkpointing`, on by default)
Each MoT layer is recomputed in the backward (`torch.utils.checkpoint`, non-reentrant); losses and gradients are
identical (tested). The reference trains passes of 16 samples without it on 96 GB GPUs; on 80 GB A100s that does not
fit (~4.8 GB of activations per sample). Measured with `recipes/fast_wam_libero.py` on 4 A100s (32 samples / GPU /
step, steps 10-30): no checkpointing, 8 passes of 4: 14.2 samples/s, 71.0 GB peak allocated; checkpointing, 2
passes of 16: 16.4 samples/s (+15%), 58.3 GB. So on 8 GPUs: one pass of 16 per GPU, as the reference.

## Divergences from the paper / notes
- Text padding quirk in `encode_prompt` (kept).
- `torch.compile(mode="reduce-overhead")` + cudagraphs is used for inference speed only; numerics should not depend
  on it (verify).
