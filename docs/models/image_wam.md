# ImageWAM spec (port target)

Source: `yuyangalin/ImageWAM` @ `5d4a341` (MIT), paper arXiv 2606.19531. Backbone code: `black-forest-labs/flux2` @
`50fe516` (imported at runtime, not vendored). Paths are relative to `src/imagewam/` (`mb/` = `models/backbones/`).
Target: FLUX.2 [klein] 4B, task `configs/task/libero_flux2_klein_4b_base_imagewam.yaml`. The released `config.yaml`
files were written by a pre-rename fork (`fastwam.*` targets, wandb project `fast-wam`); the code is the same.

## Architecture
- **Image-edit expert**: FLUX.2 klein-base-4B (`flux2/model.py:Klein4BParams`: hidden 3072, 24×128 heads, 5 double +
  20 single blocks, mlp_ratio 3, `context_in_dim` 7680, 128 latent ch, no guidance), `mb/flux2_video_expert.py:
  Flux2VideoExpert`; full fine-tune (LoRA code present, `enabled: false`).
- **Action expert** `mb/action_dit_flux2.py:ActionDiTFlux2` (642M): hidden 1024 but attention width 24×128 = 3072;
  one stream through 5 double blocks (`img_*` half only, gated MLP 1024→2·4096→1024) + 20 single blocks (`linear1`
  1024→17408, `linear2` 7168→1024); QK-RMSNorm; bias-free except `action_encoder` Linear(7→1024); own `time_in`,
  modulations, adaLN `head` →7. Heads/layers are forced to match the video expert (`from_flux2_klein_pretrained`).
- **MoT** (`mb/mot.py:_forward_flux2`): per layer each expert makes its own Q/K/V (post QKNorm + RoPE); one joint SDPA
  over [txt; ref; target; action]; video double blocks keep txt/img apart (FLUX.2 `_prepare_qkv`/`_apply_residuals`),
  single blocks run on [txt; img].
- **Images**: one AE latent per frame (no temporal VAE). `flux2/autoencoder.py:AutoEncoder.encode` = encoder mean →
  2×2 patchify (128 ch, H/16×W/16) → frozen BatchNorm (eps 1e-4); `pack_latents` → 224×448 gives 392 tokens
  (`imagewam.py:_encode_flux2_image_tokens`). LIBERO `num_frames=17` + `endpoint_frames_only`: ref = clean frame t,
  target = noisy frame t+16 (training only), actions t…t+15 (`build_inputs_flux2`).
- **Mask** (`imagewam.py:_build_mot_attention_mask_flux2`, same for double/single): [txt; ref] ↔ [txt; ref]
  (bidirectional prefix); target → [txt; ref; target]; action → [txt; ref; action], **never the target**; padded-text
  key columns masked. Upstream FLUX.2 editing differs (`causal_attn_fn`: ref self-only).
- **RoPE** (FLUX.2 `EmbedND`, 4 axes × 32, θ=2000): text `(0,0,0,l)`; ref `(10,h,w,0)`; target `(0,h,w,0)` (10 =
  FLUX.2 first-reference offset); action `(2,k,0,0)`, k=0..15 (`build_action_ids`), via the video `pe_embedder`.
- **Text**: frozen Qwen3-4B, `hidden_states[9,18,27]` (index 0 = embeddings) concatenated → 7680-d
  (`_encode_flux2_prompts` ≡ `flux2/text_encoder.py:Qwen3Embedder`); chat template, user turn,
  `add_generation_prompt=True, enable_thinking=False`, `padding="max_length"` 512, truncation; padding side = HF
  default (right). Prompt `"A video recorded from a robot's point of view executing the following instruction:
  {task}"`. Real mask kept (no FastWAM zero-pad quirk).
- **Proprio**: `Linear(8→7680)` on frame-t proprio, inserted **right after the last valid text token**
  (`_append_proprio_to_context`, `pack_proprio_after_text`): context [B,513,7680]; RoPE position = #valid tokens.
- **Timesteps**: one t per sample for all video-stream tokens (txt, ref, target share `vec`); separate action t.
  `mb/schedulers/scheduler_continuous.py` (same as FastWAM), 1000 steps, shift **5.0** train+infer for both; experts get
  `t/1000`.
- **Action init** (training only): `scripts/flux2/preprocess_action_dit_flux2.py` copies FLUX.2 `time_in`, modulations,
  `double_blocks.*.img_*`, `single_blocks.*`; mismatched axes linearly interpolated, ×√(src_in/dst_in) when the input
  dim shrinks; `action_encoder`/`head` random.

## Inference (`ImageWAM.infer_action_flux2`, LIBERO)
1. Prompt → Qwen3 (bf16) → [1,512,7680] + mask → + proprio token → [1,513,7680]. Image [1,3,224,448] in [-1,1] →
   AE → ref tokens [1,392,128] (time 10).
2. Noise `randn((1,16,7), generator=torch.Generator("cpu").manual_seed(seed), float32)` → cuda bf16. Eval passes
   `seed=42` every call, so every chunk starts from the same noise.
3. `build_inference_schedule(10)`: u = linspace(1,0,11), σ = 5u/(1+4u), timesteps σ[:-1]·1000, Δ = σ[1:]−σ[:-1],
   both cast to **bf16**.
4. Video `pre_dit` at t=0, empty target; `mot.prefill_flux2_video_cache` runs the prefix once and caches K/V
   [1,905,3072] for all 25 layers. The future image is **not** denoised.
5. 10 steps: `action_expert.pre_dit(x, t/1000)` → `mot.forward_flux2_action_with_video_cache` → velocity v →
   `x += v·Δ` (bf16).
6. Return `x[0]` float32 [16,7] (normalized); `eval_libero_single.py:_predict_action_chunk` does min/max denorm,
   gripper `g ← −(2g−1)`, `sign`. (`ImageWAM.infer` also runs `infer_video_flux2`, for visualization only.)

## Training (`ImageWAM._training_loss_flux2`)
- RNG order (global CUDA RNG): `randn_like(target)` (bf16) → video `sample_training_t` (`rand`, σ=φ(u), ·1000, cast to
  bf16) → `randn_like(action)` → action t. Video and action t are independent. x_t = (1−σ)x0 + σε, target ε − x0.
- Video loss: per-sample fp32 MSE over all target tokens, **no `image_is_pad` mask**, × `training_weight(t)`.
  Action loss: MSE over valid dims (`action_dim_is_pad`), then over valid steps (`action_is_pad`), × weight.
  `loss = 0.5·L_video + 1.0·L_action` (the paper writes 1:1).
- Trainable: `model.dit` (= the MoT: the whole FLUX.2 transformer, full fine-tune, + the action expert) and
  `proprio_encoder` (`trainer.py:_apply_dit_only_train_mode`, `apply_trainable_policy`): 269 tensors, 4,517,626,112
  parameters; frozen: AE (eval mode); Qwen3 is not loaded (text cache). The logged `loss_video` is already ×0.5.
- Gradient checkpointing: only the mixed-attention SDPA call (`mot_checkpoint_mixed_attn`; the action expert's
  `use_gradient_checkpointing` is unused on the FLUX.2 path). Recomputation does not change any bit.

## Data (LIBERO, `configs/data/libero_omnigen2_pair.yaml` + released `config.yaml`)
- Dataset `yuanty/LIBERO-fastwam` (same as FastWAM), four `*_no_noops_lerobot` suites merged.
- Window `num_frames=17`, images only at offsets {0,16} (`BaseLerobotDataset(image_obs_indices=[0,16])`), 16 actions,
  proprio 17 → `[:-1]` → step 0 used.
- Cameras `image` + `wrist_image`: `ToTensor` + torchvision `Resize(224,224)` per camera. Then `VideoAugmentation`
  (train only, `RobotVideoDataset._get`): one `rand() < 0.65` draw per sample decides for all cameras; then per camera
  (independent draws, the same parameters for both frames): type ∈ {corrupt_only, color_only, both, both}; color:
  brightness / contrast ±0.3, saturation ±0.25, hue ±0.04 (factors drawn in that order, applied in `randperm(4)` order),
  gamma [0.8, 1.25], exposure ×2^U(−.25,.25); corrupt: Gaussian noise σ 0.015 shared by the frames; always: random
  crop of a 0.92–1 side fraction resized back (bilinear, antialias), rotation ±8° (bilinear, fill = clip mean), clamp
  [0, 1]. All draws from the worker's global torch RNG. Then horizontal concat [224,448] and normalize to [-1,1].
- Action 7-d (6 delta EEF + gripper ∈ {0,1}); proprio 8-d (EEF pos, axis-angle, 2 gripper qpos). min/max → [-1,1]
  (`ImageWAMProcessor` ≡ `FastWAMProcessor`); padded delta dims are zeroed before norm. Unlike FastWAM, the normalizer
  also zeroes masked dims (`action_dim_is_pad` / `state_dim_is_pad`, all valid on LIBERO) after norm, and the action
  loss averages over valid dims only (`action_dim_is_pad` is always present: `ConcatLeftAlign` sets it).
- Text cache: `scripts/flux2/precompute_flux2_qwen3_embeds.py` (bf16, keyed by sha256(prompt)), len 512 per the
  released config (`data.train.qwen_context_len: 512`, although `run_train_flux2_klein_imagewam.sh` overrides 128 for
  LIBERO), prompts batched 32 (config) or 16 (the run script's default) through HF Qwen3. No caption dropout / CFG.

## Training recipe (released `config.yaml` = `libero_flux2_klein_4b_base_imagewam` on `train.yaml`)
- Launch: `run_train_flux2_klein_imagewam.sh` (`TASK_TYPE=libero FLUX2_VARIANT=4b`) → preprocess the action init →
  `train_zero1.sh` → `accelerate launch` (DeepSpeed ZeRO-1, `ds_zero1_config.json`, both configs identical to FastWAM's)
  → `scripts/train.py` → `runtime.run_training` → `Wan22Trainer` (FastWAM's trainer + logging / eval knobs).
- Model built in bf16 (`mixed_precision: bf16`): FLUX.2 klein-base-4B (bf16 file), action expert from
  `action_dit_flux2_4b_libero_init.pt`, AE, `proprio_encoder` (default init, unseeded: `set_global_seed` runs after the
  model is built). Optimizer semantics as FastWAM (checked in this env, DeepSpeed 0.18.5 / accelerate 1.12,
  `fast_wam_train_ds.py`): bf16 weights and gradients (reduced in bf16), **fp32 master weights** (DeepSpeed enables
  bf16 from accelerate's `mixed_precision`), torch AdamW on them; **no gradient clipping** (`max_grad_norm: 1.0` only
  reads the norm back; the DS JSON has no `gradient_clipping`).
- AdamW β (0.9, 0.95), eps 1e-8, lr 1e-4, wd 1e-2 on every trainable tensor (one group). Schedule per optimizer step:
  `LinearLR(1/1736 → 1)` over 1736 steps (int(0.05 · total)), then `CosineAnnealingLR(T_max=32,984, eta_min=1e-6)`.
- Batch 10 / GPU × 8 GPUs = 80, no accumulation; 277,713 samples (one per frame) → 3472 steps / epoch, 10 epochs =
  34,720 steps (the released `model.pt` has `step: 34720`). Loss weights 0.5 (video) / 1.0 (action). No EMA.
- Seeds: 42 + rank (torch / numpy / random, `set_global_seed`); data order = FastWAM's (`ResumableEpochSampler`
  `randperm(N, seed 42 + epoch)` over the suites in order spatial, object, goal, 10; batches of 10 dealt round-robin by
  accelerate's `BatchSamplerShard`). 24 persistent workers / GPU, seeded by `worker_init_fn` (SeedSequence of the
  torch base seed, worker id, rank).
- Every 100 steps `evaluate()` (8 samples: `training_loss` + inference, consumes the CUDA RNG, no weight change);
  weights every 1000 steps (`{"mot", "proprio_encoder"}`), latest training state only.
- Hardware / time (paper supp.): 8×H20, ~18 h. Note: that is ~100% of H20's dense bf16 peak for the FLOPs below, so
  either the text length or the time differs from the released config.

## Evaluation (LIBERO)
- `scripts/flux2/run_eval_flux2_libero.sh` → `experiments/libero/run_libero_manager.py` → `eval_libero_single.py`
  (`configs/sim_libero_omnigen2.yaml`, online text encoding). Wrapper: horizon 16, **`replan_steps=12`, 25 trials/task**
  (yaml defaults 10 / 50), `num_steps_wait=30`, max steps 400 (700 libero_10), seed 42 (global + `env.seed`), 10 steps.
- Obs: agentview + wrist 256², rotated 180°, PIL bilinear → 224², concat, `x·2/255−1`; proprio `_extract_sim_state`.
- **Reported (paper Table "Results on LIBERO", FLUX.2 4B)**: Spatial / Object / Goal / Long = 97.2 / 99.2 / 98.8 / 98.4,
  **avg 98.4** (README has none; paper gives no trials/replan). RoboTwin 2.0 4B: Clean 93.20 / Rand 93.56 / avg 93.38;
  LIBERO-Plus 83.1 (4B), 85.21 (9B); RoboTwin C2R fine-tuned from InternData-A1: 59.0 (README).

## Evaluation (LIBERO-Plus)
- Benchmark: `sylvestf/LIBERO-plus` (their install script clones it unpinned; we pin `4976dc3`, the last commit,
  2026-01-21, before the ImageWAM release) + HF dataset `Sylvest/LIBERO-plus` `assets.zip` @`dd2bd61`, installed in
  place of LIBERO (`scripts/setup_libero_plus.sh`: sim envs `libero_plus` = FastWAM's `libero` pins,
  `imagewam_eval_plus` = `imagewam_eval`'s, + LIBERO-plus, wand, scikit-image; no base package changed). Same suite
  names and max steps; 2402 / 2518 / 2591 / 2519 tasks (spatial / object / goal / 10), 10,030 in all.
- Reference wrapper `scripts/flux2/run_eval_flux2_libero_plus.sh` → `run_libero_manager.py`: `task_sample_ratio=0.2`,
  seed 42: per suite `sorted(random.Random(f"42:{suite}").sample(range(n), ceil(0.2 n)))` → 481 / 504 / 519 / 504 =
  **2008 tasks, 1 trial each** (init state 0); replan 12, horizon 16, osmesa, `num_steps_wait` 30, seed 42.
  `openram.eval.libero.libero_plus_tasks` reproduces the reference's `create_task_file` list exactly (all 2008).
- Categories: LIBERO-plus's `libero/libero/benchmark/task_classification.json` (per suite, tasks in id order, `id` =
  task id + 1, names = the benchmark's): Camera Viewpoints, Robot Initial States, Language Instructions, Light
  Conditions, Background Textures, Sensor Noise, Objects Layout. In the 2008-task sample: 338 / 276 / 315 / 229 / 225 /
  341 / 284. The paper's "Avg" is not the episode-weighted total (that gives 82.9 / 49.6 for the ImageWAM / FastWAM
  rows); the mean over categories gives 82.9 / 51.4 (paper 83.1 / 51.5). `results.json` has per-category rates and
  `category_average` (mean over categories); the total is the sum over `suites`.
- Perturbed tasks have no init-state file: `get_task_init_states` maps them to the base task's (ImageWAM's eval uses
  it; FastWAM's path-based `torch.load` would fail, so our adapter now always uses it: the same file on LIBERO).
  Their instruction (`task.language`) is the file name for non-language tasks, so it carries the perturbation id
  ("... on the plate table 13", "... view 0 0 100 0 0 initstate 0 noise 3"); both references feed it as is.
- `model.qwen_context_len=128` in the LIBERO-Plus wrapper (its default variant is 9B, trained with a len-128 cache);
  the released 4B `config.yaml`, the model yaml and the LIBERO wrapper use 512. This is the padded / truncated prompt
  length at inference. No LIBERO-Plus prompt exceeds 81 tokens (template included), so 128 never truncates; only the
  padded length (Qwen3 GEMM shapes, masked keys in the MoT) differs, but that is not bit-neutral: on 9 samples (our
  port, released 4B, A100, bf16) 38-53% of the normalized action values differ, by up to 0.0078 (bf16 rounding), so
  closed-loop episodes differ between the two. Our `--text-len` defaults to the wrapper's 128 under `--libero-plus`
  (512 otherwise); which one the paper's 4B row used is unknown.
- The wrapper's other model overrides (`pack_proprio_after_text`, `sim_libero_omnigen2`, LoRA off) are those of the
  LIBERO wrapper and our defaults.
- Env notes: ImageMagick from conda-forge (7.1.2) instead of apt's (Ubuntu: 6.9), used by the motion-blur noise
  (Sensor Noise levels 1-10); its newer glib is preloaded by `sim-python` (opencv loads the system glib first). The
  motion blur's `np.fromstring` is an error in `imagewam_eval`'s numpy 2.5.4 and is patched to `np.frombuffer` (same
  array); the fog noise's `np.float_` (removed in numpy 2.0, so in both `_plus` envs) to `np.float64` (its alias). Note that ImageWAM pins numpy 1.26.4 while `imagewam_eval` (and so `imagewam_eval_plus`) has 2.5.4 from the
  pip installs of `setup_imagewam_eval.sh`; both our and the reference's runs here use the same env.
- Run (one GPU; osmesa as the wrapper; full sample = 2008 episodes):
  `MUJOCO_GL=osmesa LP_NUM_THREADS=4 python scripts/eval_libero.py --model image_wam --libero-plus --replan-steps 12
  --ckpt .../ImageWAM-FLUX.2-4B-LIBERO/model.pt --run-dir ~/openram/runs/<exp>` (FastWAM: `--model fast_wam
  --sigma-shift 1.0 --libero-plus`, replan 10).

## LIBERO-Plus closed-loop parity (`scripts/parity/libero_closed_loop.{py,sh} --libero-plus`, <host>, 2026-11-12)
- Subset: the first sampled task of each category in each suite = 28 tasks, 1 trial each (all 7 categories x 4
  suites; the 4 Sensor Noise ones are motion blur, levels 3-5). Both sides osmesa, one A100, sim envs
  `imagewam_eval_plus` / `libero_plus`; reference = each repo's own eval functions (ImageWAM with its LIBERO-Plus
  wrapper's overrides, replan 12, `qwen_context_len` 128; FastWAM with the `get_task_init_states` overlay, replan 10,
  first-frame, `sigma_shift` 1.0); ours = `scripts/eval_libero.py`'s loaders and `openram.eval.libero.evaluate`.
- **ImageWAM 4B: 28/28 episodes identical** (success, policy steps, and at every replan the model image sha1,
  normalized proprio, raw actions and executed env actions): 26/28 successes, 5015 steps.
- **FastWAM optional-IDM: 28/28 identical** (same fields): 22/28 successes, 6177 steps.
- Throughput in that run (GPU shared by the two parities): ours ~14-15 env steps/s with 10 osmesa workers; the
  reference ~2 steps/s (one process). A full run is ~430k (ImageWAM, ~83% success) / ~630k (FastWAM, ~52%) steps.

## LIBERO full runs (`scripts/eval_libero.py`, osmesa, replan 12, seed 42, 50 trials/task, <host>, 2026-11-20)
Spatial / Object / Goal / Long, avg (paper 97.2 / 99.2 / 98.8 / 98.4, **98.4**):
- Released 4B (`model.pt`): 98.0 / 99.8 / 98.4 / 96.2, **98.1**; 4.6 h.
- Trained by us (`runs/imagewam_libero_r1/policy/step_034720`, full 10-epoch recipe): 97.6 / 99.4 / 98.0 / 96.0,
  **97.8**; 5.3 h. Within 0.3 of the released ckpt under the same protocol (every suite within 0.4).

## LIBERO-Plus full runs (ours, `scripts/eval_libero.py --libero-plus`, osmesa, 16 workers, <host>, 2026-11-12)
All 2008 sampled tasks, 1 trial each. Camera / Robot / Language / Light / Background / Noise / Layout, category mean:
- ImageWAM 4B trained by us (`runs/imagewam_libero_r1`, step 34720, same settings; 2026-11-20): 79.0 / 50.4 / 88.6 /
  97.4 / 84.9 / 92.1 / 81.7, **82.0** (released 83.3); episode-weighted 82.0; 5.0 h.
- ImageWAM 4B released (replan 12, text len 128): 82.5 / 49.6 / 91.1 / 96.1 / 87.1 / 95.3 / 81.3, **83.3** (paper
  80.8 / 50.3 / 91.4 / 98.1 / 85.5 / 93.8 / 80.5, 83.1); episode-weighted 83.5; 5.2 h.
- FastWAM optional-IDM released (replan 10, `sigma_shift` 1.0): 32.8 / 60.1 / 81.3 / 90.4 / 58.2 / 42.2 / 75.4,
  **62.9** (the ImageWAM paper's FastWAM row: 16.4 / 44.5 / 68.9 / 78.2 / 53.7 / 37.7 / 60.7, 51.5; its FastWAM
  settings are not stated); episode-weighted 61.4; 6.7 h.
- FastWAM trained by us (`runs/fastwam_libero_r1`, same settings): 37.9 / 60.1 / 80.6 / 91.7 / 62.7 / 53.4 / 76.8,
  **66.2**; episode-weighted 64.9.
- FastWAM optional-IDM released, replan 12: 26.6 / 61.6 / 80.3 / 88.2 / 53.8 / 42.8 / 75.7, **61.3**; ep.-weighted 59.8.
- FastWAM **uncond** released (`libero_uncond_2cam224.pt`, `sigma_shift` 5.0, replan 10): 17.8 / 49.3 / 69.5 / 81.2 /
  46.2 / 30.2 / 62.7, **51.0**; episode-weighted 49.2. This matches the ImageWAM paper's FastWAM row (51.5) and the
  Faster-WAM paper's FastWAM number (49.14, arXiv 2608.04404), so those papers most likely evaluated the uncond ckpt.

## Released checkpoints (`yuyangalin/ImageWAM-FLUX.2-*`)
- Each repo: `model.pt`, `dataset_stats.json`, `config.yaml` (training config; the model card says `train_config.yaml`).
- 4B-LIBERO `model.pt` (9.04 GB): `{"mot": 407 bf16 tensors, "proprio_encoder": {weight [7680,8], bias}, "step": 34720,
  "torch_dtype"}`; `mixtures.video.transformer.<FLUX.2 names>` (3.876B; block tensors also aliased as
  `mixtures.video.{double,single}_blocks.*`) + `mixtures.action.*` (642M); no LoRA keys.
- 9B-LIBERO 57.6 GB (`checkpoint_format: "lora_merged"`, LoRA off, aliases stored as copies, step 28,930); RoboTwin-4B,
  InternData-A1-EE, C2R-FT 9.04 GB each (the last two with 16-d action/proprio).
- To run: `model.pt` + FLUX.2-dev `ae.safetensors` + `Qwen/Qwen3-4B`. The reference constructor also loads the gated
  `flux-2-klein-base-4b.safetensors` (strict) and then overwrites it: needed for the reference code, not for our port.

## Parity plan
1. **Inference** (reference env, released 4B-LIBERO, bf16, same GPU, seed 42), 10 LIBERO samples; dump (a) inputs
   (image, normalized proprio, prompt), (b) Qwen3 ids/mask/hidden (`_encode_flux2_prompts`), (c) packed context
   (`_append_proprio_to_context_if_enabled`), (d) ref tokens/ids (`_encode_flux2_image_tokens`), (e) `video_expert.pre_dit`
   outputs + per-layer K/V (`mot.prefill_flux2_video_cache`), (f) noise + schedule, (g) per step action tokens, velocity,
   latents, (h) normalized and post-processed actions. Call these functions directly (not `infer_action_flux2`) and
   feed the reference stage-k output into our stage k+1.
2. **Target branch + loss**: `infer_video_flux2` (fixed seed); `_training_loss_flux2` with RNG patched to fixed ε/t,
   dumping `build_inputs_flux2` outputs, `pred_video`, `pred_action` and both losses for one batch.
3. **Data**: `RobotVideoDataset` outputs at fixed indices (incl. padded episode ends), without and with
   `VideoAugmentation` under the same seeds; norm stats; sampler order.
4. **Training repro**: `libero_flux2_klein_4b_base_imagewam`, target avg 98.4 ± 1–2. First evaluate the released ckpt
   with both 25/12 and 50/10 (trials/replan) to pin the protocol.

## Divergences & notes
- New vs FastWAM (framework must support): sparse obs indices {0, H} instead of a strided video; MMDiT double→single
  experts with a single-stream action expert whose hidden ≠ attention width; 4-axis RoPE ids per modality; per-sample
  video t; proprio token inserted mid-context; real text masks; unmasked video loss, λ_video 0.5, action shift 5.
- Train/infer gap (kept): in training the prefix is modulated by the random video t, at inference it runs at t=0 (the
  paper's "fixed τ*"). The paper says the action cache has seen the noisy target; the code's mask prevents that.
- bf16 numerics to reproduce: RoPE ids are built in bf16, so FLUX.2 `rope()` computes ω and pos·ω in bf16 before
  `.float()` (positions > 256 round; only masked padded text reaches them). Timesteps are bf16 (σ·1000 → /1000 → ×1000
  in `timestep_embedding`); the Euler update is bf16. fp32 islands: QK RMSNorm, `apply_rope`, timestep sinusoid, losses.
- Attention: SDPA with a bool mask (`MoT._mixed_attention`) cannot use flash; mem-efficient vs math changes bits, so
  pin the backend on both sides. No `torch.compile` in the repo (the paper's latency table uses one, not released).
- Text cache is batched (16 / 32) in training but per-prompt online at eval. Qwen3 outputs depend on the batch at bf16
  level (batch 2 vs 1 on A100: 88% of the valid-token values differ, relative L2 4.2e-3, max |diff| 64 on values up to
  16384), so no batched encoding reproduces the cache bit for bit. 9B was trained with a len-128 cache but is
  evaluated at 512 (masked, nearly equivalent).
- Open: trials/replan behind the 98.4.
- The AE is cast to the model dtype with everything else (`ae.to(dtype=torch_dtype)`), BatchNorm running stats included.
- Qwen3 is loaded with `from_pretrained(torch_dtype=bf16)`, so its rotary `inv_freq` buffer stays fp32 (a plain
  `.to(bf16)` would round it). Only layers 0–26 feed `hidden_states[27]`; layers 27–35 and the final norm are unused.
- `pack_latents` returns a permuted view; `randn_like(target)` fills it in memory order, so the training noise is
  only reproduced if the target tokens have the same strides.
- Released `config.yaml` initializes the action expert from `checkpoints/action_dit_flux2_4b_libero_init.pt`
  (`preprocess_action_dit_flux2.py`; the model yaml default is `null`).
- `model.pt` block aliases (`mixtures.video.{double,single}_blocks.*`) share storage with
  `mixtures.video.transformer.*` (checked), so dropping them loses nothing.

## Port (openram)
- `models/backbone/flux2/` (FLUX.2 @50fe516, Apache-2.0: blocks split into `qkv`/`post`, `head_dim` decoupled from
  hidden for the action expert; AE incl. decoder), `models/backbone/qwen3/` (transformers 4.51.3 Qwen3, first
  `max(output_layers)` layers, SDPA with transformers' additive padded-causal mask; `tokenizers` + fixed chat-template
  string), `models/image_wam/` (config defaults = LIBERO 4B recipe; `ImageWAMCore.mot` runs the three MoT paths).
- Tiny random-init parity (`scripts/parity/image_wam_tiny.py`, CPU, fp64/fp32/bf16): Qwen3 hidden states, token ids
  (real tokenizer.json), AE encode/decode, context packing, joint forward, seeded loss, prefix K/V, sampled actions all
  bit-exact. CPU fp32 kernels depend on strides of size-1 dims (the AE attention reshape must follow einops op for op).
- Weights: `released_policy_state_dict` = `model.pt` (`mixtures.video.transformer.` → `core.video_expert.`,
  `mixtures.action.` → `core.action_expert.`, aliases dropped, `proprio_encoder.` → `core.proprio_encoder.`) + `ae.`
  (FLUX.2-dev `ae.safetensors`, as-is, 251) + `text_encoder.` (Qwen3-4B minus `model.` prefix, layers ≥ 27 and
  `norm`): 818 tensors, strict load checked from headers. The klein base safetensors loads into `video_expert` as-is.
- Real-weight inference parity (`scripts/parity/image_wam.py`, released 4B-LIBERO, bf16, A100, 10 LIBERO samples, seed
  42, 10 steps, horizon 16): token ids, Qwen3 text embedding, proprio context, image tokens / ids, prefix K/V (25
  layers), sampled actions and end to end from the prompt all exactly 0; peak 34 GiB with both models resident.
- Training: `init_policy_from_flux2` (`convert_image_wam_checkpoint.py`; = `preprocess_action_dit_flux2.py` +
  `ActionDiTFlux2.from_pretrained` into bf16: every action-expert tensor but `action_encoder` / `head` is the
  same-named FLUX.2 tensor `resize_like`-d, FastWAM's arithmetic), `augment` in `processing_image_wam.py`
  (`VideoAugmentation` with the LIBERO parameters, same torchvision ops and RNG draws; `ImageWAMConfig.augment_p`),
  `recipes/image_wam_libero.py`. Prompts are encoded online by Qwen3 in each micro-batch (no cache).
- torchvision 0.22.1 in both server envs (`openram`, `imagewam_ref`); the data parity ran our processor in the latter.
- Augmentation RNG under our trainer: the processor runs in the dataloader workers, seeded `base + worker id` with
  `base` drawn per pass from a generator seeded `hash((seed, rank, first step of the pass))`: distinct per rank, worker
  and epoch, deterministic; a run resumed mid-epoch draws differently from an uninterrupted one until the next epoch
  (the reference's draws are not reproducible across resumes either).
- Not ported: gradient checkpointing (not needed, see below), `infer_video_flux2` (future-image sampling for
  visualization), the text cache, the periodic `evaluate()`.

## Training parity (`scripts/parity/`, <host>)
1. **Init** (`image_wam_train_init.py`, CPU): `init_policy_from_flux2` vs the reference loaders on its preprocessing
   output (copied 50 / resized 64): all 263 video (149) and action (114) tensors bit-equal in bf16; only
   `action_encoder`, `head`, `proprio_encoder` (unseeded default init in the reference) are not compared.
   Norm stats (`fast_wam_train_init.py stats` on the released ImageWAM `dataset_stats.json`): bit-equal, 277,713 frames.
2. **Data** (`image_wam_data.py`): reference `RobotVideoDataset` over the four suites (v2.1, pyav) vs our
   `ConcatDataset` + processor (v3, torchcodec) at 10 global indices (incl. padded actions / target frame): image,
   target image, proprio, actions, pads, prompt bit-identical; with augmentation, 8 seeds × 10 samples (60 augmented)
   bit-identical; sampler order (batch 10 × 8 ranks) identical for every step of epochs 0 and 1; dataset length equal.
3. **Optimizer semantics** (`fast_wam_train_ds.py` in `imagewam_ref`): DeepSpeed's step = plain fp32-master AdamW
   without clipping, bit-identical over 4 steps.
4. **One real step** (`image_wam_train.py`, 1 GPU, bf16, deterministic algorithms, batch 2: one unpadded sample, one
   with 7 padded actions and a padded target frame): reference `training_loss` on the real from-scratch init vs our
   `ImageWAMPolicy.forward` (text context from our Qwen3 on both sides): image tokens equal; loss total / video / action
   = 2.36142731 / 0.17693002 (×0.5) / 2.18449736 on both, diff 0; all 269 gradient tensors bit-equal; after one AdamW
   step (lr 5.76e-8 at step 0, equal to ours) fp32 masters and bf16 weights bit-equal (4,517,626,112 parameters).
5. **Ten real steps, multi-GPU** (`image_wam_train_multi.py`, = `fast_wam_train_multi.py` for ImageWAM; <host>, **2
   GPUs**: <host>'s 4 free GPUs were taken by another job): the reference's accelerate + DeepSpeed ZeRO-1
   `Wan22Trainer` vs our torchrun + FSDP2 `train`, from one init (`build_policy`, incl. the default-init layers), 4
   samples / GPU, seed 42 + rank, the real data order **with the real augmentation** (each side's own code; our
   dataloader workers seeded as the reference's `worker_init_function`, on the base seed the reference run records:
   our trainer's own worker seeding draws other augmentations), 4 workers, the reference's Qwen3 cache
   (`precompute_flux2_qwen3_embeds.py`, 4 processes × batches of 16, len 512) on both sides. Deterministic mode, const
   lr 1e-4 and the real warmup: **every step's loss / video / action on every rank, grad norm and lr bit-identical,
   the reduced step-1 gradients and the final fp32 masters bit-identical** (all 4,517,626,112). With 2 ranks the bf16
   sum of two gradients is the same in DeepSpeed's bucketed `reduce` and FSDP2's `reduce_scatter`; on 4 ranks
   (FastWAM item 7) the order differs by ulps. Default mode: step 1 bit-identical, then both drift as each drifts from
   itself; final masters, relative L2, const / real lr: ours vs ref 8.4e-4 / 4.8e-7, ref vs ref 1.5e-3 / 5.5e-7, ours
   vs ours 1.5e-3 / 5.9e-7. Our passes (2 of 2, det, const) draw their own noise: step-1 loss differs by up to 0.43,
   masters 1.9e-2 (a different random draw, as expected). Online Qwen3 (batch 4) vs the cache: 87% of the valid-token
   values differ, relative L2 5.5e-4, max |diff| 4 (batch 2: 4.2e-3, 64); training on it (det, const) moves step-1
   loss by up to 0.012 and the final masters by 6.9e-3 (noise floor 1.5e-3).
   **4 GPUs** (<host>, same setup, 2026-11-14): step-1 loss / video / action bit-identical on every rank (det and
   default); the reduced step-1 gradients are not (69% bit-equal, relative L2 2.9e-3: reduce vs reduce_scatter order,
   as FastWAM item 7). Final masters, relative L2, const / real lr: ours vs ref det 1.6e-3 / 8.0e-7, default 1.9e-3 /
   1.45e-6; ref vs ref 1.9e-3 / 1.45e-6; ours vs ours 2.0e-3 / 8.6e-7: within the noise floor.

## Memory and time (our trainer, FSDP2 one unit, A100-80GB)
- Activations: 5.8 GB / sample retained by our forward (reference with its attention checkpointing: 5.5 GB).
- Measured peak allocated (bf16, Qwen3 online, from step 2 on, when the Adam states exist), on 2 GPUs: 60.2 GB with
  passes of 2, 72.2 GB with passes of 4; passes of 5 run out of memory at step 2. These fit
  peak ≈ 12 + 72 / N + 6.0 · p GB (N GPUs, p samples per pass; 72 GB = fp32 master + Adam + fp32 gradient shards),
  so the recipe's passes of 5 need ≈ 60 GB on 4 GPUs and ≈ 51 GB on 8 (extrapolated; 10 per pass, ≈ 81 GB on 8, do
  not fit). The recipe needs at least 4 GPUs.
- Speed (`recipes/image_wam_libero.py` with `micro_batches=10` on 2 A100s, steps 2-30, <host>): 6.85 samples/s =
  3.4 samples/s/GPU, 11.7 s per 80-sample step, dataloader not the bottleneck (8 workers / GPU); ~1.0e14 FLOP/s per
  GPU for ~2.9e13 FLOPs / sample (FLUX.2 4B over 1297 tokens fwd + bwd ≈ 2.6e13, Qwen3 fwd 2.8e12, AE) ≈ 32% MFU.
  At that rate the 34,720 steps (2.78 M samples) take ~56 h on 4 GPUs and ~28 h on 8 (linear scaling assumed). A
  training-state checkpoint is 51 GB and takes ~1 min (every 1000 steps); the final export 15 GB.
- Loss over the 30 steps (warmup lr ≤ 1.7e-6): 1.79 → ~1.5 (action 1.52 → ~1.3, video 0.53 → ~0.4, unweighted).
  Resume: killed at step 12, relaunched, resumed from `ckpt/step_000010` (lr, step and `metrics.jsonl` continue at
  11).
