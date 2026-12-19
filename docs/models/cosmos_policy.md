# Cosmos Policy spec (port target)

Source: `NVlabs/cosmos-policy` @ `18a2acc` (2026-01-22, Apache-2.0; the only public history: the LIBERO checkpoint was
released with it). Paths below are relative to `cosmos_policy/`; `_src/` vendors Cosmos-Predict2 (imaginaire).
**Status: E and T bit-identical; the reproduction run (P) is deferred (user, 2026-12-13): recipe, data, base checkpoint
and a smoke run are ready, see P.**
Checkpoint: `nvidia/Cosmos-Policy-LIBERO-Predict2-2B` @ `cb689ec` (DiT `.pt`, `libero_dataset_statistics.json`,
`libero_t5_embeddings.pkl`), trained on the 4 LIBERO suites jointly; reported 98.1 / 100 / 98.2 / 97.6 = **98.5**
(spatial / object / goal / 10, 50 trials per task, average of seeds 195 / 196 / 197, H100). Base model:
`nvidia/Cosmos-Predict2-2B-Video2World` (`model-480p-16fps.pt`, gated; downloaded 2026-12-12, needed only for P). Its
tokenizer (`tokenizer/tokenizer.pth`) has the sha256 of `Wan-AI/Wan2.1-T2V-1.3B/
Wan2.1_VAE.pth` (`38071ab5...`), which we use. Ours: `openram/models/cosmos_policy`, `openram/models/backbone/
cosmos_predict2` (DiT + Wan2.1 VAE encoder).

## Architecture (resolved config of `cosmos_predict2_2b_480p_libero[__inference_only]`, dumped from the reference)
- **DiT** (`_src/predict2/networks/minimal_v4_dit.py` `MiniTrainDIT` + `minimal_v1_lvg_dit.py` `MinimalV1LVGDiT`):
  28 blocks (selective activation checkpointing per block and on the final layer: `sac_config` mode `predict2_2b_720`),
  2048 channels, 16 heads x 128, MLP 8192 (GELU, no bias), AdaLN-LoRA (rank 256; shift / scale / gate per
  latent frame for self-attn, cross-attn and MLP, plus a 2-chunk final layer), T5-11B cross-attention (512 x 1024, no
  projection), q / k RMSNorm (Transformer Engine) in both attentions, 3D RoPE on self-attention (head dim split
  44 t / 42 h / 42 w, h / w NTK extrapolation 3, **no fps modulation**), patch 1 x 2 x 2, inputs = 16 latent channels
  + 1 condition-mask channel (LVG) + 1 padding-mask channel (zeros). `timestep_scale` 1. ~1.96 B parameters, all bf16
  (`precision: bfloat16`, `model.on_train_start` casts the net, persistent RoPE buffers included: `pos_embedder.seq`,
  `dim_spatial_range`, `dim_temporal_range` are bf16 in the checkpoint, i.e. the frequency ranges are bf16-rounded).
  Attention backend `minimal_a2a` = torch SDPA (flash on A100; cuDNN first on H100).
- **Tokenizer**: Wan2.1 VAE (`tokenizers/wan2pt1.py`), 8x spatial / 4x temporal, 16 channels, bf16 weights without
  autocast, Wan's per-channel latent mean / std inside `encode`, `load_mean_std=False` (no extra normalization),
  **`temporal_window` 16** (first frame alone, then chunks of 16 frames, feature-cached). Encode returns the posterior
  mean (the policy fork seeds RNGs with 7 in DETERMINISTIC mode; nothing is sampled).
- **Latent sequence** (`state_t` 9, `chunk_duration` 33 frames at 224 x 224 -> latents 16 x 9 x 28 x 28, 1764 tokens):
  0 blank, 1 proprio, 2 wrist image, 3 primary image, 4 action chunk, 5 future proprio, 6 future wrist, 7 future
  primary, 8 value. Each image is repeated 4x (one latent frame per image), the leading blank frame once. Non-image
  frames are blank (black) images whose latent is replaced by the vector tiled over the 16 x 28 x 28 = 12544 elements
  (`replace_latent_with_{proprio,action_chunk}`): proprio 9-d, action chunk 16 x 7 = 112 (112 exact copies), value a
  scalar. Readout: action chunk = mean of the 112 copies; value = mean of the frame, `(v + 1) / 2` clipped to [0, 1].
  No new parameters.
- **Conditioning** (`policy_video2world_model.py`): frames 0-3 (blank, current proprio / wrist / primary) are given:
  `frame_replace` in the network input, `denoise_replace_gt_frames` on the output, their timestep set to that of
  `sigma_conditional` = 0, and a condition-mask input channel. Text: T5-11B embeddings looked up in the released table
  (40 LIBERO instructions; no text encoder at eval), text dropout 0, no CFG (`guidance` unused: no uncondition).
- **Diffusion**: `scaling: rectified_flow` on EDM noise levels sigma (`RectifiedFlowScaling`: t = sigma / (1 + sigma),
  c_skip = c_in = 1 - t, c_out = -t, c_noise = t), `sigma_data` 1. One sigma per sample (all frames).

## Inference (`experiments/robot/cosmos_utils.py:get_action`, `models/policy_text2world_model.py:
generate_samples_from_batch`, `modules/cosmos_sampler.py`)
1. Images (`prepare_images_for_model`): agentview + wrist renders (256 x 256) flipped **vertically** (`np.flipud`;
   not rotated 180), JPEG q95 + decode (PIL), PIL resize to 224 (default bicubic), center crop of 90% area (212 px)
   resized back to 224 (torchvision, antialiased; the test-time stand-in of the training crop).
2. Proprio = (gripper qpos 2, eef pos 3, eef xyzw quat 4), float64, min / max to [-1, 1] (float64 stats) -> bf16.
3. Video uint8 [B, T, H, W, C] numpy array viewed as [B, C, T, H, W] (**channels-last memory: cuDNN's convolutions then
   round differently**), -> bf16 / 127.5 - 1 -> VAE -> x0 (float32). gt frames = x0 with the proprio tiled into frame 1.
4. Noise: `np.random.RandomState(seed).standard_normal` (float32) x sigma_max: **the same noise at every call**
   (seed 195 for the 98.5 run).
5. Sampler: `num_steps` 5 -> RES 2nd-order multistep ("2ab", deterministic, `S_churn` 0) over 4 intervals of the
   Karras rho-7 grid from **sigma_max 80 to sigma_min 4** (the `__inference_only` config), state kept in float64, the
   network called in float32 / bf16; then one more x0 prediction at sigma 4 (`sample_clean`). 5 DiT calls.
6. Actions = mean of the 112 tiled copies -> min / max unnormalization (float32 then float64, numpy) -> sent to the env
   **raw** (continuous gripper, no binarization). The future images are decoded every call (visualization only).

## LIBERO eval protocol (`experiments/robot/libero/run_libero_eval.py`, LIBERO.md command)
- PyPI `libero==0.1.1` (= huggingface/lerobot-libero; its wheel has no assets: `jadechoghari/libero-assets`, which we
  checked is identical to official LIBERO's `assets/`), robosuite 1.4.0, mujoco 3.3.2.
- One env per task (`OffScreenRenderEnv`, 256 x 256, `env.seed(0)`), episodes in order, init states 0..49 of the
  benchmark; 10 no-op steps `[0]*6 + [-1]`; max policy steps 220 / 280 / 300 / 520; the 16-action chunk is executed
  fully (`num_open_loop_steps` 16); success = `done`; an exception ends the episode as a failure.
- `--deterministic True`: the env var DETERMINISTIC makes the loop call `set_seed_everywhere(0)` (torch, numpy, random,
  cuDNN deterministic / no benchmark) before **every** env step, and the VAE's encode `set_seed_everywhere(7)`: a reset
  draws its fixture placements from numpy seeded with 0, or 7 when the episode's last step started a chunk. TF32 is on
  (the model loader). `--seed` 195 / 196 / 197: the sampler noise.
- Ours: `openram.eval.libero.evaluate(..., seed=0, replan_steps=16, image_size=(256, 256), num_steps_wait=10,
  max_steps=220/280/300/520, raw_actions=True, reseed=True)` with the sim worker in envs/cosmos_ref; the env adapter
  adds `meta.robot_states` (LIBERO's layout, float64); `CosmosPolicyConfig.noise_seed` = the eval seed.

## Training (`cosmos_predict2_2b_480p_libero`, `datasets/libero_dataset.py`, `models/policy_text2world_model.py`)
- Data `nvidia/LIBERO-Cosmos-Policy` @ `b463cbd` (27.5 GB without its unused 4 GB `reason1_embeddings.pkl`):
  `success_only/` (demos re-rendered at 256 by `regenerate_libero_dataset.py`, the 4 suites) + `all_episodes/`
  (policy rollouts, successes and failures). Per sample: 50% demo, 50% rollout (half of those successful); a rollout
  sample is a world-model sample (action frame given clean) or a value-function sample (all but the value frame given)
  with p 0.5. Future frame = t + 16 (clamped to the episode end); value target = discounted MC return gamma 0.99
  (terminal reward 1 for success, 0 for failure). Images: "stronger" aug (same random resized crop 90% area, rotation
  +-5 deg, color jitter b 0.3 c 0.4 s 0.5 h 0.05 for all images of a sample). Actions / proprio min / max normalized.
- Loss: x0 MSE over all latent frames (given frames contribute 0: replaced), weight (1 + sigma)^2 / sigma^2, mean x 10.
  Sigma: 70% log-normal(ln 4, 1.2), 30% uniform [1, 85] (`HybridEDMSDE`), x sqrt(state_t) = 3 (`adjust_video_noise`).
- Optimizer: FusedAdam lr 1e-4, wd 0.1, betas (0.9, 0.99), eps 1e-8, bf16 params with fp32 master weights; grad clip
  1.0; LambdaLinear schedule: warm-up 1000 steps from 1e-6, linear to 0.3 at 30k, then 0.06 constant; FSDP (shard 8),
  batch 30 / GPU, 64 H100 = 1920, 40k steps (README; the HF card says 40k, the eval run note "chkpt45000"). EMA off.
  Init: meant to be the base Video2World 480p 16 fps DiT (gated), but see P: as shipped, its DCP checkpointer skips a
  `.pt` `load_path`.

## Port (`openram/models/cosmos_policy`, `openram/models/backbone/cosmos_predict2`)
- `CosmosPredict2DiT`: `MinimalV1LVGDiT` on the 2B path only (rope3d, AdaLN-LoRA, dense SDPA; no context parallelism,
  NATTEN, KV cache). `gradient_checkpointing` (default on, as the reference): its `predict2_2b_720` selective
  checkpointing on every block and the final layer, only under autograd: of a block's 16 matmuls keep self-attention
  v / out, cross-attention q / k / v / out and MLP layer 1 (the reference counts matmuls with its 6 AdaLN ones first;
  ours interleave them, so the same matmuls sit at other positions: a test pins the kept weights), recompute the rest
  (attention outputs too: its rule saves only `flash_attn` ops), `preserve_rng_state=False`. Outputs and gradients
  bit-identical to no checkpointing (test), LoRA adapters included (their sum is out of place: added in place to a kept
  matmul output, the recomputation saw the delta twice; their extra matmuls shift the kept positions: memory only).
  Transformer Engine's kernels re-expressed in torch, op for op: `rms_norm` (TE 2.2
  `rmsnorm_fwd_general_kernel`: per-lane sequential sums of squares in load order, butterfly over the 32 lanes) and
  `rope_apply` (TE's fused RoPE: float32 `x * cos + rotate_half(x) * sin` with the first product fused, i.e. an FMA),
  forward and backward (autograd functions re-expressing TE's backward kernels). Both are bit-identical to TE
  (`scripts/parity/cosmos_policy_infer.py te`); plain torch differs in 29 / 12.8 M (RMSNorm) and 65 / 7.2 M (RoPE,
  bf16) elements. Caveat (documented in `rms_norm`): TE
  takes its "tuned" kernel (a two-pass mean / M2 reduction) for 2048 columns when the row count is a multiple of 4,
  i.e. `t_embedding_norm` with a batch that is a multiple of 4; not reproduced.
- `Wan21VAEEncoder`: the Wan2.1 encoder from the Wan2.2 VAE's shared blocks (`backbone/wan/vae.py`), chunked as
  `temporal_window`; no decoder (future images / values are returned as latents in `ActionOutput.aux`).
- `CosmosPolicy`: `encode_observation` (VAE with the eval's channels-last layout, proprio tiled into the gt latents),
  `sample_actions` (the RES sampler, `noise_seed` = the reference's per-call numpy noise), `forward` (the training loss,
  with the reference's random draws: epsilon `torch.randn` on the global CUDA RNG, then the hybrid sigma). Config
  switches for the reference's quirks: `noise_seed`, `vae_temporal_window`, `dit.rope_buffers_dtype`.
- `CosmosPolicyProcessor` (training: samples in the policy's input format, stacked; see T): the eval's image
  pipeline (flip, JPEG, PIL resize, center crop), proprio from `meta.robot_states`, T5 table lookup, float64
  action unnormalization. `convert_cosmos_policy_checkpoint.convert_release`: the release (every model key covered;
  dropped: training counters, the bf16 RoPE buffers, TE `_extra_state`) + the Wan2.1 VAE.
- Env side: `openram/envs/libero.py` adds `meta.robot_states` and `reseed` (the DETERMINISTIC per-step
  reseeding); `openram.eval.libero.evaluate(reseed=)`.

## Environments and assets (on <host>)
- `~/openram/third_party/cosmos-policy/18a2acc`; `~/openram/envs/cosmos_ref` (Python 3.10.18, their `uv.lock`,
  `scripts/setup_cosmos_policy_ref.sh`; TE / flash-attn / natten wheels fetched on a host with GitHub into
  `~/openram/cache/wheels/cosmos_policy`); `~/openram/envs/cosmos_parity` (Python 3.12, torch 2.7.0+cu128, torchvision
  0.22.0, Pillow 12.0.0: the reference's; identical CUDA libraries, checked with `uv pip freeze`).
- `~/openram/models/nvidia/Cosmos-Policy-LIBERO-Predict2-2B` (3.9 GB), `~/openram/models/Wan-AI/Wan2.1-T2V-1.3B/
  Wan2.1_VAE.pth` (508 MB), `~/openram/models/jadechoghari/libero-assets` (409 MB, = LIBERO's assets),
  `~/openram/data/LIBERO-Cosmos-Policy` (22 GB), converted policy `~/openram/runs/cosmos_convert/policy`.

## Parity
**E, open loop** (`scripts/parity/cosmos_policy_infer.py ref|ours|compare`, <host> GPU 7, 2026-12-05): 8 policy calls
(4 suites x 2 calls of the reference's own DETERMINISTIC episodes, task ids 0 / 3 / 5 / 8), every recorded tensor
bit-identical: the model's video input, the VAE latents (8 / 8), the 5 x 8 denoising calls (noisy input, sigma, given
latents, mask, network input / timesteps / text / fps / padding, network output, x0: 40 / 40 each), the final latents,
the float64 env actions and the value. Fixed on the way: (1) the reference's latents come from its `rectified_flow`
scaling and `sigma_data` 1 (not the EDM defaults of its config classes); (2) its VAE `temporal_window` is 16;
(3) its RoPE frequency ranges are bf16-rounded buffers; (4) its eval video is a channels-last view, which changes
cuDNN's convolution arithmetic in the VAE (contiguous input: VAE latents off by up to 3e-2, then every action).
Running the TE kernels' torch re-expressions is needed for (5) bit-exact RMSNorm / RoPE.

**E, closed loop** (`scripts/parity/cosmos_policy_closed_loop.py`, both sides simulating in envs/cosmos_ref, EGL
without MSAA, deterministic reference run with seed 195): libero_spatial, 10 tasks x 2 trials: **133 / 133 policy calls
identical** (sha1 of both model images and of the bf16 proprio, the task, the float64 action chunk, the value) and
**20 / 20 episodes with the same outcome** (20 / 20 successes on both sides). All four suites x 10 tasks x 3 trials:
**1162 / 1162 policy calls identical, 120 / 120 episodes with the same outcome** (both 30 / 30 / 30 / 29 =
119 / 120: libero_spatial / object / goal / 10; `~/openram/runs/cosmos_cl/all3`, 2026-12-05). Re-checked open loop after
the final refactor and re-conversion: still all bit-identical.

**T, training step** (`scripts/parity/cosmos_policy_train.py ref|ours|compare`, one GPU without FSDP, <host> GPU 7,
2026-12-05): a batch of 3 reference dataset samples (a demo, a successful and a failed rollout sample; the two rollout
ones value-function samples), bf16 as its `LowPrecisionCallback`, the same RNG seeds, the released checkpoint as init.
- **The reference is not reproducible run to run as shipped**, so both sides run deterministically: (1) cuDNN
  deterministic instead of the trainer's `benchmark` (timed algorithm choice: its own loss on the same batch and seeds
  0.0037104 with benchmark vs 0.0037039 without); (2) the DiT's attention on SDPA's math backend (patched into the
  reference's `attention`; ours via `sdpa_kernel` around the DiT only, the VAE keeps its SDPA): flash attention, the
  reference's choice on A100, accumulates dQ with float atomics (two identical reference runs: 20 / 567 gradients
  identical), and so does memory-efficient attention even under `torch.use_deterministic_algorithms(True)` (26 / 567);
  with the math backend two reference runs agree on 567 / 567; (3) `use_deterministic_algorithms(True)`,
  `CUBLAS_WORKSPACE_CONFIG=:4096:8`.
- Result: **loss (0.0037200143560767174), noisy latents, sigma, x0 prediction and all 567 / 567 parameter gradients
  bit-identical**. This needed the backward of TE's kernels re-expressed as autograd functions (RMSNorm dx, RMSNorm
  dgamma over the backward kernel's CTA grid, fused-RoPE backward; probe `cosmos_policy_infer.py te`: 0 differences)
  and the grid's occupancy: `TE_RMSNORM_BWD_CTAS_PER_SM` = 12 on A100 (8 / 14 / 16 / 32 leave 1-5 q / k norm weight
  gradients one bf16 ulp off; the random-input probe `dgamma_probe` could not tell them apart).
- **Optimizer, through our trainer, 1 and 2 GPUs** (`scripts/parity/cosmos_policy_train_multi.{sh,py}`, <host>,
  2026-12-06, runs `cosmos_t1` / `cosmos_t2`, **TRAIN_PARITY_PASS** on both): the reference's step as its trainer runs
  it (`training_step`, backward, `GradClip`: `nan_to_num` + `clip_grad_norm_` at 1.0 on the bf16 gradients, its TE 2.2
  `FusedAdam` with master weights, lr 1e-4 constant (the schedule's peak), wd 0.1, betas 0.9 / 0.99; 2 GPUs: its FSDP2,
  `net.fully_shard` + the DiT as root, as its model does with `fsdp_shard_size` 2) vs `openram.trainer.train` (FSDP2)
  from the converted release, 3 steps x 3 reference samples per GPU (rank r's step s = batch 2s + r; a demo, a
  successful and a failed rollout sample each), RNGs seeded per rank and step, the determinism settings above.
  Every step, every rank: loss identical; gradient norm identical (1 GPU: 0.1611, 5.719, 4.063; 2 GPUs: 0.3633, 6.313,
  3.734: clipping active from the second step on); **all 567 reduced gradients identical**; **all 567 float32 master weights
  identical after every update**. What it took:
  - The update: TE's `AdamCapturableMasterFunctor` (copied, adamw mode) compiled as TE compiles it (`--use_fast_math`,
    nvcc 12.8, sm_80) in `openram/trainer/te_adam.py` (`TrainingArguments.te_adam`), JIT-built with
    `torch.utils.cpp_extension` (needs nvcc and ninja: `pip install ninja` in envs/cosmos_parity / cosmos_ref). One
    difference had to be forced: TE's binary does not contract `p - lr * update` into an FMA (its SASS: FMUL then
    FADD; ours contracted it, 6 / 1M masters off at step 2), so the product is `__fmul_rn`. Probe on 1M + random
    bf16 parameters, 5 steps, lr 1e-10 .. 1e-4: masters, exp_avg, exp_avg_sq identical to TE's FusedAdam at every
    step (the `adam` float32 re-expressions above: none exact).
  - Clipping: `torch_clipping` with `clip_dtype="bfloat16"` (torch's `clip_grad_norm_` on the gradients cast to bf16,
    exact for bf16-reduced ones: bf16 per-tensor norms, coefficient and scaled gradients; on several ranks over the
    FSDP2 shards, as its DTensor norms combine them).
  - FSDP units as the reference's (`CosmosPolicy._fsdp_modules`: blocks, final layer, timestep MLP): with the DiT as
    one unit, 2 GPUs gave 564 / 567 gradients (the timestep MLP and `t_embedding_norm`: the blocks' unit hooks change
    the order the shared timestep embedding's gradients are summed in); the one-GPU reference has no FSDP, so the
    1-GPU run sets no units. `cast_forward_inputs=False` (no mixed-precision policy there: units' float inputs, e.g.
    the RoPE angles, are not cast). `_dtype()` reads a root-unit parameter (the final layer's is a sharded float32
    master outside its unit's forward).
  - `CosmosPolicyProcessor(mode="train")` stacks samples already in the policy's input format (the reference
    dataset's).
- Not covered here: the LambdaLinear schedule (constant lr) and the data pipeline; both checked separately (P below).

**T status**: training steps bit-identical through `openram.trainer` on 1 and 2 GPUs, optimizer included (under the
determinism settings above).
Re-checked 2026-12-13 (<host>, `~/openram/runs/cosmos_tsac`) with activation checkpointing on (first an `mm_only`
policy): **TRAIN_PARITY_PASS on 1 and 2 GPUs** (the same losses, gradient norms, 567 / 567 gradients and masters every
step); the parity scripts' math-SDPA patch wraps each block (the recomputation in the backward runs the block again,
outside a `net.forward`-level context). Then with the reference's `predict2_2b_720` policy (our default; <host>,
2026-12-13): **TRAIN_PARITY_PASS on 1 and 2 GPUs** again, all 3 steps. E open loop with the release re-converted by
the refactored converter: 8 calls, all bit-identical (checkpointing is off without autograd).

## Full training run (P): deferred (user, 2026-12-13); recipe, data, base checkpoint and smoke ready
Reference: 64 H100 x batch 30 = 1920, 40k steps (~48 h), FusedAdam lr 1e-4, LambdaLinear (warm-up 1k, to 0.3 at 30k,
then 0.06), init (per the config) from the gated base DiT (`nvidia/Cosmos-Predict2-2B-Video2World`,
`model-480p-16fps.pt`, `load_ema_to_reg=True`).
- **Open question, the init** (code reading, 2026-12-13): the experiment's checkpointer is `DistributedCheckpointer`
  (`_src/predict2/checkpointer/dcp.py`), whose `keys_to_resume_during_load` loads `load_path` only if it does *not*
  end in `.pt`; the base is `hf://.../model-480p-16fps.pt`, so as shipped nothing is loaded ("Training from scratch.":
  the net keeps `init_weights()`), and nothing else in the training path loads it. The released policy was
  presumably trained from the base in NVIDIA's internal (DCP) setup. To settle before P (e.g. a reference run's log).
- **Data** (`openram/models/cosmos_policy/dataset_cosmos_policy.py`, `CosmosLiberoDataset`): a port of its
  `LIBERODataset` with the config's arguments (demos + rollouts half and half, world-model / value-function samples,
  MC returns, the "stronger" augmentation, the epoch layout `[demos][successes][failures]` with each part cycled to its
  count; files in `os.walk` order as theirs). Images are decoded per sample (theirs: every demo decoded into RAM).
  **Data parity** (`scripts/parity/cosmos_policy_data.py`, <host>, 2026-12-11, CPU, **DATA_PARITY_PASS**): the
  reference dataset on the whole set vs ours: the same length (1,101,252) and part counts (550,626 / 275,313 /
  275,313 samples from 275,313 demo, 275,313 successful and 62,506 failed rollout steps), the same (file, demo, step)
  at every index; 750 samples (250 per part: spread, the parts' ends, episode ends) with Python's and torch's RNGs
  seeded alike: all 8 keys bit-identical after each side's collation (theirs `default_collate` + the bf16 cast); the
  release's statistics and T5 table equal the dataset's.
- **Schedule**: `TrainingArguments.lambda_linear` (imaginaire's `LambdaLinearScheduler` copied); every update's lr equal
  to theirs through `LambdaLR` (tests/trainer/test_schedule.py; step 30,000 still 0.3, then 0.06).
- **Recipe** (`recipes/cosmos_policy_libero.py`, `run/cosmos_policy_libero.sh`, envs/cosmos_parity): the T settings
  (`te_adam`, `torch_clipping` + `clip_dtype="bfloat16"`, `cast_forward_inputs=False`, wd 0.1, betas (0.9, 0.99)) +
  the schedule, seed 0 + rank, 12 workers, 40k steps of a global 1,920 as GPUs x passes of 15 (`micro_batch`; on
  8 GPUs: 16 passes per step, ~8x the reference's per-GPU work per step). Differences: our sampler reshuffles each
  epoch (theirs never calls `set_epoch`: every epoch in the same order) and seeds its workers per pass.
- **Eval**: `scripts/eval_libero.py --model cosmos_policy --preset cosmos --seed {195,196,197}` (the closed-loop parity's
  settings: env seed 0 reseeded every step, 10 no-ops, 220 / 280 / 300 / 520, 256x256, chunk 16 open loop, raw
  actions); the run script evaluates all four suites for the three seeds.
- **Base checkpoint**: `model-480p-16fps.pt` holds only `net.*` (715 keys, no `net_ema.*`: `load_ema_to_reg` has
  nothing to swap), with the release's keys and shapes (all 567 DiT tensors differ from it). `convert_policy` (the
  release converter's policy half) -> `~/openram/runs/cosmos_base/policy` (<host>, 2026-12-12): every DiT tensor
  bit-identical to the file.
- **Smoke** (<host>, 2026-12-13, `~/openram/runs/cosmos_smoke`, 2 GPUs, global 60, 20 steps from the base; measured
  with the `mm_only` policy, which keeps more than `predict2_2b_720`: re-measure before P): 30 per pass OOMs on an
  A100-80GB, 15 per pass (the recipe's default `micro_batch`) peaks at 59 GB; loss 2.6 -> 1.9;
  **2.6 samples / s / GPU**, data loading negligible. 40k x 1,920 = 76.8 M samples: ~42 days on 8 A100s.
- **Deferred** (user, 2026-12-13: per-bit E and T first, the reproduction later). To resume: settle the init, choose
  the batch (the full 1,920, or e.g. 240 over 40k steps: ~5 days on 8 A100s), then `run/cosmos_policy_libero.sh`.
