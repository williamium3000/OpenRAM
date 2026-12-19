# LingBot-VA spec (port target)

Source: `Robbyant/lingbot-va` @ `7c6ffa9` (Apache-2.0; HEAD on 2026-12-04, unchanged since the survey), the released
`robbyant/lingbot-va-posttrain-libero-long` (HF rev `0e89d1e`, 2026-04-24) and its post-training set
`robbyant/libero-long-lerobot` (rev `8c0313b`). Paths below are relative to the repo root. Survey notes:
docs/survey/wam_repos.md, "LingBot-VA". The release is the *shared-backbone* model, not the paper's MoT.

## Architecture (`wan_va/modules/model.py`, `WanTransformer3DModel`, a fork of diffusers' Wan transformer)
- Wan2.2-TI2V-5B blocks (30 x [adaLN self-attention, affine-normed cross-attention to UMT5 text, adaLN FFN], 3072
  wide, 24 heads x 128, FFN 14336), shared by video and action tokens. The release's own transformer config has no
  `action_dim` (default 30) and `attn_mode: flex` (the server overrides it with `attn_mode="torch"`).
- Inputs: video latents (Wan2.2 VAE, 48 channels, /16 spatial, /4 temporal) patchified 1x2x2 and embedded by a
  **Linear** (`patch_embedding_mlp`, 192 -> 3072; Wan's Conv3d is gone); actions [30 channels, F, N, 1] by
  `action_embedder` (Linear 30 -> 3072), one token per action.
- Time: per-token timesteps (one per latent frame, repeated over its tokens); video and actions have their own time
  embedders (`condition_embedder`, `condition_embedder_action`, a deep copy); the text projection is
  `condition_embedder.text_embedder` for both.
- Heads: `proj_out` (video velocity, 4 patch positions x 48 channels per token, patch-major) and `action_proj_out`
  (Linear 3072 -> 30), after the shared adaLN output norm (`scale_shift_table` + temb).
- RoPE: 3-D (time / height / width = 44 / 42 / 42 of the head dim), positions from `get_mesh_id`: latent patch (f,
  h, w) at (f + frame offset, h, w) int64; action k of N in latent frame f at (f + (k + 1) / (N + 1), -1, -1) float32
  (between the video frames). Angles = position x float64 inverse frequencies, rounded to float32, `torch.polar` ->
  complex64; q / k rotated as complex128 (float64 pairs) and rounded back to bf16.
- Precision: every parameter bf16 at compute (the server shards the model with FSDP2,
  `MixedPrecisionPolicy(param_dtype=bf16)`, even on one GPU); the adaLN modulation (`scale_shift_table + temb.float()`),
  the FP32 LayerNorms and the gated residuals in float32, rounded to bf16 in between; the cross-attention residual
  and the output-norm modulation (`scale_shift_table + temb`, bf16) in bf16; the timestep sinusoid in float32, cast to
  the time embedder's (bf16) dtype. Attention: `F.scaled_dot_product_attention` on [B, H, L, D] transposed views
  (no mask at inference).

## Inference (`wan_va/wan_va_server.py`, `configs/va_libero_cfg.py`; ours: `LingBotVAPolicy`)
Autoregressive over chunks of `frame_chunk_size` = 4 latent frames = 16 env steps (`action_per_frame` = 4 actions per
latent frame; the VAE turns 4 frames into one latent frame, so every env step is a video frame).
- Per episode (`_reset`): empty KV caches (per block, a pool of `attn_window // 2` = 15 chunks x (128 video + 16 action
  tokens) slots, batch 2 with CFG); prompt and empty-prompt UMT5 embeddings (`_get_t5_prompt_embeds`: diffusers'
  `prompt_clean`, `T5TokenizerFast` padded / truncated to 512, `UMT5EncoderModel` in bf16, positions past the length
  zeroed).
- Chunk (`_infer`): noise `torch.randn` on the device in bf16 from the **global, unseeded CUDA RNG** (video [1, 48, 4,
  8, 16], then actions [1, 30, 4, 4, 1]). Video: 20 steps of the shift-5 schedule + a final t = 0 pass, CFG 5 (batch
  [cond, empty prompt], `uncond + 5 (cond - uncond)`); in the first chunk latent frame 0 is the observed latent at
  t = 0. Actions: 50 steps of the **shift-0.05** schedule + a t = 0 pass, no guidance (but still batch 2: the cond
  half is used); in the first chunk the first latent frame's actions are 0 at t = 0; unused action channels are
  zeroed before every pass. Every step's pass attends to the cache + itself and frees its slots again; the final
  t = 0 passes keep their K/V as "predicted". `video_exec_step` (-1) truncates the video schedule (partial denoising;
  not used).
- Sampler (`utils/scheduler.py`, `FlowMatchScheduler(shift, sigma_min=0, extra_one_step=True)`): sigmas =
  linspace(1, 0, n + 1)[:-1] shifted (s u / (1 + (s - 1) u)), t = 1000 sigma, Euler `x + v (sigma_next - sigma)` (bf16
  sample, float32 sigmas), the step found by `argmin |timesteps - t|`.
- Cache write-back (`_compute_kv_cache`, after the client executed the chunk): drop the predicted K/V, VAE-encode the
  executed steps' frames (streaming encoder: the causal-conv cache carries over the whole episode; the first call
  encoded the first frame alone), prepend the first latent in the first chunk, and write video then actions at t = 0
  as observed. The actions written are the *predicted* ones (`state=action` from the client), re-normalized.
- Images: per camera [T, 128, 128, 3] uint8 -> float32 -> bilinear resize to 128 (identity) -> / 255 * 2 - 1 ->
  bf16; both cameras as the VAE batch; latent mean / std normalization in float32 (`(mu - mean) * (1 / std)`),
  latents of the two cameras side by side -> [1, 48, T', 8, 16]. VAE = diffusers `AutoencoderKLWan` in bf16.
- Actions: model space = q01 / q99 quantiles -> [-1, 1] over the 30-channel layout (LIBERO: channels 0-6 = the 7-d
  delta EEF + gripper; release stats in `va_libero_cfg.norm_stat`); out: `(a + 1) / 2 (q99 - q01 + 1e-6) + q01`
  (`(a + 1) / 2` in bf16), channels 0-6, float32, **gripper continuous** (not binarized).
- Code vs paper: code 20 video / 50 action steps (+1 each) for LIBERO (25 / 50 for RoboTwin) vs the paper's 3 / 10;
  no asynchronous execution, no FDM grounding loss; the client's `imagine` flag is never read.

## LIBERO-Long eval protocol (`evaluation/libero/client.py`, `launch_{server,client}.sh`)
- `libero_10` only (the checkpoint is LIBERO-Long only), tasks 0-9, **50 episodes per task** (`--test-num 50`),
  episode i = init state i; a **new `OffScreenRenderEnv` per episode**, `camera_heights = camera_widths = 128`, **no
  env seed** (fixture placement on `reset` comes from the unseeded global numpy RNG; the published number is not
  seeded).
- Reset: `env.reset()`, `set_init_state`, then **5 steps of `[0] * 7`** (gripper 0, not -1).
- Observations: `agentview_image[::-1]`, `robot0_eye_in_hand_image[::-1]` (**vertical flip only**), no resize, no
  state input.
- Loop: `while env.env.timestep < 800` (the 5 settle steps count; checked only between chunks, so an episode can run
  to 800 + 15): one chunk; execute its actions one by one (the first chunk skips its first 4 actions: 12 steps, then
  16 per chunk), stop at `done` (success); every executed step's observation is collected and sent back with the
  predicted actions (`compute_kv_cache`).
- Server: `torch.distributed.run --nproc_per_node 1`, `--config-name libero`; noise from the unseeded CUDA RNG.
- Reported (README): LIBERO-Long **98.5 +- 0.5** (Spatial / Object / Goal 98.5 / 99.6 / 97.2 come from other
  checkpoints, not released). Issue #121: a from-scratch run of the released recipe reached 77.8 on LIBERO-Long.

## Training (`wan_va/train.py`, `configs/va_libero_train_cfg.py`, `dataset/lerobot_latent_dataset.py`)
- Data: one sample = one whole episode segment (`action_config` in `episodes.jsonl`) as precomputed VAE latents per
  camera (`latents/chunk-000/<cam>/episode_{i}_{start}_{end}.pth`, bf16, with the T5 embedding of the task and the
  sampled `frame_ids`); cameras side by side in latent width; batch size 1. The released LIBERO-Long set ships these
  latents (the extractor itself is not released). Actions: the frames from `frame_ids[0]`, prefixed by
  `4 * frame_stride` zero actions (the first latent frame's, raw zeros *before* normalization), quantile-normalized,
  clipped to +-1.5, 30-channel layout with a channel mask. Text: 10% of samples get the empty prompt's embedding
  (`cfg_prob`).
- Noise (`_add_noise`): one timestep per latent frame (shared over the batch), `sample_timestep_id` = floor(1000 u)
  on the 1000-step training grid; video shift 5, action shift 0.05; with p = 0.5 (one coin per batch) the clean video
  copy is noised at its own per-frame timesteps from ids in [500, 1000) (sigma <= ~0.83) and those timesteps are fed
  as its time condition; actions never. `chunk_size ~ U{1..4}`, `window_size ~ U{4..64}` per step.
- Forward (`forward_train`): the whole batch packed into one sequence [noisy video | clean video | noisy actions |
  clean actions], padded to a multiple of 128, FlexAttention (`torch.compile`d, fixed tile sizes) with the
  block-causal teacher-forcing mask (`FlexAttnFunc._get_mask_mod`): chunk c's video has frame id 2c, its actions
  2c + 1; clean sees clean with id <= its own, noisy sees clean with id < its own and noisy with the same id, all
  within one sample and |id difference| <= window. So a chunk's actions see the *clean same-chunk video* (inverse
  dynamics on the future), the video never sees the current chunk's actions.
- Loss: velocity (noise - x0) MSE, per-frame `bsmntw` weights (Gaussian bump over the training timesteps), per-frame
  mean then mean (actions over the used channels), `latent_loss + action_loss`, each / grad-accumulation steps.
- Optimizer: AdamW (fused) lr 1e-5, betas (0.9, 0.95), eps 1e-8, wd 0.1, 10 warmup steps then constant, grad clip 2.0,
  FSDP2 (float32 masters, bf16 compute, float32 reduce) with per-block activation checkpointing; LIBERO: 5000 steps,
  batch 1 x 8 GPUs x grad-accumulation 10 (global 80 segments); init = `wan22_pretrained_model_name_or_path`
  (`robbyant/lingbot-va-base`).

## Port (`openram/models/lingbot_va`)
- `LingBotVATransformer` keeps the release's parameter names (`convert_lingbot_va_checkpoint.py` loads the diffusers
  folder strictly; UMT5 and the VAE renamed to our `backbone/wan` modules with StarVLA's rules). Inference arithmetic
  is the reference's op for op (see Precision); the KV cache (`LayerKVCache`) is the reference's slot allocator (slot
  order = the order of keys in attention, so it matters for bit parity).
- `LingBotVAPolicy` is stateful: `encode_observation` gets the frames observed since the previous call (the first
  frame on the episode's first call) and writes them to the cache with the executed actions; `sample_actions` returns
  the steps to execute (12 in the first chunk, then 16) in env units. Noise: the device's default generator in bf16
  (eval with `device_noise`).
- `LingBotVAProcessor`: frames -> [1, cameras, 3, T, H, W] in [-1, 1] float32, prompt and empty prompt token ids
  (`WanTokenizer`: `prompt_clean` without ftfy, identical on LIBERO's ASCII instructions).
- Backbone reuse: UMT5 = `backbone/wan/text_encoder.py` (bit-equal to transformers' `UMT5EncoderModel` in bf16 per
  StarVLA's port), VAE = `backbone/wan/vae.py` called chunk-wise with a carried cache; the DiT is LingBot's own (linear
  patch embedding, action stream, complex RoPE at arbitrary positions, KV cache), not `backbone/wan/dit.py`.

## Reference env (`envs/lingbot_ref` on <host>)
torch 2.9.0+cu126, torchvision 0.24.0, diffusers 0.36.0, transformers 4.55.2 (requirements.txt; the HF README says
transformers 5.0.0), numpy 1.26.4, **Python 3.11** (the README pins 3.10.16; openram needs >= 3.11, and the torch build,
which decides the kernels, is the pinned one). `flash_attn` is only imported (`attn_mode="torch"` at inference): the
parity scripts register a stub module. Repo at `third_party/lingbot-va` (7c6ffa9); release at
`models/robbyant/lingbot-va-posttrain-libero-long` (23 GB), post-training set at `data/robbyant/libero-long-lerobot`.
LIBERO simulator: `envs/starvla_libero` (official LIBERO 8f1084e with robosuite 1.4.0, MuJoCo 3.2.3, Python 3.10; the
reference only says "the official instructions"), for both sides.

## Parity results (<host>, one A100, envs/lingbot_ref)
1. **Open loop** (`scripts/parity/lingbot_va.py`): the reference server's own `VA_Server.infer` (`libero` config,
   single-process torch.distributed + FSDP2 as `launch_server.sh`) vs `LingBotVAPolicy`, one episode of LIBERO-Long
   training video (episode 0) fed with the client's protocol (first frame, then 12 and 16 frames per chunk, the
   predicted actions written back), 4 chunks, the CUDA RNG seeded alike before each chunk: **PARITY_PASS**, every
   check identical: the prompt / empty-prompt UMT5 embeddings, the first latent, every transformer call's output
   (21 video passes + 51 action passes per chunk, CFG batch 2, and the 2 cache write-back passes), all 30 blocks' KV
   caches after each chunk and each write-back (keys, values, valid slots, ids, predicted flags) and the actions:
   1350 checks (225 in the first chunk, 375 in each later one).
   Found on the way: (a) transformers 4.55 does *not* keep UMT5's `wo` in float32 under `torch_dtype=bf16`
   (`_keep_in_fp32_modules` applies to float16 only): the text encoder is plain bf16, our `WanTextEncoder` is
   bit-equal to it; (b) einops' `rearrange(actions, 'b c f h w -> b (f h w) c')` is a strided view, not a copy: the
   action embedder's GEMM on a contiguous copy differs in the last bf16 bit (max 0.002), which grows to 0.12 in the
   actions over 50 steps, so ours feeds the same strided view.
2. **Closed loop** (`scripts/parity/lingbot_va_closed_loop.{py,sh}`): the reference server + its LIBERO client
   (websocket, as released) vs `openram.eval.libero.evaluate` with `--preset lingbot` settings, EGL without MSAA, env
   seeded per episode and the CUDA RNG once (both sides). LIBERO-Long task 0, 2 episodes: **PARITY_PASS**, all 37
   policy calls identical (sha1 of every uint8 frame sent, float32 actions executed), episodes identical (success at
   287 / 281 steps). **All 10 tasks x 2 episodes (init states 0, 1): PARITY_PASS**, all 375 policy calls
   identical, all 20 episodes identical in success and steps: 19 / 20 successes on both sides (task 7 trial 1 fails
   at 796 steps, i.e. it ran into the 800-timestep limit; successes take 166-463 steps). Episodes beyond 15 chunks
   exercise the KV cache's eviction. ~1.5-2 min per episode per side on one A100 (21 + 51 passes of the 5B DiT per
   chunk), so the full 500-episode LIBERO-Long eval is ~15 h on one GPU (not run).
3. **Training step** (`scripts/parity/lingbot_va_train.{py,sh}`, 2 A100s, torchrun; 3 steps x 2 ranks, released
   LIBERO-Long samples 42 / 32 / 120 / 29 / 478 / 70 = 60-85 latent frames each, init = the released LIBERO-Long
   transformer, `cfg_prob` 0, accumulation 1, RNGs seeded with 42 + rank on both sides): the reference `Trainer`
   (FSDP2 per attn1 / attn2 / ffn / block / model, checkpoint-wrapped blocks, fused AdamW, LambdaLR) vs
   `openram.trainer.train` (FSDP2 per attention / FFN / block, `fused_adamw`, `hf_warmup` 10 steps, `min_lr_ratio` 1,
   clip 2.0, float32 reduction, `cast_forward_inputs=False`).
   - LR identical every step (0, 1e-6, 2e-6). Losses: ours logs the mean over ranks, which equals the mean of the
     reference's per-rank losses to all printed digits (step 0: video 0.0773206726, action 0.0507682711); on one rank
     they are bit-equal. So are all random draws (per-frame timesteps, noise, the noisy-history coin, chunk / window
     sizes) and the FlexAttention forward.
   - **PARITY_PASS** (2 GPUs, full model): every gradient shard (835 / 835 per rank) and every parameter shard after
     the update (839 / 839 per rank) bit-identical at all 3 steps on both ranks. **1 GPU** (the 5B model's float32
     masters + AdamW states do not fit one A100, so both sides keep the first 10 blocks: `torchrun --nproc-per-node 1
     ... {ref,ours} --layers 10`, one GPU each): 295 / 295
     gradients and 299 / 299 parameters identical at all 3 steps. The reference against itself (`ref2`) is also
     bit-identical (the FlexAttention backward is deterministic).
   - Found on the way (first run: losses equal, 31 / 835 gradients; bisected by which gradients matched: block 29, the
     head and `scale_shift_table` did, every block below did not, so block 29's input gradient differed):
     (a) **bf16 gradient accumulation order of q / k / v.** The reference shards `attn1`, `attn2` and `ffn` as FSDP2
     units of their own and calls `attn1(h, h, h)`; FSDP2's pre-forward hook passes a unit's inputs through one
     autograd function (`RegisterPostBackwardFunction`), so the three bf16 gradients of `h` are summed in argument
     order, (dq + dk) + dv. Ours took `h` once and fed it to `to_q` / `to_k` / `to_v` directly: the engine summed
     them in its execution order, another rounding. Fix: `Attention.forward(q, k, v)` with separate inputs, and the
     reference's units (`_fsdp_modules = ("Attention", "FeedForward", "Block")`; `shard` now wraps children before
     parents). The gradients are then identical; (b) **fused AdamW** (the reference's `fused=True`; ours was the
     foreach kernel): the parameters after the first non-zero lr differed (4 / 839). `TrainingArguments.fused_adamw`;
     (c) `load_release` replaced the meta VAE by a real one after `post_init` froze it, leaving it trainable (no
     gradients, so no numeric effect; it was logged and kept fp32 masters): it is frozen now.

## Full training run (P): 94.0 vs the release's 96.0 in the same harness (reported 98.5)
- Reference recipe (`va_libero_train_cfg.py`, `run_va_posttrain.sh` with NGPU=8): init `robbyant/lingbot-va-base`
  (rev `68b7bc1`; only the transformer differs from the release: UMT5, VAE and tokenizer files have the same hashes),
  the released LIBERO-Long latent set (500 episode segments), 5000 optimizer steps of 8 GPUs x 1 segment x 10
  accumulation passes (global 80 per step: 400k segment passes, 800 epochs of the 500), AdamW (fused)
  lr 1e-5 (10 warmup steps from 0, then constant), betas (0.9, 0.95), wd 0.1, clip 2.0, `cfg_prob` 0.1, noise
  augmentation p = 0.5, random chunk 1-4 / window 4-64. Judged against: the release's LIBERO-Long success (README
  98.5) and issue #121's from-scratch reproduction (77.8).
- Ours: `recipes/lingbot_va_libero.py`, `run/lingbot_va_libero.sh` (train, then the 500-episode LIBERO-Long eval),
  in envs/lingbot_ref. The settings of the training-step parity (T) plus: `load_release(release, transformer=base)`;
  `LingBotLatentDataset` (`openram/models/lingbot_va/dataset_lingbot_va.py`, a port of `LatentLeRobotDataset`); the
  processor's train mode returns one pass per segment (segments differ in length) and the trainer runs a step as
  those passes, gradients reduced once (`train` accepts a list of per-pass input dicts from the processor); the empty
  prompt's embedding computed at start on the GPU (bit-identical to transformers' UMT5 on the GPU, i.e. the reference
  server's `_get_t5_prompt_embeds("")`; the `empty_emb.pt` the parity scripts use was computed on the CPU and differs
  in its one non-zero row by up to 0.004). Deviations: the per-epoch shuffle (seed 42 over all ranks, as their
  `DistributedSampler`) is dealt to ranks / passes in another order; our RNGs are seeded; saves every 1000 steps
  (theirs 200).
- **Data parity** (`scripts/parity/lingbot_va_data.py`, envs/lingbot_ref, <host>, 2026-12-06, **DATA_PARITY_PASS**):
  the reference's `MultiLatentLeRobotDataset` (`libero_train` config, cfg_prob 0.1) vs ours on all 500 indices,
  torch's RNG seeded alike before each item: **500 / 500 samples bit-identical** (bytes of latents, text embedding,
  actions, action mask; also after each trainer's collation: their `default_collate` batch of one vs our pass), the
  text dropped on 52 of them on both sides; the masked action channels are -0.0 in all 500 (the reference's
  `x * mask` with x = -1), reproduced.
- **Smoke run** (2 A100s, `runs/lbva_smoke`, full 5B model, the recipe with `batch_size=1` = a global batch of 2 instead
  of 80, 300 steps): loss (video + action) per 50-step window 0.366, 0.292, 0.262, 0.262, 0.273, 0.257 (action 0.196
  -> 0.119, video 0.170 -> 0.138); 58.5 GB peak per GPU; 1.06 segments / s on 2 GPUs (0.53 per GPU).
- **Cost of the full run**: 400k segment passes at ~0.53 / s per A100 = ~210 A100-hours: **~26 h on 8 A100-80GB** (the
  reference's layout; 10 passes per GPU per step, ~20 s per step), ~53 h on 4, ~105 h on 2; the full model fits 2 GPUs
  (58.5 GB). Plus the LIBERO-Long eval, ~15 A100-hours (500 episodes, one GPU; less split over GPUs).
- Eval: `scripts/eval_libero.py --model lingbot_va --preset lingbot --suites libero_10` (500 episodes).
- **Run** (<host>, 4 A100s, 2026-12-08/09, `runs/lingbot_va_libero`: the recipe, 5000 steps of a global 80 as 4 GPUs x
  20 passes): LIBERO-Long **94.0** (470 / 500). The release with the same eval (`runs/lingbot_released_eval`, tasks
  0-4 and 5-9 on two GPUs): **96.0** (480 / 500; 97.6 / 94.4 per half); reported 98.5; issue #121's from-scratch
  run 77.8.
- **The 2-point gap, located** (`runs/lingbot_task04`, 2026-12-13/15): the 500-episode runs pair per (task, trial)
  (same init states); McNemar p = 0.18 overall, and 8 of the 10 tasks match (382 vs 381). The gap sits in tasks 0 and 4;
  with seeds 1 / 2 added (50 episodes per task per seed, `--preset lingbot --seed`): task 0 ours 143 / 150 vs release
  148 / 150 (noise), task 4 ("white mug on the left plate...") ours 130 / 150 vs 145 / 150 on every seed: a real
  deficit of our step-5000 weights. `step_004800` on task 4 (seeds 42 / 1 / 2): 45 + 46 + 47 = 138 / 150, 8 episodes
  better than step 5000: about half the deficit is late-training fluctuation between the last two saves; only these
  two checkpoints were kept (`save_max` 2), so an earlier-checkpoint sweep would need a re-train.
