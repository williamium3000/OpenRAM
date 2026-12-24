# DreamZero (port target and parity record)

Source: `dreamzero0/dreamzero` @ `ab790c1` (HEAD, 2026-04-19; Apache-2.0), arXiv 2602.15922. Checkpoint
`GEAR-Dreams/DreamZero-DROID` @ `96ad344` (46 GB safetensors without the TensorRT files; DiT + UMT5 + CLIP + VAE,
every parameter of the model). Paths below are relative to `groot/vla/model/dreamzero/`.

Scope (2026-11-30): E (per-bit inference) + T (per-bit training step), no full training run.

## Which code revision
The checkpoint was trained before the first public commit (`91661d6`, 2026-02-04). Its `config.json` names
`wan_flow_matching_action_tf.WANPolicyHead`, which exists from `964fc1f` on, and the training code only from
`0ca1cfe` (2026-02-14). For the 14B DROID path the later changes are no-ops (5B-only branches, a shape check, the
I2V `y` mask built from the VAE output shape instead of the pixel shape: equal for 14B). One numerical difference:
`91661d6` torch.compiled the whole DiT (`_forward_blocks`); HEAD compiles only the encoders. We target HEAD.

## Architecture (`modules/wan_video_dit_action_casual_chunk.py`: `CausalWanModel`)
- Wan2.1-I2V-14B DiT (dim 5120, 40 layers, 40 heads, ffn 13824, I2V cross-attention: 512 UMT5 text tokens + 257
  CLIP ViT-H/14 tokens from block 31 of 32, cross-attn norm with affine weights), patch (1, 2, 2), input 36 channels
  (16 noisy latents + 4 first-frame mask + 16 VAE latents of the first frame followed by zeros, `encode_image`).
- Views: the 3 DROID cameras (180 x 320) are center-cropped (0.95) and resized to 176 x 320, then tiled 2 x 2: the
  wrist view stretched to double width on top (each column repeated), exterior 1 bottom-left, exterior 2 bottom-right
  -> 352 x 640 -> latents 44 x 80 -> 880 tokens per latent frame.
- Chunks: 2 latent frames + 24 action tokens + 1 state token. Action tokens: GR00T N1.5's category-specific MLP
  encoder (one category) with a sinusoidal timestep code; state: 2-layer MLP; actions decoded by a 2-layer MLP. Action
  and state tokens get 1D RoPE from their own tables (`freqs_action`, `freqs_state`, indexed by chunk). A chunk's video
  and actions share one timestep (`decouple_video_action_noise` false); the state token takes it too.
- RoPE is complex float64 (`torch.polar` tables built on CPU), attention FlashAttention-2 varlen
  (`modules/wan2_1_attention.py`: the server sets `ATTENTION_BACKEND=TE`, which falls back to FA2 without Transformer
  Engine, as on H100 and our A100s).
- Text: "A multi-view video shows that a robot {task} The video is split into three views: ... The robot {task}"
  (task lower-cased; ftfy + whitespace cleaning; UMT5 512 tokens; positions past the length zeroed for every row of
  the batch: a batch quirk). Negative prompt: the Wan default Chinese-style list in English (`DreamTransform`).

## Training (`action_head/wan_flow_matching_action_tf.py: WANPolicyHead.forward`)
- Clip: 33 frames (1 + 4 chunks x 8), 9 latent frames; 4 x 24 = 96 actions (relative joint positions, q01/q99 to
  [-1, 1]), 4 states. Flow matching on a 1000-step grid with shift 5 (`FlowMatchScheduler`), uniform timestep ids
  per latent frame, then shared within each chunk (frame 0 keeps its own random timestep and is in the loss: a quirk).
- Random draws in order: video noise (CUDA), timestep ids (CPU `randint`), action noise (CUDA).
- Teacher forcing in one sequence [clean video (t = 0); noisy video; actions; states]: clean chunk i sees the first
  frame and the clean frames up to its end (window 9 frames); noisy chunk i and its actions see the clean frames
  before the chunk, the noisy chunk, its actions and its state; states see only themselves. Implemented as Python
  loops of FlashAttention calls (we keep the calls one for one: FlashAttention's results depend on the call shapes,
  and the backward's gradient accumulation order on the graph).
- Loss: per-frame video MSE x Gaussian-bump weight of the frame's timestep + action MSE (masked) x weight.
- Precision: DeepSpeed ZeRO-2 bf16 (bf16 weights, fp32 masters), AdamW lr 1e-4 (config) / 1e-5 (training_args),
  betas 0.95 / 0.999, wd 1e-5, cosine with 5% warmup, grad clip 1.0 (HF default), global batch 128 on 128 GPUs,
  100k steps. The DiT runs under `torch.autocast(bf16)`, CLIP + the I2V VAE encode too; T5 and the clip VAE encode
  without autocast. Training config also has `tf32: true`.
- Known reference issues: identical shuffle seed on every rank (#91); full checkpoints even for LoRA (#90); train vs
  inference state-token visibility (#61, below); text CFG at inference without text dropout in training.

## Inference (`lazy_joint_video_action`, served by `socket_test_optimized_AR.py`)
- Client protocol (DROID sim-evals `eval_utils/run_sim_eval.py`, RoboArena): one 180 x 320 frame per camera per call,
  a call every 8 env steps (`open_loop_horizon=8`), joint position + gripper state; actions [24, 8] (absolute
  joints = predicted relative + current joints; gripper absolute, binarized at 0.5 by the client).
- Server frame accumulation (`ARDroidRoboarenaPolicy`): the first call of a session uses its one frame, later calls
  the last 4 received frames (front-padded with the first). 4 frames are duplicated (each twice) and prefixed with
  their first frame -> 9 frames -> 3 latent frames, of which the last 2 are written to the KV cache (real
  observations, never the predicted latents).
- Per call: (re)start the episode when the instruction changes, the call has 1 frame, or the cache holds 9 latent
  frames (then the current frame becomes the new first frame); prefill new clean frames into a per-prompt KV cache
  (cond and negative prompt); denoise the next chunk with UniPC (order 2, bh2, 16 steps, shift 5) from noise drawn
  from a fresh `torch.Generator("cuda").manual_seed(1140)` in bf16 (video, then actions from the same seed).
- DiT reuse: only steps [0, 1, 2, 6, 10, 13, 14, 15] run the DiT (`NUM_DIT_STEPS=8` default mask), the others reuse
  the last velocity. The cosine-similarity skipping (> 0.95 skip 4, > 0.93 skip 2) is the `DYNAMIC_CACHE_SCHEDULE`
  alternative, off by default (ours: `dynamic_step_skip`). `--enable-dit-cache` sets an env var nothing reads.
- CFG (scale 5) on the video velocity only; actions use the conditional velocity.
- At inference all new tokens (video, actions, state) attend to the cache and to each other: unlike training, the
  state token sees everything and video sees actions of the same chunk only through full attention (#61).
- torch.compile (`mode="reduce-overhead", fullgraph=True`): UMT5 forward, CLIP vision forward, VAE encode
  (`post_initialize`), and the two UniPC update functions (class decorators); the server raises
  `torch._dynamo.config.recompile_limit` to 800. Inductor kernels round differently from eager (fused float32
  arithmetic), so per-bit parity needs our port compiled the same way (`DreamZeroPolicy.compile_like_reference`).

## Closed-loop sim eval: not feasible on our servers
DROID sim-evals (`arhanjain/sim-evals` @ 3a6b0e8) and PolaRiS run on Isaac Sim 5 / Isaac Lab 2.2 with RTX
rendering, which needs RT cores: A100s are not supported. The only RTX machine (the vast.ai RTX PRO 6000 instance) is
reserved for training. Parity is therefore checked open loop on DROID data, through the server's exact call protocol.

## Port (`openram/models/dreamzero/`)
- `wan21.py`: Wan2.1 VAE encoder (non-tiled, per-sample causal chunks) and CLIP ViT-H/14 vision tower.
- `modeling_dreamzero.py`: DiT (`forward_train`, `forward_cached`), UniPC, the policy (stateful `EpisodeState`).
- `processing_dreamzero.py`: the eval transforms, q99 (de)normalization, relative actions, `RoboArenaFrames`.
- `convert_dreamzero_checkpoint.py`: released checkpoint -> openram policy + processor (decoder dropped).
- Deviations: no ftfy text cleaning (checked: ftfy changes none of the 123,259 DROID task strings); the training
  data pipeline (sharded DROID sampler,
  random crop, color jitter, relative-action chunking) is not ported: `mode="train"` stacks samples in the reference's
  training format.

## Servers
- Env `envs/dreamzero_ref` (`scripts/setup_dreamzero_ref.sh`): Python 3.11, torch 2.8.0+cu129, flash-attn 2.8.3,
  transformers 4.51.3, diffusers 0.30.2, peft 0.5.0, numpy 1.26.4 (+ openram's deps); runs both the reference and ours.
- `models/GEAR-Dreams/DreamZero-DROID` (46 GB), `models/Wan-AI/Wan2.1-I2V-14B-480P/google/umt5-xxl` (tokenizer),
  `data/GEAR-Dreams/DreamZero-DROID-Data` (meta + episodes 0-3), `third_party/dreamzero/ab790c1`.

## Parity results

### E: open-loop inference (`scripts/parity/dreamzero_e.sh`, `dreamzero_ref.py` + `dreamzero.py`)
The reference is the server's own policy object (`GrootSimPolicy` behind `ARDroidRoboarenaPolicy.infer`, with the
server's `ATTENTION_BACKEND=TE`, recompile limit 800 and torch.compile), fed as the DROID sim-eval client feeds it:
one frame per camera every 8 steps of DreamZero-DROID-Data episodes 0 and 1 (`load_episode`: LeRobot mp4 decoded with
PyAV, joints / gripper from `observation.state`), 6 calls each (so 4 normal chunks, then the KV-window restart and one
more chunk). Ours: `DreamZeroProcessor` + `RoboArenaFrames` + `DreamZeroPolicy.compile_like_reference()`, same env.
Every stage is compared (both prompts' T5 embeddings, CLIP tokens, I2V `y`, VAE latents, the 8 DiT runs x 2 prompts:
video and action velocities, the denoised latents, the final [24, 8] joint actions).

- **12 / 12 calls bit-identical at every stage** (both episodes: first call, 3 KV-cached chunks, the KV-window
  restart from the current 4-frame call's last frame, and one more chunk): prompt embeddings, CLIP tokens, `y`, VAE
  latents, all 16 DiT velocities per call, denoised latents and the final [24, 8] actions.
- The one layout subtlety: the reference's tiled uint8 images are channel-major in memory (a numpy transpose view,
  strides observed in the server: [B, T, H, W, C] with C outermost after T). On a restart call the CLIP input is a
  slice of that; with our first channels-last layout our compiled CLIP recompiled for another layout and the restart
  calls differed (CLIP max |diff| 1.6, actions up to 0.25 rad). `DreamZeroProcessor` now builds the same layout
  (found with `TORCH_LOGS=recompiles` and the input strides logged in a reference rerun, run `dreamzero_e_strides`).
- Eager vs compiled: the reference's numbers depend on its torch.compile (eager CLIP differs by up to 1.75 already at
  call 0), so `compile_like_reference` is needed for parity; with it ours matches compiled graph for graph.

### T: training step (`scripts/parity/dreamzero_t.sh`, `dreamzero_train.py`)
Cut model: DreamZero-DROID's first 2 DiT blocks (1.14 B trainable) + the full UMT5 / CLIP / VAE, bf16 as DeepSpeed,
one 33-frame DROID clip (episode 0, tiled by our processor; random normalized states / actions), seeds per step,
then AdamW on float32 masters (DeepSpeed's bf16 update: lr 1e-5, betas 0.95 / 0.999, eps 1e-8, wd 1e-5, clip 1.0).

- As the reference runs (flash-attn `deterministic=False`): the reference does not repeat itself: two forward /
  backward passes with the same seed give 26 / 101 identical gradients. Ours vs reference: loss bit-identical,
  25 / 101 gradients identical, max |diff| 9.8e-4, grad norm 14.063287 vs 14.063290.
- With deterministic kernels on both sides (`--deterministic`: flash-attn's deterministic backward and
  `torch.use_deterministic_algorithms`): **3 / 3 steps bit-identical**: loss (1.3428349, 0.8234789, 1.2933202), all
  101 gradients, grad norms (14.063210, 8.475478, 8.291140) and all 101 updated parameters.
- Through both trainers, 2 GPUs (`scripts/parity/dreamzero_train_multi.{sh,py}`, <host>, 2026-12-05, runs
  `dreamzero_t2`, **TRAIN_PARITY_PASS**): the reference's `VLATrainer` (HF Trainer, transformers 4.51.3) with DeepSpeed
  0.20.2 ZeRO-2 (`configs/deepspeed/zero2.json`; the full-finetune script's `zero2_offload.json` moves the optimizer
  to the CPU, which the cut model does not need) and the recipe's arguments (AdamW lr 1e-5, betas 0.95 / 0.999, eps
  1e-8, wd 1e-5 on its decay group, cosine with 5% warmup, clip 1.0, bf16 + tf32, batch 1 per GPU) vs
  `openram.trainer.train` (FSDP2, `DreamZeroProcessor` in `mode="train"`), same cut model, 4 steps, deterministic
  kernels on both sides. Batch k = a 33-frame clip of episode k % 4 from frame 33 * (k // 4) (random normalized
  states / actions); rank r's step s = batch 2s + r on both sides (theirs: accelerate's `IterableDatasetShard`), torch
  seeded per rank and step. Every step on both ranks: loss identical; per step: gradient norm identical (0 ulps; 15.09,
  11.82, 10.14, 6.48: clipping active), lr identical, **all 101 reduced gradients identical**, **all 101 float32
  masters identical after every update**. Our settings: `hf_weight_decay=True` (= their groups: no decay on LayerNorm
  parameters and biases; the same 60 decayed tensors), `hf_warmup`, `deepspeed_clipping`, the default bf16 cast of
  float inputs (HF Trainer casts float inputs to DeepSpeed's bf16 too). The same script on 1 GPU (`dreamzero_t1`):
  all identical too (4 steps, 101 / 101 gradients and masters per step).
- Not covered: the reference's DROID dataset sampling / augmentation (`mode="train"` takes samples in its format).
