# SmolVLA spec

Source: `huggingface/lerobot` **v0.4.0** (`f25ac02`, 2025-10-23), `src/lerobot/policies/smolvla/`, Apache-2.0. Paper:
arXiv 2506.01844. Released LIBERO checkpoint: `HuggingFaceVLA/smolvla_libero` @`6721902` (2025-09-17; its first commit
is empty, the second "Migrate policy to PolicyProcessorPipeline system" uploads everything: the model was trained with
the pre-pipeline code and converted by `migrate_policy_normalization.py`). Paths below: `policies/smolvla/...`,
`envs/...`, `scripts/...` = `src/lerobot/...` at v0.4.0.

Why v0.4.0: the first release with both the processor pipeline (the checkpoint's format; merged 2025-09-18, #1452) and
the LIBERO env (#1984, 2025-09-22). Its SmolVLA, normalizer, tokenizer and LIBERO env code is numerically identical to
the first main commit with both (`25384727`); v0.4.0 ships a pip-compiled `requirements-ubuntu.txt` (torch 2.7.1,
transformers 4.57.1, mujoco 3.3.7, robosuite 1.4.0, numpy 2.2.6, `huggingface/lerobot-libero@main` = `48929ba`),
which `envs/smolvla_ref` installs (`scripts/setup_smolvlm_ref.sh`).

## The released checkpoint
- `config.json`: `n_obs_steps 1`, `chunk_size 50`, **`n_action_steps 1`** (the eval replans every step),
  `max_state_dim / max_action_dim 32`, `resize_imgs_with_padding (512, 512)`, `tokenizer_max_length 48`,
  `num_steps 10`, `use_cache true`, `freeze_vision_encoder true`, `train_expert_only true`, `train_state_proj true`,
  `vlm_model_name "HuggingFaceTB/SmolVLM2-500M-Instruct"` (no such repo on the Hub: the weights in the file are what
  count), `load_vlm_weights true`, `attention_mode cross_attn`, `prefix_length 0` (= no prefix padding),
  `pad_language_to longest`, **`num_vlm_layers 0` (= all 32 layers kept)**, `num_expert_layers -1` (= 32),
  `self_attn_every_n_layers 2`, **`expert_width_multiplier 0.5`**, `min_period 4e-3`, `max_period 4.0`; optimizer /
  scheduler presets lr 1e-4, betas (0.9, 0.95), eps 1e-8, wd 1e-10, clip 10, warmup 1000, decay 30000 to 2.5e-6.
  Inputs `observation.images.image`, `observation.images.image2` (3x256x256), `observation.state` (8); output
  `action` (7). Normalization `MEAN_STD` for state and action, identity for images.
- So it is **not** a fine-tune of `lerobot/smolvla_base` (16 VLM layers, 0.75 expert) despite its model-card tag:
  full 32-layer SmolVLM2-500M + a 32-layer expert of width 480.
- `model.safetensors`: VLM and expert bf16, except float32: `state_proj`, `action_in_proj`, `action_out_proj`,
  `action_time_mlp_{in,out}` and the expert's cross-attention `k_proj` / `v_proj` (odd layers; replaced by plain
  `nn.Linear` after the bf16 expert was built). `vlm.lm_head` is stored (unused).
- Normalizer stats (`policy_{pre,post}processor_step_*_normalizer_processor.safetensors`): state / action mean, std
  (float32), eps 1e-8.

## Network (`modeling_smolvla.py`, `smolvlm_with_expert.py`)
SmolVLM2-500M (`SmolVLMForConditionalGeneration`, transformers 4.57): SigLIP-B/16 vision tower (12 layers, 768, 512 px
-> 32x32 patches), connector = pixel shuffle x4 + Linear(12288 -> 960, no bias) -> 64 tokens per image, Llama text
model (32 layers, 960, 15 heads / 5 KV heads, head_dim 64, RMSNorm 1e-5). The action expert: the same Llama layer
structure at width 480 (`intermediate = 1280`, from `get_intermediate_size`), q 15 x 64, kv 5 x 64.

- **Prefix** (`embed_prefix`): per camera `embed_image` (vision tower in bf16 with no patch mask, connector)
  x sqrt(960) in bf16; language tokens embedded x sqrt(960) (bf16 x a Python float); `state_proj` (float32) of the
  state zero-padded to 32. `torch.cat` promotes the prefix to **float32**. Attention: images + language bidirectional,
  state its own block (`att_masks` 0... then 1), padding from the language mask; positions = cumsum(pad) - 1.
- **Suffix** (`embed_suffix`): `action_in_proj` (float32) of x_t [B, 50, 32]; sine-cosine time embedding of width 480
  (periods 4e-3 .. 4, computed in float64 on CUDA, cast to float32); concat -> `action_time_mlp_in` -> SiLU ->
  `action_time_mlp_out`. Attention (`make_att_2d_masks`, big_vision's mask_ar): images + language attend among
  themselves, the state token attends to them, each action token attends to the prefix and to the actions up to itself
  (causal among the 50 actions).
- **Layers** (`SmolVLMWithExpertModel.forward`): for each of the 32 layers, even layers (`layer_idx % 2 == 0`, and
  every layer while filling the KV cache) run **self-attention over the concatenated prefix + suffix** (each stream's
  own RMSNorm and q/k/v, concatenated along the sequence); odd layers run **cross-attention**: the prefix attends to
  itself, the expert queries attend to the prefix's keys / values passed through the expert's own float32 `k_proj` /
  `v_proj` (320 -> 320). RoPE (`apply_rope`, theta 10000 in float32, not the model's 100000) on q and k; expert positions
  restart at 0 in cross layers. Attention is eager: q, k in float32, scores x head_dim^-0.5, masked with
  `finfo(float32).min`, softmax in float32, probs cast to v's dtype (bf16), `probs @ v`. Then per stream: o_proj,
  `+=` residual **in place** (so a float32 prefix residual becomes bf16 after the first layer), `.clone()`,
  RMSNorm, MLP, `+=` residual. Final norms per stream. `action_out_proj` (float32) on the last 50 suffix outputs.
- **Inference** (`sample_actions`): prefix forward once filling the KV cache (keys after RoPE, values), then 10 Euler
  steps from t = 1 (noise) with dt = -0.1 (float32 tensors; `while time >= -dt / 2`), each a suffix-only forward over
  the cache (prefix pad mask + suffix causal mask; suffix positions continue after the prefix's). Noise:
  `torch.normal(0, 1, [B, 50, 32])` on the **global CUDA RNG** (`set_seed(cfg.seed)` once at the eval start).
  Output: the first 7 of 32 dims.
- **Training** (`forward`): t ~ Beta(1.5, 1) x 0.999 + 0.001 (`torch.distributions.Beta` on the CPU, then to the
  device), noise `torch.normal` on CUDA (noise drawn first, then time); x_t = t * noise + (1 - t) * a; target
  u = noise - a; loss = MSE(u, v) per element over **all 32 dims and all 50 steps**: v0.4.0 reads the padding mask
  from `batch["actions_id_pad"]` (a typo, fixed in #1717, 2026-03), so padded steps count; the padded action dims
  count too (fixed in #3133). The VLM is frozen and kept in eval mode (`train_expert_only`); trainable: expert
  (bf16 weights, AdamW on bf16), the float32 projections, `state_proj`.

## Pre / post-processing (the checkpoint's `policy_{pre,post}processor.json`)
Pre: rename (identity), batch dim, task + `"\n"`, tokenizer (SmolVLM2's GPT2 tokenizer, `padding="longest"`,
right padding with `<|im_end|>` = 2, `max_length 48`, truncation; mask -> bool), **to CUDA**, normalize
`(x - mean) / (std + 1e-8)` on the GPU (state; and action targets in training). Images: the env's uint8 HWC frames
(256x256, rotated 180 degrees) -> float32 CHW / 255 on the CPU (`preprocess_observation`), then in the model
`resize_with_pad` to 512 (`F.interpolate` bilinear, `align_corners=False`, no antialias; no padding for square
inputs), `* 2 - 1`. Post (json order): **to CPU**, then `x * std + mean`. Actions are raw LIBERO actions (gripper
-1 open / +1 close, continuous), sent to the env as float32.

## LIBERO eval protocol (`lerobot-eval --env.type=libero`, `envs/libero.py`, `scripts/lerobot_eval.py`)
- One vector env per (suite, task) built up front (`OffScreenRenderEnv`, 256x256, `env.reset()` at construction),
  `eval.batch_size` envs each; tasks run sequentially (`max_parallel_tasks 1`), each task's episodes in batches.
- `reset(seed)`: `env.seed(seed)`, **`set_init_state(init_states[episode_index])` before `env.reset()`**
  (`episode_index` = the env's slot in the vector env: 0 with batch size 1) (the reset
  then re-samples the fixtures from the seeded numpy RNG: the init-state files are effectively unused; fixed in #2817,
  2026-01), then 10 no-op steps (`[0]*6 + [-1]`). Seeds: `cfg.seed` (default 1000) + episode index within the task.
- Observation: both cameras rotated 180 degrees (no resize), state = eef pos, `quat2axisangle(eef quat)` (robosuite),
  gripper qpos (float64 -> float32).
- Policy call every step (`n_action_steps 1`), max steps per suite 280 / 280 / 300 / 520 (spatial / object / goal /
  10); success = `check_success()` at a step; `torch.backends.cuda.matmul.allow_tf32 = True`, cudnn benchmark.
- Reported: `pc_success` per suite and overall. Episodes per task: `--eval.n_episodes` (default 50 with
  `eval.batch_size` 50: 50 envs per task built up front and a batched policy; the LeRobot LIBERO docs run
  `--eval.batch_size=1 --eval.n_episodes=10` and recommend 10 per task). **Our protocol: 10 per task, batch 1** (one
  observation per call, as our runner), seed 1000, one process per suite (= `lerobot-eval --env.task=<suite>`).

## Training data
`HuggingFaceVLA/libero` at the revision on the Hub at training time: `affa19c` (2025-09-05, LeRobot v2.1, 1693
episodes / 273,465 frames / 40 tasks, images as PNG in parquet, 256x256, keys `observation.images.image`,
`observation.images.image2`, `observation.state`, `action`). **It is `physical-intelligence/libero` with renamed keys**:
26 episodes (0, 1, 500, 999, 1000, 1692 and 20 random) compared on the server, every PNG byte string, action, state
and task index equal; tasks.jsonl equal. So the training data is our lossless v3.0 copy of physical-intelligence/libero
(`openram/data/libero_openpi.py`, frame for frame equal to the PNGs, docs/models/pi05.md). Converted to v3.0 on the Hub
2025-09-19; the v0.4.0 dataset reader needs v3.0. The released VLM tensors equal `HuggingFaceTB/SmolVLM2-500M-Video-
Instruct`'s (rounded to bf16; all 489 incl. `lm_head`): the VLM was frozen, and the config's
"HuggingFaceTB/SmolVLM2-500M-Instruct" is that model's earlier name (the Hub redirects renamed repos).

## Training recipe (lerobot v0.4.0 `lerobot-train --policy.type=smolvla` with the checkpoint's config)
- Policy: SmolVLM2 weights (`load_vlm_weights`), all 32 layers, frozen (eval mode); the expert built by
  `AutoModel.from_config` (transformers' init: Linear N(0, 0.02)) in bf16, its cross k / v and the projections plain
  `nn.Linear`s (torch's init) in float32. Trained: expert (bf16 weights updated in bf16: AdamW states bf16, no masters),
  the float32 set.
- Optimizer preset: AdamW lr 1e-4, betas (0.9, 0.95), eps 1e-8, weight decay 1e-10, over all parameters (the frozen
  ones get no gradient); `clip_grad_norm_` 10 (accelerate -> torch's: per-tensor norms in the gradient dtype, bf16
  rounded); `CosineDecayWithWarmup`: from 1 / 1001 linearly to 1 over 1000 steps, then 0.5 (1 + cos(pi * step /
  30000)) on the absolute step to 2.5e-6 / 1e-4 at 30,000, flat after; both lengths scaled by steps / 30,000 if the run
  is shorter.
- Loop: accelerate (DDP, `find_unused_parameters`, no mixed precision), `set_seed(1000)`, TF32 matmuls, cudnn
  benchmark, DataLoader `shuffle=True`, `num_workers` 4, no image augmentation by default; chunks of 50 actions
  (`delta_timestamps`, edge-padded, `action_is_pad` unused by the loss in v0.4.0).
- Steps / batch of the release: not published (its train_config.json was not uploaded). lerobot's LIBERO docs train
  with `--steps=100000 --batch_size=64` (later version); the paper's LIBERO numbers come from smolvla_base fine-tunes.
## Port (`openram/models/smolvla/`, backbone `openram/models/backbone/smolvlm/`)
- `models/backbone/smolvlm` (shared with SimVLA, docs/models/simvla.md): the vision tower + connector are used as
  transformers runs them; of the text model only the layers' weights, RMSNorm and MLP (SmolVLA has its own attention).
- `SmolVLAPolicy`: `vlm` (`SmolVLMModel`, the first `backbone.text.num_layers` layers), `expert` (Llama layers of width
  `expert_hidden_size`, odd layers' k / v = float32 Linear 320 -> 320), the five float32 projections. `to_dtype` keeps the
  reference's dtypes (bf16 everything else); `layers_forward` = `SmolVLMWithExpertModel.forward` (training: both streams,
  no cache; inference: the prefix filling a KV cache, then 10 suffix-only steps over it), the eager float32 attention,
  the in-place residual writes into the bf16 o_proj outputs, the `.clone()` after the first residual. Images resized and
  scaled on the device in `embed_prefix`; state / action targets z-scored on the device; noise and t from the global
  RNGs in the reference's order (`forward`), CPU-generator noise at inference. Frozen: `vlm` (eval mode).
- `SmolVLAProcessor`: frames as float32 CHW / 255, task + "\n" through `tokenizers` on SmolVLM2's tokenizer.json (no
  special tokens added: = transformers' GPT2 tokenizer), padded to the batch's longest; padded action steps = the last
  valid one (the reference's dataset clamps). Out: `x * std + mean` on the CPU.
- `convert_smolvla_checkpoint.py`: names (`model.vlm_with_expert.vlm.model.*` -> `vlm.*`, `...lm_expert.*` -> `expert.*`,
  `model.*` -> `*`), the stored dtypes checked against the policy's, config + statistics from config.json / the
  normalizer safetensors.
- Eval: `scripts/eval_libero.py --model smolvla --preset lerobot` (`openram.envs.libero` with `lerobot=True`: seed + trial,
  init state 0 before the reset, float32 actions, success also on `check_success()`; 280 / 280 / 300 / 520; replan 1;
  one CPU generator per episode; TF32). Trainer additions used by the recipe: `lerobot_schedule=(warmup, decay)`.

## Parity results
1. **Open loop** (`scripts/parity/smolvla.py`, envs/smolvla_ref, <host>, 2026-11-30): lerobot's `SmolVLAPolicy` +
   pre / post-processors from the checkpoint vs ours on 4 observations (raw 256x256 frames, float64 state, same
   CPU-generator noise): prefix embeddings, the normalized chunk [1, 50, 7] and the executed float32 action
   **identical** (PARITY_PASS).
2. **Closed loop, small** (`scripts/parity/smolvla_closed_loop.py`, envs/smolvla_ref, <host>, EGL without MSAA): the
   reference's own LIBERO eval in-process (`create_libero_envs` + `eval_policy_all`, start seed 1000, its pre / post
   processors, noise replaced by one CPU `Generator(1000)` per episode) vs `evaluate(lerobot=True,
   noise_per_episode=True)` with one env worker; libero_spatial + libero_10 tasks 0-2, 2 trials: **3,662 / 3,662 policy
   calls identical** (sha1 of both float32 frames and the state, the task, the float32 env action), **12 / 12 episodes
   same outcome** (6 / 12 successes on both sides) (CLOSED_LOOP_PASS; `runs/smol_cl_small`).
3. **Training steps, one GPU** (`scripts/parity/smolvla_train.py`, <host>, 2026-11-30, **TRAIN_PARITY_PASS**): lerobot
   v0.4.0's `update_policy` (accelerate, `SmolVLAPolicy.forward`, `clip_grad_norm_` 10, the optimizer / scheduler
   presets with a 60-step schedule: 2 warmup steps, then cosine) vs `openram.trainer.train` (FSDP2 one rank, bf16
   weights without masters, `lerobot_schedule=(2, 60)`, `torch_clipping`), from the reference's freshly built policy
   (its SmolVLM2 + random expert copied to ours), 4 steps x 4 physical-intelligence/libero samples, global RNGs seeded
   1000 before the first step: every step's **loss, lr, gradient norm and all 299 gradients identical; all 299 trainable
   tensors identical after 4 steps**. (Before `torch_clipping`, the trainer's DTensor norm differed in the 4th digit:
   7.6221 vs 7.6125, harmless only while the norm stays under 10.)
4. **Training steps, two GPUs** (same script under `torchrun --nproc-per-node 2` on both sides: DDP with bf16 gradient
   all-reduce vs our FSDP2 reduce-scatter; each rank 2 samples; first run with seeds 1000 + rank on both sides, which
   lerobot does not do: `set_seed(cfg.seed, accelerator)` seeds every rank alike (accelerate's `device_specific=False`),
   so all ranks draw the same noise and times; the recipe and the harness now do the same, `seed_per_rank=False`): mean loss, lr, gradient norm, **all
   299 reduced gradients and all 299 trainable tensors after 4 steps identical** (TRAIN_PARITY_PASS). Two ranks only
   (no 4 free GPUs): with more ranks the reduction order may differ (then a bound gate as StarVLA's).

5. **Closed loop, whole suites, first run** (`runs/smol_smolvla_full/<suite>/`, <host>, 2026-11-30, 10 trials per
   task, the same per-episode noise on both sides): libero_object **17,258 / 17,258 calls, 100 / 100 episodes, 83 %
   both**, libero_goal **15,632 / 15,632, 100 / 100, 73 % both** (CLOSED_LOOP_PASS); libero_spatial (first difference
   at call 4,699, 97 / 100 same outcome, 83 vs 82 %) and libero_10 (call 13,222, 91 / 100, 34 vs 35 %) FAILED, both on
   the frame (the state equal). Root cause: lerobot's `_make_envs_task` builds each task's env with a `reset()` at
   construction, which advances the scene's RNG before the first episode; ours did not, so scenes with articulated
   fixtures (drawers, stove, microwave: libero_spatial task 4, libero_10 tasks 3 / 8 / 9) started from other poses.
   Fixed: `LiberoEnv(lerobot=True)` resets once on construction.
6. **Closed loop after the fix, task subsets first** (`runs/smolvla_clfix_spatial`, task 4 only): FAILED from call 0,
   with the inputs identical (sha1, state, task) and the action apart (0.0117): two more harness causes, neither in
   the port. (a) cudnn benchmark (lerobot's default) times convolution algorithms at run time and may pick another one
   on a shared GPU, so identical inputs give different outputs; both sides now run deterministic cuDNN
   (`deterministic_cudnn` in the harness). (b) The reference run on one task is not the reference run on the suite:
   lerobot's own eval of the whole suite vs of task 4 alone diverge at call 808 with identical actions (the simulator
   carries state across the suite's tasks), so only whole-suite runs are compared.
7. **Closed loop, whole suites, after both fixes** (`runs/smolvla_clfull/<suite>`, <host>, 2026-12-04, 10 trials per
   task): libero_object and libero_goal **identical** (17,437 / 17,437 and 15,520 / 15,520 calls, 100 / 100 episodes,
   84 % and 74 % both); libero_spatial FAILED at call 4,889, the first frame of task 4's second episode (the state
   equal; 97 / 100 same outcome, 85 vs 82 %). Root cause: on termination (success) lerobot's `LiberoEnv.step` itself
   calls `reset()`, unseeded, before the next episode's seeded reset; like the construction reset, this extra reset
   moves the articulated fixtures' start. Fixed: `LiberoEnv(lerobot=True)` resets unseeded after a successful step.
8. **Closed loop, whole suites, after the third fix** (ours rerun against run 7's reference recordings, `ours2.pt`):
   libero_spatial **13,635 / 13,635 calls, 100 / 100 episodes, 85 % both**, libero_object **17,437 / 17,437, 100 /
   100, 84 % both**, libero_goal **15,520 / 15,520, 100 / 100, 74 % both**, libero_10 **44,245 / 44,245, 100 /
   100, 31 % both** (CLOSED_LOOP_PASS): the closed loop is identical on all four suites.

**Reproduction** (`recipes/smolvla_libero.py`, `runs/smolvla_libero_r1`, 100,000 steps, batch 64, lerobot's LIBERO
docs' setting; released-checkpoint protocol above, 10 trials per task): step 100,000 **73.75** (spatial / object /
goal / 10 = 86 / 93 / 78 / 38). lerobot's own eval of the released checkpoint (run 8's reference side: the harness's
noise, no MSAA, deterministic cuDNN): 85 / 84 / 74 / 31 = 68.5 (run 5's, with cudnn benchmark: 83 / 83 / 73 / 34 =
68.25). The four fixture-scene tasks re-evaluated after the construction-reset fix
(`eval/step_100000_fix_{spatial,10}`): the same successes (5 / 10, 9 / 10, 3 / 10, 2 / 10). All four suites re-evaluated
after the third fix (`eval/step_100000_v3`, the env side now identical to lerobot's): **73.75** again (89 / 93 / 76 /
37), vs the released checkpoint's 68.5 under the same harness.

## Deviations from the reference
- Eval noise: lerobot draws `torch.normal` on the global CUDA RNG (seeded once by `set_seed(1000)`, so it depends on the
  order of all calls of the run); ours one CPU generator per episode (seeded 1000): the same distribution, reproducible
  per episode. The parity harnesses inject ours into the reference.
