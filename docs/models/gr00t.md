# GR00T N1.7 spec

Source: `NVIDIA/Isaac-GR00T` @`708617f` (2026-11-17, HEAD when the port started; the N1.7 release commits are
`23ace64` 2026-04-17 and `1a1837f` 2026-07-06), code **Apache-2.0**. Paths below: `gr00t/...` at 708617f.
Released checkpoints: `nvidia/GR00T-N1.7-LIBERO` @`6585403` (one folder per suite; weights under the **NVIDIA Open
Model License**, "built on NVIDIA Cosmos"), base `nvidia/GR00T-N1.7-3B` @`373d34e`. VLM: `nvidia/Cosmos-Reason2-2B`
(gated; see "Environment").

## The released LIBERO checkpoints
- Uploaded 2026-03-18, **before** the public N1.7 code (2026-04-17): they were trained with NVIDIA's internal code
  (`experiment_cfg/config.yaml`: `groot.vla.omni`, 16 GPUs x batch 64 = global **1024**, `max_steps 40000`, AdamW
  lr 1e-4, cosine, warmup ratio 0.05, wd 1e-5, grad clip 1.0, DeepSpeed ZeRO-2, bf16 + tf32, `state_dropout_prob 0.2`,
  from an internal post-trained base `cr2_pretrain_n17_egoscale_ft_200ksteps_lr2e-5`), and stopped at
  `global_step18000` (libero_10, libero_goal), `26000` (libero_object), `20000` (libero_spatial). The public README's
  recipe (8 GPUs, 20k steps, global batch 640, from `nvidia/GR00T-N1.7-3B`) is not literally what produced them.
  So there is no public "checkpoint-time" code revision: inference parity is against the public code that loads and
  evaluates them (the README's instructions), at 708617f.
- `config.json` (`Gr00tN1d7`): `select_layer 16` (the VLM's first 16 of 28 decoder layers), `backbone_embedding_dim
  2048`, `action_horizon 40`, `max_state_dim / max_action_dim 132`, DiT 32 layers x 32 heads x 48 (`input_embedding_dim`
  1536), `hidden_size 1024`, `use_alternate_vl_dit`, `attend_text_every_n_blocks 2` (default), VL self-attention
  4 layers x 32 heads x 64, `use_vlln`, `add_pos_embed`, `num_inference_timesteps 4`, Beta(1.5, 1.0), `noise_s 0.999`,
  1000 timestep buckets, `use_flash_attention`, `max_num_embodiments 32`; no `strict_*_padding_mask` (= off).
- `processor_config.json`: `libero_sim` modalities: video `image`, `wrist_image` (1 frame); state `x y z roll pitch yaw
  gripper(2)`; action the same 7 keys, **16 steps**, all ABSOLUTE; `use_percentiles` (q01 / q99 min-max to [-1, 1],
  clipped), `use_albumentations`, `shortest_image_edge 256`, `crop_fraction 0.95`, `formalize_language`,
  `state_dropout_prob 0.2`, color jitter (0.3, 0.4, 0.5, 0.08). `embodiment_id.json`: `libero_sim` -> projector 2.
  `statistics.json` (per suite): the normalization statistics the processor uses.
- Weights: bf16 safetensors, the whole model (VLM vision + 16 layers + embeddings + tied `lm_head`, action head).

## Inference path (`gr00t/policy/gr00t_policy.py`, `gr00t/model/gr00t_n1d7/*`, `gr00t/model/modules/*`)
- `Gr00tPolicy`: `AutoModel.from_pretrained(ckpt)` (fp32 build; the backbone `Qwen3VLForConditionalGeneration` with
  flash-attention 2, its decoder cut to `select_layer` layers), `.to(device, bfloat16)` (**everything bf16, the RoPE
  `inv_freq` buffers too**), no autocast. Inputs: floats cast to bf16 on the CPU before the device.
- Processor (eval): state min-max (float64 math stored in float32, `2x - 1` in float32, clip) zero-padded to 132;
  images albumentations `SmallestMaxSize(256, INTER_AREA)` -> `FractionalCenterCrop(0.95)` (243 px at offset 6) ->
  `SmallestMaxSize(256, INTER_AREA)`; text lower-cased, `[^\w\s]` removed; Qwen3-VL chat template, one user turn
  (both images, then the text), **no generation prompt**, left padding; `embodiment_id` 2.
- Backbone: `hidden_states[-1]` of the 16-layer decoder (before the final norm); `image_mask = ids == <|image_pad|>`,
  `attention_mask == 1`.
- Action head: `vlln` LayerNorm -> 4 BasicTransformerBlocks (affine LayerNorms, self-attention, GELU-tanh FF, no mask);
  state token = per-embodiment MLP (132 -> 1024 -> 1536); noise `torch.randn([B, 40, 132], bf16)` on the **default CUDA
  generator**; 4 Euler steps (t = 0, 250, 500, 750 buckets, dt 0.25): action encoder (per-embodiment W1, sinusoidal time,
  W2 + swish, W3) + learned positions, `[state, actions]` through the AlternateVLDiT (odd blocks self-attention; even
  blocks cross-attention to the VL tokens, block i % 4 == 0 the text tokens, else the image tokens, as boolean SDPA
  masks repeated per head; AdaLayerNorm on the timestep embedding), per-embodiment decoder, last 40 tokens.
- Decode: `[:, :16, :7]`, `(clip(a) + 1) / 2` (float32) `* (q99 - q01) + q01` (float64), cast to float32.

## Eval protocol (`examples/LIBERO/README.md`, `gr00t/eval/rollout_policy.py`, `gr00t/eval/sim/LIBERO/libero_env.py`)
- Server `run_gr00t_server.py --use-sim-policy-wrapper`, client `rollout_policy.py --n-episodes 10 --max-episode-steps
  720 --n-action-steps 8 --n-envs 5` per task env (`libero_sim/<task name>`). The reported tables are /200 per suite.
- Env: `OffScreenRenderEnv(256x256, ignore_done=True)`; **no LIBERO init states**: every episode starts from
  `env.reset()` (robosuite's random placements; seeded only when `--seed` / `GR00T_EVAL_SEED` is set: first reset
  `seed + i` per env, later resets unseeded); **no wait steps**; images `[::-1, ::-1]`; state eef pos, axis-angle,
  gripper qpos (cast to float32 by the gym Box); actions: gripper `sign(2g - 1)`, inverted.
- `MultiStepWrapper`: 8 of the 16 actions per call, `max_episode_steps 720` (all suites), terminate on success;
  `gymnasium.vector.AsyncVectorEnv` (5 envs, spawn, gymnasium 0.29.1 inline autoreset): the policy gets batches of 5
  observations; episodes are counted until >= n_episodes have finished (the success rate is over all finished ones).
- Policy noise: unseeded by default (the global CUDA RNG); deterministic only with `--seed`.
- Reported (README table): spatial 97.65, goal 97.5, object 98.45, 10 94.35.

## Environment (<host>)
- `envs/gr00t_ref` (`scripts/setup_gr00t_ref.sh`): Python 3.12, their uv.lock pins (torch 2.9.0 cu128, transformers
  4.57.3, diffusers 0.35.1, flash-attn 2.8.3, albumentations 1.4.18, opencv-python-headless 4.11.0.86, numpy 1.26.4)
  plus their LIBERO client pins (LIBERO 8f1084e, robosuite 1.4.0, mujoco 3.3.1, gymnasium 0.29.1); one env for both
  sides and ours, plus pyarrow 19.0.1 (openram's data code; their lock's pyarrow 23.0.1 refuses NumPy 1.26 on import). It has no FFmpeg libraries
  for torchcodec: the T-parity samples are read in envs/openram.
- `nvidia/Cosmos-Reason2-2B` is gated and our token lacks approval. Its config.json, preprocessor / video preprocessor
  configs, chat_template.json, tokenizer files have **the same git blob ids** as `Qwen/Qwen3-VL-2B-Instruct`'s (HF API,
  2026-12-04); only `model.safetensors` differs, and the GR00T checkpoints contain every backbone weight GR00T runs. So
  `models/nvidia/Cosmos-Reason2-2B` links Qwen3-VL-2B-Instruct's files (the reference loads its weights, then the
  checkpoint overwrites them). For our port only the config and tokenizer are read.
- Assets: `models/nvidia/GR00T-N1.7-LIBERO/<suite>` (weights + configs + trainer_state, no optimizer / DeepSpeed
  states), `models/nvidia/GR00T-N1.7-3B`, `models/Qwen/Qwen3-VL-2B-Instruct`, `third_party/Isaac-GR00T/708617f`;
  data: `data/lerobot/IPEC-COMMUNITY/libero_*_no_noops_1.0.0_lerobot` (already there).

## Port (`openram/models/gr00t/`)
- Backbone: `models/backbone/qwen3_vl` (transformers 4.57.0 port, flash-attention 2) with Cosmos-Reason2-2B's sizes
  and 16 layers. Head: re-implemented / copied (Apache-2.0, marked) from `gr00t/model/modules/{dit,
  embodiment_conditioned_mlp}.py` and diffusers 0.35.1, sharing the DiT blocks' arithmetic with StarVLA's QwenGR00T
  head (copied, not imported). Normalization statistics live in the config (per suite, from `statistics.json`).
- Training path (forward): the reference's draws in order (state dropout `torch.rand`, noise `torch.randn` on the
  device, Beta time on the CPU), masked MSE on the velocity / mask sum. Processor training mode: their albumentations
  train transform (random crop + ColorJitter in random order, replayed across the views) re-implemented in cv2 with
  the same global-RNG draws, state dropout via `random.random()`, targets min-max normalized and padded to [40, 132]
  with their mask (steps past the episode end masked; their loader only samples full chunks).
- The vision patch `Conv3d` gets its input in `channels_last_3d`, as their `Qwen3Backbone` forces it (a pre-hook in
  `Gr00tPolicy`; it selects the cuDNN kernel, hence the bits).
- Convert: `python -m openram.models.gr00t.convert_gr00t_checkpoint <ckpt_dir> <vlm_dir> <out_dir>`.

## Parity results (<host>, envs/gr00t_ref, A100)
**E, open loop** (`scripts/parity/gr00t_open_loop.py`, 2026-12-05): observations of their LIBERO env (`reset(seed=i)`,
the suite's tasks in turn), calls of batch 1, 1 and 5 (the 5 mixes tasks, so prompts of different lengths: left padding,
flash-attention's varlen path); per call the model inputs (ids, mask, grids, bf16 pixels, bf16 state, embodiment), the
backbone's last hidden state, the VL features, the state features, the normalized chunk [B, 40, 132] and the decoded
actions [B, 16, 7]: **all `torch.equal` on all four suites** (libero_10 / goal / object / spatial checkpoints).
One fix was needed: their `Qwen3Backbone` feeds the vision patch `Conv3d` a `channels_last_3d` input (a cuDNN speed
workaround for torch >= 2.9); a contiguous input selects another kernel (patch embedding off by up to 0.0156 in bf16,
hidden states by up to 6.5). `Gr00tPolicy` registers the same pre-hook. The rest (LayerNorms in bf16 without autocast
vs our backbone's float32 LayerNorm, RoPE buffers rounded to bf16, the AlternateVLDiT's boolean SDPA masks) came out
bit-equal as written.

**E, closed loop** (`scripts/parity/gr00t_closed_loop.py`): their rollout harness in-process (5 async envs,
`--seed 0` semantics, 8 of 16 actions per call, 720 steps, terminate on success) with their policy vs ours.
With `scripts/parity/no_msaa` (MuJoCo without MSAA: its multisample resolve is not bit-reproducible; a first run with
MSAA diverged at the first frame of libero_10 task 2, state equal, images not), 10 episodes per task, seed 0, all four
suites (2026-12-05): **every policy call identical** (images / states / tasks hashes, float32 actions [5, 16, 7]) and
**every episode outcome identical** (CLOSED_LOOP_PASS):

| suite | policy calls (ref = ours) | successes (ref = ours) |
|---|---|---|
| libero_10 | 935 | 93 / 101 (tasks: 10, 10, 7, 10, 9, 10, 10, 10, 9, 8/11) |
| libero_goal | 330 | 101 / 101 |
| libero_object | 448 | 101 / 101 |
| libero_spatial | 317 | 101 / 101 |

(Their harness counts episodes until >= 10 have finished per task with 5 envs, hence 11 on some tasks. These are
10-episode, seed-0 runs without MSAA, not the README's 20-episode protocol: 92.1 / 100 / 100 / 100 vs reported
94.35 / 97.5 / 98.45 / 97.65.)

**T** (`scripts/parity/gr00t_train.py`, one A100, deterministic kernels on both sides): their training step as the
README recipe runs it on several GPUs (the model as `Gr00tN1d7Pipeline._create_model` loads it: fp32, VLM frozen,
`state_dropout_prob 0.2`; their processor in training mode + collator; `Gr00tTrainer` with AdamW lr 1e-4, wd 1e-5,
cosine, warmup ratio 0.05, clip 1.0, bf16 + tf32 and their DeepSpeed ZeRO-2 config, which `experiment.run` selects for
every multi-GPU run) vs `openram.trainer.train` (`hf_weight_decay`, `hf_warmup`, `deepspeed_clipping`, bf16 params with
float32 masters), continuing from the released libero_10 weights, 4 steps x 4 IPEC libero_10 samples, Python / NumPy
RNGs seeded per step before the batch and torch's before the forward: per step the model inputs (ids, mask, grids,
pixels, state, actions, action mask, embodiment), the loss, the gradient norm, the lr and all 537 trainable gradients
identical; the 537 float32 masters identical after the 4 steps (**TRAIN_PARITY_PASS**, 2026-12-05). Losses
0.0057678, 0.0065002, 0.0314941, 0.0158691; grad norms 0.26495, 0.27765, 0.92789, 0.55256.
What it took: the augmentation's RNG draws in their order, including the two `random.choice([256])` of albumentations'
`SmallestMaxSize` (it draws its size from a one-element list, which still consumes Python's generator), and
transformers' weight-decay groups (no decay on LayerNorm parameters and bias / norm names, decayed group first:
`TrainingArguments.hf_weight_decay`, added to openram/trainer, off by default).

## Plan / status
1. E open loop: done, all four suites bit-identical.
2. E closed loop: done, all four suites identical call by call (runs/gr00t_cl/{libero_10b,libero_goal,libero_object,
   libero_spatial}/).
3. T: done (one GPU, 4 steps). A 2-GPU run (their ZeRO-2 partitioning across ranks) is not done.
4. P (not launched): recipe sketch below.

## Open items
- `scripts/eval_libero.py` has no GR00T preset: their env side (no init states, unseeded `reset()` placements, no wait
  steps, 720 steps, 5 async envs batched per call, episodes counted until >= n finished) differs from
  `openram.eval.libero`'s; the closed-loop parity uses their harness with our policy. A faithful preset needs a
  batched multi-env mode in the shared eval: not added.
- The tiny CPU test's overfit check is relaxed (lr 1e-3, 8 Euler steps, action error drop >= 30 %; it reaches ~40 %
  in 1500 steps): the head learns, but slower than StarVLA's QwenGR00T tiny head.
- Training samples past an episode end (their loader never draws them) are edge-padded and masked out of the loss.

## Recipe sketch for P (our config, not launched)
From `nvidia/GR00T-N1.7-3B` (the public base; its processor has no `libero_sim` statistics: the converter must take
them from the dataset, as their `override_pretraining_statistics`), per suite as their README: IPEC
`libero_<suite>_no_noops_1.0.0_lerobot` (our v3.0 FFV1 copies; their goal-suite wrist-video patch for episode 82),
20k steps, global batch 640 (8 A100 x 80 per step; or 4 x 160 as micro-batches: a different order of the bf16 gradient
sums), AdamW lr 1e-4, wd 1e-5 (`hf_weight_decay`), cosine with 5 % warmup (`hf_warmup`), DeepSpeed clipping 1.0, bf16
with float32 masters, VLM frozen (projectors + DiT + vlln + VL self-attention trained), state dropout 0.2 (processor
and head), their augmentation, only full 16-step chunks (a dataset filter to add). Deviations to record: the released
checkpoints came from internal code (16 GPUs x 64, 18k-26k steps, an internal base), so the README recipe is the
target; judged against 97.65 / 97.5 / 98.45 / 94.35 under their eval protocol (their harness, 10 tasks x 20 episodes,
5 envs).
