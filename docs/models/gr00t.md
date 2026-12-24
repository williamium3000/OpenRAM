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

**T, 2 GPUs** (`scripts/parity/gr00t_train.{sh,py}` with N = 2, <host>, 2026-12-05, **TRAIN_PARITY_PASS**): the same
setup on two processes each side: their `Gr00tTrainer` + DeepSpeed ZeRO-2 under torchrun vs our FSDP2 trainer, batch 4
per rank, 4 steps, rank r's step s = batch k = 2s + r of the samples (their trainer hands the dataset to a plain
DataLoader, unsharded: their dataset shards by rank, so the parity stream does too; ours: `ResumableSampler(shuffle=
False)`), Python / NumPy RNG seeded per batch k, torch's per rank and step. Per rank and step the model inputs and the
loss identical; per step **all 537 reduced gradients identical** (theirs: DeepSpeed's averaged float32 partitions
before clipping, all-gathered; ours: the FSDP2 shards, gathered); **all 537 float32 masters identical** after the 4
steps. With two ranks the bf16 averages agree: DeepSpeed divides by 2 and sums, FSDP2 averages (halving is exact).
Losses rank 0 / 1: 0.0057678 / 0.0106201, 0.0123291 / 0.0036621, 0.0532227 / 0.0393066, 0.0173340 / 0.0088501; grad
norms 0.239115, 0.508537, 0.965955, 0.407342. The step-3 norm differs by one float32 ulp (0.9659545421600342 vs
0.965954601764679): both sum the ranks' float32 partial norms, over DeepSpeed's flat partitions vs FSDP2's dim-0
shards; below `max_grad_norm` the clip scale is exactly 1 (above it the scale could differ by an ulp). The 1-GPU run
re-checked with the same script: unchanged, all identical.

**Standard eval entry** (`scripts/eval_libero.py --model gr00t`, `openram/eval/gr00t_libero.py`): their env side
differs from `openram.eval.libero`'s (no init states, `reset()` placements, no wait steps, 720 steps, 5 async envs
batched per call, episodes counted until >= n finished), so `--model gr00t` runs their harness in-process
(`run_rollout_gymnasium_policy` with their `libero_sim` env and `MultiStepWrapper`, in envs/gr00t_ref) with our policy
behind their policy interface, seeded as `--seed` (default 0), 10 episodes per task (README), cuDNN deterministic,
and writes the usual run dir (config.yaml, metrics.jsonl, status.json, results.json). Checked against the closed-loop
parity's stored reference runs (runs/gr00t_cl/<suite>/ref.pt) through the entry itself, every call recorded as the
parity does (driver in runs/gr00t_eval_check/), without MSAA (`PYTHONPATH=.:scripts/parity/no_msaa`), 2026-12-06:
**libero_goal 330 / 330 calls identical, libero_object 448 / 448**, every episode's success and length identical
(CLOSED_LOOP_PASS; 101 / 101 on both); ~7 / ~10 min per suite on one A100.

## Plan / status
1. E open loop: done, all four suites bit-identical.
2. E closed loop: done, all four suites identical call by call (runs/gr00t_cl/{libero_10b,libero_goal,libero_object,
   libero_spatial}/).
3. T: done (one GPU and two GPUs, 4 steps; runs/gr00t_train1, runs/gr00t_train2).
4. P: done, the four suites trained with the recipe (below): 97.0 average vs reported 97.0.

## Open items
- The tiny CPU test's overfit check is relaxed (lr 1e-3, 8 Euler steps, action error drop >= 30 %; it reaches ~40 %
  in 1500 steps): the head learns, but slower than StarVLA's QwenGR00T tiny head.
- Training samples past an episode end (their loader never draws them) are edge-padded and masked out of the loss.

## P: recipe (`recipes/gr00t_libero.py`, `run/gr00t_libero.sh`)
Their README fine-tune, one suite per run: from `nvidia/GR00T-N1.7-3B` (VLM frozen; projectors + DiT + vlln + VL
self-attention trained, float32 masters, bf16, TF32), 20k steps x 640 (8 GPUs x 80; fewer GPUs: passes of 80), AdamW
lr 1e-4, wd 1e-5 on transformers' groups (`hf_weight_decay`), cosine with 5 % warmup (`hf_warmup`), DeepSpeed clipping
1.0, state dropout 0.2 and their augmentation (the processor's training mode), seed 42 on every rank, 4 workers, saves
every 1,000 steps (last 5 kept). The base model's processor settings equal the released LIBERO checkpoints' (the
fine-tune's overrides only touch color jitter / state dropout / model name, set alike; `from_pretrained` applies only its
`override_keys`, so the base's `shortest_image_edge` 256 / `crop_fraction` 0.95 stay); the base has no `libero_sim`
modality config or statistics: `convert_gr00t_checkpoint.LIBERO_SIM` (their `embodiment_configs`) and
`ipec_statistics` (their `calculate_dataset_statistics` q01 / q99, sliced by examples/LIBERO/modality.json). Runs in
envs/gr00t_ref (flash-attn) with `LD_LIBRARY_PATH` at the openram env's FFmpeg for torchcodec.

**Data** (`openram.data.libero_ipec.LiberoIpecSuite`): the IPEC suite's v3.0 FFV1 copy, only the frames whose 16-step
chunk lies inside the episode (their `get_effective_episode_length`). libero_goal: a separate copy,
`libero_goal_no_noops_1.0.0_lerobot_gr00t_v30_ffv1`, converted from a view with their `patches/episode_000082.mp4` as
episode 82's wrist video (no unreadable frames left; the StarVLA copy keeps the unpatched one). Not reproduced: their
sample order (shards of 10 % of an episode's steps, a shard schedule, a 1,024-sample shuffle buffer per DataLoader
worker): ours shuffles the same frames uniformly per epoch (the same marginal distribution).
**Data parity** (`scripts/parity/gr00t_data.py`, 2026-12-06, CPU): their pipeline as `launch_finetune.py` builds it from
the base model (`generate_stats` on a v2.1 view with modality.json and the patch, `FastShardedSingleStepDataset`,
`FastShardedMixtureDataset` setting the merged statistics, the base processor with the fine-tune's overrides, training
mode) vs ours, **DATA_PARITY_PASS on libero_10 and libero_goal**: the trainable frames identical (95,784 / 45,622, every
(episode, step) of their shards), every key's q01 / q99 identical, and 64 / 64 items of their first shards give
identical collated model inputs (ids, mask, pixels, grids, state, action, action mask, embodiment; Python / NumPy RNGs
seeded per item). Episode 82's patched wrist video: all 129 frames of our copy identical to torchcodec's decode of
their patch file.
**Smoke run** (2026-12-06, 2 A100s, libero_10, 300 steps x 160 = passes of 80, the schedule over the 300 steps;
runs/gr00t_smoke): the base checkpoint loads strictly; loss 1.234 (step 10) -> 1.07 (50) -> 0.26 (100) -> 0.20 (200)
-> 0.13-0.16 (250-300); 26.7 GB peak per GPU, ~165 samples / s (~83 per GPU). The step-300 export runs through
`scripts/eval_libero.py --model gr00t` (task 0, 5 episodes: 4 successes).
**Cost** (from the smoke run's throughput, assuming linear scaling): 20k x 640 = 12.8M samples per suite, ~5.4 h on 8
A100s (~43 GPU-hours), ~170 GPU-hours for the four suites; plus the eval (20 episodes x 10 tasks, ~15-25 min per suite
on one GPU). Judged against 97.65 / 97.5 / 98.45 / 94.35 (the released checkpoints came from internal code: 16 GPUs x 64,
18k-26k steps, an internal base, so the README recipe is the target).

**Runs** (<host>, 2026-12-06 to 12-11, `runs/gr00t_libero_<suite>`): the recipe as above, 20k steps each; libero_10,
libero_object and libero_goal on 2 GPUs (passes of 80), libero_spatial on 4 GPUs to step 13,000 then resumed on 2 (the
same 640 samples per step: the sampler's order depends on the global batch only). Final exports evaluated with GR00T's
eval at 20 episodes per task (`run/gr00t_libero.sh`), the released checkpoints with the same protocol
(`runs/gr00t_released_eval`):

| | spatial | object | goal | 10 | average |
|---|---|---|---|---|---|
| ours (step 20,000) | 100.0 (200 / 200) | 98.0 (196 / 200) | 98.5 (200 / 203) | 91.6 (185 / 202) | **97.0** |
| released, same protocol | 100.0 (201 / 201) | 99.5 (201 / 202) | 100.0 (201 / 201) | 89.5 (179 / 200) | 97.25 |
| reported (README) | 97.65 | 98.45 | 97.5 | 94.35 | 97.0 |

(About 200 episodes per suite: a standard error of ~1-2 points on libero_10, ~0.5 on the others.)
