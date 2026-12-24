# SimVLA spec

Source: `LUOyk1999/SimVLA` @`32700d0` (2026-02-26, HEAD; Apache-2.0), paper arXiv 2602.18224. Released LIBERO
checkpoint: `YuankaiLuo/SimVLA-LIBERO` @`93dc4d9` (`ckpt-150000` of the large recipe; `config.json` +
`model.safetensors` float32 + `state.json` `{"global_step": 150000}`; transformers 4.57.6; reported LIBERO average 98.6).
Paths below are in their repo: `models/...`, `datasets/...`, `evaluation/libero/...`, `train_smolvlm*.{py,sh}`.

## Network (`models/modeling_smolvlm_vla.py`, `models/transformer_smolvlm.py`)
- **VLM**: SmolVLM-500M-Instruct (`Idefics3ForConditionalGeneration`, loaded float32): SigLIP-B/16 vision tower (12
  layers, 768; a 384x384 view = 24x24 patches, bucketed into the 32x32 position table), connector (pixel shuffle x4,
  Linear 12288 -> 960, no bias) = 36 tokens per view, Llama text model (32 layers, 960, 15 / 5 heads, head_dim 64,
  RoPE theta 1e5, RMSNorm 1e-5).
- **`forward_vlm_efficient`** (training and eval): each valid view through `vision_model` (no patch mask, SDPA) and
  the connector; the views' tokens (72 for LIBERO's two views) then the instruction's token embeddings (exactly 50:
  SmolVLM's tokenizer with `padding="max_length"`, right padding with `<|im_end|>` = 2, truncation; no BOS, no chat
  template, no image tokens) concatenated per sample, **all attended** (the attention mask is all ones: the padding is
  attended too) through `text_model` -> `last_hidden_state` (after the final norm) [B, 122, 960]. In transformers 4.57
  an all-ones mask is skipped: SDPA with `is_causal=True` and `enable_gqa`.
- **Action transformer** (`SmolVLMActionTransformer`, concat mode; `use_adaln` false in both released configs): tokens
  = `action_encoder`(Linear 47 -> H) of [x_t (7), state (8), sin-cos(t) (32, max period 100)] per action step, then
  `vlm_proj`(960 -> H) of the VLM features; + a learned position embedding (512 x H, init N(0, 0.02)); `depth` pre-LN
  blocks (LayerNorm, qkv Linear with bias, SDPA with attention dropout 0.1 in training, proj, residual; LayerNorm, MLP
  4x with GELU-tanh, dropout 0.1 after the GELU and after fc2, residual); LayerNorm, `action_decoder`(H -> 7) on the
  action tokens. Linear layers xavier-uniform, zero bias. Large (the release): H 1024, 24 blocks, 16 heads (302M);
  small: 768, 12, 12.
- **Flow matching** (t = 1 noise): training t ~ Beta(1.5, 1) x 0.999 + 0.001 (`torch.distributions.Beta` with CUDA
  concentrations: drawn on the GPU), noise `randn_like` (GPU), x_t = t * noise + (1 - t) * a, target u = noise - a,
  loss = mean((v - u)^2) over all elements. Inference: x = `torch.randn(B, 10, 7)` on the GPU (**unseeded**: fresh per
  call), 10 Euler steps with Python-float time (t = t + dt from 1.0: 1.0, 0.9, 0.8, 0.7000000000000001, ...; `torch.full` rounds to float32),
  x += -0.1 * v.
- **Normalization** (`models/action_hub.py` `LiberoJointActionSpace`, `use_quantile_norm` false): state and actions
  z-scored `(x - mean) / (std + 1e-6)` with float32 statistics on the GPU inside the model; output `x * (std + 1e-6) +
  mean`. The statistics are not in the checkpoint: their server loads `norm_stats/libero_norm.json` (5 suites incl.
  libero_90, 6,500 demos, 1,007,618 steps; state from the hdf5 with the euler -> axis-angle conversion below).
- **Precision**: training `accelerate launch --mixed_precision bf16` (float32 weights, bf16 autocast around the model's
  forward, the loss included); eval float32, no autocast.

## Data (`datasets/`, `create_libero_meta.py`, `datasets/metas/libero_train.json`)
- The **original LIBERO hdf5** (128x128 `agentview_rgb` / `eye_in_hand_rgb`, no-op steps kept), all five suites
  (130 files, 6,500 demos; the shipped `libero_train.json` lists libero_90 too) = HF `yifengzhu-hf/LIBERO-datasets`.
- Per frame idx of a demo of length T, `idx < T - 10`: both views rotated 180 degrees, `Resize((384, 384), BICUBIC,
  antialias)`, `ColorJitter(0.2, 0.2, 0.2, 0)`, `ToTensor`, ImageNet `Normalize` (a third, zero view slot masked out);
  state = `ee_pos`, `ee_ori` (stored as euler xyz) -> scipy quaternion -> robosuite's `quat2axisangle`, `gripper_states`
  (float32); **the chunk is actions idx+1 .. idx+10** (`action_slice` drops `abs_trajectory[0]` = the current action;
  no padding is ever needed for idx < T - 10).
- Order (`SmolVLMDataReader`, an `IterableDataset`, 4 workers per rank, not sharded): each worker shuffles the file
  list, then within a file its demos, then within a demo its frames, and yields every frame of a demo before the next;
  a batch is 64 consecutive items of one worker (mostly one demo), batches round-robin over the workers. Workers are
  seeded from the rank's torch seed (`seed + rank`).

## Training recipe (`train_smolvlm_large.sh`, the release)
4 GPUs x batch 64 (global 256), 200k iterations (the release is step 150k), AdamW (betas 0.9 / 0.95, eps 1e-8, no
weight decay) in three groups: `vlm` (lr 2e-4 x `learning_coef` 0.1), `transformer_core` (2e-4), `action_heads`
(`action_encoder` + `action_decoder`, 2e-4); **`freeze_steps` 1000**: the VLM and the core at lr 0 for the first 1000
steps (their AdamW moments still update), then every group at its constant lr (no warmup, `use_cosine_decay` off);
`clip_grad_norm_` 1.0 over all parameters; DDP (`find_unused_parameters`), seed 0 + rank, `cudnn.benchmark`.

## LIBERO eval protocol (`evaluation/libero/`)
Server: `serve_smolvlm_libero.py` (websocket + msgpack): the client's 224x224 frames -> PIL -> `Resize((384, 384))`
(bilinear) -> ToTensor -> ImageNet Normalize, the state as float32, `encode_language`, `generate_actions(steps=10)`,
returns the 10 un-normalized actions. Client (`libero_client.py`, openpi's websocket client, LIBERO official env:
python 3.8, torch 1.11): per task (**in reverse task order**, a fresh env with `env.seed(7)`), episode e from init
state e, 10 no-op steps, both 256x256 renders rotated and `resize_with_pad` to 224 (openpi_client, PIL bilinear), state
= eef pos, axis-angle, gripper qpos; the first **5** of the 10 actions executed (`replan_steps` 5) as raw env actions
(continuous gripper, `action.tolist()`); max steps 800 / 800 / 800 / 900 (spatial / object / goal / 10); success =
the env's `done`. `run_eval_all.sh` runs the four suites in parallel, 50 trials per task.

## Port (`openram/models/simvla/`, backbone `openram/models/backbone/smolvlm/`)
- `models/backbone/smolvlm`: transformers 4.57.6's SmolVLM / Idefics3 vision tower (the explicit all-zero 4D SDPA mask
  that transformers builds), connector and Llama text model (`text_model(inputs_embeds)` = the last hidden state after
  the norm; keys / values made contiguous as `DynamicCache.update` returns them; embedding `padding_idx` 2); checked
  bit-equal to transformers' `SmolVLMModel` / `Idefics3Model` on a tiny random config (`tests/models/backbone/
  test_smolvlm.py`, run in envs/smolvla_ref and envs/simvla_ref).
- `SimVLAPolicy`: `backbone` (`SmolVLMModel`) + `head` (the action transformer, the reference's module names);
  `forward` under bf16 autocast (the reference's accelerate wrapper), with t, noise and dropouts drawn in the
  reference's order from the device's global RNG; z-scoring on the device in the model; `sample_actions` the
  reference's Euler loop from CPU-generator noise. `SimVLAProcessor`: the server's (infer) / dataset's (train, with the
  jitter) image transforms through PIL + torchvision, the tokenizer (`tokenizers` on SmolVLM's tokenizer.json, no
  special tokens added, as transformers' GPT2 tokenizer), raw state / actions; out: `x * (std + 1e-6) + mean` on the
  model's device. Data requirements: action offset 1 (their slice).
- `convert_simvla_checkpoint.py`: `vlm.model.*` -> `backbone.*`, `transformer.*` -> `head.*`, `vlm.lm_head` dropped; the
  norm statistics from their json.
- Eval: `scripts/eval_libero.py --model simvla --preset simvla` (seed 7, 10 no-op steps, max steps 800 / 800 / 800 /
  900, replan 5, 224x224 frames from the env adapter = the client's resize, raw actions, one CPU generator per episode;
  simulator in envs/simvla_libero).
- Data: `openram/data/libero_hdf5.py`: `LiberoHdf5Dataset` (every frame t < T - 10 of every demo of the five suites'
  hdf5 files; their conversions) and `SimVLAStream` (their order: per rank 4 worker streams of shuffled files / demos /
  frames, a batch = 64 consecutive items of one stream, batches round-robin; the permutations seeded by (seed, rank,
  worker, pass) since theirs are not reproducible). Needs h5py and scipy (envs/simvla_ref has them; openram's own env
  does not).
- Trainer additions used by the recipe: `lr_delays` (freeze_steps), `torch_clipping` (torch's `clip_grad_norm_` over the
  full gradients in parameter order, = their accelerate / DDP clipping).

## Training recipe for a full reproduction (`recipes/simvla_libero.py`)
Their large recipe as above: 4 ranks x 64, 200,000 steps (the release is step 150,000: evaluate the 150k export),
saves every 10,000; float32 + bf16 autocast; `SimVLAStream` order; jitter in the processor; seed 0 + rank.

Run (4 x RTX PRO 6000, 2026-12), evaluated with our harness, 500 episodes per suite. Spatial / object / goal / 10 /
average:
- step 150,000: 98.2 / 99.0 / 97.8 / 97.2 / **98.05**;
- step 200,000: 98.6 / 98.0 / 97.0 / 96.4 / **97.75**.

The release scores 97.75 in the same harness (97.65 in theirs; reported: 98.6; see the parity results).

## Parity results
1. **Open loop** (`scripts/parity/simvla.py`, envs/simvla_ref, <host>, 2026-11-30): the reference server's `infer` vs
   ours on 4 observations with the same CPU-generator noise: VLM features [1, 122, 960] and the 10x7 float32 actions
   **identical** (PARITY_PASS).
2. **Closed loop, small** (`scripts/parity/simvla_closed_loop.{sh,py}`, <host>, EGL without MSAA): their unchanged
   `libero_client.py` (envs/simvla_libero) against their server's `infer` in a recording server (envs/simvla_ref, noise
   from a CPU `Generator(7)` per call) vs our `evaluate` with the SimVLA preset; 4 suites x 10 tasks x 2 trials:
   **3,182 / 3,182 policy calls identical** (both images, state, task, the returned chunk), **80 / 80 episodes same
   outcome** (74 / 80 successes on both sides) (CLOSED_LOOP_PASS; `runs/smol_simvla_cl_small`).
3. **Full eval of the release** (<host>, 2026-12-09, `runs/simvla_released_eval/`): 50 trials per task (their
   `run_eval_all.sh`), 500 episodes per suite. Spatial / object / goal / 10 / average:
   - ours (`scripts/eval_libero.py --preset simvla`): 98.6 / 99.4 / 98.4 / 94.6 / **97.75**;
   - their unchanged client and server, their own noise, MSAA (`native/`): 97.8 / 99.8 / 97.4 / 95.6 / **97.65**.

   Both are below the reported 98.6 (one 2,000-episode average has a standard error of ~0.3).
4. **Training steps, one GPU** (`scripts/parity/simvla_train.py`, <host>, 2026-11-30, **TRAIN_PARITY_PASS**): their
   training loop (accelerate bf16 mixed precision, `update_group_lrs`, `clip_grad_norm_` 1.0, AdamW over their three
   groups) vs `openram.trainer.train` (float32 FSDP2, the policy's bf16 autocast, `lr_groups` / `lr_delays`), from the
   reference's freshly built model (SmolVLM-500M + its random head copied to ours), `freeze_steps` 2 of 4 steps x 4
   samples (both phases), color jitter off on both sides, deterministic algorithms: every step's **loss, gradient norm
   (clipping active: 218-610 > 1) and all 785 gradients identical; all 785 trainable tensors identical after 4 steps**.
5. **Training steps, two GPUs** (both sides under `torchrun --nproc-per-node 2`: DDP float32 all-reduce vs our FSDP2;
   `torch_clipping`): the same, **all identical** (TRAIN_PARITY_PASS). Two ranks only (no 4 free GPUs).
6. **Data** (`scripts/parity/simvla_data.py`, <host>, CPU): `LiberoHdf5Dataset` vs their `LiberoHDF5Handler` (frames
   before the image transform, `action_slice`) on 40 random demos of the five suites: **all 5,269 sample frames
   identical** (both uint8 views, the float32 state with the euler -> axis-angle conversion, the 10x7 chunk t+1..t+10,
   the task; sample counts per demo equal). Dataset length 942,618 (6,500 demos; = 1,007,618 steps - 10 per demo).
   The order (`SimVLAStream`) reproduces their structure, not their unseeded permutations.

## Deviations from the reference
- Eval noise: theirs unseeded CUDA `torch.randn` per call; ours a CPU generator (one per episode in `evaluate`): the
  same distribution, reproducible. The parity harnesses inject the same CPU-generator noise into the reference.

## Reference environment (`scripts/setup_smolvlm_ref.sh`)
- `envs/simvla_ref` (Python 3.11): torch 2.6.0 (cu124), transformers 4.57.6, their README's packages (latest at setup:
  accelerate 1.16.0, pillow 13.0.0, numpy 2.4.6); no flash-attn (unused), no tensorflow (only hides GPUs from workers).
- `envs/simvla_libero` (Python 3.8): envs/pi05_libero (official LIBERO 8f1084e tree, numpy 1.22.4, mujoco 3.2.3,
  torch 1.11.0+cu113, openpi-client) with robosuite 1.4.0 (LIBERO's pin) and json_numpy. On a host without
  envs/pi05_libero it was rebuilt from another host's pip freeze of it (same versions; cmake < 4 for egl_probe's build), with
  LIBERO's Python files copied to third_party/LIBERO-torch111 with the original `torch.load(init_states_path)` (torch
  1.11 has no `weights_only`; the shared tree is patched for newer torch) and its assets / bddl / init files linked.
