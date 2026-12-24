# VLA-0-Smol (Robot-Learning-Collective)

VLA-0's actions-as-text recipe on SmolVLM2-500M-Video-Instruct, inside LeRobot. Blog:
https://robot-learning-collective.github.io/vla-0-smol (Balakhnov, Skvortsov, Zarin). Reference:
https://github.com/Robot-Learning-Collective/lerobot-experiments — a LeRobot fork; the policy is
`src/lerobot/policies/vla0_smol/` (745 lines over 4 files). Pinned commit: **8e71efb** (2025-12-27 tip: the
`vla0` -> `vla0_smol` rename + reformat of 6eabe24, 2025-12-10 "AMP + xgrammar + action masking + enssembling" —
no semantic diff between the two; the released `config.json` says `"type": "vla0_smol"`, so only the tip loads it). Released checkpoint: `Robot-Learning-Collective/VLA-0-Smol`
(on a100-2 `models/Robot-Learning-Collective/VLA-0-Smol`): `model.safetensors` (the whole `VLA0SmolPolicy`),
`config.json`, `train_config.json`, LeRobot processor pipelines (`policy_preprocessor*` min-max normalizer with the
dataset stats baked in, `policy_postprocessor*` unnormalizer).

Reported (blog, final 100k model, **ensembled** over the last 8 chunks): spatial 92.2, object 97.2, goal 95.6,
long 91.2, avg 94.1; without ensembling 90.7. (VLA-0 3B: 94.7; SmolVLA 0.25B: 82.8.)

## Architecture (all in the reference's `modeling_vla0_smol.py`)
- SmolVLM2-500M-Video-Instruct (`AutoModelForImageTextToText`, fp32 params), vision encoder NOT frozen
  (`freeze_vision_encoder false`), trained under bf16 AMP (`use_amp`, `amp_dtype bf16`; `patch_SmolVLM_amp` casts
  `image_hidden_states` to the embeddings' dtype in `inputs_merger`). One extra token `<MASK_ACT>`
  (`add_tokens(special_tokens=True)` + `resize_token_embeddings(mean_resizing=False)`; the released ckpt carries the
  resized rows).
- Inputs per step: 2 cameras 256x256 (`observation.images.image`, `.image2`), state (8), task string. Images IDENTITY
  normalization (floats in [0, 1]), state and actions MIN_MAX to [-1, 1] (the shipped LeRobot normalizer).
- Prompt: `Task: {task.lower().strip().replace('_', ' ')}, State: {512-bin ints}, Actions: ` as a user chat turn with
  the 2 images, `apply_chat_template` (training: + an assistant turn holding the 56 action ints,
  `add_generation_prompt=False`; inference: no assistant turn, `add_generation_prompt=True`).
- Discretization: `bins = linspace(-1-1e-6, 1+1e-6, 513)[:-1]`, `bucketize(x, bins) - 1` → ints 0..511; actions
  `[chunk 8, dim 7]` flattened row-major to 56 ints joined by single spaces. Decode: bin centers
  `0.5 * (bins[:-1] + bins[1:])` of the **513-edge** linspace, indices clamped to [0, 511].
- Images: train `RandomCrop(230)`, eval `CenterCrop(230)` (torchvision, on the [0,1] floats); processor called with
  `do_resize=config.do_image_splitting` = **False** (the 230x230 crops are NOT resized to SmolVLM's 512) and
  `do_rescale=False`; `SmolVLMImageProcessorFast` (monkey-patched in as the processor class); padding right for
  training, left for inference.
- Training loss: one forward over prompt+answer, logits cast fp32, per-token CE, mask = tokens after the first
  `start_actions_token` (49279) x attention_mask x not-`<MASK_ACT>`, `sum / clamp(mask.sum(), 1)`.
- Action masking augmentation (training only, per sample): with p 0.1 skip; else replace
  `int(56 * uniform(0, 0.15))` randomly sampled ints by `<MASK_ACT>` (whole numbers, not characters — this differs
  from VLA-0; Python `random` module).
- Generation: greedy (`do_sample=False`, beams 1), `max_new_tokens 512`, KV cache, **xgrammar**-constrained to the
  EBNF `root ::= space integer (space integer) x55`, `integer ::= "-"? [0-9]+` (so exactly 56 space-separated ints
  must follow). Non-eos/pad tokens decoded; a malformed answer (wrong count, non-digit, >= 512) becomes all zeros
  (bin 0 -> center -1).
- Eval: `n_action_steps 8` consumes the whole chunk (released config), but the blog's numbers use the
  `VLA0TemporalEnsembler` (`ensemble_size 8`, `n_action_steps 0`): generate every env step, average the aligned
  action across the last <= 8 chunks.

## Training run (released `train_config.json`)
100k steps, batch 24 per process (blog: 192 global = 8 GPUs), seed 1000, AdamW lr 5e-5 betas (0.9, 0.95) eps 1e-8 wd
0.01, cosine decay with 1k warmup to 5e-6 over 100k, grad clip 1.0, dataset `HuggingFaceVLA/libero` (as SmolVLA's,
`drop_n_last_frames 1`), image_transforms disabled, `use_state true`, `relative_actions false`, crop 230.

## Port plan (E + T + P; LoRA/full-finetune smoke as every new model)
- `openram/models/vla0_smol/`: SmolVLM2 backbone reused from `models/backbone/smolvlm` (SmolVLA's), the text-action
  processing (bins, prompt, chat template, crop, loss mask) in `processing_vla0_smol.py` / `modeling_vla0_smol.py`,
  converter from the released `model.safetensors` + normalizer safetensors.
- The grammar constraint: reimplement the mask the EBNF induces (space / minus / digit tokens by position state) —
  verify call-by-call against the reference's xgrammar decode in the E harness.
- Eval protocol: LeRobot libero env as SmolVLA's harness (`lerobot-experiments` bundles `envs/libero.py`); reference
  env = `envs/vla0smol_ref` (conda python 3.11, torch 2.7.1+cu126, `pip install -e lerobot-experiments@8e71efb[vla0_smol]`).
- P: 100k steps global batch 192 — needs a server decision (8 GPUs); T parity first (4 steps, cut VLM).

## Port notes
- Backbone `models/backbone/smolvlm` extended (mask-free call unchanged, SmolVLA untouched): optional bool SDPA
  mask (transformers' `create_causal_mask`: None when nothing is padded), per-layer [k, v] cache, position offset.
- The reference encodes out-of-range values as out-of-range integers (no clamp; decoding clamps to [0, num_bins));
  an all-black image would crash its `get_image_features` (zero-image dropping) — not reproduced.
- The fast image processor's LANCZOS falls back to torchvision bicubic antialias (its own warning); resizes run on
  the frames' device (the reference's run on the GPU), so our processor keeps the input device.
- Generation: greedy under a character-DFA reimplementation of the xgrammar EBNF ("exactly 56 space-separated
  integers"); `decode_actions` reproduces the reference's malformed -> zeros parse. `policy.token_texts` must be set
  (the processor's `token_texts()`; `from_pretrained` reads the tokenizer saved beside the weights).
- Ensembling (`config.ensemble`, blog protocol 8): the reference's `VLA0TemporalEnsembler` as policy state. Its mean
  runs on the model's device over a [k, 1, dim] stack (the decoded chunks stay on CUDA in the reference); a [k, dim]
  CPU mean differs by an ulp from the 7th chunk on (found by the closed loop's first smoke).

## Eval protocol (the fork's own, extracted 2026-12-23; the env side = LeRobot v0.4.0's = our `--preset lerobot`)
- The fork's `LiberoEnv.reset` is v0.4.0's line for line (seed 1000 + trial, init state [`_init_state_id` = the
  sub-env index] set *before* `self._env.reset()` which resamples placements, 10 settle no-ops `[0]*6+[-1]`, max steps
  280 / 280 / 300 / 520, 256x256 agentview + wrist, success `check_success()`); its only addition, `control_mode`
  (default "relative" -> `use_delta = True`), is the controller default. One fork-only trap: `LiberoEnv.gym_kwargs`
  hardcodes `task_ids [1]` — any CLI eval runs one task per suite; whole suites need `create_libero_envs` directly.
- The 8-dim state is no longer the env's (v0.4.0, numpy float64 `quat2axisangle`): the fork's `LiberoProcessorStep`
  computes it in torch with the quat cast to **float32 first** (`clamp(w)`, `den = sqrt(clamp(1 - w², min=0))`,
  `den > 1e-10`, `axis * 2 acos(w)`), then `cat(eef_pos, axis-angle, gripper_qpos).float()` — ~1e-7 from the f64 path,
  enough to flip a 512-bin boundary. Ours: `VLA0SmolProcessor._state` from the worker's f64 `meta.robot_states`
  (bit-equal to the fork's batched code, tests/models/vla0_smol).
- lerobot-eval runs `use_amp: true` through a dtype-less `torch.autocast(device_type)` = **fp16 autocast** (the
  config's bf16 `amp_dtype` is read by training only), plus TF32 matmuls and cudnn benchmark; images flipped as f32
  (bit-equal to the v0.4.0 uint8 flip), actions unnormalized on CUDA, no clipping or gripper binarization in lerobot.
  Ours: `config.amp` wraps `sample_actions` in fp16 autocast (the converter maps `use_amp`).
- The blog's ensembled numbers = the released README's eval command (`--policy.n_action_steps=0
  --policy.ensemble_size=8`), 50 episodes per task; the released config.json itself evals the 8-chunk open loop
  (= the blog's 90.7 row).
- Entry: `scripts/eval_libero.py --model vla0_smol --preset lerobot --batch-policy` (fp16 autocast, ensemble 8,
  replan 1, raw f32 env actions, envs/vla0smol_ref). `--batch-policy` batches every ready observation into one
  lockstep grammar-constrained generation (`generate_batch`, left-padded) — the reference evals 50 envs per batched
  forward; unbatched, one call costs ~4.5 s of greedy decoding (~170 tokens through a per-token python loop) and the
  full eval ~60 GPU-days, batch 20 brings it to ~0.3 s/call (measured on A100). Batch composition follows worker
  timing, so batched success rates are statistics, not bit-reproducible run to run (the reference's own batched eval
  has the same property across batch widths). Grammar fix 2026-12-24: `token_effect`'s digits are ASCII `[0-9]` as
  the reference EBNF — `str.isdigit` had admitted Unicode digits (³ etc.) xgrammar forbids, exposed when our
  step_100000's batched argmax picked one and the parse's `int()` (the fork's own `isdigit` guard passes ³) crashed
  the eval; the B = 1 gates are unaffected (2828 bit-identical calls prove their argmax never chose such a token).
  Closed loop:
  `scripts/parity/vla0_smol_closed_loop.py` (the fork's `create_libero_envs` + `eval_policy_all` in-process vs ours,
  batch 1 both sides — the bit-exact path stays the B = 1 branch of `sample_actions` — deterministic cuDNN both
  sides, EGL without MSAA).
  envs/vla0smol_ref grew the sim stack 2026-12-23 (robosuite 1.4.0 / mujoco 3.3.7 / bddl / robomimic etc. pinned to
  envs/smolvla_ref's versions, `sim-python` wrapper with the cached NVIDIA EGL libs).

## Status
| Stage | State |
|---|---|
| Assets | ✓ ckpt on a100-2/4; dataset `HuggingFaceVLA/libero` rev 8695891 (v3.0) on a100-2/4 |
| Dossier | this file |
| Code + tests | ✓ `openram/models/vla0_smol/` (config / processing / modeling / converter), 22 CPU tests |
| E | ✓ PARITY_PASS (a100-4, envs/vla0smol_ref, 2026-12-19): prompt ids, pixel_values, generated chunk and executed action bit-identical on 4 observations (`scripts/parity/vla0_smol.py`). Closed loop: ✓ smoke CLOSED_LOOP_PASS (2026-12-23, libero_spatial task 0, released ckpt, blog protocol ensemble 8 / replan 1): all 280 calls bit-identical — frames, fork-f32 state, task, executed action — same episode outcome. Full gate ✓ CLOSED_LOOP_PASS (2026-12-23, 4 suites × tasks 0-1 × 2 trials): 2548/2548 calls bit-identical, 16/16 episodes same outcome (15/16 successes both sides) — covers early-success termination, per-suite max steps, multi-task and multi-trial seeding. B = 1 path revalidated after the batched-decode addition (2026-12-23: the smoke re-run vs the saved ref record, 280/280 identical) |
| T | ✓ TRAIN_PARITY_PASS (a100-4, 2026-12-19): 4 steps, losses / lr / grad norms / all 489 gradients / final parameters bit-identical (`scripts/parity/vla0_smol_train.py both`) |
| Data | ✓ our v3 `image`-dtype reader (PNG in parquet, arrow bytes cache) reproduces the reference loader's 16 T samples bit for bit |
| Smoke | ✓ full / lora / lora_resume (`ft_smoke` harness, 2026-12-19): LoRA on 164 q/k/v/o layers, all adapters updated, 489 frozen base weights bit-unchanged, merged export = final state, strict load; resume at step 2 restored 1313 state tensors bit-identical |
| P | training ✓ (`runs/vla0smol_p`, a100-4, done 2026-12-22: 100k steps, final CE 0.0059, ckpt + policy exports at 25/50/75/100k; the step-25000 first save verified the trainer's per-call gloo DCP fix). Eval pending (closed-loop gates all passed 2026-12-23): released + ours step_100000 at ensemble 8, `--preset lerobot`, 50 trials/task |

T-parity pins (both sides): `CUBLAS_WORKSPACE_CONFIG=:4096:8`, `use_deterministic_algorithms(warn_only)`, SDPA math
backend on the vision attention only (its mem-efficient backward dK/dV atomics are not reproducible even ref vs ref;
the text stack is bit-stable as is), and both sides in ONE process (`both` mode: kernel selection — cudnn benchmark,
cublasLt — is per process). Root causes fixed on the way: `uint8.float()/255` on CUDA (reciprocal; the reference
divides on CPU), HF's `use_gqa_in_sdpa` (repeat_kv when a mask is passed), and the trainer running `loss.backward()`
inside `torch.autocast` (Lightning / Accelerate run it outside; conv backward bits change).
