# VLA-0 spec (port target)

Source: `NVlabs/vla0` @ `b78db19` (2026-02-21; model, eval and trainer code identical to the v1.0.0 release `c4f3b5b`,
2025-11-19), its in-tree `libs/RoboVerse` (dataset / eval library) and the `libs/RoboVerse/libs/lerobot` submodule
(release pin `f396527` = LeRobot 0.1.0; bumped to `c55fbe1` = 0.4.3 on 2025-11-30 with a v3 compatibility layer).
Paper: arXiv 2510.13054v1 (Goyal et al., NVIDIA). Released checkpoint: HF `ankgoyal/vla0-libero` @ `6c62a51`.
Paths below: `rv_train/...` and `eval/...` in the vla0 repo, `rv/...` = `libs/RoboVerse/roboverse/...`.

## License (read first)
- **vla0 code (incl. RoboVerse) and the LIBERO checkpoint: CC BY-NC 4.0** (`LICENSE`, README "License"). Project rule
  P9 (`docs/DESIGN.md`: only Apache / MIT code is vendored; non-commercial code is a source of ideas only): **no VLA-0
  code is copied into `openram/`**, not even with `# Copied from`. Our port is a re-implementation from the paper and
  from this spec, which describes behaviour (prompt strings, constants, arithmetic order) as facts needed for
  interoperability with the released checkpoint. The reference code and checkpoint run only in the isolated reference
  env (`envs/vla0_ref`) for parity; nothing of theirs is vendored or redistributed by us.
- **Base model Qwen2.5-VL-3B-Instruct** (`Qwen/Qwen2.5-VL-3B-Instruct` @ `6628554`): Qwen RESEARCH LICENSE AGREEMENT
  (2024-09-19), non-commercial research / evaluation use only; redistribution of weights or derivatives must ship the
  agreement and the "Qwen is licensed under the Qwen RESEARCH LICENSE AGREEMENT, Copyright (c) Alibaba Cloud" notice.
  The VLA-0 checkpoint is a derivative, so both licenses apply to it. Code that *uses* the model (our port, via HF
  transformers, Apache-2.0) is not affected; weights stay on the servers and are never committed.
- Training data `physical-intelligence/libero` (HF dataset): CC BY 4.0. LIBERO (MIT), LeRobot (Apache-2.0),
  transformers (Apache-2.0), qwen-vl-utils (Apache-2.0).

## Architecture
- **Qwen2.5-VL-3B-Instruct, unmodified** (`Qwen2_5_VLForConditionalGeneration`, transformers 4.51.3, bf16 weights via
  `from_pretrained(torch_dtype=bfloat16)`, default attention = SDPA, `use_flash_attention_2: false`, no LoRA / QLoRA,
  `attention_dropout` 0). No new tokens, no new layers, no head: full fine-tune of all ~3.75 B parameters (vision tower
  included). LLM: 36 layers, hidden 2048, 16 query / 2 KV heads, MLP 11008, vocab 151,936, tied embeddings, mRoPE
  (sections 16/24/24, θ 1e6). ViT: 32 layers, hidden 1280, patch 14, temporal patch 2, window attention (112 px) with
  full attention in blocks 7/15/23/31, 2×2 merger → 2048.
- Wrapper `rv_train/models/qwen/model.py:QwenActor` builds the chat, the labels, the generation call and the action
  (de)coding. The fine-tuned model is stored as an HF `save_pretrained` folder (`model_last/`), loaded over a freshly
  built base model (`QwenActor.__init__` loads `Qwen/Qwen2.5-VL-3B-Instruct`, `from_pretrained(model_last)` replaces it,
  processor included).

## Inputs / outputs (LIBERO config: `configs/vla0.yaml` + `rv/configs/img_libero_aug.yaml`, released `config.yaml`)
- Cameras: `history=1`, `num_cam=2`, `cam_list=('3p1','3p2')` = the dataset's `image` (agentview) and `wrist_image`
  (camera keys in metadata order). No proprio (`return_proprio` false), no past action.
- Image path (eval, `rv/evals/libero/eval.py:libero_to_rv_obs`): 256² render, rotated 180° (`[::-1, ::-1]`, as the
  dataset), `/255.0` (float64) → float32 → `*255` (`le_sample_to_rv_sample`; exact for all 256 values, checked) →
  **center crop 224×224** (`crop_img` 0.875 of 256, torchvision `center_crop`, offset 16; `img_size` 224 so no resize)
  → tiled side by side into one 224×448 float32 image `[agentview | wrist]` (`QwenActor.tile_images`) →
  `.astype(np.uint8)` → PIL.
- Qwen processor: `min_pixels = max_pixels = 224·224·2 = 100352` (tiled), so `smart_resize` keeps 224×448 (both
  qwen-vl-utils' `fetch_image` and the image processor resize to the same size, a PIL copy); grid (1, 16, 32) = 512
  patches of 14² × 2 frames (the image is repeated along time) → `pixel_values` float32 [512, 1176], CLIP mean / std,
  `rescale 1/255`, then **128 image tokens** after the 2×2 merge.
- Prompt (`QwenActor.system_message`, `format_data`, the processor's chat template). **No "Picture 1: "**: the reference
  passes `add_vision_id=True` to `processor.apply_chat_template`, but with transformers 4.51.3 that keyword never
  reaches the template (checked on the recorded `input_ids`), so training and eval both use the plain form:
  ```
  <|im_start|>system
  Analyze the input image and predict robot actions for the next 8 timesteps. Each action has 7 dimensions. Output a single sequence of 56 integers (0-1000 each), representing the 8 timesteps sequentially. Provide only space separated numbers. Nothing else.<|im_end|>
  <|im_start|>user
  <|vision_start|><|image_pad|>×128<|vision_end|>{instruction}<|im_end|>
  <|im_start|>assistant
  ```
  `instruction` = LIBERO `task.language` at eval, the dataset's `task` string in training (identical sets, see probe).
  Training appends `{action text}<|im_end|>\n`. Lengths (probe): the generation prompt is 208 tokens for "put the
  bowl on the plate" (128 of them image tokens; LIBERO instructions add up to ~15 more); a training sequence ~430
  (+ ~217 action characters for typical 3-digit values, + 2). The slow `Qwen2VLImageProcessor` is used (transformers
  4.51.3: `use_fast` unset and the checkpoint saved a slow one); tokenizer padding side right.
- Output: 56 integers (8 steps × 7 dims, step-major) as space-separated decimal text.

## Action tokenization and normalization
- Stats `dataset_stats.pkl` = `{"out_ori_act": {"min": float32[7], "max": float32[7]}}` = the `actions` min / max of
  `physical-intelligence/libero` `meta/stats.json` (bit-equal, checked): min (−0.9375 ×3, −0.258214, −0.375, −0.3675, −1),
  max (0.9375 ×3, 0.355714, 0.375, 0.375, 1). Global over the four suites; mean / std deleted.
- Encode (`get_text_action`): `round((a − min) / (max − min) · 1000)` (float32 torch, `torch.round` = half to even) →
  `" ".join(str(int))`. Asserts `min ≤ a ≤ max`. Gripper −1 → 0, +1 → 1000.
- Qwen2's pre-tokenizer splits digits and the space: every character of the action text is one token (digits 15–24,
  space 220; checked by the probe), which the masking augmentation relies on (it indexes characters).
- Decode (`get_action_from_text_action`): `strip()`, `split(" ")`, `int()` each; any failure (e.g. an empty field from
  two spaces) → the whole chunk = `(min + max) / 2` and a printed error. Batch 1: truncate to a multiple of 7; fewer
  than 8 steps → repeat the last step; more → keep 8. `a = n / 1000 · (max − min) + min` in float32. No clipping
  (numbers > 1000 extrapolate).

## Inference (eval: `eval/eval_libero.py` → `rv/evals/libero/eval.py:eval` → `QwenActor.forward(get_action=True)`)
- Batch 1, `torch.no_grad`, no autocast (`--amp` off), bf16 weights. **`torch.compile` on by default**:
  `torch.compile(QwenActor)` and `model.generate = torch.compile(model.generate)` (`get_pretrained_model`);
  `--no-torch-compile` turns it off.
- Decoding: `generate(max_new_tokens=1024, logits_processor=[NumberSpaceOnlyProcessor], do_sample=False)`
  (`--generate_temperature 0` → greedy). The model's `generation_config.json` is still applied:
  **`repetition_penalty` 1.05** (on every token id present anywhere in the sequence so far, prompt included: logit / 1.05
  if > 0 else × 1.05), eos `[151645, 151643]`, pad 151643 (`do_sample: true`, `temperature: 1e-6` are overridden).
  Order: HF's repetition penalty, then the allow-list mask (`scores + mask`, −inf except '0'…'9', ' ' and
  `tokenizer.eos_token_id` = `<|im_end|>` 151645), then argmax (first index on ties). Stops at `<|im_end|>` (151643
  is masked). Scores are the float32 copy of the last position's logits (`.float()` in `generate`). The penalty set is
  every id in the sequence so far, prompt included: the system prompt already contains '0', '1', '5', '6', '7', '8'
  and the space, and `<|im_end|>` (after the system turn), so those are penalized from the first generated token;
  '2', '3', '4', '9' once generated.
  The paper calls this "action decoding"; it does not mention the penalty.
- Output text → `out_ori_act` [1, 8, 7] float32 (decode above).
- **Ensembling** (`eval_run`, `ensemble_prediction=8`, `ensemble_version=1`, `action_horizon=1`): the model is queried
  at every env step. A list keeps the chunks of the last steps; at step t, after appending the new chunk `c_t`, every
  older chunk with more than 1 action left is shifted by one (drops its first action) and added with weight 0.5, the new
  chunk with weight 1, element-wise over the overlapping prefix, then divided by the summed weights; chunks with ≤ 1
  action left are dropped. So the executed action is
  `a_t = (c_t[0] + 0.5 · Σ_{k=1..min(7,t)} c_{t−k}[k]) / (1 + 0.5 · min(7, t))` (float32 numpy). The paper's ACT-style
  "average" is this 1 : 0.5 weighting, not a uniform or exponential average. (`ensemble_version=2` = exponential
  weights; unused.) With `action_horizon` ≥ 8 no older chunk survives the shift, so ensembling is a no-op there
  (the shipped `ah_8` run = no ensembling).
- Gripper: if the ensembled `a[-1]` is not exactly ±1 it is set to +1 if > 0 else −1. The model works in raw LIBERO
  action space (gripper −1 open, +1 close); no other post-processing.

## Evaluation protocol (LIBERO; README command and the shipped run)
- `python eval/eval_libero.py --model_path .../model_last.pth --task_suite_name <suite> --task_name <task>
  --action_horizon 1 --ensemble_prediction 8 --task_id_count 10 --task_id_index <0..9>`: one process per task and
  chunk of 5 init states (the shipped `results.json` files each count 5 episodes).
- Each process: `np.random.seed(7)`, then the env (`OffScreenRenderEnv`, 256², `camera_depths=True`) with
  `env.seed(7)`, then its 5 episodes in order (`env.reset()`, `set_init_state(init_states[i])`). The global numpy RNG
  drawn by `reset` therefore restarts every 5 episodes; a single-process run of all 50 episodes would differ from
  episode 5 on. Episodes 0–4 of a task are the same under any partition into chunks of ≥ 5.
- 10 settle steps of `[0]*6 + [-1]` (`frame_skip`), then at most `max_steps` policy steps: 220 / 280 / 300 / 520
  (spatial / object / goal / 10; openpi's table), success = `done`. 50 init states per task (LIBERO's), 40 tasks, 2000
  episodes. Suite score = mean over tasks, average = mean over suites (`logs/parse_libero_results.py`).
- Shipped results (`model_last.pth_ah_1_ens_pred_8_eval_libero/`, per-episode mp4 + json, outcome in the file name):
  spatial / object / goal / 10 = 485 / 489 / 481 / 438 of 500 = **97.0 / 97.8 / 96.2 / 87.6, avg 94.65** = paper Table I.
  Without ensembling (`model_last.pth_ah_8_eval_libero/`, `action_horizon 8`): 94.0 / 97.0 / 92.8 / 84.0, avg 91.95 =
  paper Table II row 1 (92.0).
- Their env: MuJoCo / robosuite versions unrecorded (robosuite 1.4.0 accepts any MuJoCo ≥ 2.3; LIBERO cloned
  unpinned; numpy forced to 1.26.4 after LIBERO's requirements). Videos: `imageio.mimwrite(fps=10)` through imageio's
  FFMPEG plugin = imageio-ffmpeg 0.4.7's static ffmpeg 4.2.2 (the shipped mp4s say `Lavf58.29.100`, x264 core 159),
  agentview frames only (rotated back), one per policy step.

## Training (`rv_train/train.py`, `QwenActor.forward(get_loss=True)`)
- **Data**: HF `physical-intelligence/libero` (LeRobot **v2.0**, openpi's conversion of `openvla/modified_libero_rlds`:
  the four suites, no-noop, failed demos filtered, 256² **PNG** images already rotated 180°, raw LIBERO actions with
  gripper ±1, `fps` 10 in the metadata), 1693 episodes, 273,465 frames, 35 GB. Loaded with LeRobot 0.1.0
  (`LeRobotDataset` + `delta_timestamps`): frame t images, actions t−1 … t+7 (t−1 dropped; out of range → edge frame
  repeated, `actions_is_pad` ignored). Not our `LIBERO-fastwam` (FastWAM's regeneration: 1712 episodes, 277,713
  frames, 512² lossy video, gripper in [0, 1], 20 fps metadata): a VLA-0 reproduction must use the same data.
- Sample: `rgb` uint8-valued float [1, 2, 256, 256, 3] (decoded float `·255`), `instr`, `out_ori_act` [8, 7].
- **Image augmentation** (`rv/unifiers/image_unifier.py:image_unifier_transform`, train): per image a random 224×224
  crop (`torch.randint` top / left, independently for the two cameras), no resize, then one `ColorJitter(brightness
  0.2, contrast 0.2, saturation 0.2, hue 0.05)` call on the [1, 2, 3, 224, 224] tensor in [0, 1] (one random draw shared
  by both cameras, torchvision's random op order), `(·255).to(uint8)` (truncation). Eval uses the center crop and no
  jitter (a train / eval gap the reference accepts).
- **Sequence and labels**: the chat above + action text + `<|im_end|>\n`, right padding with `<|endoftext|>` (151643).
  Labels = input ids with the first `sysuser_len + 3` positions (system + user incl. image tokens + `<|im_start|>
  assistant\n`) and every 151643 set to −100: the loss covers the action characters, `<|im_end|>` and the final `\n`.
- **Masked action augmentation** (per sample, Python `random`, unseeded): with p 0.1 no masking, else `p ~ U(0, 0.4)`
  (`action_mask_aug_per`); `int(len(chars) · p)` character positions sampled without replacement; those positions get
  label −100 **and input id 30 (`?`)**. The paper: "randomly mask out characters in the target action string".
- **Loss**: logits upcast to float32, shifted CE (`ignore_index` −100), mean over all unmasked tokens of the batch.
- **Optimization**: `torch.optim.AdamW(lr = 5e-6 · n_gpus, weight_decay 1e-10, betas (0.9, 0.999), eps 1e-8)` directly
  on the **bf16 parameters** (no fp32 master weights; optimizer states bf16), no LR schedule (`LR_SCHED: none`), no
  warmup, no gradient clipping (`clip_grad_norm` 0), `torch.autocast(bf16)` (`AMP: true`; a no-op for bf16 weights).
- **Parallelism**: `mp.spawn` DDP on one node (`--devices 0,1,...`, `find_unused_parameters=True`), bf16 gradient
  all-reduce (DDP buckets in the parameter dtype). **No `DistributedSampler`**: every rank shuffles the whole dataset
  with its own unseeded `DataLoader(shuffle=True, drop_last=True, batch_size 8, num_workers 8)`, so one "epoch" is
  ⌊273,465 / 8⌋ = 34,183 steps per rank and covers the data n_gpus times. Seeds are commented out (nothing is seeded).
- Checkpoints: `model_last/` (`save_pretrained`, bf16) + `model_last.pth` (cfg, epoch, `model_state: None`, optimizer
  state) every epoch; `model_<epoch>` every 2 epochs.
- Released config: `num_epochs 24`, batch 8 / GPU, lr 5e-6 (×n_gpus). Paper: "Adam … 64 epochs with a batch size of 192
  and a learning rate of 5e-6 … approximately 32 hours on 8 A100 GPUs". See "Paper vs code" for what the checkpoint
  itself says.

## Reference environment (`scripts/setup_vla0_ref.sh`, `scripts/download_vla0_assets.sh`, <host>)
- `~/openram/third_party/vla0` @ `b78db19` with `libs/RoboVerse/libs/lerobot` @ `f396527` (0.1.0), LIBERO @
  `8f1084e` (shared `third_party/LIBERO`, `torch.load(..., weights_only=False)` patch as their setup.py), all fetched as
  GitHub tarballs (the commit is recorded in `.commit`; `git clone` over https fails intermittently from <host>).
- `envs/vla0_ref` (Python 3.10; `pip-freeze.txt` in the env): torch 2.7.1+cu128 (their pin is PyPI's 2.7.1 = cu126;
  cu128 = our other envs), torchvision 0.22.1+cu128, transformers 4.51.3, tokenizers 0.21.4, accelerate 1.6.0, peft
  0.15.1, qwen-vl-utils 0.0.10, numpy 1.26.4, scipy 1.15.3, datasets 3.5.0, huggingface_hub 0.36.2, pillow 12.3.0,
  lerobot 0.1.0 (editable), robosuite 1.4.0, **mujoco 3.3.2**, bddl 1.0.1, gym 0.25.2, imageio-ffmpeg 0.4.7,
  opencv(-headless) 4.11.0.86 (≥ 4.12 needs numpy 2), setuptools 80.9.0 (imageio-ffmpeg 0.4.7 imports
  `pkg_resources`, removed in setuptools 81; without it imageio silently falls back to PyAV, which fails with av 17 at
  the first video write). Not installed: LIBERO's requirements.txt (robomimic, wandb,
  hydra, egl_probe), bitsandbytes (QLoRA only). `vla0` and `RoboVerse` are on `sys.path` through `vla0_ref.pth`.
- `envs/vla0_ref/bin/sim-python` = python with LIBERO's config, EGL on the GPU (the NVIDIA EGL userspace libraries of
  the host driver, 580.126.09 on <host>, in `cache/nvidia/`) and `HF_LEROBOT_HOME=~/openram/data/lerobot`.
- Weights (`models/`): `Qwen/Qwen2.5-VL-3B-Instruct` @ `6628554` (linked as `third_party/vla0/Qwen`, since the
  reference loads the relative id `Qwen/Qwen2.5-VL-3B-Instruct`), `ankgoyal/vla0-libero` @ `6c62a51` (`config.yaml`,
  `dataset_stats.pkl`, `model_last.pth`, `model_last/`; sha256 of the LFS files checked), and the `meta/` of
  `physical-intelligence/libero` @ `9dfa695` (= branch v2.0; the eval reads its camera keys) in `data/lerobot/`.
- Network notes for <host>: hf-mirror's Xet path stalls (`HF_HUB_DISABLE_XET=1`); PyPI crawls for some files, tuna
  is fast; aliyun's cu128 wheels come at ~0.5 MB/s per connection (the torch wheel is fetched in 32 ranges and checked
  against download.pytorch.org's sha256).

## Reference smoke run (<host>, one A100, 2026-11-18)
- `scripts/vla0_ref_smoke.sh`: the reference's own `eval/eval_libero.py` with the README settings (`--action_horizon 1
  --ensemble_prediction 8`, greedy, default `torch.compile`, default EGL rendering with MSAA), episodes 0–4
  (`--task_id_count 10 --task_id_index 0` = the first process of each task in the shipped run, fresh env seeded 7) of
  one task per suite, chosen to include shipped failures: spatial `pick_up_the_black_bowl_between_the_plate_and_the_
  ramekin_and_place_it_on_the_plate`, object `pick_up_the_cream_cheese_and_place_it_in_the_basket`, goal
  `put_the_wine_bottle_on_the_rack`, 10 `LIVING_ROOM_SCENE2_put_both_the_alphabet_soup_and_the_tomato_sauce_in_the_basket`.
  Two processes on GPU 2 (`runs/vla0_smoke_{a,b}`). `scripts/vla0_ref_compare.py` compares each episode with the shipped
  one: outcome, policy steps (= video frames), mp4 sha256, first frame whose decoded pixels differ.
- Results (ours / shipped; S success, F failure; steps; first differing frame):

  | suite (task) | outcomes, ep 0–4 | policy steps, ep 0–4 | first differing frame |
  |---|---|---|---|
  | spatial (bowl between plate and ramekin) | SSSSS / SSSSS | 79/80, 73/71, 86/84, 80/79, 70/76 | 0 (all) |
  | object (cream cheese) | SSFSS / SSFSS | 124/124, 120/119, 280/280, 128/128, 163/163 | 62, 73, 185, 60, 100 |
  | goal (wine bottle on rack) | SFSSF / SSSFS | 154/160, 300/146, 154/144, 135/300, 300/203 | 0 (all) |
  | 10 (soup and sauce in basket) | SSSSS / SSFSS | 279/272, 248/250, 329/520, 257/258, 282/277 | 0, 76, 34, 0, 71 |

- **Same outcome in 16 of 20 episodes; 17 / 20 successes on both sides** (ours 5 / 4 / 3 / 5, shipped 5 / 4 / 4 / 4).
  Same outcome and same step count in 4 episodes; no mp4 is byte-identical. Object episodes (and 3 libero_10 ones)
  decode pixel-identical to the shipped videos for their first 34–185 frames, and 4 object episodes end on the same
  step: before divergence our reference env reproduces the authors' trajectories frame for frame (MuJoCo 3.3.2 / numpy
  1.26.4 are at least consistent with theirs). Spatial and goal differ from frame 0 (≈ 28 % of pixels, but only
  0.06–0.14 % by more than 8 levels, spread over the image: render noise, not a different scene), so their
  trajectories drift: spatial by a few steps with the same outcomes, goal (a hard task: 44 / 50 shipped) into 3
  different outcomes out of 5 (ours 3 / 5, shipped 4 / 5).
- **Run-to-run determinism** (`runs/vla0_smoke_c1`, `_c2`: the spatial task again with `--no-torch-compile` and MSAA
  off, `scripts/parity/no_msaa`): the two runs give byte-identical videos for all 5 episodes; outcomes 5 / 5 =
  shipped, steps 81 / 78 / 87 / 77 / 69 vs shipped 80 / 71 / 84 / 79 / 76. The default setting is not reproducible: an
  aborted first attempt of spatial episode 0 (same settings as run a) ended at step ~75, run a at 79. So the per-bit
  parity harness must run both sides eager (or both with the same compiled artifacts) with MSAA off; outcome agreement
  with the authors' own run is a distribution-level check only.
- **Cost.** Per env step one full chunk is generated: ~208-token prefill (+ ViT on 512 patches) and ~225 decoded
  tokens (56 numbers of 1–4 digits + 55 spaces + `<|im_end|>`). Measured on one A100 shared by 2 compiled processes:
  ~4.2 s per env step each (~0.48 steps/s per GPU); one compiled process alone: ~3.7 s (0.27 steps/s); with a third
  (eager) process: ~6.5 s compiled, ~10 s eager. Wall time per episode (incl. ~2–3 min model load + compilation for
  the first episode of each task): spatial 400–575 s, object 700–1700 s, goal 870–2000 s, libero_10 950–1950 s. The
  authors' full run took **327,370 policy steps** (`scripts/vla0_shipped_steps.py` on their 2000 videos: spatial /
  object / goal / 10 = 52,870 / 69,436 / 59,548 / 145,516 = 105.7 / 138.9 / 119.1 / 291.0 per episode), so a full
  4-suite eval is ≈ 327k / 0.45 ≈ **200 A100-hours** (~25 h on 8 GPUs, compiled, 2 processes per GPU), ~1.5× that
  eager. The paper's 4 Hz (5090) is the streaming one-step mode without ensembling, not this protocol.

## Parity plan
Reference side: `envs/vla0_ref`, the reference's own functions called directly (not re-typed), dumps in
`~/openram/runs/vla0_parity/`; ours: `openram` (re-implemented, P9). GPU fixtures on one A100 (bf16, SDPA), eager
(see decision 2). Every comparison is `torch.equal` / byte equality unless stated.

**Inference fixtures** (released checkpoint; inputs = raw env observations recorded by the closed-loop dumper on a few
episodes of each suite, ~50 steps, so they cover the wrist / agentview content the eval sees):
1. *Processor* (CPU): the uint8 tile (sha1), chat text, `input_ids`, `attention_mask`, `pixel_values` (float32),
   `image_grid_thw`, the mRoPE `position_ids` / `rope_deltas` (`get_rope_index`), for the generation prompt and for a
   training sequence (labels too). Also the action-text encode of fixed float actions (incl. bounds and .5 cases) and
   the decode of crafted strings (short, long, double space, > 1000, empty).
2. *Network* (GPU): prefill on the reference's inputs: ViT output (merged image embeddings), last-layer hidden states
   and the float32 logits of the last position; then the per-step decode logits along the reference's own token path
   (KV cache, 1 token per step), i.e. teacher-forced on its generated ids.
3. *Generation*: per step the processed scores after the repetition penalty and after the allow-list mask, the chosen
   id, and the full generated id sequence / text / parsed `out_ori_act` [8, 7] (float32 bytes). Includes at least one
   observation where the penalty changes the argmax (search the recorded steps for one; record how often it happens).
4. *Open loop*: one recorded episode replayed (the reference's observations, no env): the 8-chunk ensemble state and
   the executed action at every step bit-equal (exercises the 0.5 / 1 weights, the drop of exhausted chunks and the
   gripper binarization).
5. *Closed loop*: `scripts/parity/libero_closed_loop.py`-style, ref = the reference's `eval_run` (its env, its
   `model_act`), ours = our policy + env adapter, same sim env, `no_msaa` rendering: per step image sha1, generated text,
   executed action; per episode success and steps. Both sides eager with MSAA off, the setting in which the reference
   reproduced itself byte for byte (smoke run, c1 / c2). Episodes: the 4 smoke tasks, episodes 0–4 (20 episodes,
   ~8 GPU-hours for both sides). If our port is to be run compiled for speed, compiled-vs-eager is a separate,
   statistical check (compiled kernels are not bit-stable, see the smoke run).

**Env adapter differences** (implemented as eval parameters, see "Port"): VLA-0's protocol is not FastWAM's (our
`openram/envs/libero.py`): 10 settle steps (not 30), max steps 220 / 280 / 300 / 520 (not 400 / 700), seed 7, a
fresh env every 5 episodes, `camera_depths=True`, raw 256² frames (crop in the processor, no PIL resize), raw gripper
±1 (no canonical 0 / 1 mapping in the model space), success = `done`. The sim env for both sides must be the same
package set (numpy / MuJoCo change trajectories): use `envs/vla0_ref` (numpy 1.26.4, MuJoCo 3.3.2) as the simulator
env of our worker for VLA-0, or prove the libero env gives identical rollouts.

**Training parity** (before any long run):
1. *Data*: `physical-intelligence/libero` @ v2.0 (35 GB) on the training host; our reader (v2.0 parquet with PNG bytes,
   or a v3 conversion: decision 4) vs `LeRobotRV` + `Image_Unifier` at fixed indices incl. episode ends: uint8 images,
   instruction, `out_ori_act`, with augmentation off and on (RNG patched to fixed crop offsets / jitter factors and order).
2. *Loss*: one batch of 8 with the masking RNG patched (same `random` draws): `input_ids` (with `?` substitutions),
   labels, loss and all gradients bit-equal on one GPU (bf16, SDPA, `torch.use_deterministic_algorithms`).
3. *Optimizer*: torch AdamW on bf16 parameters (foreach default), 10 steps from the released base weights on fixed
   batches: parameters and states bit-equal.
4. *Multi-GPU*: the reference DDP (bf16 all-reduce, per-rank full-dataset shuffling) vs our trainer for 10 steps on 4–8
   GPUs; expect the FastWAM pattern (bit-equal per-rank losses at step 1, reduction-order differences after).
5. Full run, then the 2000-episode eval with the reference protocol; target 94.7 ± 1–2 (the shipped run's 94.65).

## Paper vs code (and notes)
- Optimizer: paper "Adam"; code / released config `adamw` (weight decay 1e-10, i.e. effectively Adam).
- Schedule: paper "64 epochs, batch 192, lr 5e-6, ~32 h on 8 A100"; config `num_epochs 24`, batch 8 per GPU, lr
  5e-6 × n_gpus (linear scaling in `get_optimizer`), and each rank iterates the whole dataset per "epoch" (no
  `DistributedSampler`). **The checkpoint itself** (`model_last.pth`, `scripts/vla0_ref_probe.py`): `epoch` 23 (24
  epochs), optimizer lr **4e-5 = 5e-6 × 8 GPUs**, AdamW betas (0.9, 0.999), eps 1e-8, wd 1e-10, `foreach` default,
  exp_avg / exp_avg_sq **bf16** (824 tensors), **step 252,000 = 24 × 10,500**. The released trainer at batch 8 would
  do 34,183 steps per epoch, so the internal trainer ended its epochs early: 10,500 = 35 × 300, and the trainer checks
  its (stripped) time limit every 300 batches. Total: 252,000 steps × 64 samples = 16.1 M samples ≈ 59 passes over
  the 273,465 frames (≈ the paper's "64 epochs"; the paper's batch 192 matches nothing in the checkpoint). Recipe to
  reproduce: 8 GPUs × 8, lr 4e-5 constant, 252,000 steps.
- The released checkpoint was trained by an internal version of the code: `EXP_ID` `qwen_7_EXP.LRS_none_MD.QW.AM_5`
  encodes the command-line overrides `EXP.LR_SCHED none` and `MODEL.QWEN.action_mask_aug 5` (`short_name`: `AM` =
  `action_mask_aug`), a key that does not exist in the released config / `QwenActor` (only `action_mask_aug_per` 0.4
  does). Whatever variant "5" selected is unknown; the released code always applies the masking described above.
- Ensembling: paper "average these predictions" (ACT); code: weight 1 for the newest chunk, 0.5 for each older one.
- Decoding: the paper does not mention the allow-list processor nor the inherited `repetition_penalty` 1.05.
- System prompt: paper "space-separated", "(0 - 1000 each)"; code "space separated", "(0-1000 each)" (the code's string
  is what the checkpoint saw).
- Inference speed: paper 4 Hz on a 5090 *without* ensembling and streaming one step (`get_one_step_action`: generate
  only the next 7 numbers); the LIBERO eval with ensembling generates the full 8-step chunk at every env step.
- Train / eval image gap: random crops + color jitter in training, center crop at eval.
- `tile_images` names H "width" and W "height"; harmless for square tiles.
- LeRobot: trained with LeRobot 0.1.0 (v2.1 API, the dataset is v2.0 and its stats are loaded as is); the later
  0.4.3 submodule bump needs a v3 dataset and is not what produced the checkpoint.
- vla0-trl (MilkClouds, a TRL re-implementation, not used here): 92.2 avg (-2.5) with 8 GPUs × 8, lr 4e-5, 32
  epochs, gradient clipping; "the gap is unclear". Not a reference for us, but a warning that a non-bit-exact
  re-implementation lands ~2.5 points low.

## Compute
- **Training**: our port, one A100, batch 8 (the recipe's per-GPU batch), bf16 weights + AdamW on them, default
  kernels: **1.27 s per step** (`scripts/parity/vla0_train.py time`, 12 steps, ~3.4 k tokens per batch), 59.4 GiB
  allocated. The checkpoint's 252,000 steps on 8 GPUs: ≥ 89 h before DDP communication, i.e. ~3.7–4 days on one
  8-GPU node (~710–790 A100-hours). This is well above the paper's "~32 h on 8 A100" (≈ 0.46 s per step at batch 8 per
  GPU, which our A100 measurement does not reach; the FLOP estimate, 1.0e13 per sample, gives ~33 h only at 55 % MFU).
- **Evaluation**: one generate of a full 8-step chunk per env step, batch 1: the full protocol is 327k env steps ≈ 200
  A100-hours compiled with 2 processes per GPU (smoke run, "Cost"); eager (the parity setting) ~1.5×.

## Decisions (user, 2026-11-20)
1. Qwen2.5-VL is **ported** from transformers 4.51.3 into `openram/models/vla0/` (option B): the latest release,
   5.23.0, is not bit-identical to 4.51.3 on VLA-0 (see "Port"), so no transformers dependency.
2. Per-bit parity in the deterministic setting (eager, MSAA off); what `torch.compile` changes is measured separately.
   Final eval (revised 2026-11-20): our port **eager** (no `torch.compile`: our port has no compiled path, compiled
   kernels are not run-to-run stable) with **MSAA on** (the README's rendering), otherwise VLA-0's protocol; ~300
   A100-hours. Compared with 94.7 and, per episode, with the authors' 2000 shipped (compiled) videos; no compiled
   reference rerun.
3. Interim checks on a fixed subset (episodes 0–4 of every task); one full eval at the end.
4. Training data: `physical-intelligence/libero` converted to LeRobot v3.0 with lossless FFV1 video
   (`~/openram/data/lerobot/physical-intelligence/libero_v30_ffv1`, `scripts/convert_lerobot_v2_to_v30.py --codec
   ffv1`) and read by `LeRobotDataset` through `openram.data.libero_openpi` (user decision 2026-11-23: v3 with
   lossless video provided it equals the PNGs). Gate: every frame of both cameras and every column equal to the
   v2.0 PNG original (273,465 frames, 0 mismatches; `scripts/parity/libero_v30.py`); DESIGN §3 has the numbers.
5. Training recipe = the checkpoint's, as recipe parameters (8 GPUs × 8, lr 4e-5 constant, 252,000 steps, bf16 weights
   with AdamW on them, no clipping, per-rank full-dataset shuffling), plus our seeding.
6. Our LIBERO env must give identical rollouts to the reference's: our worker runs in `envs/vla0_ref` (the reference's
   simulator packages) and is checked render for render.
Eval protocol: VLA-0's (seed 7, 10 settle steps, its max steps, a fresh env every 5 episodes, action_horizon 1 + 8-chunk
ensembling, binarized gripper) as parameters of `scripts/eval_libero.py` (`--model vla0 --preset vla0`).

## Port (`openram/models/vla0/`)
- `configuration_vla0.py`: `TextConfig` / `VisionConfig` / `TokenIds` (defaults = Qwen2.5-VL-3B and its tokenizer),
  the action range (the checkpoint's stats), image sizes, augmentation, decoding and ensembling settings; defaults =
  the released LIBERO checkpoint and its eval.
- `processing_vla0.py`: crops / tile / ColorJitter (training: the reference's torch RNG draw order), the slow image
  processor's arithmetic (float64 rescale, float32 normalize, patch order: copied from transformers 4.51.3), the prompt
  (no "Picture 1: "), the `tokenizers` encode of the checkpoint's `tokenizer.json`, labels + masked action augmentation
  (Python `random`, the reference's draw order), the action text codec, gripper binarization in `postprocess_actions`.
  Padded action steps use the last valid step (= what the data layer repeats there), so padding values never matter.
- `modeling_vla0.py`: the ViT (window attention via one SDPA call with a block-diagonal mask), mRoPE decoder with SDPA
  and transformers 4.51.3's causal-mask rules, `get_rope_index`, greedy decoding with a list KV cache, the repetition
  penalty and the allow-list (as `GenerationMixin._sample`; `lm_head` over every prefill position, as 4.51.3, which has
  no `logits_to_keep`), the text parse, the temporal ensembling as policy state (`ensemble` > 1: stateful, one action
  per call), CE loss on float32 logits. All transformers code is copied with `# Copied from` headers and trimmed to
  the path VLA-0 runs; the VLA-0 logic is re-implemented (P9). RoPE frequencies stay float32 (`_keep_in_fp32_modules`).
- `convert_vla0_checkpoint.py`: an HF `save_pretrained` folder (base Qwen or the released `model_last/`; same 824
  tensor names, `lm_head` tied) -> policy on the meta device, plus a config check against `config.json`.
- One deliberate divergence: generated text with no whole 7-number step parses to the middle of the range (the
  reference returns an empty chunk and its eval then fails on it); it never occurs in a valid reference run.
- Why not a newer transformers (5.23.0, checked on the reference episode with `scripts/parity/vla0_hf.py` and
  `vla0_hf_layers.py`): 4.51.3 in our env reproduces the reference on 81 / 81 calls (every logit, score, id); 5.23.0
  differs from the first ViT block on (0.4 % of values, growing through the tower; all decoder layers and logits
  differ): its non-flash vision attention runs SDPA per window without a mask instead of one masked call. Its default
  image processor (the former fast one) also fuses rescale + normalize in float32, so its pixel values differ too.
- Shared code: `openram/eval/libero.py` (`episodes_per_env`: a fresh re-seeded env every N episodes; per-episode
  policy state via `init_state`, passed to and returned by `predict_action`; stateless policies unaffected),
  `scripts/eval_libero.py` (`--model vla0`, `--preset vla0`, `--episodes-per-env`), `openram/trainer`
  (`master_weights=False`: AdamW on the bf16 weights; `shard_data=False`: per-rank full-dataset shuffling, seeded per
  rank). Defaults unchanged; tests in `tests/eval/test_libero.py`, `tests/trainer/`.

## Parity results (<host>, released checkpoint unless stated)
1. **Network + decoding + open loop** (`scripts/parity/vla0.py` on the reference's own eval episode, eager, MSAA off,
   81 policy calls): processor `input_ids` and `pixel_values`, the float32 logits and post-penalty scores of every
   decoding step, generated ids, decoded chunk, and the executed env action after ensembling + gripper binarization:
   **81 / 81 bit-identical** on each.
2. **Env**: `scripts/parity/vla0_env.py` replays the reference's env actions through our `LiberoEnv` (in envs/vla0_ref,
   MSAA off): all 81 renders (agentview + wrist) and success / steps identical (without the reference's
   `camera_depths=True`, which does not change the RGB renders). On the dumped smoke episodes, the episodes of a task in
   one env as the reference (the global numpy RNG carried over): **8 / 8 episodes identical** (spatial 0–4, object
   0–2: all 779 calls' renders, success, steps). Full dump (2026-11-20, the 4 smoke tasks × episodes 0–4):
   **20 / 20 episodes identical** (every call's renders, success, steps).
3. **Closed loop** (`scripts/parity/vla0_closed_loop.py`: `scripts/eval_libero.py`'s machinery with `--preset vla0` vs
   the reference's `eval_run` recorded by `vla0_ref_dump.py`, the 4 smoke tasks × episodes 0–4, eager, MSAA off,
   <host>, 2026-11-20): **20 / 20 episodes identical**: every executed env action exact, same success and policy steps
   (spatial 81 / 78 / 87 / 77 / 69, object 125 / 131 / 131 / 143 / 119, goal 129 / 142 / 179 / 168 / 221, libero_10
   385 / 260 / 399 / 265 / 261; all successes). The reference dump also reproduces the earlier deterministic smoke runs
   (spatial 81 / 78 / 87 / 77 / 69 steps), so its instrumentation changes nothing.
4. **Training data** (`scripts/parity/vla0_data.py`, 20 frames incl. episode ends): our reader + processor vs
   LeRobot 0.1.0 + RoboVerse on the v2.0 PNGs: raw camera values, the augmented 224 crops + jitter under the same
   torch seed, instructions, 8-step targets (edge-padded): **20 / 20 identical**, first with the v2.0 PNG reader, again
   (2026-11-23) with `LeRobotDataset` on the v3.0 FFV1 copy (vs the same reference dump, `runs/vla0_data/ref.pt`).
5. **Training steps** (`scripts/parity/vla0_train.py`, base Qwen2.5-VL-3B, batch 4 of those frames, Python `random`
   seeded for the masks, autocast bf16, AdamW lr 4e-5 / wd 1e-10 on the bf16 weights, 3 steps, one A100): our processor
   rebuilds the reference's input ids (with the '?' masks), labels and pixel values exactly; with
   `torch.use_deterministic_algorithms(True)` on both sides the loss, **all 824 gradients and all 824 updated weights are
   bit-identical at every step**. In default mode the reference does not reproduce itself (two reference runs: 11 / 824
   gradients equal at step 1, losses differ from step 2: atomics in SDPA's memory-efficient backward), and ours vs the
   reference looks the same (10 / 824).
6. **Multi-GPU training** (`scripts/parity/vla0_train_multi.{py,sh}`): the reference's `rv_train/train.py` setup
   (`QwenActor` on the base weights, DDP with `find_unused_parameters=True`, bf16 all-reduce, AdamW lr 5e-6 × world /
   wd 1e-10 on the bf16 weights, autocast bf16, its own loader + augmentation, per-rank batches) vs our trainer's `shard`
   (FSDP2, `master_weights=False`, DecoderLayer / VisionBlock units, bf16 reduce-scatter; **no autocast**, as our
   trainer), on the same per-rank inputs, deterministic algorithms, 10 steps, batch 4 per rank, base Qwen2.5-VL-3B.
   **2 ranks (<host>, 2026-11-21): bit-identical throughout**: both ranks' losses at all 10 steps, all 824 reduced
   gradients at step 1, all 824 weights after every step (the weights moved 5.7e-4 relative L2 from the init). So
   autocast is a no-op for this bf16 model, and FSDP2's units do not reorder any bf16 gradient sum here (the tied
   embedding / `lm_head` weight included: no float32-kept parameter, unlike π0.5). With 2 ranks the reductions cannot
   differ (DDP's a / 2 + b / 2 and an average (a + b) / 2 round the same: halving is exact); 4 ranks test the
   summation order: queued (session `vla0_train_multi4`, `scripts/wait_gpu.sh 4 1000`). Expected there: per-rank
   step-1 losses bit-equal; reduced gradients may differ by bf16 ulps where NCCL's all-reduce (DDP) and
   reduce-scatter (FSDP2) sum the four ranks in another order, and the runs drift from there.
   **4 ranks, run 1 (<host> GPUs 0-3, 2026-11-26, `runs/vla0_train_multi4`)**: step-1 losses bit-equal on all 4 ranks
   (1.4177261591 / 1.6594926119 / 1.8113498688 / 1.5236568451); reduced gradients 0 / 824 tensors identical, 27.07%
   of the values differ, relative L2 median 2.85e-3, max 7.11e-3 (π0.5's 4-rank gate: 2.83e-3); weights after step 1
   304 / 824 identical, then drifting (losses apart from step 2; final weights 1.55e-4 relative L2 median, the
   reference moved 1.2e-3). Run 1 had no mechanical test that the gradient differences are reduction order only, so
   the script now gates as π0.5's (`pi05_train_multi.py`): the reference also saves each rank's local step-1
   gradients (an extra `no_sync` backward first, RNG states restored, its loss asserted equal to the real pass), and
   every element x of our reduced gradients must satisfy |x − m| ≤ (2^-8 + 2^-20) · Σ_r |g_r| around the exact mean
   m (float64) of the local ones; GATE_PASS / GATE_FAIL. Checked on simulated bf16 reductions (two summation orders:
   42% of values differ, max 0.53 × the bound; a perturbed element and a missing tensor are caught).
   **4 ranks with the checkpoint's recipe (2026-11-28, `runs/vla0_train_multi4_recipe2`, `vla0_train_multi.sh 4 <out>
   64 4e-5`): GATE_PASS.** Global batch 64 = 16 per rank as 2 passes of 8 (the reference at 16 per pass runs out of
   memory: no gradient checkpointing), losses / 2, gradients accumulated locally and reduced once (ours: the trainer's
   `micro_batches`; the reference: DDP `no_sync` on the first pass), lr 4e-5. Step 1: both passes' losses bit-equal on
   all 4 ranks; reduced gradients 0 / 824 tensors identical, 24.60% of the values differ, relative L2 median 2.79e-3,
   max 8.59e-3; every element within the bound (ours max 0.730 × the bound, the reference's DDP 0.741); weights after
   step 1 260 / 824 identical, then drifting (losses apart from step 2, as run 1).

## Full training run (P): 94.1 vs the paper's 94.7 (the authors' shipped videos: 94.65)
`runs/vla0_libero_r1` (<host>): the checkpoint's recipe as decided (global batch 64, lr 4e-5 constant, bf16 + AdamW,
252,000 steps = the reference's 24 "epochs"; run on 4 GPUs x 16 as 2 passes of 8, the GATE_PASS configuration above,
our seeding), then one eval of `policy/step_252000` per suite (eager, MSAA on, `--preset vla0`, 50 trials per task;
finished 2026-12-18):

| | spatial | object | goal | libero_10 | avg |
|---|---|---|---|---|---|
| ours (r1, step 252,000) | 97.8 | 98.4 | 95.6 | 84.6 | **94.1** |
| authors' shipped videos (compiled) | 97.0 | 97.8 | 96.2 | 87.6 | 94.65 |
| paper Table I | | | | | 94.7 |

Within the target band (94.7 +- 1-2) on three suites and above the shipped run on two; the gap is libero_10
(84.6 vs 87.6, task 8 "put both moka pots on the stove" 20 / 50). Not bit-reproducible by construction (4-rank
reduction order, GATE_PASS above), so per-episode comparison is not meaningful here.
