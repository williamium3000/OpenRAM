# ReconVLA spec (port target)

Paper: arXiv 2508.10333 (v1, 14 Aug 2025, the only version; AAAI 2026). Code: `OpenHelix-Team/ReconVLA` @ `047ccd9`
(`main`, 2026-04-01; MIT). `github.com/Chowzy069/Reconvla` (the README / HF card link) redirects to the same repo; its
`master` branch (`21e26b1`, 2025-08) is an older snapshot without the data helpers. Paths below are relative to
`reconvla/` unless stated. The code is a LLaVA / ROSS fork ("rossvla"): the released checkpoints say
`"architectures": ["RossQwen2ForCausalLM"]`, `"ross_enable": true`, while the released code names it `ReconQwen2ForCausalLM`
/ `recon_enable` (model_type `recon_qwen2` in both, so the checkpoints load).

Released weights `zzyzyzy/ReconVLA` (HF, card: Apache-2.0, sha `8fbe73e`): `pretrain-checkpoint-10388` (large-scale
pretrain) and `checkpoint-5554` (= pretrain, then CALVIN ABC→D fine-tune). Each is a full HF checkpoint (bf16, 16.4 GB,
8.2 B parameters: LLM, SigLIP, projector, denoiser, VAE) plus `trainer_state.json`, `training_args.bin` and 6 `rng_state_*.pth`
(no optimizer states). **No LIBERO, ABCD→D or Bridge checkpoint exists, and the paper reports no LIBERO result** (checked:
HF author `zzyzyzy` has one repo, the project page, all 18 GitHub issues; LIBERO appears only as pretraining data).

## Architecture (`recon/model/`)
LLaVA layout, single image slot. Shapes for batch B; sequence = 69 text ids + 729 image tokens = 797 positions at
inference (CALVIN prompt), + 36 answer tokens in training.
- **Vision**: SigLIP so400m-patch14-384 (`google/siglip-so400m-patch14-384`), frozen (`requires_grad_(False)`, run under
  `no_grad`). Input `[B,3,384,384]` normalized with mean = std = 0.5; features = `hidden_states[-2]` (the tower hardcodes
  `select_layer=-2`) → `[B,729,1152]` (27×27 patches, no CLS).
- **Projector** `mm_projector` (`mlp2x_gelu`): Linear(1152→3584) → GELU → Linear(3584→3584) → `[B,729,3584]`.
- **LLM**: Qwen2-7B layout (28 layers, hidden 3584, 28 heads / 4 KV heads, head dim 128, FFN 18944, RMSNorm 1e-6, RoPE θ
  1e6, untied `lm_head`, config vocab 152064). Initialized from `HaochenWang/ross-qwen2-7b` (ROSS = Qwen2-7B-Instruct +
  SigLIP, trained with reconstruction), per the pretrain checkpoint's `_name_or_path: ./ross-qwen2-7b`; the paper calls it
  "LLaVA-7b with Qwen2-7b". The image features replace the single `<image>` placeholder (id −200) in the embedded prompt
  (`prepare_inputs_labels_for_multimodal`); right padding, position ids restart at 0 per sample.
- **Reconstruction head** (training only; `mm_inv_projector`, `denoiser_vit3x` → `denoiser_dit.ReconDenoiser`, the DiT
  variant; `denoiser_vit.py` is unused): see below. **VAE** `pixel_decoder`: FLUX.1 AE (diffusers `AutoencoderKL`,
  16 latent channels, scaling 0.3611, shift 0.1159), frozen.
- Inference uses only vision + projector + LLM (authors, issue #12): the denoiser and VAE are not even constructed by
  `from_pretrained` (`ReconMetaModel.__init__` builds only the vision tower and projector; their checkpoint tensors are
  dropped as unexpected keys).

## Inputs and prompt (CALVIN; `scripts/helper/calvin_json.py`, `train_vla.py`, `serve/flask_server.py`)
- **Image**: one composite `334×334` RGB image, static camera (200×200) on top, gripper camera (84×84) below, each
  resized with PIL LANCZOS. **Training** split: static `334×173` (`334·14//27`), gripper `334×161`; saved as JPEG
  (PIL default quality 75). **Inference** split: static `334×167`, gripper `334×167`, not JPEG-compressed. The SigLIP
  processor then resizes 334→384 (bicubic), rescales 1/255, normalizes (x−0.5)/0.5. `image_aspect_ratio=pad` is a no-op
  (square).
- **Prompt** (conv `qwen_2`, `SeparatorStyle.TWO`, sep " ", sep2 `<|im_end|>`, system replaced for embodied data):
  `"A chat between a curious human and an artificial intelligence robot. The robot provides actions to follow out the
  user's instructions. USER: {instr}\n<image>\n{instr}\n{obs} ASSISTANT:"` (the instruction twice: "instruction tokens
  before the image tokens" so image tokens attend to them; `double_instruction=True`). Training appends
  `{actions}<|im_end|>`.
- **Proprio** `{obs}`: CALVIN `robot_obs` (15-d) normalized with `statistics.yaml` mean / std (+1e-5), divided by 3, then
  tokenized like actions (256 bins, below) → 15 tokens. The code does not tokenize them as text: it decodes the 15 ids to
  a string, puts it in the prompt, tokenizes the prompt, then overwrites the 15 ids before the first id 35560 (the
  ` ASSISTANT` token) with the real 15 ids (`preprocess_qwen_2_vla`; same splice in the server). Same for the actions:
  everything between the last id 25 (`:`) and the final token is replaced by the 35 action ids.
- **Labels** (`mask_qwen_labels`): every token after the last `:` (id 25): 35 action ids + `<|im_end|>`; the rest −100.

## Action tokenization (`action_tokenizer.py`, OpenVLA-style)
- Actions: CALVIN `rel_actions` (already in [−1, 1]: Δpos ×50, Δeuler ×20, gripper ±1), **not normalized further**
  (`encode_actions(statistics=None)`; the `act_min_bound / act_max_bound` in `statistics.yaml` are absolute-action
  bounds, unused). Chunk = the current and next 4 steps (`future_k=5`; past the end of the language window, the last
  action is repeated) → 35 values, step-major (`[a_t(7), a_t+1(7), …]`).
- Bins: `np.linspace(-1, 1, 256)` edges, `np.digitize` (clipped to [−1, 1]) → d ∈ [1, 256]; token id =
  `tokenizer.vocab_size − d` = 151643 − d ∈ [151387, 151642] (the last 256 BPE merges of Qwen2, overwritten).
- Decode: `bin_centers[clip(151643 − id − 1, 0, 254)]` (255 centers); the client then sets the gripper to 1 if > 0, else −1
  (CALVIN: 1 = open; the middle bin center and the 0.0 padding give −1).
  Any generated id outside the action range decodes to a clipped bin silently.

## Reconstruction branch (`recon_arch.compute_vm_loss`, `multimodal_denoiser/denoiser_dit.py`)
- **Target ("gaze region")**: a second composite image `image_target`: the detector crop of the static camera (resized
  LANCZOS to `334×173`) on top and the **full gripper image** (`334×161`) below; then the same SigLIP preprocessing →
  `[B,3,384,384]`, mapped back to [−1, 1] (identity for mean = std = 0.5), clamped, bilinearly upsampled to 432×432
  (`decode_image_size = 27·16`).
- **Tokens z0**: VAE encode, `posterior.sample()` (random), `(z − 0.1159)·0.3611` → `[B,16,54,54]`, 2×2 patchified →
  `[B,64,27,27]`. No grad.
- **Condition h_R**: the LLM's last hidden states (after the final RMSNorm) at the 729 image positions of the input
  image (`boi_ids..eoi_ids`) → non-affine LayerNorm (`ln_pre`) → `[B,3584,27,27]`.
- **Denoiser** (DiT, 63.9 M trainable + a 0.75 M fixed pos-embed): `x_embedder` 1×1 PatchEmbed 64→1024 + fixed 2-D
  sin-cos pos-embed; `t_embedder` (256-d sinusoid → MLP 1024); `z_embedder` SiLU → Linear(3584→1024); per-token condition c = t_emb + z_emb; 3 DiT blocks
  (width 1024, 16 heads, MLP 4096, adaLN-Zero, timm `Attention` / `Mlp`, tanh-GELU); final adaLN layer → 64 channels
  (ε prediction). DiT init (xavier, zero adaLN / output).
- **Diffusion** (guided-diffusion / DiT `create_diffusion`): 1000 steps, cosine ᾱ schedule (iDDPM, β ≤ 0.999),
  ε-prediction, fixed-large variance (unused in training), loss = MSE. Each sample is repeated 4× (4 independent t ~
  U{0..999} and noises). `vm_loss = mean(all) · mask / (mask + 1e-6)`, i.e. the plain mean (every sample has an image).
- The denoiser runs inside `torch.amp.autocast('cuda', dtype=torch.float32)` on `.float()` inputs (under DeepSpeed its
  weights are bf16; the fp32 autocast computes the ops in fp32).

## Loss
`loss = CE(actions + <|im_end|>, mean over the 36 labelled tokens of the batch) + vm_loss` (weight 1; paper:
L = L_action + L_visual). The CE is computed on float32 logits over the full vocabulary.

## Training recipe
`scripts/train_vla/{pretrain,finetune}.sh`, `train_vla.py` (fine-tune), `pre_train_vla_action.py` (pretrain: multiple
JSONs with `--data_proportions`, base64 images for LIBERO / Bridge, `random.shuffle` of the list). HF `Trainer`
(transformers 4.43.1) + DeepSpeed ZeRO-3 (`scripts/zero3.json`), bf16, tf32, gradient checkpointing, AdamW (torch,
β 0.9/0.999, ε 1e-8), weight decay 0, lr 2e-5, warmup ratio 0.03, cosine to 0, 2 epochs, `group_by_modality_length`
(LLaVA sampler; all samples are multimodal, so it is a length-grouped shuffle with megabatch = world·GA·8), sdpa
attention, `model_max_length` 32768. Trainable: LLM, projector, denoiser (7,696,481,856 parameters, measured); frozen: SigLIP, VAE.
`training_args.bin` of both releases confirms: seed 42, lr 2e-5, 8 × 8, `max_grad_norm` 1.0 but the DeepSpeed config
has no `gradient_clipping` (HF only fills it when present as "auto"), so **no clipping** (logged grad norms up to 68),
`dataloader_drop_last` False, DS `train_batch_size` 384; fine-tune `output_dir` `ross-AF-0729-action`.

What the released `trainer_state.json`s show (ground truth for the released runs):

| | pretrain-10388 | CALVIN ABC→D fine-tune 5554 |
|---|---|---|
| GPUs (rng_state files) | 6 | 6 |
| per-device batch × grad. accum. | 8 × 8 (8 vm/lm logs per logged step) | 8 × 8 |
| global batch | 384 | 384 |
| steps (2 epochs) / warmup | 10388 / 312 | 5554 / 167 |
| samples per epoch | ≈ 1.995 M | ≈ 1.066 M |
| loss start → end (lm / vm) | 8.0 / 0.26 → 0.67 / 0.16 | 1.62 / 1.00 → 0.25 / 0.20 |
| grad norm start → end | 68 → 3.3 | 9.1 → 2.1 |
| runtime | 117,074 s (32.5 h, 34.1 samples/s; authors say 4–5 days: probably the last session of a resumed run) | not logged |

- The fine-tune's vm_loss starts at 1.00: **the denoiser is re-initialized at fine-tuning** (zero-init output ⇒ MSE =
  E[ε²] = 1). This follows from the code: `from_pretrained` does not build `mm_inv_projector`, then
  `initialize_vision_modules` builds a fresh one (unseeded: the model is built before `Trainer` seeds). The pretrain's
  vm_loss starts at 0.26, so their pretraining code kept ROSS's trained denoiser, which the released code would not.
- Scripts say 8 GPUs (global batch 512); the released runs used 6 (global 384). The README says to keep the global
  batch fixed. Authors (issue #10): pretraining 4–5 days, fine-tuning 25–30 h, both on 8×H100.
- Pretrain data (`pretrain.sh`): `task_ABCD_D/training_r5.json` (proportion 1) + `bridge_pretrain.json` (0.0625) +
  `libero_pretrain.json` (1). **CALVIN ABCD contains env D**; if this script is what produced
  `pretrain-checkpoint-10388`, the ABC→D result is not zero-shot on env D (paper: "unseen backgrounds"). Bridge /
  LIBERO JSONs and their crops are not released and there is no script to build them.

## Data preparation (CALVIN; `scripts/helper/`)
1. `calvin_extract_task.py`: per language annotation of `auto_lang_ann.npy`, dump the static frames of its window to
   `<i>_<task>/img/` (+ `lang_ann.yaml`). Must be run per split into `<root>/{training,validation}/` (the next steps
   expect that layout; the README does not say so).
2. Gaze crops: `crop.py` + `main_worker.py`: **YOLOv8s fine-tuned on CALVIN** (`helper/best.pt`, 87.7 MB, in the repo;
   ultralytics 8.3.169; 10 classes: button, 3 blocks, switch, drawer, slider, drawer inside, slider inside, gripper),
   fp16, `conf=0`, batches of 16, highest-confidence box per class; the target class comes from a task→class table that
   depends on the gripper state (`actions[-1]` of the frame: open / closed); `push_into_drawer` (open gripper) = the
   block nearest the gripper in the *last* frame of the window; no box → the full static image. `stack_block`: a
   separate script (`stack_process.py`) projects block poses from `scene_obs` with the static camera matrices and crops
   fixed windows. `unstack_block`: **not automated** (manual LabelImg boxes per window, or an undescribed heuristic);
   frames without a crop are skipped by step 3. The paper says Grounding DINO (fine-tuned); the code uses YOLOv8 for
   CALVIN; the authors say they "fine-tune with task instructions" (issue #4); no Grounding DINO weights are released.
3. `calvin_json.py`: composite input and target images (above), JSON with the prompt and 35 actions; image names get a
   random `shortuuid` prefix.

Reproducibility of the crops: the detector weights and code are released, but the result is not a pure function of the
data: fp16 GPU inference, batch composition, JPEG re-encoding (cv2 quality 95, then PIL quality 75), multiprocessing
order; the unstack crops are manual. Bit-identical regeneration of their training set is therefore not expected; we can
regenerate it deterministically ourselves and treat it as our data.

## Evaluation (CALVIN; `evaluation/evaluate_policy_multiserver.py` + `serve/flask_server.py`)
- Two processes: a Flask server (model) and the CALVIN client (`calvin_env`), HTTP per call (raw uint8 images, JSON obs).
- Chains: `evaluation/question.json` (1000 chains of (initial state, 5 tasks); verified identical, in order, to CALVIN's
  `get_sequences(1000)`), first `--num_sequences` used (default **500**, also what the paper states: "evaluated over 500
  rollouts"); standard CALVIN uses all 1000.
- Each call returns 35 values; the client executes all 5 actions open-loop (gripper → ±1), checking success after each
  env step. Per subtask: `--ep_len` default **100 calls = 500 env steps** (standard CALVIN: 360). Instruction = the
  first validation annotation of the task; `seed_everything(0)`.
- Env: `get_env(<dataset>/validation)` builds env D from `validation/.hydra/merged_config.yaml` only (no frames needed);
  PyBullet renders through its EGL plugin (`use_egl: true`) on the GPU in `EGL_VISIBLE_DEVICES` (their script: 0).
  `reconvla/statistics.yaml` (proprio mean / std) is identical to the CALVIN `statistics.yaml` vendored by other CALVIN
  harnesses (allenai vla-evaluation-harness, GR-1).
- Server: `load_pretrained_model` (no `torch_dtype` → **float32** LLM; SigLIP is loaded from the original fp32
  `./siglip-so400m-patch14-384`, the checkpoint's copy is dropped (it equals the bf16 rounding of the original, 448 / 448
  tensors); `device_map="auto"`; config sdpa, but `output_attentions=True` in `generate` makes transformers 4.43's
  `Qwen2SdpaAttention` fall back to the manual (eager) attention, logged), greedy (`temperature=0` → `do_sample=False`) with the
  checkpoint's `generation_config` still applying **`repetition_penalty=1.05`**, eos {151645, 151643},
  `max_new_tokens=128`; output = all generated ids but the last, decoded to bin centers. The tokenizer has 151646
  entries, so `resize_token_embeddings(151646)` **truncates** the embedding and `lm_head` from 152064 rows (issue #7
  reports a load error from this on some setups).

**Released CALVIN checkpoint, evaluated with our framework** (`scripts/eval_calvin.py`, = the reference per bit, one
env, chains in order, <host> GPU 3):

| protocol | 1/5 | 2/5 | 3/5 | 4/5 | 5/5 | avg. len | |
|---|---|---|---|---|---|---|---|
| theirs (500 chains / 500 steps), `runs/reconvla_eval_theirs` | 96.8 | 86.8 | 76.0 | 67.4 | 59.2 | **3.862** | 26.5 h |
| paper (Table 1) | 95.6 | 87.6 | 76.9 | 69.3 | 64.1 | 3.95 | |
| standard CALVIN (1000 / 360), `runs/reconvla_eval_calvin` | 95.4 | 84.5 | 73.1 | 64.2 | 55.5 | **3.727** | 44.6 h |

3.862 vs 3.95: −0.09, ≈ 1.4 standard errors of a 500-chain mean (chain lengths have SD ≈ 1.4); the paper's number
may come from another chunking or run. So the released checkpoint gives ≈ 3.86 here: the full-run target.

**Our fine-tune** (`recipes/reconvla_calvin.py`, `runs/reconvla_calvin_r1` on <host>, 6 GPUs, 2026-11-20 → 21, 5438
steps): loss start → end lm / vm 1.73 / 1.00 → 0.229 / 0.211 (theirs 1.62 / 1.00 → 0.25 / 0.20), grad norm 9.07 →
1.95 (theirs 9.1 → 2.1); export `policy/step_005438` (bf16; its frozen SigLIP = the bf16 rounding of Google's file,
419 / 419 tensors, so `scripts/eval_calvin.py --policy` loads SigLIP from that float32 file, as the reference server
does). The process got SIGABRT (`munmap_chunk(): invalid pointer`) at exit, after the checkpoint and export were
written (as ImageWAM's runs). Eval, their protocol (`runs/reconvla_eval_r1_theirs`, <host> GPU 7,
31.6 h): 95.6 / 85.6 / 76.4 / 69.4 / 60.0, **avg. len 3.870** vs the released checkpoint's 3.862 under the same
protocol (paper 3.95): the fine-tune is reproduced.

## Paper results (Tables 1–4)
CALVIN, success rate (%) of 1…5 tasks in a row, avg. length; 500 chains:

| split / variant | 1 | 2 | 3 | 4 | 5 | Avg. Len |
|---|---|---|---|---|---|---|
| ABC→D ReconVLA (recon + gaze + pretrain) | 95.6 | 87.6 | 76.9 | 69.3 | 64.1 | **3.95** |
| ABC→D w/o pretrain | 96.8 | 86.9 | 76.9 | 64.9 | 58.2 | 3.85 |
| ABC→D full-image reconstruction, no pretrain | 89.8 | 80.3 | 67.7 | 56.6 | 46.5 | 3.42 |
| ABC→D baseline (no reconstruction) | 88.8 | 76.1 | 63.7 | 57.0 | 49.0 | 3.36 |
| ABC→D explicit grounding (EG) | 94.4 | 82.5 | 70.9 | 62.2 | 50.2 | 3.61 |
| ABC→D CoT grounding (CG) | 47.0 | 14.3 | 1.6 | 0.0 | 0.0 | 0.63 |
| ABCD→D ReconVLA | 98.0 | 90.0 | 84.5 | 78.5 | 70.5 | **4.23** |

Also: `stack_block` 79.5% vs baseline 59.3%. Real robot (AgileX PiPer, 4 tasks, 20 trials each): figure only. **LIBERO:
none.**

## Paper vs code discrepancies / quirks (keep for parity)
1. Base VLM: paper "LLaVA-7b (Qwen2-7b + SigLIP)"; checkpoint: ROSS-Qwen2-7B.
2. Gaze detector: paper Grounding DINO; CALVIN code YOLOv8s (+ projection for stack, manual for unstack).
3. Target = gaze crop **plus the full gripper view** (composite), not only the crop.
4. Denoiser: paper "Transformer encoder blocks with self-attention"; code: 3-block adaLN-Zero DiT with per-token
   condition (`denoiser_vit3x` name maps to the DiT).
5. Train / inference image layout differ (173 / 161 vs 167 / 167 rows; JPEG vs raw).
6. Inference float32 + eager attention; training bf16 + sdpa.
7. `repetition_penalty=1.05` silently active at inference (greedy).
8. Eval: 500 chains, 500 env steps per subtask (paper only says 500 rollouts).
9. Scripts: 8 GPUs / global 512; released runs: 6 GPUs / global 384.
10. Denoiser re-initialized at fine-tuning (released code and released run); pretraining kept ROSS's denoiser.
11. `pretrain.sh` uses CALVIN ABCD (contains env D).
12. Proprio / action ids are spliced by position around ids 35560 / 25 (silent misalignment if the decoded text does not
    re-tokenize to the same length).
13. At inference the server feeds float16 pixels: they are rounded to float16, and so are the SigLIP features
    (`feature_select(...).to(images.dtype)`) before the float32 projector.
14. Library behaviour the reference's pins fix and newer versions change (reproduced in our code, not by pinning):
    Pillow >= 11 runs LANCZOS / BICUBIC's vertical pass first when the height shrinks much more than the width (the
    200 -> 334 x 167 static camera), which rounds differently from Pillow 10.4; cuDNN 9 runs SigLIP's float32 patch
    conv with TF32, which cuDNN 8.9 (torch 2.1.2) does not.

## Licenses
| component | source | license |
|---|---|---|
| ReconVLA code | OpenHelix-Team/ReconVLA | MIT |
| ReconVLA weights | zzyzyzy/ReconVLA | Apache-2.0 (HF card) |
| ROSS-Qwen2-7B (init) | HaochenWang/ross-qwen2-7b | Apache-2.0 (HF card) |
| Qwen2-7B(-Instruct) | Qwen | Apache-2.0 |
| SigLIP so400m | google/siglip-so400m-patch14-384 | Apache-2.0 |
| VAE | ModelScope `zzyzzzz699/recon_pretrained_vae` (labelled Apache-2.0); its config says `_name_or_path: ../checkpoints/flux-dev`, i.e. **FLUX.1 [dev]'s AE** (FLUX.1-dev non-commercial license; FLUX.1 [schnell] ships an AE of the same size under Apache-2.0, identity unverified: schnell's repo hides hashes without a token) | **accepted for research use** (user, 2026-11-18); not for commercial use unless shown identical to schnell's AE |
| YOLOv8 crop detector `best.pt` | ultralytics (AGPL-3.0), weights trained by the authors | AGPL-3.0 (ultralytics) |
| CALVIN code / data | mees/calvin | MIT |
| denoiser code (`denoiser_dit.py`, `diffusion_utils/`) | adapted from facebookresearch/DiT (CC-BY-NC-4.0) and OpenAI guided-diffusion (MIT) | DiT's model code is non-commercial: **rewrite the 3-block DiT ourselves, do not copy it**; the diffusion utils are MIT |

## Reference environment (<host>; `scripts/setup_reconvla_ref.sh`, `scripts/setup_calvin.sh`)
- `third_party/ReconVLA` @ `047ccd9`; env `envs/reconvla_ref`: Python 3.10.16, their `recon_requirements.txt` minus
  flash-attn (never imported) and the robot SDKs, torch 2.1.2+cu121 (cuDNN 8.9.2), transformers 4.43.1, tokenizers 0.19.1,
  deepspeed 0.14.5, diffusers 0.30.0, timm 0.6.13, numpy 1.26.4, Pillow 10.4.0, setuptools 75.8.0 (unpinned there; torch
  2.1 needs `pkg_resources`).
- Weights: `models/zzyzyzy/ReconVLA/{checkpoint-5554,pretrain-checkpoint-10388}`, `models/google/siglip-so400m-patch14-384`
  (sha `9fdffc5`), `models/zzyzzzz699/recon_pretrained_vae` (bf16, sha256 `f5b59a26…`; equal to the checkpoints' VAE copy,
  244 / 244 tensors). The checkpoint config points at `./siglip-so400m-patch14-384`: run from a directory with that link.
- `third_party/calvin` @ `fa03f01` (calvin_env `1431a46`, tacto `dd53360`); env `envs/calvin`: Python 3.8, CALVIN's
  install.sh order, numpy 1.23.5 (ReconVLA README), torch 1.13.1+cpu (client only imports it), pybullet 3.2.7, scipy
  1.10.1, hydra-core 1.1.1, omegaconf 2.1.2, pytorch-lightning 1.8.6, gym 0.26.2, opencv-python 5.1.0.95 (all resolved
  versions in `envs/calvin/frozen.txt`); ReconVLA's `evaluation/` copied over `calvin_agent/evaluation/`; run through
  `envs/calvin/bin/sim-python` (driver EGL libraries). Env data: `data/calvin/task_ABC_D/validation/.hydra/merged_config.yaml`
  only (sha256 `75c1c150…`, from X-VLA @ `d622be6`; byte-identical copies in 7 public CALVIN harnesses, and the size
  matches the official validation split listing).
- Network notes (<host>): github.com / raw.githubusercontent.com drop connections intermittently (calvin and the
  PyOpenGL fork were pushed from a local clone); files.pythonhosted.org ~30 KB/s (use the tuna mirror); HF xet transfers
  hang (`HF_HUB_DISABLE_XET=1`); calvin.cs.uni-freiburg.de varied from 10 MB/s to 15 KB/s within an hour.

## Reference smoke (released CALVIN ckpt; `scripts/calvin_reconvla_ref_eval.sh`, `scripts/parity/reconvla_ref_smoke.py`)
Run `runs/reconvla_ref_smoke` (<host>, one A100-80GB, reference server + client unchanged, EGL on the same GPU):
- **Model smoke** (`obs0.npz`: the first observation of chain 0, "take the blue block and rotate it to the right"):
  LLM and SigLIP float32, `lm_head` `[151646, 3584]` (truncated, loads fine: issue #7 not reproduced), eager attention
  (transformers logs the sdpa → manual fallback for `output_attentions=True`). Prompt: 69 text ids + 729 image tokens =
  797 positions; the 15 proprio ids land right before `ĠASS` (35560; ` ASSISTANT:` = [35560, 3846, 2821, 25]). Generated
  36 ids = 35 action ids + `<|im_end|>`; gripper bins decode to ±0.9961. **Latency 1.57 s per call** (generate, fp32,
  steady state), peak 35.5 GB.
- **Closed loop, first 10 chains of `question.json`**: 1/5 … 5/5 = **100 / 90 / 70 / 60 / 50 %, avg. len 3.70** (paper,
  500 chains: 3.95; 10 chains is a smoke, not a measurement: the standard error of the avg. len over 10 chains is
  ≈ 0.4). Failures: `place_in_slider` 3 / 8, `stack_block` 0 / 1, `push_red_block_right` 0 / 1. 1158 server calls in
  2128 s: **1.84 s per call** end to end (model 1.57 s + 5 env steps + HTTP + the client's PNG dumps), 213 s per chain.
  A 500-chain eval is ≈ 30 GPU-hours with this server (their script splits chains over servers / GPUs).
- The reference's printed per-step rates are biased: `evaluate_policy` appends the average length to `results`
  before `print_and_save`, so `count_success` divides by N + 1 (it printed 90.9 / 81.8 / 63.6 / 54.5 / 45.5 for the
  above). The avg. length is unaffected; at N = 500 the bias is 0.2%. Report the rates from the per-chain results.

## Feasibility
- **Inference parity with the released CALVIN checkpoint: done** (see Parity). Everything it needs is in place (weights,
  SigLIP, env D config, both envs); the reference server and client run unchanged on one GPU.
- **CALVIN ABC→D data**: the only official source is `task_ABC_D.zip`, 555.3 GB (D_D 177.4 GB, ABCD_D 704.0 GB), HTTP
  with range support, 10 MB/s single stream at best (≈ 15 h), much slower at times; extracted it needs as much again.
  Over the 300 GB limit: approved by the user (2026-11-18), downloading. Third-party re-packs exist (RLDS `zhouhongyi/calvin_abc` 58 GB, LMDB,
  tarballs), but images are re-encoded / reformatted, so they cannot reproduce the reference preprocessing bit-for-bit.
- **Their CALVIN preprocessing is complete enough to run, with gaps**: extraction, YOLO crops (weights in the repo),
  stack crops and JSON building are released; the unstack crops need manual boxes (or are dropped: frames without a crop
  are skipped, which changes the training set), the helper READMEs disagree on the folder layout, and the crops are not
  bit-reproducible (fp16 detector, JPEG round trips). We cannot rebuild *their* exact training set; we can build ours
  deterministically with their pipeline.
- **LIBERO: no reference target.** No LIBERO checkpoint, no LIBERO number in the paper, no LIBERO preprocessing / gaze
  detector / prompt or action conventions for LIBERO fine-tuning, no LIBERO eval client. Only `pre_train_vla_action.py`
  shows the pretraining JSON format (base64 images, `id` containing "libero"). A LIBERO run would be our own
  experiment (own crops, own eval protocol), comparable to our other models but not a reproduction.
- **Pretraining (100k+ trajectories)**: out of scope: the Bridge / LIBERO pretraining JSONs and crops are not released, and
  the released code would not initialize it as the released run did (it re-initializes ROSS's denoiser).
- Training from the released pretrain checkpoint on CALVIN ABC→D with the released code: runnable in principle (data
  + crops needed); see the compute estimate below.

## Port (`openram/models/reconvla/`, `openram/models/backbone/flux1/`)
- `configuration_reconvla.py`: SigLIP / Qwen2 / denoiser / VAE sub-configs, prompt and tokenizer ids, the image layouts,
  the proprio statistics (float64 tuples, as the reference parses statistics.yaml; not `NormStats`, which are float32),
  greedy decoding settings. Defaults = the released CALVIN checkpoint and its server.
- `processing_reconvla.py`: the reference's prompt string, decode / re-tokenize / positional splice of proprio and
  action ids, float64 binning, the PIL composite and SigLIP preprocessing, `postprocess_actions` -> float64 bin centers
  (0.0 for values not generated). Canonical samples carry the CALVIN float64 `robot_obs` as `observation.state` and the
  gaze crop as camera `gaze` (training only).
- `modeling_reconvla.py`: SigLIP tower (26 layers, SDPA) and Qwen2 decoder trimmed from transformers 4.43.1 (eager at
  inference, SDPA in training, list KV cache, one CPU-built RoPE table), the projector, greedy decoding with the
  repetition penalty over the 151646-id vocabulary, one sample per call; training forward = CE + the reconstruction
  loss (FLUX.1 AE encoder, posterior sample, 3-block DiT reimplemented, guided-diffusion cosine schedule). Inference
  model-space actions = bin indices [B, 5, 7] (float32; -1 = none).
- `convert_reconvla_checkpoint.py`: checkpoint -> policy names (+ SigLIP from Google's fp32 file, VAE encoder from
  ModelScope), `load_released_policy` (meta-device build, float32 on cuda), and the Qwen2 fast tokenizer built from the
  checkpoint's vocab / merges as `Qwen2Converter` does.
- `openram/envs/calvin.py` (CALVIN env worker, Python 3.8), `openram/eval/calvin.py` (chains, per-subtask step
  budget, results), `scripts/eval_calvin.py` (`--protocol reconvla`: 500 chains / 500 steps; `calvin`: 1000 / 360).
- `openram/data/calvin.py` (`CalvinDataset`: the reference's sample set and order from a split + gaze boxes),
  `scripts/calvin_gaze_crops.py` (the boxes), `recipes/reconvla_calvin.py` (the fine-tune: pretrain checkpoint + seeded
  fresh denoiser, 384 per step on any number of GPUs dividing it in passes of 8, AdamW 2e-5, `hf_warmup`, TF32, no
  clipping, 2 epochs, seed 42 + rank: **a deliberate deviation** — the reference's HF Trainer seeds every rank with 42,
  so all its ranks draw identical VAE / denoiser noise; the parity scripts match it with `seed_per_rank=False`). Shared changes for it: `PreTrainedPolicy._fsdp_modules` (module classes the trainer shards as
  FSDP units of their own: here the 28 decoder layers, so a rank gathers one layer at a time; 7.7 B trainable
  parameters do not fit gathered whole next to 2 GPUs' worth of fp32 master + Adam shards) and
  `TrainingArguments.hf_warmup` (transformers' warmup: lr 0 at the first update, ceil(ratio · total) steps),
  and `torch.cuda.empty_cache()` before a checkpoint save (`trainer/checkpoint.py`): after 6 recipe steps on 4 GPUs
  the caching allocator held ≈ 80 GB per GPU and DCP's first `gather_object` failed with "NCCL Error 1: unhandled
  cuda error" (NCCL allocates its point-to-point buffers outside the allocator); with it the same run saves (92 GB
  training state in 76 s, 16 GB export in 35 s); `TrainingArguments.seed_per_rank` (default True = as before).
- Two environment-dependent behaviours are reproduced in code, so the port runs in the standard `openram` env
  (torch 2.7.1, cuDNN 9.7, Pillow 13): every PIL resize is two single-axis resizes, horizontal first (Pillow 10.4's
  order); SigLIP's patch conv runs with cuDNN TF32 off (cuDNN 8.9 runs it in exact fp32). Everything else matched the
  reference's torch 2.1.2 / cuDNN 8.9 bit for bit as is (fp32 cuBLAS GEMMs, SDPA, softmax, RoPE).

## Parity (`scripts/parity/`)
Reference = the authors' server (`reconvla_ref_server.py`: their `LLMRobotServer` + the body of their `predict`,
recording every call) driven by their unchanged CALVIN client, released CALVIN checkpoint, one A100, EGL rendering on
the same GPU; ours = `openram` env.
1. **Network level and open loop** (`reconvla.py`, the recorded calls of the first reference chains): prompt ids,
   pixel values and the float64 actions returned **bit-identical on 200 / 200 calls**; on the 20 calls with
   intermediates, also the SigLIP features, the projector output, the embedded prompt (fed ours or the reference's
   upstream tensors), the logits of every decoding step (151646 columns, along the reference's tokens) and the
   generated ids: **20 / 20 each**. Before the two fixes above: pixels 0 / 60 (Pillow pass order: 14% of the static
   camera's pixels, up to 24 levels) and SigLIP 0 / 20 (TF32 patch conv, 4e-4 at the embeddings); everything
   downstream of them (projector, prompt, all logits) was already bit-identical given the reference's inputs.
2. **Closed loop** (`reconvla_closed_loop.{sh,py}`, chains 0-19 of question.json, their protocol, both sides on GPU 3
   with EGL rendering there, run concurrently): **all 2172 policy calls identical** (static and gripper renders,
   float64 `robot_obs`, instruction, and the 35 float64 actions returned), hence identical outcomes: 1/5 … 5/5 =
   100 / 95 / 75 / 70 / 60 %, avg. len 4.00 on both (the reference client prints 100 / 95.2 / 76.2 / 71.4 / 57.1:
   its N + 1 quirk).
   CALVIN's `env.reset(robot_obs, scene_obs)` does not restore the whole simulator: a chain's trajectory depends on
   the chains run before it in the same env (chain 10 alone in a fresh env: 5 / 5 in [82, 87, 38, 78, 88] steps; after
   chains 0-9: 5 / 5 in [97, 86, 33, 75, 89]). So an eval equals the reference only with the same chain-to-env split:
   their shipped client runs all chains in one env (`--num_chunks 1`), and so do our evals (`--num-workers 1`).
   **The official protocol is this sequential one.** For faster evals after parity, `evaluate(fresh_env=True)`
   (`scripts/eval_calvin.py --fresh-env --num-workers N`) runs every chain in a new worker process, i.e. a freshly
   created env, as if it ran first: deterministic and independent of the number of workers (tested with a fake env
   whose reset leaks state), but not bit-for-bit comparable to the sequential run (a chain's outcome there depends on
   the chains before it). Creating the env costs ≈ 5 s per chain (worker start + `make`), against ≈ 160-200 s per
   chain. Checked on the real env (`runs/reconvla_eval_fresh_check`, their protocol, chains 0-11, 4 workers on one
   GPU): chain 0 equals the sequential run's (both start from a fresh env), chain 10 = [82, 87, 38, 78, 88] steps as
   in the earlier one-worker fresh run, the others differ from the sequential run as expected (avg. len 3.75 vs 3.92
   on these 12). Throughput: 203 s per chain with 4 workers on one model GPU, no faster than one sequential env: the
   policy (one fp32 call at a time) is the bottleneck, so fresh-env evals only pay off with several model GPUs. The
   sequential standard eval was therefore left running.
3. **Re-check with the final code** (after the review cleanups, which do not touch inference): open loop on the first
   400 recorded calls: prompt ids, pixels, actions 400 / 400; every intermediate stage and the generated ids 20 / 20.

Training side (reference = its train_vla.py / HF Trainer / DeepSpeed code, released pretrain checkpoint):
4. **Data** (`reconvla_ref_data.sh` + `reconvla_ref_items.py` + `reconvla_data.py`, `runs/reconvla_data_parity`): their
   unchanged `calvin_extract_task` → `crop.py` (YOLO) + `stack_process.py` → `calvin_json.py` → `LazySupervisedDataset`
   on one training window per task (34 windows: 3 4 5 9 23 24 31 49 59 62 63 76 86 87 90 93 96 115 116 131 157 161 265
   338 341 396 428 449 478 621 714 863 1106 1896; the unstack window has no crops and is dropped on both sides) = 1955
   items, vs `CalvinDataset` + `ReconVLAProcessor(mode="train")`. Same (window, frame) set and order; given their gaze
   crop (their cv2 JPEG): **input_ids, labels, pixel_values and the target composite bit-identical on 1955 / 1955**.
   Our deterministic boxes (`scripts/calvin_gaze_crops.py`, float32 YOLO): 1934 / 1955 boxes identical to theirs (fp16,
   cudnn.benchmark), 20 more differ by one pixel on one edge, one picks another object (window 478, frame 253071:
   theirs a 4 × 22 sliver at the image border, ours the pink block; a near tie of the top score); mean IoU 0.9991.
   Their crops are stored as cv2 JPEG (`cv2.imwrite(".jpg")`, quality 95) before the composite's own JPEG;
   `CalvinDataset` does the same (Pillow's encoder at quality 95 writes byte-identical files: 196 / 196 sampled crops,
   Pillow 13 / libjpeg-turbo 3.2 vs their OpenCV 4.11). With our boxes (the whole-split file) the target composite is
   then **bit-identical on 1934 / 1955 items = every item whose box is identical**; mean |diff| over all 4.8e-4 (raw
   crops, before: 0 / 1955, 0.025).
   Whole training split (`data/calvin/reconvla_gaze_boxes_training.json`, 6.4 h on a shared GPU): boxes for 17,344 of
   17,870 windows (the 526 unstack windows dropped) → `CalvinDataset` = 1,043,969 samples per epoch, 2719 steps of 384
   (theirs ≈ 1.066 M, 2777 steps: their release has hand-made unstack crops, ≈ 22 k frames).
5. **Training loss / gradients at step 1** (`reconvla_train.{sh,py}`, `runs/reconvla_data_parity/step1`): the
   reference's model built as `train()` builds it (pretrain checkpoint, fresh denoiser, all bf16 as DeepSpeed casts it,
   float inputs cast to bf16 as the Trainer does, gradient checkpointing, TF32 as `--tf32 True`) vs our policy loaded
   from the same checkpoint + the reference's denoiser init, on the first 8 items of the reference's own data pipeline
   (collated by its collator, so right-padded), same CUDA seed (VAE posterior draw, 4 × t and ε). Our denoiser's seeded
   init alone also equals theirs (`init`: 43 / 43 tensors). In the `reconvla_parity` env (the reference's torch 2.1.2
   stack on Python 3.11, `setup_reconvla_parity.sh`): **loss / lm / vm = 4.0765976906 / 3.0748422146 / 1.0017554760 on
   both, all 385 gradient tensors bit-equal**. In the `openram` env (torch 2.7.1): lm 3.0767257 (+6e-4 relative),
   vm equal (the fresh DiT's zero-initialized output layer makes vm = mean ε² at step 1, independent of the LLM),
   41 / 385 gradients bit-equal, relative L2 median 6.5e-2, max 0.22. That is kernel noise: the same reference stack
   with only the attention kernel switched to SDPA's math backend moves lm by 7e-3 relative and the gradients by
   median 0.24 (max 6.2) relative L2 — the step-1 gradients of these 8 samples are that sensitive in bf16.
6. **Optimizer semantics** (`reconvla_train_ds.py`, HF Trainer + DeepSpeed 0.14.5 ZeRO-3 with `zero3.json` on a small
   bf16 model, 2 ranks × 2 micro-batches, 6 steps): the reference's step is bit-identical to this emulation: per
   micro-batch each rank's bf16 gradient is divided by the world size and summed over ranks in bf16 (reduce-scatter),
   the reduced micro-batch gradients are accumulated in **bf16** (ZeRO-3 with bf16 has no fp32 accumulation buffer:
   `grad_accum_dtype` = bf16), then float32-master torch AdamW, no clipping (`gradient_clipping` 0), transformers'
   cosine schedule: **lr 0 for the first update**, linear warmup over ceil(3% · total) steps. Our trainer accumulates
   each rank's micro-batches in bf16 and reduces once: same sum, other rounding (masters 4e-5 – 8e-5 relative L2 apart
   after 5 steps at lr 1e-3, bit-equal without accumulation). The schedule is matched with `hf_warmup=True`.
7. **Multi-GPU, 10 steps** (`reconvla_train_multi.{py,sh}`, <host>: reference env, checkpoints and parity data copied
   from <host> by `scripts/copy_reconvla_parity.sh`, plus conda-forge's CUDA 12.1 nvcc for DeepSpeed's import check): the reference's own `train_vla.train()` (HF
   Trainer + ZeRO-3, finetune.sh's arguments with 2 samples per GPU, no accumulation, `--max_steps 10`) vs our trainer
   (`recipes/reconvla_calvin.py`), real 28-layer pretrain checkpoint, one denoiser init for every run (the reference's
   own is not reproducible from run to run: two runs ended 0.24 apart), the reference's data order (recorded, replayed
   through our sampler: same samples on every rank at every step, checked), every rank seeded 42 on both sides (HF's
   `set_seed`; here `seed_per_rank=False`, the recipe itself uses 42 + rank), their JPEG crops as gaze images. Each side run twice:

   | 2 GPUs | step-1 lm, rank 0 / 1 | step-10 loss, rank 0 | grad norm step 1 / 10 | final fp32 masters, rel. L2 |
   |---|---|---|---|---|
   | ref a vs ours a | 0.471438 / 3.234471 vs 0.478480 / 3.235987 | 2.94094 vs 2.93774 | 48.13 / 31.74 vs 48.23 / 31.50 | 3.1e-4 |
   | ref a vs ref b | bit-equal | 2.94094 vs 2.93458 | 48.13 / 31.74 vs 48.13 / 31.77 | 1.3e-4 |
   | ours a vs ours b | bit-equal | 2.93774 vs 2.93509 | 48.23 / 31.50 vs 48.23 / 31.63 | 1.2e-4 |
   | **4 GPUs** | step-1 lm, rank 0 / 1 | step-10 loss, rank 0 | grad norm step 1 / 10 | |
   | ref a vs ours a | 0.235440 / 1.188066 vs 0.239013 / 1.180762 | 3.58015 vs 3.57286 | 35.85 / 19.02 vs 35.89 / 18.61 | 3.2e-4 |
   | ref a vs ref b | bit-equal | 3.58015 vs 3.58602 | 35.85 / 19.02 vs 35.85 / 18.77 | 1.2e-4 |
   | ours a vs ours b | bit-equal | 3.57286 vs 3.57833 | 35.89 / 18.61 vs 35.89 / 18.52 | 1.2e-4 |

   Same samples on every rank (2 and 4) at every step in every pair; vm bit-equal at step 1 on every rank and run. Ours vs ref starts apart at step 1 (the torch 2.7 vs 2.1
   kernels of item 5: on 2 samples lm differs by 7e-3 absolute on rank 0) and ends 2.5× the run-to-run gap of either
   side (each side is non-deterministic from step 2 on); the step-10 losses of the two sides differ less than ref a
   and ref b do. A 2-layer cut of the checkpoint gave the same picture (masters 6.0e-5 apart, ours vs ours 1.4e-5).
8. **Full run** (`runs/reconvla_calvin_r1`, queued 2026-11-20 by `scripts/reconvla_queue.sh`): the released pretrain
   checkpoint fine-tuned on CALVIN ABC→D by `recipes/reconvla_calvin.py` on 6 GPUs of one server (as the released run;
   384 per step, 2 epochs = 5438 steps, seeds 42 + rank), started by the queue once (1) `scripts/parity/
   reconvla_gate1.sh` passes: the reference and ours with `seed_per_rank=False` rerun for 10 steps on 2 GPUs; step-1
   loss / lm / vm bit-equal on every rank to the recorded `ref28l2g_a` / `ours28l2g_a` (item 7), same samples, final
   masters ours vs ref < 5e-4. **Passed on <host>, 2026-11-20**: step 1 bit-equal on both ranks for ours (lm
   0.47847965 / 3.2359865) and for the reference (0.47143835 / 3.2344713), same samples, masters 3.1e-4 apart (as
   before); the parity weight snapshots were then deleted; (2) a server with the data (<host>, <host>, <host>) has
   6 GPUs free for 4 minutes.
   Then their protocol (500 chains), target the released checkpoint's 3.86 (paper 3.95).

## Compute estimate
Measured with `scripts/parity/reconvla_ref_train_smoke.py` (`runs/reconvla_ref_train_smoke`; their model and data
pipeline from the released pretrain checkpoint, one A100-80GB, bf16, gradient checkpointing, no DeepSpeed / optimizer):
forward + backward of one micro-batch of 8 CALVIN samples (105 text ids + 729 image tokens each) = **2.65 s** (≈ 3.0
samples / s / GPU, ≈ 47% MFU at ≈ 4.9e13 FLOP / sample), peak 45.6 GB. 7.696 B trainable parameters (denoiser 64.6 M).
Also: their data pipeline gives the same 69 prompt ids as the server (identical proprio splice) + 35 action ids +
`<|im_end|>` as the 36 labels; the fresh denoiser gives vm_loss ≈ 1.00; the bf16 model runs the denoiser under
`autocast(float32)` without dtype errors (torch 2.1 accepts it and computes in fp32).
- **CALVIN ABC→D fine-tune** (2 × 1.066 M samples): ≈ 25 h of pure fwd + bwd on 8 A100s; with ZeRO-3 / FSDP
  communication and the optimizer, **≈ 30–40 h on 8×A100 (≈ 60–80 h on 4)**. Authors: 25–30 h on 8×H100. Plus the data:
  download (≈ 15 h at the best observed rate), crops (YOLO over ≈ 1.1 M frames: hours on 1–2 GPUs) and JSON / images
  (≈ 1.1 M composite pairs).
- **Our trainer, measured** (`recipes/reconvla_calvin.py` as is: 96 samples per GPU per step in 12 passes of 8,
  bf16, gradient checkpointing, 8 dataloader workers per GPU; <host>, 4 A100s, steps 2-6 of `runs/reconvla_time4`):
  **13.3 samples / s (3.3 per GPU), 28.9 s per 384-sample step, peak 61.6 GB allocated per GPU**, dataloader wait
  ≈ 0. Full run = 2 × 1,043,969 samples = 5438 steps: **≈ 44 h on 4 GPUs; ≈ 22 h on 8** (6 passes per GPU per
  step, same per-pass work and all-gathers per rank, so linear: ≈ 14.5 s per step; peak ≈ 46 GB, the fp32 shards
  halved). One training-state save = 92 GB (fp32 masters + Adam), every 500 steps.
  **Planned run: 6 GPUs on one node, as the released one** (64 per GPU in 8 passes of 8 = 384 per step): ≈ 20
  samples / s → ≈ 19.3 s per step, 5438 steps ≈ **29 h**; peak ≈ 51 GB per GPU (fp32 shards 20.5 GB); extrapolated
  from the 4-GPU run, to be checked on the first steps. (Theirs: 5554 steps, their split has ≈ 22 k more frames.)
- **Data order**: ours = the recipe's seeded per-epoch `randperm` (each sample once per epoch, uniform), theirs =
  LLaVA's length-grouped sampler (`randperm` from the Trainer-seeded global CPU RNG, megabatches of world · GA · 8 =
  384 at 6 GPUs sorted by the conversation's word count and dealt to ranks to balance lengths). CALVIN prompts differ
  by a few words, so theirs is a shuffle too: same distribution, not the same order. Reproducing the order itself
  would need their exact sample list (it includes the unstack frames they cropped by hand, which we drop), their RNG
  stream at sampler time (after everything the Trainer draws before it) and a port of the sampler; the parity runs
  replayed the recorded order instead.
- **Training data read by the run**: 654,517 distinct CALVIN frames (the windows' frames; actions come from the same
  frames), stored as 197 GB of npz on <host>, of which the run reads 4 arrays (`rgb_static`, `rgb_gripper`,
  `robot_obs`, `rel_actions`: 141 KB per frame, ≈ 92.6 GB), plus the boxes (32 MB) and the annotations (29 MB); no
  processed images (the crop JPEG and composites are made on the fly). Copying to another server over the public IP
  (16-25 MB/s seen): ≈ 1-1.6 h for npz files cut to those 4 arrays (bit-identical arrays), 2.2-3.4 h as stored.
  `scripts/calvin_cut_npz.py` writes that cut split (`data/calvin/task_ABC_D_reconvla/`: training/ + annotations +
  boxes; every file read back and compared array by array; `CalvinDataset` samples equal to the full split's on 300
  random items), the recipe's default; `scripts/copy_reconvla_data.sh` copies it with the checkpoint, SigLIP and the
  VAE to another server and checks the copy (file count, bytes, sha256 of 2000 split files, annotations, boxes and
  every model file): <host> and <host> over the private link (2026-11-20). The copy to <host> was stopped at 16 of
  93 GB: the public link had fallen to 0.2-0.5 MB/s.
- **Training-parity runs** (steps 4–7 of the plan): minutes to a few hours on 1–2 GPUs.
- **Evaluation** (ours = the reference, per bit; one env, one chain after another, as their client with
  `--num_chunks 1`): ≈ 194 s per chain on one A100 → their protocol (500 chains) ≈ 27 h; standard CALVIN (1000 chains,
  360 steps) ≈ 50 h. Splitting the chains over envs would be faster but changes every chain after the first of a
  split (item 2 of Parity).
- **LIBERO (own experiment, no reference)**: ≈ 0.28 M frames per epoch for the 4 suites → 2 epochs ≈ 6–8 h on 8×A100,
  plus a gaze detector for LIBERO (none released) and our own eval client.

## Decisions (user, 2026-11-18)
1. CALVIN `task_ABC_D.zip` (555 GB): approved; downloading to `~/openram/data/calvin/` (`scripts/download_calvin.sh`:
   16 resumable byte ranges, ~80 MB/s; no published checksum: exact size + every member's CRC32 at extraction).
2. Target: CALVIN ABC→D. LIBERO ReconVLA later, as our own experiment.
3. Evaluate both protocols: theirs (500 chains / 500 env steps) and standard CALVIN (1000 / 360).
4. Inference: float32 + eager attention for per-bit parity; a bf16 fast path later.
5. VAE: FLUX.1-dev's AE accepted for research use (see Licenses).
6. Unstack frames without a crop are dropped, as their pipeline does.

## Decisions (user, 2026-11-20: "a complete, faithful reproduction comes first")
1. Evals sequential, one env, chains in order (= their client's default).
2. Gaze crops through their JPEG step (quality 95) — done, see Parity item 4.
3. Seeds: 42 + rank (`seed_per_rank=True`, the default), a deliberate deviation from the reference's 42 on every rank
   (user, revised the same day); the parity scripts keep the reference's behaviour (`seed_per_rank=False`).
4. The 555 GB zip on <host>: deleted after the verified extraction (`scripts/download_calvin.sh` downloads it anew if
   needed, and now deletes it itself after extracting). The parity snapshots (<host>, `runs/reconvla_data_parity/ref/*2?g_?`): kept for now.
