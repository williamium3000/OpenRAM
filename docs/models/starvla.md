# StarVLA spec (supersede target)

Source: `starVLA/starVLA` @ `fcb0075` (2026-11-26, default branch `starVLA_dev`; the README calls the `starVLA` branch
"stable"). Released checkpoints: HF org `StarVLA` (45 repos, 10 collections) plus a few third-party repos (below).
Paths: `model/...` = `starVLA/model/...`, `training/...` = `starVLA/training/...`, `examples/...` in their repo.

Goal (user, 2026-11-27): `openram/models/starvla/` **fully supersedes** the StarVLA repo. Every StarVLA framework is
a preset of our config; backbone, feature reading and action head are independent config axes and combine freely; every
released checkpoint loads through a converter. A framework counts as supported only after the usual parity chain:
eval per-bit (released ckpt, closed loop) → training per-bit → full training reproduces the reported number. The full
training (P) is run once, for Qwen3-VL-OFT; every other framework of Tiers 1 and 2 stops at E + T (T alone without a
released checkpoint; decided 2026-11-30: the trainer is shared, so P would mostly re-test it at many GPU-days each).

## License (read first)
- StarVLA code: MIT plus a nonstandard clause ("keep at least the two latest upstream StarVLA commits as separate",
  rebase commit-message rule; the LICENSE file itself is plain MIT, "Copyright (c) StarVLA Team"). Project rule P9:
  **no StarVLA code is copied into `openram/`**; we re-implement from this spec. One exception, marked and attributed
  in the release's THIRD_PARTY_NOTICES.md: the 3-line `safe_hash` in `openram/data/libero_ipec.py` (MIT). Their code
  runs only in the isolated reference env (`envs/starvla_ref`) to produce fixtures.
- Vendored inside StarVLA: real-stanford Diffusion Policy (MIT), OpenPI PaliGemma port (Apache), LeRobot ACT (Apache).
  We take those from their original upstreams, not from StarVLA.
- Base weights: Qwen2.5-VL / Qwen3-VL (Qwen license per model), Cosmos-Predict2 (NVIDIA open model license),
  Wan2.2 (Apache). Weights stay on the servers.

## How StarVLA composes modules (what we replace)
- YAML `framework.name` → `FRAMEWORK_REGISTRY` (`model/tools.py`, `build_framework` in
  `model/framework/base_framework.py:85`): **one class per backbone × head combination** (20 in `VLM4A/`, 6 in `WM4A/`,
  2 in `VM4A/`). A combination without a class cannot be configured.
- The backbone class is picked by a **substring of `framework.qwenvl.base_vlm`** (`model/modules/vlm/__init__.py:1-45`;
  order Qwen2.5-VL|nora → Qwen3-VL → Qwen3.5 → gemma-4 → molmo2 → minicpm-v → florence → cosmos-reason2 → vila).
- Config merge order: YAML → CLI dotlist → `apply_config_compat` (`framework/share_tools.py:418-524`) → per-framework
  dataclass defaults (`merge_framework_config`, `share_tools.py:186-258`). A checkpoint's `config.yaml` keeps only the
  keys read during training, so **a key absent from an old checkpoint silently takes today's default**.
- Load: `baseframework.from_pretrained` (`base_framework.py:254-321`) builds the framework from `config.yaml`, then
  `load_state_dict(strict=True)` (PI0/PI05: own `strict=False` loader that drops shape mismatches with a log line).

## Our design (`openram/models/starvla/`)
```
configuration_starvla.py   StarVLAConfig(backbone, reader, head, extras): explicit fields, no path-substring dispatch
modeling_starvla.py        StarVLAPolicy: backbone + reader + head; train and infer share one code path
modeling_starvla_heads.py  one class per head (oft, gr00t, layerwise_fm, fast, discrete_diffusion, adapter, cogact, ...)
processing_starvla.py      images, prompt / chat template, state-as-text, normalization (min_max | q99, explicit)
convert_starvla_checkpoint.py   their run dir (config.yaml + dataset_statistics.json + steps_N_pytorch_model.pt)
                                → our config + safetensors + processor; one preset per StarVLA framework name
```
Axes (from the inventory; per-head details are specified when each tier is implemented):
- **backbone**: VLM (Qwen2.5-VL-3B/7B, Qwen3-VL-4B / 30B-A3B, Qwen3.5-*, Cosmos-Reason2, Gemma4, MiniCPM-V, VILA,
  Florence-2), video DiT (Wan2.2-TI2V-5B, Cosmos-Predict2-2B; WM4A) or none (ResNet; VM4A). Per-backbone settings that
  StarVLA hard-codes become fields: padding side, attention impl (Qwen3-VL forced to SDPA, `QWen3.py:53`), system
  prompt (Qwen2.5 adds the default one), image path, autocast dtype of `generate()`.
- **reader**: last layer; one given layer; all layers one per head block (layerwise); all layers + per-layer projector
  (PI_v3); layer range through a QFormer (M1); hidden states at query-token positions (OFT, LangForce); LM logits
  (FAST); plus `pass_padding_mask` (QwenDual, QwenDiscreteDiffusion, ABot pass none).
- **head**: GR00T DiT (flow, Beta(1.5,1), s=0.999, batch tiled R times, Euler 4); layerwise FM DiT (canonical vs
  legacy interleave); MLP-ResNet + L1 (OFT); FAST tokens (CE); discrete diffusion (masked CE, 256 bins); VLA-Adapter
  bridge attention; CogACT DDPM + CFG; with sub-configs for objective, time sampler, repeat count R, solver, chunk length
  and state input.
- **extras**: DINOv2 tokens (QwenDual, M1), state-as-text (`share_tools.py:534-559`), query / placeholder tokens,
  FAST tokenizer + `-Action` vocabulary.
- **Not decomposable, implemented whole**: PI0 / PI05 (the expert shares every attention layer with PaliGemma; our
  `models/pi05/` already covers this geometry), LangForce (two backbone passes + an LM-logit loss), QwenAdapter
  (queries written into input embeddings, head width = backbone width), InternVLA-M1 (CFG couples head and reader).
- StarVLA quirks needed for parity (bugs included) are **explicit config switches**, off in our defaults, on in the
  presets of checkpoints that were trained with them.

## Acceptance table (the "fully superseded" checklist)
Status columns: E = eval per-bit, T = training per-bit, P = performance reproduced. "–" = no released checkpoint
(T + reported/original-paper number only). Tiers 1-2: P only for Qwen3-VL-OFT, E + T for the rest.

### Tier 1 – core (Qwen VLM × the four heads)
| StarVLA framework | Our preset | Released checkpoint (LIBERO 4-in-1 unless noted) | Reported | E | T | P |
|---|---|---|---|---|---|---|
| QwenOFT | Qwen3-VL-4B · query-pos reader · oft | `StarVLA/Qwen3-VL-OFT-LIBERO-4in1` (50k) | 96.6 (card .980) | ✓ (98.05 both sides) | ✓ (1 GPU 4 steps; data; 4-GPU gate) | ✓ (97.75 at 50k; above) |
| QwenOFT | Qwen2.5-VL-3B · query-pos · oft | `StarVLA/Qwen2.5-VL-OFT-LIBERO-4in1` (30k) | 96.1 | ✓ (757 calls, 40/40 eps) | ✓ | – |
| QwenGR00T | Qwen2.5-VL-3B · last layer · gr00t | `StarVLA/Qwen2.5-VL-GR00T-LIBERO-4in1` (30k) | 95.4 | ✓ (732 calls, 40/40 eps) | ✓ | – |
| QwenGR00T | Qwen3-VL-4B · last layer · gr00t | – (README row only) | 96.5 | – | ✓ (synthetic run config) | |
| QwenPI | Qwen3-VL-4B · layerwise · layerwise_fm (legacy interleave) | `StarVLA/Qwen3-VL-PI-LIBERO-4in1` (100k) | 95.7 (card .975) | ✓ (754 calls, 40/40 eps) | ✓ | – |
| QwenPI | Qwen2.5-VL-3B · layerwise · layerwise_fm | – | 95.4 | – | ✓ (synthetic; `STARVLA_REF f18fbc2`) | |
| QwenFast | Qwen2.5-VL-3B-Action · logits · fast | `StarVLA/Qwen2.5-VL-FAST-LIBERO-4in1` (30k) | 95.2 (#457: 90.5 by a user) | ✓ (909 calls, 40/40 eps) | ✓ | – |
| QwenFast | Qwen3-VL-4B-Action · logits · fast | – | 95.4 | – | ✓ (synthetic; base built by the reference script) | |
| QwenGR00T (CALVIN D→D) | Qwen2.5-VL-3B-Action · gr00t | `Simplicissimus-S/StarVLA-QwenGR00T_Qwen2.5-VL-3B-Instruct-Action_calvin_D_D` | avg len 3.786 | | | |
| QwenOFT (RoboTwin 2.0) | Qwen3-VL-4B · oft | `StarVLA/Qwen3-VL-OFT-RoboTwin2-All` (140k) | 88.18 / 88.32 | needs RoboTwin env | | |

Tier-1 variants verified 2026-12-18 (`runs/starvla_{q25oft,q25gr00t,q25fast,q3pi}_{cl,train}`, <host>; `STARVLA_REF
2318d9d`, the commit of these checkpoints): closed loop with `scripts/parity/starvla_closed_loop.py` (1 trial per task,
the four suites, every call's images / prompt / normalized chunk bit-equal, every episode the same outcome; successes
40, 39, 33, 40 of 40, both sides); training with `scripts/parity/starvla_train.sh` (4 steps on the L4-cut base, loss /
grad norm / every gradient and float32 master bit-equal). QwenGR00T's earlier `result.log` FAIL was stale (a first
attempt's leftover; its rerun had re-recorded both sides and the final compare never wrote): the recorded calls match.

### Tier 2 – WM4A (video-DiT features) and VM4A (no VLM)
| StarVLA framework | Our preset | Released checkpoint | Reported | E | T | P |
|---|---|---|---|---|---|---|
| CosmoPredict2GR00T | Cosmos-Predict2-2B · block hook · gr00t | `StarVLA/WM4A-CosmoPredict-GR00T-LIBERO-4in1` (50k) | 94.7 (3 suites; libero_10 incomplete) | ✓ (91.6 both sides, 4 suites x 50) | ✓ | |
| WanOFT | Wan2.2-TI2V-5B · block hook · oft | `StarVLA/WM4A-Wan2d2-OFT-LIBERO-4in1` (60k) | 91.6 | ✓ (93.25 both sides) | ✓ (1 GPU 4 steps, DiT cut to 4 blocks) | |
| CosmoPredict2OFT / PI | Cosmos · oft / layerwise_fm | – (tech report 95.8 / 95.5 @30k) | 95.8 / 95.5 | – | ✓ / ✓ (synthetic; x2 runs) | |
| WanGR00T / WanPI | Wan · gr00t / layerwise_fm | – (`StarVLA/Wan2.2-5B-PI-SIMPLE` is from starVLA-WBC) | – | – | ✓ / ✓ (synthetic) | |
| ACT (VM4A) | none · ACT (LeRobot ≤0.3 API, chunk 50) | – | original ACT paper | – | | |
| DiffusionPolicy (VM4A) | none · DP UNet (real-stanford, trimmed) | – | original DP paper | – | | |

CosmoPredict2GR00T (ported 2026-12-19; `CosmosWMConfig`): diffusers `CosmosTransformer3DModel` (28 blocks, dim 2048;
our `backbone/cosmos_predict2` DiT grew a `diffusers: bool` arithmetic flag and `forward_diffusers` — our cosmos_policy
path is the official arithmetic, not diffusers') + `AutoencoderKLWan` (the Wan2.1 VAE encoder in
`backbone/cosmos_predict2/tokenizer.py`, now with the posterior `sample`) + a transformers `T5EncoderModel`
(`backbone/cosmos_predict2/text_encoder.py`), all bf16; features = the last DiT block's output at timestep 0 with
`condition_mask` 1 on the real latent frames and a zero `padding_mask`, frames PIL-lanczos-resized to 320 x 576
(diffusers' `VideoProcessor` on the client's 224 cv2 views), VAE latents posterior-sampled and normalized `(z - mean) /
std`; tokens `[B, T*H*W/4, 2048]` cross-attended by the GR00T flow head (as QwenGR00T's: chunk 16, R=8, dropout 0.2,
Euler 4, state None). The checkpoint's training commit (wandb: 94b25d0) is not public, but it is the `[fixed] fixed
WM4A n_images` state: that fix (64c232e, authored 13 minutes before the training started) names this run id in its
scripts, and 64c232e..36f7c19 has no semantic diff in the model files — the parity reference is 36f7c19. One arithmetic
trap: diffusers' `Attention` defaults `eps=1e-5` and the Cosmos blocks pass no eps, so the q/k RMSNorms are 1e-5 while
the time-embedding RMSNorm (`CosmosEmbedding`) is 1e-6; with 1e-6 everywhere, every block diverged (max |d| growing
from 1.6e-2 to ~4.5) while v stayed identical — the probe that found it bisected q/k vs v. E open loop
(`scripts/parity/starvla_cosmos.py`, one A100): PARITY_PASS, 39/39 intermediates (T5 ids / mask / output, VAE input /
posterior, DiT latents / patch / temb / adaLN-LoRA / all 28 blocks + strides, head, normalized + canonical actions)
bit-identical on 4 observations. T (`scripts/parity/starvla_cosmos_train.{py,sh}`, cut 4-block DiT, real T5 / VAE /
data / recipe, 4 steps): TRAIN_PARITY_PASS — loss, grad norm, all 328 gradients and 331 float32 masters bit-equal (the
reference's unused `state_encoder` excluded, as the VLM sweeps'). Closed loop (`runs/cosmos_gr00t_cl`, 4 suites x 50
trials): CLOSED_LOOP_PASS — all 42,821 serve calls (images, prompt, float32 chunk) bit-identical and all 2,000 episodes
the same outcome on both sides; successes 480 / 495 / 467 / 390 of 500 (spatial / object / goal / 10), 91.6 overall —
the release reports 94.7 over the first three suites (ours there: 96.1), noting libero_10 incomplete.

No-checkpoint combinations, T-only sweep (2026-12-19, `runs/starvla_t_sweep` + `runs/starvla_wm_sweep` on `<host>`):
every backbone x head class the reference ships but never released weights for — Qwen3-GR00T, Qwen2.5-PI, Qwen3-FAST,
WanGR00T, WanPI, CosmoPredict2OFT, CosmoPredict2PI — TRAIN_PARITY_PASS (4 steps, loss / grad norm / every gradient and
float32 master bit-equal; `scripts/parity/starvla_train.sh` for the VLM ones, `scripts/parity/starvla_wm_train.{py,sh}`
— the Cosmos T harness generalized over `STARVLA_RUN` / `STARVLA_BASE` / `STARVLA_REF` — for the WM ones). Each run's
config is a released run's `config.yaml` + `dataset_statistics.json` with `framework.name` (and for the WM ones
`world_model.base_wm`, for PI the Q3-PI `action_model` section) swapped in. Found and fixed on the way:
QwenPI hardcodes `repeated_diffusion_steps = 2` in its forward ("NO repeat for big action FM"), overriding the config
(`config_from_run` now does too); Qwen3's HF `hidden_states[-1]` is **before** the final norm (Qwen2.5's is after),
so our QwenFast loss now norms it before the lm_head; Qwen3-FAST needs a `Qwen3-VL-4B-Instruct-Action` base, built with
the reference's own `add_special_tokens_to_qwen.py` (2048 avg-initialized `<robot_action_i>` rows, 151936 -> 153984);
the Cosmos DiT's SDPA backward accumulates with atomics (a flaky single-gradient diff per run, location random —
the full-28-block GR00T run just got lucky), so the WM harness runs the cosmos combinations under SDPA's math backend
on both sides, as `cosmos_policy_train.py`; both cosmos combinations then passed twice with fresh reference draws.

### Tier 3 – long tail
| StarVLA framework | Note | Released checkpoint |
|---|---|---|
| QwenPI_v3 | QwenPI + per-layer projector to 1024, state as text, R = `trainer.repeated_diffusion_steps` (16) | Bridge / RoboDojo / VLAct (`StarVLA/VLAct_Qwen3PI_*`) |
| QwenDual | QwenGR00T + DINOv2, configurable layer, no pad mask, resize 224 in forward | BEHAVIOR (`StarVLA/11xx_BEHAVIOR_*`) |
| QwenDiscreteDiffusion | QwenPI encoder + masked-token head | – |
| QwenAdapter | VLA-Adapter head; vision-span argmin bug and RoPE mismatch must be copied | – |
| InternVLA-M1 | DINOv2 + QFormer + CogACT DDPM, DDIM 5, CFG 1.5 | – |
| LangForce | two passes, 0.7·post + 0.3·prior − 0.1·LLR | `LiamLian0727/LangForce_LIBERO` |
| PI0 / PI05 | vendored PaliGemma, t=1 noise, Euler 10; shipped PI05 LIBERO config feeds no state | `StarVLA/pi-fast`, `tenstep_pi_model_starvla` |
| CosmosGR00T, Gemma4GR00T, MiniCPMGR00T, Gemma4PI, MiniCPMPI | code ≡ QwenGR00T / QwenPI with another backbone: presets only | – |
| Qwen3-VL-30B-A3B OFT | MoE backbone | `StarVLA/Qwen3-VL-30B-A3B-OFT-LIBERO` |
| ABot_M0 | crashes at construction (VGGT import commented out, no config) | – (T only after it can run) |
| EgoVLA | action-decoder weights never loaded from its ckpt; multi-image bug | – |
| MiniCPMRobotManip | head lives in remote code outside the repo | – (out of scope unless the code is published) |

## Released LIBERO recipes (from each checkpoint's `config.yaml`; the shipped launcher does not reproduce them)
| Checkpoint | Framework | Base | Batch / device | Steps (cfg / saved) | LR base / VLM / head | Attn |
|---|---|---|---|---|---|---|
| Qwen2.5-VL-OFT / GR00T | QwenOFT / QwenGR00T | Qwen2.5-VL-3B-Instruct | 16 | 80k / 30k | 3e-5 / 1e-5 / 1e-4 | FA2 |
| Qwen2.5-VL-FAST | QwenFast | Qwen2.5-VL-3B-Instruct-Action | 16 | 80k / 30k | 3e-5 / 1e-5 / 1e-4 | FA2 |
| Qwen3-VL-OFT | QwenOFT | Qwen3-VL-4B-Instruct | 16 | 80k / 50k | 2.5e-5 / 1e-5 / 1e-4 | (SDPA forced at HEAD) |
| Qwen3-VL-PI | QwenPI | Qwen3-VL-4B-Instruct | 8 | 100k / 100k | 3e-5 / 1e-5 / 1e-4 | FA2 |
Common: seed 42, chunk 8 (`future_action_window_size` 7), 5k warmup, `cosine_with_min_lr` min 1e-6 (applied as a ratio
to every group), AdamW fused with weight decay on every parameter, DeepSpeed ZeRO-2 bf16, GA 1, grad clip 1.0 (from the
DeepSpeed json), `freeze_modules: true` (= nothing frozen: an empty CLI value becomes the boolean `true`), data mix
`libero_all` (4 suites). GPU counts are not in the configs (wandb metadata of the WM checkpoints: 4×H800 Cosmos, 8×H800
Wan); to recover per checkpoint before the training parity run.

## Data (LIBERO, `dataloader/gr00t_lerobot/*`)
- Sample i of epoch e is a pure function of sha256(e, i, 42); uniform over suites → trajectories → frames (release-era
  code: uniform frames within a suite). Frames decoded by nearest timestamp, resized to 224 with PIL bicubic.
- Actions min_max-normalized (min/max merged over the four suites, no clamp), gripper left raw; targets cast to fp16 by
  the dataloader (`astype(np.float16)`), then to the head's dtype (QwenOFT: float32, the `autocast(float32)` region). Stats and step-index caches are written into the dataset directory.
- Failed samples are retried with an unseeded random index; with `persistent_workers` (default since 2026-06) every
  epoch replays the same samples (#470; not in the release-era code).
- **Ours** (`openram/data/libero_ipec.py`, `recipes/starvla_libero.py`), established on the server (f18fbc2,
  `scripts/parity/starvla_data.py`):
  - Mixture: `get_vla_dataset` builds it with seed 42 (its default; the config's `seed` does not reach it), mode
    train, no balancing: weights 1/4 per suite (order object, goal, spatial, 10), length 4 × 101,469 = 405,876; item k
    of epoch e: `default_rng(safe_hash((e, k, 42)))`, a suite `choice(4, p)`, then a frame `choice(len(suite))` over
    `steps_data_index.pkl` (= every frame in episode order, no pause-frame deletion, on all four suites).
  - Order: their DataLoader has no sampler (sequential), batch 16 per GPU, 2 workers; accelerate's `BatchSamplerShard`
    shards it (= our `ResumableSampler` flat padding, checked) and hands the epoch to the dataset through
    `DataLoaderShard.set_epoch(iteration)` at each pass. Ours: `ResumableSampler(shuffle=False)` yields
    `e * len + k`; the mixture splits it. An epoch is 3,171 DataLoader batches of 8 × 16 (80k steps ≈ 25.2 epochs).
  - Untrained batches: every `eval_interval` (100) steps `VLATrainer.train` calls `eval_action_model`, which takes
    the next batch of the same DataLoader for a logged MSE and does not train on it (step s trains on DataLoader batch
    s + s // 100). Not reproduced: training is held bit-equal over the first steps only, the full run is compared on
    performance (the user's call, 2026-11-27).
  - Frames: their `torchvision_av` reader (torchvision 0.21 / PyAV 12.3.0): seek to the keyframe at or before the
    timestamp (every second frame is a keyframe), decode forward to the nearest pts (pts = the parquet timestamps).
    `scripts/convert_lerobot_v2_to_v30.py` decodes each episode once that way (PyAV 12.3.0, envs/starvla_ref) into
    lossless FFV1 v3.0 copies (`*_lerobot_v30_ffv1`).
  - One corrupt video: libero_goal episode 82, wrist camera: decoding fails at frame 104 (rows 104 and 105 raise in
    their reader: it decodes one frame past the target; every other row reads through a later keyframe). Their
    `__getitem__` then retries with `random.randint(0, len - 1)` from the worker's `random` (seeded from torch's main
    RNG: not reproducible). Ours stores the rows black, lists them in `meta/unreadable_frames.json` and redraws from a
    generator seeded by the index; P = 1/4 × 2/52,042 ≈ 1e-5 per item, ≈ 100 of the run's 10.24M items.
  - Normalization runs in float64 (the parquet's float32 actions as float64; the statistics are `torch.tensor` float32
    upcast) and numpy casts float64 → float16 once: float32 arithmetic plus torch's cast (through float32) rounds
    ~1 in 2,000 targets differently (the processor now does it their way).
  - The Qwen2.5-VL releases trained at 2318d9d, whose data differ (found 2026-12-04):
    - `get_vla_dataset(delete_pause_frame=True)` by default keeps only the frames that move: a delta position above
      5e-4 (compared in float64) or a gripper change from the episode's previous frame. That is 272,104 of 273,465
      frames (66,605 / 51,851 / 52,791 / 100,857) = `num_transitions` in every Tier-1 release's
      `dataset_statistics.json`. The five are byte-identical; the WM4A runs, on later code, have 273,465.
    - Its reader, called with one timestamp, stops at the first decoded frame: the keyframe at or before it. Every AV1
      original has its keyframes at exactly the even frames, so the images of frame t are those of frame 2·⌊t/2⌋.
    - Actions past the episode end are zeros before normalization ("HACK for realdata"), not the last step.
    - A failing item retries with index + 1, but none fails: episode 82's wrist rows 104 and 105 read as frame 104,
      which the converter now stores (row 105 stays black, both stay listed for f18fbc2).
    - Ours: `LiberoIpecMixture(delete_pause_frames=True, keyframe_images=True)` and
      `StarVLAConfig(action_padding="zero")`.
  - The Qwen3-VL releases' code (f18fbc2 / 4924ce3) deletes no pause frames, yet their statistics also count 272,104.
    Its fixed step cache `steps_data_index.pkl` was probably written by older code on the authors' machine. A
    Qwen3-VL-OFT run with `delete_pause_frames=True` (recipes/starvla_libero.py) tests this (the user's call,
    2026-12-04).

## Eval protocol (LIBERO, `examples/simBenchmarks/LIBERO/eval_files`)
- Websocket + msgpack server; unseeded unless `--seed` (the launcher passes none).
- Client: both images rotated 180°, resized to 224 bilinear (training: bicubic; release era: cv2 INTER_AREA), two
  images, no state; each 8-action chunk runs open loop (the ensembler is built, never used). Unnormalization on the
  server without clipping (release era: clip to [-1, 1]); gripper > 0.5 → −1 (open).
- 50 episodes per task, `env.seed(7)` once per task, max steps 220 / 280 / 300 / 520, 10 wait steps, 256² render,
  mujoco 3.2.3, LIBERO commit unpinned.
- `USE_CANONICAL_FORWARD=false` is required for `Qwen3-VL-PI-LIBERO-4in1` (`run_policy_server.sh:24-29` →
  `diffusion_model_cfg.use_canonical_forward`). Both modes have identical weight shapes, so the wrong one loads silently.

## Parity traps (collected; each becomes a fixture check)
- Released checkpoints come from older commits (Cosmos WM `94b25d09`, not public; Wan WM `36f7c19`); `build_framework`
  itself warns HEAD may not reproduce them. Parity is against **the code revision each checkpoint was trained with**.
- Head inputs (targets, noise, t, state) are cast to bf16 before the head; nested fp32 autocast region around the head
  (whether it is active under their torch 2.6 to be confirmed).
- Per head call RNG order: GPU noise → CPU Beta draw for t → GPU dropout; batch tiled with `.repeat(R, 1, 1)`. R:
  QwenPI hard-codes 2 (YAML ignored), QwenGR00T code fallback 4 vs defaults 8.
- `set_seed(42 + rank)` runs after model init: new-head init is unseeded → training parity starts from their saved
  init weights, not from a seed.
- The in-loop eval every `eval_interval` steps draws an extra training batch (consumes data and RNG; QwenOFT's has
  no RNG): not reproduced (Data above).
- First optimizer step runs at lr 0 but updates Adam moments. Resume reloads weights only (non-strict).
- WM4A: LIBERO's two views are stacked as a 2-frame video; the Wan VAE turns 2 frames into 1 latent frame, so **the
  wrist image is dropped**. VAE encode is stochastic (`latent_dist.sample()`). Cosmos never zeroes padded T5 positions;
  the released Wan checkpoint predates Wan's text zero-padding fix. The video DiT is fine-tuned (2.5e-5), not frozen.
- WanOFT (found in the parity runs, "Port: WanOFT" below): diffusers 0.37.1, not 0.39 (0.39 normalizes the VAE's RMS
  norm in float32); the server's `.to(bfloat16)` also rounds diffusers' float32 RoPE tables, and the rotation runs in
  bf16; torch 2.6's `rms_norm` adds `eps` rounded to bf16; StarVLA's latent normalization takes `1.0 / std` after
  casting `std` to bf16; the DiT's tokens are a transposed view (the mean pooling's reduction order follows it).
- Qwen2.5 prompt via `qwen_vl_utils.process_vision_info`; CosmosReason2 does not force left padding; M1 lower-cases
  instructions only at inference.

## Reference environment (<host>)
- Code: `third_party/starVLA/<commit7>`, the last commit before each released LIBERO checkpoint's upload (their advice:
  checkpoint-time code): `2318d9d` (Qwen2.5-VL OFT / GR00T / FAST, uploaded 2025-10-28), `4924ce3` (Qwen3-VL-PI,
  2025-12-17), `f18fbc2` (Qwen3-VL-OFT, 2025-12-30; its run id `1226_libero4in1_qwen3oft`). Same requirements.txt.
  WanOFT: `36f7c19`, the commit in the run's wandb metadata, with diffusers 0.37.1 (`envs/diffusers_0.37.1`).
- `envs/starvla_ref` (server, Python 3.10): their requirements.txt (transformers 4.57.0, accelerate 1.5.2, deepspeed
  0.16.9, numpy 1.26.4), torch 2.6.0+cu124, flash-attn 2.7.4.post1. `envs/starvla_libero` (client): LIBERO @8f1084e,
  robosuite 1.4.0, mujoco 3.2.3, numpy 1.24.4; its `cv2` is 4.11.0 (opencv-python 4.11.0.86 is pulled in next to the
  pinned headless 4.10.0.84 and wins the import; = the parity env's 4.11.0.86) (`scripts/setup_starvla_ref.sh`). `envs/starvla_parity`: the
  server stack on Python 3.11, so the reference and openram run in one process (`scripts/setup_starvla_parity.sh`).
- Assets (`scripts/download_starvla_assets.sh`, pinned revisions): the five Tier-1 LIBERO checkpoints, Qwen3-VL-4B-Instruct,
  Qwen2.5-VL-3B-Instruct-Action, the four IPEC LIBERO datasets (LeRobot v2.1, AV1 256x256 videos, 20 fps).
- Reference eval: `scripts/starvla_ref_libero.sh` (their server + client). Smoke run (2026-11-27, GPU shared):
  Qwen3-VL-OFT libero_spatial 1 trial per task: 10 / 10.

## Port (`openram/models/starvla/`, QwenOFT on Qwen3-VL)
- Backbone: `models/backbone/qwen3_vl` (transformers 4.57.0 copied and trimmed: vision tower with deepstack, interleaved
  mRoPE decoder, flash-attn 2 dispatch as 4.57 (padded batch: unpad + varlen; batch 1: "packed" varlen; unpadded
  batch: `flash_attn_func`), the fast image processor's arithmetic, the chat template as a fixed string;
  `scripts/parity/qwen3_vl.py`: every element of `hidden_states` bit-equal to transformers' on the real weights, as
  loaded and after `.to(bfloat16)`). `hidden_states[-1]` is the last layer's output **before** the final norm.
- Reader + head: the last `chunk` positions of the action token's first id in `hidden_states[-1]`, the MLP-ResNet in
  float32 (= their `autocast(float32)` region with bf16 weights: weights and inputs upcast, LayerNorm included).
- Processor: cv2 INTER_AREA 256 -> 224 per view (the client's resize), the Qwen3-VL processor, the prompt
  `cot_prompt.replace("{instruction}", task + " Please predict the next 8 robot actions: <action>🔍x8<action>.")`;
  out: the client's numpy un-normalization (clip, gripper threshold 0.5, float64 min_max where masked, float32) =
  canonical LIBERO actions (gripper 1 = open); the client's final gripper flip is our env's `env_action`.
- Eval cast: the server's `.to(torch.bfloat16)` also rounds the RoPE `inv_freq` buffers; our eval does the same
  `policy.to(torch.bfloat16)` (`scripts/eval_libero.py --model starvla`); training too: DeepSpeed's bf16 cast leaves
  both `inv_freq` buffers bf16 (observed after `accelerator.prepare`), so the policy has no `_keep_in_fp32_modules`.
- Converter: `qwen_vl_interface.model.model.*` -> `backbone.*`, `action_model.model.*` -> `head.*`, the tied `lm_head`
  dropped; config from `dataset_statistics.json` (min / max / mask).

## Parity results (<host>, `StarVLA/Qwen3-VL-OFT-LIBERO-4in1`)
1. **Open loop** (`scripts/parity/starvla.py`, envs/starvla_parity): the reference's own `predict_action` after the
   client's resize vs ours on 4 observations: the normalized chunk and the un-normalized actions **identical**
   (PARITY_PASS).
2. **Closed loop, small** (`scripts/parity/starvla_closed_loop.{sh,py}`, EGL without MSAA, the reference's unchanged
   client + its server wrapped to record each call; ours with one env worker): libero_spatial, 2 trials per task:
   **285 / 285 calls identical** (both 224x224 views' sha1, prompt, float32 chunk), **20 / 20 episodes same outcome**
   (19 / 20 successes on both sides).
   **Full, 50 trials per task** (<host>, 2026-11-27): libero_spatial **6570 / 6570 calls identical, 500 / 500
   episodes, 492 / 500 = 98.4% on both sides**; libero_goal **6948 / 6948, 500 / 500, 493 / 500 = 98.6%**;
   libero_object **8356 / 8356, 500 / 500, 500 / 500 = 100%**; libero_10 **16398 / 16398, 500 / 500, 476 / 500 =
   95.2%**. All four suites: **38272 / 38272 calls identical, 2000 / 2000 episodes same outcome, 1961 / 2000 = 98.05%
   on both sides** (card .980; README 96.6).

3. **Training steps, one GPU** (`scripts/parity/starvla_train.{sh,py}`, <host>, 2026-11-27, **TRAIN_PARITY_PASS**):
   the reference's own step (`train_starvla.py`: `build_framework`, `setup_optimizer_and_scheduler`,
   `VLATrainer.prepare_training` = accelerate + DeepSpeed 0.16.9 ZeRO-2 bf16 with their `deepspeed_zero2.yaml` /
   `ds_config.yaml`, `VLATrainer._train_step`) vs our `openram.trainer.train`, on Qwen3-VL-4B-Instruct cut to 4
   decoder layers (the full model's ZeRO-2 state does not fit one GPU; vision tower, weights, data and recipe real),
   their LIBERO mixture's first 16 samples (batch 4, 4 steps; ours gets the same raw frames / actions / tasks in the
   same order and their initial head), the released optimizer settings with a short schedule (warmup 2 of 8 steps),
   deterministic kernels on both sides (`FLASH_ATTENTION_DETERMINISTIC=1`, torch deterministic algorithms). Every
   step: input ids, attention mask, pixel values, grid, float32 targets, predictions, loss, gradient norm and **all 376
   gradients identical**; after 4 steps **all 377 float32 masters identical**. Facts observed on the reference:
   `DeepSpeedZeroOptimizer` over torch AdamW, float32 masters, clipping 1.0 in DeepSpeed's formula, two lr groups
   (`action_model`, `qwen_vl_interface`; nothing else for `base`), **both RoPE `inv_freq` buffers bf16** after
   `prepare` (so the policy has no `_keep_in_fp32_modules`), `freeze_modules: true` freezes nothing.
   Our recipe settings this needs: `lr_groups={"head": 1e-4, "backbone": 1e-5}`, `lr=2.5e-5` (the optimizer default
   that `cosine_with_min_lr` divides `min_lr` by: `min_lr_ratio=1e-6 / 2.5e-5`), `hf_warmup=True`, `total_steps`,
   betas 0.9 / 0.95, wd 1e-8, `deepspeed_clipping=True`, `cast_forward_inputs=False` (else the float32 targets are
   rounded to bf16). Found on the way: on **one** NCCL rank, NCCL 2.21 / 2.26's AVG / PreMulSum reduce-scatter
   leaves the tail of some sizes unwritten (532487 elements: the last 7 = `head.fc_out.bias`'s gradient, silently
   zero); the trainer reduces with SUM on one rank (`tests/trainer/test_multi_gpu.py::test_one_gpu_gradients_are_complete`).
   Multi-rank reduce-scatters are unaffected.

4. **Data, full LIBERO data** (`scripts/parity/starvla_data.py`, <host>, 2026-11-27, **DATA_PARITY_PASS**): the
   reference's `get_vla_dataset` (released run's `vla_data`) behind its DataLoader sharded by accelerate's
   `prepare_data_loader` (8 processes x 16, 2 workers) vs `LiberoIpecMixture` + `ResumableSampler(shuffle=False)` +
   `StarVLAProcessor` on the FFV1 copies: mixture length 405,876 and suite lengths equal; **every rank's item sequence
   (epoch, index, suite, frame) identical over 2 epochs + 4 steps** (8 x 101,536 items, across the epoch boundary);
   **2,272 sampled items** (the first two global steps, the epoch boundary, 2,000 random ones over 25 epochs)
   identical in suite, episode, frame, the 256x256 frames, the 224 training resize, the float16 targets and the task;
   **all 546,930 frames of the 3,386 episode videos identical** to their reader's (the two unreadable wrist rows
   unreadable on both sides).
   Qwen2.5-VL, at 2318d9d (<host>, 2026-12-04, **DATA_PARITY_PASS**): the same checks against the Qwen2.5-VL-OFT
   run's `vla_data`, ours with `delete_pause_frames`, `keyframe_images` and zero padding. The mixture is 403,428 long
   with suites 66,605 / 51,851 / 52,791 / 100,857. Every rank's 100,928 items are identical, and so are the 2,272
   sampled items, including the float16 targets. All 546,930 frames read as their training reads them (one timestamp
   per call) are identical, episode 82's wrist rows 104-105 included.

5. **Multi-GPU training gate, 4 GPUs** (`scripts/parity/starvla_train_multi.{sh,py}`, <host>, 2026-11-27,
   **GATE_PASS**): the reference's step on 4 processes (accelerate + DeepSpeed ZeRO-2, the cut 4-layer VLM, batch 4 per
   rank; each rank's prepared-DataLoader batch = mixture items r * 4 .. on all ranks) vs our FSDP2 trainer on the same
   samples: inputs, targets and predictions bit-equal on every rank; every element of our reduced gradients within
   the bf16 reduction-order bound of the exact mean of the reference's local gradients (max |x - m| / bound 0.70-0.71,
   none missing); gradient norm 31.840113 vs DeepSpeed's 31.840586 (its partitioned sum order).

## Port: WanOFT (WM4A, `StarVLA/WM4A-Wan2d2-OFT-LIBERO-4in1`)
Reference: starVLA @ `36f7c19` (the run's wandb commit; its LIBERO client and server tooling differ from f18fbc2's in
formatting only), diffusers **0.37.1** and transformers 4.57.0 (the run's `requirements.txt`), torch 2.6.0+cu124. On
<host>: `third_party/starVLA/36f7c19` (its config's relative `base_wm` resolves through
`playground/Pretrained_models/Wan-AI/Wan2.2-TI2V-5B-Diffusers` -> `models/Wan-AI/Wan2.2-TI2V-5B-Diffusers`, rev
`b8fff73`, the revision Evo-DexBench pins: configs and tokenizer; every weight is in the checkpoint), envs/starvla_ref /
starvla_parity with `envs/diffusers_0.37.1` (`pip install --no-deps --target`) first on `PYTHONPATH`.
- Backbone `WanWMConfig` (`WanWorldModel`): our `models/backbone/wan` (FastWAM's port of DiffSynth's Wan) with
  `WanDiTConfig(diffusers=True)`, diffusers' `WanTransformer3DModel` arithmetic: adaLN modulation
  (`scale_shift_table + temb.float()`), the FP32LayerNorms and the gated residuals in float32, rounded to bf16 in
  between (the cross-attention residual in bf16); RoPE from real cos / sin tables (float64 -> float32 buffers [1024,
  128], interleaved pairs, columns time / height / width = 44 / 42 / 42) that the model-wide `.to(bfloat16)` rounds,
  the rotation `x1 * cos - x2 * sin` in bf16 (DiffSynth: complex128); the q / k norms through `F.rms_norm` (torch 2.6
  adds `eps` rounded to bf16, 9.98e-7: our float32 1e-6 changed ~21 token rows from block 18 on, one prompt in two);
  the float32 sinusoid of `Timesteps(flip_sin_to_cos, shift 0)` cast to the time embedder's dtype, one per token (all
  clean: t = 0); the tokens stay the patch embedding's transposed view. The features are the last block's output [B,
  390, 3072]; the DiT's output layer (computed and discarded by the reference) is not run.
- Text: UMT5 = our `WanTextEncoder` (Wan's T5), bit-equal to transformers' `UMT5EncoderModel` in bf16; the Diffusers
  folder's tokenizer.json, the instruction as given (`WanTokenizer(clean=False)`, no CoT prompt), padded to 512,
  padded positions as encoded (36f7c19 predates the zero padding).
- Images: the client's cv2 INTER_AREA 256 -> 224, then diffusers' `VideoProcessor`: PIL lanczos to 832 x 480, `/ 255`
  in float32, `2x - 1`; the two views as frames [agentview, wrist]. The VAE (`WanVAE`, = `AutoencoderKLWan` 0.37.1:
  its RMS norm in bf16) encodes the first 1 + 4k frames: the policy keeps frame 0 explicitly. `encode(sample=True)`:
  mean + exp(clamp(logvar, -30, 20) / 2) * N(0, 1), drawn in bf16 from the default CUDA generator (one draw per call;
  `generator` when given). Normalization as StarVLA writes it: `(z - mean.to(bf16)) * (1.0 / std.to(bf16))`, the
  reciprocal of the bf16 std in bf16 (the VAE's own normalization, a float32 reciprocal, changed ~1/3 of the latents).
- Reader + head: the features' mean over the tokens in bf16 (the `autocast(float32)` region does not cover `mean`),
  `query_proj` (= `action_query_proj`, Linear(3072, 8 x 3072)) in float32 -> [B, 8, 3072], the OFT MLP-ResNet in
  float32; out: the client's un-normalization (as QwenOFT).
- Converter: `WAN_NAMES` (transformers' UMT5, diffusers' DiT and VAE -> ours; the tied `encoder.embed_tokens`
  dropped), the config checked against the Diffusers folder's component configs; `load_processor` takes
  `tokenizer/tokenizer.json` there. Training start (`init_policy`): the Diffusers folder's UMT5, DiT and VAE
  (`load_wan`, as `from_pretrained(torch_dtype=torch.bfloat16)`), a fresh head and `query_proj`.
- Training: their `_train_step` runs the whole forward under bf16 autocast, the UMT5 / VAE encoding included (their
  eval does not): the posterior's `exp` (an autocast float32 op) makes the sampled latents and their normalization
  float32 (`1 / std` too), the patch embedding casts them to bf16. `WanWorldModel` runs its encoders under bf16 autocast
  in training mode and casts the latents to the DiT's dtype. Optimizer groups: `action_model` (lr 1e-4) and `base`
  (2.5e-5: the DiT and `action_query_proj`; the config's `qwen_vl_interface` names no module and is skipped) =
  `lr=2.5e-5, lr_groups={"head": 1e-4}`.

## Parity results (<host>, `StarVLA/WM4A-Wan2d2-OFT-LIBERO-4in1`)
1. **Open loop** (`scripts/parity/starvla_wan.py`, envs/starvla_parity + diffusers 0.37.1, one A100): the reference's
   own `predict_action` (36f7c19, `.to(bfloat16)`) after the client's resize vs ours on 4 observations (3 prompts), the
   default CUDA generator seeded alike per call; forward hooks on both sides: **all 43 recorded intermediates identical
   on every observation** (UMT5 ids / mask / output, the VAE encoder's input and posterior parameters, the latents, the
   text / time embeddings and time projection, the patch embedding, all 30 block outputs and the last one's strides,
   the queries, the head output), and the normalized chunk and the canonical actions identical (PARITY_PASS).
2. **Closed loop** (`scripts/parity/starvla_closed_loop.{sh,py}` with `STARVLA_RUN=WM4A-Wan2d2-OFT-LIBERO-4in1
   STARVLA_REF=36f7c19`, the server on diffusers 0.37.1; its per-call CPU offload of UMT5 and the VAE, copies only, is
   skipped with `--no-offload`, ~15x faster), <host>, 2026-12-05. **Small control with the unmodified server** (offload
   kept), libero_spatial 2 trials per task: **289 / 289 calls identical, 20 / 20 episodes, 18 / 20 on both sides**.
   **Full, 50 trials per task**: libero_spatial **6947 / 6947 calls identical, 500 / 500 episodes, 473 / 500 = 94.6%
   on both sides**; libero_goal **7364 / 7364, 500 / 500, 478 / 500 = 95.6%** (reference and ours on two different
   A100-SXM4-80GB); libero_object **8882 / 8882, 500 / 500, 485 / 500 = 97.0%**; libero_10 **18098 / 18098, 500 /
   500, 429 / 500 = 85.8%**. All four suites: **41291 / 41291 calls identical, 2000 / 2000 episodes same outcome,
   1865 / 2000 = 93.25% on both sides** (card at 60k: 87.4 / 95.4 / 97.8 / 86.0, 91.6; the card's runs are unseeded,
   and its eval is the same protocol: the VAE sample's noise differs per run).
   Re-run after the method rename (2026-12-05): 43 / 43 intermediates and the actions identical on all 4 observations
   (PARITY_PASS).
3. **Training steps, one GPU** (`scripts/parity/starvla_wan_train.{sh,py}`, <host>, 2026-12-05, **TRAIN_PARITY_PASS**):
   the reference's own step (36f7c19 `train_starvla.py`: `build_framework`, `setup_optimizer_and_scheduler`,
   `prepare_training` = accelerate + DeepSpeed 0.16.9 ZeRO-2 bf16, `_train_step`; diffusers 0.37.1) vs
   `openram.trainer.train` from `init_policy`, on Wan2.2-TI2V-5B-Diffusers with the DiT cut to 4 blocks (the full DiT's
   ZeRO-2 state does not fit one GPU; UMT5, VAE, data and recipe real), their LIBERO mixture's first 16 samples (batch
   4, 4 steps), their initial head and `action_query_proj`, the released optimizer with warmup 2 of 8 steps, the
   default CUDA generator seeded alike per step (the VAE sample), deterministic kernels. Every step: the DiT's latents
   and text context, targets, predictions, loss, gradient norm and **all 138 gradients identical**; after 4 steps **all
   141 float32 masters identical** (the DiT's unused output layer: no gradient). Losses 0.525992, 0.488562, 2.457524,
   2.833196; grad norms 14.3753, 14.5200, 17.4046, 17.6183 (clipped to 1.0). Ours runs on torch 2.6 (their stack),
   whose `fully_shard` has no `ignored_params`: the script detaches the frozen UMT5 / VAE while the policy is sharded.

## Training-parity checklist (from the independent review, 2026-11-27; before T is claimed)
- Done: PIL bicubic training resize, float16-rounded targets, "first_last" padding (in the processor; the step check
  above feeds the reference's raw frames and actions through our processor: inputs and targets identical); RoPE dtype
  (a); backward (d); `cast_forward_inputs=False` (e); data layer and order (b)/(c): parity result 4, with float64
  target normalization.
- Multi-GPU: parity result 5 (4 GPUs; 8 when a node frees up, the same script with n = 8).
- Second review (2026-11-27, of the training loop beyond one step): (f) their in-loop eval takes a training batch
  every 100 steps: not reproduced (bit parity is required over the first steps only); (g) our trainer exported only
  the final policy and kept only the latest training state, so the released step-50,000 weights would not have
  existed: fixed (`save_every` saves the training state and exports the policy, `save_max` keeps the newest; the
  recipe keeps all, every 10,000 steps = their `save_interval`). Checked unchanged: transformers'
  `cosine_with_min_lr` (min rate = 1e-6 / the optimizer's base lr 2.5e-5, the same float expression), lr per group
  (`qwen_vl_interface` 1e-5, `action_model` 1e-4, no `base` remainder), `freeze_modules: true` (not a string: nothing
  frozen), weight decay on every parameter, `is_resume` without a checkpoint (no resume), the head init (theirs
  differs between processes: the initial heads of 5 reference processes all differ; ours seeded), their checkpoints
  = the bf16 rounding of the masters.
- The full run (P), `runs/starvla_libero_r1` (<host>; `recipes/starvla_libero.py`: 80k-step schedule, 8 x 16,
  every frame): step 50,000 (the released checkpoint's step) **97.75**, step 80,000 97.70 (2,000 episodes each,
  StarVLA's protocol) vs the released run's 98.05 in the same harness. `runs/starvla_libero_pause`
  (`delete_pause_frames=True`, the frame set the shipped `dataset_statistics.json` counts): 97.85 at 50k, 98.05 at
  80k — matching the release exactly, which supports the stale-step-cache reading of their statistics (Data).
- WanOFT: one GPU, 4 steps (WanOFT parity result 3); multi-GPU and the data layer are shared with QwenOFT (results 4,
  5).

## Plan
0. (this doc) Inventory and acceptance table. Next: `envs/starvla_ref` per needed revision on <host> (transformers /
   accelerate 1.5.2 / DeepSpeed 0.16.9 / diffusers 0.37.1 as each checkpoint's metadata says), download the Tier-1
   LIBERO checkpoints and IPEC LIBERO data, a reference LIBERO eval smoke run.
1. Tier 1, starting with **Qwen3-VL-OFT** (simplest head, highest score; exercises backbone, prompt, images,
   normalization and eval protocol): E → T (data order, 1 GPU, 8 GPUs with the reduction-bound gate) → P (8 GPUs).
   Then GR00T, PI (legacy interleave), FAST (Qwen2.5 `-Action` vocab), each E → T → P; Qwen2.5-VL variants reuse the
   backbone work.
2. Tier 2: WanOFT and CosmoPredict2GR00T (E → T → P; Wan reuses `models/backbone/wan`), then the unreleased WM
   combinations (T + tech-report number), then ACT and DP (T + original paper numbers).
3. Tier 3 in the order of the table, presets first (they cost only a fixture each).

## Open items
- Real GPU count / global batch of each released LIBERO checkpoint; which branch / commit each was trained on.
- Library versions behind the reported numbers (robosuite, LIBERO commit); diffusers 0.37.1 resize filter.
- IPEC LIBERO dataset facts (frame counts, gripper convention, pre-rotated frames, keyframe spacing).
- Detailed inventories with file:line citations (condensed into per-head sections as each tier starts):
  `docs/survey/starvla_infra.md` (config, training, data, eval), `docs/survey/starvla_vlm4a.md` (VLM frameworks, heads,
  VLM wrappers), `docs/survey/starvla_wm_ckpts.md` (WM4A, VM4A, released checkpoints).
