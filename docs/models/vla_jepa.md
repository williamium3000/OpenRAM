# VLA-JEPA spec

**Status: complete (2026-12-24) — E + T + data gates bit for bit, P reproduced: ours 97.75 vs released 97.85 in the
same harness (table below). Scope: E + T + P (roster, 2026-11-30).** Done: `backbone/vjepa2` encoder — bit-equal
to transformers 4.57.0 on the real `vjepa2-vitl-fpc64-256` weights (fp32 SDPA, 2x8x3x256x256, GPU); reference env
`envs/vlajepa_ref` on the JEPA host (torch 2.6.0+cu124, torchvision 0.21.0, transformers 4.57.0, flash_attn 2.7.4.post1,
deepspeed 0.16.9). Done 2: the latent world model (`models/vla_jepa` WorldModel = their VisionTransformerPredictorAC) — bit-equal to
the reference at real dims (fp32 + bf16-autocast forward AND backward: inputs + all parameter grads; tiny-config
state_dict transfers 1:1). Done 3: the action head — their GR00T_ActionHeader.py and cross_attention_dit.py are byte-identical to starVLA
@ 2318d9d (the code models/starvla's GR00THead matches bit for bit), and VLA-JEPA's LIBERO values equal
GR00THeadConfig's defaults; `models/vla_jepa.ActionHead` = GR00THead + the state token QwenGR00T leaves unused.
Both modules bit-equal to the reference cross-env (ref torch 2.6.0+cu124 fixtures vs ours on 2.7.1+cu128:
`scripts/parity/vla_jepa_modules.py` — WM fp32/bf16 forward + backward grads, head seeded loss + Euler sample).
Done 4: the policy (`VLAJEPAConfig` / `VLAJEPAProcessor` / `VLAJEPAPolicy`, the converter, the tiny-config test
suite). The released LIBERO run: the added tokens get ids 151669..151697 (`len(tokenizer)` 151698 < the embedding's
151936, so `resize_token_embeddings` never fires); its stats equal starvla's LIBERO constants; its summary.jsonl
ends at **30000 steps** = its own `max_train_steps` (the run completed; its `config.yaml` dump, not the repo's
`vlajepa_libero_ft.yaml`, is the recipe — see Optimizer below); the checkpoint is bf16 throughout, 1617 tensors.
The 224 VLM images sit below Qwen's min_pixels 65536,
so `smart_resize` scales them back up to 256 (both sides). At inference `predict_action` reads a missing
`image_size` key (the yaml says `resolution_size`), so the server never resizes: the client's cv2 INTER_AREA 224 is
the only resize. **E single-step parity passed bit for bit** (`scripts/parity/vla_jepa.py` on the converted
checkpoint, ref env vs ours in `envs/starvla_parity` — the reference's torch 2.6.0+cu124 + flash-attn 2.7.4.post1,
copied to the JEPA server): embodied tokens, the seeded 4-step Euler actions, and the video preprocessing vs
`AutoVideoProcessor`, after the eval protocol's `.to(bfloat16)` on both sides.
Done 5: **training-data parity bit for bit** (`scripts/parity/vla_jepa_data.py`): the fork's loader
(`get_vla_dataset`, `delete_pause_frame=True` by default here — the pause filter is 2318d9d's; actions are
**zero-padded** past the episode end, `padding_strategy="zero"` forced, while video indices clamp to the last frame)
vs `LiberoIpecMixture(delete_pause_frames=True)` + `VLAJEPAProcessor`: each suite's filtered step list whole
(66605 / 51851 / 52791 / 100857 = 272,104 — 2318d9d's `num_transitions`), every rank's full-epoch order through
accelerate's sharding (8 x 8), and 240 samples (the [2, 8, 256, 256, 3] clips, 224 images, float16 actions with the
zero padding, float16 state, task). The retry on an unreadable frame is the only non-reproduced path (the
reference's `random.randint` from an unseeded worker; ~1e-5 of items, as StarVLA).
At inference our processor rebuilds the state in float64 from `meta.robot_states` (the client sends mujoco's raw
float64; the env worker's `observation.state` is float32, and float64 -> float32 -> bfloat16 double-rounds away from
the reference's float64 -> bfloat16 on ~2^-16 of values).
Done 6: **the E closed loop passed on all 4 suites** (`vla_jepa_closed_loop.py/.sh`, 2026-12-22: 2 trials x 10
tasks x 4 suites, the reference's own client + recording server vs our `evaluate` — 1785 / 1785 calls identical in
images, prompt, float64 state and normalized chunk; 80 / 80 episodes the same outcome, 77 / 80 success) and **the T
train-step parity passed** (`vla_jepa_train.py/.sh`: 4 steps of the full model from the real Pretrain checkpoint,
DeepSpeed ZeRO-2 vs our FSDP2 trainer — every step's VLM inputs, wm inputs, targets, state, pred, loss, grad norm,
lr, 1024 / 1024 per-parameter gradient hashes and 1029 / 1029 float32 masters identical). P:
`recipes/vla_jepa_libero.py`, waiting on 8 free GPUs.
Trainer facts pinned from the fork's `train_starvla.py` (the LIBERO FT entry; the cotrain script is Pretrain-only):
loss = action + 0.1 x wm summed from the forward's dict; `repeated_diffusion_steps` = `config.trainer.get(..., 4)`
= 4 (the action_model's 8 is never read); `cosine_with_min_lr`'s floor factor is `min_lr` 1e-6 over
`optimizer.defaults["lr"]` = the base 3e-5 (so 1/30), one factor for every group (measured in the T gate's ref:
base lr 2.8057e-5 at its step 3); seed 42 + rank; the Pretrain checkpoint loaded strict; `freeze_modules: ''` — the
encoder sits in the
optimizer (base lr group) with zero gradients, and its wd decay `mul_(1 - lr * 1e-8)` rounds to a float32 no-op, so
our frozen encoder is bit-equal; `enable_gradient_checkpointing: true` is never read by any code — **no gradient
checkpointing**; the rank-0 in-loop eval every 100 steps consumes one extra batch and CUDA noise — not reproduced in
P, as StarVLA. wd 1e-8 is a float32 no-op for every parameter (same rounding).
Next: P running since 2026-12-22 (`runs/vlajepa_p` on 4 GPUs, `micro_batches=2`: per step the same 256 samples in the
same groups of 32 as 8 GPUs — the sampler slices the epoch order by global step — only the reduction order differs;
envs/starvla_parity, the reference's torch/kernels). First model of the
JEPA line (VLA-JEPA -> V-JEPA Policy -> JEPA-WAM -> V-JEPA 2-AC), which shares a new `openram/models/backbone/vjepa2`.

## Sources (fetched to <host> 2026-12-18; facts below are from the paper / model card / config files, to be verified
against the code before anything is implemented)
- Paper: arXiv 2602.10098 "VLA-JEPA: Enhancing Vision-Language-Action Model with Latent World Model" (USTC et al.).
- Code: `ginwind/VLA-JEPA` @ `ec90777` (`third_party/jepa/VLA-JEPA`), Apache-2.0; **the codebase is starVLA-based**
  (their THIRD_PARTY_NOTICES: starVLA-derived parts keep their licenses), so our StarVLA port machinery
  (`openram/models/starvla`, its parity scripts) is the starting point, with the same no-copy rule.
- Checkpoints: HF `ginwind/VLA-JEPA` (Apache-2.0), folders `LIBERO/`, `Pretrain/`, `SimplerEnv/`, `Real-world/`; each
  a starVLA-style run dir (`config.yaml`, `config.json`, `dataset_statistics.json`, `checkpoints/VLA-JEPA-*.pt`;
  LIBERO's .pt is 6.16 GB). Fetched: `models/ginwind/VLA-JEPA/{LIBERO,Pretrain}`.
- Base encoder: `facebook/vjepa2-vitl-fpc64-256` (per `framework.vj2_model.base_encoder`; weights Apache-2.0 on HF,
  Meta's repo code MIT). Base VLM: Qwen3-VL-2B-Instruct (backbone already in `openram/models/backbone/qwen3_vl`).

## Architecture (paper + config; verify in code)
- Qwen3-VL-2B VLM + a latent world model + a flow-matching action head; the V-JEPA 2 ViT-L is the (frozen) target /
  context encoder for the JEPA alignment loss (student sees the current obs; the target encoder encodes future frames).
- Latent world model: autoregressive transformer, time-causal attention, randomly initialized; 12 layers, 8 heads,
  dim 2048; 256 image tokens + 3 action tokens per step, 2 views, future horizon 8, latent action tokens repeated
  K = 24 / T.
- Action head: DiT-B flow matching; 16 layers, 12 heads, token dim 1024; state dim 8, action dim 7, chunk 7,
  4 denoising steps, action token repeated 32x.

## Recipe (LIBERO fine-tune; paper)
8 x A100, batch 32 / GPU (global 256), cosine + linear warmup, peak lr 1e-5 (VLM + world model) / 1e-4 (head);
pretraining 50k steps (SSv2 + DROID), sim fine-tune 30k steps. Optimizer and precision not stated: read the code.

## Eval protocol and reported numbers
LIBERO, 50 episodes per task: avg 97.2 (spatial 96.2 / object 99.6 / goal 97.2 / long 95.8). LIBERO-Plus avg 79.5.

## P reproduction (done 2026-12-24)
Training: `runs/vlajepa_p` (a100-4, 4 GPUs, envs/starvla_parity, global batch preserved), 30000 steps = the released
run's own `max_train_steps`, final loss 0.120; policy exports at 10k / 20k / 30k. Eval (a100-4,
`scripts/eval_libero.py --model vla_jepa --preset openpi`, replan 7, bf16, 50 trials/task, `runs/vlajepa_eval`):

| 50 trials/task        | spatial | object | goal | libero_10 | avg   |
| --------------------- | ------- | ------ | ---- | --------- | ----- |
| blog (their harness)  | 96.2    | 99.6   | 97.2 | 95.8      | 97.2  |
| released, our harness | 97.6    | 99.8   | 98.8 | 95.2      | 97.85 |
| ours step_030000      | 98.8    | 99.0   | 98.2 | 95.0      | 97.75 |

Our run reproduces the released checkpoint within noise (97.75 vs 97.85 in the same harness; both a touch above the
blog's own numbers). Flow noise is the policy device's RNG, unseeded per process as the reference server.

## Plan (the usual chain, docs/models/starvla.md as the template)
1. Read the code at `ec90777`: diff against starVLA to find what is theirs (world model, vjepa2 wiring, head), what
   config keys the LIBERO checkpoint's `config.yaml` actually reads, optimizer / precision / seeding.
2. `openram/models/backbone/vjepa2`: the V-JEPA 2 ViT-L encoder (fpc64-256 geometry; later also the 2.1 ViT-L 384
   file for JEPA-WAM / V-JEPA Policy), from the HF / Meta weights, tests against the reference forward.
3. `openram/models/vla_jepa/` (config, modeling, processing, converter from their run dir) + presets; E (closed loop,
   their eval client vs ours, bit-equal) -> T (train-step parity, cut VLM) -> P (the LIBERO recipe, 50 eps per task).

## Siblings (fetched, specs to follow with their ports)
- V-JEPA Policy `breez3young/VJEPA-Policy` @ `d0e75c4`, MIT, **no released weights** (scope: T + P): frozen V-JEPA 2.1
  ViT-L + frozen T5-XXL, ~0.5B predictor + ~0.1B flow action expert; LIBERO 21,360 steps, global 128; reported
  97.25 (scratch) / 98.70 (DROID-pretrained predictor).
- JEPA-WAM `SpriteWithoutIce/JEPA_WAM` @ `8bfe3b3`, MIT; HF `CokeAnd1ce/JEPA_WAM` (MIT): Prismatic-style Qwen2.5-0.5B
  + LoRA + GR00T-style flow head + 0.5 x visual-token cosine aux loss on V-JEPA 2.1 ViT-L/16 384 features; LIBERO RLDS
  (`openvla/modified_libero_rlds`), global 256, 40k steps, lr 2e-4; eval LIBERO-Plus (79.2). The pi0.5 variant
  (`openpi_jepawam`, 363 GB of checkpoints) is out of scope for now.
- V-JEPA 2-AC `facebookresearch/vjepa2` @ `204698b`, MIT (scope: E + T): frozen ViT-g + ~300M block-causal predictor
  (`vjepa2-ac-vitg.pt`, dl.fbaipublicfiles.com); control = CEM over an L1 latent energy (800 samples, 10 iterations,
  horizon 1), Franka goal-image tasks; T on the DROID clip objective (teacher forcing T=15 + 2-step rollout L1).

## Code findings (2026-12-19, read at `ec90777`; config.yaml of the LIBERO checkpoint is authoritative)
- **Launch**: `scripts/run_vlajepa_libero_ft.sh` → accelerate + **DeepSpeed ZeRO-2**, 8 processes,
  `starVLA/training/train_starvla.py` (not train_jevla_cotrain.py). Env pins: transformers 4.57.0,
  torchvision 0.21.0 (torch 2.6.0), flash_attention_2.
- **VLM**: Qwen3-VL-2B-Instruct via `_QWen3_VL_Interface` (bf16 weights, FA2, left padding,
  `apply_chat_template(add_generation_prompt=True)`). No labels on the VLA path → **no LM loss**; the VLM trains only
  through the action-head and world-model gradients. Tokenizer expanded: `<|action_0..27|>` (horizon 7 x 4) +
  `<|embodied_action|>`, embeddings resized. CoT prompt replaces `{actions}` with 3 action tokens x 8 repeats
  (= 24: (num_frames//tubelet - 1) x num_action_tokens_per_timestep) and `{e_actions}` with `<|embodied_action|>` x 32.
- **Action head**: GR00T N1.5 flow-matching head (`GR00T_ActionHeader.py`, DiT-B cfg from config.yaml), fed the 32
  embodied-action hidden states (+ state). `repeated_diffusion_steps` is read from `config.trainer` (absent) → the
  **default 4 applies, not `action_model.repeated_diffusion_steps: 8`**. Head runs under `autocast(float32)` (torch
  disables autocast for fp32 → true fp32 inside the trainer's bf16 region).
- **World model**: Meta's V-JEPA2-AC `VisionTransformerPredictorAC` (vj2_predictor.py, MIT) + `num_add_tokens=8`:
  predictor_embed 2048→1024 (embed_dim = 2 views x 1024 concat), depth 12, heads 8, RoPE, frame-causal block mask,
  constructed directly (not via `vit_ac_predictor`) → **LayerNorm eps 1e-5**, tubelet_size=1, num_frames 8//2=4.
  vj_encoder (HF vjepa2-vitl-fpc64-256) forward under `no_grad`; 2-view latents concat on channels; input steps 0..2
  predict gt steps 1..3 (teacher forcing), `F.l1_loss` mean inside the bf16 autocast.
- **Loss**: `total = action_loss + 0.1 * wm_loss` — the 0.1 hardcoded in VLA_JEPA.forward; `trainer.loss_scale` unread.
- **Optimizer**: single AdamW, one param group per `trainer.learning_rate` key found as a module attribute
  (`build_param_lr_groups`). **The released run's `config.yaml` dump is authoritative** — the repo's
  `scripts/configs/vlajepa_libero_ft.yaml` was changed after the run (batch 8 vs 32, steps 120000/20000 vs
  30000/5000, min_lr 1e-5 vs 1e-6, an added vj_predictor 5e-4 group) and reproduces a different run. The dump's
  groups: qwen_vl_interface 1e-5, action_model 1e-4, base 3e-5 — **no vj_predictor entry, so the world model
  trains at the base 3e-5** (the T gate's ref recorded exactly these 3 groups: 625 + 248 + 743 params). The
  frozen-by-no-grad **vj_encoder sits in the base group** (its `requires_grad` stays True): wd
  `trainer.optimizer.weight_decay` = 1e-8 — not `trainer.weight_decay: 0.0` — and under DeepSpeed its zero
  gradients exist, so the decay applies every step (upstream fixed this later in #510). betas (0.9, 0.95),
  eps 1e-8. Scheduler: transformers `cosine_with_min_lr`, warmup 5000, total (`max_train_steps`) 30000,
  min_lr 1e-6 (floor factor 1e-6 / base = 1/30, see above). LIBERO FT: per_device_batch_size 32 x 8 ranks
  (`run_vlajepa_libero_ft.sh`: `--num_processes 8`) = global 256, grad accum 1, `save_interval` 10000, no
  gradient checkpointing (the flag is never read), from the Pretrain ckpt.
  Clip `accelerator.clip_grad_norm_` 1.0 (DeepSpeed engine's). Seed: `set_seed(42 + rank)` after model init.
- **Trainer quirks**: whole forward under trainer-level bf16 autocast (nested with the framework's own); every
  `eval_interval=100` steps rank 0 consumes one extra training batch for an MAE probe (`eval_action_model`) —
  **rank 0's data stream shifts by one batch every 100 steps**; `optimizer.zero_grad()` at step start; ckpt =
  `accelerator.get_state_dict` → single `steps_N_pytorch_model.pt` (matches the release).
- **Data**: gr00t_lerobot loader (`lerobot_datasets.py`), mix `libero_all` (object/goal/spatial/10 no_noops 1.0.0,
  weight 1.0 each, robot `libero_franka`), `delete_pause_frame=True`, action_horizon 7, video_horizon =
  `vj2_model.num_frames` = 8, with_state, `dispatch_batches=False`, collate = identity (list of dicts).
  `Libero4in1DataConfig`: videos [primary_image, wrist_image] (V=2); state 8 keys (x y z r p y pad gripper), **no
  state normalization**; action 7 keys, `min_max` on all but the gripper (raw). All of video/state/language take
  delta indices range(8), action range(7). Mixture `__getitem__` per sample: each view (T=8,H,W,C) →
  `cv2.resize` INTER_LINEAR to 256 per frame; `image` = PIL.fromarray(resized video[0]).resize((224,224)) (PIL
  default = bicubic) per view; `videos` = np.stack uint8 [V,8,256,256,3]; `lang` = language[0]; `action` = concat
  keys → astype(**float16**) [7,7]; `state` = concat keys astype(float16)[0:1] [1,8]. On any exception: retry up
  to 10x with `random.randint` fresh index.
- **Eval**: standard starVLA websocket client/server (`deployment/model_server/server_policy.py --use_bf16`,
  `examples/LIBERO/eval_libero.py`, 50 trials/task) — our starvla closed-loop parity machinery applies.
