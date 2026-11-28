# StarVLA infrastructure inventory (commit fcb00759, branch starVLA_dev, 2026-11-26)

Scope: config, trainer, LIBERO data, LIBERO recipe, LIBERO eval, quirks. Read-only source audit; nothing executed.
Paths are relative to the repo root `ref/starVLA/`. `[ext]` = behaviour of a third-party library, checked against a
locally cached copy of a **different** version (accelerate 1.11.0 / transformers 4.57.6 in `~/.cache/uv`), not the pinned
one (accelerate 1.5.2, transformers 4.57.0, deepspeed 0.16.9; `requirements.txt:1-2,23`). `[unverified]` = from memory of
the library, no source available locally.

Full git history is present (432 commits). The released LIBERO checkpoints date from 2025-10-29 (`a20d54f`
"[bench] add ckpt and readme for LIBERO"); a lot changed since. Section 7 lists the differences between that time and HEAD
that matter for reproduction.

---------------------------------------------------------------------------------------------------------------------

## 1. Config system

### 1.1 Entry, merge order
`starVLA/training/train_starvla.py:498-528`:
1. `OmegaConf.load(--config_yaml)` (default is the OXE yaml, :503).
2. Unknown CLI args → `normalize_dotlist_args` (`trainer_utils/trainer_tools.py:31-54`): `--a.b v` → `a.b=v`;
   `--a.b=v` is kept; **`--flag` with the next token starting with `--` (or at the end) → `flag=true`**; bare values that
   don't follow a flag are dropped silently. Then `OmegaConf.from_dotlist` (values parsed YAML-style, so `true`→bool and
   `1e-5`→float) and `OmegaConf.merge(yaml, cli)` (:510-511).
3. `apply_config_compat(cfg)` (:516; `model/framework/share_tools.py:418-524`).
4. `cfg.config_yaml = path` (:519); `is_debug` → debugpy on rank 0, port 10092 (:521-526).
5. `main`: `wrap_config(cfg)` → `AccessTrackedConfig` (:472), `cfg.output_dir = run_root_dir/run_id` (:80), then
   `build_framework(cfg)` (:476), data (:477), optimizer (:478), trainer (:480-490).

### 1.2 apply_config_compat (`share_tools.py:418-524`), idempotent, CONFIG_VERSION "0.21" (:415)
Acts only on `framework.action_model`:
- `action_horizon` ↔ `future_action_window_size`: whichever is missing is derived (`ah = fw+1`); if they disagree,
  `action_horizon` wins and fw is rewritten (warning, or raise if strict) (:465-487).
- `diffusion_model_cfg.output_dim` ← `action_model.hidden_size` if missing (:494-495).
- `diffusion_model_cfg.cross_attention_dim` ← `framework.qwenvl.vl_hidden_dim` if missing (:497-500).
- `action_hidden_dim` ← `hidden_size` if missing (:504-507).
- `past_action_window_size` ← 0 if missing (:510-511).
- stamps `version_id="0.21"` (:514-522).
It also runs on every checkpoint load (`read_mode_config`, :386-388; legacy JSON path :341-346).

### 1.3 Framework selection
- Registry: `Registry` (`model/tools.py:136-164`). `register(key)` **silently overwrites** a duplicate key (:145-148).
  `FRAMEWORK_REGISTRY = Registry("frameworks")` (:164).
- `build_framework(cfg)` (`base_framework.py:85-119`): requires `cfg.framework.name` (:93-94); lazily imports every
  module in `model/framework/` and its sub-packages, skipping `_`-prefixed names (:60-82); then
  `FRAMEWORK_REGISTRY[name](cfg)` (:118-119).
- Registered names (grep `@FRAMEWORK_REGISTRY.register`): QwenOFT, QwenPI + alias QwenFM (`QwenPI.py:107-108`), QwenPI_v3,
  QwenGR00T, QwenFast, QwenAdapter, QwenDual, QwenDiscreteDiffusion, LangForce, InternVLA-M1, ABot_M0, CosmosGR00T, EgoVLA,
  PI0/Pi0, PI05/Pi05, Gemma4GR00T, Gemma4PI, MiniCPMGR00T, MiniCPMPI, MiniCPMRobotManip, WM4A {Wan,CosmoPredict2}×{OFT,GR00T,PI},
  VM4A ACT, DiffusionPolicy.
- Defaults: each framework defines a `@dataclass <X>DefaultConfig` and calls
  `self.config = merge_framework_config(Default, config)` (`share_tools.py:186-258`): `OmegaConf.merge(defaults, yaml.framework)`.
  YAML wins, extra YAML keys are kept, and only `cfg.framework` is touched. It rewrites the underlying DictConfig and patches
  the AccessTracked child cache (:232-248). Because compat runs **before** this merge, compat-derived keys
  (`future_action_window_size`, etc.) count as "YAML" and beat the dataclass defaults.
- Backbone selection is by **substring of `framework.qwenvl.base_vlm`** (`model/modules/vlm/__init__.py:1-44`), checked in
  this order: "Qwen2.5-VL" (or "nora") → QWen2_5; "Qwen3-VL" → QWen3; "Qwen3.5" → QWen3_5; gemma-4/gemma4; molmo2;
  minicpm-v; florence; cosmos-reason2; egovla/ego_vla/vila; otherwise NotImplementedError. The match runs against the
  whole path, so parent directory names count too.
- Per-framework default dataclasses (the LIBERO-relevant ones):
  - QwenOFT (`QwenOFT.py:65-101`): name; qwenvl{base_vlm "./playground/Pretrained_models/Qwen3-VL-4B-Instruct-Action",
    attn_implementation flash_attention_2}; action_model{action_model_type MLP, action_dim 7, action_hidden_dim 2560
    (overwritten at runtime by the VLM hidden size, :134), future_action_window_size 8, past_action_window_size 0}.
  - QwenPI (`QwenPI.py:42-104`): qwenvl{base_vlm Qwen3-VL-4B-Instruct, attn fa2, vl_hidden_dim 2048, num_vl_layers 36};
    action_model{LayerwiseFM, action_dim 7, state_dim 7, action_horizon 16, repeated_diffusion_steps 2,
    num_inference_timesteps 4, add_pos_embed True, max_seq_len 1024, num_target_vision_tokens 32, noise_beta_alpha 1.5,
    noise_beta_beta 1.0, noise_s 0.999, num_timestep_buckets 1000, diffusion_model_cfg{dropout .2, final_dropout True,
    interleave_self_attention True, norm_type ada_norm, positional_embeddings None, attention_head_dim 64}}.
  - QwenGR00T (`QwenGR00T.py:47-120`): qwenvl{.., vl_hidden_dim 2048}; action_model{DiT-B, action_hidden_dim 1024,
    hidden_size 1024, add_pos_embed, max_seq_len 1024, action_dim 7, state_dim 7, action_horizon 8,
    repeated_diffusion_steps 8, beta 1.5/1.0, noise_s .999, buckets 1000, num_inference_timesteps 4,
    num_target_vision_tokens 32, diffusion_model_cfg{cross_attention_dim 2048, dropout .2, final_dropout, interleave True,
    ada_norm, num_layers 16, output_dim 1024, positional_embeddings None}}.
  - QwenFast (`QwenFast.py:47-81`): base_vlm "...-Action"; action_model{FAST, action_dim 7, future_action_window_size 15, past 0}.
  - QwenPI_v3 (`QwenPI_v3.py:79-139`): like QwenPI, but diffusion_model_cfg{action_dit_hidden_dim 1024,
    **interleave_self_attention False**, ...}.
  - LayerwiseFM switch: `use_canonical_forward` (deprecated alias) overrides `interleave_self_attention`
    (`modules/action_model/flow_matching_head/cross_attention_dit.py:211-225`).

### 1.4 AccessTrackedConfig (`trainer_utils/config_tracker.py`)
- Wraps OmegaConf. Every `__getattr__`/`get`/`in`/`keys`/`items`/`__iter__` marks the key as accessed (:35-184). A missing
  attribute raises AttributeError, so `getattr(cfg.x, "k", default)` and `hasattr` work (:40-44).
- **Monkey-patches OmegaConf globally** (to_container/save/to_yaml/is_config; merge is defined but not assigned) (:544-548).
- Saved artifacts: `config.full.yaml` (everything, resolved) at start (`train_starvla.py:215-222`); `config.yaml` = **only the
  leaf keys that were accessed**, with current (post-merge) values, `use_original_values=False` (:224-227), rewritten at every
  checkpoint (:297-301). Inference reads `config.yaml`, never `config.full.yaml` (`share_tools.py:378`). So a key that was
  never read in training is absent at eval, and the framework dataclass default applies at eval.

### 1.5 Key schema as consumed by `train_starvla.py` + lerobot loader + Qwen VLM interfaces
Top level: `run_id`, `run_root_dir` (:80), `seed` (:144, default rank+3047 if absent), `wandb_project`, `wandb_entity`
(:192-198), `is_debug` (:521), `version_id` (compat), plus `output_dir` and `config_yaml` written by the code.

`framework.*`: `name`; `qwenvl.base_vlm` (backbone dispatch + HF load, `QWen3.py:50-66`); `qwenvl.attn_implementation`
(see the dead-key note below); `qwenvl.vl_hidden_dim` (compat + heads); everything under `action_model.*` is per framework
(1.3).

`datasets.vla_data.*` (read sites):
| key | default | site |
|---|---|---|
| dataset_py | – (must be `lerobot_datasets` for LIBERO) | train_starvla.py:93, dataloader/__init__.py:38 |
| data_root_dir, data_mix | – | lerobot_datasets.py:88-91 |
| per_device_batch_size | – | dataloader/__init__.py:49 |
| num_workers | 4 | dataloader/__init__.py:47 |
| pin_memory | True | :52 |
| persistent_workers | True (only if workers>0) | :55-56 |
| prefetch_factor | 2 | :57 |
| balance_dataset_weights / balance_trajectory_weights | False / False | :44-45 |
| video_backend | "decord" (data_cfg given) | lerobot_datasets.py:50 |
| delete_pause_frame | False | lerobot_datasets.py:90 (only enters steps cache key) |
| lerobot_version | "v2.0" | datasets.py:599 |
| action_mode (abs/delta/rel; unknown→abs) | "abs" | datasets.py:124-132, 813, 1211 |
| action_mode_apply_keys, action_mode_state_map | None, {} | datasets.py:824-829, 1219-1225 |
| drop_incomplete_action_chunks | False | datasets.py:2228-2232 |
| image_size | 224 (int or [w,h]) | datasets.py:1393-1399 |
| state_action_dtype | **"float16"** | datasets.py:1381-1391 |
| include_state | False (string "False" also counts as false) | datasets.py:1420 |
| CoT_prompt | absent → raw instruction | QWen3.py:126-130, QWen2_5.py:253-255, QWen3_5.py:133-135 |
| obs_image_size | None; used only in `predict_action` (eval resize) | QwenPI.py:273-275, QwenGR00T.py:245-247 |

`trainer.*` (read sites): `max_train_steps` (:123,345,350,381), `num_warmup_steps` (:122), `save_interval` (:378),
`eval_interval` (:371), `logging_frequency` (:308), `learning_rate.{base,<module path>...}` (:106; trainer_tools.py:105-146),
`lr_scheduler_type`, `scheduler_specific_kwargs` (:118-125), `optimizer.{betas,eps,weight_decay}` (:107-109),
`gradient_clipping` (:427-428), `freeze_modules` (:155-160; trainer_tools.py:108-111), `pretrained_checkpoint`,
`reload_modules`, `is_resume` (:234-256), `save_format` "pt"|"safetensors" (default "pt", :279).
QwenPI_v3 reads **`trainer.repeated_diffusion_steps`** (default 16) (`QwenPI_v3.py:316`).

### 1.6 Dead / misleading keys (for train_starvla.py + Qwen frameworks)
- `trainer.gradient_accumulation_steps`: never read. GA is taken from the DeepSpeed json (`ds_config.yaml:10`, =1);
  accelerate syncs its GA from the DS value at prepare [ext: accelerator.py:2125-2140].
- `trainer.max_grad_norm`, `trainer.weight_decay` (the top-level one; `trainer.optimizer.weight_decay` is the one used),
  `trainer.optimizer.name` (always AdamW, :104), `trainer.loss_scale` (used only by cotrain/starvlm trainers),
  `trainer.gradient_checkpointing` (read only by MiniCPMRobotManip, `MiniCPMRobotManip.py:86`).
- `trainer.gradient_clipping` is read, but under DeepSpeed `accelerator.clip_grad_norm_` does not clip (it returns the DS
  grad norm) [ext: accelerator.py:2872-2876]. Actual clipping = `ds_config.yaml:21` "gradient_clipping": 1.0. Setting the
  trainer key to null does **not** disable clipping under DS.
- `datasets.vla_data.action_type`, `sequential_step_sampling`, `load_all_data_for_training`: never read (grep).
- `datasets.vlm_data.*`: unused by `train_starvla.py` (only `vla_data` is built, :93).
- `framework.qwenvl.attn_implementation` for **Qwen3-VL**: overwritten to `"sdpa"` unconditionally (`QWen3.py:53`, added
  2026-05-19 in b6ab70e). Qwen2.5-VL and Qwen3.5 honour it (fa2 → sdpa fallback only if flash_attn is missing;
  `QWen2_5.py:82-93`, `QWen3_5.py:60-71`).
- `framework.action_model.repeated_diffusion_steps` for **QwenPI**: read and then overwritten with a hard-coded 2
  (`QwenPI.py:219-224`); QwenPI_v3 reads a trainer key instead (above).
- `framework.reduce_in_full_precision`, `framework.dino` (in the starVLA/config copy of the yaml): unused (commented out in
  QwenGR00T, `QwenGR00T.py:71-75,122-123`).
- `--trainer.vla_data.video_backend` in `run_libero_train.sh:45`: wrong path, dead (the yaml's
  `datasets.vla_data.video_backend: torchvision_av` is what takes effect).
- `predict_action` kwargs `use_ddim`, `num_ddim_steps`, `do_sample` from the trainer (:390-392) and the LIBERO client
  (`model2libero_interface.py:132-138`): swallowed by `**kwargs` in QwenPI/QwenOFT (`QwenPI.py:248-252`, `QwenOFT.py:231-235`).

---------------------------------------------------------------------------------------------------------------------

## 2. Training loop (`starVLA/training/train_starvla.py`)

- **Accelerator built at import**: `Accelerator(deepspeed_plugin=DeepSpeedPlugin())` unless `STARVLA_DISABLE_DEEPSPEED=1`
  (:50-51). DeepSpeedPlugin() picks up the DS json from `accelerate launch --config_file
  starVLA/config/deepseeds/deepspeed_zero2.yaml` → `deepspeed_config_file: ./starVLA/config/deepseeds/ds_config.yaml`
  (`deepspeed_zero2.yaml:3-7`). `TOKENIZERS_PARALLELISM=false` (:68).
- **DeepSpeed json** (`ds_config.yaml`, unchanged since 2025-10-09): bf16 enabled, fp16 off; micro-batch / train batch
  "auto"; GA 1; ZeRO stage 2 (allgather_partitions, allgather_bucket 5e8, reduce_scatter, reduce_bucket 5e8,
  **overlap_comm true**, contiguous_gradients, no offload); gradient_clipping 1.0; steps_per_print 10.
  (zero3 json `zero3.yaml` is "auto" everywhere and not used by LIBERO.)
- Order in `main` (:469-490): wrap cfg → mkdir → **build_framework (model init) → build dataloader → optimizer/scheduler →
  `prepare_training` → seeding**. So `set_seed(cfg.seed + rank)` (:143-145, accelerate `set_seed`: python/numpy/torch/cuda)
  runs **after** the model weights are initialised and after the dataset is built. The random init of new heads is
  therefore unseeded. DeepSpeed broadcasts rank-0 params, so ranks agree with each other, but runs don't [unverified for
  DS 0.16.9].
- `prepare_training` (:142-170): seed → save config snapshots → checkpoint load (resume / pretrained) → LR fast-forward →
  `freeze_backbones` → `accelerator.prepare(model, optimizer, dataloader)` (the scheduler is NOT prepared) → wandb
  (best-effort, followed by a barrier, :180-206).
- **Optimizer** (local function shadows the imported one, :101-127): `torch.optim.AdamW(param_groups,
  lr=learning_rate.base, betas=optimizer.betas, weight_decay=optimizer.weight_decay, eps=optimizer.eps, fused=True)`.
  Weight decay applies to every param (no bias/norm exclusion).
- **Per-module LR** (`trainer_tools.py:92-148`): for each `learning_rate` key except `base`, resolve the dotted attribute
  path on the model; the group gets that module's non-frozen params; groups are built in YAML key order, then a final
  `base` group holds the remaining params. A missing path builds a `ReferenceError` without raising, so it is skipped
  silently (:140-141). Frozen params come from `freeze_modules` parsed the same way (only if it is a str, :108-111).
- **Scheduler**: `transformers.get_scheduler(lr_scheduler_type, num_warmup_steps, num_training_steps=max_train_steps,
  scheduler_specific_kwargs)` (:118-125). For `cosine_with_min_lr` with `min_lr`, transformers converts it to
  `min_lr_rate = min_lr / optimizer.defaults["lr"]` (= min_lr / **base** lr) and applies that **ratio to every group**
  [ext: transformers 4.57.6 optimization.py:373]. With base 2.5e-5 and min_lr 1e-6 the ratio is 0.04, so the floors are
  4e-7 (VLM), 4e-6 (action_model), 1e-6 (base). Linear warmup starts from factor 0, so **the first optimizer step has
  lr=0** but still updates the Adam moments (transformers 4.57.6 :324-332). Scheduler steps only when `sync_gradients`
  (:436-437, fix #210 of 2026-04-09).
- **Step** (:415-441): `with accelerator.accumulate(model): optimizer.zero_grad(); with autocast(cuda, bf16):
  loss = model.forward(batch)["action_loss"]; accelerator.backward(loss); clip_grad_norm_ (no-op under DS);
  optimizer.step(); scheduler.step() if sync`.
  - #395 (zero_grad inside accumulate) **is still there in the text (:418) but has no effect**: under DS the optimizer
    wrapper's `zero_grad`/`step` are `pass` and DS does backward+step itself [ext: utils/deepspeed.py:308-312]. Without DS,
    `AcceleratedOptimizer.zero_grad` only zeroes when `sync_gradients` [ext: optimizer.py:112-118]. GA is 1 in any case.
  - Precision: DS bf16 casts the whole module to bf16 (fp32 master copies live in the ZeRO optimizer) [unverified,
    DS 0.16.9 engine]. On top of that there is an outer autocast bf16 (:420), and the frameworks open nested
    `autocast(cuda, float32)` regions around the action head (e.g. `QwenPI.py:212`, `QwenGR00T.py:193`). The VLM is loaded
    in bf16 (`QWen3.py:60-65`). Action targets are cast to the hidden dtype, i.e. **bf16**, after the dataset already
    rounded them to fp16 (`QwenPI.py:214-217`).
  - Loss logging: rank-0 local loss of the last micro-batch, every `logging_frequency` (:305-320). Metrics include an
    `epoch` value = steps / len(dataloader).
- **In-loop "eval"** (:371-372, 386-404): whenever `completed_steps % eval_interval == 0`, it **pulls one more batch from
  the training iterator** (so that batch is never trained on, and the data stream shifts) and calls `predict_action` on
  every rank (this consumes torch RNG for FM/diffusion noise). The MSE is computed on rank 0. Then a barrier. The check
  runs once per loop iteration, so with GA>1 it would fire on every micro-step of a matching step.
- Freezing (`trainer_tools.py:192-234`): only if `freeze_modules` is a **str**. Comma-separated attribute paths, and every
  param under each path gets `requires_grad=False`. Applied after the optimizer is built (that is consistent, because
  `build_param_lr_groups` excludes the same paths).
- Data loop: `_get_next_batch` restarts the iterator on StopIteration (:326-338), and `_reset_dataloader` calls
  `dataloader.sampler.set_epoch` if it exists (`trainer_tools.py:335-345`). After prepare, the underlying sampler is a
  SequentialSampler, which has no set_epoch, so that call does nothing. accelerate's `DataLoaderShard.__iter__` calls
  `self.set_epoch(self.iteration)` → `dataset.set_epoch(epoch)` on the **main-process** dataset only [ext:
  data_loader.py:603-620 and `__iter__`]. See 3.6.
- **Checkpoint** (:276-303): rank 0 only, `accelerator.get_state_dict(model)` (ZeRO-2 → `unwrap(model).state_dict()`, so
  **bf16 tensors**, no fp32 master weights) [ext: accelerator.py:3908-3911]. Written to
  `<run>/checkpoints/steps_{N}_pytorch_model.pt` (torch.save) or `steps_{N}_model.safetensors`, plus a `summary.jsonl` line
  and the `config.yaml` refresh. Final: `<run>/final_model/pytorch_model.pt` (:443-458). **No optimizer, scheduler, RNG,
  dataloader or DS state is saved.** `dataset_statistics.json` is written once at dataloader build by rank 0
  (`dataloader/__init__.py:63-65`). The run dir also gets a copy of the launch script (`run_libero_train.sh:30`).
- **Resume** (:229-269): `trainer.is_resume=true` → latest `steps_N_*` by regex (`trainer_tools.py:506-539`) → weights loaded
  with **strict=False** (:298-299) → `completed_steps=N` → scheduler fast-forwarded N times (:261-269). Adam state is
  fresh, data restarts at index 0 / epoch 0, RNG is reseeded identically. `pretrained_checkpoint` (+ optional
  `reload_modules`, strict per sub-module) is a warm start at step 0.
- `from_pretrained` (`base_framework.py:254-321`): ckpt → `parents[1]` / `config.yaml` + `dataset_statistics.json`
  (`share_tools.py:369-399`) → compat → optional dotlist overrides (`merge_config_overrides`, :27-57) →
  `trainer.pretrained_checkpoint=None` → `build_framework` (this **re-loads the base VLM from `base_vlm`**, so the base
  weights must exist at that path) → `load_state_dict(strict=True)`.

---------------------------------------------------------------------------------------------------------------------

## 3. LIBERO data

### 3.1 Prep (`examples/simBenchmarks/LIBERO/data_preparation.sh`)
`pip install huggingface-hub==0.35.3` (:20); `hf download` of IPEC-COMMUNITY/libero_{spatial,object,goal,10}_no_noops_1.0.0_lerobot
(:22-29, LeRobot v2.0, mp4 video), plus StarVLA/LLaVA-OneVision-COCO (VLM co-train only, :31-32). Symlinks to
`playground/Datasets/LEROBOT_LIBERO_DATA` (:35). **Copies `train_files/modality.json` into each `<suite>/meta/`** (:39-42).
modality.json: state x,y,z,roll,pitch,yaw,pad,gripper = cols 0..7 of `observation.state`; action x..yaw,gripper = cols 0..6
of `action`; video primary_image ← `observation.images.image`, wrist_image ← `observation.images.wrist_image`; annotation
`human.action.task_description` ← `task_index`. Default metadata: absolute=True, dtype float64, original_key
`observation.state` / `action` (`gr00t_lerobot/schema.py:65-98`).
No revision pin on the HF datasets.

### 3.2 Registry / mixture
- `gr00t_lerobot/registry.py:89-148`: on first import, every `examples/**/train_files/data_registry/data_config.py` is
  executed (sorted path order) and its `ROBOT_TYPE_CONFIG_MAP`, `DATASET_NAMED_MIXTURES` and legacy tag map are `.update()`d
  over the base dicts. Later files win. Static check: no other bench redefines `libero_all`/`libero_franka`, so the LIBERO
  bench file is authoritative. Note that it **differs from the base** `gr00t_lerobot/data_config.py:472-474`
  (base: state_indices = range(-16,0)).
- `examples/simBenchmarks/LIBERO/train_files/data_registry/data_config.py`: `Libero4in1DataConfig` (:12-64), embodiment
  FRANKA, video keys [primary_image, wrist_image] (this order is the image order), observation_indices [0],
  **action_indices range(8)** (chunk of 8 = t..t+7), state_indices [0]. Transforms: `StateActionToTensor(actions)` →
  `StateActionTransform(actions, min_max for x,y,z,roll,pitch,yaw)`; **gripper is not normalised** (raw value passes
  through). `openpi_libero_franka` uses q99 for state and all 7 action dims (:67-96).
  Mixture `libero_all` = (object, goal, spatial, 10), weight 1.0 each, robot type libero_franka (:118-124).
- `get_vla_dataset` (`dataloader/lerobot_datasets.py:77-115`): dedups (name, robot_type), builds a `LeRobotSingleDataset`
  per entry, then `LeRobotMixtureDataset(mode="train", seed=42 **hard-coded default, not cfg.seed**, :82)`.

### 3.3 Sampling order and RNG
- DataLoader: map-style, **no sampler / no shuffle** (SequentialSampler), `batch_size=per_device_batch_size`,
  `collate_fn = identity list` (`dataloader/__init__.py:48-62`, `lerobot_datasets.py:21-22`), num_workers 4,
  persistent_workers True, prefetch 2, pin_memory True. `dispatch_batches=False` (`train_starvla.py:95`). After
  `accelerator.prepare`, this becomes BatchSamplerShard: rank r gets global batches r, r+W, ... of consecutive indices
  [16b, 16b+15], and `even_batches` wraps the tail [ext].
- `len(mixture)` = max over the "primary" datasets (weight == 1.0) of `len_i / w_i`, with w normalised to sum 1
  (`datasets.py:2478-2541`, 2328). For libero_all, w=0.25 each, so len = 4 × max_i len_i, where len_i = number of
  `all_steps` frames (`datasets.py:1352-1358`).
- `__getitem__(index)` ignores index order semantics: `sample_step` seeds `np.random.default_rng(safe_hash((epoch, index,
  42)))`, where `safe_hash` = sha256(repr(tuple)) & (2^128-1) (`datasets.py:2042-2050, 2386-2411`). It then draws:
  dataset ~ Categorical(0.25 each, `balance_dataset_weights=False`) → trajectory uniform (`balance_trajectory_weights=False`;
  `trajectory_sampling_weights` = 1/n_traj, :2296-2325) → base step `rng.choice(traj_len)` (any frame, including the last
  7, because `drop_incomplete_action_chunks=False`). So the suites are equally weighted, and frames of short episodes are
  over-sampled.
- Trajectory ids/lengths come from `meta/episodes.jsonl` (`datasets.py:899-912`), so **trajectories that `_get_all_steps`
  skipped (empty language / read error) are still sampled**. The skip only changes `len`.
- `all_steps` is cached in `<dataset>/meta/steps_data_index.pkl` (rank 0 builds it, then a barrier). The cached
  `config_key` is **never compared**, so the cache can go stale (`datasets.py:974-1030`).

### 3.4 Per-sample pipeline
1. `get_step_data` (`datasets.py:1438-1473`): reads the episode parquet **every call** (`curr_traj_id` is never set, so
   the cache at :1479 never hits); for each modality key:
   - video (`:1619-1706`): frame index = clamp(base+delta, 0, len-1); timestamp = parquet `timestamp[idx]`;
     `get_frames_by_timestamps(..., "torchvision_av")` (`video.py:241-294`): `torchvision.set_video_backend("pyav")`,
     `VideoReader.seek(ts, keyframes_only=True)`, scan forward and keep the frame with the minimal |pts−ts|, stopping when
     the distance grows. Output is HWC uint8. Needs `torchvision.io.VideoReader` (torchvision 0.21 pinned,
     `requirements.txt:7`).
   - state/action (`:1708-1764`): `np.stack(parquet[col])[:, start:end]`, then `retrieve_data_and_pad` (`:1544-1589`)
     into a **float64** `np.zeros` buffer. Out-of-range indices are padded with the first/last row (absolute=True), so a
     chunk past the episode end **repeats the last action**.
   - language (`:1766-1813`): `task_index` at the clamped step → `tasks.jsonl` → task string.
   - `_apply_action_mode` (:1238-1277): no-op for abs.
2. transforms: `StateActionToTensor` (`transform/state_action.py:250-261`) → torch float64; `Normalizer.forward`
   min_max (`:154-174`): `2*(x-min)/(max-min)-1`, computed in float64 with float32-rounded stats (`torch.tensor(list)` →
   fp32, then `.to(x.dtype)`, :105-106,156-157). **No clamp**; dims with min==max are set to 0. (q99 clamps to ±2.2, :135.)
3. `_pack_sample` (`datasets.py:1379-1436`): each video key takes frame `[0]` → `Image.fromarray(...).resize((224,224))`
   with the **PIL default filter = BICUBIC** (Pillow docstring checked locally). Action keys are concatenated in key order →
   `.astype(float16)` (**fp16 rounding of the normalised targets**). Output dict {action [8,7] fp16, image [PIL primary,
   PIL wrist], lang str, robot_tag "franka"}, plus `state` only if include_state.
4. Model side (outside this note's scope; noted because it is part of the sample transform): the instruction is wrapped by
   `CoT_prompt` when that key exists (`QWen3.py:126-130`). The LIBERO yaml sets it to "Your task is {instruction}. To
   identify the key objects for your task. Locate their bounding boxes in [x1,y1,x2,y2] format." The chat template uses
   `add_generation_prompt=True` and left padding (`QWen3.py:66-67,142-144`).
- No augmentation anywhere in the LIBERO pipeline (no crop, no color jitter).

### 3.5 Normalization statistics
- Per dataset: `meta/stats_gr00t.json` (`datasets.py:65`), format v2 `{__format_version: 2, __cache_config: {mode},
  statistics}` (:215-225). Computed on rank 0 by concatenating **all** parquet files (except any named
  `episode_033675.parquet`, :833-836) and taking per column mean/std/min/max/q01/q99 in float32 with `np.quantile` default
  linear interpolation (:76-121). A stale or legacy cache is **deleted** and recomputed (:170-212). The cache is written
  into the dataset directory.
- Merging (`update_metadata`, :2700-2735, `percentile_mixing_method="min_max"` default, :2194-2196): per embodiment tag,
  min=min of mins, max=max of maxes, q01=min, q99=max, mean=weighted mean (w=0.25), std from pooled second moments
  (:2544-2651). These **merged** stats are bound into every dataset's transforms, so training normalisation uses the
  4-suite global min/max.
- Saved: `<run>/dataset_statistics.json` = `{ "franka": { action: {mean,std,max,min,q01,q99 (flattened in key order),
  mask}, state: {...}, num_transitions, num_trajectories } }` (:2737-2846). `mask` is False only for "binary"-mode keys
  (:2118-2160), so it is all True for LIBERO, gripper included.

### 3.6 Failure retries, epoch replay
- `__getitem__` (`datasets.py:2415-2476`): up to 200 re-samples while the video file is missing, then up to 10 retries on
  any exception. Both pick a new index with **python `random.randint`** inside the worker (seeded per worker by the torch
  DataLoader from the main-process torch RNG, i.e. from set_seed(42+rank)). After 10 failures it re-raises. `gc.collect()`
  every 1000 items.
- **Epoch replay**: sampling depends only on (epoch, index, 42). Each `__iter__` calls `dataset.set_epoch(iteration)` on the
  main process only [ext]. With `persistent_workers=True` (default since #399, 2026-06-25) the worker copies keep
  `epoch=0`, so **every epoch replays exactly the same sample sequence**. In the release-era code (num_workers=4,
  non-persistent; 870fbbd `dataloader/__init__.py`) workers were re-forked each epoch and saw the new epoch.
  `TrainerUtils._reset_dataloader`'s own set_epoch is a no-op (3.3).

---------------------------------------------------------------------------------------------------------------------

## 4. LIBERO recipe (HEAD)

`examples/simBenchmarks/LIBERO/train_files/run_libero_train.sh` + `starvla_cotrain_libero.yaml`:
- Launch: `accelerate launch --config_file starVLA/config/deepseeds/deepspeed_zero2.yaml --num_processes ${NUM_PROCESSES:-#GPUs}`
  (:33-37); single node (the multi-node variant is commented out, :59-75). NCCL env (:3-10): SOCKET_IFNAME=bond0,
  IB_HCA=mlx5_2,mlx5_3, BLOCKING_WAIT=1, ASYNC_ERROR_HANDLING=1, NCCL_TIMEOUT=10000, SOCKET_TIMEOUT_MS=360000.
- Overrides: framework.name **QwenPI** (:13); base_vlm **playground/Pretrained_models/Qwen3.5-0.8B** (:15, so the QWen3_5
  interface); data_mix libero_all; per_device_batch_size 16; max_train_steps **80000**; save_interval 10000;
  logging_frequency 100; eval_interval 100; wandb_project starVLA_Libero; run_id 1229_libero4in1_qwen3oft (the name says
  OFT but the framework is QwenPI).
- **`--trainer.freeze_modules ${freeze_module_list}` with an empty list → `trainer.freeze_modules=true` (bool)**
  (`normalize_dotlist_args`), so `freeze_backbones` and `build_param_lr_groups` ignore it and **nothing is frozen**, even
  though the yaml says `freeze_modules: 'qwen_vl_interface'` (yaml :57).
- Effective yaml values: seed 42; framework.qwenvl.attn_implementation fa2, vl_hidden_dim 2048 (both runtime-overridden /
  honoured as per 1.6); action_model{action_dim 7, state_dim 7, action_horizon 8}, so for QwenPI the action_horizon default
  16 is overridden to 8 and future_action_window_size=7 is derived; everything else comes from the QwenPI defaults.
  vla_data{dataset_py lerobot_datasets, data_root_dir, CoT_prompt (above), per_device_batch_size 16, video_backend
  torchvision_av}. trainer{num_warmup_steps 5000, lr base 2.5e-5 / qwen_vl_interface 1e-5 / action_model 1e-4,
  cosine_with_min_lr min_lr 1e-6, AdamW betas (0.9,0.95) eps 1e-8 wd 1e-8, gradient_clipping 1.0 (effective via DS)}.
  The yaml also says max_train_steps 100000 and save_interval 5000, but the script overrides both.
- Global batch = 16 × W × 1 (GA=1). With W=8 that is 128.
- Released models (from names/READMEs only; their `config.yaml` was not inspected): the HF collection StarVLA/bench-libero
  (`LIBERO/README.md:19-37`) has FAST/OFT/π/GR00T × Qwen2.5-VL/Qwen3-VL, "30K steps, 9.54 epochs", one policy for all 4
  suites. Named checkpoints: `StarVLA/Qwen3-VL-OFT-LIBERO-4in1` → QwenOFT, Qwen3-VL (ckpt steps_50000;
  `docs/starVLA_guideline.md:318-327`); `StarVLA/Qwen3-VL-PI-LIBERO-4in1` → QwenPI, ckpt steps_100000, needs
  `USE_CANONICAL_FORWARD=false`, 4 inference steps (`LIBERO/README.md:78-93`); `StarVLA/WM4A-Wan2d2-OFT-LIBERO-4in1`
  (`deployment/upload/push_model_to_hf.py:4`). The guideline says 8 GPUs and ~30K steps (`starVLA_guideline.md:267`).
  9.54 epochs at 30K steps implies ~3145 steps/epoch, which fits len≈4×max_suite_len with batch 128 (estimate only).
- Release-era script (870fbbd/a20d54f `examples/LIBERO/run_libero_train.sh`): QwenGR00T, 8 procs, bs 16,
  max_train_steps 100000, save 10000, eval_interval 1000, **lr.base 4e-5**, yaml `starVLA/config/training/starvla_cotrain_libero.yaml`
  (QwenGR00T, Qwen2.5-VL-3B default, freeze ''). `${base_vlm}` and `${libero_data_root}` were **undefined** in that script,
  so as published it would have produced `base_vlm=true` / `data_root_dir=true`. The authors therefore did not run the
  script as published, and the true per-model recipes are recoverable only from each HF ckpt's `config.yaml` /
  `config.full.yaml` and the copied `.sh` in the run dir.

---------------------------------------------------------------------------------------------------------------------

## 5. LIBERO eval

### 5.1 Processes and protocol
- Server (starVLA env): `eval_files/run_policy_server.sh`: `python deployment/model_server/server_policy.py --ckpt_path $CKPT
  --port ${PORT:-6694} [--use_bf16 if USE_BF16=1 (default)] [--config_override
  framework.action_model.diffusion_model_cfg.use_canonical_forward=$USE_CANONICAL_FORWARD]`, on CUDA_VISIBLE_DEVICES=$GPU_ID
  (:4-34). `USE_CANONICAL_FORWARD` must be "true" or "false" if set (:24-31); unset leaves the ckpt config unchanged.
- `server_policy.py`: `--seed` defaults to None → **no seeding** unless it is passed explicitly, and the launcher never
  passes it (:22-26, 85). With a seed, `set_seed_everywhere` seeds python/numpy/torch/cuda and sets cudnn.deterministic=True,
  benchmark=False (`seed_utils.py:11-22`). idle_timeout 1800 s (:86).
- `PolicyServerWrapper` (`policy_wrapper.py:56-197`): `baseframework.from_pretrained(ckpt, overrides)` → `.to(bf16)` if
  use_bf16 → `.to(cuda).eval()`. `action_chunk_size` = `action_horizon` (else fw+1) (:79-88). Handshake metadata = {env,
  ckpt_path, action_chunk_size, available_unnorm_keys, default_unnorm_key, training_data_mix, training_obs_image_size,
  eval_image_contract, action_keys, state_keys, seed} (:139-159; server :67-75).
- Transport: websockets, msgpack-numpy, compression off, max_size None (`tools/websocket_policy_server.py:42-86`). The
  first frame is the metadata. A request `{"type"?, "payload"?}` or flat dict → `policy.predict_action(**payload)`.
  The response is `{status, ok, type: "inference_result", request_id, data: {"actions": [B,T,D]}}` (:89-148). Client:
  `tools/websocket_policy_client.py:93-135` (ping_interval None, open_timeout 150); it only logs a warning on a
  size/count contract mismatch (:137-193).
- Client (LIBERO env): `eval_files/eval_libero.sh` → `eval_libero.py --args.pretrained-path $CKPT --args.host/port
  --args.task-suite-name ${TASK_SUITE_NAME:-libero_goal} --args.num-trials-per-task ${NUM_TRIALS_PER_TASK:-50}
  --args.video-out-path`. It sets LIBERO_CONFIG_PATH, MUJOCO_GL=egl, PYOPENGL_PLATFORM=egl (:21-37).

### 5.2 Episode loop (`eval_libero.py`)
- `np.random.seed(7)` (:50,66); per task: `OffScreenRenderEnv(bddl, camera_heights=256, camera_widths=256)` and
  `env.seed(7)` **once per task** (:20,111,241-252). 50 episodes per task, using the fixed `initial_states[episode_idx]`
  (:108,115-123), with `env.reset()` before `set_init_state`. 10 tasks per suite (`max_tasks=-1`).
- First `num_steps_wait=10` steps: dummy action `[0]*6+[-1]` (:19,41,139-142).
- max_steps: spatial 220, object 280, goal 300, libero_10 520, libero_90 400 (:78-89). The loop runs while
  `t < max_steps + 10`.
- Observation: agentview and wrist images **rotated 180° (`[::-1, ::-1]`)** (:145-146). The client sends only
  `image=[primary, wrist]` and `lang=task.language`. **State is computed but not sent** (:151-170).
- Success = `done` from `env.step`; break on success (:204-208). An mp4 replay is written per episode (:218-222).

### 5.3 Client preprocessing / chunking (`eval_files/model2libero_interface.py`)
- Resize to 224×224 with **PIL BILINEAR** (:116-128), whereas training used PIL BICUBIC 256→224 on video-decoded frames
  (3.4). Mismatch.
- A new inference runs when `step % action_chunk_size == 0` (or there is no cache) (:131), and the
  `step % chunk`-th action of the cached chunk is executed. With action_horizon 8, the policy is queried every 8 env steps
  and executes **open loop**. `AdaptiveEnsembler` is constructed (:74-79) but **never used** in `step`, so there is no
  action ensembling. Request: `{examples:[{image,lang}], unnorm_key, do_sample False, use_ddim True, num_ddim_steps 10}`
  (:132-138; the last three are ignored).
- The server un-normalises with `PolicyNormProcessor` (`deployment/model_server/policy_norm_processor.py:251-400`). It
  resolves robot_type from the **current code's** registry via the ckpt's `data_mix` (:46-94), rebuilds the training
  `ComposedModalityTransform` from `dataset_statistics.json` (per-key dims inferred, :97-235), then `unapply`. For LIBERO:
  min_max inverse `(x+1)/2*(max-min)+min` in float32 on x..yaw (`state_action.py:206-209`), **no clip**; the gripper
  passes through raw (not normalised in training).
- Client gripper (`eval_libero.py:23-27,185`): `g = 1 - 2*(v > 0.5)`, so a raw model output >0.5 ("open" in the dataset
  convention) maps to −1 (LIBERO open), otherwise +1 (close).
- Server-side framework `predict_action` (`QwenPI.py:247-295`): `to_pil_preserve` (no resize), an optional resize to
  `datasets.vla_data.obs_image_size` (absent in LIBERO configs), then the VLM, then the action head under
  `autocast(float32)`, under `inference_mode`.

### 5.4 Env versions
`install_libero.sh`: `pip install mujoco==3.2.3`, tyro matplotlib mediapy websockets msgpack, numpy==1.24.4 (:39-41); LIBERO
`git clone` of the **unpinned HEAD** of Lifelong-Robot-Learning/LIBERO, installed with `pip install -e .` (:45-53).
README recommends python 3.10 (`LIBERO/README.md:49-57`). robosuite is not pinned in this repo (it comes from whatever
LIBERO's packaging pulls) — not determined.

### 5.5 Env-var switches
`USE_CANONICAL_FORWARD` (server launcher; LayerwiseFM interleave mode), `USE_BF16`, `GPU_ID`, `PORT`, `CKPT`, `STARVLA_DIR`,
`STARVLA_PYTHON`; client `LIBERO_HOME` (required), `LIBERO_PYTHON`, `HOST`, `TASK_SUITE_NAME`, `NUM_TRIALS_PER_TASK`,
`MUJOCO_GL_VALUE`, `PYOPENGL_PLATFORM_VALUE`; `DEBUG` (debugpy, server port 10095 / client 10092). Training:
`STARVLA_DISABLE_DEEPSPEED`, `WANDB_MODE=disabled` / `WANDB_DISABLED`, `NUM_PROCESSES`, `RANK` (print gating),
`DEBUGPY_ENABLE` (loader `__main__`).

---------------------------------------------------------------------------------------------------------------------

## 6. Nondeterminism / quirks that a bit-exact reproduction must copy

Training:
1. Model init happens before `set_seed`, so new-head init is unseeded (2).
2. Per-rank seed = 42+rank (train_starvla.py:144). The dataset seed is the hard-coded 42 (lerobot_datasets.py:82), and the
   sample is a pure function of (epoch, global index, 42) via sha256 → `default_rng` → `choice(p)`, `choice(n)`,
   `choice(len)` (datasets.py:2391-2410). Global index → rank mapping = accelerate BatchSamplerShard (consecutive blocks of
   16, round-robin over ranks).
3. Epoch replay with persistent workers (3.6). The data stream is also shifted by the eval batch taken every
   `eval_interval` steps, and that eval consumes torch RNG (2).
4. Sampling is uniform over suites, then over trajectories, then over steps. Skipped trajectories are still sampled. The
   chunk tail is padded with repeats of the last action.
5. Frame choice = nearest pts after a keyframe seek (torchvision VideoReader/pyav, `video.py:241-294`), then the BICUBIC
   PIL resize to 224 (default filter).
6. Normalisation: merged 4-suite min/max (q's mixed by min/max), float32 stats applied in float64, no clamp, min==max → 0,
   gripper raw; then fp16 cast of targets (`state_action_dtype`), then bf16 cast in the model.
7. Stats from all parquet rows (float32, `np.quantile` linear), excluding `episode_033675.parquet`. Caches live in the
   dataset dir (`stats_gr00t.json`, `steps_data_index.pkl`) and can silently persist across code changes.
8. LR: warmup factor 0 at the first step (lr=0, but Adam moments update); the cosine floor min_lr/base is applied as a
   ratio to all groups; the scheduler is stepped outside accelerate; weight decay on every parameter; fused AdamW, wrapped
   by the DS ZeRO-2 optimizer (fp32 partitions).
9. DS ZeRO-2 bf16: module params in bf16, `overlap_comm`, reduce/allgather buckets 5e8, DS-internal clipping at 1.0
   (gradient-reduction dtype bf16 [unverified]). The outer autocast bf16 is combined with nested autocast-fp32 regions in
   the heads.
10. Qwen3-VL attention is forced to sdpa at HEAD (`QWen3.py:53`). Release-era Qwen3 checkpoints used the config value
    (flash_attention_2).
11. QwenPI repeated_diffusion_steps is hard-coded 2; QwenPI_v3 reads `trainer.repeated_diffusion_steps` (default 16).
12. CLI parsing: an empty value turns into `true` (freeze_modules); unparseable lone values are dropped.
13. Checkpoints are bf16 model weights only; `config.yaml` = accessed keys only; resume is weights-only (strict=False) plus
    a scheduler fast-forward.

Eval:
14. The server is unseeded by default, so FM noise differs per run (it matters for PI/GR00T, not for OFT/FAST greedy).
    With `--seed`, cudnn.deterministic is set.
15. 180° rotation; PIL BILINEAR resize to 224 on the client (training used BICUBIC). 2 images in order [agentview, wrist];
    no state.
16. Open-loop chunk of `action_horizon` steps, re-queried at `step % chunk == 0` (env steps after the 10 wait steps); no
    ensembling.
17. Un-normalisation without clip; gripper threshold on the raw output at 0.5 → {−1,+1}.
18. `env.seed(7)` once per task env (not per episode); fixed init states 0..49; 256×256 render; mujoco 3.2.3; LIBERO
    unpinned.
19. `USE_CANONICAL_FORWARD=false` is needed for the released Qwen3-VL-PI LIBERO ckpt (legacy all-cross LayerwiseFM). The
    `interleave_self_attention` default differs between QwenPI (True) and QwenPI_v3 (False).
20. `PolicyNormProcessor` resolves the DataConfig from the **current** registry by `data_mix` name, so a later edit of
    `Libero4in1DataConfig` silently changes how old checkpoints are un-normalised.

---------------------------------------------------------------------------------------------------------------------

## 7. Release-era (Oct-2025) vs HEAD differences relevant to released LIBERO checkpoints

- Sampling (870fbbd `datasets.py:1511-1533`): dataset ~ weights, then **step uniform over `dataset.all_steps`** (frame-uniform
  within a suite), not trajectory-then-step. Changed in 4afd55f (2026-05-02).
- `__getitem__` packed images with `.resize((224,224))` (BICUBIC default) and `action.astype(np.float16)`. That is the same
  as HEAD's defaults, but via a different code path (old :1561-1569).
- DataLoader: `num_workers=4`, not persistent, no pin_memory / prefetch override (870fbbd `dataloader/__init__.py`), so
  there was no epoch replay.
- Trainer at release: same seed placement (after model init), same zero_grad-in-accumulate, scheduler stepped every
  iteration (identical when GA=1), in-loop eval present (870fbbd `train_starvla.py:148-149,310-311,381-399`).
- Eval client at release (a20d54f `examples/LIBERO/model2libero_interface.py:82-168`): **cv2 INTER_AREA resize** to 224,
  normalised actions returned by the server, then client-side un-normalisation **with clip to [−1,1] and gripper
  thresholded at 0.5 on the normalised value before min/max rescale (mask all True)**; chunk = future_action_window_size+1;
  no ensembling. The current server-side, unclipped un-normalisation and BILINEAR resize came with #314 (2026-05-07) and
  #342 (2026-05-20).
- Qwen3 attention: FA2 honoured at release; sdpa forced since 2026-05-19.
- LayerwiseFM interleave fix #373 (2026-06-16) means old PI checkpoints need the legacy mode.
- DS json unchanged since 2025-10-09.

---------------------------------------------------------------------------------------------------------------------

## 8. Not determined
- Exact per-checkpoint training recipe (framework variant, base VLM size, lr, steps, GPU count, freeze) of each released
  LIBERO model: this needs their HF `config.yaml`/`config.full.yaml`/copied `.sh` (not fetched). The README's "30K steps"
  conflicts with the ckpt filenames steps_50000 / steps_100000.
- Exact library behaviour at the pinned versions (accelerate 1.5.2 set_epoch-in-`__iter__`, GA sync, clip under DS;
  DeepSpeed 0.16.9 bf16 module cast, grad-reduce dtype, param broadcast). Checked only against accelerate 1.11.0, or from
  memory.
- IPEC LIBERO dataset content: frame counts per suite, gripper action value convention (inferred 1=open / 0=close from the
  client comments), whether the frames are already 180°-rotated (inferred from the eval rotation), video codec/keyframe
  spacing (which affects nearest-pts decoding).
- The robosuite version / LIBERO commit used for the reported numbers.
- Model-internal processing (Qwen processor pixel limits, action-token handling for OFT/FAST with a non-"-Action" base
  VLM, head math): out of scope here.
