# Survey: general-purpose VLA training frameworks (Nov 2026)

Scope: LeRobot, openpi (JAX + PyTorch), StarVLA, VLA Foundry, Dexbotic, Isaac-GR00T, OpenVLA / OpenVLA-OFT / prismatic, plus 2026 additions: LingBot-VLA (Robbyant, Jan 2026), AlphaBrain (Apr 2026, starVLA fork), allenai/vla-evaluation-harness (Mar 2026, eval-only).

Method: shallow clones in `scratchpad/repos/<name>` (read-only, never installed/imported/run), code read with grep/sed, issues via `gh issue list/view`. Paths below are relative to each repo root. `[inferred]` = not verified end-to-end in code. Key claims were spot-checked a second time by the coordinator (marked (re-verified)).

Commit snapshots: lerobot 9e5ee985 (2026-11-04), openpi 215abfb (2026-08-24), starVLA 13d8ad4 (2026-10-31), dexbotic d8135fa (2026-10-22), Isaac-GR00T 7b304f9 (2026-11-04), vla-eval cc26084 (2026-11-03), AlphaBrain 604924b, vla_foundry (last push 2026-06-15), lingbot-vla (last push 2026-06-11), openvla (2025-03), openvla-oft (2025-09).

| Repo | URL | License | Stars (Nov 2026) | Last push | Framework |
|---|---|---|---|---|---|
| LeRobot | github.com/huggingface/lerobot | Apache-2.0 | 28.7k | 2026-11-05 | PyTorch |
| openpi | github.com/Physical-Intelligence/openpi | Apache-2.0 | 14.5k | 2026-08-24 | JAX (primary) + PyTorch port |
| Isaac-GR00T | github.com/NVIDIA/Isaac-GR00T | Apache-2.0 code; weights NVIDIA Open Model License | 8.3k | 2026-11-04 | PyTorch |
| OpenVLA / prismatic | github.com/openvla/openvla | MIT | 7.3k | 2025-03 (stale) | PyTorch |
| OpenVLA-OFT | github.com/moojink/openvla-oft | MIT | 1.4k | 2025-09 (stale) | PyTorch |
| StarVLA | github.com/starVLA/starVLA | MIT + nonstandard "keep upstream commits" attribution clause | 3.9k | 2026-10-31 | PyTorch |
| Dexbotic | github.com/dexmal/dexbotic | MIT | 3.2k | 2026-10-22 | PyTorch |
| LingBot-VLA | github.com/Robbyant/lingbot-vla | Apache-2.0 | 1.9k | 2026-06-11 | PyTorch (vendored VeOmni) |
| vla-eval harness | github.com/allenai/vla-evaluation-harness | Apache-2.0 | 0.67k | 2026-11-03 | eval only |
| VLA Foundry | github.com/TRI-ML/vla_foundry | MIT | 0.44k | 2026-06-15 | PyTorch |
| AlphaBrain | github.com/AlphaBrainGroup/AlphaBrain | MIT-like (copied starVLA clause) | 0.26k | 2026-10-22 | PyTorch |

Other 2026 search results that are model releases or small projects rather than general frameworks (not surveyed): HEX (humanoid), RLinf (RL infra, 5.6k stars, 2025), InternManip (2025, stale), robocurve/inspect-robots (eval).

---

## 0. Cross-repo comparison (key axes)

| Axis | LeRobot | openpi | GR00T (N1.7) | StarVLA | Dexbotic | VLA Foundry | LingBot-VLA | OpenVLA/OFT |
|---|---|---|---|---|---|---|---|---|
| Config | draccus dataclasses + CLI dotted overrides; `--policy.path` | tyro + frozen dataclasses, ~25 named TrainConfigs in `training/config.py` | tyro dataclasses; HF PretrainedConfig for model; Python-exec modality configs | OmegaConf YAML + dotlist + versioned compat migration; accessed-key tracker | Python "Exp" class inheritance (model × benchmark); no CLI | draccus + YAML presets (`!include`); `--resolve_configs` | HfArgumentParser-style YAML | draccus (prismatic); argv-sniffing constants (OFT) |
| Model registry | `register_subclass` + naming-convention lazy import of `modeling_*`/`processor_*`; plugin discovery | `ModelType` enum; one class for pi0/pi05 with flag | `MODEL_REGISTRY` config→pipeline; HF AutoModel | `FRAMEWORK_REGISTRY` decorator; one file per backbone×head; backbone by path substring | none (hand-listed; some HF Auto) | `@register_model` + `@register_batch_handler` | package-walk registry that swallows import errors | prismatic registries; draccus ChoiceRegistry |
| Backbone/head composition | per-policy monolith (pi0: layer-wise joint attn PaliGemma+Gemma expert; smolvla cross-attn) | Multi-expert shared attention (`gemma.Module(configs=[...])`), mask_ar cumsum masks, prefix KV cache | Qwen3-VL (Cosmos-Reason2-2B) truncated → vlln → DiT cross-attn (alternating text/image), per-embodiment MLPs | VLM + head classes (GR00T DiT, layerwise FM "PI", OFT MLP, FAST) composed in per-pair file | LLaVA-style base + per-model subclasses (pi0 MoT, CogACT DiT, OFT) | VLM → single action token (last-4-layer concat) → separate transformer head | pi0-style MoT Qwen2.5-VL-3B + Qwen2 expert, flex attention | Llama-2 token bins (OpenVLA); parallel decode + L1/diffusion head + FiLM (OFT) |
| Loss/schedule abstraction | shared `common/flow_matching.py` with explicit `FlowConvention`; forward+loss fused per policy | hard-coded Beta(1.5,1) + 10-step Euler inside model | hard-coded Beta; 4 Euler steps | Beta schedule copy-pasted per head | per model | DDPM / "flow" w/ integer timesteps; target hard-coded `noise-actions` | hard-coded Beta; MSE or L1 | CE / L1 / DDIM |
| Data format | LeRobot v3 (parquet+mp4 chunked); also streaming, Lance | LeRobot v2.1 (pinned) or RLDS (DROID only) | LeRobot v2 + `meta/modality.json` (v3 must be converted) | GR00T-LeRobot loader (v2/v3), LLaVA JSON, UMI | custom "Dexdata" JSONL+mp4 (+converters) | WebDataset tar shards via offline Ray preprocessing | LeRobot v3, single dataset per run | RLDS/TFDS (OXE) |
| Map vs streaming | map-style + optional StreamingLeRobotDataset | torch map-style / tf.data | IterableDataset of sharded episode chunks | map-style index-hash sampling | map-style | streaming WebDataset | map-style | tf.data streaming |
| Mixture weighting | none (MultiLeRobotDataset raises NotImplementedError; offline merge) | RLDS `sample_from_datasets` weights only | `mix_ratio × length` or `len^alpha` | dict `(dataset, weight, robot_type)` | `a+b` with per-source frequency | sample budgets per checkpoint window; batches are single-dataset | none | OXE named mixtures, size-balanced |
| Action-space unification | per-policy zero pad to `max_action_dim`; xvla action-space registry | pad to 32; per-robot Inputs/Outputs transforms; delta mask | pad to 132 dims × 40 steps + action mask + per-embodiment projector slots (32 max) | concat per keys; fixed action_dim | pad to 32 + `non_delta_mask` | none (same field names required) | robot-config YAML → named slots padded to 75 + joint_mask | per-dataset 7-DoF EEF |
| Norm stats | `meta/stats.json` (mean/std/min/max/q01..q99), applied by processor step, bundled as safetensors; quantiles aggregated as min/max envelope | `compute_norm_stats.py` → `assets/<id>/norm_stats.json`; bundled in ckpt; type implied by model type (not stored) | `meta/stats.json` + relative stats in dataset dir (fingerprinted cache); bundled `statistics.json` | `meta/stats_gr00t.json` written into dataset dir; run-level `dataset_statistics.json` | auto-computed on ~64k samples, cached in package dir keyed by md5(name); global min/max across datasets; copied to ckpt | Ray t-digest stats next to shards; `stats.json` + normalizer config in exp dir | `assets/norm_stats/*.json`, NOT bundled | `dataset_statistics.json`, keyed by `unnorm_key` |
| Distributed | accelerate: DDP / FSDP2 / HSDP via `ParallelismConfig`; DCP | JAX mesh (batch, fsdp), single-host only; PyTorch DDP only | HF Trainer + DeepSpeed ZeRO-2 default | accelerate + DeepSpeed ZeRO-2/3; no FSDP | HF Trainer; DS / FSDP / FSDP2 / DDP resolver | FSDP2 (`FSDPBlock`) or DDP; SageMaker | VeOmni FSDP1/2 (+SP/EP unused) | FSDP hybrid (prismatic), DDP+LoRA (finetune) |
| Precision | bf16 autocast; FSDP MixedPrecisionPolicy | fp32 params / bf16 compute (JAX); pure bf16 (PyTorch) | bf16 compute, fp32 trainables | bf16 DS + per-head autocast | bf16 | `amp_bf16` casts weights to bf16 under DDP (bug) | bf16 VLM, fp32 action expert | bf16 FSDP |
| Grad ckpt / compile | per-policy flags; framework-level ones are placeholders | remat over scanned layers; JAX jit | DiT flag never read (no-op) | not wired in main trainer; no compile | on by default | transformers only; whole-model compile flag | on; compile + flex attn | non-reentrant AC |
| Resume | optimizer/scheduler/scaler/EMA/RNG + exact sampler position; topology guard | orbax train_state; data iterator NOT saved | HF Trainer; dataset reseeded `seed+step` ("non-reproducible") | weights only; scheduler fast-forwarded | full HF resume | shard cursors + seeds, window granularity only | DCP + StatefulDataLoader; CUDA RNG not saved | weights only |
| Checkpoint bundle | `config.json`, `train_config.json`, safetensors, processor JSON + stats safetensors, EMA copy | params / train_state / assets(norm stats); config NOT bundled | safetensors + processor_config (modality, aug, norm mode) + statistics + embodiment_id + experiment_cfg | `.pt` + sibling `config.yaml` + `dataset_statistics.json` (path-coupled) | HF save_pretrained + norm_stats.json | full-gather `.pt` + config + stats + normalizer + preprocessing provenance | DCP + hf_ckpt; stats/robot config external | `.pt`/HF + `dataset_statistics.json` |
| Sim eval | in-process gym vec envs (LIBERO, MetaWorld, RoboCasa, RoboTwin, VLABench, …), pip extras + Docker per benchmark, CI smoke | per-example venv/Docker + websocket client (LIBERO, ALOHA sim) | per-sim uv venvs (git submodules, some personal forks) + ZMQ | per-sim Python env + websocket (LIBERO, SimplerEnv, RoboTwin2, RoboCasa, BEHAVIOR, CALVIN, …) | separate repo/Docker `dexbotic-benchmark` + HTTP | LBM Eval Docker + gRPC; STEP/Barnard stats | RoboTwin fork + LIBERO, websocket | in-process LIBERO |
| Serving | Zenoh remote inference w/ schema negotiation; RTC guided + trained; sync/rtc/remote engines | websocket + msgpack-numpy, `ActionChunkBroker`; no RTC | ZMQ REQ/REP msgpack (no pickle); ONNX/TensorRT; inference-only RTC | websocket msgpack + ZMQ; handshake advertises chunk size/keys | Flask `/v1/infer` + `/v1/capabilities`; CUDA graph, TRT | gRPC `lbm_policy_server` reusing training processor | websocket msgpack | FastAPI REST, 1 action/request |
| Tests / CI | 349 test files, tiered CI, GPU CI, nightly latest deps, per-benchmark Docker smoke, parity tests vs openpi/GR00T originals | pytest on self-hosted runner, train→resume smoke on debug config; no PyTorch/parity tests | 85 tests (GPU markers), README-as-test; public CI lint only | 8 smoke tests, no CI | none | ~740 CPU unit tests in CI; no e2e train | none | none |

---

## 1. LeRobot (huggingface/lerobot)

### 1.1 Supported policies & registration
- Policies (`src/lerobot/policies/`): act, diffusion, tdmpc, vqbet, multi_task_dit, gaussian_actor; VLAs pi0, pi0_fast, pi05, smolvla, groot, xvla, wall_x, wall_oss_05, eo1, evo1, dm05, g05, molmoact2, fineart_vla, lingbot_vla_v2, vla_jepa; **WAMs**: fastwam (Wan2.2-5B), cosmos3, lingbot_va, lawam, longwam, flux3 (re-verified directory listing). Shared: `common/flow_matching.py`, `common/vla_utils.py`, `pi_gemma.py`, `rtc/`, `chunk.py`. ~91.5k LOC in policies/; several modeling files are 2k+ lines; fastwam vendors `wan/modular.py` (2.3k).
- Registration: `@PreTrainedConfig.register_subclass("<name>")` (draccus ChoiceRegistry, `configs/policies.py`). `policies/factory.py:get_policy_class` resolves the modeling class by naming convention (`configuration_*`→`modeling_*`, `XConfig`→`XPolicy`), lazily imported so optional heavy deps stay optional. Processors via `make_<name>_pre_post_processors`. Plugins: `--<field>.discover_packages_path=pkg` (`configs/parser.py:load_plugin`). Optimizer/scheduler presets also registry-based (policy-specific ones e.g. `lawam_cosine_with_min_lr`).

### 1.2 Config
- draccus `TrainPipelineConfig` (`configs/train.py`) nesting dataset/env/policy/optimizer/scheduler/parallelism/accelerator/ema/trackio/peft/job/sample_weighting. Dotted CLI overrides; `--config_path` JSON/YAML.
- `--policy.path` resolved inside `validate()` by re-parsing `sys.argv` (`_resolve_pretrained_from_cli`; eval.py marks it `# HACK`). Config saved as `config.json` (with `type`) + `train_config.json`. Legacy-migration hooks (`_migrate_legacy_wandb_section`). Silent device fallback with warning in `PreTrainedConfig.__post_init__`. W&B replaced by Trackio.

### 1.3 Model abstraction
- `PreTrainedPolicy` (`policies/pretrained.py`): `forward(batch)->(loss, dict)`, `predict_action_chunk`, `select_action`, `reset`, `get_optim_params`; class attrs `_fsdp_wrap_modules`, `_fsdp_forward_methods`; `chunk_inference_spec()->ChunkPolicySpec` (`policies/chunk.py`); `select_action` may return `PolicyOutput` with "predictions" (imagined frames/text) — a WAM-aware hook. Open TODO (~line 374) to split forward vs compute_loss.
- Processor pipelines (`processor/pipeline.py`): ordered registry-named `ProcessorStep`s over `EnvTransition`, serialized as `policy_preprocessor.json` + per-step safetensors (stats). Overrides, hooks, `step_through` debugging, `transform_features` schema propagation. pi05 order: relative actions → normalize → state-discretizing tokenizer → tokenizer → device; reverse for post.
- pi0 (`modeling_pi0.py`): layer-wise joint attention PaliGemma+Gemma expert, openpi prefix-LM mask from 1-D flags (`make_att_2d_masks`), adaRMS for pi05, prefix KV cache + Euler via `common/flow_matching.euler_integrate`; eager attention forced. smolvla: truncated SmolVLM (16 layers) + 0.75-width expert, cross-attn with self-attn every 2 layers. fastwam: MoT of video DiT + action DiT, configurable `video_attention_mask_mode` (bidirectional / per_frame_causal / first_frame_causal) and `action_group_causal_mask_mode`, separate train/infer shift, `lambda_video*L_v + lambda_action*L_a` (`configuration_fastwam.py`).
- Loss: per-policy. **pi0/pi05/groot/xvla never read `action_is_pad`** (re-verified: 0 hits in `modeling_pi0.py`) → padded tail actions trained on; act/diffusion/smolvla mask. `reduction="none"` everywhere for RA-BC weighting. `common/flow_matching.py` with explicit `FlowConvention` factored out after copies diverged; docstring warns cast/transform order is baked into checkpoints.

### 1.4 Data & normalization
- LeRobotDataset v3.0: `meta/{info.json,stats.json,tasks.parquet,episodes/chunk-XXX/file-XXX.parquet}`, `data/chunk-XXX/file-XXX.parquet` (≤100MB), `videos/{key}/chunk-XXX/file-XXX.mp4` (≤200MB, many episodes concatenated). Lance backend alternative.
- Action chunks via `delta_timestamps` (`datasets/factory.py:resolve_delta_timestamps`), clamped at episode boundaries with `{key}_is_pad`. torchcodec CPU decode with LRU decoder cache, PyAV fallback; uint8 frames to GPU.
- `StreamingLeRobotDataset` (`datasets/streaming_dataset.py`, `streaming/`): episode pool, prefetch, byte budget, HTTP range.
- `MultiLeRobotDataset` disabled: `make_dataset` raises `NotImplementedError` (re-verified `datasets/factory.py:202`); naive stats aggregation; **no mixture weighting**. Offline merge via `datasets/aggregate.py`.
- `EpisodeAwareSampler` (`datasets/sampler.py`): permutation pure function of (seed, epoch); exact-sample resume via `state_dict`/`compute_sampler_state`; uniform over frames.
- Image transforms on CPU workers or batched on GPU with compile (`transforms/transforms.py`).
- Stats (`datasets/compute_stats.py`): mean/std/min/max + histogram quantiles q01–q99 per episode; **quantile aggregation across episodes = min of lower / max of upper** (re-verified lines ~643-649) → merged "q01" trends to global min, making QUANTILES ≈ noisy MIN_MAX on large datasets. No clamp in `normalize_processor._apply_transform`. Modes per FeatureType via `normalization_mapping` (pi0 MEAN_STD, pi05 QUANTILES). `use_imagenet_stats=True` overwrites camera stats by default. Relative-action stats need offline recompute. Stats bundled as processor safetensors; on resume saved stats are authoritative (#4006).
- No global action schema: per-policy `max_action_dim` padding, xvla `action_hub.py` registry of action spaces, CLI `rename_map`.

### 1.5 Training infra (`scripts/lerobot_train.py`, 1076 lines)
- Accelerate only, built in `distributed/factory.py:make_accelerator` from dataclass mirrors (`configs/accelerator.py`). `ParallelismConfig` dp_replicate × dp_shard → DDP/FSDP2/HSDP. CP, cfg_parallel, CompileConfig, ActivationCheckpointingConfig = "configured placeholder" (not wired). Per-policy `gradient_checkpointing` / `compile_model` flags (#4178: compile → NaN silently).
- bf16/fp16 mixed precision; FSDP MixedPrecisionPolicy; GA via plugin; EMA (`optim/ema.py`); metric reduce across ranks.
- Resume two-phase (`resume_before_prepare` / `resume_after_prepare`), DCP sharded cross-topology, `_guard_resume_changes` errors on sharded↔unsharded and warns on GA/precision changes. **RNG saved only from rank 0 and `set_seed` same on all ranks** → flow-matching noise/timesteps likely identical across DP ranks [inferred].
- Held-out loss split, in-training sim eval with EMA weights, HF Jobs dispatch, PEFT.

### 1.6 Checkpoint
`checkpoints/<step>/pretrained_model/{config.json, model.safetensors | *.distcp, train_config.json, policy_{pre,post}processor.json + step safetensors}`, `pretrained_model_ema/`, `training_state/{optimizer, rng_state, scheduler, scaler, ema, training_step.json (with topology)}`. `lerobot-convert-dcp`. Hub push with model card.

### 1.7 Eval
`scripts/lerobot_eval.py`: vectorized envs (Sync/Async/lazy), envs aloha, pusht, libero, libero_plus, metaworld, robocasa, vlabench, isaaclab_arena, unitree_g1_mujoco, robotwin, robomme (`envs/configs.py`). EnvHub (`trust_remote_code` env.py from Hub). Isolation via pip extras + `docker/Dockerfile.benchmark.*`; CI `benchmark_tests.yml` runs 1-episode eval and 1-step train+eval. Pinned deps (e.g. `transformers>=5.22,<5.23`); lawam README pins mujoco 3.3.2 for LIBERO.

### 1.8 Serving
`remote_inference/` rewritten on Zenoh: server descriptor, schema/semantics/action-interval compatibility check, artifact identity, session admission, warmup. Engines sync / rtc / remote with shared `ChunkRuntime`/`ActionQueue`. RTC (`policies/rtc/`): guided (VJP correction, prefix weight schedule) and trained (hard inpaint; requires `rtc_training_max_delay>0`, supported by pi05). Open: #5148 (pi05 denoise = 86% of chunk time; static KV / CUDA graphs), #4633, #5164 (streaming Fast-WAM).

### 1.9 Tests/CI
349 test files; regression artifacts (`tests/artifacts/policies/`) only for ACT/Diffusion/TDMPC; parity tests pi0/pi05 vs vendored openpi PyTorch, groot N1.7 vs original, xvla; generic save/load tests; fast/full/GPU/nightly-latest-deps/benchmark workflows.

### 1.10 Pain points (issues)
1. LIBERO numbers not reproducible, mostly eval-config mismatch: #2156, #2533, #3252, #3638; root causes 360 vs 256 px render (#5185), `n_action_steps=50` shipped in smolvla_libero (~20 pts, #4614), hflip (#3830), MuJoCo ≥3.4 breaks init states (#4390), `max_parallel_tasks>1` silently 0% (#4327).
2. Normalization silent failures: #4415, #4047, #3674, #5116 (FastWAM double image norm), #4973 (fp16 constant dims NaN).
3. Silent weight/feature loading: `strict=False` → untrained model (#4577, #4711); stale `input_features` on finetune (#4517); missing camera shifts slots (#5118).
4. Dataloader/decoding speed: #1488, #2895 (delta_timestamps 40× slower), #4392, #3712.
5. GPU under-utilization / compile: #4612 (8×B200 ~30%), #5189, #2061.
6. Dataset v3 metadata integrity: #4976, #5039, #4519, #3786.
7. Multi-GPU/FSDP/memory: #3562, #4009, #3818, #3251.
8. Resume fragility: #4006, #3867, #5176.
9. Finetune transfer collapse: #5082, #3591.

### 1.11 Copy / avoid
Copy: lazy registry + plugin discovery; serializable processor pipelines bundled with stats; dataclass mirrors of accelerate/FSDP (runtime reproducible from `train_config.json`); policy-declared FSDP wrap units; stateless (seed, epoch) sampler with exact resume + topology guard; shared flow_matching with explicit convention and injectable `noise=`; `ChunkPolicySpec` + serving schema negotiation; per-benchmark Docker + CI smoke; parity tests vs reference impls; EMA checkpoint alongside raw; `PolicyOutput.predictions` for WAM imagination.
Avoid: monolithic copy-paste modeling files (no swappable mask builder / loss / schedule below policy level); fused forward+loss; inconsistent padding masks across policies; silent fallbacks (`strict=False`, missing-stats passthrough, imagenet stats overwrite); quantile min/max envelope; train/eval mismatches living in env defaults rather than checkpoint; per-policy compile/GC booleans; host syncs in forward; same seed on all ranks; argv re-parsing.

---

## 2. openpi (Physical-Intelligence/openpi)

### 2.1 Models
- `ModelType` PI0 / PI0_FAST / PI05 (`src/openpi/models/model.py`); configs are frozen dataclasses with `.create()/.load()/inputs_spec()`; run registry `_CONFIGS` in `training/config.py` (~25 named), plus RoboArena/PolaRiS lists.
- pi0/pi05 (`models/pi0.py`, one class with `pi05` flag): PaliGemma (SigLIP So400m + Gemma-2B) + Gemma-300m action expert. `gemma.Module(configs=[paligemma, expert])` — per-expert QKV/FFN/norm, Q/K/V concatenated per layer; requires equal head_dim/num_heads/kv_heads; expert 0 unsuffixed so PaliGemma ckpt loads directly. pi0: continuous state token in suffix, time concat+MLP. pi05: state discretized to 256 bins into the prompt text (`models/tokenizer.py`), timestep via adaRMSNorm (zero-init gated).
- Flow loss (`pi0.py:compute_loss`): `t ~ Beta(1.5,1)*0.999+0.001`, `x_t = t·noise + (1-t)·a`, target `noise - a`, `jnp.mean(jnp.square(v_t-u_t), axis=-1)` over all 32 padded dims (re-verified line 214). Schedule + 10-step Euler + `while_loop` hard-coded in model — no scheduler/sampler abstraction.
- Masks: big_vision `make_attn_mask(input_mask, mask_ar)` cumsum over block-start flags (prefix bidirectional; state new block; action block bidirectional within). Dense [B,1,T,S]; einsum softmax (no flash in JAX; PyTorch eager).
- Inference: prefix forward once → KV cache; suffix-only per denoise step.
- pi0-FAST (`models/pi0_fast.py`, `gemma_fast.py`): CE next-token with `token_loss_mask`/`token_ar_mask`, prefill + `lax.while_loop` decode; `ExtractFASTActions`; alternative `BinningTokenizer`, `FSQTokenizer`.
- Not implemented (maintainer, #649): knowledge insulation, FAST+flow combined, subtask prediction. LoRA in `models/lora.py`; freezing via `get_freeze_filter()` nnx regexes.

### 2.2 Config
tyro `overridable_config_cli` over named configs with difflib suggestions. `DataConfigFactory.create(assets_dirs, model_config)` builds transforms lazily. Footguns: `use_quantile_norm = model_type != PI0` (re-verified `config.py:187`); placeholder paths in real configs (`pytorch_weight_path="/path/to/your/..."`, `rlds_data_dir=/mnt/pi-data/kevin`, #1022); `extra_delta_transform=True` legacy flag applying delta to already-delta LIBERO actions (#1047: pi0_fast_libero LIBERO-10 60.5% → 84.7% when False).

### 2.3 Data
- LeRobot path (`training/data_loader.py`): LeRobotDataset pinned to old lerobot rev (v2.1 only; #818, #753), `delta_timestamps`, torch DataLoader → sharded `jax.Array`. **Raises if `jax.process_count() > 1`** (re-verified line 412) → JAX training is single-host. `action_is_pad` never used (#681: robots freeze at episode end).
- RLDS path (`training/droid_rlds_dataset.py`): DROID-only tf.data/dlimp, non-idle filter, camera/instruction random choice, weighted mixture via `sample_from_datasets`. PyTorch path: RLDS NotImplementedError.
- Transform pipeline (`transforms.py`): repack → data transforms (per-robot `XInputs`/`XOutputs` in `policies/{libero,droid,aloha}_policy.py`, `DeltaActions` with per-dim bool mask) → Normalize → model transforms (prompt, resize 224, tokenize, `PadStatesAndActions(32)`); output transforms reversed. Same classes used at train and serve.
- Norm (`scripts/compute_norm_stats.py`): runs repack+data transforms (stats in post-delta space), `RunningStats` streaming mean/std + 5000-bin histograms for q01/q99; stored at `assets/<config>/<repo_id>/norm_stats.json`; reload via `asset_id` (can point to gs:// base ckpt). **Norm type not stored** → after default flip to quantile, released `pi0_fast_libero` broke (#849, fixed PR #971). Compute writes `repo_id` path, loader reads `asset_id` path (mismatch footgun).
- Augmentation in-model (augmax) per sample via vmap.

### 2.4 Training infra
- JAX (`scripts/train.py`): jit with explicit shardings + donation; mesh (batch, fsdp) (`training/sharding.py`) — shard ≥4MiB arrays on largest divisible axis; scan+remat; fp32 params/bf16 compute; optax AdamW + clip; EMA; `check_pytree_equality` for partial loads. No GA (#286), no val loss (#544).
- Orbax checkpoints (`training/checkpoints.py`): `params` (EMA if enabled), `train_state`, `assets`; data iterator NOT saved (`restore_state` deletes loader arg) [inferred: repeats batches after resume]; RAM growth on save (#721).
- PyTorch (`scripts/train_pytorch.py`, `models_pytorch/`): DDP only (`find_unused_parameters=True`); README: no FSDP/LoRA/EMA/FAST/mixed precision; pure bf16 or fp32 (no master weights); `torch.compile(sample_actions)` for inference only; **augmentation drawn once per batch** (`preprocessing_pytorch.py`, `torch.rand(1)`, re-verified) vs per-sample in JAX; transformers patched by copying `transformers_replace/*` into site-packages (pinned 4.53.2) — #698, #826. PyTorch < JAX reports: #989 (71.9 vs 82.6 LIBERO-Plus), #824, #804 [causal link to aug/precision inferred].

### 2.5 Checkpoint
JAX: `<step>/{params, train_state, assets/<asset_id>/norm_stats.json}`. PyTorch: `model.safetensors, optimizer.pt, metadata.pt, assets/`. Backend detected by file presence. **Config not bundled** — serving rebuilds from named config in code.

### 2.6 Eval
`examples/{libero,aloha_sim,droid,...}` each with own venv (LIBERO py3.8) / Dockerfile + compose pairing sim with `openpi_server`; websocket. LIBERO: `replan_steps=5`, 50 trials/task, 180° flip, seed 7; reported pi05_libero 96.85%. Repro reports: pi0_libero LIBERO-10 ~60 vs 85.2 (#849 thread), PyTorch pi05 ~75% (#804). No SimplerEnv.

### 2.7 Serving
`scripts/serve_policy.py`, `serving/websocket_policy_server.py` (asyncio, metadata on connect, `server_timing`, `/healthz`, traceback on error); `packages/openpi-client` (msgpack_numpy without pickle, `ActionChunkBroker` open-loop chunk replay, runtime/agent/env abstractions). No RTC, async, or batched serving (#765, #399).

### 2.8 Tests/CI
`test.yml` pytest on self-hosted large runner; unit tests (transforms, normalize, tokenizer, LoRA, dummy-model init/loss/sample) + `scripts/train_test.py` (2 steps debug config then resume to 4). No PyTorch, parity, or golden-output tests.

### 2.9 Pain points
JAX↔PyTorch gap/conversion (#989, #824, #840, #804, #958 LoRA dropped); norm/action semantics (#849, #763, #1047, #748, #637, slow stats #688); padded actions (#681); LoRA closed-loop failure invisible in loss (#1060: identical loss, 0/150 vs 60/150); multi-GPU NaN/NCCL (#822, #1065), no multi-node (#314); undocumented config choices (#687, 18 comments); lerobot version lock (#818).

### 2.10 Copy / avoid
Copy: cumsum block-mask representation (one encoding for prefix-LM/causal/block-causal); multi-expert shared-attention with checkpoint-compatible naming; prefix KV reuse across denoise steps; symmetric train/serve transform groups; norm stats in ckpt; params-only inference item; one-knob FSDP; separate light client package; named diffable configs; train→resume smoke test.
Avoid: schedule/sampler hard-coded in model; loss over padded dims/steps; model-type-coupled norm defaults; config not in checkpoint; site-packages monkey-patching; two backends without parity tests; no data-iterator state; placeholder paths.

---

## 3. OpenVLA / prismatic / OpenVLA-OFT (brief)

- OpenVLA (`prismatic/models/vlas/openvla.py`, HF `prismatic/extern/hf/modeling_prismatic.py`): DINOv2+SigLIP fused → MLP → Llama-2-7B; 256 uniform bins over q99-normalized [-1,1] mapped to last 256 vocab ids (`prismatic/vla/action_tokenizer.py`), CE masked to action tokens; `predict_action` hard-codes Llama token 29871. Registries `prismatic/models/registry.py`, experiments as draccus ChoiceRegistry in `prismatic/conf/vla.py`.
- OFT: parallel decoding with bidirectional placeholder tokens (requires forked transformers `moojink/transformers-openvla-oft` 4.40.1), `L1RegressionActionHead` / `DiffusionActionHead` (`prismatic/models/action_heads.py`), FiLM (`film_vit_wrapper.py`), proprio projector, multi-image. **`prismatic/vla/constants.py` picks chunk length/action dim/norm by searching `sys.argv` for "libero"/"aloha"/"bridge".**
- Data: RLDS/TFDS OXE port of octo/dlimp (`vla/datasets/rlds/*`, `oxe/configs.py`, `oxe/mixtures.py` e.g. `oxe_magic_soup`, size-balanced weights). `BOUNDS_Q99` + per-dim mask (gripper not normalized). Stats in `dataset_statistics.json` / `config.norm_stats` keyed by `unnorm_key`.
- Training: FSDP HYBRID_SHARD (+ZeRO2 variant), bf16 compute fp32 reduce, non-reentrant AC (`prismatic/training/strategies/fsdp.py`); weights-only checkpoints → "resume" is weights-only. `vla-scripts/finetune.py`: DDP + LoRA r32, QLoRA option, constant LR, **no grad clipping** in either repo (#333 ties LoRA collapse to it). OFT: `action_head.module.predict_action(...)` bypasses DDP forward (`finetune.py:388,394`) → head grads not synced (#160).
- Ckpt: `.pt` + `config.yaml` + stats; OFT separate `action_head--{step}`/`proprio_projector--` files; `check_model_logic_mismatch` overwrites checkpoint's modeling file with current code.
- Eval: in-process LIBERO (`experiments/robot/libero/run_libero_eval.py`, 180° flip, no-op-filtered regenerated data); no SimplerEnv code in-repo (forks) [inferred]. Serving: FastAPI `/act`, one action per request.
- No tests, no CI. Issues: LIBERO repro ~73.8 vs 76.5 (#142), 74 vs 84.7 without flash-attn (#333), LoRA 0% (#299); **transformers ≥4.50 silently ignores the image → constant action (#346)**; OFT env sensitivity (exact fork, torch 2.2, A100: #12, #106, #110), L1 head constant outputs (#13).
- Copy: dump resolved config; per-dim norm masks; size-balanced mixture registry; strategy classes; OFT ablation axes as flags. Avoid: argv sniffing; hard-coded token ids; forked transformers; weights-only resume; no clipping; `.module` on DDP; side-file norm keyed by string; no CI.

---

## 4. Isaac-GR00T (NVIDIA)

Main = **N1.7 only** (`gr00t/model/gr00t_n1d7/`); N1.6/N1.5 on branches.

### 4.1 Model
- Registry `gr00t/model/registry.py` (config→pipeline), auto-import tyro subcommand union (`gr00t/configs/model/__init__.py`), HF AutoModel registration.
- Backbone `nvidia/Cosmos-Reason2-2B` (Qwen3-VL; gated), truncated by popping layers to `select_layer` (`gr00t/model/modules/qwen3_backbone.py`). Code default 12 LLM / 16 DiT layers, but released GR00T-N1.7-3B ships 16 / 32 (#755). `tune_llm/tune_visual/tune_top_llm_layers`; frozen modules forced to eval each forward; RoPE `inv_freq` rebuild hack after meta-device load.
- vlln LayerNorm → optional `vl_self_attention` (read via `getattr`, only exists if in ckpt config) → DiT (`modules/dit.py`): AdaLN timestep, alternating cross/self-attn; `AlternateVLDiT` alternates text-only vs image-only VL tokens for cross-attn every 2 blocks.
- Embodiment-conditioned MLPs (`modules/embodiment_conditioned_mlp.py`): `CategorySpecificLinear` W[num_cat,in,out] indexed by embodiment id; state encoder, action encoder (with sinusoidal t), action decoder; max 32. Tag→slot table `_PROJECTOR_INDEX_GROUPS` (`processing_gr00t_n1d7.py:69`, re-verified) with collision check; `new_embodiment` shares a slot with RoboCasa tags.
- Flow: `x_t=(1-t)noise + t·a`, target `a - noise`, masked MSE; `t=(1-Beta(1.5,1))·0.999`, discretized to 1000 buckets; 4 Euler steps. Inference-only RTC inpainting (no RTC training, #676).
- State dropout applied twice (processor `processing_gr00t_n1d7.py:683` and head) [effective rate inferred].
- Padding leakage of padded action dims / horizon / VL padding by default (#742, #799); fixes `strict_action_padding_mask`, `strict_vl_padding_mask` default off for backward compat.

### 4.2 Config
tyro dataclasses `Config{model,data,training}` (`gr00t/configs/base_config.py`), YAML safe_dump. Two entry points: `launch_finetune.py` silently hard-codes `use_relative_action=True`, `load_bf16=False`, `optim="adamw_torch"`; `launch_train.py` full. `ModalityConfig` / `ActionConfig(rep ABSOLUTE|RELATIVE|DELTA, type EEF|NON_EEF, format DEFAULT|XYZ_ROT6D|XYZ_ROTVEC)` (`gr00t/data/types.py`), embodiment tag enum (`gr00t/data/embodiment_tags.py`). New embodiment = Python file calling `register_modality_config` loaded via `sys.path.append`+importlib (`--modality-config-path`) + `meta/modality.json`. `use_mean_std` serialized but never read (#745).

### 4.3 Data
- LeRobot v2 + modality.json (`gr00t/data/dataset/lerobot_episode_loader.py`); v3 must be converted (`scripts/lerobot_conversion/convert_v3_to_v2.py`); torchcodec only.
- `ShardedSingleStepDataset` → shards of ~1024 steps; `ShardedMixtureDataset` (IterableDataset) samples shards by weight/avg-size, background caching, rank/worker split, asserts identical seed across ranks. Last horizon−1 steps never sampled.
- Mixture: `mix_ratio × relative length` or `len^ds_weights_alpha` (`data/dataset/factory.py`).
- Bugs: negative `delta_indices` wrap via `iloc` (#771, verified); no eval set (`eval_strategy=="no"` assert, #778); resume reseeds `seed+step` labeled non-reproducible (`experiment/trainer.py`).
- Stats: `meta/stats.json` + `meta/relative_stats.json` (per-horizon-step) written into dataset dir, fingerprinted + atomic (`gr00t/data/stats.py`); q01/q99→[-1,1] with clip by default; cross-dataset merge = min q01 / max q99, NaN std for constant dims (#795). Relative actions via SE(3)/rot6d for EEF (`state_action/pose.py`).
- Pad to 132 dims × 40 steps + action mask.

### 4.4 Training
HF Trainer subclass (`experiment/trainer.py`), DeepSpeed ZeRO-2 default when >1 GPU (`configs/deepspeed/zero2_config.json`); bf16 + tf32, fp32 trainables. No LoRA. compile only in deployment benchmark. **DiT `gradient_checkpointing` attribute set but never read** (`dit.py:274`, re-verified). Throughput README: H100 bs1 115ms/step frozen backbone.

### 4.5 Checkpoint
safetensors + config.json + `processor_config.json` (modality configs, aug, norm mode) + `statistics.json` + `embodiment_id.json`, copied into every `checkpoint-N/` (`CheckpointFormatCallback`); `experiment_cfg/` with config + final model/processor configs + stats + `initial_actions.npz`. No git SHA unless env var; backbone weights not saved unless `save_vl_model`.

### 4.6 Eval
Open-loop (`gr00t/eval/open_loop_eval.py`), closed-loop (`rollout_policy.py`, AsyncVectorEnv + MultiStepWrapper; #781 truncation bug). Sims: LIBERO, SimplerEnv (Fractal/Bridge), RoboCasa, RoboCasa365, GR1 tabletop, G1 loco-manip; each in its own uv venv from git submodules (some personal forks: `squarefk/SimplerEnv`, `squarefk/robocasa`), ZMQ to policy. Opt-in seeding `GR00T_EVAL_SEED`. LIBERO: per-suite finetune, 200 episodes not 500; percentages inconsistent with counts (#713). SimplerEnv uses "accumulate" success + 300 max steps vs official 113 (#685, #773).

### 4.7 Serving
ZMQ REQ/REP `PolicyServer` msgpack+numpy, pickle blocked, api_token (`gr00t/policy/server_client.py`); strict input validation in `Gr00tPolicy`. ONNX + TensorRT full pipeline (`scripts/deployment/trt/`, NVFP4). Latency (LIBERO ckpt, bs1, 4 steps, 2×256²): H100 eager 101.5ms / compile 53.4 / TRT 22.9; Thor eager 106.8 / TRT 76.8 / NVFP4 35.6 (`scripts/deployment/README.md`). Synchronous.

### 4.8 Tests/CI
85 test files with gpu/multigpu/edge markers; `tests/examples/test_libero.py` extracts README code blocks and runs a 2-step finetune + sim eval (README-as-test). Public CI = lint only [GPU CI internal, inferred].

### 4.9 Pain points
Reported numbers vs protocol (#685, #773, #713, #747 OOTB LIBERO 0/10, #619); code-vs-ckpt config drift (#755); padding leakage (#742, #799); silent data/norm bugs (#771, #795, #745); eval semantics (#781, #424); new-embodiment finetunes underperform / relative-action config (#674, #408, #414, #651, #678); OOM on 24GB (#724); license confusion code vs weights (#789).

### 4.10 Copy / avoid
Copy: per-embodiment category-specific projectors with collision-checked tag table; fingerprinted atomic stats cache; rank-symmetric seed assertion; processor+stats+modality bundled in every checkpoint; README-as-test; pickle-free msgpack; strict input validation; TRT path with masks; `ActionConfig` typed action semantics (rep/type/format).
Avoid: code defaults ≠ checkpoint config; launcher hard-codes; serialized-but-unread flags; duplicated augmentation; stats written into dataset dir; silent pandas wrap; correctness fixes default-off; single custom-embodiment slot; Python-exec modality configs; non-standard eval success semantics.

---

## 5. StarVLA (starVLA/starVLA)

License: MIT + nonstandard rebase/attribution paragraph (why GitHub says NOASSERTION) — legal review before vendoring.

### 5.1 Models
- `FRAMEWORK_REGISTRY` (`starVLA/model/tools.py`), `build_framework` auto-imports `framework/{VLM4A,WM4A,VM4A}/`. One class per backbone×head: VLM4A QwenGR00T, QwenOFT, QwenPI, QwenPI_v3, QwenFast, QwenAdapter, QwenDual, QwenDiscreteDiffusion, PI0/PI05, ABot_M0, M1, Gemma4*, MiniCPM*, …; WM4A {CosmoPredict2, Wan}×{OFT, GR00T, PI}; VM4A ACT, DiffusionPolicy (vendored).
- Backbone selection by **substring of checkpoint path** (`modules/vlm/__init__.py:get_vlm_model` `"Qwen3-VL" in base_vlm`; `modules/world_model/__init__.py` `"wan2"`).
- Heads (`modules/action_model/`): `GR00T_ActionHeader.py` (DiT cross-attn, Beta(1.5,1), 4 Euler steps), `LayerwiseFM_ActionHeader.py` (cross-attn to every VLM layer, RTC-style `inference_delay`), `MLP_ActionHeader.py` (OFT L1), `fast_ActionHeader.py` (FAST CE), DiT/DDPM, discrete diffusion. Beta schedule copy-pasted per head.
- Model API takes `List[dict]` of PIL/str/np; tokenization inside forward on GPU process; per-framework autocast regions.
- **WM4A is not a WAM**: Wan/Cosmos single DiT pass at σ≈0 with hooks to extract features; no video loss (`modules/world_model/Wan2.py`, "TODO… add loss").

### 5.2 Config
OmegaConf YAML + dotlist (`train_starvla.py`), `apply_config_compat` versioned migration (`share_tools.py:418`); `AccessTrackedConfig` (`trainer_utils/config_tracker.py`) saves full + accessed-only configs (by monkey-patching OmegaConf globally). Dead keys: `trainer.gradient_checkpointing` not read by main trainer; `gradient_accumulation_steps` not passed to Accelerator and DS json hard-codes 1 (#366); duplicate keys (`max_grad_norm`/`gradient_clipping`).

### 5.3 Data
GR00T-derived LeRobot loader (`dataloader/gr00t_lerobot/datasets.py`, ~3k lines; v2+v3), map-style; `LeRobotMixtureDataset.sample_step` hashes (epoch, index, seed); mixtures as dicts (`mixtures.py`) auto-discovered from `examples/*/train_files/data_registry/`. **Epoch replay bug** with `persistent_workers=True` (#470). `__getitem__` retries 10× with unseeded random index. Normalization per key (`min_max`/`q99`), stats cached into dataset dir `meta/stats_gr00t.json`, merged per embodiment into `<run>/dataset_statistics.json`. No unified action space (concat, fixed action_dim).

### 5.4 Training
Separate copy-pasted trainers (`train_starvla.py`, `_cotrain`, `train_starvlm.py`, `train_starvln.py`). accelerate + DeepSpeed ZeRO-2 (ZeRO-3 available); FSDP dropped (#345). **GA bug: `optimizer.zero_grad()` at top of `accelerator.accumulate`** (re-verified `train_starvla.py:417-418`; #395). No compile. Freeze by module paths; per-module LR dict — missing path builds `ReferenceError` without raising. Resume weights only, scheduler fast-forwarded (#57, #204). In-loop eval = action MSE on a fresh training batch.

### 5.5 Checkpoint
`<run>/checkpoints/steps_N_pytorch_model.pt` + sibling `config.yaml` + `dataset_statistics.json` found via `parents[1]`. Strict loading. Code drift: LayerwiseFM fix (#372) needs `USE_CANONICAL_FORWARD=false` for old ckpts (#457; LIBERO-spatial 98→83 without).

### 5.6 Eval / 5.7 Serving
`examples/simBenchmarks/`: LIBERO(+plus), SimplerEnv, RoboTwin2, RoboCasa GR1/365, BEHAVIOR, CALVIN, DOMINO, MetaWorld, VLA-Arena, RoboDojo, VLN-CE; each sim in its own Python env + websocket to `deployment/model_server/server_policy.py`; docker compose in `deployment/docker/`. Websocket msgpack-numpy server (+ZMQ GR00T-compatible); handshake publishes `action_chunk_size`, `available_unnorm_keys`; `PolicyNormProcessor` reuses training transform for de-normalization but resolves robot_type from current code's registry; train/test consistency checklist printed at server start (`server_policy.py:43`).

### 5.8 Tests/CI
No CI; 8 smoke tests in `tests/`.

### 5.9 Pain points
Released ckpts vs paper: SimplerEnv OFT ckpt trained 5–20K vs 65K (#424), Qwen2.5-FAST LIBERO 90.5 vs 95.2 ("not reproducible", #457, #223), RoboCasa GR1 rendering variance (#392, #355), RoboTwin GR00T 66.5 vs 88.0 (#322); self-trained 0% (#352); infra bugs GA (#395, #366), epoch replay (#470), resume (#57, #204); transformers version conflicts (#438, #429); head bugs (#486, #495, #493, #490 RTC).

### 5.10 Copy / avoid
Copy: uniform `forward → {"*_loss"}` / `predict_action → normalized actions` contract; decorator registry; dataclass defaults merged with YAML; accessed-key config snapshot (without monkey-patching); versioned config migration; train transform reused at serving; handshake metadata; consistency checklist.
Avoid: one file per backbone×head; path-substring dispatch; duplicated schedules; multiple trainers; dead keys; silent data retries; stats into dataset dir; weights-only resume; main-process set_epoch with persistent workers; no CI; ckpts not tied to code revision.

---

## 6. Dexbotic (dexmal/dexbotic)

- Models: LLaVA-style `DexboticVLMModel` (`dexbotic/model/dexbotic_arch.py`) + subclasses in `model/{cogact,oft,pi0,pi05,dm0,dm05,gr00tn1,gr00tsonic,memvla,muvla,navila,uninavid,discrete_vla}`; pi0 MoT with prefix/suffix masks (`pi0/pi0_arch.py:make_attn_mask`); CogACT DiT diffusion; hybrid AR+FM. No framework registry (hand-listed `policy/__init__.py`; some HF Auto registration). New model = arch + Exp + Policy + benchmark Exp (`docs/web_docs/8. Develop Your Own Model.md`).
- Config: Python dataclass "Exp" classes (`exp/base_exp.py`, 1.5k lines) with build methods; inheritance model→benchmark (`playground/benchmarks/libero/libero_pi0.py`); run `deepspeed playground/example_exp.py` (also `--task inference` → server). No CLI overrides. **Fields overridden by hard-coded values in build methods** (`exp/pi0_exp.py:231-252`: `AddTrajectory(trajectory_length=50)`, `PadAction(ndim=32)`, `DeltaAction(enable=True)`).
- Data: custom Dexdata (JSONL per episode + mp4, `index_cache.json`; converters in `script/convert_data/`); map-style `DexDataset` re-parses the whole episode JSONL each `__getitem__` (`data/dataset/dex_dataset.py:196`); sources as Python dicts with relative paths; mixtures `"a+b"` + frequency; exception → random sample (line 287). Norm: `_auto_compute_norm_stats` (`base_exp.py:1472`) on local_rank 0 using ~500×128 samples; merged into one global min/max across datasets; cached in **package dir** `dexbotic/norm_assets/<md5(name)[:8]>` (re-verified) keyed by name only (ignores delta/method/data content); transform order differs per model (#57).
- Training: HF Trainer subclass (`exp/trainer.py`), `exp/backend_resolver.py` for deepspeed/fsdp/fsdp2/ddp; bf16, tf32, GC on; hard-coded `max_grad_norm=1.0`; freeze flags + per-module LR; full HF resume; per-loss logs = last microbatch rank 0. RL via SimpleVLA-RL + RLinf bridge.
- Ckpt: HF save_pretrained + `norm_stats.json` copied in (`trainer._copy_norm_stats_to_checkpoint`); transform pipeline not saved.
- Eval: separate repo/Docker `dexbotic-benchmark` over HTTP (LIBERO, CALVIN, SimplerEnv, ManiSkill2, RoboTwin2, table30); client YAMLs (`replan_step`, `use_delta`, `discrete_gripper`) must match training manually.
- Serving: Flask single-threaded `/v1/infer`, `/v1/capabilities` (advertises abs/delta, n steps), `/v1/reset`, `/v1/chat/completions` (`docs/InferenceAPI.md`); base64 JSON images; CUDA graph runner (`infer/cuda_graph.py`), TRT (`infer/trt.py`), DM0 Triton realtime (~5×).
- Tests/CI: none.
- Pain points: train-then-eval 0% from norm/action-format mismatch between Exp and benchmark client (#58, #57, #86, #53, #95, #97); released ckpt 0% for some (#49); retrain gaps (#47: pi0 87.5 vs 93.9); path traversal in loader (#103); ZeRO-3 backward error (#66).
- Copy: typed IDE-navigable config; `/v1/capabilities` action contract; norm stats in each ckpt; backend resolver with startup summary; CUDA-graph/TRT behind same API. Avoid: behavior in config classes; hard-coded values shadowing fields; deep model×benchmark inheritance; name-keyed norm cache in package dir; global min/max across embodiments; per-sample JSONL parse; eval settings in separate repo; no tests.

---

## 7. VLA Foundry (TRI-ML/vla_foundry, arXiv 2604.19728)

- Models: `vla_foundry/models/registry.py` (`@register_model`, `@register_batch_handler`; duplicate registration errors) + draccus ChoiceRegistry params (`params/model_params.py`). New model = params dataclass + factory + `BatchHandler` (`prepare_inputs_and_targets`, `compute_loss`, microbatch slicing; `models/batch_handlers.py`). Types: transformer(_hf), vit(_hf), vlm(_hf), clip, unet, stable_diffusion, diffusion_policy (only VLA). LLM→VLM→VLA chaining from scratch (paper's 1.2B LLM + 86M ViT) via `resume_from_checkpoint` on sub-params.
- VLA (`models/diffusion_policy/`): backbone (HF VLM / in-repo VLM / CLIP / ViT) → **single appended action token, last-4-layer hidden concat** (`vlm_hf_backbone.py:_extract_action_token_embeddings`) → separate transformer head over `[t?, cond, proprio, noisy actions]`. Losses CE+z-loss, masked MSE (`losses.py`); diffusion target hard-coded `noise - actions` regardless of scheduler; "flow" scheduler uses integer t∈[0,1000) uniform; Euler with `T//num_steps`. Attention: SDPA `is_causal` bool only; non-causal + mask → NotImplementedError (`attention.py`). `num_action_head_repeats` amortizes backbone over multiple noise draws.
- Config: draccus + YAML presets (`config_presets/{models,data,hparams,training_jobs}`, `!include`, `<<:`); CLI > YAML > defaults; `--resolve_configs`; `init_shared_attributes` propagates derived values (action_dim from stats). **Unknown keys stripped with warning** (`params/params_utils.py:_strip_unknown_keys`, re-verified); nested include override resets siblings (README known limitation); `__post_init__` initializes process group and reads S3.
- Data: offline Ray preprocessing (`data/preprocessing/preprocess_robotics_to_tar.py`, converters lerobot/spartan) → one sample per anchor timestep (JPEGs for `image_indices`, `lowdim.npz` with windows, pad masks, relative poses), globally shuffled 128-sample WebDataset shards + manifest.jsonl, streaming t-digest stats in a Ray actor, `preprocessing_config.yaml` + `processing_metadata.json`, copied to UUID immutable path. Images duplicated across windows [inferred]; changing horizon requires re-preprocess. Loader: per-dataset `RandomMix` with probs = scheduled sample counts; batching per dataset before mixing (each batch single-dataset); shard-order shuffle only; `log_and_continue` everywhere. No cross-embodiment unification (shared field names). `RoboticsNormalizer` std/percentile/minmax, global or per-timestep; exact mean/std merge, approx percentile merge; `stats.json` + `config_normalizer.yaml` saved in exp dir.
- Training: FSDP2 on `FSDPBlock`/`get_fsdp_block_types()` or DDP (`distributed.py`); SageMaker launcher; **`amp_bf16` under DDP casts weights to bf16** (AdamW on bf16 master weights); fp16 no GradScaler; EMA full fp32 copy per GPU; AC only for transformers (DiffusionPolicy raises); whole-model compile flag; no packing; GA by slicing per-rank batch; global batch assertion. Resume at checkpoint-window granularity (default 5 per run) with shard cursors + seeds + samples_seen — deterministic but coarse. Validation without fixed noise.
- Ckpt: rank-0 full-gather `checkpoint_N.pt`/`optimizer_N.pt`/`ema_N.pt` + config, model config, stats, normalizer, processor, preprocessing provenance; `from_pretrained` hf:// s3:// local.
- Eval: `eval/run_evaluation.py` — gRPC policy server per GPU, tasks in Docker `toyotaresearch/lbm-eval-oss:vla-foundry`; **STEP sequential Barnard tests + Bonferroni, Compact Letter Display, Clopper–Pearson CIs** (`eval/stats.py`, `tutorials/STATISTICAL_COMPARISON.md`); dashboard. No LIBERO/RoboTwin.
- Serving: `inference/robotics/inference_policy.py` reuses training `RoboticsProcessor`+normalizer from ckpt dir, EMA auto-selected, open-loop N steps, gripper debounce; per-client loop serial.
- Tests/CI: `tests.yaml` ~740 CPU tests (`tests/essential`, tiny shards, tiny ckpt, schedulers, stats merge, configs, eval stats) + ruff. No e2e train, no FSDP, no resume-equivalence test.
- Issues (7): broken CLIP preset (#18), no VLM+VLA co-training (#3), AWS-centric (#11), checkpoints/benchmarks requested (#9), why WebDataset (#6). Paper: +23pp over LBM-MT on 16 tasks × 200 rollouts; doesn't ablate conditioning/attention.
- Copy: immutable provenance-tracked shard datasets; saved shard cursors + seeds; exact stats merge + bundling; shared train/serve processor; sample-based budgets; `--resolve_configs`; Docker sim + pre-registered rollout budget + sequential significance tests; head repeats; decorator registries with duplicate check. Avoid: silent unknown-key stripping; side-effectful `__post_init__`; bf16 master weights; target/scheduler mismatch; integer-t flow; bool-only masks; single-token conditioning only; window-granularity resume; full-gather .pt; swallow-and-continue data errors; unfixed validation noise.

---

## 8. LingBot-VLA (Robbyant/lingbot-vla, arXiv 2601.18692) — 2026 addition

- pi0-style MoT: Qwen2.5-VL-3B + Qwen2 action expert, joint fp32 attention per layer (`lingbotvla/models/vla/pi0/modeling_lingbot_vla.py:QwenvlWithExpertModel`), pi0 block masks, `vlm_causal` flag, AdaRMS time, depth-distillation align heads (MoGe / LingBot-Depth teachers). Hard-coded `0.999·Beta(1.5,1)+0.001`; MSE or L1 flow; 10 Euler steps with prefix KV cache. PaliGemma pi0 kept as baseline. Registry walks package and **swallows import errors** (`models/registry.py`); `build_foundation_model` hard-sets flex attention.
- Config: HfArgumentParser-style YAML (`utils/arguments.py`, 912 lines), presets `configs/vla/*.yaml`; LeRobot v2.1→v3 migration broke published ckpt configs (README warning).
- Data: map-style LeRobot v3 + torchcodec, single dataset per run (offline merge script), **robot-config YAML (`configs/robot_configs/<robot>.yaml`) maps raw slices to named features, padded to `max_action_dim=75` + `joint_mask` + optional `subtract_state`** (`vla_data/utils.py:pad_and_concat`). `action_is_pad` accepted but ignored in loss (only joint mask). Random-index fallback on errors (up to 200). Stats via openpi-style `scripts/compute_norm.py` (bounds_99) → `assets/norm_stats/*.json`.
- Training: vendored VeOmni fork (FSDP1/2, Ulysses SP, EP, offload); FSDP2 per decoder layer with **bf16 VLM / all-fp32 action expert** (`distributed/torch_parallelize.py`, hard-coded module paths); GC on; whole-model compile + max-autotune flex kernel; no real packing; AdamW `fused=False` (#16); `loss.item()` per microbatch; MFU meter. Resume: DCP model+optim + per-rank StatefulDataLoader + scheduler + CPU RNG; CUDA RNG not saved. Throughput claims 261 samples/s on 8 GPUs (GPU type unstated, #20); user reports ~85 samples/s on 8×A100 (#27).
- Ckpt: DCP + `hf_ckpt/` (safetensors, config, CLI yaml); norm stats & robot config NOT bundled; base weights via `QWEN25_PATH` env.
- Eval: RoboTwin 2.0 via fork + websocket; LIBERO; open-loop MAE script; GM-100 real only; stale Dockerfile.
- Serving: openpi-style websocket msgpack; chunk `use_length`, adaptive ensemble.
- Tests/CI: none; `import ipdb` in library modules.
- Issues: depth & no-depth ckpts identical MD5 (#36); `nn.Parameter(...).to(bf16)` → non-leaf tensor never optimized/saved (#58, confirmed ~line 1516); norm-stats confusion (#13); RoboTwin repro partial (#24); good open-loop MAE but weak real robot (#43), gripper oscillation (#47, #48), chunk-boundary discontinuities (#38).
- Copy: per-submodule precision policy (fp32 expert); DCP + per-rank stateful dataloader; robot-config action-space adapter with named slots; per-dataset loss logging; MFU meter. Avoid: path-coupled FSDP wrapping; error-swallowing registry; ignoring `action_is_pad`; norm stats outside ckpt; unsaved CUDA RNG; unverifiable throughput claims; no tests.

---

## 9. AlphaBrain (AlphaBrainGroup/AlphaBrain) — 2026 addition

- **A starVLA fork** (README.md:151 "mainly forked from starVLA"; LICENSE copied clause; many files near-identical). Headers "Copyright 2025 VLA-Engine".
- Adds: PaliGemma/Llama Pi05 with openpi weight bridge (`pi0_flow_matching_head/weight_bridge.py`), NeuroVLA (spiking + STDP), `WorldModelVLA.py` over V-JEPA 2.1 / Cosmos 2/2.5 / Wan 2.2 with `forward_with_video_loss` (aux next-frame latent loss from the same DiT forward), and **`CosmosPolicy.py`** — port of NVIDIA cosmos-policy injecting action/proprio/value into latent frames (9-frame layout), EDM σ sampling, separate action/WM/value loss weights — the only true WAM in the starVLA family.
- Config: layered YAML modes + `.env` + regex-based `scripts/parse_config.py` → shell vars → dotlists (two interpreters); 26 per-GPU-count accelerate/DS files. **Default W&B base URL `https://api.bandw.top` (third-party proxy)** in `configs/finetune_config.yaml` and model configs (re-verified) — telemetry/security concern.
- Training (`training/train_alphabrain.py`): GA passed to Accelerator, optional compile, EMA, optional full `save_state`; but `zero_grad` + `lr_scheduler.step()` every microstep without `accumulate()`; **losses >100 or NaN silently multiplied by 0; grads `nan_to_num`'d** (lines ~959–1022); cotrain trainer keeps starVLA GA bug. Inherits epoch-replay bug [inferred].
- Ckpt: self-contained `checkpoints/steps_N/` (safetensors, framework_config, dataset_statistics, VLM processor, resume_meta) — better than starVLA.
- Eval: LIBERO(+plus), RoboCasa tabletop/365; persistent LIBERO env pool for RL; websocket server.
- Tests: none; CI docs only. 3 issues total; no independent reproduction.
- Copy: self-contained ckpt dir; CosmosPolicy as WAM reference; aux video loss hook. Avoid: silently zeroing losses/grads; dual registry; config sprawl; third-party telemetry default; inheriting upstream bugs.

---

## 10. allenai/vla-evaluation-harness (arXiv 2603.13966) — eval-only 2026 addition

- Isolation: one Docker image per benchmark (`docker/Dockerfile.<bench>`) from shared base, upstream refs pinned to commit, uv `exclude-newer`; Charliecloud rootless. Model servers are single-file uv scripts with inline PEP-723 deps pinned to upstream git rev (e.g. `model_servers/groot.py` pins Isaac-GR00T N1.6). But benchmark configs use `:latest` images and no image digest recorded in results; #198 stale images.
- Protocol (`docs/architecture.md`): WebSocket + msgpack `{type,payload,seq,timestamp}`, HELLO capability negotiation, episode_start/ready/observation/action/end, VECTOR_STEP, PUBLISH; `/health`, `/config`. `PredictModelServer.predict/predict_batch` with cross-connection batching; `DaemonModelServer` for continuous/RTC loops with simulated vs wall clock (real-time eval).
- `src/vla_eval/specs.py`: per-dimension action/obs conventions (rotation format, gripper polarity, delta/abs) compared at episode start — **warnings only**.
- Coverage: ~20 benchmarks (LIBERO family, SimplerEnv, CALVIN, ManiSkill2, RoboCasa/365, VLABench, MIKASA, RoboTwin2, RoboCerebra, BEHAVIOR-1K, Kinetix, RoboMME, …); models OpenVLA, π0/FAST, GR00T N1.6, OFT, X-VLA, CogACT, starVLA, dexbotic; LeRobot bridge incl. FastWAM / LingBot-VA.
- Reproductions (`docs/reproductions/`): verdicts by 95% binomial CI; `common-pitfalls.md` taxonomy (rot6d layout, quaternion antipodal normalization 14–40pp, gripper polarity, chunk size, max_steps, control rate, accumulate vs truncation success — DB-CogACT Stack 75%→29%). GR00T N1.6: LIBERO 94.9 vs 97.0, SimplerEnv WidowX 29.6 vs 57.1, Google Robot 59.7 vs 67.7.
- SQLite results DB with config snapshot + harness version; sharded episode queue with resume; 2000 LIBERO episodes in 18 min on 1 H100 (README); `vla_eval.evaluate(server, cfg)` callable from training loops; CPU render backend. CI: 44 CPU test files, no sim CI.
- Issues: adapter bugs silently corrupting obs (#171 GR00T ≈0 on LIBERO from leaked SimplerEnv state rewrite), metric bugs (#186 dense reward counted as success, #129 errors in denominator), dropped config (#132).

---

## 11. Cross-cutting synthesis for the new framework

### Recurring failure modes across ALL repos (these are what make ablations untrustworthy)
1. **Padding not masked in the loss** — openpi (pi0 mean over 32 dims & padded steps), LeRobot pi0/pi05/groot/xvla, LingBot-VLA (`action_is_pad` ignored), GR00T (padding leakage fixes default-off). An ablation that changes action_dim/horizon/embodiment mix silently changes the loss.
2. **Normalization semantics not part of the checkpoint identity** — openpi norm type implied by model type (#849), dexbotic name-keyed cache, LingBot stats outside ckpt, GR00T/starVLA stats written into dataset dir, LeRobot quantile min/max envelope. Most "0% after training" issues (dexbotic #57/#58, starVLA #352, LeRobot LIBERO) trace to norm/action-format/eval-config mismatch.
3. **Eval protocol drift** — GR00T accumulate-success & max_steps (#685), LIBERO 200 vs 500 episodes (#713), LeRobot render res/n_action_steps/MuJoCo version (#5185, #4614, #4390), vla-eval pitfalls doc. Reported numbers often not reproducible by third parties (vla-eval GR00T WidowX 29.6 vs 57.1; starVLA #457 "not reproducible").
4. **Silent config no-ops** — GR00T `use_mean_std`, DiT grad ckpt; starVLA GA/grad-ckpt keys; VLA Foundry unknown-key stripping; dexbotic hard-coded build values; LeRobot placeholder Compile/AC configs.
5. **Gradient accumulation bugs** — starVLA (#395), AlphaBrain, OFT DDP `.module` (#160); OpenVLA no grad clipping.
6. **Non-resumable / non-deterministic data** — openpi (iterator not saved), GR00T (seed+step reseed), starVLA (weights-only, epoch replay), LeRobot (rank-0 RNG only), LingBot (CUDA RNG not saved). Only LeRobot (sampler state) and VLA Foundry (shard cursors) do it well.
7. **Hard-coded noise schedule / time sampler / ODE solver inside the model** — openpi, GR00T, starVLA (copied per head), LingBot, VLA Foundry (target hard-coded). LeRobot's `common/flow_matching.py` with `FlowConvention` is the only explicit seam.
8. **Masks as ad-hoc code** — openpi cumsum flags (good representation, dense materialization), VLA Foundry bool-only, LeRobot pi0 inline; only LeRobot fastwam exposes mask modes as config.
9. **Silent data error handling** — random-index fallback (starVLA, dexbotic, LingBot), `log_and_continue` (VLA Foundry), loss zeroing (AlphaBrain).
10. **Few golden/regression tests for VLAs** — only LeRobot (parity vs reference impls) and GR00T (README-as-test); openpi/starVLA/dexbotic/LingBot have none for model numerics.
