# Survey: lab-released VLA repos + VLA RL post-training frameworks (Nov 2026)

Scope: InternVLA-M1, InternManip, X-VLA, RDT-1B, RDT2, wall-x, GalaxeaVLA (G0/G0.5), MolmoAct, Being-H (H0.5),
Xiaomi-Robotics-1 (XR-1), RLinf (incl. pi-RL), SimpleVLA-RL, VLA-RL (vlarl), RL4VLA, WMPO (world-model RL, briefly).
Clones: `scratchpad/repos/<name>` (shallow, read-only, nothing installed or run). Issue dumps: `scratchpad/issues/<name>.txt`.
Paths below are relative to each repo root. "[inferred]" means I did not confirm it in code.

---

## 0. Cross-cutting findings

1. **Everyone re-implements the same 5 things badly:** (a) the action-space and normalization layout, (b) the obs/prompt
   preprocessing, duplicated between train, eval and serve, (c) a websocket/ZMQ/TCP policy server, (d) a sim eval loop
   with its own env conda, (e) a checkpoint format with stats stored on the side. Most bugs in the issue trackers live
   at the seams *between* these copies: train/serve normalization mismatch (wall-x #113), gripper convention flips,
   quaternion wxyz/xyzw (X-VLA #93), camera count and keys (X-VLA #95, #48), and "state not used" or dim mismatch
   (InternVLA-M1 #10, #11; Galaxea #31, #32, #38).
2. **Cross-embodiment action unification comes in three styles:**
   - *Named fixed-slot superset vector*: RDT `configs/state_vec.py` (128-D, with semantic slot names), Being-H
     `configs/data_config.py` `UNIFIED_MAPPING` (slot ranges), XR-1 (60-D), wall-x `dof_config` + `action_padding` to 26-D.
   - *Canonical physical space + per-domain I/O layers*: X-VLA (`ee6d`, a 20-D dual-arm abs EEF with 6D rotation;
     `DomainAwareLinear` per-domain in/out projections plus soft prompts indexed by `domain_id`).
   - *Pad to max dim + pad mask*: Galaxea (`action_dim_is_pad`, `proprio_dim_is_pad`), InternVLA-M1 (GR00T-style
     `EmbodimentTag`).
   Named slots plus an explicit pad/valid mask that is carried into the loss is the most robust combination.
3. **Normalization comes in many conventions:** q01/q99 to [-1,1] (InternVLA-M1, wall-x, MolmoAct bins, XR-1 server
   gets q01/q99 *and* mean/std), per-timestep-in-chunk mean/std (XR-1 `configs/data/load_washer.yaml`: a 30x60 mean
   table inline in the config), no normalization at all with fixed per-component loss scales (X-VLA
   `models/action_hub.py`: XYZ x500, rot x10), and raw physical units (RDT). In every repo, stats keyed by dataset name
   plus an "unnorm_key" at inference is a recurring footgun.
4. **Real-time deployment tricks are now standard:** training-time RTC or prefix conditioning (Being-H
   `use_training_time_rtc`, XR-1 `async_train` + `_random_mask_prefix`), RTC guidance at inference (RLinf
   `openpi/sampling/rtc_guidance.py`), adaptive ensembling (InternVLA-M1 `examples/*/adaptive_ensemble.py`), Laplacian
   smoothing (wall-x `serving/policy/_smoothing.py`), explicit latency frames (RDT2 `configs/rdt/post_train.yaml`
   `arm_exe_latency_frames`), and dynamic batching plus CUDA graphs in the server (wall-x `serving/scheduler.py`).
5. **RL frameworks need a split policy API.** One call does rollout-time sampling and returns everything needed to
   recompute log-probs (`forward_inputs`, including the denoising chain). A second call recomputes
   log-prob/value/entropy under grad. RLinf has formalized this (`rlinf/models/embodiment/base_policy.py`). WAMs
   (FastWAM, DreamZero, Cosmos3) are integrated in RLinf for **eval/SFT only**. Their `default_forward` raises or
   returns zeros (`fastwam/fastwam_policy.py:514`, `dreamzero/dreamzero_policy.py:296-337`). RL for WAMs is an open gap.

---

## 1. InternVLA-M1 (InternRobotics)
- URL: https://github.com/InternRobotics/InternVLA-M1. MIT. About 440 stars, last push 2026-10-09. 34 issues.
- Model: Qwen2.5-VL-3B with spatial-grounding co-training, a QFormer over VLM layers 36-37, DINOv2, and a DiT-B
  diffusion action head (DDPM-style, `InternVLA/model/modules/action_model/DiT_modules/gaussian_diffusion.py`).
  The config also has an `fm_head_config` block (GR00T-style flow head).
- Config: OmegaConf YAML (`InternVLA/config/training/*.yaml`) with `framework`, `datasets.vla_data`,
  `datasets.vlm_data`, and `trainer`. CLI dotlist overrides.
- Model abstraction: `InternVLA/model/framework/base_framework.py` `baseframework(nn.Module)` provides
  `from_pretrained` (config + norm_stats + strict state dict), `get_action_stats(unnorm_key)` and
  `unnormalize_actions`. **Bad:** `unnormalize_actions` hard-codes `normalized_actions[:, 6]` as a binary gripper.
  The method helpers are duplicated ("retained for backward compat").
- Forward: repeats the action target `repeated_diffusion_steps` (4 to 8) times per VLM forward to amortize the
  backbone (`M1.py:147-157`). This is a cheap, good trick for expensive backbones. Inference uses CFG with a null
  class (`M1.py:254, 285`).
- Data: a fork of GR00T's LeRobot loader (`InternVLA/dataloader/gr00t_lerobot/*`): `LeRobotMixtureDataset`, named
  mixtures (`mixtures.py`), `ROBOT_TYPE_CONFIG_MAP`. Stats are computed lazily if `meta/stats_gr00t.json` is missing
  and **written into the dataset directory** (`datasets.py:335-349`). That is a side effect on shared data, and there
  is no rank guard [inferred]. VLM co-training uses LLaVA-JSON data (`vlm_datasets.py`).
- Training: Accelerate + DeepSpeed ZeRO-2 (`config/deepseeds/*.yaml`), per-module LR groups (`build_param_lr_groups`),
  `freeze_modules` string, W&B.
- Checkpoint: rank-0 `torch.save(state_dict)` to `steps_N_pytorch_model.pt` (`train_internvla.py:208-225`). Resume
  calls `accelerator.load_state` (line 205), but `save_state` is never called. **Resume is effectively broken**:
  optimizer and scheduler state are never saved.
- Eval/serve: websocket + msgpack-numpy server (`deployment/model_server/tools/websocket_policy_server.py`,
  openpi-style). Separate sim processes for LIBERO and SimplerEnv connect as clients
  (`examples/*/model2*_interface.py`). Sim isolation is a separate process/env.
- Tests/CI: none.
- Issues: dataset semantics (intrinsics/extrinsics #17 with 34 comments, rotation convention #22), missing
  `modality.json` (#14), state unused (#11, #24), LIBERO metric computation (#15), garbled output after fine-tuning (#26).
- Copy: backbone-amortized repeated diffusion targets; module-wise LR groups; client/server sim decoupling.
  Avoid: hard-coded gripper index; resume that doesn't save state; stats written into the data directory.

## 2. InternManip (InternRobotics)
- URL: https://github.com/InternRobotics/InternManip. MIT. Stale (last push 2025-10). A suite that wraps GR00T-N1/1.5,
  pi0, and DP-CLIP for training and eval (IROS 2025 challenge).
- Config: Python config objects (`run_configs/eval/*.py` builds `EvalCfg(AgentCfg, EnvCfg, ServerCfg)`) plus YAML
  for train (`run_configs/train/*.yaml`).
- Abstractions: `internmanip/agent/base.py` (policy wrapper per benchmark), `internmanip/env/base.py`,
  `internmanip/evaluator/base.py`. Distributed eval runs over **Ray actor groups**
  (`internmanip/evaluator/utils/distributed.py`). Agent/env/evaluator separation is clean, with an agent server/client.
- Issues: dtype and device mismatches in the reused heads (#11, #14), config key errors (#4, #12, #25), container eval
  errors. These come from wrapping many third-party model codebases with drifting APIs.
- Lesson: wrapping N external model repos makes eval fragile. A single in-house policy protocol is better.

## 3. X-VLA (2toINF; ICLR 2026)
- URL: https://github.com/2toINF/X-VLA. Apache-2.0. About 760 stars, push 2026-10-20. 100 issues, many on reproducibility.
- Model: Florence-2 encoder + soft-prompted transformer. `domain_id` selects per-domain soft prompts and
  `DomainAwareLinear` I/O projections (`models/transformer.py:210-251`). Flow-style x0-prediction with stratified t
  sampling (`modeling_xvla.py:148-180`: `t=(rand+arange(B)/B)%1`) and a 10-step linear sampler. HF `PreTrainedModel`
  with `save_pretrained` (safetensors).
- Action space: an `ACTION_REGISTRY` of action spaces, each owning loss, preprocess and postprocess
  (`models/action_hub.py`). `ee6d` (20-D: xyz + 6D rot + gripper per arm; BCE gripper, MSE with fixed scales x500
  and x10) and `joint` (14-D). **There are no data-driven norm stats.** Scaling lives in the loss weights. Gripper
  channels are zeroed in inputs (`preprocess`).
- Data: `datasets/dataset.py` `InfiniteDataReader(IterableDataset)` with per-dataset `DomainHandler`s (HDF5,
  LeRobot v2.1, AgiBot, DROID, RoboMind; `datasets/domain_handler/*`). **Good idea:** actions are resampled in
  *time* by interpolation (`interp1d` over timestamps, fixed future duration `qdur` resampled to `num_actions`,
  `domain_handler/base.py`). That unifies control frequency across datasets. It also skips static segments.
  **Bad:** mixture weights and domain IDs are hard-coded dicts (`datasets/domain_config.py`). There is no rank
  sharding (each rank and worker samples randomly; issue #90 also flags low intra-batch diversity because samples
  stream episode by episode).
- Training: `train.py` is a 280-line Accelerate loop with a custom group-wise LR schedule (freeze VLM and core for
  `freeze_steps`, then warmup). **No resume:** only weights and `state.json` are saved, no optimizer state. Cosine
  decay is off by default (#37). A PEFT variant is in `peft_train.py`.
- Serving: FastAPI `/act` with json_numpy built into the model class (`modeling_xvla.py:219-290`). Images, proprio
  and domain_id come in; a chunk goes out.
- Eval: `evaluation/{libero,simpler,calvin,robotwin-2.0,vlabench,SoftFold-Agilex}` clients.
- Issues: large real-robot gap (#100), RoboTwin randomized gap (#96), quaternion convention (#93), camera-count
  parsing (#95), how to make `meta.json` (#50, #61, #66), stuttering on Piper (#78), abs-EEF frame (#62).
- Copy: action-space-as-plugin (loss + pre/post-processing co-located); time-based chunk resampling; per-domain
  lightweight adapters. Avoid: hard-coded domain/weight dicts; unsharded IterableDataset; no optimizer resume.

## 4. RDT-1B (thu-ml/RoboticsDiffusionTransformer)
- URL: https://github.com/thu-ml/RoboticsDiffusionTransformer. MIT. About 1.8k stars, last push 2026-01.
- Model: SigLIP + T5-XXL (embeddings optionally precomputed: `--precomp_lang_embed`) + a 1B DiT. DDPM with
  `prediction_type: sample`. Chunk 64.
- Unified action space: `configs/state_vec.py` maps a **named 128-D physical state vector** (arm joint pos/vel, EEF
  pos, 6D rot, base vel, ...) with a per-sample indicator mask. Each dataset fills its slots. Physical units, no
  normalization of targets. Stats are used only for state-noise SNR augmentation and the per-entry eval metric
  (`train/dataset.py:256-272`, `train/sample.py:63`).
- Data: TFDS/RLDS producer process writing to a **disk ring buffer** with dirty bits and file locks (`data/producer.py`,
  `configs/base.yaml: buf_path >=400GB`). The trainer consumes random chunks. Pain: "TIME to RUN PRODUCER" (#94),
  "Failed to read dirty bit" (#101). Per-dataset sample weights and control frequency live in JSON
  (`configs/*_sample_weights.json`, `dataset_control_freq.json`).
- Training: Accelerate + DeepSpeed (`configs/zero2.json`), EMA (deprecated), and an accelerator `save_state` hook
  (`train/train.py:191-200`). That gives proper resume.
- Issues: fine-tuning on LIBERO/ManiSkill (#102, #118), formats (#81, #95), camera config (#64, #71), NaN at step 1
  (#93), instructions ignored (#92).
- Copy: named physical slots + mask; precomputed text embeddings for frozen text encoders. Avoid: disk ring-buffer
  producer complexity.

## 5. RDT2 (thu-ml/RDT2)
- URL: https://github.com/thu-ml/RDT2. Apache-2.0. About 810 stars, last push 2026-02.
- Model: Qwen2.5-VL-7B (RDT2-VQ uses RVQ action tokens, `vqvae/`) and RDT2-FM, where a small RDT action expert
  cross-attends to **per-layer KV of the VLM** (`configs/rdt/post_train.yaml: selected_layers`, which maps each RDT
  layer to a VLM layer). UMI-collected data (embodiment-free, 20-D bimanual EEF + 6D rot + gripper).
- Training: VQ path uses an HF `Trainer` subclass (`vla_trainer.py`, LoRA/QLoRA/DoRA options). FM path uses
  Accelerate + DeepSpeed (`rdt/train.py`).
- Data: **WebDataset tar shards** (`data/utils.py`: `wds.WebDataset`, `split_by_worker`, `wds.RandomMix` for blending).
  Normalizer is a diffusion-policy-style `LinearNormalizer` saved next to the checkpoint (`models/rdt_inferencer.py:65`).
- Deploy: UMI-derived real-robot stack with shared-memory ring buffers and pose-trajectory interpolators
  (`deploy/umi/*`). Latency config in frames (`arm_exe_latency_frames`, `grip_exe_latency_frames`).
- Issues: VQ-VAE training code missing (#22, #31), 6D-rot reconstruction (#21), whether to use state (#10, 12
  comments), calibration (#8, #28).
- Copy: WebDataset shards with weighted RandomMix; explicit latency parameters; layer-wise VLM-KV conditioning as a
  configurable choice.

## 6. wall-x (X Square Robot; WALL-OSS)
- URL: https://github.com/X-Square-Robot/wall-x. Apache-2.0. About 1.3k stars, last push 2026-09. 60+ issues.
- Model: Qwen2.5-VL with MoT/"flash" action expert (`wall_x/model/qact/qwen2_5/modeling_qwen2_5_vl_act.py`, 3k
  lines). Joint flow loss and AR (FAST/RVQ) loss (`flow_loss_weight`, `ar_loss_weight`). Custom CUDA ops with
  PyTorch fallbacks (`wall_x/model/core/ops`, tested in `tests/test_ops_fallback.py`).
- Config: YAML per experiment (`workspace/example/libero.yml`). The action space is declared as named DOFs:
  `dof_config: {master_right_ee_cartesian_pos: 3, ..., action_padding: 19}` so totals match the pretrain space (26).
  "Loss does not flow through padded tail".
- Training: custom FSDP2 trainer (`wall_x/trainer/fsdp_trainer/*`). A `DistributionStrategy` interface hides
  FSDP2/DDP/DMuon (`distribution_strategy.py`), with hybrid-shard meshes, `MixedPrecisionPolicy`, and a Muon optimizer
  variant (`trainer/optimizer/dmuon`).
- Checkpoint (`checkpoint_io.py:91-170`): metadata (config, step, seed, world size, **action and proprio normalizers**),
  FSDP2 full state dict, **per-rank dataset resume state** (`episode_containers_rank_{r}.pkl`), frozen-prefix
  exclusion, and legacy FSDP1 detection. This is one of the more complete designs. Bugs remain: the final checkpoint
  is skipped on an interval boundary (#124), and vocab-size mismatch on resume (#114).
- Normalizer: `wall_x/model/core/action/normalizer.py`. `resolve_normalizer_dataset_names` **refuses silent fallback**
  and requires per-sample dataset names matching the batch size. Good. But issue #113: the training collator guards
  delta==0 while the shared model normalizer does not, which produced **NaN actions at eval**. This is the classic
  duplicated-normalization bug.
- Serving: `scripts/run_serving.sh` uses a websocket server with dynamic batching (`serving/scheduler.py`
  RequestScheduler), CUDA graphs, raw vs robot-serialized actions, and Laplacian smoothing
  (`serving/policy/_smoothing.py`).
- Issues: open-loop eval quality (#64 "every step identical", #75, #84, #85), end-pose jumps (#56), released HF
  weights incompatible with code (#101), 11 days on A100 (#49), checkpoint-controlled processor field reaching
  `AutoProcessor.from_pretrained` (security, #126).
- Copy: named-DOF action config; strategy object for FSDP2/DDP; checkpoint metadata including normalizers and data
  state; normalizer strictness. Avoid: two normalization code paths.

## 7. GalaxeaVLA (G0 / G0Plus / G0.5)
- URL: https://github.com/OpenGalaxea/GalaxeaVLA. **License: custom non-commercial "G0.5 Community License"**
  (`LICENSE-G0.5`, `licenses/`). **Do not copy code.** About 820 stars, last push 2026-08.
- Model: Qwen3.5-based VLA (`src/g05/models/g05/qwen35`) with a flow-matching head and an AR head via an action codec
  (`src/g05/tokenizer/models/actioncodec2_v2`). LIBERO/RoboTwin releases are FM-only (#56, #57).
- Config: **Hydra** (`configs/train.yaml` with defaults data/model/tokenizer/task), custom resolvers, and
  `validate_train_config`. Env-var test modes: `MAX_EMBODIMENTS`, `MAX_DATASETS`, `DRY_RUN=1` (1 step, no save)
  (`scripts/finetune.py:440-470`).
- Data: `MixtureLerobotDataset` (LeRobot v2/v3) with per-embodiment `shape_meta`, which declares each
  action/state/image key by lerobot_key, start_index, raw_shape, shape and time_offset (`configs/data/libero.yaml`).
  It has pad masks, weighted stats aggregation, `enable_overfit(n)` mode, an invalid-sample report, and
  `sync_weights_for_sharding`.
- Training: Accelerate DDP + bf16 (`scripts/finetune.py:400-420`). Fused AdamW option. Not FSDP.
- Run dir is **self-contained**: it copies the action tokenizer checkpoint and HF processor files into the output dir
  so eval/serve need no external paths (`finetune.py:497-525`).
- Tests: `tests/test_train_eval_serve_consistency.py` is a **three-way consistency check** of a real training batch,
  the `eval_open_loop` preprocess, and the `serve_policy` preprocess (template, shapes, pad masks, embodiment, values).
  The single best idea in this slice. Also `test_serve_vs_dataset.py` and `test_serve_policy_dynamic_batching.py`
  (the latter fails on clean main, #67).
- Serving: `scripts/serve_policy*.py` (torch.compile reduce-overhead, batched, memory-variant, RoboArena).
- Issues: missing modules referenced by configs (#43, #47, #48), state/URDF dim mismatches (#32, #38), "much messier
  than FastWAM" (#63), RL procedure question (#65).

## 8. MolmoAct (AllenAI)
- URL: https://github.com/allenai/molmoact. Apache-2.0. About 390 stars, last push 2026-05. RLinf also integrates
  "molmoact2", so MolmoAct 2 exists [not cloned].
- Model: Molmo/OLMo VLM. Autoregressive "action reasoning": depth tokens (VQ-VAE) → 2D visual trace → 256-bin action
  tokens (OpenVLA-style; `olmo/hf_model/molmoact/configuration_molmoact.py: n_action_bins, norm_stats`).
- Training: OLMo trainer (`olmo/train/trainer.py`) with FSDP1, autocast, `compile_loss`, sharded distributed
  checkpointing (`olmo/train/checkpointer.py`, from OLMo-core), and **dynamic sequence packing**
  (`olmo/data/dynamic_packer.py`). Iterable dataset mixtures. Conversion to HF (`convert_molmoact_to_hf.py`, which
  takes `--norm_stats_path`). vLLM model for inference (`olmo/vllm/molmoact`).
- Issues: **7B-D action decodes to near-zero, input-independent** under the documented recipe (#40); official example
  results differ (#37); dataset format and processing (#13, #25, #30); custom DOF (#28); LIBERO segfault (#17).
- Copy: packing and sharded-checkpoint discipline from an LLM codebase. Avoid: norm stats injected at HF-conversion
  time instead of travelling with the checkpoint from training.

## 9. Being-H (BeingBeyond; Being-H0.5, H0.7 announced)
- URL: https://github.com/BeingBeyond/Being-H. Apache-2.0. About 1.15k stars, last push 2026-09. H0.7 has a README
  only (no code), and many issues ask for it (#33, #36, #42).
- Code: `Being-H05/BeingH`. It derives from Bagel/NaViT-style **packed sequences** (`model/llm/qwen2_navit.py`,
  `train.py: expected_num_tokens, max_num_tokens`). FSDP1 (FULL_SHARD/HYBRID, CPU offload), auto-resume to latest.
  Hierarchical dataset metadata and stats are saved with the run (`train.py:572-824`). The whole tree is
  **duplicated** in `tutorials/Being-H-EDU`.
- Unified action space: per-dataset `UNIFIED_MAPPING` slot ranges in `configs/data_config.py` (e.g. LIBERO gripper →
  state slots 44-46, action slot 18-19), with rotation-type conversion in `ModalityDef`.
- Real-time: **training-time RTC** (`beingvla.py:356-407`: random delay prefix, exp-weighted) plus inference prefix
  overwrite (`inference/beingh_policy.py:386-397`). A ZMQ REQ/REP server with API token (`inference/service.py`).
- Bugs: `train.py:1086-1093` saves `configs/rng_state.pkl` on the first run and **reloads it on every later run**
  (#71). The RNG gets pinned across experiments: a reproducibility footgun. Requirements pin no torch (#70). The
  server is incompatible with the released benchmark client (#55). Jitter after post-training (#45, #59). OOM (#22).
- Copy: training-time RTC as a first-class flag. Avoid: global RNG state files; code duplication.

## 10. Xiaomi-Robotics-1 (XR-1)
- URL: https://github.com/XiaomiRobotics/Xiaomi-Robotics-1. Apache-2.0. About 745 stars, released 2026-08. Post-train,
  inference and eval only (no pretraining code).
- Model: Qwen3-VL-4B + DiT in a MoT (the DiT has as many layers as the VLM, with a smaller hidden size;
  `xr1/mibot/models/VLA/XR1.py`). The action expert reads the VLM KV cache. Pretrained on 100K h of embodiment-free UMI.
- Training: **Lightning + DeepSpeed + Hydra + mmengine registry** (`xr1/tools/train.py`, `configs/trainer/deepspeed.yaml`).
  `BaseRunner(LightningModule)` builds optimizer and scheduler by import path (`runner/base_runner.py`). It loads a
  pretrained checkpoint and *raises* on any missing or unexpected key. Good strictness.
- Loss: flow MSE plus a **frequency-domain loss** with excluded dims (`freq_excluded_dims=[17,18,19]`) and
  `async_train` random prefix masking (`XR1.py:198-293`) for asynchronous execution.
- Normalization: per-chunk-timestep mean/std written **inline in the data YAML** (`configs/data/load_washer.yaml`), plus
  q01/q99 and action_mask passed to the server (`server/runtime/server.py:17`). 60-D unified action.
- Tests: `xr1/tests/test_training_logic.py` covers loss finiteness with an empty mask and invalid-trajectory masking.
  Small but targeted.
- Serving: two servers. `deploy/server.py` uses **pickle over raw TCP** (unsafe). `xr1/mibot/server/runtime` uses
  length-prefixed `np.savez` with `allow_pickle=False` (safe). Eval scripts for RoboCasa, RoboCasa365 and VLABench
  dispatch many servers via tmux (`scripts/deploy.sh`).
- Pins `transformers==4.57.1` exactly.

---

## 11. RLinf (RLinf team, Tsinghua and others; includes pi-RL)
- URL: https://github.com/RLinf/RLinf. Apache-2.0. About 5.6k stars, **pushed today** (2026-11-05). About 1800 issues
  and PRs. DCO. Has CLAUDE.md and AGENTS.md.
- Scope: embodied, reasoning and agentic RL. Embodied models in `rlinf/models/embodiment/`: openvla, openvla_oft,
  openpi (pi0/pi0.5), pi0_fast, gr00t n1.5/1.6/1.7, starvla, dexbotic, lingbotvla v1/v2, evo1, abot_m0, molmoact2,
  psi0, **fastwam, dreamzero, cosmos3** (WAMs), and MLP/CNN/flow policies. Envs in `rlinf/envs/sim/`: ManiSkill,
  LIBERO, RoboTwin, CALVIN, MetaWorld, BEHAVIOR, IsaacLab, RoboCasa(365), Genesis, GenieSim, Habitat, D4RL, and a
  **world_model** env. Real-robot envs are in `rlinf/envs/real`.
- Algorithms: PPO (GAE, value head), GRPO, async PPO, SAC/CrossQ (flow), DSRL, DAgger, NFT, IQL, RLT (`rlinf/algorithms`,
  `rlinf/workers/actor/*`).
- **Placement** (`rlinf/utils/placement.py:30-66`; docs `concepts/execution_modes.rst`): COLLOCATED (all components
  on the same GPUs, time-sliced with offload/reload), DISAGGREGATED (dedicated GPU sets, pipelined), and HYBRID (any
  sets; e.g. `component_placement: {actor,env,rollout: all}` in `examples/embodiment/config/libero_10_ppo_openpi_pi05.yaml`).
  Ray-based `Cluster` and Worker groups, `Channel` for inter-worker data, and weight sync via CUDA IPC (collocated) or
  NCCL (disaggregated). `patch_syncer` sends compressed **weight diffs**
  (`hybrid_engines/weight_syncer/patch_syncer.py`). Rollout backends: HF, PhyAI, SGLang, vLLM. Training: FSDP/FSDP2 or
  Megatron.
- Env workers (`rlinf/workers/env/env_worker.py`): vectorized gym envs, `chunk_step`, auto-reset, fixed reset-state
  IDs for eval (`use_fixed_reset_state_ids`), pipeline stages (`pipeline_stage_num`), and a separate RTC env worker.
  Env and model deps are isolated by **one venv per (model, env)** (`requirements/install.sh embodied --model X --env Y`).
  Ray actors are processes.
- **Policy interface** (`rlinf/models/embodiment/base_policy.py`; docs `extending/new_model_fsdp.rst`):
  - `predict_action_batch(env_obs, mode="train"|"eval", compute_values=True) -> (actions[B,chunk,dim], result)`, where
    `result = {prev_logprobs, prev_values, forward_inputs:{chains, denoise_inds, tokenized_prompt, action, model_action, obs...}}`.
  - `default_forward(forward_inputs, compute_values=...) -> {logprobs, values, entropy}` (recomputed with grad).
  - `forward(forward_type=DEFAULT|SFT|SAC|SAC_Q|CROSSQ|IQL_*|NFT)` dispatch; optional `sft_forward`,
    `enable_torch_compile`, `capture_cuda_graph`.
  - Registration: `register_model("type", builder, category="embodied")`. The `RLINF_EXT_MODULE` env var re-imports
    the registration inside every Ray worker. Useful when RLinf is a dependency of *our* repo.
  - FSDP wrap hints: `_no_split_modules` and `_no_split_names`, or `fsdp_config.wrap_policy`.
- **Flow log-prob** (`openpi/sampling/rl_sampler.py`): converts the deterministic flow ODE step into Gaussian
  transitions. `flow_sde` (ODE→SDE with `noise_level`), `flow_noise` (learned noise std from `ExploreNoiseNet`),
  `flow_cps`, and `flow_ode` (std 0). `gaussian_logprob` is per element, with zero where sigma==0. Rollout either
  injects noise at one random denoise index (`denoise_inds`) or at all steps (`joint_logprob`)
  (`openpi/tasks/rl.py:178-304`). The policy must expose **prefix-cache / suffix split**: `build_prefix_cache`,
  `run_suffix`, `velocity_from_suffix` (`openpi/pi0.py:411-475`). This lets the VLM prefix be computed once and K
  suffix steps be recomputed. The value head runs on prefix pooled tokens or suffix tokens (`value_from_prefix` /
  `value_from_suffix`).
- Reward: env success (chunk-level reward), optional reward-model workers (`rlinf/workers/reward`,
  `EmbodiedRewardWorker`/API reward), and value models (RECAP/STEAM).
- Checkpoints: FSDP `.pt` with converters to HF (`rlinf/utils/ckpt_convertor/fsdp_convertor/convert_pt_to_hf`).
  `runner.resume_dir`.
- Tests/CI: GitHub workflows for unit, e2e (embodied, SFT, offline RL, agent), docker-build, lint and scheduler.
  `tests/parity_tests` batch-runs (env, model) experiments and compares them to baselines. Robot mocks are in
  `tests/robot_mocks`.
- **Issues (very instructive, mostly correctness):**
  - #1804: joint log-prob is *averaged* over denoise steps instead of summed. That changes the PPO ratio to
    r^(1/(K+1)). The same pattern appears in `lingbotvla_action_model.py:1150 log_probs.mean(dim=1)` [inferred: dim 1 = denoise steps].
  - #1649: bf16 params with in-place AdamW round away about 98% of action-expert updates at lr 5e-6. Only the fp32
    heads actually train. fp32 master weights are blocked by a config validator.
  - #1691: FSDP2 low-precision grads are never clipped.
  - #1568: the critic loss silently broadcasts [B] against [B,1].
  - #1564: the entropy bonus is multiplied by the micro-batch size.
  - #1471: approx_kl and clip_frac are inflated by action_dim x chunks (mean vs sum aggregation).
  - #1529: value_clip_ratio is always 0.
  - #1685: `actor.seed` doesn't seed rollout or actor workers.
  - #1725: exact GELU vs tanh GELU between openpi and the re-implementation (`openpi_rlinf`).
  - #1694: SFT augmentation is a no-op when rng=None.
  - #1709 and #1516: world-model env bootstraps V(s_T) at task end, and auto-reset restarts all envs but reports done
    only for one.
  - #1511 and #1548: requests to decouple WM inference and reward inference from the env process.
  - #1592: OpenWAM integration is blocked on CI, Docker and DCO.
  - #1562: a refactor removed 30 unit-test files.
- Copy: the policy interface; placement modes; the per-denoise-step Gaussian log-prob abstraction; per-(model, env)
  venvs; parity tests against baselines. Avoid: re-implementing upstream models (activation drift); silent shape
  broadcasting; aggregation-convention bugs (mean vs sum); bf16 master weights.

## 12. SimpleVLA-RL (PRIME-RL; ICLR 2026)
- URL: https://github.com/PRIME-RL/SimpleVLA-RL. MIT. About 1.9k stars, last push 2026-01.
- A veRL fork (`verl/`). Ray single-controller with colocated actor/rollout/ref (`WorkerDict`) and FSDP with
  param/grad/optimizer offload. Model: OpenVLA-OFT with **tokenized actions**, so the log-prob is the token log-softmax
  (`verl/workers/actor/dp_rob.py:160-172`; action_token_len 7 x chunks 8). Sampling uses temperature 1.6.
- Envs: LIBERO env per trial is spawned as a `multiprocessing.Process` **inside the rollout worker** and fed through
  queues (`verl/workers/rollout/rob_rollout.py:334-370, 772-800`). RoboTwin 2 is supported via
  `copy_overwrite_robotwin2.sh` (patches third-party code).
- Algorithm: GRPO with binary outcome reward (success), **dynamic sampling filter** that keeps groups with accuracy in
  [0.1, 0.9] (`data.filter_accuracy`), asymmetric clip (0.2/0.28), no KL, no entropy.
- `examples/overwrite_vla_ckpt_utils.sh` **copies modeling .py files into the user's checkpoint directory**, which is
  a trust_remote_code hack.
- Issues: possible **train-on-test leakage**: LIBERO init states for RL are the benchmark test init states (#34).
  `do_sample` stays False so temperature is ignored (#35). Memory leaks and OOM from env processes (#27, #30, #47).
  torch conflicts between openvla-oft, verl and RoboTwin (#50, #53, #74). Multi-node batch mismatch (#32).

## 13. VLA-RL (GuanxingLu/vlarl)
- URL: https://github.com/GuanxingLu/vlarl. Apache-2.0. About 465 stars, stale (2025-09).
- Single file `ppo_vllm_ray_fsdp_v3.py` (2k lines, open-instruct style). Ray actors with FSDP for actor and critic,
  **vLLM engines for rollout** with NCCL weight broadcast (`utils/vllm_utils2.py`), a vectorized LIBERO env pinned to
  a GPU (`envs/libero_env.py`, `env_gpu_id`), a curriculum wrapper (`envs/wrappers.py`), and an optional
  **process reward model** (`models/prm.py`) for dense reward. Tokenized OpenVLA only.

## 14. RL4VLA (gen-robot)
- URL: https://github.com/gen-robot/RL4VLA. MIT. About 300 stars, stale (2025-08). Research code for "What can RL
  bring to VLA generalization".
- `SimplerEnv/simpler_env/train_ms3_ppo.py`: PPO on OpenVLA with LoRA (rank 32) and a value head. GPU-parallel
  ManiSkill3 (64 envs on GPU). Policy API `get_action(obs, deterministic) -> (value, action, logprob)`. Rollout buffer
  with GAE. Eval on OOD object/scene/instruction splits (`eval(obj_set)`). Bundles patched ManiSkill and SimplerEnv
  copies.
- Lesson: OOD-split eval (vision, semantics, execution) is the right way to measure *generalization* gains from RL.

## 15. WMPO (WM-PO; ICLR 2026), plus VLA-RFT and World-Env (not cloned)
- URL: https://github.com/WM-PO/WMPO. Apache-2.0, last push 2026-01. A veRL fork like SimpleVLA-RL.
  `verl/workers/rollout/robwm_rollout.py` uses an **action-conditioned OpenSora video world model as the env**
  (`run_wm_inference`: VAE-encode init frame; loop: VLA acts → WM samples next latent chunk conditioned on normalized
  actions → decode). Reward comes from a **VideoMAE success classifier** sliding over generated video
  (`predict_success`, `reward_model/`). GRPO.
- VLA-RFT (https://github.com/OpenHelix-Team/VLA-RFT) and World-Env (https://github.com/amap-cvlab/world-env) are the
  same idea: a learned world model as simulator [not inspected].
- Relevance: "imagination" used for *training* (WM as env) differs from WAM test-time imagination. The base repo's
  video backbone could serve both roles. RLinf already has a `world_model` env type (`rlinf/envs/sim/world_model`).

---

## 16. What an RL post-training framework needs from our base repo's policy interface
(Synthesized from RLinf `base_policy.py` and `openpi/tasks/rl.py`, SimpleVLA-RL `dp_rob.py`, RL4VLA `get_action`, and WMPO.)
1. **Batched, env-facing `predict_action_batch(obs_batch, mode, generator/seed)`** returning `(actions [B,H,D_env] in
   env units, aux)`. Un-normalization and env-convention adapters (gripper sign, rotation format) must live in a
   declared per-embodiment transform, **not** inside the model. RLinf's FastWAM wrapper hand-codes LIBERO gripper
   inversion (`fastwam_policy.py:448-452`).
2. **Replayable sampling record**: `aux.forward_inputs` must contain everything needed to recompute the log-prob
   deterministically. That means processed obs/tokens, the **full denoising chain** `x_K..x_0`, which steps were
   stochastic (`denoise_inds`), the noise levels, the model-space action before post-processing, and the RNG seed.
3. **Stochastic sampler with tractable per-step log-prob**: a sampler interface `step(x_t, t, cond) -> (mean, std)`
   supporting ODE, SDE (noise_level), learned-noise and CPS. Return per-element log-probs plus a valid-dim mask, and
   leave the aggregation (sum over steps and dims) to the algorithm. This avoids RLinf #1804 and #1471.
4. **Split forward for efficiency**: `encode_prefix(obs) -> cache` (VLM or video backbone, computed once) and
   `denoise_step(cache, x_t, t)` (action expert). For WAMs this generalizes to `(video_latent_cache, action_cache)`,
   with a flag to skip video denoising at RL time (the "representation vs imagination" ablation knob).
5. **Value head hooks**: `value(cache)` from prefix pooled features and/or suffix features, with detach options. The
   critic must be separable from the actor for FSDP wrapping and LR groups.
6. **Recompute path under grad**: `evaluate(forward_inputs) -> {logprob, entropy, value}` must be numerically identical
   to rollout-time (same dtype policy, same attention masks). Test it with a parity unit test. Keep fp32 master weights
   (RLinf #1649) and clip grads in all precisions (#1691).
7. **Weight export and sync**: a stable `named_parameters` layout, FSDP wrap hints (`_no_split_modules`), and HF/
   safetensors export so rollout engines (HF, SGLang, vLLM) can receive weights or diffs. Enable `torch.compile` and
   CUDA graphs for rollout.
8. **Real-time options**: prefix-conditioned sampling (RTC) and fixed action-execution horizon, so RL trains the same
   execution regime that is deployed.
9. **Seeding and reset hygiene**: an explicit RNG per call; train/eval reset-state IDs that are disjoint and recorded
   (SimpleVLA-RL #34; RLinf #1685).
10. **Registration without forking**: a plugin entry point (like `RLINF_EXT_MODULE`) so an RL framework can import our
    policy in each worker process without vendoring or re-implementing it. Re-implementation causes drift
    (RLinf #1725, GELU).
