# Cross-cutting infrastructure survey for a WAM/VLA training framework (Nov 2026)

**Scope.** This survey covers four areas: data formats and loaders, video-DiT training infrastructure, evaluation harnesses, and experiment management and reproducibility. It is meant to inform a new open-source framework for World Action Models: a Wan2.2-5B or 14B backbone with an action expert of about 1B parameters, joint flow matching, and sequences of roughly 3K to 10K tokens.

**Method.** I read the code, docs, and GitHub issues of shallow clones under `scratchpad/repos/` (HEADs from Jun to Nov 2026; nothing was installed or run), plus `gh` issue searches and the official docs. Anything marked **(inferred)** is reasoning, not verified fact. Every other claim cites a file or issue. Sections 1 to 3 were researched by parallel sub-agents and spot-checked: Wan2.2 `vae_stride=(4,16,16)`, FastVideo #1950, VeOmni #420, lerobot #5187, and the vla-eval pitfalls doc all exist as cited. Section 4 was researched directly.

## 0. Recommended default stack (summary)

| Layer | Default | Borrow from | Main alternative or trade-off |
|---|---|---|---|
| Raw robot data | LeRobot v3 layout (parquet + multi-episode mp4, `meta/episodes`), read by **our own reader** with integer frame addressing | lerobot `datasets/`, #5187, #4976 | RLDS: avoid, because of TF, RAM growth, and no resume |
| Egocentric/human video | Same layout, `has_action=False`, prompt prefix and embodiment tag | dreamzero `dreamzero_cotrain.py`, lingbot-va masks | |
| Action space | Named-slot unified space + per-dim mask + optional per-embodiment projectors; per-embodiment q01/q99 stats | Being-H0.5 slots, GR00T `modality.json` and `EmbodimentTag`, openpi quantile norm | Fixed-scale ee6d with no stats (X-VLA): simpler, but brittle |
| Mixtures | `mix_ratio × len^α` weights over (dataset, episode, anchor) indices; seeded counter-based permutation; resume = (epoch, offset) | GR00T `factory.py`, octo `sample_from_datasets`, MosaicML streaming resume semantics | MosaicML `streaming` as-is for remote shards |
| Decode | torchcodec CPU in workers, batched `get_frames_at`, approximate seek or frame mappings, decoder LRU, native resize; short-GOP re-encode | lerobot `video_utils.py`, torchcodec `performance_tips.py` | NVDEC only in the main process; A100 has no AV1 NVDEC (torchcodec #1609). decord is dead |
| Latents/text | Always cache text embeddings (deduped). VAE latents are an optional, versioned derived cache in Parquet/Lance shards | FastVideo preprocess Parquet, lingbot-va `frame_ids`, DiffSynth split training | Online VAE (cosmos, FastWAM, dreamzero) for ablations and augmentation |
| Sharding | FSDP2 `fully_shard` per block, HSDP `(replicate, shard=8)`, bf16 params with fp32 reduce, meta init + streamed HF load | torchtitan `distributed/fsdp.py`, FastVideo `fsdp_load.py` | DeepSpeed ZeRO-2/3 (most WAM repos): easy offload, but replicated params, Wan ZeRO-3 bugs, poor DCP/compile composition |
| Sequence parallel | Ulysses, off by default, degree in {2,4,8} dividing heads; shard all token-wise ops; global flex BlockMask after all-to-all | torchtitan `cp_attention.py`, FastVideo `attention/layer.py` + #1950/#1951 | Ring/all-gather-KV CP only well above 64K tokens |
| Attention | flex_attention with cached BlockMasks for WAM masks; FA3/cuDNN fast path for dense segments | lingbot-va, dreamzero, FastVideo causal Wan | Dense bool-mask SDPA (FastWAM, OpenWAM): avoid, since it has O(S²) memory and no flash kernel |
| Remat / compile | Full per-block AC by default, selective (save attention outputs) optional; per-block `torch.compile(fullgraph)`; shape buckets bound recompiles | FastVideo `activation_checkpoint.py`, VeOmni `compile_decoder_blocks`, cosmos SAC | |
| EMA | fp32 sharded EMA through DCP, multiple decays / power EMA | torchtitan `optim/ema.py`, cosmos power EMA, FastVideo post-hoc EMA | CPU-offloaded EMA shard |
| Checkpoint | DCP async (pinned) for model, optimizer, sched, EMA, and dataloader state, then per-rank RNG, then a `.complete` marker; exporter to bf16 safetensors | FastVideo `train/utils/checkpoint.py`, torchtitan checkpointer | |
| MFU | Analytic FLOPs with BlockMask-aware attention pairs | FastVideo `performance.py`, torchtitan `metrics.py` | |
| Config | Typed dataclass configs + Python recipe registry + thin tyro CLI; fully resolved config, git SHA, and lockfile hash saved per run | torchtitan config README, openpi `config.py` | Hydra (FastWAM, cosmos): better sweeps and composition, weaker typing |
| Train/deploy | Self-contained checkpoint dir: weights, resolved config, processor (stats, action spec, cameras, encoder ids), provenance | lerobot processor pipeline, GR00T `processor.save_pretrained`, openpi assets | |
| Eval | vla-evaluation-harness as the substrate (docker per benchmark, websocket+msgpack, DimSpecs, sharding); openpi-compatible endpoint for real robots and RoboArena | allenai vla-evaluation-harness, openpi serving | |
| Tests | Equivalence vs upstream Wan, tiny-model train + resume bitwise test, SP=1 vs SP=2 loss parity, golden actions, data golden tests, eval smoke | torchtitan `loss_compare.py` + Fake-PG CI, lerobot backward-compat artifacts, openpi `train_test.py` | |

## 1. Data formats and loaders for robot data

Paths are relative to each repo under `scratchpad/repos/`, which also contains the extra shallow clones `streaming` (mosaicml), `webdataset`, and `data` (torchdata). "(inferred)" marks conclusions I did not verify directly.

### 1.1 LeRobot dataset v3 (lerobot @ 9e5ee98, 2026-11-04, `CODEBASE_VERSION="v3.0"` in `datasets/dataset_metadata.py:64`)

**Layout** (`datasets/utils.py:92-183`)
- `meta/info.json`: schema, fps, and path templates.
- `meta/stats.json`
- `meta/tasks.parquet`
- `meta/episodes/chunk-XXX/file-YYY.parquet`
- `data/chunk-XXX/file-YYY.parquet`
- `videos/{key}/chunk-XXX/file-YYY.mp4`

Size limits are 1000 files per chunk, 100 MB per data file, and 200 MB per video file. Each mp4 and parquet file holds **many episodes** (`docs/source/lerobot-dataset-v3.mdx:315-317`).

There is also a new optional **Lance backend**: `"storage_format":"lance"`, a `frames.lance` table plus a blob-encoded `videos.lance` table, read in place from hf:// or object stores. It is read-only and produced with `lerobot-lance-convert` (`lance_backend.py`).

**Frame-to-video mapping**
- Each episode row stores the `dataset_from/to_index`, the data chunk and file, and per-camera `videos/{key}/chunk_index, file_index, from_timestamp, to_timestamp`.
- `DatasetReader._query_videos` (`dataset_reader.py:429-460`) shifts the episode-relative timestamps by `from_timestamp`, then decodes. Cameras are decoded in a thread pool because decoding releases the GIL.
- torchcodec decoding converts each timestamp to an index (`round(ts*fps)`), calls `get_frames_at`, and checks `|ts-pts| <= tolerance_s` (default 1e-4). On failure it raises `FrameTimestampError` (`video_utils.py:440-477`).
- Decoders sit in an LRU `VideoDecoderCache` (size 100, env `LEROBOT_VIDEO_DECODER_CACHE_SIZE`), opened with `seek_mode="approximate"` over fsspec.

**Action chunks**
- `delta_timestamps` are converted to integer offsets (`feature_utils.py:218`). The window is clamped to the episode, and a `{key}_is_pad` mask is returned (`utils.py:146-160`).
- openpi builds `{key: [t/fps for t in range(H)]}` (`openpi/src/openpi/training/data_loader.py:141-146`).

**Encoding defaults** (`configs/video.py:84-97`): `libsvtav1`, yuv420p, **g=2**, crf 30. The backend is torchcodec when FFmpeg loads, otherwise pyav. `video_reader` is now an alias for pyav, and depth decoding is pyav-only.

**`StreamingLeRobotDataset`** (`streaming_dataset.py`, `docs/source/training_dataset_streaming.mdx`)
- Each rank gets a deterministic, frame-balanced set of whole episodes, and workers within a rank are disjoint.
- An `ExactCoveragePool` (`streaming/episode_pool.py`, 32 episodes per rank) visits each frame exactly once per epoch.
- Parquet rows and MP4 byte ranges are fetched using a revision-keyed **MP4 index sidecar** (`lerobot-build-mp4-sidecar`, published on a `lerobot-sidecars` branch). The default budget is 8 GB per rank.
- `state_dict()` saves `{epoch, offset, batch_size}`. Resume requires the same seed, pool, topology, and worker count, and random image transforms are not restored (`:958-990`).
- Memory measured on a 3-camera dataset: about 8 GB with 4 workers versus about 3 GB with 1.
- Open issues: #3599 (s3/gs URIs), #3686 (batched windows). Fixed: #4524.

**Known problems (GitHub issues)**

Timestamp addressing:
- #3177: cumulative float drift in `from_timestamp` on concatenated mp4s.
- #3513: hardware timestamps cause an IndexError.
- **#4976** (open): bad episode offsets *silently* return wrong frames and cross-episode actions with `is_pad=False`.
- #5039: `berkeley_autolab_ur5` v3 has 28 episodes pointing past the end of their video file.
- **#5187** (DATA-04): an audit of 38 Hub datasets (1.0M rows) recommends **integer frame addressing**, `start_frame=round(from_timestamp*fps)+frame_index`, with conversion to seconds only at the decoder. Snapping to k/fps would fail 63% of rows on `xarm_*`. PR #4882 implements this.

Throughput:
- #1623: AV1 decode is about 5× slower than image loading on 4×480p ALOHA.
- #2282: 0.3.4 regression.
- #2895: `hf_dataset[indices][key]` was about 40× slower than `select()`. It is now fixed with cached single-column views (`dataset_reader.py:322-347`).
- #5189: an H200 profile found torchcodec with 4 workers does *not* stall ACT/SmolVLA. Host RAM scales with `workers × prefetch × batch_bytes`.
- PR #4549: batched `__getitems__`.

Multi-dataset:
- `MultiLeRobotDataset` is **deactivated** (`factory.py:115,202`) and only kept the intersection of features.
- Roadmap #3832 plans weighted sampling, key mapping, padding absent keys, and per-robot stats (DATA-12); first-class egocentric data (DATA-07); and fewer files per camera to reduce read amplification (DATA-11).

**Norm stats**
- `compute_stats.py` keeps per-episode min/max/mean/std/count plus histogram quantiles q01/q10/q50/q90/q99 (5000 bins).
- `aggregate_feature_stats` (~605-650) uses a count-weighted mean and the parallel variance formula.
- For quantiles it takes a **conservative envelope** (min of the low quantiles, max of the high ones). The code comment says these are "bounds… not global quantile estimates".
- Available modes: MIN_MAX, MEAN_STD, IDENTITY, QUANTILES, QUANTILE10.

**Recommendation**
- Use the v3 layout as the interchange format for robot data and read it natively, but write your own reader:
  - Use integer frame addressing (#5187).
  - Validate episode metadata against the data at load time (#4976, #5039).
  - Read tabular data through single-column Arrow views.
  - Decode with batched `get_frames_at`.
- Build your own mixture layer.
- Store histograms so that global quantiles can be computed exactly when merging.

### 1.2 RLDS / dlimp / OXE (octo, openvla)

**Octo pipeline** (`octo/data/dataset.py`)
1. `make_dataset_from_rlds`: restructure, standardize, and normalize per dataset.
2. Trajectory transforms (chunk, goal relabel, subsample) on `.repeat()`.
3. `.flatten()` to frames.
4. `dl.DLataset.sample_from_datasets(datasets, sample_weights).shuffle(buffer)` (577-580).
5. Frame transforms (decode, resize, augment).
6. Sequential `.batch()` ("parallel batch seems to use much more memory").
7. `with_ram_budget(1)`, `ignore_errors()`.

**Mixtures and weights**
- Threads are allocated in proportion to the weights. `balance_weights=True` multiplies each weight by the dataset's frame count.
- Mixtures are manual lists, e.g. `OXE_MAGIC_SOUP` (fractal 0.54, kuka 0.83, bridge 1.0, taco_play 2.0…) in `oxe/oxe_dataset_mixes.py`.

**Cross-embodiment and normalization**
- Per-dataset `oxe_standardization_transforms.py` maps each dataset to an `ActionEncoding` (EEF_POS / JOINT_POS…).
- An `action_normalization_mask` keeps the gripper raw.
- Norm types: `NORMAL`/`BOUNDS` (octo); openvla adds `BOUNDS_Q99` (q01/q99 → [-1, 1], `prismatic/vla/datasets/rlds/utils/data_utils.py:53,76-83`).
- Stats are cached as JSON keyed by a sha256 of `hash_dependencies` (`octo/.../data_utils.py:81-111`).
- `chunk_act_obs` builds `[T, window, horizon, A]` plus `timestep_pad_mask` (`traj_transforms.py:11-60`).

**Determinism and resume**
- dlimp sets `deterministic=False` with autotune, and the iterator is not checkpointable.
- openvla's `RLDSDataset` is an `IterableDataset` without a DistributedSampler. Each rank builds its own shuffled stream (openvla #4), so streams are independent rather than disjoint and there is no mid-epoch resume (inferred).

**RAM**
- Shuffle buffers are 256k by default (openvla `prismatic/conf/vla.py:75`: "100K for Bridge, 1M for OXE"), 100k for fine-tuning, and 500k for octo pretraining.
- Steady RAM growth is reported in openvla #4 and #167 ("common for RLDS… tensorflow"). octo #54 reports slow multi-GPU PyTorch wrapping.
- openpi keeps RLDS only for DROID (`droid_rlds_dataset.py`).

**Recommendation**
- Drop TF.
- Port these ideas: frame-level weighted interleave, per-dataset standardization functions, a normalization mask, q01/q99 bounds, and stats cache keys built from a hash of transforms and config.
- Replace the shuffle buffer with index-level shuffling so RAM stays bounded and resume is exact.

### 1.3 Mixtures and cross-embodiment action spaces

**openpi**
- One LeRobot repo per config, processed as `repack → data_transforms → Normalize → model_transforms`.
- `use_quantile_norm = model_type != PI0` (`config.py:187`), with `(x-q01)/(q99-q01+1e-6)*2-1` (`transforms.py:142-145`).
- `PadStatesAndActions` pads to the model dim, and unnormalize passes extra dims through (`transforms.py:179-181, 328`). `DeltaActions`/`AbsoluteActions` take masks.
- Stats are written to `assets/<asset_id>/norm_stats.json` and copied into the checkpoint.
- Multi-dataset support is still an open question (#809).

**Isaac-GR00T N1.7**
- `modality.json` maps slices of flat state/action vectors to named parts and maps cameras (`examples/SO100/modality.json`).
- `EmbodimentTag` selects a `CategorySpecificLinear` per-embodiment encoder/decoder (`model/modules/embodiment_conditioned_mlp.py:59`). Max action/state dim is 132, with up to 32 embodiments (`configs/model/gr00t_n1d7.py:74-133`).
- Weight per dataset = `relative_length × mix_ratio`, or w ∝ len^α via `ds_weights_alpha` (`data/dataset/factory.py:70-85`).
- `ShardedMixtureDataset` requires the **same seed on all ranks**: its schedule is partitioned by `i % (world*workers)`, and per-rank seeds silently duplicate or skip data (`sharded_mixture_dataset.py:171-190`).
- Stats are merged per embodiment (sampling-weighted mean/std, q01/q99 envelope).
- Decoding uses torchcodec and snaps to the 1/fps grid with 1% tolerance (`gr00t/utils/video_utils.py:85-115`).

**X-VLA**
- A hard-coded `DATA_WEIGHTS` dict (`datasets/domain_config.py`) drives `random.choices` over infinite generators.
- `domain_id` selects soft prompts.
- Actions use a fixed 20-D `ee6d` space with fixed scales (XYZ 500, ROT 10) and **no data statistics** (`models/action_hub.py:109-130`).

**Other repos**
- **wall-x**: named `dof_config` blocks plus `dof_mask[B,H,total_dof]`.
- **starVLA**: GR00T-style `(dataset, weight, robot_config)` mixtures. It still defaults to decord. UMI data is padded with an `action_mask`.
- **Being-H0.5**: a 200-D semantic **slot** action space (EEF, grippers, dex hands, joints; unused slots are zero), with a per-element `padded_action_mask` (`BeingH/dataset/base_dataset.py:386-458`, `docs/unified_action_space.md`). Human hand motion serves as pseudo-actions (inferred from file names).

**Video-only (no-action) data**
- **DreamZero** is the cleanest:
  - When there is no action, `_prepare_action` returns zeros with an all-False `actions_mask`, padded to `max_action_dim` with a per-dim mask (`groot/vla/model/dreamzero/transform/dreamzero_cotrain.py:474-500`).
  - A per-sample `has_real_action` flag gates the action loss: `loss = dynamics + mean(mse*action_mask*has_real_action)` (`action_head/wan_flow_matching_action_tf.py:612,780-800`).
  - Human data is marked by embodiment and a prompt prefix. Multi-view robot data is tiled into one frame, and the prompt describes the layout.
- **lingbot-va**: actions are scattered into a unified channel layout, and `actions_mask` zeroes the noisy latents, targets, and inputs (`wan_va/train.py:168-208,287-292`).
- **FastWAM and cosmos-policy** have no video-only path. cosmos-policy mixes demonstrations with success/failure rollouts by probability (`datasets/libero_dataset.py:75-104`).

**Recommendation**
- Use a named-slot unified action/state space with a per-embodiment spec file.
- Every dataset returns `action`, `action_dim_mask[A]`, `has_action`, and `is_pad[H]`.
- Loss = `video_loss + Σ(mask·has_action·¬is_pad·action_loss)/Σmask`.
- Add per-embodiment in/out projectors (GR00T) optionally, on top of the slots.
- Mixture weights = `mix_ratio × len^α`, plus explicit overrides.
- Keep stats per embodiment, stored in checkpoint assets, with q01/q99 as the default normalization.

### 1.4 Video decode throughput

**torchcodec** (0.18.0a0 in repo; v0.15–0.17 released Jul–Sep 2026; `examples/decoding/performance_tips.py`)
- Prefer the batch APIs (`get_frames_at`, `get_frames_in_range`, `get_frames_played_at`).
- Seek modes: `exact` scans the file at construction, while `approximate` uses header metadata and is dramatically faster for long videos. **Custom frame mappings** give exact seeking at approximate-mode cost.
- Other knobs: `num_ffmpeg_threads`, multi-proc or multi-thread across videos, and decoder-native Resize/crop.
- **CUDA decoding**: `device="cuda"` uses NVDEC, now the default `"nvdec"` backend (since 0.12; `decoders/_decoder_utils.py:24-60`).
  - It is worth it for high resolution or when the CPU is saturated. It is not worth it for small frames, when you need bit-exactness against CPU, or when the GPU is busy.
  - It may **silently fall back to CPU**; check `decoder.cpu_fallback`.
  - LeRobot warns that using CUDA inside DataLoader workers causes CUDA init errors (`video_utils.py:432`).
  - torchcodec #1609: AV1 fails or falls back on A100, whose NVDEC has no AV1 support. That conflicts with LeRobot's AV1 default.
- Samplers: `torchcodec.samplers.clips_at_random_indices/timestamps`.

**Alternatives**
- **decord** was last pushed 2024-07 and last released 2021 (v0.6.0), so it is effectively unmaintained.
- **PyAV** is needed for encoding and depth. It is slower for random access.

**Recommendation**
- Decode with torchcodec on CPU in DataLoader workers: approximate mode or precomputed frame mappings, an LRU of open decoders, one batched `get_frames_at` per camera per clip, and decoder-native resize to the VAE input size.
- Re-encode training copies with a short GOP (≤8), no B-frames, and faststart.
- Use H.264/HEVC where NVDEC must work on A100.
- If you use GPU decode, run it only in the main process on a side stream, fed with CPU-prefetched byte ranges (inferred design).
- Benchmark tools: `lerobot/benchmarks/video`, `torchcodec/benchmarks/decoders/gpu_benchmark.py`.

### 1.5 Generic streaming formats and resumability

| Format | Mixing | Deterministic mid-epoch resume |
|---|---|---|
| **MosaicML streaming** (active, 2026-11-03) | `Stream(proportion=/repeat=/choose=)`; `batching_method` random/stratified/per_stream/device_per_stream | **Yes.** `StreamingDataset.state_dict(num_samples)` plus `StreamingDataLoader`. Elastic across node counts via `num_canonical_nodes`. Block-bounded shuffles (py1e, py1br, py1s, py2s). `replication` handles TP/SP groups (`base/dataset.py:281-312, 778`) |
| **WebDataset** (2026-02) | `RandomMix(probs)`, `RoundRobin` (`mix.py`) | **No.** Resume is an open request (#271); `wids` is the workaround. vla_foundry works around it by re-sampling a shard list per "checkpoint interval" |
| **HF datasets streaming** | `interleave_datasets(probabilities, stopping_strategy=…)` | `state_dict()` records shard and offset, **but shuffle-buffer contents are lost on resume** |
| **torchdata** | `nodes.MultiNodeWeightedSampler` (seeded, stateful) | `StatefulDataLoader` aggregates per-worker state but "not across ranks". Without dataset/sampler `state_dict` it naively fast-forwards |

How other repos use these:
- FastVideo and VeOmni use `StatefulDataLoader`. FastVideo's map-style dataset has a guarded `state_dict` (`parquet_dataset_map_style.py:266-320`), but the iterable one has a "TODO resume".
- Open-Sora's sampler resumes via `last_micro_batch_access_index` (`opensora/datasets/sampler.py:58-161`).
- torchtitan's loader is now Grain-backed.

**Recommendation**
- Index map-style over `(dataset, episode, anchor_frame)`.
- Use a counter-based permutation (Feistel or seeded block shuffle keyed by `(seed, epoch)`) and a seeded weighted dataset schedule.
- Resume state is then just `(epoch, global_sample_offset)`, which is exact and elastic across world sizes (the MosaicML idea). Wrap it in `StatefulDataLoader`.
- Keep a LeRobot-streaming-style episode pool for the remote/object-store path.

### 1.6 Precomputing VAE latents and text embeddings

**What each repo does**

| Repo | Approach |
|---|---|
| DiffSynth-Studio | "Split training", documented as experimental. `--task sft:data_process` runs the VAE and text encoder and saves `{rank}/{id}.pth` per sample; `sft:train` then reads that cache (`diffusion/runner.py:122-160`, `docs/en/Training/Split_Training.md`) |
| FastVideo | Offline preprocessing (`pipelines/preprocess/*`, `docs/training/data_preprocess.md`) into **Parquet** rows with `vae_latent_bytes/shape/dtype` and `text_embedding_bytes/shape/dtype` (`preprocess_pipeline_base.py:208-227`). Fixed max H/W, `num_frames=77`, `train_fps=16`, `samples_per_file` |
| Open-Sora | Opt-in `cached_video`/`cached_text` with per-sample `.pt` paths (`datasets/datasets.py:250-300`); online by default |
| VeOmni | `training_task ∈ {online_training, offline_embedding, offline_training}` (`trainer/dit_trainer.py:142-194`); `*.tensors.pth` |
| cosmos-predict2.5 | Fully online (`self.encode(raw_state)` every step, `text2world_model_rectified_flow.py:805-816`); text encoder online if `compute_online`; webdataset on S3 |
| FastWAM | VAE online (batched, 33 frames, 224×448 two-camera tile); **T5 cached** via `scripts/precompute_text_embeds.py`. README: on-the-fly T5 costs about 10% throughput |
| DreamZero | Online tiled VAE |
| lingbot-va | **Fully offline**. Wan2.2-VAE latents plus `text_emb` per `(episode, start, end)` segment in `latents/chunk-XXX/{cam}/episode_{i}_{s}_{e}.pth` (bf16 `[N,C]`, latent dims, `frame_ids`, fps/ori_fps). About 256² at 5–15 fps. **Samples whose latent file is missing are silently skipped** (README:290, 324-365) |
| cosmos-policy | T5-embedding pickle keyed by instruction string |

**Numbers** (configs verified; arithmetic by the data agent)
- Wan2.2-VAE (TI2V-5B): stride (4,16,16), z_dim 48 (`wan/configs/wan_ti2v_5B.py:17`, `modules/vae2_2.py:892`). The DiT patchify then gives 4×32×32 per token.
- Wan2.1-VAE (A14B): (4,8,8), 16 channels.
- A bf16 latent is **32× smaller** than uint8 RGB for Wan2.2 and 24× smaller for Wan2.1.
- At 256²: about 6 KB per latent frame, about 92 KB/s per camera at 15 fps, so **about 330 GB per 1,000 h per camera**. At 480×640: about 1.5 TB per 1,000 h per camera.
- A padded umT5-XXL embedding (512×4096 bf16) is 4 MiB per prompt. Store it unpadded and dedupe by task string.
- Latents are likely several times larger than AV1 crf30 mp4 (inferred).

**Trade-offs**
- Caching costs:
  - It freezes crop, resolution, fps, clip boundaries, and view tiling.
  - The Wan VAE is causal: the first frame is encoded differently, so cached clips cannot be re-sliced at arbitrary offsets (inferred).
  - It loses pixel augmentation.
  - It locks in the VAE version and its latent mean/std (`vae2_2.py:805`).
  - It needs cache keys (lingbot's filename scheme has none).
- Online encoding costs VAE FLOPs and memory every step, but allows mixed resolution and fps, augmentation, and VAE swaps.

**Recommendation**
1. Always cache text embeddings, deduped and keyed by `(encoder_id, text)`.
2. Make the VAE cache an optional **derived artifact** of a LeRobot-v3 dataset, keyed by `(dataset_revision, vae_id+weights_hash, resolution, fps, clip_len, view_layout, start_offset_grid)`. Store bf16 latents in Parquet/Lance shards with byte columns (FastVideo-style), not one `.pth` per sample.
3. Default to online encoding for ablations, and use the cache for large fixed-recipe pretraining.
4. Store `frame_ids` and the action alignment in the cache.
5. Fail loudly (never skip silently) on missing cache entries, and report coverage.
## 2. Large-scale video-DiT training infrastructure

Repo paths are relative to `scratchpad/repos/`. HEAD dates come from the shallow clones. Anything not verified directly is marked "(inferred)".

### 2.1 Per framework

**DiffSynth-Studio** (modelscope, HEAD 2026-11-04)
- **Parallelism.** It is built on HF accelerate plus DeepSpeed, with no FSDP path and no SP/TP during training. `diffsynth/diffusion/runner.py` uses `accelerator.prepare(...)`.
  - Wan 14B full fine-tuning: `examples/wanvideo/model_training/full/accelerate_config_14B.yaml`, i.e. ZeRO-2 with optimizer and params offloaded to CPU, bf16, 8 procs. A ZeRO-3 config with `zero3_save_16bit_model` is also provided.
  - Wan2.2-A14B MoE trains its high-noise and low-noise experts as separate runs, split by `--max_timestep_boundary 0.417`.
  - USP via xDiT/yunchang (`utils/xfuser/xdit_context_parallel.py`) exists for inference only. TP is requested in #712, which is still open.
- **Activation checkpointing and offload.** `core/gradient/gradient_checkpoint.py` checkpoints per block (torch or deepspeed) and optionally offloads via `save_on_cpu()`. `OffloadTrainingManager` (`docs/en/Training/Offload_Training.md`) offloads weights layer by layer, single-GPU only. "Split training" (`Split_Training.md`) caches VAE and text-encoder outputs in a first stage.
- **Attention.** The registry in `core/attention/` covers FA, Sage, xformers, SDPA, and flex (lazily compiled, takes a `block_mask`).
- **Checkpoints.** Only trainable weights are saved, as safetensors (`diffusion/logger.py`). There is no optimizer, RNG, or data state; resume is weights-only (#987). No EMA, no MFU.
- **Open issues.** 14B OOMs: #812, #563, #903 (even 8×H200), #1010. ZeRO-3 shape bugs: #687, #711. Others: NaN in 5B full FT (#983), NCCL timeout (#489).
- **Verdict.** Fine as a single-GPU/LoRA baseline and as the reference Wan2.2 training implementation. It does not scale.

**FastVideo** (hao-ai-lab, HEAD 2026-11-05)
This is the most complete video-DiT stack of the group. The new modular trainer is `fastvideo/train/` (see its README).
- **Sharding.**
  - FSDP2 `fully_shard` with an HSDP mesh `(replicate, shard)` (`models/loader/fsdp_load.py:446-466`).
  - Meta-device init, then HF safetensors are streamed into the shards (`load_model_from_full_model_state_dict`). Each model declares its wrap targets via `_fsdp_shard_conditions`.
  - `MixedPrecisionPolicy(param, reduce, output, cast_forward_inputs=False)`, optional `CPUOffloadPolicy`, and a DDP strategy (`train/utils/distributed_strategy.py`).
  - Config knobs: `sp_size`, `tp_size`, `hsdp_replicate_dim`, `hsdp_shard_dim`.
- **Ulysses SP.** `attention/layer.py:178/218` implements `sequence_model_parallel_all_to_all_4D`: it stacks QKV, trims SP padding, and handles "replicated" text tokens by concatenating them per head shard and then all-gathering. RoPE is applied after the all-to-all.
  - **Key WAM finding: issue #1950 (2026-10).** In causal Wan with flex block masks, the full sequence was kept on every rank and only attention was split. SP=2 gave 1.40× speed and no memory saving.
  - Fix PR #1951 shards the tokens and keeps one global block mask per head after the all-to-all, cutting memory by about 40%.
- **Activation checkpointing.** `train/utils/activation_checkpoint.py` offers `full`, `ops` (selective: save SDPA/FA/VSA outputs), and `block_skip`. It warns against saving FSDP all-gathers inside SAC regions, and notes FA3 inside `autograd.Function` can't be saved.
- **Compile.** Regional compile of the checkpointed forward (`train/utils/student_compile.py`, `compile_cache.py`), with attention-metadata ints marked dynamic to avoid per-sample recompiles.
- **Attention backends.** FA2/3/4 (CuTe), Sage/Sage3, SDPA, VSA (video sparse attention; kernels in `fastvideo-kernel/`), BSA, SLA, VMoBA, nabla, attn-QAT. Causal Wan and the MatrixGame2 action module use flex + `create_block_mask`, compiled with `max-autotune-no-cudagraphs` (`models/wan/causal_transformer.py:15`).
- **Data.** Preprocessed Parquet latents. Exact-shape buckets `bucket=WxH-Nf` (`dataset/shape_bucket.py`) and sequence-capacity buckets (`dataset/sequence_capacity.py`). Loading uses `StatefulDataLoader`.
- **EMA.** `EMA_FSDP` (`training/training_utils.py:1618`) has a `local_shard` mode (fp32 CPU EMA of local DTensor shards) and a `rank0_full` mode. Post-hoc EMA (Karras σ_rel) is in `train/callbacks/posthoc_ema.py`.
- **Checkpointing.** `train/utils/checkpoint.py` uses DCP with `get/set_model_state_dict`.
  - Per-rank RNG files `rng_state_rank{N}.pt` are written *after* `dcp.save`, because FSDP all-gathers advance the RNG.
  - A `.complete` marker is required for resume.
  - `entrypoint/dcp_to_diffusers.py` exports to diffusers format.
- **MFU.** `train/utils/performance.py` uses analytic per-layer FLOPs, `8bsd² + 4bsd·ffn + 4bsd² + 4b·ctx·d² + 4bs·ctx·d + 4b·pairs·d`, where `pairs` counts block-causal/teacher-forcing/VSA attention pairs. The training total is ×3 (recompute excluded) and is logged as `perf/estimated_mfu`.
- **Config.** Hierarchical YAML with `_target_`, dotted CLI overrides, and `run_slurm.sh`.
- **Open issues.** 14B OOM on 8×H200 (#612), NCCL timeout above 150k tokens with SP (#323), 14B launch failure (#1008), VSA NaN (#886), resume (#275, now implemented).

**cosmos-predict2.5 / imaginaire** (NVIDIA, HEAD 2026-06-08)
The attention README says it is "no longer under active development" and points to Cosmos 3 (`NVIDIA/Cosmos`, currently docs and cookbook only).
- **Sharding.** FSDP2 per network class, resharding after forward except the last block (`minimal_v4_dit.py:1828`, `wan2pt1.py:948`). The root is also sharded. HSDP via `hsdp_device_mesh(sharding_group_size)` (`imaginaire/utils/fsdp_helper.py`), `fsdp_shard_size=8`. Megatron-core `parallel_state` provides the process groups.
- **Context parallel.** TransformerEngine `DotProductAttention.set_context_parallel_group(cp_comm_type)` (p2p ring, a2a, or all-gather), with `split_inputs_cp` and per-rank RoPE. A `minimal_a2a` backend and NATTEN are also available.
- **Selective activation checkpointing.** `ptd_checkpoint_wrapper(context_fn)` every N blocks. Hand-tuned policies count `aten.mm` mod 16 to choose which matmuls and FA outputs to save (`predict2/camera/networks/dit_multiview_camera_ar.py:59-137`).
- **Compile.** Opt-in whole-net `torch.compile(dynamic=False)`.
- **Attention.** TE/cuDNN by default; torch-flex with block masks (`minimal_v4_dit.py:351`); FA2/FA3/NATTEN/varlen wrappers in `imaginaire/attention/`.
- **EMA.** A full FSDP-sharded fp32 EMA replica (`DTensorFastEmaModelUpdater`) using a **power EMA**: `beta=(1-1/(it+1))**(γ+1)` with γ chosen from σ_rel (`text2world_model_rectified_flow.py:267, 926-940`).
- **Checkpointing.** DCP (model/optim/scheduler/trainer) with `AsyncMode.ASYNC_WITH_PINNED_MEM` and an S3 writer (`predict2/checkpointer/dcp.py`). `scripts/convert_distcp_to_pt.py` consolidates. Launched via LazyConfig + Hydra `experiment=` and torchrun.
- **Open issues.** 14B LoRA OOM on 8×H100 (#90). DP gradient sync with shard_size=1 (#143).

**Wan2.2 official** (HEAD 2026-09-21)
- **No training code.** #2 is still open and the README points to DiffSynth.
- **Inference stack.** FSDP1 per block with bf16 params, fp32 reduce and buffers (`wan/distributed/fsdp.py`). DeepSpeed-Ulysses with varlen FA (`ulysses.py`). FA3 varlen with FA2 fallback (`wan/modules/attention.py`).
- **Dimensions** (`wan/configs`):

| Model | d | Heads | Layers | FFN |
|---|---|---|---|---|
| 5B | 3072 | 24 | 30 | 14336 |
| A14B | 5120 | 40 | 40 | 13824 |

  The Ulysses degree must divide the head count, so the usable degrees are 2, 4 or 8.

**Open-Sora 2.0** (HEAD 2026-04)
- **Parallelism.** ColossalAI Booster: LowLevelZero (ZeRO-2) or HybridParallelPlugin (`opensora/utils/cai.py`). Stage 2 uses `sp_size=4, ring_attn, zero_stage=2`. Ring attention is custom FA2/FA3 fwd/bwd with `RingComm` double buffering (`models/mmdit/distributed.py:229-323`). TP and SP are mutually exclusive.
- **Activation checkpointing.** `grad_ckpt_settings=(n_double, n_single)` controls checkpointing. `ActivationManager` offloads activations to pinned CPU memory (`acceleration/checkpoint.py`).
- **Bucketing (the reference design).** `datasets/bucket.py`, `aspect.py`: `bucket_config[res][num_frames]=(prob, batch_size)`. `VariableVideoBatchSampler` state is saved for resume (`utils/ckpt.py:451`).
- **EMA.** CPU fp32, updated from ZeRO master weights (`utils/train.py:132`), with async save.
- **Open issues.** Loss spikes after resume (#863). Stall after epoch 0 (#815).

**torchtitan** (HEAD 2026-11-05; heavily refactored since 2025)
- **FSDP2** (`distributed/fsdp.py`, `FSDP.md`). `mixed_precision_policy` accepts `param_dtype_override_fn` to keep selected params in fp32. `reshard_after_forward` can be default, always or never. HSDP gradient accumulation uses `set_requires_all_reduce`.
- **Context parallel** (`models/common/attention/cp_attention.py`).
  - All-gather-KV CP: flex/varlen, with head-tail and PTRR load balancing. The old ring-SDPA path has been removed.
  - Ulysses: `UlyssesFlexInnerAttention`, `UlyssesVarlenInnerAttention`, plus sliding-window variants.
  - Flux uses all-gather-KV.
  - `configure_nccl_for_ulysses` sets `NCCL_GRAPH_REGISTER=0` on NCCL older than 2.32.3 because of NVIDIA/nccl#2362. #3678 is a CI break in Flux CP.
- **Remat.** Region-based `torch_remat` policies (`distributed/REMAT.md`). Op-level SAC has been removed.
- **Compile.** Named-region compile (`distributed/local_compile.py`).
- **Attention.** Flex (BlockMask), sliding-window flex, and `torch.nn.attention.varlen` (cuDNN first, then Flash).
- **EMA** (`components/optim/ema.py`). A pseudo-optimizer container supporting multiple decays and half-life fractions. It is resharding-safe under DCP, and `convert_ema_to_hf.py` handles export.
- **Checkpointing.** DCP with async / async_with_pinned_mem, `last_save_in_hf`, `export_dtype`, seed checkpoints, and `exclude_from_loading`.
- **Data.** Loaders are Grain-backed (`components/data/loader.py`).
- **MFU.** `observability/metrics.py`; Flux FLOPs estimator in `models/flux/model.py:145`.
- **Determinism.** `debug.deterministic` plus batch-invariant kernels.
- **Other.** TorchFT integration. `CUDA_DEVICE_MAX_CONNECTIONS` should be ≥16 under FSDP2.

**VeOmni** (ByteDance-Seed, HEAD 2026-11-05)
- **Sharding.** FSDP2 per block (`distributed/torch_parallelize.py`), with EP/FSDP meshes and fp8 all-gather.
- **Ulysses.** `gather_seq_scatter_heads`, plus an async Ulysses kernel.
- **Wan support.** `models/diffusers/wan_t2v/` applies SP to self-attention only.
- **Wan2.2-I2V-14B config** (`configs/dit/wan2.2_I2V_14B.yaml`): FSDP2, reshard after forward, bf16 param **and bf16 reduce**, meta init, `ulysses_size: 1`, gradient checkpointing, optional async activation offload.
- **Compile.** Per-block `fullgraph=True` (`distributed/torch_compile.py`).
- **Checkpointing.** DCP `async_save` with per-rank extra state, `dcp_consolidation.py`, and `StatefulDataLoader` with dynamic batching.
- **Other.** `utils/count_flops.py`. No DiT EMA found (inferred).
- **Ulysses correctness issues.** These matter for any WAM using it:
  - #420: k_norm gradient order wrong in async Ulysses for Wan (open, URGENT).
  - #441: Ulysses loss mismatch on Wan2.1-I2V-14B.
  - #1280: grads scaled by 1/sp under FSDP2 (closed).
  - #192: `_Slice` backward error.

### 2.2 What the WAM repos actually use

| Repo | Stack | Action attachment / mask / loss | Infra notes |
|---|---|---|---|
| FastWAM | accelerate + DeepSpeed ZeRO-0/1/2 (`scripts/ds_configs/`), Hydra | MoT: per-modality Wan blocks, mixed self-attention over [Sv+Sa] with a 2-D bool mask (`src/fastwam/models/wan22/mot.py:88-103`); λ_v·L_v + λ_a·L_a | **Dense-mask SDPA, so no flash kernels**; one compiled `_forward_joint_layer(fullgraph)` (`mot.py:680`) |
| dreamzero | HF Trainer + DeepSpeed (default zero2_offload), Hydra | Action and state tokens in a causal-chunk Wan DiT; flex `create_block_mask` (`wan_video_dit_action_casual_chunk.py:1434-1729`); timestep-weighted dynamics and action losses | cuDNN/TE attention under compile (`modules/cudnn_attention.py`); #90: LoRA checkpoints about 95 GB because DeepSpeed saves the frozen backbone |
| lingbot-va | torchtitan-style FSDP2 (`wan_va/distributed/fsdp.py`; bf16 params, fp32 reduce; full AC), TorchFT env | Compiled flex (`dynamic=True`) plus compiled `create_block_mask` (`wan_va/modules/model.py:43-46`) | Saves only a rank-0 bf16 safetensors; optimizer and resume are commented out (#72); flex OOM on AMD (#56): "flex needed for training masks, FA for inference" |
| cosmos-policy | Vendored imaginaire: FSDP2 shard 8, power EMA, DCP, CP=1 | Actions and proprio injected as latent frames | Inherits cosmos infra |
| Motus | accelerate DeepSpeedPlugin zero1/2, slurm | MoT tri-modal joint attention (`models/motus.py:212`); per-modality loss weights | `accelerator.save_state` gives full resume; #26: OOM on H100 80GB at batch size 1 |
| Genie-Envisioner | accelerate (+DS) | diffusers grad checkpointing | |
| giga-world-policy | giga-train on accelerate, DS zero2 | `with_ema=True` | |
| OpenWAM | Hydra + accelerate + DS ZeRO-1/2 | MoT; [Sv+Sa] bool mask through SDPA (`dual_system/mot_driver.py:142`); separate action and video learning rates | Resume only with `save_full_states_for_resume` |

**Pattern across these repos.** Most use accelerate/DeepSpeed ZeRO-2 with dense SDPA masks. That is adequate at 5B and about 5K tokens, and it explains the OOM reports. Only lingbot-va (FSDP2 + flex) and cosmos-policy (FSDP2 + DCP + EMA) have production-like infrastructure. None trains with SP.

### 2.3 Recommended default stack: torchtitan-style PyTorch-native

1. **FSDP2 + HSDP.**
   - Wrap each Wan block and each action-expert block. With MoT, wrap the pair `(video_block[i], action_block[i])` together (inferred).
   - Don't reshard the last block. Use bf16 params with fp32 reduce, and keep norms and modulation in fp32 via `param_dtype_override_fn`.
   - Mesh is `(replicate, shard=8)` across nodes.
   - Frozen T5 and the VAE stay outside FSDP, or better, are precomputed offline.
   - Borrow FastVideo's meta-init plus streaming loader.
   - **Why not DeepSpeed:** ZeRO-2 replicates params (needs CPU offload at 14B), ZeRO-3 has Wan shape bugs (DiffSynth #687 and #711), and DTensor composes better with DCP, compile, sharded EMA and frozen/trainable mixtures. DeepSpeed's remaining advantage is turnkey NVMe offload; FSDP2 `CPUOffloadPolicy` covers most of that.
2. **Ulysses SP, off by default.**
   - At around 10K tokens, 5B fits with full AC. Use SP 2–4 for 14B to save memory.
   - Ulysses beats ring at this length: two all-to-alls per layer, any kernel works, and the flex BlockMask stays global (FastVideo #1951, torchtitan `UlyssesFlexInnerAttention`).
   - The SP degree must divide the head counts of both the video and action streams. Pad to a multiple of SP and trim after the all-to-all.
   - Shard all token-wise compute, not just attention (#1950). Handle text as replicated tokens.
   - Ring or all-gather-KV only pays off well above 64K tokens.
   - **Mandatory test:** SP=1 vs SP=2 must give matching loss and grad norm (see VeOmni #420, #441, #1280).
3. **Flex attention as the default training kernel.**
   - WAM masks map naturally onto `create_block_mask`: bidirectional video, causal action↔video, chunk-causal teacher forcing, padding. Build each mask once per shape bucket and cache it. Compile both `flex_attention` and `create_block_mask`.
   - **Do not** copy the dense bool-mask SDPA (O(S²) memory, no flash kernels).
   - Use FA3 or cuDNN varlen as the fast path for fully dense segments (FA3 is roughly 1.3–2× faster than flex for dense attention on H100; inferred).
   - VSA/STA sparse kernels can be plugins.
   - Flex backward memory is weak on AMD (lingbot-va #56).
4. **Activation checkpointing.** Default to full per-block, non-reentrant, with `preserve_rng_state=False`. Offer selective modes: save attention outputs, or every-N-blocks. Never save FSDP collectives. Activation CPU offload is a last resort.
5. **Compile.** Per block, after AC and before `fully_shard`, with `fullgraph=True`, `dynamic=False` combined with shape buckets, and a raised `cache_size_limit`.
6. **Variable shapes.** Open-Sora's `(res, frames)→(prob, batch)` buckets plus FastVideo's exact-shape IDs. Bucket by token count so every rank in an SP group sees the same shape. Sample packing via document masks / varlen is phase 2.
7. **EMA.** fp32, computed over local DTensor shards and saved via DCP: torchtitan's EMA (multiple decays, resharding-safe) plus cosmos power-EMA, with optional post-hoc EMA. Offloading the EMA to CPU saves 4 bytes per param per shard of GPU memory.
8. **Checkpointing.**
   - DCP `async_with_pinned_mem` holding model, optim, scheduler and EMA. Save `StatefulDataLoader` state and per-rank RNG files after `dcp.save`, then write a `.complete` marker.
   - Use a separate exporter to bf16 safetensors in Wan/diffusers layout, for both the model and the EMA.
   - Write a seed checkpoint for the newly initialized action expert.
9. **MFU.** Analytic FLOPs following FastVideo `performance.py`, with separate video and action streams, attention pairs counted from nonzero BlockMask blocks, and ×3 for training. Use the torchtitan `metrics.py` MFU formula and peak-FLOPs table.
10. **Launch.** torchrun plus slurm wrappers. Keep a DDP strategy for 1-GPU ablations, and set `CUDA_DEVICE_MAX_CONNECTIONS` to 16–32.

**Where to borrow from**

| Component | Source |
|---|---|
| FSDP loader and wrapping | FastVideo `fsdp_load.py`, torchtitan `fsdp.py` |
| Ulysses + flex | torchtitan `cp_attention.py`, FastVideo `attention/layer.py` |
| Selective AC | FastVideo `activation_checkpoint.py`, cosmos SAC policies |
| EMA | torchtitan `ema.py` plus cosmos power-EMA math |
| Checkpointing | torchtitan checkpointer plus FastVideo's RNG and `.complete` handling |
| Bucketing | Open-Sora `bucket.py`, FastVideo `shape_bucket.py` |
| MFU | FastVideo `performance.py` |
| WAM mask builders | dreamzero `_prepare_blockwise_causal_attn_mask`, lingbot-va `modules/model.py` |

**Alternative:** adopt FastVideo `fastvideo/train/` directly. It covers about 80% of the above for Wan today, at the cost of a heavy dependency and Wan-specific internals.

**Avoid:** DiffSynth (as the scaling base), ColossalAI/Open-Sora, and VeOmni's DiT SP path while issue #420 remains open.
## 3. Evaluation harnesses

All repo paths are relative to the shallow clones in `scratchpad/repos/`. Anything marked "(inferred)" was not verified directly. I computed the binomial statistics in §3.3 myself.

### 3.1 Benchmarks: engine, pins, protocol, meaning of numbers

**LIBERO**
- **Engine and pins.** It runs on MuJoCo through robosuite 1.4. The vla-eval image pins `mujoco==3.2.3 robosuite==1.4.0 bddl==1.0.1 numpy==1.24.4 numba==0.58.1` and LIBERO commit `8f1084e` (`vla-evaluation-harness/docker/Dockerfile.libero`). openpi runs the LIBERO client in a Python 3.8 venv with torch cu113 (`openpi/examples/libero/Dockerfile`).
- **Rendering drift.** MuJoCo 3.3.3 renders LIBERO-Object floors darker (LIBERO #88; the fix is to pin 3.3.2). FastWAM pins 3.3.2 and vla-eval pins 3.2.3, so papers already differ here.
- **Protocol.** 4 suites (Spatial/Object/Goal/10) × 10 tasks × 50 episodes from fixed init states. The reference loop is `openpi/examples/libero/main.py`:
  - `seed=7`. A code comment says the seed "affects object positions even when using fixed initial state".
  - 10 settle steps.
  - 256² render, resized with padding to 224, rotated 180°.
  - `replan_steps=5`.
  - Max steps: spatial 220, object 280, goal 300, libero_10 520, libero_90 400.
- **Headline number.** The mean of the 4 suites, without LIBERO-90 (`leaderboard/benchmarks/libero.md`).
- **Other protocols.** OpenWAM uses seed 42 and max_steps 600/700 (`OpenWAM/benchmarks/libero/README.md`), roughly 2–3× more budget than openpi.
- **Saturation.** Scores are near the ceiling (97–99%), so LIBERO is a weak discriminator.

**LIBERO-Plus** (`sylvestf/LIBERO-plus`, arXiv 2510.13626)
- Drop-in `libero` replacement with 10,030 variants across 7 perturbation axes: camera, robot init, language, light, background, noise, layout.
- Protocol: `num_trials_per_task=1`. OpenWAM uses seed 10000, settle 30, max steps 600/700.
- Score: the mean over the 7 dimensions.
- Needs its own image (it conflicts with vanilla LIBERO), ImageMagick, and an assets zip (`docker/Dockerfile.libero_plus`).

**LIBERO-PRO** (arXiv 2510.03827)
- Perturbations: swap/position, object, language, task, env.
- Score: the mean of 20 core cells.
- Main finding: models above 0.9 on LIBERO collapse under these perturbations, which points to memorization.

**LIBERO-Mem** (arXiv 2511.11478)
- 10 tasks, scored by subgoal completion over 20 rollouts per task.

**RoboTwin 2.0** (arXiv 2506.18088)
- **Engine and pins.** SAPIEN `3.0.0b1`, patched `mplib==0.2.1`, CuRobo, pytorch3d, numpy 1.26.4, torch 2.4.1 (`RoboTwin/scripts/requirements.txt`, `_install.sh` sed-patches SAPIEN `urdf_loader.py`).
- **Tasks.** 50 dual-arm aloha-agilex tasks.
- **Settings.** Easy uses `demo_clean.yml`. Hard uses `demo_randomized.yml` (random background, clutter, lights, table height ±0.03).
- **Step limits.** Per task in `_eval_step_limit.yml`, ranging 400–1500.
- **Seeds.** `st_seed=100000*(1+seed)` (`scripts/eval_policy_xpolicylab.py:306`). The scripted expert runs first, and seeds it can't solve are skipped. `test_num=100`.
- **Official protocol** (#267, #239, lerobot `docs/source/robotwin.mdx`): 50 `demo_clean` demos per task, per-task fine-tuning, 100 episodes each on Easy and Hard with unseen instructions.
- **What WAM papers do instead.** Most train one multi-task model on 50 clean + 500 randomized demos per task (`Motus/README.md`), which makes Hard in-distribution. OpenWAM names the two regimes (`OpenWAM/benchmarks/robotwin/README.md`):
  - **Clean2Random**: Fast-WAM 77.8 clean / 1.9 randomized; AHA-WAM 64.3 / 3.2.
  - **Full**: Fast-WAM 91.9 / 91.8; LingBot-VA 92.9 / 91.6; Motus 88.7 / 87.0.
- **Comparability.** The vla-eval leaderboard dropped paper-reported RoboTwin rows in 2026-09 because "only ~31 of 395 rows were mutually comparable" (`leaderboard/benchmarks/robotwin_v2.md`).

**SimplerEnv** (arXiv 2405.05941)
- **Engine and pins.** SAPIEN 2.2 with the `ManiSkill2_real2sim` fork (CPU), numpy 1.24.4 (numpy 2 breaks pinocchio). A ManiSkill3 GPU branch exists for Bridge.
- **Google Robot.** 3 Hz control. Max steps are 80 for coke/move-near and 113 for drawer. Variant Aggregation (VA) randomizes backgrounds, lights, distractors and camera. Visual Matching (VM) overlays real images and loops over urdf recolors.
- **WidowX.** VM only: 4 tasks × 24 episodes at 5 Hz, 60 steps (`scripts/rt1x_bridge.sh`).
- **Aggregation.** Never average VM, VA and WidowX together. The Google score is the 3-task mean. Real-to-sim fidelity is measured with MMRV and Pearson r (`tools/calc_metrics.py`).
- **Trial count.** The maintainers say to use "at least 75 trials (repeat the evaluation 3 times)" because the sim is non-deterministic (SimplerEnv #125).

**CALVIN**
- **Engine and pins.** PyBullet, commit `fa03f01`, torch 2.1, PL 1.8.6. The vla-eval image replaces `pyhash` with `fnvhash`.
- **Protocol.** Train on ABC, test on D: 1000 chains × 5 subtasks, 360 steps per subtask.
- **Metric.** Average chain length (0–5). ABCD→D and D→D are not comparable to ABC→D.

**RoboCasa**
- **v0.2** (robosuite 1.5.0). 24 atomic Panda tasks × 50 episodes, object split B, 5 layouts.
- **GR1 tabletop.** A separate protocol: 24 tasks × 100 trials, scored as the max over the last 5 checkpoints.
- **RoboCasa365** (arXiv 2603.04356; robocasa 1.0.1, robosuite 1.5.2):
  - 50 target tasks (atomic_seen / composite_seen / composite_unseen) × 50 episodes.
  - Every episode runs the full horizon, and success latches per 16-step chunk.
  - 12-D action that includes the mobile base. Training uses 100 demos per task across 300 tasks.
  - Baselines: DP 6.1, π0 14.8, π0.5 16.9, GR00T N1.5 20.0.
- **Not comparable** with the v0.2 numbers.

**VLABench** (OpenMOSS)
- Runs on dm_control/MuJoCo (`mujoco==3.2.2`, `dm_control==1.0.22`), not SAPIEN.
- 6 tracks, scored as IS/PS. The score is the mean of Track 1–4 PS.
- The action convention alone moves π0-FAST from 29.1% to 51.2% (relative vs delta chunk).

**RoboArena** (arXiv 2506.18123)
- Distributed real-world DROID evaluation across 7 institutions. Each trial is a double-blind A/B pair on a task the evaluator chooses, recording a progress score (0–100), a preference with ties, and a written reason.
- Policies are ranked with Bradley–Terry using 60 latent task buckets (EM + Davidson ties). Rankings converge in about 100 comparisons.
- Policies are served over an openpi-style websocket:
  - Observation keys: `observation/exterior_image_{i}_left`, `wrist_image_left`, `joint_position`(7), `cartesian_position`(6), `gripper_position`(1), `prompt`.
  - Returns an `(N,8)` chunk that is executed fully.
  - dreamzero's `eval_utils/policy_server.py` is "Adapted from robo-arena".
- DreamZero reports #1 at about 0.6 s per chunk on GB200 and about 3 s on H100.

**What 2026 WAM papers report**

| Repo | Benchmarks |
|---|---|
| FastWAM | LIBERO, RoboTwin |
| lingbot-va | RoboTwin E/H, LIBERO |
| Motus | RoboTwin |
| Streaming-WAM | LIBERO, RoboTwin, RoboCasa-24 |
| OpenWAM | RoboTwin, LIBERO, LIBERO-Plus, RoboCasa365, RoboCasa-GR1, VLABench, RoboDojo, EBench |
| X-VLA | LIBERO, SimplerEnv, CALVIN, VLABench, RoboTwin |
| dreamzero | RoboArena (DROID real), MolmoSpaces |

- Newer benchmarks in use: RoboDojo (Isaac Lab, 42 bimanual tasks, arXiv 2607.04434; the image is not redistributable because it bundles Isaac Sim), RoboMME, BEHAVIOR-1K 2026, Kinetix (RTC), MolmoSpaces-Bench, and RMBench.
- **De-facto WAM core set:** RoboTwin 2.0 + LIBERO (+ LIBERO-Plus), then RoboCasa365 and VLABench.

### 3.2 Isolating sim dependencies, and the actual interfaces

**openpi** (the pattern most repos copy)
- **Server.** `src/openpi/serving/websocket_policy_server.py`. It sends metadata on connect, then loops: msgpack-numpy obs → `policy.infer` → actions dict plus `server_timing.infer_ms`. It also exposes `/healthz`.
- **Client.** `packages/openpi-client` depends only on `numpy<2, msgpack, websockets, dm-tree, pillow` and supports Python ≥3.7, so it installs into old simulator environments.
- **Deployment.** `examples/libero/compose.yml` runs two services on the host network.
- **LIBERO observation keys.** `observation/image`, `observation/wrist_image` (flipped 180°, resized with padding to 224), `observation/state` (8-D), `prompt`.
- **Actions.** Returns `{"actions":[H,D]}`. The client executes `replan_steps` actions, and `ActionChunkBroker` handles chunk buffering on the client.

**vla-evaluation-harness** (allenai, v0.7; the most complete design)
- **Isolation.**
  - Per-benchmark Docker images (conda inside each image, `UV_EXCLUDE_NEWER` for reproducible rebuilds, Charliecloud for rootless hosts).
  - Model servers are PEP 723 uv scripts that use host CUDA (RFC-0005).
- **Protocol** (RFC-0002, `docs/architecture.md`):
  - Websocket + msgpack messages `{type,payload,seq,timestamp}`.
  - Message types: HELLO (capability negotiation), EPISODE_START/READY/END, OBSERVATION/ACTION, VECTOR_STEP, PUBLISH, ERROR.
  - ndarrays are encoded as `{"__ndarray__",data,dtype,shape}`, and object/void dtypes are rejected.
- **Server API.**
  - `PredictModelServer(chunk_size,max_batch_size,max_wait_time)` with `predict`/`predict_batch`. The server buffers chunks per episode.
  - `DaemonModelServer` supports custom loops such as RTC.
- **Convention checks.** `get_action_spec()`/`get_observation_spec()` declare DimSpecs (`POSITION_DELTA`, `ROTATION_AA`, `GRIPPER_CLOSE_POS`, …). The orchestrator warns on mismatches (`src/vla_eval/specs.py`). `get_observation_params()` lets the model set benchmark options such as `send_state` and `max_episode_steps`.
- **Scale.** A SQLite work queue shards episodes with resume and requeue, and the server batches requests: 2000 LIBERO episodes take 18 minutes on 1×H100, 47× faster than sequential.
- **Testing hooks.** `vla_eval.evaluate(server,cfg)` runs evaluation from inside training. Smoke configs exist (`configs/benchmarks/libero/smoke_test.yaml`: 1 task × 2 episodes). `EchoModelServer`/`StubBenchmark` are used in tests.
- **LeRobot bridge.** `model_servers/lerobot.py` lists FastWAM and LingBot-VA as "integrated, awaiting reproduction". LingBot-VA is forced to `chunk_size=1`.

**RoboTwin**
- **Legacy interface.** A `policy/<name>/deploy_policy.py` providing `get_model`, `eval(TASK_ENV,model,obs)` and `reset_model`. FastWAM, AHA-WAM and FasterWAM vendor RoboTwin under `third_party/` and symlink their policy into it (FastWAM default `replan_steps=8`).
- **New interface (2026-08): XPolicyLab** (shared with RoboDojo).
  - The client calls `update_obs` **every step** and `get_action` when it needs a new chunk. The chunk then runs open-loop, while streaming models still see every frame (`scripts/eval_policy_xpolicylab.py:694-735`).
  - Observation format: `{data_format_version,instruction,vision,state,env_idx,additional_info.frequency}`.
  - Action format: `qpos` (14-D) or `ee` (16-D).
- **Multi-server scheduling.** `eval_policy_server.py` and `env_cfg/eval/all_tasks.yml` schedule many servers across GPUs.
- **Image pitfall.** There are two JPEG channel orders. Always use `decode_image_bit` and never add an extra BGR→RGB conversion.

**Other repos**

| Repo | Transport | Notes |
|---|---|---|
| starVLA | websocket `{"image":[...],"lang"}` → `normalized_actions` | Unnormalization, ensembling, delta→abs conversion and sticky gripper all live in the client-side `model2{bench}_interface.py` (`examples/eval_protocol.md`). SimplerEnv uses an AdaptiveEnsembler (α 0.1; horizon 7 Bridge / 2 Google) and repeats the Google gripper action 10×. |
| X-VLA | FastAPI + json_numpy | |
| dexbotic | HTTP `/v1/infer`, `/v1/reset`, `/v1/capabilities` | |
| GR00T | ZMQ + msgpack | `gr00t/policy/server_client.py` |
| lingbot-va | vendored openpi client | |
| OpenWAM | JSON + base64 PNG, one obs in → one action out | The server holds the chunk buffer and returns physical units. An explicit reset is required. Sync and async prefetch look the same on the wire (`OpenWAM/benchmarks/README.md`). |
| AHA-WAM | length-prefixed pickle over TCP | Unsafe on untrusted networks. |

**Design split to resolve:** whether the server or the client holds the chunk buffer, and whether the server or the client unnormalizes actions.

**Latency of slow WAMs**
- **Approaches in use:**
  - Streaming-WAM (arXiv 2609.28927) executes one chunk while generating the next in the background, conditioned on the committed actions. It reports a 12× speedup in chunk time and 1.4–3× in total time vs FastWAM.
  - LingBot-VA runs async with a KV cache.
  - OpenWAM uses async prefetch plus a DiT velocity cache. The cache changes scores, so it must be logged.
  - FastWAM uses `skip_get_obs_within_replan`.
- **Smoothing chunk boundaries:** ACT temporal ensembling (arXiv 2304.13705), CogACT adaptive ensembling, and RTC (arXiv 2506.07339; vla-eval reproduces it on Kinetix, `docs/reproductions/rtc.md`).
- **Sync evaluation hides latency** because the world freezes during inference (RFC-0001).
  - vla-eval's live runner ties sim time to wall-clock time, applies a hold action when no fresh action is ready, and reports `stale_action_ratio` (`runners/action_buffer.py`).
  - `DaemonModelServer` with `SimClock` simulates latency deterministically.

### 3.3 Pitfalls

**Statistics.** 95% interval half-widths:

| Setting | n | Half-width |
|---|---|---|
| LIBERO, one suite | 500 | ±2.6pp at p=0.9; ±1.5pp at 0.97 |
| LIBERO, four suites | 2000 | ±1.3pp |
| RoboTwin, 50×100 | 5000 | ±0.8pp at 0.9; ±1.4pp at 0.5 |
| RoboTwin, one task | 100 | ±9.8pp |
| WidowX, one task | 24 | ±20pp (Wilson [31,69] at 0.5) |
| One task | 50 | ±13.9pp |

- **Minimum detectable difference** (α=0.05, power 0.8): n=500 detects 5.3pp at 0.9. n=2000 detects 1.9pp at 0.95. Detecting a +2pp gain at 95% needs about 1860 episodes per arm.
- **Use paired tests.** With fixed seed lists, McNemar's test is more powerful than comparing independent proportions.
- **Training-seed variance** is usually larger than episode sampling noise (inferred).
- **Existing practice.** vla-eval treats ±1.9pp at 500 episodes as "reproduced" but reports no CIs in its results JSON. LIBERO #152 proposes control arms plus Wilson CIs.

**Protocol mismatches**
- **RoboTwin:**
  - Training regime: Clean2Random vs Full, single-task vs multi-task.
  - Instructions: seen vs unseen. lingbot-va hard-codes `instruction_type='seen'` (`evaluation/robotwin/eval_polict_client_openpi.py:308`), which FastWAM says is 1–2 points easier (#561).
  - **Seed bases differ:** upstream `100000*(1+s)`, lingbot-va `10000*(1+s)`, X-VLA `2000*(1+s)` with test_num 10 (`X-VLA/evaluation/robotwin-2.0/client.py:284`).
  - Step caps: X-VLA scores 66.7% with a 300-step cap vs 78.2% with the per-task limits.
  - Batch evaluation picks a seed set that depends on worker count (#522).
  - π0 LoRA results don't reproduce (#232).
- **LIBERO:** step caps, seed, wrist camera and state inputs, whether LIBERO-90 is included, demo budget.
- **SimplerEnv:**
  - Truncation vs accumulate success rule (DB-CogACT Stack: 75% vs 29%).
  - 3-task vs 4-task Google mean.
  - Internal forks: `squarefk/SimplerEnv` and `255isWhite/SimplerEnv`. X-VLA scores 0% without its fork.
- **CALVIN:** ABC→D vs D→D.

**Convention bugs** (`vla-evaluation-harness/docs/reproductions/common-pitfalls.md`)
- **Image flips:** LIBERO's 180° flip is applied both in the openpi client and in lerobot `LiberoProcessorStep` (`processor/env_processor.py`), which risks a double flip.
- **Rotations:**
  - Quat→axis-angle antipodal normalization: OFT Goal 83→97%, Long 56→95%.
  - rot6d interleaved vs contiguous layout: X-VLA CALVIN 3.97→4.30.
  - wxyz vs xyzw quaternion order.
  - LIBERO has two state sources 90° apart: 97.8→42%.
- **Gripper:**
  - Polarity: LIBERO +1 = close, CALVIN/WidowX +1 = open.
  - Thresholds vary between 0.5, 0.7 and 0.8.
  - Sticky-gripper repeat count: 15 vs 10.
- **Normalization:** unnormalizing with min/max vs q01/q99 drops starVLA LIBERO to 0% with q99.
- **Chunking and control mode:**
  - chunk_size: GR00T WidowX scores 0% at 16 vs about 30% at 1.
  - qpos vs ee actions; joint-space vs end-pose control (RoboTwin #181).
- **Preprocessing:** a missing center crop costs about 3pp for OpenVLA.

**Rendering nondeterminism**
- **GPU sharing:** CUDA compute and EGL/Vulkan readback on the same GPU crash nondeterministically (4/4 co-tenant crashes vs 0/6 when split; `docs/render-backends.md`). OpenWAM added `--render-gpus` for the same reason.
- **SAPIEN:**
  - Hangs on Blackwell (RoboTwin #477).
  - The renderer dies after 9–36 `ee` episodes.
  - Vulkan only works on GPU 0 unless `DISPLAY=""` (SimplerEnv #73).
- **CPU rendering** is close to, but not pixel-identical with, GPU rendering.
- **Sampler settings change scores:** sampler noise, denoising step count, and caches must be fixed and logged.

### 3.4 Recommendation

1. **Adopt vla-evaluation-harness as the eval substrate.**
   - Write a `PredictModelServer`/`DaemonModelServer` adapter for our models.
   - Contribute missing images upstream (RoboTwin XPolicyLab mode, LIBERO-Plus).
   - Also expose an openpi-compatible endpoint (`observation/*`, `prompt` → `actions[H,D]`) for DROID, RoboArena and real robots, and vendor the minimal old-Python client.
2. **Protocol.**
   - Websocket + msgpack with HELLO capability negotiation and an episode lifecycle.
   - The server returns the full `[H,D]` chunk **in physical units**, plus metadata: action space, rotation representation, gripper convention, control Hz, chunk length, infer_ms.
   - Execution strategy (replan_steps, ensembling, RTC) is a runner config.
   - The server sees every frame (`update_obs` pattern) so streaming WAMs can maintain state.
3. **Per-benchmark adapters in separate images.** Each adapter owns its quirks: flips, crops, state source, quaternion order, sticky gripper, delta vs abs. They are declared as DimSpecs that **fail hard** on mismatch.
4. **Eval config and result JSON.** Record:
   - Benchmark: version/SHA, image digest, engine versions.
   - Episodes: tasks, episodes per task, seed base plus an explicit seed list that is independent of worker count, max steps, success semantics, instruction split.
   - Training regime label (e.g. `clean2random|full`, demos_per_task).
   - Sampler: denoising steps, cache, sampler seed, replan steps.
   - Execution: sync vs live@Hz, latency stats.
   - Per-episode records.

   Ship named canonical presets (`libero_openpi_v1`, `robotwin2_official_easy_hard`, `robotwin2_full`, `simpler_widowx_vm_truncation`), and refuse the "canonical" label when a run deviates from its preset.
5. **Reporting.**
   - Wilson CIs per task and in aggregate.
   - McNemar's test for paired checkpoint comparisons.
   - At least 3 training seeds for headline claims.
   - Never average SimplerEnv VM/VA/WidowX, and never mix RoboCasa v0.2 with RoboCasa365.
   - For WAMs, report both sync and live/simulated-latency success.
6. **CI.**
   - Per commit: echo/stub protocol test, plus a CPU-render smoke run (1 task × 2 episodes).
   - Nightly: one LIBERO suite (500 episodes, about 18 min per H100) plus a 5-task RoboTwin subset.
   - Golden-score regression for a pinned checkpoint.
   - Keep render and inference on separate GPUs.
## 4. Experiment management & reproducibility

### 4.1 Config systems observed in the cloned repos (import counts, Nov 2026 HEADs)

| Repo | Config system | Notes (verified in code unless marked) |
|---|---|---|
| openpi | **tyro** over frozen dataclasses, named registry | `src/openpi/training/config.py`: `_CONFIGS` list of `TrainConfig(...)`, names must be unique; `cli()` = `tyro.extras.overridable_config_cli(...)` so `train.py pi05_libero --batch-size 32` picks a preset and overrides fields; `tyro.conf.Suppress[...]` hides non-CLI fields (transforms, filters); `get_config()` uses difflib "did you mean". |
| Isaac-GR00T | tyro (14 imports) + HF Trainer + DeepSpeed | `gr00t/experiment/experiment.py` logs `git_commit_hash` into wandb config. |
| lerobot | **draccus** (54 imports) | `PreTrainedConfig` / `TrainPipelineConfig` dataclasses, `--policy.type=...` choice registry; config saved as `config.json`/`train_config.json` next to weights. |
| vla_foundry (TRI, 2026) | draccus, frozen dataclasses, YAML presets via `include` | README §1: `--model "include presets/x.yaml"`, precedence CLI > preset > default; `init_shared_attributes()` makes one param class the *owner* of shared fields (e.g. `action_dim` owned by DataParams, mirrored to ModelParams); `model_config.yaml` saved separately so a model can be built at inference without DataParams. Known limitation: cannot partially override a nested included block. |
| cosmos-predict2.5 | **Hydra + LazyConfig (attrs, `LazyCall`)** from imaginaire | `cosmos_predict2/_src/imaginaire/lazy_config/`; experiments registered in Hydra ConfigStore, run as `-m scripts.train --config=.../config.py -- experiment=<name> ~dataloader_train.dataloaders` (docs/post-training_video2world_action.md). Powerful but deep indirection. |
| FastWAM, dexbotic (partly), X-VLA | Hydra/OmegaConf YAML | FastWAM `configs/{train.yaml,sim_libero.yaml,sim_robotwin.yaml,data/,model/,task/}`. |
| dexbotic | Python "Exp" classes (mmdet/YOLOX style) | `dexbotic/exp/pi05_exp.py`: `Pi05Exp(BaseExp)` with nested `ModelConfig/TrainerConfig/DataConfig/InferenceConfig` subclasses; `playground/example_exp.py` subclasses and overrides. |
| starVLA | OmegaConf YAML + dotlist CLI (13), some tyro | |
| octo | ml_collections ConfigDict | legacy JAX style. |
| torchtitan (Nov 2026) | **Python-function recipes, no general CLI overrides** | `torchtitan/config/README.md`: a run = a function returning `Trainer.Config` (`--module`, `--config`); "The command line deliberately does not expose general `--section.option` configuration. Put training behavior in the recipe so a run can be reproduced from its module and function name." Only operational flags: `--override`, `--output-dir`, `--resume-step`, `--print-config`. Every component is a `Configurable` with nested `@dataclass(kw_only=True, slots=True) Config` and `config.build()`; cross-section checks in `config/validation.py`; component swapping via registered overrides keyed by FQN globs (`config/OVERRIDE.md`). This is essentially Fiddle-lite in plain dataclasses. |

### 4.2 Trade-offs for ablation sweeps

- **Hydra**: best-in-class sweep/multirun & composition (config groups for `model=`, `data=`, `task=`), launcher plugins (submitit/SLURM). Costs: stringly-typed YAML, interpolation surprises, `_target_` instantiation scatters code paths, hard to statically see the final config; LazyConfig (cosmos) amplifies this. Good for "many datasets × many tasks" combinatorics.
- **tyro**: typed dataclasses, IDE-checkable, autogenerated `--help`, subcommand-per-preset (`overridable_config_cli`). Weak at composition of large config groups; deep nested overrides on CLI get long; no built-in sweeps (use a Python sweep script that does `dataclasses.replace`).
- **draccus**: like pyrallis; YAML + dataclass, choice-types registry (`--policy.type`), `include` presets. Less maintained than tyro (inferred from activity) but used by lerobot/openvla/vla_foundry → familiar to robot-learning users.
- **Python recipes (torchtitan, dexbotic Exp, Fiddle)**: most reproducible (run = importable symbol + git SHA), arbitrarily composable with normal Python, diffs are code-reviewable. Sweep = function generating configs. Downside: need discipline to avoid hidden side effects; non-programmers can't tweak via CLI.
- **gin**: global mutable bindings, poor discoverability — avoid. **Fiddle**: elegant (`fdl.Config` + `fdl.build`) but small community in PyTorch land.

**Recommendation**: typed dataclass configs (`kw_only`, frozen/slots) with a *named recipe registry in Python* (torchtitan/openpi style) + a thin **tyro** CLI for leaf overrides (`overridable_config_cli`), plus a small sweep utility that emits a list of (name, config) and writes the fully resolved config (JSON/YAML) + git SHA + `pip freeze`/`uv.lock` hash into the run dir. Put validation in `__post_init__` and a global cross-section validator (torchtitan `validation.py`). Avoid Hydra `_target_` sprawl; if you need group composition for datasets/benchmarks, make "data mixtures" and "eval suites" first-class registered Python objects instead.

### 4.3 Experiment tracking

- wandb is the default everywhere (openpi, GR00T, cosmos — 30 imports, octo, vla_foundry, starVLA). GR00T stores `git_commit_hash` in the wandb config; openpi logs a `camera_views` image grid of the first batch at step 0 to catch preprocessing bugs (`scripts/train.py:231-234`).
- Chinese-lab repos often add SwanLab / TensorBoard; keep a logger abstraction with wandb + tensorboard + jsonl backends (jsonl is what CI and `loss_compare`-style tools consume).
- torchtitan `observability/` has structured logging, MFU/metrics (`METRICS.md`) and an optional **silent-data-corruption replayer** (`SILENT_DATA_CORRUPTION.md`: re-executes a deterministic fwd/bwd after each (re)start and compares `torch.hash_tensor`) — relevant at multi-node scale.

### 4.4 Train/deploy consistency (bundle everything needed for inference in the checkpoint)

Patterns, from weakest to strongest:
1. **openvla**: `dataset_statistics.json` saved in run dir (`prismatic/vla/datasets/rlds/utils/data_utils.py:275`), loaded at `prismatic/models/load.py:141`; caller must pass `unnorm_key` (dataset name) to `predict_action` — frequent user error.
2. **openpi**: norm stats (`mean/std/q01/q99`, pydantic `NormStats` in `shared/normalize.py`; quantiles computed from 5000-bin running histograms) are written to `<ckpt>/assets/<asset_id>/` by a checkpoint callback (`training/checkpoints.py:71-82`); `policy_config.create_trained_policy` reloads them and rebuilds the same transform chain (repack → data transforms → normalize → model transforms) from the *config name*. Weakness: transform code is not serialized — the config name + code version must match. Open issues show stats remain the #1 fine-tuning footgun: #711 (pi0.5 LIBERO LoRA 1% success, stats confusion), #773/#839/#662/#753 (compute_norm_stats), and #1025 proposing a read-only "normalization compatibility report" (fraction outside q01–q99, near-constant dims, NaN, shape mismatch).
3. **GR00T**: `processor.save_pretrained(processor_dir)` writes `processor_config.json` + `statistics.json`, executed on rank 0 with failure broadcast because "a torn write silently degrades inference" (`gr00t/experiment/experiment.py:254-256`; `model/gr00t_n1d7/processing_gr00t_n1d7.py:790-873`); also `final_processor_config.json`, `dataset_statistics.json`.
4. **lerobot ≥0.4**: normalization moved out of the policy into a serializable **processor pipeline** (`src/lerobot/processor/pipeline.py`): `policy_preprocessor.json` (step configs) + one `<step>.safetensors` per stateful step (stats), artifacts path-validated (`_save_pretrained`, lines 558-593); `migrate_policy_normalization.py` converts old checkpoints. Strongest pattern: deploy-time pre/post processing is data, loaded by `from_pretrained`, identical in training and inference.

**Recommendation** for the WAM repo: a checkpoint is a directory containing `model.safetensors` (or DCP shards + consolidated export), `config.json` (fully resolved model+processor config, schema-versioned), `processor/` (normalizer stats per embodiment as safetensors with dataset fingerprints, action-space spec: names/dims/units/abs-vs-delta/gripper convention/control freq/chunk length, camera names+resolution+view order, text encoder id + prompt template, VAE id + latent scaling factor), and `provenance.json` (git SHA, dirty diff hash, data mixture manifest + hashes, lockfile hash). The policy server must load *only* from this dir. Add a `check_norm_stats` tool (openpi #1025) and a deploy-time assertion that observation keys/shapes match the spec.

### 4.5 Testing strategies seen

- **Tiny-config end-to-end smoke test incl. resume**: openpi `scripts/train_test.py` runs config `debug` for 2 steps on CPU, then resumes to 4 (`resume=True`) — catches checkpoint/resume regressions cheaply. Configs `debug`, `debug_restore`, `debug_pi05` exist for this (`config.py:937-965`).
- **Golden outputs / backward compatibility**: lerobot `tests/policies/test_policies.py::test_backward_compatibility` compares `output_dict`, `grad_stats`, `param_stats`, `actions` safetensors in `tests/artifacts/policies/<ds>_<policy>_<extra>/` (regenerated by `save_policy_to_safetensors.py`) with `assert_close`; restricted to x86_64 + CPU because of FP drift; notes PyTorch versions change RNG (PR #1127).
- **Golden loss curves + loss comparison across commits/parallelisms**: torchtitan `scripts/loss_compare.py` (deterministic mode, seed checkpoint, `--assert-equal` for CI, compare `llama3_fsdp1` vs `llama3_fsdp2`), golden curves in `tests/assets/losses/{fake_pg,real_pg}`; CI runs most integration tests on **1 GPU with a Fake ProcessGroup** and the full set on 8 GPUs post-merge (`tests/README.md`). Documented caveat: some kernels (bicubic upsample backward) are non-deterministic → no golden.
- **Doc tests**: GR00T `tests/getting_started/test_*_md.py` execute README/getting-started snippets; `tests/examples/test_libero.py` etc. per-benchmark example tests.
- **Tiny datasets in-repo**: vla_foundry `tests/essential/shared/tiny_dataset` (tiny webdataset shards), dependency-group tests (`uv sync --group=inference`).
- **Numerical equivalence on port**: openpi `examples/convert_jax_model_to_pytorch.py` (JAX→PyTorch); torchtitan `scripts/checkpoint_conversion/numerical_tests_*.py` (HF↔titan logits parity).

**Recommendation**: (a) equivalence tests vs upstream Wan2.2/DiffSynth forward on random latents (fixed seed, bf16 tolerance + fp32 exact) before any training; (b) tiny-model (2-layer DiT, 64-dim) CPU/1-GPU smoke test that trains N steps, saves, resumes, and asserts bitwise-identical loss vs uninterrupted run; (c) parallelism-equivalence test (1 GPU vs FSDP2×SP2 loss curves within tolerance, Fake-PG where possible); (d) golden action outputs for released checkpoints on a fixed observation; (e) data-pipeline golden tests (fixed episode → exact frame indices/timestamps, normalized action values); (f) policy-server round-trip test against a mock env.
