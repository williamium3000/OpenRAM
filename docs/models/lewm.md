# LeWorldModel (LeWM) spec (port target)

Source: `lucas-maes/le-wm` @ `bf04d3e8` (2026-04-27, MIT; the last commit before the move to Lance datasets and
stable-worldmodel 0.1; `jepa.py` / `module.py` are the initial commit's 83f97d7 (2026-03-23) + a device fix, and HEAD
8edfeb3 still has the same model code), with its libraries `stable-worldmodel` 0.0.6 (envs, `World`, HDF5 dataset, CEM
solver, MPC policy; MIT) and `stable-pretraining` 0.1.6 (ViT, transforms, Lightning module / manager; MIT), the releases
current at le-wm's first commit. Paper: arXiv 2603.19312 (v3, Maes, Le Lidec, Scieur, LeCun, Balestriero). Released
checkpoints: HF `quentinll/lewm-{pusht,tworooms,cube,reacher}` (`weights.pt` = the `JEPA` state dict, `config.json` =
its hydra config; uploaded 2026-03-27, config rewritten 2026-03-31 to stable-worldmodel 0.1's class paths), datasets
`quentinll/lewm-*` (HDF5, zstd archives). Licenses: all MIT (code, weights, data cards), so the port copies code with
`# Copied from` headers.

## Architecture (18.03 M parameters: encoder 5.50 M, predictor 10.79 M, action encoder 0.16 M, projectors 2 x 0.79 M)
- **Encoder**: HF `ViTModel` (transformers 5.3.0) as `stable_pretraining.backbone.utils.vit_hf("tiny", patch_size=14,
  image_size=224, pretrained=False, use_mask_token=False)`: hidden 192, 12 layers, 3 heads, MLP 768, GELU (erf), LN eps
  1e-12, qkv bias, no pooler, attention dropout / hidden dropout 0, SDPA attention (the default `_attn_implementation`,
  checked). 224 / 14 = 16 x 16 patches + CLS = 257 tokens. `interpolate_pos_encoding=True` is passed, but at the trained
  size HF returns the table as is. The embedding of a frame is the **CLS token of the last hidden state** (after the
  final LayerNorm), then the **projector** MLP: Linear(192, 2048), BatchNorm1d(2048), GELU, Linear(2048, 192).
- **Action encoder** (`Embedder`): an action block = `frameskip` (5) consecutive env actions concatenated
  (PushT 5 x 2 = 10, cube 5 x 5 = 25): Conv1d(10, 10, k=1) over the time axis, then Linear(10, 768), SiLU,
  Linear(768, 192).
- **Predictor** (`ARPredictor`): learned positions [1, 3, 192] (`num_frames` = history 3) added to the embeddings, then
  6 `ConditionalBlock`s (dim 192, 16 heads x 64 = 1024 inner, MLP 2048, dropout 0.1 on the attention probabilities,
  the attention output and the MLP) with AdaLN-zero conditioning on the action embeddings (`SiLU, Linear(192,
  6 * 192)`, zero-initialized: shift / scale / gate for attention and MLP), causal SDPA, final LayerNorm. Each block's attention / MLP has its own
  pre-LayerNorm *after* the AdaLN-modulated LayerNorm (a double normalization the port keeps). Then **pred_proj**, an
  MLP like the projector. Input / cond / output projections of le-wm's `Transformer` are identities at these sizes.
- **SIGReg** (no parameters): `num_proj` = 1024 random directions per call, `A = randn(D, 1024)` from the global (CUDA)
  RNG, columns normalized; Epps-Pulley statistic on 17 knots of [0, 3] (trapezoid weights times the N(0, 1)
  characteristic function), times the batch size, averaged over projections and time steps.

## Training (`train.py`, `config/train/lewm.yaml`, `data/pusht.yaml`)
- **Data**: `swm.data.HDF5Dataset(name, num_steps=4, frameskip=5, keys_to_load=[pixels, action, proprio, state])`:
  a sample is a window of 20 env steps (every start with the whole window inside the episode, episode order), pixels at
  steps 0, 5, 10, 15 (uint8 224 x 224, stored that way), the 20 actions reshaped to 4 blocks of 10. PushT file: 18,685
  episodes, 2,336,736 steps -> 1,981,721 windows; pixels chunked 100 frames, compressed with an hdf5plugin filter.
- **Transforms** (CPU, dataloader workers): pixels `ToImage` (torchvision v2 `ToDtype(float32, scale=True)`, ImageNet
  `Normalize`) then `Resize(224)` (antialias, bilinear; identity here); action / proprio / state z-scored with
  `((x - mean) / std).float()`, float32 mean and **unbiased** std of the column over all non-NaN rows of the dataset
  (train + val), computed by torch on CPU. PushT has no NaN actions; elsewhere NaN steps become 0 after normalization
  (`nan_to_num` in the forward).
- **Split**: `spt.data.random_split(dataset, [0.9, 1 - 0.9], generator=Generator().manual_seed(3072))` over windows (not
  episodes): 1,783,549 training windows for PushT; the same generator then shuffles the training loader.
- **Loss** (`lejepa_forward`): `emb = encode(pixels)` [B, 4, 192], `act_emb = action_encoder(action)` [B, 4, 192];
  `pred = predict(emb[:, :3], act_emb[:, :3])`; `pred_loss = (pred - emb[:, 1:]).pow(2).mean()`;
  `loss = pred_loss + 0.09 * SIGReg(emb.transpose(0, 1))` (over all 4 frames). No stop-gradient, no EMA target.
- **Optimization**: Lightning 2.6.1 through `spt.Module` (manual optimization) / `spt.Manager`: precision `bf16`
  (= bf16-mixed: float32 weights, forward under `torch.autocast(bfloat16)`), AdamW lr 5e-5, weight decay 1e-3, betas /
  eps default, gradient clipping at global norm 1.0, `LinearWarmupCosineAnnealingLR` stepped after **every** optimizer
  step (manual optimization ignores the configured `interval: epoch`): warmup from 0 over max(1, int(0.01 x total))
  steps, cosine to 0 at total = 100 epochs x floor(1,783,549 / 128) = 1,393,300 steps (13,933 per epoch, warmup
  13,933); the first update has lr 0.
  Batch 128, 1 GPU, 6 workers, `max_epochs` 100, validation loss every epoch (10% split; logging only).
- **Seeds**: train.py passes no seed to the Manager: `seed_everything(None)`; the model is built before it, from an
  unseeded global RNG, so the reference's init is not reproducible run to run (our parity loads its recorded init).

## Planning (`eval.py`, `config/eval/pusht.yaml` + `solver/cem.yaml`, stable-worldmodel 0.0.6)
- **Episodes**: `HDF5Dataset(dataset)`, rows at least `goal_offset` + 1 = 26 steps before their episode's end; 50 rows
  drawn with `np.random.default_rng(42).choice(len(valid) - 1, 50, replace=False)`, sorted. Start = that row, goal =
  the row 25 steps later. All 50 episodes run at once in one `swm.World` of 50 `swm/PushT-v1` envs (render 224 x 224,
  history 1, frame skip 1, max 100 steps), reset with seed None, then each env's state and goal state set from the
  dataset (`_set_state`, `_set_goal_state`); the first observation and every goal image are the **dataset frames**
  (later observations are renders). Budget 50 env steps; success = `terminated` at any step (PushT: block within 20 px
  and pi / 9 of the goal pose).
- **Policy** (`WorldModelPolicy`): when its buffer is empty, transform the 50 current frames and goals (torchvision v2:
  `ToImage, ToDtype(float32, scale), Normalize(ImageNet), Resize(224)`, per frame, CPU) and call the solver; the plan
  [50, 5, 10] is reshaped to 25 env actions per env and executed in full (receding horizon 5 = horizon), so 2 plans per
  episode. Each env action is mapped back with sklearn's `StandardScaler.inverse_transform` fitted on the dataset's
  actions (float64 mean, **population** std; sklearn 1.8 casts both to the action's float32 and computes
  `x * scale + mean` in float32). Warm start: the unexecuted rest of the plan, empty here.
- **CEM** (`CEMSolver`, batch_size 1, 300 samples, 30 iterations, top 30, var_scale 1, seed 42): one CUDA
  `torch.Generator` seeded at construction for the whole eval; envs solved one after another. Per env and iteration:
  `candidates = randn(1, 300, 5, 10, generator) * std + mean` (std starts at 1, mean at 0), candidate 0 = the mean;
  `cost = JEPA.get_cost`: the goal frame and the current frame encoded alone (batch 1), the rollout of each candidate
  (`JEPA.rollout`: the first block with the observed embedding, then 4 autoregressive predictions over the last 3
  embeddings, the action encoder re-run on the whole growing action sequence each time, a final prediction), cost =
  squared L2 distance of the last predicted embedding to the goal embedding; mean / std (unbiased) of the 30 cheapest.
  The plan is the final mean.
- Results file: `pusht_results.txt` (config + metrics) next to the policy checkpoint; one mp4 per env.

## Paper vs code (and notes)
- Epochs: paper App. E "we train each world model for only 10 epochs" (all four envs); config `max_epochs: 100`.
  The released `weights.pt` carries no epoch / optimizer state, so which one produced it is unknown (open question).
- CEM iterations: paper App. D "30 iterations in PushT and 10 in the other environments"; `solver/cem.yaml` 30 for all.
- Predictor history: paper "3 for PushT and OGBench-Cube, 1 for TwoRoom"; every released config has `num_frames` 3 and
  the rollout's default `history_size=3`.
- Paper pseudo-code `lambd=0.1`; config `sigreg.weight` 0.09 (paper Fig. 16: best near 0.09).
- Paper "15M parameters"; the model has 18.03 M (incl. projectors).
- Normalization: training z-scores with torch's unbiased std, planning maps back with sklearn's population std (a
  factor sqrt(n / (n - 1)) ~ 1 + 2.2e-7 on PushT's 2.34 M actions). Kept as is (two stat sets in the config).
- The train / val split is over overlapping windows, not episodes.
- `seed_everything(None)` + model built before seeding: training runs are not reproducible.
- PushT planning success: paper 96.0 +- 2.83 (3 training seeds, the same 50 episodes).

## Reference environment (`scripts/setup_lewm_ref.sh`, `scripts/download_lewm_assets.sh`)
- `~/openram/third_party/le-wm` @ `bf04d3e8` (on `sys.path` via `lewm_ref.pth`); `envs/lewm_ref`: Python 3.12, torch
  2.7.1+cu128 / torchvision 0.22.1+cu128 (= the openram env; the authors' torch is not recorded), the rest pinned by
  `scripts/lewm_ref_requirements.txt` = the resolution of `stable-worldmodel[train,env]==0.0.6 stable-pretraining==0.1.6`
  on PyPI as of 2026-03-24 (README's install on that day): transformers 5.3.0, lightning 2.6.1, numpy 2.4.3,
  scikit-learn 1.8.0, gymnasium 1.2.3, pymunk 7.2.0, pygame 2.6.1, mujoco 3.6.0, h5py 3.16.0, hdf5plugin 6.0.0, ...
- Weights in `models/quentinll/lewm-<env>` (HF revisions pinned in the download script), data in `data/lewm`
  (= `STABLEWM_HOME`: `pusht_expert_train.h5`, 46.3 GB, ...).

## Port (`openram/models/lewm/`, `openram/data/lewm.py`, `openram/eval/lewm.py`)
- `configuration_lewm.py`: `EncoderConfig`, `PredictorConfig`, `LeWMConfig` (defaults = the released checkpoints and the
  reference's training / CEM settings); the four action statistics are required fields (the reference recomputes them
  from the dataset at every run; `openram.data.lewm.action_stats` reproduces both computations).
- `modeling_lewm.py`: the ViT copied from transformers 5.3.0 (trimmed), the predictor / action encoder / MLPs / SIGReg /
  `encode` / `predict` / loss / rollout / cost copied from le-wm and the CEM from stable-worldmodel, in the reference's
  operation order. Parameter names = the reference's state dict. `forward(pixels, action)` = the training loss;
  `encode_observation` + `sample_actions` = one CEM plan per env (batch 1, env order, noise from the given generator on
  its device: a CUDA generator in the eval, as the reference; this deviates from the framework's CPU-generator
  convention because the parity needs the reference's random stream).
- `processing_lewm.py`: torchvision v2 functional `to_dtype` / `normalize` / `resize` (the kernels the reference's
  transforms call), the training z-score with padded steps zeroed, sklearn 1.8's StandardScaler inverse (float32).
- `convert_lewm_checkpoint.py`: `weights.pt` + `config.json` + the dataset -> openram checkpoint (strict load).
- `openram/data/lewm.py`: the HDF5 reader (reference windows and order), `train_split` (= `spt.data.random_split`),
  `action_stats`.
- `openram/eval/lewm.py`: le-wm's eval.py protocol with stable-worldmodel's own `World` / envs / dataset sampling and
  our policy (`PlanningPolicy`), run in `envs/lewm_ref`. **Why the reference's envs rather than an openram env
  adapter**: the simulators (pymunk PushT with its pygame renderer, the MuJoCo / dm_control envs), the state-setting
  callables and `evaluate_from_dataset` define the benchmark; a rewrite could only be validated against them step by
  step, while running them is exact by construction and keeps the four envs at no cost. They are isolated in the
  reference env (the LIBERO pattern), openram is imported there through `PYTHONPATH`.
- Trainer: `TrainingArguments.autocast_dtype` (forward under `torch.autocast`, Lightning's bf16-mixed with
  `param_dtype="float32"`).

## Parity
Reference side: `envs/lewm_ref`, the reference's own scripts run unmodified through hydra with recording hooks
(`scripts/parity/lewm_ref.py`: `convert` = the README's conversion of the HF weights to the `_object.ckpt` eval.py loads;
`eval`; `train`). Ours: `openram` imported in the same env (`PYTHONPATH`; also checked in the openram env where noted).
Every comparison is `torch.equal` / `np.array_equal` unless stated. Drivers: `scripts/parity/lewm_infer.sh`,
`scripts/parity/lewm_train.sh`.

1. **Data** (`scripts/parity/lewm_data.py`, CPU, <host>, 2026-11-30): our `LeWMDataset` + processor vs stable-worldmodel's
   `HDF5Dataset` + le-wm's `get_img_preprocessor` / `get_column_normalizer` on PushT: 1,981,721 windows on both sides;
   `train_split` = `spt.data.random_split` (seed 3072) index for index; the four action statistics = torch's / sklearn
   `StandardScaler`'s exactly (and the converted config's); pixels [4, 3, 224, 224] and action blocks [4, 10] of 64
   windows (first, second, last, 61 random): **64 / 64 identical**.
   TwoRoom, Reacher, Cube (`lewm_data.py <ckpt> <name>`, each with its le-wm data config's keys, 2026-12-04): the same
   checks, **all identical** (730,809 / 1,820,000 / 1,820,000 windows; subsets; statistics; 64 / 64 windows, Cube's
   action blocks 5 x 5 = 25 wide).
2. **Network, CEM, eval loop** (`lewm_infer.sh`, released `lewm-pusht`, <host> GPU 2, 2026-11-30).
   - The reference's own eval (`runs/lewm_infer/ref_a`): **96.0 %** (48 / 50), = the paper's 96.0.
   - *Open loop on its recorded plans* (`lewm.py infer`; 2 plans x 50 envs; in the reference env and again in the
     openram env, numpy 2.5.4): our processor on the raw uint8 frames / goals = its transformed model inputs (2 / 2
     plans, pixels and goals); our per-env embeddings of the frame and the goal (100 / 100 each); the first CEM
     iteration's rollout [300, 6, 192] and costs [300] of env 0 (2 / 2); the **CEM plans of all 50 envs from its CUDA
     generator state (100 / 100 env plans)**: all bit-identical, in both envs.
   - *Closed loop, unseeded* (`runs/lewm_infer`): first run, every env action differed by 1 float32 ulp: sklearn 1.8's
     `inverse_transform` casts its float64 statistics to float32 (array API) where the port assumed numpy's mixed
     precision; fixed in `postprocess_actions`. Then the reference does not reproduce itself: two runs of its eval
     (`ref_a`, `ref_b`, same code and GPU) agree on the first plan of all 50 episodes, but after the first 25 identical
     actions the renders of 13 envs differ, so 13 / 50 episodes take other actions from step 25 on (outcomes 50 / 50
     equal, 96.0 % both). The eval resets every env with `seed=None` (the dataset has no seeds), and PushT's reset moves
     the bodies to random poses before the dataset state is set; the pymunk state left behind evidently depends on it.
   - *Closed loop, seeded* (`runs/lewm_infer_seeded`, `RESET_SEED=0`: env i reset with seed i on both sides, the only
     harness change): the reference then reproduces itself (`ref_a` vs `ref_b`: 50 / 50 episodes, every action
     identical). The reference's eval (`ref_a`, 96.0 %) vs ours (`openram.eval.lewm` with our processor / policy /
     CEM on the same `World`, envs, dataset rows and CUDA generator seed): **50 / 50 episodes with every env action
     bit-identical at all 50 steps, `terminated` identical at every step, 96.0 % on both sides**. Ours ran the 50
     episodes in a fraction of the reference's time: the reference re-encodes the frame and the goal at every CEM
     iteration from a 300x expanded copy of the images moved to the GPU (~180 MB per call), ours encodes them once per
     plan (bit-identical, see above).
   - *TwoRoom, Reacher, Cube* (same driver, <host> GPU 0, 2026-12-03/04; `RESET_SEED=1000`; Reacher plans on
     `reacher`, see open question 2). Open loop: all bit-identical as for PushT (pixels, goals, 100 / 100 embeddings,
     rollout, costs, 100 / 100 env plans), in both envs. MuJoCo envs first: with its default MSAA (`offsamples=4`)
     one Reacher state drawn 20 times gave 10 distinct frames (+-1), so the reference did not reproduce itself
     (Reacher `ref_a` vs `ref_b`: 35 / 50 episodes); the parity runs render without MSAA (`scripts/parity/no_msaa`,
     both `MjModel.from_xml_string` (ogbench) and `from_xml_path` (dm_control)), then one state draws 1 frame.
     Closed loop, reference vs ours: **TwoRoom 50 / 50 episodes, every action bit-identical at all 50 steps, 86.0 %
     both; Reacher 50 / 50, all 50 steps, 80.0 % both; Cube 50 / 50 identical up to the episode's success (49 / 50
     at all 50 steps), `terminated` identical at every step, 64.0 % both.** The one Cube episode (env 35) succeeds at
     step 8 and differs from step 25 on: after success the env auto-resets with unseeded randomness, so its later
     actions are not reproducible (`ref_a` vs `ref_b` differ there too, in the same env from the same step; ours =
     `ref_b` at every step) and do not count (the episode's success is final). `compare` reports both:
     `episodes_with_identical_actions` (all steps) and `episodes_identical_until_done` (up to the first success).
3. **Training steps** (`lewm_train.sh`, <host> GPU 2, `runs/lewm_train`, 2026-11-30): le-wm's train.py (hydra,
   `data=pusht`, Lightning bf16-mixed, its own loader / split / sampler, 6 workers) stopped after 6 optimizer steps vs our
   trainer (`openram.trainer.train`, FSDP2 on 1 rank, `param_dtype` float32, `autocast_dtype` bfloat16, AdamW 5e-5 /
   1e-3, clipping 1.0, warmup 1% from 0 then cosine over 1,393,300 steps) with our reader / processor / policy, from the
   reference's recorded initial weights, on its batches (its training subset in its sampler order, read unshuffled), from
   its CUDA RNG state at the first step (SIGReg projections, dropout); `torch.use_deterministic_algorithms(True)` on
   both sides. **All 6 steps bit-identical**: batch pixels / actions (sha1), LR (0, then 3.589e-9 x k), loss, prediction
   loss, SIGReg loss, **297 / 297 gradients** before clipping, **303 / 303 parameters and buffers** (BatchNorm running
   stats included) after every step (8.4 M of the 18.0 M values moved from the init by step 6). The reference repeated
   from the same init and RNG state reproduces itself bit for bit too. In default mode (`runs/lewm_train_default`, no
   deterministic algorithms) the reference does not reproduce itself: its repeat from the same init, RNG state and
   batches has 194 / 297 gradients equal at step 1 (max relative L2 difference 1.4e-3) and losses apart from step 6;
   ours vs the reference looks the same (193 / 297 at step 1, losses apart from step 4): nondeterministic CUDA kernels
   in the backward, as for VLA-0, not a port difference.
   TwoRoom, Reacher, Cube (`lewm_train.sh ... 6 1 <tworoom | dmc | ogb>`, <host>, 2026-12-04; our side from each
   env's converted release config): **all 6 steps bit-identical** in each env (batches, losses, 297 / 297 gradients,
   303 / 303 parameters and buffers after every step), the reference vs itself too. The batch hash is taken on the
   action as the model consumes it (le-wm's `nan_to_num`: episode-end padding is NaN in these datasets, 0 in ours).
   The LR differs by one float64 ulp at 1-2 of the 6 steps (e.g. 2.9194239003503312e-08 vs ...331e-08): the warmup's
   arithmetic order (see "Training recipe"); AdamW applies it to float32 weights, which come out identical.

## Training recipe (`recipes/lewm.py`, `run/lewm_pusht.sh`)
- le-wm's own recipe on one GPU: batch 128, AdamW 5e-5 / 1e-3, clip 1.0, warmup 1% from 0 then cosine to 0, bf16
  autocast on float32 weights, the reference's 90% training subset (seed 3072), `epochs` x 13,933 steps; a policy
  export every epoch, each planned with le-wm's protocol (`scripts/eval_lewm.py`, 50 episodes, ~10 min each).
- Kept deviations (training only; reproduction target = planning success, not per-bit): our sampler (seeded, padded
  epochs; same number of steps), seeded init (le-wm's is unseeded), no validation pass, the LR's float64 arithmetic
  order (`base * (k / w)` vs spt's `(base * k) / w`: no fp32 difference in the warmup, one cosine step over the run).
- Epochs (open question): le-wm's config trains 100 epochs (1,393,300 steps); the paper says 10 for every env and
  "a few hours on a single GPU"; the checkpoint does not say. Proposal: 10 epochs first (the paper's claim, 139,330
  steps), planning eval of every epoch's export, then decide on 100.
- **Reproduction, PushT** (`runs/lewm_pusht_r1`, <host>, one GPU, `epochs=10 num_workers=16`, 139,330 steps,
  2026-12-02/03, 17.6 h with the 10 evals): planning success per epoch 70 / 82 / 90 / 94 / **98** / 94 / 92 / 96 / 96 /
  **96.0** (the last export = the paper's 96.0 and the released checkpoint's 96.0 under the same protocol; 50 episodes,
  unseeded resets as le-wm's eval). 10 epochs suffice: the paper's setting reproduces.
- Cost: the reader is the bottleneck. The HDF5 pixels are compressed in chunks of 100 frames, so every 4-frame window
  decompresses one or two whole chunks (as the reference's reader does): one batch of 128 takes 1.75 s with 6 workers
  (le-wm's setting) and 0.49 s with 16 (<host>, loaded host). The parity runs trained at ~1 step / s, but on a GPU
  another job kept at 98 %; the network itself (4.4 TFLOP per step) should take well under 0.2 s on an idle A100.
  Estimate with 16 workers: ~0.5 s / step -> 10 epochs ~ 20 GPU-hours, 100 epochs ~ 8 GPU-days (1 GPU, ~12 GB).
  A lossless re-chunked copy of the HDF5 (1 frame per chunk, same bytes) would make it GPU-bound (optimization, later).
  Each planning eval: ~10 min on an idle GPU (2 CEM solves of ~4 min for 50 envs, plus le-wm's slow episode scan).

## Open questions (for the user)
1. Training length: the paper's 10 epochs reproduce PushT (96.0); le-wm's config says 100 (not run).
2. Reacher: le-wm's `config/eval/reacher.yaml` plans on `dmc/reacher_random`, which the HF collection does not ship (its
   `reacher.h5` is the training set: 10,000 episodes x 201 steps, float64 actions); the eval would need either that
   file (Google Drive?) or `reacher.h5` as the eval set (a deviation).
3. The env-reset seeding of the parity harness (`RESET_SEED`) is not part of le-wm's protocol; the final evals run
   unseeded as the reference (its run-to-run spread on PushT: 13 / 50 trajectories differ, outcomes equal here).
