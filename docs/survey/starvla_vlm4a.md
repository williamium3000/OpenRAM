# StarVLA VLM4A model-side inventory (commit fcb00759, branch starVLA_dev)

Read-only study of `starVLA/model/` (citations are relative to `starVLA/model/` unless they are prefixed with
`training/`, `deployment/`, `examples/`, `config/`). Nothing in their repo was run. Parts A–D below were written by
four parallel readers and merged here. Where they overlap, the per-part text is authoritative for line numbers.

## 0. One-screen matrix

| Framework (registry name) | Backbone(s) | Extras | Features the head reads | Head | Loss | Notes |
|---|---|---|---|---|---|---|
| QwenGR00T | any `get_vlm_model` | – | `hidden_states[-1]`, all tokens [B,L,H] + bool pad mask | GR00T DiT-B ×16, interleaved SA/CA, 32 future tokens + state tok | flow MSE (velocity), Beta(1.5,1), s=0.999, ×R=8 tiled; Euler 4 | reference GR00T path (A §3.1) |
| CosmosGR00T | Cosmos-Reason2-2B | – | same | same | same | code ≡ QwenGR00T; only defaults differ (A §3.4) |
| Gemma4GR00T / MiniCPMGR00T | Gemma4 / MiniCPM-V | – | same | same | same | subclass + hidden-size assert (A §3.2) |
| QwenDual | any | DINOv2-S/14 + Linear, tokens concatenated after VLM | `hidden_states[connect_layer_index]` ⊕ DINO, **no mask** | GR00T | same | resize to 224 in train forward (A §3.5) |
| LangForce | Qwen3-VL (special-token ids) | 64 `<\|action_i\|>` vocab tokens | last layer at 64 query positions, prior (A+L) and posterior (L+A) passes | GR00T ×2 calls | 0.7·post + 0.3·prior − 0.1·LLR | not decomposable as-is (A §3.6) |
| QwenPI (alias QwenFM) | any | – | `hidden_states[-N:]` (N=#text layers), one layer per DiT block | LayerwiseFM DiT, width = VLM H | flow MSE, Beta(1.5,1), **R hard-coded 2**; Euler 4 | canonical vs legacy interleave (B §1–2) |
| Gemma4PI / MiniCPMPI | Gemma4-E2B / MiniCPM-V-4.6 | – | same | same | same | subclass + assert (B §4–5) |
| QwenPI_v3 | any | per-layer LN+Linear → 1024 | same, projected | LayerwiseFM @1024 | same, R=`trainer.repeated_diffusion_steps` (16) | state goes into the text as 256-bin ids; legacy interleave by default (B §3) |
| QwenDiscreteDiffusion | any | – | all layers (QwenPI path), **no mask** | Layerwise DiT, 1 token per scalar, 256 bins | masked CE (cosine MaskGIT), + 0.1·L1 through argmax (no grad); 8-round decode | module-global config mutation (B §6) |
| MiniCPMRobotManip | openbmb/MiniCPM-RobotManip (remote code) | inside remote code | inside remote code | not in repo | 500·xyz MSE + 10·rot6d MSE + gripper L1 | does not decompose (B §7) |
| QwenFast | Qwen `-Action` vocab | FAST tokenizer (no params) | none: LM logits | LM | CE on `<robot_action_k>` | `generate()` under bf16 (D §1) |
| QwenOFT | any | "🔍"×chunk placeholder tokens | last layer at the last-chunk positions | 2-block MLP per token | L1 (fp32) | optional state as text (D §2) |
| QwenAdapter | Qwen `-Action` (OFT/Adapter shapes) | 64 learnable queries written into embeddings at "🔍" positions | all layers (vision span + query span) | VLA-Adapter 24-block bridge-attention head | L1 | argmin vision-span bug, mismatched RoPE (D §3) |
| InternVLA-M1 | Qwen2.5-VL-3B | DINOv2-S + 16-block layer-wise QFormer → 64×768 | hidden states 20–35, full seq | CogACT DiT-B in-context, DDPM cosine 100 steps, ε-pred | MSE ×4 repeat, 10% null-cond (CFG) | DDIM 5 steps, CFG 1.5 (D §4) |
| PI0 | vendored PaliGemma (Gemma-2B + SigLIP So400m) | Gemma-300M action expert | **per-layer joint QKV attention** (shared KV, not hidden states) | expert, 18 layers | MSE on u = ε − a over 32 dims (pad incl.), Beta(1.5,1)·0.999+0.001 | Euler 10 from t=1, prefix KV cache (C §1) |
| PI05 | same | expert with adaRMS time conditioning | same | same | same | no state token; state only as discretised text (C §2) |
| ABot_M0 | any `get_vlm_model` | VGGT (frozen, `no_grad`) + cross-attention fuser | last hidden ⊕ VGGT last aggregator layer (view 0), no mask | AML GR00T-style DiT, x0-pred → velocity | flow MSE, 1−t clamp 0.05 (train only), R=4 | **crashes at construction** (`VGGT` import commented out) (C §3) |
| EgoVLA | VILA (SigLIP-384 + Qwen2-1.5B, mlp_downsample) | – | full sequence + 2×horizon query tokens + 6 proprio tokens | 6-layer single-head post-norm transformer encoder | L1, hand-split even/odd queries (48-d each) | decoder weights never loaded; multi-image bug (C §4) |

## 1. VLM wrappers (`modules/vlm/`, dispatched by **substring of `framework.qwenvl.base_vlm`**, `modules/vlm/__init__.py:1-45`)

The test order is Qwen2.5-VL|nora → Qwen3-VL → Qwen3.5 → gemma-4|gemma4 → molmo2 → minicpm-v|minicpmv → florence →
cosmos-reason2 → egovla|ego_vla|vila. **Renaming a local checkpoint directory changes the backbone class.**

| Wrapper | HF class / dtype / attn | Prompt | Notes | Used by |
|---|---|---|---|---|
| `QWen2_5._QWen_VL_Interface` | `Qwen2_5_VLForConditionalGeneration`, `torch_dtype="auto"`, attn from cfg (flash→sdpa fallback) | images then text, `CoT_prompt.replace("{instruction}")`, `apply_chat_template` (adds default system prompt), `qwen_vl_utils.process_vision_info` | left pad; `generate()` under **fp16** autocast; FAST id range 151665–153712 | every `get_vlm_model` framework; M1 and QwenFast/Adapter configs |
| `QWen3._QWen3_VL_Interface` | `Qwen3VLForConditionalGeneration`, bf16, **`attn_implementation="sdpa"` hard-coded (QWen3.py:53)**, `ignore_mismatched_sizes=True` | processor `apply_chat_template(tokenize=True)`, no system prompt | left pad; FAST range only if `-Action` in id | default for QwenGR00T/PI/PI_v3/OFT/LangForce |
| `QWen3_5._QWen3_5_VL_Interface` | `Qwen3_5ForConditionalGeneration`, bf16, attn from cfg | as Qwen3; `add_generation_prompt=True` even with solutions | transformers ≥ 5.2; FAST 248077+ | QwenOFT real-robot configs (Qwen3.5-0.8B) |
| `Gemma4._Gemma4_VL_Interface` | `Gemma4ForConditionalGeneration`, bf16, attn from cfg | images then text, chat template | `drop_audio_tower` changes state_dict keys; `logits_to_keep=1`; asserts H=1536 | Gemma4GR00T, Gemma4PI |
| `MiniCPM_V._MiniCPM_VL_Interface` | `AutoModelForImageTextToText`, bf16, sdpa | as Gemma4 | transformers ≥ 5.7; `logits_to_keep=1` with TypeError retry | MiniCPMGR00T, MiniCPMPI |
| `Molmo2._Molmo2_VL_Interface` | bf16, chat template, left pad | – | – | **no framework or config** |
| `Florence2._Florence_Interface` | fp16 weights run under bf16 autocast; encoder last layer only | fixed task prefix, **mutates caller's instruction list in place** | one image per sample; ignores pad mask | only stale `framework_py` configs (QwenGR00T / QwenDual) |
| `CosmosReason2._CosmosReason2_Interface` | `Qwen3VLForConditionalGeneration`, bf16, attn from cfg | copy of Qwen3 | **no left-pad forcing**; no labels; global `warnings.filterwarnings("ignore")` | CosmosGR00T |
| `VILA._EgoVLA_VILA_Interface` (+`vila_egovla/`) | SigLIP-384 + Qwen2-1.5B + mlp_downsample | bare text + `<image>` + queries, no chat template | – | EgoVLA (imported directly) |
| `OpenPIPaliGemma` (+`openpi_transformers/`) | vendored Gemma/SigLIP (transformers 4.53.2 port), OpenPI fp32-keep list | OpenPI tokenisation | not reachable via `get_vlm_model` | PI0, PI05 |

The released configs (`config/training/*.yaml`, `examples/**/train_files/*.yaml`, §7) use Qwen2.5-VL-3B(-Action),
Qwen3-VL-4B(-Action), Qwen3.5-0.8B, MiniCPM-RobotManip and VILA. Gemma4, MiniCPM-V, Molmo2 and Florence2 ship with no
training YAML, only `__main__` smoke configs.

## 2. Cross-cutting plumbing (all frameworks)

- **Config**: `merge_framework_config(DefaultDataclass, cfg)` (framework/share_tools.py:186-258) puts the YAML
  `framework:` node over the dataclass defaults. **A key missing from an old checkpoint's config.yaml silently
  takes today's default.** `apply_config_compat` (share_tools.py:418-524), run on load (share_tools.py:387) and in
  training: `action_horizon ↔ future_action_window_size+1`, `diffusion_model_cfg.output_dim ← hidden_size`,
  `cross_attention_dim ← qwenvl.vl_hidden_dim`, `action_hidden_dim ← hidden_size`, `past_action_window_size ← 0`,
  stamps `version_id="0.21"`.
- **Loading**: `baseframework.from_pretrained` (framework/base_framework.py:254-321) reads `run_dir/config.yaml` and
  `dataset_statistics.json`. It builds the framework (the base VLM is first loaded from `qwenvl.base_vlm`) and then
  calls `load_state_dict(strict=True)`. PI0 has its own `strict=False` loader that drops shape mismatches with only
  a log line (C §1). `build_framework` itself warns that the latest code may not reproduce older released
  checkpoints (base_framework.py:105-116).
- **Loss routing**: `compute_loss(tag)`: `vla` → `forward`, `vlm` → `forward_vlm` = `qwen_vl_interface(**batch).loss`,
  times a per-tag `loss_scale` (base_framework.py:186-252).
- **Precision**: the trainer wraps forward in autocast bf16 (training/train_starvla.py:420), DeepSpeed runs with bf16
  params, and frameworks nest autocast fp32 around the head. Action targets, noise and t are created in the VLM
  hidden dtype (bf16) before the head (A §6.1, B §10.2).
- **Images**: training images come pre-resized from the dataloader. Inference uses `to_pil_preserve` (no resize) and
  then `resize_images(obs_image_size)` with PIL default BICUBIC (training/trainer_utils/trainer_tools.py:171-184).
  Only QwenDual also resizes inside forward (to 224 by default). PI0/PI05 use their own `resize_with_pad` 224×224, PIL BILINEAR, zero pad, then `x/255*2-1` (C §1). ABot's VGGT path uses `tools.preprocess_images` (BICUBIC to width, height rounded to a multiple of 14, center crop).
- **State-as-text**: `add_discretized_state_to_instruction` (share_tools.py:534-559) produces
  `"<instr> [STATE] <256-bin ids of state[0]> [ACTION]"` using `np.digitize` over `linspace(-1,1,257)[:-1]`, minus 1.
  Used by QwenPI_v3, QwenOFT (optional) and PI05; padded values below −1 map to bin −1 (C §2).
- **Env vars**: `USE_CANONICAL_FORWARD` exists only in the launcher
  (examples/simBenchmarks/LIBERO/eval_files/run_policy_server.sh:24-29). It is mapped to
  `framework.action_model.diffusion_model_cfg.use_canonical_forward`, an alias of `interleave_self_attention`
  (flow_matching_head/cross_attention_dit.py:211-225). The released `StarVLA/Qwen3-VL-PI-LIBERO-4in1` needs `false`
  plus 4 steps (examples/simBenchmarks/LIBERO/README.md:79-93). Other env vars: `CHECKPOINT_BASEDIR` (ABot_M0.py:10),
  `TORCH_HOME` (dino.py:49); `DEBUGPY_ENABLE` and `DEBUG_MODE` appear only in `__main__` blocks.

### Canonical vs historical LayerwiseFM / DiT forward (B §2)
- **Canonical** (`interleave_self_attention=True`): odd blocks are self-attention over [state, future, action] with
  no mask. Even block i cross-attends to `vl_embs_list[i]`, so odd VLM layers are never read.
- **Historical** (before PR #373, c521dec): every block cross-attends to its own layer.
- `cross_attention_dim == inner_dim` gives identical param shapes, so a **checkpoint loads silently under the wrong
  mode**. The mode must come from the checkpoint's training-time config or the launcher override.
- GR00T head (fixed width 768): a wrong mode fails strict load through shape mismatch, unless the VLM H equals 768.

## 3. Copy-paste vs genuinely different

- **Pure copies or subclasses (configs, not frameworks)**: CosmosGR00T ≡ QwenGR00T code; Gemma4GR00T and
  MiniCPMGR00T are QwenGR00T subclasses plus asserts; Gemma4PI and MiniCPMPI are QwenPI subclasses plus asserts.
  The real difference sits in the wrapper picked by `base_vlm` (padding side, attn impl, system prompt, processor
  resize).
- **Small real deltas on a copied body**:
  - QwenDual = QwenGR00T + DINO tokens + `connect_layer_index` + no mask + resize in forward.
  - QwenPI_v3 = QwenPI + per-layer projector + state-as-text + R from trainer + legacy interleave default.
  - QwenDiscreteDiffusion = QwenPI encoder + DD head + no mask.
- **Genuinely distinct**: LangForce, QwenFast, QwenOFT, QwenAdapter, InternVLA-M1, PI0/PI05, ABot_M0, EgoVLA,
  MiniCPMRobotManip.
- **Easy-to-miss hard-codes**:
  - QwenPI `repeated_diffusion_steps=2` (QwenPI.py:224) ignores the YAML.
  - QwenGR00T `.get(R, 4)` in code vs 8 in the dataclass.
  - Qwen3 wrapper forces SDPA.
  - The GR00T head reads `noise_beta_*`, `noise_s`, `num_timestep_buckets`, `num_target_vision_tokens` as
    attributes, but the QwenDual, LangForce and ABot dataclasses omit them, so they must come from YAML.
- **Dead code**:
  - `spike_action_model_multitimestep.py` (never imported).
  - `DiTCrossAttn`, `timestep_sampler.py`, `dino_transforms.py`.
  - GR00T `CategorySpecific*` and `MultiEmbodimentActionEncoder`.
  - LayerwiseFM `proj_out_*`, built and saved but bypassed.
  - QwenPI_v3 `state_encoder`, built but never fed.
  - `read_model_config` (json), a duplicate of `read_mode_config`.

## 4. Bit-parity must-copy list (union; details per part)

1. **RNG order per head call**: CUDA `randn` noise → **CPU** Beta (global CPU generator) → CUDA dropout (DiT p=0.2
   + final_dropout). LangForce calls the head twice, prior first. M1: QFormer dropout → noise → timestep →
   null-cond draw; DDIM consumes RNG every step even with eta=0. DD: `rand(B)` then `rand(B,T,D)`.
2. **Repeat layout** `.repeat(R,1,1)` (tiled, batch-major), and the effective R per framework (2 / 4 / 8 / 16,
   from different keys).
3. **bf16 quantisation** of targets, noise, t (cast before clamp/affine) and state. `t_disc = (t·1000).long()`.
   Inference initial noise is in bf16.
4. **Masks**: padding mask passed (QwenGR00T family, QwenPI family) vs not passed (QwenDual, QwenDD, LangForce,
   ABot, Adapter zero pads). Left padding is forced in all wrappers except CosmosReason2. PI uses block-causal
   masks with −2.38e38.
5. **Interleave mode** per checkpoint (canonical vs legacy), which loads silently for LayerwiseFM.
6. **Attention impl and library versions**:
   - SDPA forced for Qwen3; transformers pinned per backbone (Gemma4 ≥5.5, MiniCPM ≥5.7, Qwen3.5 ≥5.2,
     OpenPI vendored 4.53.2).
   - diffusers (Attention mask prep, GELU-tanh FF); timm fused attention (M1).
   - PI0 sets `torch.set_float32_matmul_precision("highest")` globally.
7. **Image path**:
   - Qwen2.5 uses `qwen_vl_utils` smart_resize; Qwen3/Cosmos resize inside the processor.
   - PIL BICUBIC to `obs_image_size` at inference only (QwenDual in training too; PI uses BILINEAR resize_with_pad).
   - DINO: torchvision bilinear 224 + ImageNet norm, in a ThreadPoolExecutor (order preserved).
8. **Prompt text**: the Qwen2.5 default system prompt, the `CoT_prompt` template (LIBERO default: `"Your task is
   {instruction}. To identify the key objects…"`), M1 lower-cases instructions at inference only, Florence prefix
   mutation, state-as-text pad = −2 → bin −1.
9. **Vocab extension**: LangForce seeds `<|action_i|>` rows with mean + `Generator(device).manual_seed(42)` noise; no
   resize because Qwen3 already has spare rows. The `-Action` vocab (+2048 FAST tokens) fixes embedding shapes for
   QwenFast, OFT and Adapter.
10. **Solver details**:
    - GR00T and LayerwiseFM: Euler with buckets {0,250,500,750}.
    - PI: Euler 10 from t=1, with `x_t = t·ε + (1−t)·a` (reversed time convention vs GR00T `x_t = (1−t)·ε + t·a`).
    - M1: DDIM {0,20,40,60,80} with CFG 1.5; the sampler is cached, so a changed step count is ignored.

## 5. Proposed orthogonal axes

```
VLA = Backbone  ×  Reader (which features, how)  ×  Head  ×  Extras (optional encoders / fusers / token schemes)
```

- **Backbone** (prompt builder + processor + forward returning hidden_states/KV):
  - Qwen2.5-VL, Qwen3-VL, Qwen3.5, Cosmos-Reason2 (Qwen3-VL arch, different pad side), Gemma4, MiniCPM-V, VILA,
    Florence2, Molmo2.
  - Backbone-local knobs that affect bits: attn impl (with the Qwen3 forced-SDPA quirk), padding side, system
    prompt, image resize path, CoT template, `logits_to_keep`, `drop_audio_tower`.
  - The backbone should be chosen explicitly, not by path substring.
- **Reader** (VLM output → head conditioning):
  - `last` — all tokens + mask (QwenGR00T family, ABot).
  - `layer[k]` (QwenDual `connect_layer_index`).
  - `all_layers[-N:]`, one per head block (QwenPI family, DD).
  - `all_layers` + per-layer projector (QwenPI_v3).
  - `layers[a:b]` → layer-wise QFormer (M1).
  - `query_positions(last)` (QwenOFT placeholders, LangForce action tokens).
  - `query_positions(all_layers)` with embedding-level query injection (QwenAdapter).
  - `logits` (QwenFast).
  - The mask on/off switch has to be a reader flag, because several frameworks omit it on purpose.
- **Head**:
  - GR00T-DiT (cross-attn, interleave flag, future tokens, state token).
  - LayerwiseFM-DiT (width = reader width, interleave/canonical flag).
  - LayerwiseDiscreteDiffusion.
  - MLP-L1 (OFT).
  - VLA-Adapter bridge head.
  - CogACT DiT DDPM/DDIM + CFG (M1).
  - AML DiT (x0-pred → velocity).
  - FAST-LM (no params).
  - EgoVLA encoder head.
  - Shared sub-axes: objective (velocity-MSE / x0-MSE / ε-MSE / L1 / CE), time sampler (Beta(α,β), s, clamp),
    repeat R, solver (Euler N / DDIM N + CFG / MaskGIT rounds), chunk length, state input (token / text / none).
- **Extras** (composable with any of the above):
  - DINOv2 tokens concatenated after the VLM tokens (QwenDual, M1).
  - VGGT + cross-attention fuser (ABot).
  - State-as-text prompt transform (QwenPI_v3, OFT, PI05).
  - Placeholder or vocab action-query tokens (OFT "🔍", Adapter, LangForce `<|action_i|>`).
  - FAST tokenizer.

**Do not decompose cleanly**:
- **PI0 / PI05**: the head *is* a second transformer stream. It shares every layer's attention (joint QKV) with the
  backbone, so it is tied to the PaliGemma depth, head count and head dim, plus prefix-KV-cache inference and adaRMS
  (PI05). Model it as a "joint-attention expert" head that requires a backbone exposing per-layer QKV hooks. Only the
  vendored PaliGemma qualifies.
- **LangForce**: the reader needs two backbone passes with different token orders, and the loss uses backbone LM
  logits (LLR/KL with stateful EMA buffers). It is a training-objective wrapper around (backbone, query reader, GR00T
  head), not a reader.
- **QwenAdapter**: queries are injected into the backbone's input embeddings and read from all layers. Head width must
  equal the VLM H, and it carries buggy-but-load-bearing details (argmin vision span, RoPE mismatch, score-scaling
  gates) that must be copied for parity.
- **InternVLA-M1**: reader (layers 20–35 + DINO → QFormer) and head (DDPM, CFG null-cond dropout) are
  separable, but CFG couples the head to the reader output (null condition), and inference lower-cases prompts.
- **MiniCPMRobotManip**: closed remote-code model; nothing to decompose. Treat it as an opaque backbone+head.
- **EgoVLA**: query-token reader like OFT, but the head also needs the full sequence, a proprio dict and a hand-split
  query layout. The decoder weights are not loaded from the released checkpoint, so "bit-exact reproduction of the
  released checkpoint" is undefined for its head.
- **ABot_M0**: decomposes (backbone × last reader × VGGT fuser × AML head), but it does not construct as shipped.
  There is no reference run to match.
- **QwenFast**: decomposes trivially (backbone with `-Action` vocab × logits reader × FAST head), but its inference
  is HF `generate` driven by the checkpoint's `generation_config.json`.

---

## 6. Per-part detailed notes


### Part: Part A — GR00T-head family (QwenGR00T, QwenDual, Gemma4GR00T, MiniCPMGR00T, CosmosGR00T, LangForce) + GR00T head + DiT + DINO + Qwen2.5/Qwen3/CosmosReason2 wrappers

Citations are relative to `starVLA/model/` (repo commit fcb00759) unless prefixed.

#### 0. Shared plumbing these frameworks rely on

- Config merge: `merge_framework_config(DefaultCfgDataclass, cfg)` (framework/share_tools.py:186-258) — dataclass defaults ← YAML `framework:` (YAML wins, extra keys kept). **Consequence for legacy checkpoints**: any key missing in an old `config.yaml` silently takes the *current* dataclass default (e.g. `interleave_self_attention: True`), not the old code default.
- `apply_config_compat` (share_tools.py:418-524), run by `read_mode_config` on checkpoint load: `action_horizon ↔ future_action_window_size+1`; `diffusion_model_cfg.output_dim ← action_model.hidden_size` if missing; `diffusion_model_cfg.cross_attention_dim ← qwenvl.vl_hidden_dim` if missing (frameworks overwrite it anyway); `action_hidden_dim ← hidden_size`; `past_action_window_size ← 0`; stamps `version_id=0.21`.
- `from_pretrained` (framework/base_framework.py:254-321): builds the framework from `run_dir/config.yaml` (so the *base VLM is loaded from `framework.qwenvl.base_vlm` path first*, then overwritten), `load_state_dict(strict=True)`; norm stats from `dataset_statistics.json`.
- `resize_images` (training/trainer_utils/trainer_tools.py:171-184): recursive `PIL.Image.resize(target_size)` with **Pillow default resample (BICUBIC)**, `target_size` = `datasets.vla_data.obs_image_size` interpreted as (W,H).
- `to_pil_preserve` (deployment/model_server/tools/image_tools.py:64+): ndarray→PIL, float in [0,1] scaled ×255+clip; no resize.
- Trainer: outer `torch.autocast("cuda", bfloat16)` around `model.forward` (training/train_starvla.py:420); accelerate/DeepSpeed `mixed_precision: bf16` (config/deepseeds/zero2.yaml:13) ⇒ module params bf16 during DS training. Frameworks nest `torch.autocast("cuda", dtype=torch.float32)` around the head, which up-casts autocast-eligible ops (linear/matmul/SDPA) to fp32; non-autocast ops (LayerNorm, elementwise, randn) run in the tensor's own dtype.
- Default example config: `starVLA/config/training/starvla_cotrain_libero.yaml:8-44` (QwenGR00T, Qwen2.5-VL-3B, DiT-B, 16 layers, interleave true, R=8, CoT_prompt `"Your task is {instruction}. To identify the key objects for your task. Locate their bounding boxes in [x1,y1,x2,y2] format."` (line ~66), `include_state: false`).

#### 1. VLM wrappers (dispatch: modules/vlm/__init__.py:1-45, by substring of `framework.qwenvl.base_vlm`)

Dispatch order: `"Qwen2.5-VL"` or `"nora"` → Qwen2.5 (l.5); `"Qwen3-VL"` → Qwen3 (l.9); `"Qwen3.5"` (l.13); gemma-4/gemma4 (l.17); molmo2 (l.21); minicpm-v (l.25); florence (l.29); `"cosmos-reason2"` (lower-cased, l.33); egovla/vila (l.39). Path-string based — renaming a local dir changes the backbone class.

### 1a. `_QWen_VL_Interface` — Qwen2.5-VL (modules/vlm/QWen2_5.py)
- HF class `Qwen2_5_VLForConditionalGeneration.from_pretrained(model_id, attn_implementation=…, torch_dtype="auto")` (l.90-94) ⇒ dtype from checkpoint config (bf16 for Qwen2.5-VL). Attn from `qwenvl.attn_implementation` (default `"sdpa"` l.82), falls back flash→sdpa if `has_flash_attn()` false (l.85-88; tools.py `has_flash_attn` also returns True if `torch_npu` importable).
- `AutoProcessor`, `tokenizer.padding_side="left"` (l.95-96). Sets `model.config.hidden_size = text_config.hidden_size` (l.104).
- forward: wraps `self.model(...)` in autocast bf16 (l.150-164); explicit kwargs (input_ids, attention_mask, pixel_values, image_grid_thw, labels, use_cache, output_hidden_states…).
- `build_qwenvl_inputs(images, instructions, solutions=None)` (l.186-302): per sample message `[{"role":"user","content":[{"type":"image","image":PIL}×n_views, {"type":"text","text":prompt}]}]` — **images first, then text**; prompt = `CoT_prompt.replace("{instruction}", instruction)` iff key `CoT_prompt` present in `datasets.vla_data` (l.253-257). Optional assistant turn with `solution` (l.262-264). `apply_chat_template(tokenize=False, add_generation_prompt=True)` (l.269) — Qwen2.5 template injects default system prompt `"You are a helpful assistant."` since none given. Vision via **`qwen_vl_utils.process_vision_info(messages)`** (l.272; does its own smart_resize, factor 28, min/max pixels defaults of the installed qwen_vl_utils), then `processor(text, images, videos, padding=True, return_tensors="pt")` (l.273-275). Labels when `solutions`: mask everything before first id in [151665, 153712] (FAST tokens) and pads (l.278-300). Returns BatchFeature `.to(model.device)`.
- generate(): autocast **fp16** (l.180).

### 1b. `_QWen3_VL_Interface` — Qwen3-VL (modules/vlm/QWen3.py)
- `Qwen3VLForConditionalGeneration.from_pretrained(model_id, attn_implementation, dtype=torch.bfloat16, ignore_mismatched_sizes=True)` (l.60-65).
- **`attn_implementation = "sdpa"` hard-coded (l.53), overriding the config** ⇒ every Qwen3-VL framework runs SDPA regardless of YAML `flash_attention_2` (dataclass defaults saying flash are dead).
- `AutoProcessor`, padding_side left (l.66-67); hidden_size alias (l.74); FAST range [151669, 153716] attached only if `"-Action"` in model_id (l.77-79).
- forward: `self.model(**kwargs)` under autocast bf16 (l.89-92).
- build_qwenvl_inputs (l.114-171): same message construction as 1a (images then text, CoT_prompt replace, optional assistant), but **one call `processor.apply_chat_template(messages, tokenize=True, padding=True, add_generation_prompt=True, return_dict=True, return_tensors="pt")`** (l.142-144) — the processor fetches/resizes PIL images itself (no qwen_vl_utils); Qwen3-VL template has no default system prompt. Label masking same as 1a (l.147-169).

### 1c. `_CosmosReason2_Interface` (modules/vlm/CosmosReason2.py:29-94)
- Textual copy of 1b with differences: `transformers.Qwen3VLForConditionalGeneration.from_pretrained(name, dtype=bf16, attn_implementation=<config, default sdpa>)` (l.35-40) — **honours attn impl**, no `ignore_mismatched_sizes`; `transformers.Qwen3VLProcessor.from_pretrained` (l.41); **does NOT set padding_side="left"** (tokenizer default) ⇒ padding side may differ from Qwen3 wrapper for B>1; no `solutions`/labels support (l.66-94); no `_ACTION_TOKEN_*`; `warnings.filterwarnings("ignore")` at import (l.16-18, global side-effect). `PIXELS_PER_TOKEN=32**2` defined but unused (l.25).
- Default base `nvidia/Cosmos-Reason2-2B`; hidden 2048.

#### 2. GR00T flow-matching head — `FlowmatchingActionHead` (modules/action_model/GR00T_ActionHeader.py)

Architecture (built l.196-303):
- `DiTConfig` presets (l.190-193): `DiT-B`: input_embedding_dim 768, head_dim 64, 12 heads; `DiT-L`: 1536, head_dim 48, 32 heads. No DiT-XL despite comment. `diffusion_model_cfg = {**preset, **yaml.diffusion_model_cfg}` (l.222) → `DiT(**cfg)`; preset key `input_embedding_dim` is swallowed by DiT `**kwargs`.
- `state_encoder = MLP(state_dim → hidden_size → 768)` iff `state_dim` truthy (l.257-265); MLP = Linear-ReLU-Linear (l.52-59).
- `action_encoder = ActionEncoder(action_dim, 768)` (l.267-270; class l.62-101): `layer1 Linear(a→w)`, sinusoidal(τ) (w dims, from flow_matching_head/action_encoder.py:24-54; `exp(-arange(w/2)*ln(1e4)/(w/2))`, cat[sin, cos]) cast to a_emb dtype, `layer2 Linear(2w→w)`, swish, `layer3 Linear(w→w)`. τ = **discretized integer timestep** (0..999) broadcast over T. Note: GR00T head's own ActionEncoder uses key names `layer1/2/3`; the W1/W2/W3 `ActionEncoder` in flow_matching_head/action_encoder.py:57-99 is not used here. `CategorySpecificLinear/MLP`, `MultiEmbodimentActionEncoder` (l.25-146) are dead code (no embodiment ids).
- `action_decoder = MLP(DiT.output_dim(1024) → hidden_size(1024) → action_dim)` (l.271-275).
- `future_tokens = nn.Embedding(num_target_vision_tokens=32, 768)`, init N(0,0.02) (l.282-283).
- `position_embedding = nn.Embedding(max_seq_len=1024, 768)` N(0,0.02) if `add_pos_embed` (l.290-292), added to action tokens only.
- No VL LayerNorm / VL self-attention (`use_vlln`, `vl_self_attention_cfg` in config class l.179-181 are unused) — differs from upstream GR00T N1.5.
- `Beta(noise_beta_alpha=1.5, noise_beta_beta=1.0)` built from Python floats ⇒ **CPU distribution / CPU RNG** (l.301).

Training forward (l.312-363), inputs `vl_embs [B',S,H]`, `actions [B',T,a]`, `state [B',1,s]|None`, `encoder_attention_mask [B',S] bool|None`:
1. `noise = torch.randn(actions.shape, device, dtype=actions.dtype)` (CUDA RNG, **in actions' dtype = bf16 in all frameworks below**) (l.322).
2. `t = (s - Beta.sample([B']).to(device,dtype).clamp(max=s)) / s`, s=0.999 (l.305-307, CPU RNG, cast to bf16 *before* clamp/affine). t=1 ↔ data.
3. `x_t = (1-t)·noise + t·actions`; target `velocity = actions - noise` (l.326-327).
4. `t_discretized = (t·1000).long()` (l.330) — used for both the action encoder and DiT timestep.
5. tokens `sa = cat[state_feat (1 tok, if state), future_tokens (32), action_feat+pos (T)]` (l.343-348).
6. `DiT(hidden_states=sa, encoder_hidden_states=vl_embs, encoder_attention_mask=mask, timestep=t_disc)` → `action_decoder` → last T positions (l.351-359).
7. **Loss = plain `((pred - velocity)**2).mean()` over all B'·T·a elements; no per-dim mask, no padding mask, no weighting** (l.362).

Inference `predict_action` (l.365-421): `actions = randn(B, action_horizon, action_dim, dtype=vl_embs.dtype)` (bf16 if VLM features bf16); Euler, `num_inference_timesteps` (default 4) steps, `t_cont = i/N`, `t_disc = int(t_cont·1000)` i.e. {0,250,500,750}; `actions += (1/N)·v` (after step 1 actions become fp32 via promotion). State encoded once. Returns chunk length `action_horizon`.

Config keys read (`framework.action_model.*`): `action_model_type, diffusion_model_cfg, action_horizon, action_dim, state_dim, num_inference_timesteps, hidden_size, num_target_vision_tokens, add_pos_embed, max_seq_len, noise_beta_alpha, noise_beta_beta, noise_s, num_timestep_buckets` — accessed as attributes (not `.get`), so they must exist after merge (QwenDual/LangForce dataclasses omit the noise/bucket/num_target keys; they must come from YAML, else OmegaConf raises on missing key).

### 2a. DiT (modules/action_model/flow_matching_head/cross_attention_dit.py:188-333)
- Constructor defaults: heads 8, head_dim 64, output_dim 26, num_layers 12, dropout 0.1, `attention_bias=True`, `activation_fn="gelu-approximate"`, `norm_type="ada_norm"`, `norm_elementwise_affine=False`, eps 1e-5, `max_num_positional_embeddings=512`, `final_dropout=True`, `positional_embeddings="sinusoidal"`, **`interleave_self_attention=False`** (legacy), `use_canonical_forward` deprecated alias overriding it (l.215-225). YAML/dataclass defaults pass `positional_embeddings: None`, `interleave_self_attention: True`, dropout 0.2, 16 layers, output_dim 1024.
- `inner_dim = heads·head_dim` (768 for DiT-B). TimestepEncoder: diffusers `Timesteps(256, flip_sin_to_cos=True, downscale_freq_shift=1)` → `TimestepEmbedding(256→inner)` (l.31-41); proj cast to param dtype.
- Blocks (l.239-263): if interleave, **odd idx = self-attention** (cross_attention_dim None, gets no encoder states and no mask), even idx = cross-attention to VLM features; else all blocks cross-attention. Interleave vs legacy changes `to_k/to_v` shapes on odd blocks (inner vs H), so a wrong flag fails strict load unless H==inner_dim.
- `BasicTransformerBlock` (l.70-185): `norm1 = AdaLayerNorm(dim)` (`linear(silu(temb))` → chunk → **`scale, shift` order**, `LayerNorm(no affine)·(1+scale)+shift`, l.44-67); diffusers `Attention(query_dim, heads, dim_head, dropout, bias=True, cross_attention_dim, upcast_attention, out_bias=True)`; **`attention_mask=encoder_attention_mask` is passed even to self-attn path** but blocks receive None there (l.299-306); `final_dropout` = an extra `nn.Dropout(dropout)` applied to attn output (l.143-146, 171-172); `norm3 = LayerNorm(dim, eps, affine=False)` + diffusers `FeedForward(dim, dropout, gelu-approximate, final_dropout=True)`. No residual gating; no norm2 / no separate cross-attn sublayer.
- Encoder can be a list (layer-wise) → block idx picks `encoder_hidden_states[idx]` (l.288-311); GR00T family passes a single tensor.
- Output (l.327-333): `shift, scale = proj_out_1(silu(temb)).chunk(2)` (**shift first here — opposite of AdaLayerNorm**), `norm_out(LN no affine, eps 1e-6)·(1+scale)+shift`, `proj_out_2 → output_dim`.
- Prints parameter count at init (l.269-272). `SelfAttentionTransformer` (l.336-402) unused by this family.
- Bool encoder mask goes through diffusers `Attention.prepare_attention_mask` → SDPA (AttnProcessor2_0); exact behaviour depends on the diffusers version (bool vs additive mask conversion).

#### 3. Frameworks

### 3.1 QwenGR00T (framework/VLM4A/QwenGR00T.py) — reference implementation
- Defaults dataclass (l.47-120): `qwenvl.base_vlm=./playground/Pretrained_models/Qwen3-VL-4B-Instruct`, `attn_implementation=flash_attention_2` (ignored by Qwen3 wrapper), `vl_hidden_dim=2048`; `action_model`: DiT-B, action_hidden_dim 1024, hidden_size 1024, add_pos_embed True, max_seq_len 1024, action_dim 7, state_dim 7, action_horizon 8, repeated_diffusion_steps 8, Beta(1.5,1.0), noise_s 0.999, buckets 1000, num_inference_timesteps 4, num_target_vision_tokens 32, `diffusion_model_cfg{cross_attention_dim 2048, dropout 0.2, final_dropout True, interleave_self_attention True, norm_type ada_norm, num_layers 16, output_dim 1024, positional_embeddings None}`. `action_hidden_dim` is unused by this head.
- Backbone: any wrapper from `get_vlm_model` (Qwen2.5/3/3.5, Gemma4, MiniCPM, …) (l.153); `diffusion_model_cfg.cross_attention_dim` overwritten with `qwen_vl_interface.model.config.hidden_size` (l.155-157) before building the head (l.159).
- Train forward (l.167-221): images `example["image"]` (list of PIL views) **not resized in forward** (dataloader is responsible); `build_qwenvl_inputs(images, instructions)` → VLM under autocast bf16 with `output_hidden_states=True` → **`hidden_states[-1]`** (= final-norm output, all tokens incl. system/vision/text/pad; [B,L,H]) (l.180-190). Head under autocast fp32: `actions` tensor created in `last_hidden.dtype` (**bf16**) (l.194-196), target = last `action_horizon` steps (l.197); **repeat ×R (`repeated_diffusion_steps`, `.get` default 4 in code, 8 in dataclass) via `.repeat(R,1,1)` (tiled: sample i at rows i, B+i, …)** for features, targets, state and the VLM attention mask (cast to bool) (l.199-214); state `[B,1,state_dim]` in bf16. Loss → `{"action_loss"}`.
- Predict (l.223-278): `to_pil_preserve`, resize to `datasets.vla_data.obs_image_size` if set (getattr default None) (l.245-247), same VLM pass, mask bool, state bf16, `action_model.predict_action(last_hidden, state, encoder_attention_mask=mask)` under autocast fp32 → `normalized_actions` numpy.
- Prompt: whatever the wrapper builds + `CoT_prompt`. No action tokens/queries inserted; the head's 32 learned `future_tokens` act as queries inside the DiT.

### 3.2 Gemma4GR00T (framework/VLM4A/Gemma4GR00T.py:18-36) and 3.3 MiniCPMGR00T (framework/VLM4A/MiniCPMGR00T.py:18-33)
- Pure subclasses of `Qwen_GR00T`; only re-register name and add an assert on backbone hidden size: Gemma4 ∈ {1536, 2048, 2560} (l.32-36), MiniCPM == 1024 (l.29-33). Dataclass defaults are still **QwenGR00T's** (`merge_framework_config(QwenGR00TDefaultConfig)` incl. `name="QwenGR00T"` default, overwritten by YAML name). The backbone swap is entirely `framework.qwenvl.base_vlm` string dispatch. `__main__` smoke configs show `drop_audio_tower: True` for Gemma4 (Gemma4GR00T.py:63) and attn eager/sdpa defaults — wrapper details belong to the Gemma4/MiniCPM wrapper inventory (other part).
- ⇒ For our axes: these are *not* frameworks, just (backbone=Gemma4|MiniCPM-V) × (features=last) × (head=GR00T-DiT).

### 3.4 CosmosGR00T (framework/VLM4A/CosmosGR00T.py)
- `diff` vs QwenGR00T: **code-identical** forward/predict/__init__ (only comments, whitespace, `__main__` removed). Real differences = dataclass defaults only: `base_vlm=./playground/Pretrained_models/nvidia/Cosmos-Reason2-2B`, `attn_implementation=sdpa` (l.53-55); also carries legacy `future_action_window_size: 7`, `past_action_window_size: 0` (l.69-71). Backbone resolved by `"cosmos-reason2"` substring → `_CosmosReason2_Interface` (honours attn impl, tokenizer padding side NOT forced left — the only numerically relevant difference vs QwenGR00T+Qwen3 wrapper, matters only for B>1 with padding: positions/mask handling and which tokens the DiT attends via mask).
- ⇒ duplicate of QwenGR00T; backbone=CosmosReason2.

### 3.5 QwenDual (framework/VLM4A/QwenDual.py)
`diff` vs QwenGR00T — real differences:
1. **DINOv2 extra encoder**: `dino_encoder = get_dino_model(framework.dino.dino_backbone, default dinov2_vits14)` (l.137-139) and `dino_pro = nn.Linear(dino.num_channels → VLM hidden)` (l.140-142).
2. Feature layer configurable: `hidden_states[framework.action_model.connect_layer_index]` (default -1; l.84, 258-259). Index ≠ -1 is a pre-final-norm residual stream.
3. **No VLM attention mask is passed to the DiT** (neither train l.197-199 nor predict l.225) ⇒ left-pad tokens are attended in cross-attention (behavioural difference, not a copy artefact to "fix" if bit-parity is the goal).
4. `align_model_input` (l.232-245) is used for **both training and inference**: `to_pil_preserve`, optional `example["wrist_views"]`, resize with `getattr(obs_image_size, default [224,224])` ⇒ training images are re-resized in forward (BICUBIC) — QwenGR00T does not resize in training.
5. `get_action_condition` (l.247-278), all under autocast bf16: VLM pass; DINO input = `wrist_views` if present else main `image` views (l.264-265); `prepare_dino_input` (dino.py:92-120) = torchvision `Resize((224,224))` (bilinear, antialias on PIL) → ToTensor → ImageNet Normalize, per-view in a `ThreadPoolExecutor` (order preserved by `map`), stacked [B·V,3,224,224]; `forward_features(x)["x_norm_patchtokens"]` (dino.py:88) → [B·V, 256, 384] for ViT-S/14@224 → reshape [B, V·256, 384] → `dino_pro` → concat **after** VLM tokens along seq: `cond = cat[VLM hidden (L), DINO (V·256)]` (l.261-271). DINO is trainable (no no_grad, dino.py:77).
6. Defaults: no `noise_*`, `num_timestep_buckets`, `num_target_vision_tokens` keys in its dataclass (l.71-98) — must come from YAML; has `future/past_action_window_size`; R default 8.
- DINO loading (dino.py:40-67): `torch.hub.load("facebookresearch/dinov2", name)` (needs GitHub) with fallback to `$TORCH_HOME/hub/facebookresearch_dinov2_main` + `{name}_pretrain.pth`. num_channels: s14 384, b14 768, l14 1024, g14 1408. `dino_transforms.py` (train/eval transforms) is unused.
- Docstrings say "L1 loss / no diffusion" (l.155-172, 209-211) — stale copy text; actual loss is the GR00T flow-matching MSE.

### 3.6 LangForce (framework/VLM4A/LangForce.py) — genuinely different framework
- Defaults (l.61-135): Qwen3-VL-4B, `num_latent_action_query=64`, `action_query_init_mode="mean+noise"`, `action_query_noise_std=None` (→ text_config.initializer_range or 0.02, l.240-245), `action_query_init_seed=42`, `action_query_as_special_tokens=False`; action_model as QwenGR00T but **R default 4** (l.102) and no noise/bucket/num_target keys; loss weights `kl_weight=0.1, prior_loss_weight=0.3`; `assert_lang_span_match=True, detach_prior_cond=True, use_hard_token_llr=False, hard_token_k=16, use_kl_gate=False, kl_gate_momentum=0.99, kl_gate_temp=0.5, kl_gate_tau_scale=0.7, kl_gate_min=0.0, kl_gate_max=1.0`; read via `.get` (l.191-212).
- **Requires `datasets.vla_data.CoT_prompt == "{instruction}"` exactly** (raises otherwise, l.227-238).
- Vocabulary extension (l.306-366): tokens `<|action_0|>…<|action_63|>`; missing ones added with `tokenizer.add_tokens(special_tokens=False)` (or `add_special_tokens` if flag); `resize_token_embeddings(len(tokenizer))` if model rows < tokenizer size (l.339-340) — note Qwen3-VL embedding rows (151936) already exceed tokenizer length (~151669), so new ids land in existing padding rows and **no resize happens**; `init_start=min(model_vocab, old_tokenizer_size)`; rows `[init_start, len(tokenizer))` re-initialised (l.247-304): `mean(old rows).float() + randn(generator(device).manual_seed(42))·std` cast to emb dtype; also copied to untied lm_head rows (l.292-299). Init happens on the device where weights live at construction (CPU) — generator device affects values. Asserts the 64-token block encodes to contiguous ids (l.355-361).
- Two VLM passes per training step (l.762-806), both autocast bf16, `use_cache=False`:
  - Prior: text = `action_query_block + lang` (A+L) (l.756); Posterior: `lang + action_query_block` (L+A) (l.757). Images first in both (wrapper). Note no space separators.
  - Features = **last-layer hidden states at the 64 action-query positions** `[B,64,H]` found by first occurrence of `<|action_0|>` with check that `<|action_63|>` is at start+63 (l.418-457).
  - LM logits kept; posterior logits detached (l.806).
- KL/LLR (l.510-745): language span prior = `[action_end, first <|im_end|> after)`; posterior = `[last <|vision_end|>+1, action_start)`; strict token equality assertion in training; per-token NLL with shift (`logits[j-1]` scores token j, fp32 CE, ignore pad/image/video/vision_start/vision_end/im_start/im_end ids) (l.462-502); `llr = mean(nll_post) - mean(nll_prior)` (or top-k hardest by post NLL); optional EMA gate `sigmoid((ema·tau_scale - post_nll_mean)/temp)` updating buffers `post_nll_ema`, `post_nll_ema_inited` (registered buffers → in state_dict, l.224-225); return `mean(g·llr)`; empty-instruction samples skipped.
- Head (l.818-850): GR00T head called **twice** — `prior_loss = head(prior_cond, ...)` then `main_loss = head(post_cond, ...)` (each draws its own noise (CUDA) and Beta t (CPU) — order matters); prior cond `.detach()` if `detach_prior_cond`; conds repeated ×R and `.float()` (fp32 inputs, unlike QwenGR00T's bf16) but actions/state still bf16 (l.820-835); **no encoder mask** (64 query tokens only).
- Total: `(1-0.3)·main + 0.3·prior - 0.1·kl` as `action_loss`; logs `main_loss, prior_loss, kl_loss` (l.853-863). `kl_loss` is subtracted (maximise LLR).
- Predict (l.868-921): posterior branch only (`lang + queries`), resize to obs_image_size if set, features = 64 query hiddens (bf16), state bf16, `predict_action(action_hidden, state)` (no mask).
- Boundary ids resolved from tokenizer with fallbacks to Qwen3 constants 151652/151653/151655/151656/151644/151645 (l.39-46, 388-395).

#### 4. Copy-paste vs real (diff results)
- QwenGR00T ≡ CosmosGR00T (code); ≡ Gemma4GR00T, MiniCPMGR00T (subclass + assert). Differences live only in the VLM wrapper chosen by `base_vlm`.
- QwenDual = QwenGR00T + {DINO tokens concatenated after VLM tokens, `connect_layer_index`, no encoder mask, resize-in-forward with [224,224] default, wrist-view routing to DINO}.
- LangForce = QwenGR00T head + {64 vocabulary action-query tokens, two-branch forward, query-position features, LM-logit LLR regulariser, convex prior/post loss, fp32-cast conds, no mask}.
- Stale/duplicate: `share_tools.read_model_config` (json) vs `read_mode_config` (yaml) duplicates; `CategorySpecific*`, `MultiEmbodimentActionEncoder`, `SelfAttentionTransformer`, flow_matching_head `ActionEncoder(W1..W3)` unused by GR00T head; `action_hidden_dim`, `vl_hidden_dim`, `reduce_in_full_precision` unused here; QwenDual docstrings describe L1 regression (wrong).

#### 5. Switches / legacy
- `diffusion_model_cfg.interleave_self_attention` (dataclass default True vs DiT signature default False) and deprecated alias `use_canonical_forward` (cross_attention_dit.py:211-225; tests/test_config_overrides.py exercise overriding it). No `USE_CANONICAL_FORWARD` env var exists in this commit; the only env vars in model/ are `CHECKPOINT_BASEDIR` (ABot_M0), `DEBUG_MODE` (QwenPI_v3), `TORCH_HOME` (dino), `DEBUGPY_ENABLE` (`__main__` blocks).
- Old checkpoints whose config.yaml lacks `interleave_self_attention`/`positional_embeddings` get current dataclass defaults (True/None) via merge; base_framework.py:105-116 itself warns that latest code may not reproduce older releases.
- `future_action_window_size`/`past_action_window_size` legacy keys normalised by apply_config_compat.

#### 6. Bit-parity hazards (must copy)
1. **bf16 quantisation of targets, noise, t and state**: `actions`/`state` tensors created in `last_hidden.dtype` (bf16) (QwenGR00T.py:194-196, 213; LangForce.py:820-835); head draws `noise` in that dtype and casts Beta sample to it before clamp/affine (GR00T_ActionHeader.py:305-307, 322-323); `t_disc = (t_bf16·1000).long()`. Inference initial noise is bf16 (l.375-379) then promoted to fp32.
2. RNG streams/order per head call: CUDA `randn` (noise) **then** CPU Beta sample (t); then CUDA dropout masks in DiT (dropout 0.2 in attn, attn final_dropout, FF ×2) and in VLM (if any). LangForce: two head calls, prior first. Inference: one CUDA randn of shape (B, H, a).
3. Repeat layout `.repeat(R,1,1)` (tiled, not interleaved) → which noise row pairs with which sample.
4. Loss is a single mean over B·R·T·a — no masking of padded action dims/steps.
5. Mixed precision: trainer autocast bf16 ⊃ framework autocast fp32 for head; DS bf16 params. VLM always run under autocast bf16; `torch_dtype="auto"` (Qwen2.5) vs `bfloat16` (Qwen3/Cosmos).
6. Attention impl: Qwen3 wrapper forces SDPA; Qwen2.5 & Cosmos follow config (flash vs sdpa changes bits). Left padding (Qwen2.5/Qwen3) vs tokenizer default (Cosmos) changes position ids/mask for B>1.
7. Image path: Qwen2.5 → `qwen_vl_utils.process_vision_info` resize + processor; Qwen3/Cosmos → processor-internal fetch/resize; QwenDual additionally PIL-bicubic resize to 224 in forward and torchvision bilinear for DINO; inference resize to `obs_image_size` (PIL bicubic) for all.
8. Feature tensor = all tokens incl. system prompt (Qwen2.5 default system text), vision pads, CoT template text, pad tokens (masked only in QwenGR00T/Cosmos/Gemma4/MiniCPM; unmasked in QwenDual).
9. DiT ordering quirks: AdaLayerNorm chunk `(scale, shift)` vs output head `(shift, scale)`; timestep embedding uses discretized ints with `flip_sin_to_cos=True, downscale_freq_shift=1`; sinusoidal action-τ encoding uses `[sin, cos]` order and `ln(1e4)/half_dim`.
10. LangForce new-token init uses a seeded `torch.Generator(device=weights' device)`; mean in fp32; values depend on construction device and on whether rows already existed (embedding rows > tokenizer length ⇒ no resize). EMA gate buffers are stateful across steps.
11. Init-time RNG consumption order (for training-from-scratch parity): head modules built after the VLM is loaded; `future_tokens`/`position_embedding` normal_(0.02) after their default init; QwenDual builds DINO + `dino_pro` after the head.


### Part: Group B: QwenPI, QwenPI_v3, Gemma4PI, MiniCPMPI, MiniCPMRobotManip, QwenDiscreteDiffusion

Paths are relative to `starVLA/model/` (repo commit fcb00759). FW = `framework/VLM4A/`, AM = `modules/action_model/`, DIT = `AM/flow_matching_head/cross_attention_dit.py`.

#### 0. Shared plumbing these frameworks use
- Config: `merge_framework_config(DefaultCls, cfg)` (framework/share_tools.py:186-258) merges the dataclass defaults under the YAML `framework:` node, and the YAML wins. `apply_config_compat` (share_tools.py:418-524) runs in the training entry points (training/train_starvla.py:516, train_starvla_cotrain.py:502) and in `from_pretrained` (share_tools.py:387). It fills `future_action_window_size = action_horizon-1` (or the reverse), `diffusion_model_cfg.output_dim <- action_model.hidden_size`, `cross_attention_dim <- qwenvl.vl_hidden_dim` (only if missing), `action_hidden_dim`, and `past_action_window_size=0`.
- `populate_layerwise_dit_cfg(cfg, dit_hidden_dim, num_dit_layers)` (share_tools.py:261-295) overwrites `num_layers`, `input_embedding_dim`, `cross_attention_dim` (all equal to dit_hidden), `num_attention_heads = dit_hidden // attention_head_dim`, and sets `attention_head_dim` (default 64). Callers are QwenPI (FW/QwenPI.py:153), QwenPI_v3 (FW/QwenPI_v3.py:216) and QwenDiscreteDiffusion (FW/QwenDiscreteDiffusion.py:149). The DD head then overwrites the same fields again from a module-global dict (see §6).
- Backbone dispatch: `get_vlm_model` (modules/vlm/__init__.py:1-45) matches substrings of `framework.qwenvl.base_vlm`: "Qwen2.5-VL"/"nora", "Qwen3-VL", "Qwen3.5", "gemma-4"/"gemma4", "molmo2", "minicpm-v"/"minicpmv", "florence", "cosmos-reason2", "egovla"/"vila". Order matters: "Qwen3-VL" is tested before "Qwen3.5". So QwenPI, QwenPI_v3 and QwenDiscreteDiffusion take any backbone in that list. Gemma4PI and MiniCPMPI are only a name plus a hidden-size assertion.
- Inference image path: `to_pil_preserve` (deployment/model_server/tools/image_tools.py:64) converts arrays to PIL without resizing. Then `resize_images(..., datasets.vla_data.obs_image_size)` (training/trainer_utils/trainer_tools.py:171-184) calls PIL `Image.resize(target_size)` with the default resample (BICUBIC in Pillow>=7). `forward` (training) does NOT resize; it relies on the dataloader's image size.

#### 1. QwenPI (registered as "QwenPI" and alias "QwenFM"), FW/QwenPI.py
- Backbone: `get_vlm_model` (L137). The default `base_vlm` is Qwen3-VL-4B-Instruct with `attn_implementation=flash_attention_2` (L55-66). `vl_hidden_dim` and `num_vl_layers` are overwritten from the HF config: `text_config.num_hidden_layers` (Qwen3-VL) or the top-level value (Qwen2.5-VL), and `config.hidden_size` (L144-149). Wrappers patch `config.hidden_size` to the text hidden size.
- Prompt: built entirely by `qwen_vl_interface.build_qwenvl_inputs(images, instructions)` (L171). The framework adds no prompt text, action tokens or queries.
- Features (L167-184): the VLM forward runs under `torch.autocast(cuda, bf16)` with `output_hidden_states=True`, and the code takes `hidden_states[-N:]` with N = number of DiT blocks = `num_hidden_layers`. Because the HF tuple has L+1 entries, this is every decoder layer output and drops the embedding output. Each tensor is (B, S, H) bf16. Note that the last entry is the final hidden state after the final norm in HF Qwen. The attention mask is `qwen_inputs.attention_mask`, the padding mask over the full prompt (left padding), cast to bool.
- Training (L186-245):
  - Actions are built with `torch.tensor(np.array(actions), dtype=base_hidden.dtype)`, i.e. **bf16-quantized targets** (L214-216), then sliced to `[:, -action_horizon:]` (L217).
  - **`repeated_diffusion_steps` is hard-coded to 2** (L224). The YAML value is read and then overwritten (L219-224). For example, calvin's yaml sets 8 (examples/simBenchmarks/calvin/train_files/starvla_train_calvin.yaml:26) and that value is ignored.
  - The batch is repeated with `.repeat(r,1,1)` (tiling, so the copies are [b0..bB, b0..bB]). Features, mask and state are repeated the same way.
  - State, when the sample has it, is passed as (B,1,state_dim) to the head's `state_encoder`.
  - The head call is wrapped in `torch.autocast(cuda, dtype=float32)`. CUDA autocast does not support fp32, so this most likely just warns and disables autocast. The effective dtypes of the head then depend on the trainer (DeepSpeed bf16 or fp32 master weights). **Verify the head param dtype in their training run.**
- Inference (L247-295): resize, encode, then `action_model.predict_action(vl_embs_list, state, encoder_attention_mask)`.
- `predict_action_realtime` (L297-362) is RTC and forwards to the head. Its encoder attention mask is discarded (`_`) (L339).
- Defaults (`QwenPIDefaultConfig`, L42-104):
  - `action_model_type=LayerwiseFM`, `action_dim=7`, `state_dim=7`, `action_horizon=16`, `repeated_diffusion_steps=2` (ignored), `num_inference_timesteps=4`.
  - `add_pos_embed=True`, `max_seq_len=1024`, `num_target_vision_tokens=32`, `noise_beta_alpha=1.5`, `noise_beta_beta=1.0`, `noise_s=0.999`, `num_timestep_buckets=1000`.
  - `diffusion_model_cfg={dropout:0.2, final_dropout:True, interleave_self_attention:True, norm_type:ada_norm, positional_embeddings:None, attention_head_dim:64}`.

#### 2. LayerwiseFlowmatchingActionHead, AM/LayerwiseFM_ActionHeader.py (used by QwenPI, QwenPI_v3, Gemma4PI, MiniCPMPI)
- Construction (L217-279):
  - DiTConfig fallback (L189-194, L231-233) applies only to keys that are unset.
  - `action_dit_hidden_dim` is dropped from the kwargs (L239-240).
  - `DiT(**diffusion_model_cfg)` (L243). All extra cfg keys pass into DiT as `**kwargs` and are recorded by diffusers `register_to_config`.
  - `state_encoder = MLP(state_dim -> 1024 -> D)` with ReLU, created whenever `state_dim` is truthy (L252-259). **QwenPI_v3 still builds it even though it never feeds state** (unused params that sit in the state_dict).
  - `action_encoder = ActionEncoder(action_dim, D)` (L61-100): `W1: a->D`; a sinusoidal tau encoding (action_encoder.py:24-54; the *sin* half comes first, then cos, base 10000, half_dim=D/2); `cat[a_emb, tau_emb]`, then `W2: 2D->D`, swish, `W3: D->D`.
  - `action_decoder = MLP(D -> 1024 -> action_dim)` (L265-269).
  - `future_tokens = Embedding(num_target_vision_tokens=32, D)`, init N(0, 0.02) (L270-271).
  - `position_embedding = Embedding(max_seq_len, D)`, N(0, 0.02), added to the action tokens only (L273-275, L319-322).
- Unused output layers: `DiT.proj_out_1/proj_out_2/norm_out` are built (DIT L266-268) but bypassed with `return_pre_output=True` (L338). `proj_out_2` has shape (output_dim, D). `output_dim` comes from cfg (compat fills it from `action_model.hidden_size`, else the DiT default of 26), so the state_dict shape depends on the config.
- Sequence: `[state_token (1, only if state given), future_tokens (32), action_tokens (H)]` (L325-330). The action decoder reads the last H positions (L342-343).
- Flow matching (L300-347):
  - `noise = randn(actions.shape)` on the actions' device (CUDA), drawn **before** t.
  - `t = (noise_s - Beta(1.5,1).sample([B])) / noise_s`. The `Beta` object is built from Python floats, so **sampling happens on the CPU global RNG** and is then `.to(device, dtype=actions.dtype)` (bf16!) (L277, L281-283). Beta(1.5,1) has its mass near 1, so t tends to be near 0, which is noise.
  - Convention: `x_t = (1-t)*noise + t*actions`, target velocity `= actions - noise` (t=1 is data).
  - Timestep: `t_disc = (t*1000).long()`, fed both to the ActionEncoder sinusoid and to the DiT `TimestepEncoder` (diffusers `Timesteps(256, flip_sin_to_cos=True, downscale_freq_shift=1)` followed by `TimestepEmbedding(256->D)`, DIT L31-41).
  - Loss: plain `mean((pred - v)^2)` over all (B·r, H, action_dim). There is no mask and no per-dimension weighting (L346).
- Inference (L349-408):
  - `actions = randn(B,H,a, dtype=vl_embs dtype)` (bf16 when the features are bf16).
  - `num_inference_timesteps` Euler steps, dt=1/N, with t_k = k/N. The bucket is `int(k/N*1000)`, i.e. 0, 250, 500, 750 for N=4.
  - The state features are computed once.
- RTC (`predict_action_realtime`, L410-631): ΠGDM mode (VJP under `enable_grad`, guidance weight capped at 10, "exp" prefix schedule) or `simulated_delay` mode (per-position timesteps, prefix bucket 999).
- DiT (DIT L188-333), as used here:
  - `inner_dim = heads*64`.
  - Each block (L70-185): AdaLayerNorm (SiLU→Linear(D,2D); the chunk order is **scale, shift**; LayerNorm with no affine, eps 1e-5) → diffusers `Attention(query_dim=D, heads, dim_head=64, dropout=0.2, bias=True, cross_attention_dim=..., out_bias=True)` → `final_dropout` (Dropout 0.2) → residual → `norm3` LayerNorm (affine set by `norm_elementwise_affine=False`) → `FeedForward(gelu-approximate, dropout 0.2, final_dropout=True)` → residual.
  - The **self/cross attention mask passed is `encoder_attention_mask`**, given as `attention_mask` to diffusers Attention (L166-170); the bool (B,S) mask goes through diffusers' `prepare_attention_mask` (diffusers-version-dependent).
  - `positional_embeddings=None` here, so blocks have no sinusoidal pos-embed.
  - **Two forward modes** (DIT L211-225, L298-318):
    - `interleave_self_attention=True` ("canonical", PR #373 c521dec): odd-index blocks are built with `cross_attention_dim=None` and run as pure self-attention over `[state, future, action]` with no encoder and no mask. Even blocks cross-attend to `encoder_hidden_states[idx]`. **The layer-wise list is indexed by block idx, so the VLM layers at odd indices are passed but never read.**
    - `False` ("legacy all-cross"): every block i cross-attends to VLM layer i.
    - `use_canonical_forward` is a deprecated alias; when not None it overrides `interleave_self_attention` (DIT L223-224).
  - **History (c521dec):** before PR #373 the head bypassed `DiT.forward` with a hand-written loop that fed `vl_embs_list[layer_idx]` to *every* block. The odd blocks had been built as self-attention modules (to_k/to_v input = inner_dim), but they received the encoder states, which became cross-attention. With cross_attention_dim == inner_dim the shapes are identical, so **checkpoints load silently under either mode**. Pre-#373 inference also had no `encoder_attention_mask` in the RTC paths (diff in `git show c521dec`).
  - **Consequence of the legacy mode:** state and future tokens never self-attend; only per-token cross-attention to the VLM plus the FFN act. PR text: "the state token could never influence action predictions".
  - Released `StarVLA/Qwen3-VL-PI-LIBERO-4in1` (QwenPI) must be run with `USE_CANONICAL_FORWARD=false`. That is a launcher env var, examples/simBenchmarks/LIBERO/eval_files/run_policy_server.sh:24-32, which sets `--config_override framework.action_model.diffusion_model_cfg.use_canonical_forward=false`, applied through `merge_config_overrides` (base_framework.py:27-57). README: examples/simBenchmarks/LIBERO/README.md ~L79-93, which also says 4 inference steps.
  - QwenPI's own default is `interleave_self_attention=True` (canonical). QwenPI_v3's default was flipped to False (legacy) in 7276c5e (#434).
- Training-time RNG consumption per step:
  1. VLM (no dropout normally)
  2. `randn` noise (CUDA)
  3. Beta sample (CPU)
  4. DiT dropout masks (CUDA: attention dropout and two dropouts per block, in block order)

#### 3. QwenPI_v3, FW/QwenPI_v3.py (registered "QwenPI_v3")
- `diff` against QwenPI. Everything not listed below is copy-paste; the docstrings and comments differ. **Real differences:**
  1. **Per-layer projector** `project_layers` (L227-239): one `Sequential(LayerNorm(H), Linear(H, d_dit))` per DiT block, or `Identity` if H == d_dit. It is applied inside the bf16 autocast after hidden-state selection (L271-272), so the projected features are bf16. Module names: `project_layers.{i}.0` (LN) and `.1` (Linear). The DiT is built at `d_dit = diffusion_model_cfg.action_dit_hidden_dim` (default **1024**; None means H) (L208-220), with heads = d_dit/64.
  2. **State goes into the text** (L297-301, L372-376): `add_discretized_state_to_instruction` (local copy at L403-423; an identical copy lives at share_tools.py:534-559). The instruction becomes `f"{instr} [STATE] {' '.join(np.digitize(state[0], linspace(-1,1,257)[:-1]) - 1)} [ACTION]"`, using state row 0. Values below -1 give bin "-1" and values ≥1 give 255. After that `state=None`, so the `state_encoder` is unused. "[STATE]"/"[ACTION]" are plain text, not special tokens.
  3. **`repeated_diffusion_steps` is read from `config.trainer.repeated_diffusion_steps`, default 16** (L315-317), not from `action_model`. The `action_model.repeated_diffusion_steps` default of 2 (L110) is dead.
  4. Default `interleave_self_attention=False` (legacy all-cross) (L130).
  5. No `predict_action_realtime`. `predict_action` lacks the `if type(examples) is not list` guard.
- Released checkpoint: `StarVLA/Qwen3VL-PI_v3-Bridge-RT_1` (L10-12). The docstring parameter table (L33-42) for Qwen3-VL-4B with d_dit=1024 gives action_model 538.7M and project_layers 94.6M = 36·(2·2560 + 2560·1024 + 1024). So H=2560 and 36 layers.
- Example yamls set `interleave_self_attention: true` with `action_dit_hidden_dim: 1024` and `trainer.repeated_diffusion_steps: 2` (examples/simBenchmarks/RoboDojo/train_files/starvla_robodojo_v21_qwenpi_v3_h50_q99.yaml:20-34,91). For any released checkpoint, the stored config.yaml decides the mode.

#### 4. Gemma4PI, FW/Gemma4PI.py (registered "Gemma4PI")
- `class Gemma4_PI(Qwen_PI)`, a pure subclass with no logic changes (L22-44). It adds `assert hidden_size in (1536, 2048, 2560)` (L40-44), but the wrapper already asserts `== 1536` (modules/vlm/Gemma4.py:137-140).
- The DiT gets 35 blocks (Gemma4-E2B `text_config.num_hidden_layers=35`) at D=1536, 24 heads.
- The smoke-test config in `__main__` (L63-104), for example `num_layers:16`, is overwritten by `populate_layerwise_dit_cfg`, and QwenPI hard-codes r=2.
- **Wrapper `_Gemma4_VL_Interface`** (modules/vlm/Gemma4.py):
  - Loading: `Gemma4ForConditionalGeneration.from_pretrained(id, attn_implementation=qwenvl.attn_implementation (default flash_attention_2), dtype=bf16)` (L83-87), needs transformers≥5.5. `AutoProcessor` with tokenizer `padding_side="left"` (L88-91).
  - Optional `qwenvl.drop_audio_tower` deletes the first attribute found among `audio_tower`/`audio_model`/`audio_encoder` (L94-98). This changes the state_dict keys.
  - Optional `qwenvl.enable_gradient_checkpointing` (L81, L104-120). The comment says `trainer.enable_gradient_checkpointing` is dead config.
  - `model.config.hidden_size := text_config.hidden_size` (L130).
  - forward: `logits_to_keep=1` by default; the call runs under bf16 autocast (L144-156).
  - Prompt (L164-213): one user turn of `[image]*n_views` followed by text. The text is `datasets.vla_data.CoT_prompt.replace("{instruction}", instr)` if set, else the raw instruction. `apply_chat_template(tokenize=True, padding=True, add_generation_prompt=(solutions is None), return_dict=True, return_tensors="pt")`. There is no image-size pinning, despite the docstring.

#### 5. MiniCPMPI, FW/MiniCPMPI.py (registered "MiniCPMPI")
- `class MiniCPM_PI(Qwen_PI)` plus `assert hidden_size == 1024` (L19-35). The DiT has 24 blocks at D=1024 (16 heads).
- **Wrapper `_MiniCPM_VL_Interface`** (modules/vlm/MiniCPM_V.py):
  - Loading: `AutoModelForImageTextToText.from_pretrained(id, attn_implementation (default sdpa; flash_attention_2 falls back to sdpa if flash_attn is missing), dtype=bf16)` (L45-61), needs transformers≥5.7. Default id `openbmb/MiniCPM-V-4.6`: SigLIP2-400M plus Qwen3.5-0.8B text, 1024 hidden, 24 layers.
  - Left padding (L62-64). Optional grad checkpointing (L66-75). `config.hidden_size := text_config.hidden_size` (L87).
  - forward: `logits_to_keep=1`, with a retry without it on `TypeError` (L98-106).
  - Prompt (L113-155): the same structure as Gemma4. The CoT check is `"CoT_prompt" in vla_data`, so an empty string or None value breaks or empties the prompt (the same quirk exists in Qwen3.5).

#### 6. QwenDiscreteDiffusion, FW/QwenDiscreteDiffusion.py (registered "QwenDiscreteDiffusion")
- Framework:
  - Same encoder path as QwenPI (copy-paste, L141-172), but **it does not return or pass an attention mask**: the DiT cross-attends to padded positions (L160-172, L212-216).
  - The default backbone is Qwen2.5-VL-3B (L63).
  - r = `action_model.repeated_diffusion_steps` (default 2) is honored here (L203).
  - Actions are cast to the bf16 dtype of `base_hidden` (L200).
- Defaults (L48-118):
  - `representation=bin`, `num_bins=256`, `action_low/high=±1`, `num_inference_steps=8`, `train_mask_schedule=cosine`, `decode_schedule=cosine`, `no_mask_token_prob=0`, `l1_loss_weight=0.1`, `use_simple_max=False`.
  - `diffusion_model_cfg` has `positional_embeddings="sinusoidal"` (unlike PI's None) and `interleave_self_attention=True`.
- Head `LayerwiseDiscreteDiffusionActionHead` (AM/LayerwiseDiscreteDiffusion_ActionHeader.py):
  - **It mutates the module-global `DiTConfig` dict** (L20-25, L59-62) from `qwenvl.num_vl_layers/vl_hidden_dim`, then calls `diffusion_model_cfg.update(DiTConfig)` (L85), so it ignores whatever populate_layerwise_dit_cfg wrote (the values are the same). Order and global-state sensitive: two instances in one process share the dict.
  - `cross_attention_dim = H`; `output_dim = logits_dim` (256 for bin, 8 for bit) (L86-87).
  - Uses the **full DiT output path**: `norm_out` + `proj_out_1` (timestep-conditioned shift/scale), then `proj_out_2` producing logits (no `return_pre_output`) (L149-153). The timestep is **always 0** (L152), so temb is a constant learned vector.
  - Every block applies diffusers `SinusoidalPositionalEmbedding(D, max_seq_length=512)` to its normed input (DIT L110-111, L163-164), and a learned `position_embedding` is also added to the action tokens (L104-106, L137-141).
  - The block mode is canonical interleave (DiT.forward).
  - Chunk length comes from `future_action_window_size + 1` (L64), i.e. it depends on apply_config_compat.
  - Tokens: one token per (t, d) scalar, so `seq_len = H*a = 112`. `token_embedding = Embedding(num_bins+1, D)`, where the mask id is num_bins (L93). `state_encoder = MLP(state_dim -> D -> D)` (L96-97); the hidden width is D, unlike the FM head's 1024. Plus 32 future tokens.
  - Sequence: `[state(1)?, future(32), 112 action tokens]` (L143-157).
  - Binning (AM/discrete_diffusion/action_binning.py):
    - Encode: `floor((clamp(x, low+1e-6, high-1e-6) - low)/(high-low) * 256)`, clamped to [0, 255] (L17-22).
    - Decode: bin centers `(i+0.5)·(2/256) - 1` from the registered buffer `bin_centers` (in the state_dict) (L61-64).
    - `_bin_range` returns ±1 when norm stats contain min/q01, but the framework never passes norm stats (L438-439).
  - Training mask (L110-130):
    - Draw `rand(B)` (CUDA), mapped through cosine `1 - cos(π/2·u)` clamped to [1e-6, 1] (mask_git_schedule.py:13-29).
    - `num_mask = round(L·ratio).clamp(1, L)`.
    - The positions are a random permutation from `argsort(rand(B,T,D))`.
    - Optional `no_mask_token_prob`.
  - Loss (L180-210): masked CE, averaged per sample over the masked count and then over the batch, plus `0.1 * L1(decode_logits(argmax) - actions)`. **The L1 term goes through argmax, so it adds a value but no gradient.** "bit" mode uses BCE averaged over the 8 bits.
  - Inference (L212-287), MaskGIT for `num_inference_steps` (8) rounds:
    - Sample bins with temperature `decode_temperature` (framework default 0.1, head default 1.0; 0 means argmax) through `torch.multinomial` on probs.
    - Confidence is the selected prob. Already-decoded positions get +inf so they are never re-masked.
    - `mask_len = floor(L·0.5(1+cos(π·(k+1)/K)))`, clamped to [1, L-1], and 0 at the last step.
    - Choice: Gumbel-perturbed `-log p / (choice_temp·(1-ratio))` + top-k (mask_git_schedule.py:51-71), or the deterministic lowest-k when choice_temp=0.
    - `use_simple_max` does a single all-mask pass plus argmax.
  - RTC variant (L289-435): prefix bins from the previous chunk, scaled step count, `hard_mask`/`early_stop`.

#### 7. MiniCPMRobotManip, FW/MiniCPMRobotManip.py (registered "MiniCPMRobotManip")
Does not decompose: it wraps the released remote-code model whole.
- Loading: `AutoModel.from_pretrained(framework.base_vlm (default openbmb/MiniCPM-RobotManip), trust_remote_code=True, attn_implementation=framework.attn_implementation (default eager; sdpa is rejected by the remote class))` plus `AutoProcessor(trust_remote_code)` with left padding (L57-82).
- Note: keys are read at the `framework.*` top level, **not `framework.qwenvl.*`**. No `merge_framework_config` and no `qwen_vl_interface`, so `supports_training_tag("vlm")` is False.
- The model class is `MiniCPMV_VLA` from the HF repo (`.vlm` plus an `.action_head` GR00T-style FM head, 80-D). **The head code is NOT in the starVLA repo.** Parity requires that remote code: `head._predict`, `model._vlm_forward`, `model.predict_action`, `action_head_dtype` (FP32).
- Grad checkpointing on `model.vlm` if `trainer.gradient_checkpointing` or `framework.gradient_checkpointing` (L86-96).
- Config keys with defaults:
  - `repeated_diffusion_steps=8`, `noise_beta_alpha=1.5`, `noise_beta_beta=1.0`, `noise_s=0.999`.
  - `xyz_loss_scale=500`, `rot6d_loss_scale=10`, `libero_prompt_template` (L106-114).
  - The horizon, action_dim, state_dim and buckets are read from the head (L98-103).
- Prompt (L46-50, L117-139):
  - Template: "The robot is LIBERO Franka, a simulated single-arm Franka manipulator. Its action control method is absolute single-arm end-effector pose in the unified 80D layout with gripper closed command, and its action FPS is 20 Hz. Task: {instruction}". It is skipped if the instruction already starts with that prefix.
  - The user turn is the images followed by that text. `apply_chat_template(add_generation_prompt=True, padding=True)`.
- Features: `_vlm_forward(...).hidden_states[-1]`, the last layer only, cast to the head dtype (L203-204).
- Action space: the 10-D EE6D (xyz3 + rot6d6 + grip1) goes into the 80-D slot [7:17], with a validity mask on those channels (L39-44, L141-150). The state is embedded the same way. `embodiment_id=0`.
- Training (L194-233):
  - Runs under `autocast(enabled=False)` (fp32) and tiles r times.
  - `noise = randn_like` (CUDA), then t = Beta sample on the CPU, **`.clamp(max=noise_s)`**, then `(s - x)/s` (L152-154).
  - **Reversed convention**: `noisy = t·noise + (1-t)·act` (t=1 is noise), and the **target is the clean action** (x0-prediction), not velocity (L226-231). `t_disc = (t*buckets).long()`.
  - Loss = 500·xyz MSE + 10·rot6d MSE + gripper L1. Each group goes through `_reduce_qwenvla`: a per-channel masked mean over time, then a mean over valid channels, then a mean over the batch (L156-191).
  - Its yaml: lr base 1e-7, `model.action_head` 3e-6, r=8, image_size 448 (examples/modelExtensions/MiniCPM-RobotManip/train_files/minicpm_robotmanip_libero.yaml).
- Inference: the remote `model.predict_action(state=80D, embodiment_id, **vlm_inputs)`, then slice [7:17] (L236-256). The sampler steps and solver are inside the remote code.

#### 8. Qwen3.5 wrapper `_QWen3_5_VL_Interface`, modules/vlm/QWen3_5.py
- Loading: `Qwen3_5ForConditionalGeneration.from_pretrained(id, attn_implementation (default sdpa; FA2 falls back to sdpa via `has_flash_attn`, which also accepts torch_npu), torch_dtype=bf16)` (L58-72), needs transformers≥5.2. `padding_side="left"`; `config.hidden_size := text_config.hidden_size` (L74-81).
- Special tokens: `IMAGE_TOKEN_INDEX=248056`, `VIDEO=248057`. FAST action tokens 248077..248077+2047 are hard-coded (L24-32). `_ACTION_TOKEN_MIN/MAX` are attached only when `"-Action"` is in the model id (L84-86).
- forward: bf16 autocast, no `logits_to_keep` (L88-101).
- Prompt: like Gemma4/MiniCPM (images first, then text, CoT_prompt substitution) (L121-151), but **`add_generation_prompt=True` even when solutions are given** (L149-151). Whether the Qwen3.5 chat template inserts an empty think block depends on the processor's chat template. Copy it verbatim for parity.
- Labels for FAST SFT: every token before the first token in the action-token range is set to -100, and so are pad tokens (L153-176).
- Which frameworks use it: any `get_vlm_model` user whose `base_vlm` contains "Qwen3.5" (QwenPI, QwenPI_v3, QwenGR00T, QwenFast, etc.).

#### 9. Copy-paste vs real differences (group B)
- Gemma4PI and MiniCPMPI are 100% QwenPI; the backbone is chosen by the base_vlm string. Their only additions are hidden-size asserts. They should be configs, not frameworks.
- QwenPI_v3 equals QwenPI plus three changes: the per-layer LN+Linear projector, state in the text (and no state token), and r read from `trainer.*` with default 16. The default interleave mode also differs (False vs True). QwenPI's "repeated_diffusion_steps=2" hard-code and v3's trainer-key lookup are both easy-to-miss parity traps.
- QwenDiscreteDiffusion copies QwenPI's encoder path but drops the attention mask, uses a different head (DD), sinusoidal per-block positional embeddings, the full DiT output head, and timestep 0.
- MiniCPMRobotManip is unrelated, built on remote code.
- Env vars: `USE_CANONICAL_FORWARD` (launcher only, mapped to `diffusion_model_cfg.use_canonical_forward`, alias of `interleave_self_attention`, DIT L216-224). The `DEBUGPY_ENABLE`/`DEBUG_MODE` env vars are used only in `__main__`.

#### 10. Bit-parity checklist (group B)
1. Interleave mode per checkpoint (canonical vs legacy). It loads silently either way.
2. bf16 cast of the action targets, noise and t (they take the VLM hidden dtype). The fp32 autocast is likely a no-op, so the head runs in its parameter dtype.
3. RNG order per step: CUDA `randn` noise, then **CPU** Beta (global CPU generator), then CUDA dropout (p=0.2 in attn-out, the attn-internal processor dropout, the FFN and final_dropout). For DD: CUDA `rand(B)`, then `rand(B,T,D)`. In RobotManip the Beta draw is clamped.
4. Tiling order `.repeat(r,1,1)`: the copies are batch-major blocks.
5. Hidden-state selection `hidden_states[-N:]` with N = DiT depth = num text layers (the embedding output is excluded). The layer-to-block index alignment matters, including the odd blocks that skip their layer in canonical mode.
6. Encoder mask: bool padding mask with left padding (PI family); no mask (DD); dropped in QwenPI's RTC path.
7. Inference timesteps: buckets `int(k/N·1000)`; initial noise `randn` in the feature dtype; Euler.
8. Inference resize uses PIL BICUBIC to `obs_image_size`, while training uses the dataloader's resize.
9. diffusers version, which governs `Attention` mask preparation and the `FeedForward` GELU-tanh, and the transformers version (Gemma4≥5.5, MiniCPM≥5.7, Qwen3.5≥5.2).
10. Unused-but-saved params: `state_encoder` (v3), `DiT.proj_out_*` (PI family; the `output_dim` shape comes from cfg), and the `bin_centers` buffer (DD).
11. DD's module-global `DiTConfig` mutation, and its use of `future_action_window_size`.


### Part: Part C — PI0, PI05, ABot_M0, EgoVLA (+ OpenPI head/PaliGemma, AML head, EgoVLA head, VILA, Molmo2, Florence2)

Paths are relative to `starVLA/model/` unless they start with `examples/`, `deployment/`, `starVLA/training/`.
Repo commit fcb00759.

Global context that matters for every framework below:
- Training step wraps `model.forward` in `torch.autocast("cuda", dtype=torch.bfloat16)` (`starVLA/training/train_starvla.py:420`). Accelerate/DeepSpeed configs use `mixed_precision: bf16` (`starVLA/config/deepseeds/zero2.yaml:13`).
- The generic policy server loads with `baseframework.from_pretrained` and optionally does `.to(torch.bfloat16)` (`deployment/model_server/policy_wrapper.py:67-69`). It then reads `model_cfg["framework"]["action_model"]` (`policy_wrapper.py:78`), and **PI0/PI05 configs have no `action_model`**. So PI0/PI05 are served by their own LIBERO server instead (`examples/simBenchmarks/LIBERO/eval_files/openpi/server_starvla_openpi.py`, `pi_libero_common.py`).
- `set_seed_everywhere` sets the python/numpy/torch seeds plus `cudnn.deterministic=True, benchmark=False` (`deployment/model_server/seed_utils.py`).

---------------------------------------------------------------------------------------------------

#### 1. PI0 (`framework/VLM4A/PI0.py`, registered as "PI0" and "Pi0" at :162-163)

A faithful port of OpenPI's PyTorch `pi0_pytorch` into a starVLA framework. It does NOT go through `get_vlm_model`.
It has its own vendored PaliGemma, its own Gemma expert, and a custom joint-attention layer loop.

### Backbone and loading
- VLM: `OpenPIPaliGemma(vlm_config, use_adarms=False, model_name_or_path=...)` (`PI0.py:200-204`).
  - It is built from `CONFIG_MAPPING["paligemma"]()` with these overrides: vocab 257152, image_token_index 257152, `text_config` sized from `paligemma_config`, `hidden_activation="gelu_pytorch_tanh"`, vision `intermediate_size=4304`, `projection_dim=width`, `projector_hidden_act="gelu_fast"` (`modules/vlm/OpenPIPaliGemma.py:67-84`).
  - Vision tower is the vendored `SiglipVisionModel` (`openpi_transformers/siglip/modeling_siglip.py`).
  - Text model is the vendored `GemmaModel` (`openpi_transformers/gemma/modeling_gemma.py`).
  - Projector: `OpenPIMultiModalProjector`, a single `Linear(1152→2048, bias)` on `last_hidden_state` (`OpenPIPaliGemma.py:14-35`).
  - `lm_head` is tied to `embed_tokens` (`OpenPIPaliGemma.py:43-44`).
  - A non-empty `model_name_or_path` raises an error (`OpenPIPaliGemma.py:86-90`). There is no HF `from_pretrained`: all weights come from a converted checkpoint.
- Default dims (`PI0.py:58-77`):
  - paligemma: width 2048, depth 18, mlp 16384, 8 heads, 1 KV head, head_dim 256 (Gemma-2B).
  - action expert: width 1024, depth 18, mlp 4096, 8 heads, 1 KV head, head_dim 256 (Gemma-300M).
- Action expert: `OpenPIGemma` builds a `GemmaForCausalLM(GemmaConfig(...))` with vocab 257152, deletes `embed_tokens` (`=None`), and keeps `.model` and `.lm_head` (`modules/action_model/OpenPI_ActionHead.py:63-87`). `lm_head` is unused but sits in the state_dict.
- Precision, via `to_precision` (`PI0.py:212-229`):
  - The whole model goes to bf16, except these params, which stay fp32: SigLIP `patch_embedding.{weight,bias}`, `position_embedding.weight`, and every param whose name contains `input_layernorm`, `post_attention_layernorm` or `model.norm`. This list is identical to openpi's `to_bfloat16_for_selected_params`.
  - The selectors are substring matches, so they also catch the expert's adaRMS `*.input_layernorm.dense.*` and `model.norm.dense.*` (PI05) and keep them fp32.
- `torch.set_float32_matmul_precision("highest")` is called inside `__init__` (`PI0.py:176`). This is a global side effect.
- Attention is forced to eager everywhere:
  - SigLIP `config._attn_implementation="eager"` (`OpenPIPaliGemma.py:125-127`).
  - prefix LM (`PI0.py:480`) and expert (`OpenPI_ActionHead.py:151-152, 216`).
  - The training joint layer calls `modeling_gemma.eager_attention_forward` directly (`PI0.py:387-394`).
- Vendored transformers pin: `siglip/check.py` expects transformers `4.53.2`. `modeling_gemma.py:44-53,57,441-452` also carries shims for transformers 5 (`merge_with_config_defaults`, `create_causal_mask` without `cache_position`).

### Vendored Gemma vs stock HF (bit-parity relevant)
- `GemmaRMSNorm(dim, eps, cond_dim)` (`modeling_gemma.py:60-94`):
  - Normalizes as `x * rsqrt(x.float().pow(2).mean + eps)` (fp32 math) and returns a **tuple** `(out, gate)`.
  - Non-adaptive: `out*(1+weight.float())`, then `type_as(x)`, gate `None`.
  - Adaptive (`cond_dim` set): there is no `weight`. `dense=Linear(cond_dim, 3*dim)` is zero-initialized (weight only; bias keeps the default init). `scale, shift, gate = chunk(dense(cond))`, then `out*(1+scale.float())+shift.float()`.
- The decoder layer uses a gated residual `x + y*gate` (`modeling_gemma.py:207-208, 337-357`).
- `GemmaModel.forward` does NOT multiply embeddings by `sqrt(hidden)`. The caller does it (`PI0.py:336`, matching openpi).
- The final norm takes `adarms_cond` (`modeling_gemma.py:474`).
- `GemmaAttention`, when `past_key_values` is given and `use_cache=False`, concatenates `past_key_values[layer_idx][0/1]` with the new K/V without updating the cache (`modeling_gemma.py:284-290`). This is the openpi suffix-only denoise trick.
- RoPE is computed in fp32 under disabled autocast, then cast to `x.dtype` (`modeling_gemma.py:145-158`).
- Eager attention: `softmax(..., dtype=float32).to(query.dtype)` (`modeling_gemma.py:211-234`).
- `_init_weights` zeros RMSNorm weights (`modeling_gemma.py:378-383`).
- Vendored SigLIP:
  - `patch_embedding(pixel_values.to(patch_embedding.weight.dtype))` (`modeling_siglip.py:271-274`).
  - Casts hidden states to bf16 if encoder q_proj is bf16 (`modeling_siglip.py:776-778`). This is the openpi `transformers_replace` behaviour.
  - `embed_image` retries under bf16 autocast if it hits the "expected scalar type Float but found BFloat16" error (`OpenPIPaliGemma.py:128-134`).

### Inputs and preprocessing (`PI0.py:241-325`)
- Image keys `("base_0_rgb","left_wrist_0_rgb","right_wrist_0_rgb")` (`PI0.py:29`), mapped by position from `example["image"]`.
- A missing view is the first image pasted black, with mask False unless an `image_mask` is provided (`PI0.py:257-266`). On LIBERO the right wrist is black with mask False, as in openpi.
- Per image: PIL→RGB→`resize_with_pad` to 224×224, PIL **BILINEAR**, zero pad (`deployment/model_server/tools/image_tools.py:15-58`). Then `float/255*2-1` in fp32 (`PI0.py:241-244`).
- **No training-time augmentation.** OpenPI's `preprocess_observation(train=True)` applies random crop/rotate/color jitter; nothing equivalent exists here (dataloader not checked).
- State:
  - `example["state"]`, last row if 2-D; padded to `max_state_dim=32`.
  - Pad value is `tokenizer.pad_state_value=-2.0` if `discrete_state_input`, else 0.0. A missing state becomes all pad (`PI0.py:271-285`).
  - Openpi pads with 0 (`PadStatesAndActions`). With discrete state the `-2.0` pad digitizes to bin **-1**. Verify against the reference.
- Actions are padded to `(action_horizon, action_dim=32)` with 0 (`PI0.py:286-288`).

### Prompt / tokenization (`PI0.py:91-133`)
- SentencePiece `paligemma_tokenizer.model` from `framework.tokenizer.model_path`, loaded lazily.
- Text cleaning: `strip()`, `_` → space, `\n` → space.
- Non-discrete: `encode(text, add_bos=True) + encode("\n")`.
- Discrete (PI05 style): `"Task: {text}, State: {digitized 256-bin over [-1,1)};\nAction: "` with BOS (`PI0.py:114-119`).
- Right-padded with 0 to `max_token_len`; mask is True for real tokens. Longer prompts are truncated with a warning.
- Tokenization happens inside `forward` per sample, in python (`PI0.py:300-316`). There is no chat template.

### Sequence layout and masks (`PI0.py:327-342`; `OpenPI_ActionHead.py:49-59, 241-265`)
- Prefix:
  - 3×256 SigLIP tokens; pad mask = image mask; `att=0`.
  - Then lang tokens: `embed_tokens * sqrt(2048)`, computed in the embed dtype; `att=0`.
  - So the prefix is fully bidirectional.
- PI0 suffix:
  - `[state_token (state_proj 32→1024), att=1]` + `[H action tokens]`.
  - Action tokens: `action_time_mlp_out(silu(action_time_mlp_in(cat[action_in_proj(x_t), sincos(t)])))`, with `att=[1,0,…]`.
  - Sincos: dim 1024, `min_period=4e-3`, `max_period=4.0`, fp32 then cast (`OpenPI_ActionHead.py:24-40`).
- 2-D mask: `cumsum(att)[:,None,:] <= cumsum(att)[:,:,None]` & pad×pad. The 4-D mask is `where(mask, 0.0, -2.3819763e38)` (fp32).
- Position ids: `cumsum(pad_masks)-1`.

### Training forward (joint two-stream attention, `PI0.py:344-441`)
- For each of 18 layers:
  - Per stream: RMSNorm (prefix uses the VLM layer weights, suffix the expert weights), then q/k/v projection. Prefix uses no cond; suffix uses `adarms_cond`, which is None for PI0.
  - **Concat Q/K/V along the sequence** (dim 2).
  - RoPE from `vlm.language_model.rotary_emb`, the same for both streams.
  - `eager_attention_forward` using the VLM layer's `self_attn` module (for `num_key_value_groups`) and its `scaling`.
  - Split the output per stream; `o_proj` per stream, with an explicit dtype cast to the o_proj weight dtype; gated residual.
  - Post-attention norm; MLP (input cast to the up_proj dtype); gated residual (`PI0.py:361-416`).
- Final `expert.norm` on the suffix only (`PI0.py:358`).
- `decode_action_velocity` takes the last H tokens → `action_out_proj` → fp32 (`OpenPI_ActionHead.py:200-202`).
- Inputs are cast to bf16 if q_proj is bf16 (`PI0.py:423-425`).
- No gradient checkpointing and no KV cache during training.

### Head / loss / sampling (`OpenPI_ActionHead.py:183-195`)
- Noise `torch.normal(0,1)` in fp32, **sampled before time**.
- Time `Beta(1.5,1).sample((B,))*0.999+0.001`, using `torch.distributions.Beta` on device.
- `x_t = t*noise + (1-t)*actions` and `u_t = noise - actions` (t=1 is noise).
- Loss: `F.mse_loss(u_t, v_t, reduction="none").mean()` over all B×H×32 elements, **including padded action dims** (no mask; `PI0.py:438`).
- External `noise`/`time` kwargs are accepted for parity tests (`PI0.py:453-454`).
- Inference (`PI0.py:474-517`):
  - Prefix runs once through `vlm.forward_prefix` with `use_cache=True` (DynamicCache).
  - Euler with `dt=-1/num_steps` from `t=1`, `while time >= -dt/2`. The loop runs on a fp32 `time` tensor (`time += dt`), as in openpi.
  - Suffix positions: `sum(prefix_pad)+cumsum(suffix_pad)-1`. Suffix mask: prefix-pad broadcast concatenated with the suffix 2-D mask.
  - Default `num_inference_steps=10`; noise can be passed via kwargs.

### Config keys (`framework.*`, PI0DefaultConfig `PI0.py:41-77`)
| key | default |
|---|---|
| `name` | PI0 |
| `precision` | bfloat16 (bfloat16, float32) |
| `action_dim` | 32 |
| `action_horizon` | 50 |
| `max_state_dim` | 32 |
| `discrete_state_input` | False |
| `max_token_len` | 200 |
| `num_inference_steps` | 10 |
| `image_resolution` | [224,224] |
| `image_keys` | the 3 keys |
| `tokenizer.model_path` | "" |
| `tokenizer.pad_state_value` | -2.0 |
| `paligemma.model_name_or_path` | "" (must stay empty) |
| `paligemma_config` | {width, depth, mlp_dim, num_heads, num_kv_heads, head_dim} |
| `action_expert_config` | same fields |

- PI0 reads no `qwenvl` or `action_model` keys.
- LIBERO YAML `pi0_libero_8gpu.yaml`: horizon 50, `max_token_len` 48, lr 2.5e-5 cosine_with_min_lr, 30k steps, AdamW betas (0.9,0.95), wd 1e-10, clip 1.0. Init checkpoint `openpi_converted_protocol/pi0_base_starvla/fp32/model.safetensors`.

### Checkpoint conversion / compat
- `load_pretrained_checkpoint` (`PI0.py:519-637`):
  - Strips `model.`/`module.`/`_orig_mod.` prefixes.
  - Remaps openpi PyTorch keys: `paligemma_with_expert.paligemma.model.*` → `vlm.model.model.*`; `…gemma_expert.*` → `action_head.gemma_expert.*`; `action_in_proj`/`state_proj`/`time_mlp_*` etc. → `action_head.*`.
  - Copies `lm_head` → `embed_tokens` if missing.
  - Loads with **strict=False and silently drops shape mismatches** (only logged).
  - The expected-missing list (adaRMS) covers `gemma_expert.model.norm.weight` and the layer-norm weights.
- Converter `examples/simBenchmarks/LIBERO/train_files/openpi/pi0_05_to_starvla.py`:
  - Disables TF32 and sets "highest" matmul precision (:192-194).
  - Builds the model with `precision=float32` and calls `load_pretrained_checkpoint`.
  - Exports `fp32/` and `bfloat16/` variants.
  - Writes `config.yaml` and `dataset_statistics.json` (keyed `openpi_{pi0,pi05}_libero_franka`, from openpi `assets/physical-intelligence/libero/norm_stats.json`).
  - Defaults: horizon 10 (PI05) / 50 (PI0), `max_token_len` 200/48.
- Training init loads the converted file via the generic `trainer.pretrained_checkpoint` → `load_pretrained_backbones` (`starVLA/training/trainer_utils/trainer_tools.py:253`). This is a plain state_dict load, not `PI0.load_pretrained_checkpoint`.
- LIBERO eval (`examples/simBenchmarks/LIBERO/eval_files/openpi/pi_libero_common.py`):
  - `configure_torch` disables TF32 (:33-36).
  - `build_model` = `from_pretrained` + `to_precision` (default **float32**, :204-211).
  - Normalization is z-score for PI0 and quantile for PI05 (`server_starvla_openpi.py:42`), done outside the model.
  - Images are `[agentview, wrist]`.

### Nondeterminism / order-sensitivity
- RNG order: noise, then Beta time. Both are on the CUDA generator; Beta uses `_standard_gamma`.
- No dropout anywhere (attention dropout 0).
- Per-sample Python tokenization.
- Global `set_float32_matmul_precision("highest")` in `__init__`.
- Mixed fp32/bf16 params under training autocast.
- **Possible PI05 bf16 inference issue:** `to_precision("bfloat16")` keeps the adaRMS `dense` fp32 while `adarms_cond` comes out of bf16 `time_mlp_out`. Outside autocast, `F.linear` could hit a dtype mismatch. The repo's eval default is float32. Verify before relying on bf16 eval.

---------------------------------------------------------------------------------------------------

#### 2. PI05 (`framework/VLM4A/PI05.py`, 58 lines; registered as "PI05" and "Pi05")

- Subclass of PI0. The only changes:
  - `default_config_cls=PI05DefaultConfig` with `discrete_state_input=True` (`PI05.py:11-47`).
  - `action_head_cls=OpenPI05ActionHead` and `model_name="PI05"` (`PI05.py:52-58`).
- **The VLM is still built with `use_adarms=False`** (`PI0.py:200-204`); only the expert has adaRMS.
- `OpenPI05ActionHead` (`OpenPI_ActionHead.py:268-290`):
  - No state token: **state is ignored by the head**. It enters only through the discrete text prompt when `discrete_state_input`.
  - Suffix = `action_in_proj(x_t)` only, with `att=[1,0,…]`.
  - `adarms_cond = silu(time_mlp_out(silu(time_mlp_in(sincos(t)))))` (1024→1024→1024).
  - It is fed to every expert RMSNorm (input, post-attention, final) as scale/shift/gate.
- Expert norms are built with `cond_dim=width`, so `dense` is zero-initialized; `_ensure_adarms_norm` is a no-op for the vendored norm (`OpenPI_ActionHead.py:89-104`).
- `validate_transformers_api` asserts that `cond` and `adarms_cond` are in the signatures (`OpenPI_ActionHead.py:106-117`).
- Loss, time sampling, solver and masks are identical to PI0.
- **LIBERO YAML overrides `discrete_state_input: false`** (`examples/.../openpi/pi05_libero_8gpu.yaml:14`), matching openpi `pi05_libero`. In that config **the state does not enter the model at all**.
- Other YAML settings: horizon 10, `max_token_len` 200, lr 5e-5 constant_with_warmup (10k warmup), 120k steps, bs 8/GPU, `action_type delta_ee`, `action_mode abs`.

---------------------------------------------------------------------------------------------------

#### 3. ABot_M0 (`framework/VLM4A/ABot_M0.py`, registered "ABot_M0" at :89)

Qwen-VL + VGGT spatial tokens, fused by a cross-attention block, feeding an **AML (x-prediction) flow-matching DiT head**.

### Defects in the file as shipped
- **`VGGT` is never imported**: `# from vggt.models.vggt import VGGT` is commented out (`ABot_M0.py:134`), yet `VGGT.from_pretrained("facebook/VGGT-1B")` is called (:135). **`__init__` raises NameError** unless someone injects `VGGT` into the module namespace.
- `sys.path` hack (:4-7).
- `CHECKPOINT_BASEDIR` env var is read and never used (:10).
- No ABot YAML ships in the repo. README :73 points to ModelScope `amap_cvlab/ABot-M0-Pretrain` weights (reload `qwen_vl_interface`).

### Backbone
- `get_vlm_model(config)` (:118), dispatched by `framework.qwenvl.base_vlm`. Default is `Qwen3-VL-4B-Instruct` with `attn_implementation=flash_attention_2` (:53-58). Qwen wrapper details are in Part A.
- `diffusion_model_cfg.cross_attention_dim` is overwritten with the VLM `hidden_size` (:120-122).
- Spatial branch:
  - VGGT-1B with `requires_grad_(False)` (:135-138).
  - `spatial_projector = Linear(2048, H)` (:140).
  - `fuser = tools.CrossAttention(d_model=H, d_hidden=H, kv_dim=H, nhead=8, dropout=0)` (:141). It is defined in `model/tools.py:294-355`: q from VLM tokens, k/v from spatial tokens, manual softmax attention, `out_proj`, then **residual + LayerNorm(H)**.

### Forward (`ABot_M0.py:143-213`)
- `build_qwenvl_inputs(images, instructions)` is the standard Qwen chat template (Part A). There are no action tokens or queries in the prompt.
- Under bf16 autocast:
  - VLM with `output_hidden_states=True`; `last_hidden = hidden_states[-1]`, shape [B, L, H]. This includes padding tokens; **no attention mask is passed to the head**.
  - VGGT `aggregator`, under `no_grad`, on `preprocess_images(batch_images, target_size=batch_images[0][0].size[0])` (`model/tools.py:358-450`). Images are resized to the *own width* of the first image (BICUBIC), height rounded to a multiple of 14, center-cropped, with `ToTensor` in [0,1]. This is not VGGT's usual 518.
  - `spatial_tokens = aggregated_tokens_list[-1][:, 0, ps_idx:, :]`: **last aggregator layer, frame 0 only** (the first view), patch tokens, 2048-d.
  - Then project and fuse: `last_hidden = fuser(last_hidden, spatial_tokens)`.
- Head is called under `torch.autocast(dtype=float32)`. The fuser LayerNorm output is fp32 under autocast, so actions/state are fp32 tensors.
  - Actions `[:, -action_horizon:]`.
  - **`repeated_diffusion_steps` (default 4)**: actions, VLM features, state and action_mask are `.repeat(r,1,1)`, so the VLM runs once and each repeat gets fresh noise/t (:186-207).
- Optional `action_mask` [B, action_dim] gives a masked loss (see the head).
- Predict (:215-275):
  - `to_pil_preserve`; resize to `datasets.vla_data.obs_image_size` if set (training does not resize here).
  - Same VLM, VGGT and fuser path, then `action_model.predict_action(last_hidden, state)`.

### AML head (`modules/action_model/AML_ActionHeader.py`)
- `DiTConfig` presets: `DiT-B` = {input_embedding_dim 768, head_dim 64, 12 heads}; `DiT-L` = {1536, 48, 32} (:184-187).
- The preset is merged with `diffusion_model_cfg`, YAML winning (:211-216). The DiT is the same `flow_matching_head/cross_attention_dit.DiT` as GR00T (Part A).
- ABot defaults (:75-84):
  - `num_layers 16`, `output_dim 1024`, `dropout 0.2`, `final_dropout True`, `norm_type ada_norm`.
  - **`interleave_self_attention True`**: odd blocks are self-attention, even blocks cross-attention (`cross_attention_dit.py:215-243`). The deprecated alias `use_canonical_forward` overrides it (:222-224).
  - `positional_embeddings None`.
- Modules (:223-247):
  - `state_encoder = MLP(state_dim→hidden_size(1024)→768)`, ReLU (only if `state_dim` is truthy).
  - `action_encoder = ActionEncoder(action_dim→768)`: `W1`, then `cat` with a sinusoidal(768) of the discretized t, then `W2(1536→768)`, swish, then `W3`. The sinusoidal is the GR00T `SinusoidalPositionalEncoding` (`flow_matching_head/action_encoder.py:24-`).
  - `action_decoder = MLP(1024→1024→action_dim)`.
  - `future_tokens = Embedding(num_target_vision_tokens, 768)`, std 0.02.
  - `position_embedding = Embedding(max_seq_len=1024, 768)` added to action tokens only.
- Embodiment-specific classes (`CategorySpecific*`, `MultiEmbodimentActionEncoder`) are defined (:19-140) but **unused**. The `FlowmatchingActionHeadConfig` dataclass (:143-181) is **unused**: the head reads `full_config.framework.action_model` directly.
- Keys required from YAML that are **not** in ABot defaults: `num_target_vision_tokens`, `noise_beta_alpha`, `noise_beta_beta`, `noise_s`, `num_timestep_buckets` (read at :242, :249-250, :257). `t_eps` is optional via `getattr`, default 0.05 (:252).
- Token sequence: `[state(1), future_tokens(N), actions(H)]` (:316-321). The DiT cross-attends to `vl_embs` with no encoder mask and `timestep=t_disc`.
- Training (:262-354):
  - `noise = randn` **before** `t`.
  - `t = (noise_s − Beta(α,β).sample(B)) / noise_s`. Beta is `torch.distributions.Beta` created at init on CPU (:249), so samples are drawn on the **CPU generator** and then `.to(device)`.
  - Convention: t=1 is data. `z = t*a + (1-t)*ε`.
  - Target `v = (a − z)/clamp_min(1−t, t_eps)`.
  - `t_disc = (t*1000).long()`; it can be slightly negative before truncation toward 0.
  - The model predicts **x (the action sample)**: `pred = decoder(DiT)[:, -T:]`, `v_pred = (pred − z)/clamp_min(1−t, t_eps)`.
  - Loss: MSE on velocity; if `action_mask` is given, `sum(sq*mask)/(mask.sum()+1e-8)`, else plain mean.
- Inference (:356-437):
  - `actions = randn(B, H, A)` in `vl_embs.dtype`.
  - `num_inference_timesteps` (default 4) Euler steps at `t = k/N`, `t_disc = int(t*1000)`.
  - `v = (pred − x)/(1 − t)` **without the clamp**; `x += v/N`. The last step therefore returns ≈ pred.

### Config keys (ABot_M0DefaultConfig :40-86)
- `qwenvl.{base_vlm, attn_implementation}`.
- `action_model`: `action_model_type`=DiT-B, `action_hidden_dim` 1024, `hidden_size` 1024, `add_pos_embed` True, `max_seq_len` 1024, `action_dim` 14, `state_dim` 14, `future_action_window_size` 15, `action_horizon` 16, `past_action_window_size` 0, `repeated_diffusion_steps` 4, `num_inference_timesteps` 4.
- `diffusion_model_cfg` as above.
- `datasets.vla_data.obs_image_size` is read at predict.

### Copy-paste notes
- The forward/predict skeleton (build_qwenvl_inputs → hidden_states[-1] → repeat → head) is a QwenGR00T copy.
- The genuinely different parts are the VGGT + CrossAttention fuser, the AML x-prediction loss/solver, the `action_mask` loss, `interleave_self_attention=True` by default, and no `vl_self_attention`/`vlln` (GR00T head has a LayerNorm on VL features; AML does not).

### Nondeterminism
- DiT dropout 0.2 plus final_dropout in training.
- CPU-generator Beta.
- RNG order: noise, then t.
- `.repeat` ordering of the batch: repeats are tiled `[b0..bB, b0..bB, …]`.
- VGGT runs in bf16 autocast.

---------------------------------------------------------------------------------------------------

#### 4. EgoVLA (`framework/VLM4A/EgoVLA.py`, registered "EgoVLA" at :91)

VILA (SigLIP-384 + Qwen2-1.5B + mlp_downsample) with action-query tokens; a transformer trajectory decoder does **L1 regression** (no diffusion).

### Backbone (`modules/vlm/VILA.py`)
- Expects `framework.qwenvl.base_vlm` to be a VILA-style directory `{llm, vision_tower, mm_projector}` (:55-57).
- LLM: `AutoModelForCausalLM.from_pretrained(llm/, torch_dtype=bf16 if use_bf16 else fp32, attn_implementation=attn (default sdpa))` (:60) and `AutoTokenizer` (:61).
- Vision: `SiglipVisionModel.from_pretrained(vision_tower/, same dtype/attn)` and `SiglipImageProcessor` (:65-66).
- Projector `EgoVLAMMProjector` (`vila_egovla/projector.py:46-60`):
  - `DownSampleBlock`: 27×27 is zero-padded to 28×28, then each 2×2 block is folded into channels → 196 tokens × 4608 (:21-43).
  - Then `LayerNorm(4608)` → `Linear(4608→1536)` → GELU → `Linear(1536→1536)`. Key names are `layers.{1,2,4}`.
  - Loaded strict from `mm_projector/model.safetensors` if present (`VILA.py:72-77`).
- `encode_images`: SigLIP `hidden_states[-2]` (penultimate layer, before post-layernorm; all 729 tokens) → cast to projector dtype → projector (`VILA.py:80-88`).
- **The `traj_decoder` weights of the EgoVLA checkpoint are not loaded by any code.** `get_action_model` builds a randomly initialized decoder, and grepping `traj_decoder` finds only README text and yaml. The README claim "98/98 keys match" (`examples/realRobots/EgoVLA/README.md:27-33`) is about key names only. `egovla_g1_policy.py` builds the framework from the raw checkpoint dir, so its decoder is untrained unless a starVLA-trained checkpoint is loaded.

### Prompt / splice (`EgoVLA.py:119-164`; `vila_egovla/arch.py`)
- Per sample: `tokenizer(lang, add_special_tokens=True)` (Qwen2 adds no BOS) + `[IMAGE_TOKEN_INDEX=-200]` + `2*action_horizon` × `action_query_token_id` (151300).
- **No chat or conversation template, no system prompt.** Whether this matches the original EgoVLA prompt is unverified.
- Labels are IGNORE except the query positions, which carry their id. Right padding with `pad_token_id or 0`.
- Images: all PILs are flattened → `SiglipImageProcessor` defaults (384, bicubic, rescale, mean/std 0.5) → `(B, n_img, 3, 384, 384)` (:156-160).
- **Bug for n_img>1:** the prompt holds a single `<image>` token per sample, while `prepare_inputs_labels_for_multimodal` consumes `image_features[cur_image_idx]` sequentially per token (`arch.py:85-95`). With more than one image per sample, the features go to the wrong samples, and the extra images are silently dropped. Only 1 image per sample is correct (the G1 policy sends 1).
- `prepare_inputs_labels_for_multimodal` (VILA-faithful):
  - Maps -200 → 0 before embedding.
  - Strips padding per sample, splices 196 image tokens at the `<image>` position, re-pads to the batch max (right), and recomputes `position_ids = arange(n)` (`arch.py:22-130`).
- LLM forward: `inputs_embeds`, mask, position_ids, `output_hidden_states=True`, then `hidden_states[-1]` (post final norm) (`VILA.py:115-126`).

### Features and head (`EgoVLA.py:189-199`; `modules/action_model/EgoVLA_ActionHeader.py`)
- `output_mask = labels in [151195, 151375]`, the 2H query positions.
- `latent = hidden[output_mask]`, shape (B·2H, 1536). `memory = hidden` (full seq), shape (B, L, 1536).
- `memory_mask` = attention mask with the query positions zeroed, so queries are excluded from memory keys.
- `TransformerSplitActV2` (`EgoVLA_ActionHeader.py:53-181`):
  - Proprio projections (2-layer MLP, ELU):
    - `proprio_projection(16→H)` is computed but **unused** when `sep_proprio=True`; it exists for state-dict parity.
    - `proprio_projection_3d(3→H)` on `proprio_3d` (B,2,3).
    - `proprio_projection_rot(3→H)` on `proprio_rot` (B,2,3).
    - `proprio_projection_hand(15→H)` on `proprio_hand_finger_tip` (B,2,15).
    - Together they make 6 tokens prepended to the latent.
  - `first_norm = LayerNorm(H)` is applied to both the latent and the memory, once.
  - 6 × `nn.TransformerEncoderLayer(d_model=H, nhead=1, batch_first=True, activation=F.elu)`. Defaults: `dim_feedforward=2048`, `dropout=0.1`, post-norm.
  - Each layer: `cat[memory, latent]` → layer with `src_key_padding_mask = cat[~memory_mask, zeros]` → keep only the last `latent_len` tokens. Memory itself is **never updated** across layers.
  - Drop the 6 proprio tokens. Even positions → `output_projection_left`, odd → `output_projection_right` (Linear-ELU-Linear → 24 each). Concatenate → (B·H, 48).
- Proprio inputs: `proprio`(16), `proprio_3d`(6), `proprio_rot`(6), `proprio_hand_finger_tip`(30) from example keys. Missing ones become **zeros** (`EgoVLA.py:166-186`). Note `example["state"]` is not used.
- Head is cast to the backbone dtype (bf16) (`EgoVLA.py:106`).
- Loss: `nn.L1Loss()` (mean) between pred (B, H, 48) and `action[:, -H:]` (`EgoVLA.py:201-208`). Single deterministic pass: no noise, no time.
- Inference: the same pass; images resized to `obs_image_size` first; output in fp32 numpy (`EgoVLA.py:210-222`).

### Config keys (EgoVLADefaultConfig :54-88)
- `qwenvl`: `base_vlm` (VILA dir), `attn_implementation` sdpa, `use_bf16` True.
- `action_model`:
  - `action_model_type` = EgoVLATrajDecoder, `action_dim` 48.
  - `action_hidden_dim` 1536, overwritten with the LLM hidden size (:102).
  - `action_horizon` 30, `proprio_size` 16, `use_proprio` True, `sep_proprio` True, `traj_decoder_type` = transformer_split_action_v2. This is the only vendored type (`EgoVLA_ActionHeader.py:210-213`).
- Top level: `input_placeholder_end_token_idx` 151195, `input_placeholder_start_token_idx` 151375, `action_query_token_id` 151300.
- YAML: `examples/realRobots/EgoVLA/train_files/starvla_egovla.yaml` (`obs_image_size` [384,384]).

### Nondeterminism / parity
- Dropout 0.1 in the encoder layers during training.
- `TransformerEncoderLayer` fast path at eval is **disabled** because the activation is a callable `F.elu` (not relu/gelu), so eval uses the standard math path.
- SDPA backend selection affects the LLM and SigLIP numerics.

---------------------------------------------------------------------------------------------------

#### 5. VLM wrappers covered here

### Molmo2 (`modules/vlm/Molmo2.py`)
- Dispatched when `"molmo2"` is in `base_vlm.lower()` (`modules/vlm/__init__.py:21-24`).
- `AutoModelForImageTextToText.from_pretrained(id, trust_remote_code=True, attn_implementation (default sdpa; flash_attention_2 → sdpa if flash_attn is missing), dtype=bf16)`.
- `AutoProcessor(trust_remote_code)` with tokenizer `padding_side="left"` (:71-79).
- Optional `qwenvl.enable_gradient_checkpointing` (non-reentrant) (:61, 81-90).
- Sets `model.config.hidden_size = text_config.hidden_size` (:98-104).
- `forward`: `logits_to_keep=1` by default, under bf16 autocast (:106-117). `generate` runs under **fp16** autocast (:119-121).
- `build_qwenvl_inputs`:
  - Message = user content `[{"type":"image"} per view…, {"type":"text", text}]`.
  - Optional `datasets.vla_data.CoT_prompt` with an `{instruction}` substitution, and an optional assistant solution.
  - `processor.apply_chat_template(tokenize=True, padding=True, add_generation_prompt=(solutions is None))` (:123-165).
- Returns HF outputs, so `hidden_states` covers all layers when requested.
- **Used by no framework file or YAML in the repo.** It is reachable from any `get_vlm_model` framework by setting `base_vlm`. The MiniCPM README mentions only "the Gemma4/Molmo2 integration pattern" (`examples/modelExtensions/MiniCPM/README.md:57`).

### Florence2 (`modules/vlm/Florence2.py`)
- Dispatched when `"florence"` is in `base_vlm.lower()` (`modules/vlm/__init__.py:29-32`).
- `AutoModelForCausalLM.from_pretrained(id, torch_dtype=fp16 if cuda else fp32, trust_remote_code=True, attn_implementation="eager")` (:54-58).
- `AutoProcessor`, with `_construct_prompts` monkey-patched to identity (:59-61).
- `model.config.hidden_size = projection_dim` (1024 for Florence-2-large) (:65). Deletes `decoder` and `lm_head` (:68-71). These are top-level attributes; whether Florence's nested `language_model.model.decoder` survives depends on the remote code.
- `forward` runs `forward_vlm` under **bf16 autocast over fp16 weights** (:81-86).
- `forward_vlm` (copied from X-VLA):
  - `_encode_image(pixel_values→param dtype)` and text `get_input_embeddings`.
  - `image_features.view(B, -1, D)`.
  - `_merge_input_ids_with_image_features` builds image + text embeddings and its own attention mask. **The processor attention_mask is ignored**, so text pad tokens are attended. Outputs depend on batch padding.
  - `language_model.model.encoder(...)` (BART **encoder only**). Returns the output with `hidden_states=[last_hidden_state]`, so only the last layer is exposed (:89-130).
- `build_qwenvl_inputs`:
  - Asserts 1 image per sample (:140).
  - Prepends `"Locate the objects with category name in the image. "` and **mutates the caller's instructions list in place** (:146-149).
  - Processor with `padding=True, truncation=True`; `labels = input_ids` (:152-161).
- Usage:
  - `docs/faq.md:96` and `README.md:376` show `--framework.qwenvl.base_vlm microsoft/Florence-2-large` with `--framework.framework_py QwenGR00T`. That is a **stale key**: `build_framework` now needs `framework.name` (`framework/base_framework.py:93-94`).
  - A commented checkpoint path `1120_bridge_rt_1_QwenDual_florence` (`examples/simBenchmarks/SimplerEnv/eval_files/auto_eval_scripts/star_bridge.sh:17`) implies QwenDual + Florence was trained.
  - Florence only works for frameworks that read `hidden_states[-1]` and do not need Qwen token ids or `image_grid_thw` (GR00T/Dual-style heads). It does not work for layerwise (QwenPI*) or action-token frameworks (QwenOFT/Adapter/Fast).

### VILA (`modules/vlm/VILA.py`)
- See EgoVLA above. Dispatched for `"egovla"`, `"ego_vla"` or `"vila"` in `base_vlm` (`modules/vlm/__init__.py:39-43`).
- Only EgoVLA uses it, and it constructs it directly (`EgoVLA.py:100`). The interface (`forward(input_ids, images, …)`, returns a dict) is not `build_qwenvl_inputs`-compatible, so other frameworks cannot use it through `get_vlm_model`.

### OpenPIPaliGemma (`modules/vlm/OpenPIPaliGemma.py`)
- See PI0 above. Constructed directly by PI0/PI05; not reachable via `get_vlm_model`.
- Interface: `embed_image`, `embed_language_tokens`, `forward_prefix`, plus `language_model`/`vision_tower` properties.

---------------------------------------------------------------------------------------------------

#### 6. Axis decomposition notes for these four

- **PI0/PI05 do not decompose cleanly.** The "head" is a second Gemma tower that shares every attention layer with the VLM: the Q/K/V of both streams are concatenated per layer. So the head reads **per-layer K/V of the VLM prefix**, not any hidden-state output.
  - The feature axis "KV of every layer, with a prefix/suffix block-causal mask" is inseparable from the requirement that the backbone have the same depth (18), the same head_dim/heads/kv-heads and the same RoPE as the expert.
  - Backbone choice is fixed to the vendored PaliGemma (there is no `get_vlm_model`).
  - PI0 vs PI05 differences are real:
    - suffix embedding: state token + action-time MLP, vs. actions-only plus adaRMS conditioning;
    - state route: continuous token vs. discretized text;
    - defaults: horizon, `max_token_len`.
  - Everything else is shared code: loss, Beta(1.5,1) time, Euler solver with 10 steps, masks.
- **ABot_M0**:
  - backbone = any `get_vlm_model` VLM;
  - features = last hidden state, plus an extra VGGT-1B branch fused by CrossAttention (an "extras" axis that rewrites features);
  - head = GR00T-style DiT but with the AML x-prediction loss/solver and interleaved self-attention.
  - It decomposes cleanly if "feature fuser" and "flow parameterization (v-pred vs x-pred)" are separate axes. The `repeated_diffusion_steps` batch-tiling is head-side training sugar.
- **EgoVLA**:
  - backbone = VILA, a bespoke splice;
  - features = last hidden states at 2H injected action-query tokens, plus the whole sequence as memory;
  - head = deterministic transformer decoder with L1 loss.
  - Partly decomposable: "action-query tokens + gather" is shared in spirit with QwenOFT/QwenAdapter. But the head also consumes `memory` + `memory_mask` and the 4-key proprio dict, and the even/odd left/right split ties the head layout to the query layout.
  - The backbone is not swappable today: the VILA interface is not `build_qwenvl_inputs`-compatible.


### Part: Part D: QwenFast, QwenOFT, QwenAdapter, InternVLA-M1 (plus their heads and helpers)

Citations are relative to `starVLA/model/`, except `training/...` (relative to `starVLA/`) and `deployment/...` (repo root).
Repo commit fcb00759.

#### 0. Shared plumbing for these four frameworks

- **Config merge.** Each framework calls `merge_framework_config(<Default dataclass>, cfg)` (framework/share_tools.py:186-258).
  - Dataclass defaults go first and YAML wins; extra YAML keys are kept.
  - `apply_config_compat` (share_tools.py:418-524) runs only in `read_mode_config` (share_tools.py:387) and `read_model_config`, i.e. when loading a checkpoint. It fills `action_horizon = future_action_window_size + 1` or the reverse, `past_action_window_size=0`, and `action_hidden_dim <- hidden_size`.
  - Every framework below reads `framework.action_model.action_horizon` and no longer reads `future_action_window_size`.
  - So a fresh YAML must provide `action_horizon` unless the training entry point also runs compat. All released YAMLs carry both keys (e.g. examples/simBenchmarks/Robocasa_365/train_files/starvla_qwenoft_robocasa365.yaml:21-22).
  - Dataclass defaults still use the legacy `future_action_window_size` (e.g. QwenOFT 8, QwenFast/M1 15) and no `action_horizon`.
- **Backbone.** `get_vlm_model` (modules/vlm/__init__.py:1-45) dispatches by substring of `framework.qwenvl.base_vlm`. All four frameworks are Qwen-family:
  - Qwen2.5-VL: `Qwen2_5_VLForConditionalGeneration`, `torch_dtype="auto"` (= bf16 from the checkpoint). Attention comes from `qwenvl.attn_implementation`; the wrapper default is "sdpa", it falls back to sdpa if flash_attn is missing, and every framework dataclass defaults to "flash_attention_2" (modules/vlm/QWen2_5.py:80-96).
  - Qwen3-VL: `Qwen3VLForConditionalGeneration`, `dtype=torch.bfloat16`, `ignore_mismatched_sizes=True` (QWen3.py:60-65).
  - Tokenizer `padding_side="left"` (QWen2_5.py:96, QWen3.py:66). The wrapper sets `model.config.hidden_size = text_config.hidden_size` (QWen2_5.py:104, QWen3.py:73).
- **Prompt.**
  - `build_qwenvl_inputs(images, instructions, solutions=None)` builds one user turn per sample: `[{"type":"image"} per view..., {"type":"text", prompt}]`, images before text (QWen2_5.py:248-265).
  - If `datasets.vla_data` contains `CoT_prompt`, the prompt becomes `CoT_prompt.replace("{instruction}", instruction)` (QWen2_5.py:253-257; same in QWen3.py:126-128).
  - `apply_chat_template(..., add_generation_prompt=True)` is applied even when an assistant solution is appended (QWen2_5.py:270). With a solution the text ends `...<|im_end|>\n<|im_start|>assistant\n`.
  - Images go through `process_vision_info` and then the HF processor with `padding=True` (QWen2_5.py:273-276), so Qwen smart-resize happens inside the processor.
- **Wrapper forward** runs under `torch.autocast("cuda", bf16)` (QWen3.py:81-94). Wrapper `generate` uses **fp16** autocast (QWen3.py:96-112). QwenFast bypasses it, see below.
- **Trainer.**
  - `_train_step` wraps `model.forward` in `torch.autocast("cuda", bf16)` (training/train_starvla.py:420).
  - The Accelerator uses a DeepSpeed plugin unless `STARVLA_DISABLE_DEEPSPEED=1` (training/train_starvla.py:50-51). Under DeepSpeed bf16, module params are bf16.
  - Inner `torch.autocast("cuda", dtype=torch.float32)` blocks used by OFT/Adapter/M1 are accepted on CUDA. They cast autocast-eligible ops (linear/matmul) to fp32, so heads compute matmuls in fp32 even with bf16 params. This must be copied for parity.
- **Inference image preprocessing.**
  - `to_pil_preserve` (deployment/model_server/tools/image_tools.py:64) converts numpy to PIL and does no resizing.
  - `resize_images(images, target_size=datasets.vla_data.obs_image_size)` (training/trainer_utils/trainer_tools.py:171-184) calls PIL `Image.resize(target_size)` recursively. target is (W,H) and resampling is the PIL default (BICUBIC in modern Pillow).
  - It is applied in OFT/Adapter/M1 `predict_action`, not in QwenFast (commented out, QwenFast.py:201-203), and never inside `forward` (the dataloader is assumed to resize).

#### 1. QwenFast (`framework/VLM4A/QwenFast.py`, registry "QwenFast", class `Qwenvl_Fast`)

- **Defaults** (QwenFast.py:47-81):
  - `qwenvl.base_vlm="./playground/Pretrained_models/Qwen3-VL-4B-Instruct-Action"`, `attn_implementation="flash_attention_2"`.
  - `action_model.{action_model_type:"FAST", action_dim:7, future_action_window_size:15, past_action_window_size:0}`.
  - Reads `action_model.action_horizon` and `action_model.action_dim` (QwenFast.py:119-123).
- **Backbone** must be an `-Action` checkpoint with 2048 added tokens `<robot_action_0..2047>`.
  - Token list: modules/vlm/tools/add_qwen_special_tokens/fast_tokens.txt, 2048 lines.
  - Id ranges are hard-coded per wrapper:
    - Qwen2.5 `[151665, 153712]` (QWen2_5.py:22-25), always set (QWen2_5.py:106-107).
    - Qwen3 `[151669, 153716]` (QWen3.py:21-24), set only if `"-Action" in model_id` (QWen3.py:76-79).
    - Qwen3.5 `[248077, 248077+2047]` (QWen3_5.py:29-31).
- **"Head".** `Fast_Action_Tokenizer` (modules/action_model/fast_ActionHeader.py:68-107) is an `nn.Module` with no parameters.
  - It loads `AutoProcessor.from_pretrained("playground/Pretrained_models/fast", trust_remote_code=True)` (fast_ActionHeader.py:71-76). The path is hard-coded; `get_action_model` ignores the config (fast_ActionHeader.py:110-121).
  - The transformers>=5 fallback `_load_fast_processor` (fast_ActionHeader.py:23-65) is defined but **never called**.
  - `time_horizon` and `action_dim` are overwritten from the config after construction (QwenFast.py:122-123).
- **Train** (QwenFast.py:149-176):
  1. `np.stack(actions)` and FAST-encode it: DCT, scale, BPE ids (fast_ActionHeader.py:78-83). The full dataset chunk is used, with no slicing to `action_horizon`.
  2. Map ids to the string `"<robot_action_{id}>"*` (QwenFast.py:265-271) and pass it as `solutions` (assistant turn).
  3. Labels (QWen2_5.py:278-297; QWen3.py:147-169):
     - Clone `input_ids`, set every position before the first token in the action-id range to -100, and leave the rest as targets. Targets include the trailing `<|im_end|>`, `\n`, and the spurious `<|im_start|>assistant\n` added by `add_generation_prompt=True`.
     - If no action token is found, the whole row is masked. A `RuntimeWarning(...)` object is built but not raised.
     - Pad ids are set to -100.
  4. Loss is the HF causal LM loss (`outputs.loss`, mean over unmasked tokens). It is replaced by 0.0 if None/NaN (QwenFast.py:172-174).
  5. No hidden-state reading.
- **Infer** (QwenFast.py:196-222):
  - Calls `self.qwen_vl_interface.model.generate(**inputs, max_length=2048)` directly under **bf16** autocast, skipping the wrapper's fp16 `generate`. Decoding follows the checkpoint's `generation_config.json` (sampling/top-k/repetition_penalty, if present, apply). This is a parity risk: check the base_vlm dir.
  - All generated ids in the action range are kept in order (QwenFast.py:224-246), including the prompt. The prompt has none, so this is safe. The offset `act_min` is subtracted and the result goes to `fast_tokenizer.decode`.
  - An empty generation gives `None` passed to decode (QwenFast.py:256-258).
  - Images are not resized.
- **State:** none. **Nondeterminism:** generation config only. Training is deterministic apart from data.

#### 2. QwenOFT (`framework/VLM4A/QwenOFT.py`, registry "QwenOFT", class `Qwenvl_OFT`)

- **Defaults** (QwenOFT.py:65-101): `base_vlm=".../Qwen3-VL-4B-Instruct-Action"`, `flash_attention_2`, `action_model.{action_model_type:"MLP", action_dim:7, action_hidden_dim:2560, future_action_window_size:8, past_action_window_size:0}`.
  - `action_hidden_dim` is **overwritten** by the VLM `hidden_size` at runtime (QwenOFT.py:134).
  - The chunk is `action_horizon` (QwenOFT.py:141-142).
  - The `-Action` vocab is not needed: OFT uses the emoji placeholder. But released configs use `-Action`, which changes the embedding size and therefore the checkpoint shapes.
- **Action tokens.**
  - `self.action_token="🔍"`, with its id = first id of `tokenizer("🔍", add_special_tokens=False)` (QwenOFT.py:145-146). It is assumed to be one token, and repeats are assumed not to merge under BPE (comment at QwenOFT.py:190).
  - The instruction becomes `instr + f" Please predict the next {chunk_len} robot actions: <action>{'🔍'*chunk_len}<action>."` (QwenOFT.py:188-192). Here `<action>` is literal text, not a special token.
- **State (optional).**
  - Used if `"state" in examples[0]`: the instruction is first rewritten to `f"{instr} [STATE] {bins} [ACTION]"`.
  - `bins` = `np.digitize(state[0], linspace(-1,1,257)[:-1]) - 1` (256 bins, values outside [-1,1] give -1 or 255, space separated) (share_tools.py:534-559; QwenOFT.py:178-185).
  - The OFT suffix is appended after it.
- **Features read:** `hidden_states[-1]` (final layer, post final RMSNorm in HF Qwen) at the positions of the **last `chunk_len`** occurrences of the 🔍 id.
  - Implementation: `topk` of masked positions, then `sort`, then `gather` (QwenOFT.py:295-347). Shape [B, chunk, H].
  - It raises if a row has fewer than `chunk_len` placeholders (QwenOFT.py:326-332).
- **Head:** `L1RegressionActionHead` (modules/action_model/MLP_ActionHeader.py:60-88), built by `get_action_model` (MLP_ActionHeader.py:91-115).
  - Layout: `MLPResNet(num_blocks=2, input=H, hidden=2H, out=action_dim)`, i.e. LN, Linear(H→2H), ReLU, then 2 blocks [LN, Linear(2H→2H), ReLU, + residual], then LN, Linear(2H→A) (MLP_ActionHeader.py:12-57).
  - Applied per token after reshaping to [B·chunk, H]. Each token is decoded independently (no cross-token mixing in the head). PyTorch default init.
  - Ported from OpenVLA-OFT.
- **Loss:** `masked_l1_loss` (QwenOFT.py:40-51).
  - `mean(|pred - target|)`, where `target = actions[:, -action_horizon:]` (QwenOFT.py:216-219).
  - Optional `action_mask` per example (all examples or none, QwenOFT.py:175-177) gives `sum(err*mask)/sum(mask)`.
  - Head and loss run under `autocast(float32)` (QwenOFT.py:207-226).
- **Infer:** same path plus `resize_images(obs_image_size)` (QwenOFT.py:260-262). Single forward, deterministic.

#### 3. QwenAdapter (`framework/VLM4A/QwenAdapter.py`, registry "QwenAdapter", class `Qwen_Adapter`; head ported from VLA-Adapter)

- **Defaults** (QwenAdapter.py:80-123):
  - `qwenvl.{base_vlm: ".../Qwen3-VL-4B-Instruct-Action", attn_implementation: "flash_attention_2", vl_hidden_dim: 2048}`.
  - `action_model.{action_model_type:"VLA_Adapter", phase:"Training", action_query_num:64, num_actions_chunk:16, action_dim:7, hidden_dim:2048, use_pro_version:True, use_proprio:False, state_dim:14}`.
  - `vl_hidden_dim` is overwritten by the VLM hidden_size (QwenAdapter.py:156). The **head's `hidden_dim` is not overwritten**, and it must equal `vl_hidden_dim` (see the head notes). The comment "Qwen3-VL-4B = 2048" is wrong: 4B is 2560, 2B is 2048.
  - The chunk is `num_actions_chunk`, not `action_horizon` (QwenAdapter.py:167-169). `phase` is passed to the head but unused.
  - The comment says only Qwen2.5 is supported ("@ PR 60", QwenAdapter.py:72). The image-token id is imported from QWen3 (151655, QwenAdapter.py:31), which is the same for Qwen2.5/3 but wrong for Qwen3.5 (248056, QWen3_5.py:24).
- **Extra params:**
  - `action_query` `nn.Parameter(randn(N=64, H))`, re-initialised to `normal(0, 0.02)` (QwenAdapter.py:159-161, 177).
  - Optional `ProprioProjector`: Linear(state_dim→H), GELU, Linear(H→H) (QwenAdapter.py:50-69, 170-176).
- **Placeholders and injection.**
  - The instruction gets `f" Please predict the next {chunk_len} robot actions: <action>{'🔍'*64}<action>."` (QwenAdapter.py:200-203). This is N=action_query_num placeholders, not chunk_len.
  - Positions are found per sample in a Python loop and used only if count == N exactly; otherwise the row is silently left un-injected and gathers from position 0 (QwenAdapter.py:218-227).
  - A forward hook on `model.model.get_input_embeddings()` overwrites the embedding output at those positions **in place** with `action_query` cast to the embedding dtype (QwenAdapter.py:229-259). Image features are scattered later by HF, at other positions.
- **Features read: all `hidden_states[0:]`** (embeddings + every layer; L+1 tensors).
  - "Vision" span per layer:
    - `get_image_token_counts` (QwenAdapter.py:36-47) computes `last = cumsum(ids==IMG).argmax` (last image token) and `first = cumsum(...).argmin`.
    - `argmin` of a non-decreasing cumsum is the **first position 0**, not the first image token (bug). So "vision" = `layer_hidden[:, 0 : last_img+1]`: left padding, system prompt, `<|vision_start|>`, all image tokens.
    - It is padded to `max_patch_len` across the batch by clamping indices and then zero-filled (QwenAdapter.py:268-302).
    - Text after the image is excluded. That includes the instruction itself, so the language reaches the head only through the action-query hidden states.
  - "Action" = hidden at the N placeholder positions. The two parts are concatenated to [B, L+1, max_patch_len+N, H] (QwenAdapter.py:312-332).
- **Head:** `VLA_Adapter_L1RegressionActionHead` (modules/action_model/VLA_AdapterHeader.py:13-96).
  - **Head input is observation-independent:**
    - `x = zeros(B, A*chunk, hidden).reshape(B, chunk, A*hidden) + action_chunk_embeddings` (param [chunk, A*hidden], normal 0.02) (VLA_AdapterHeader.py:39-40, 74-84).
    - `MLPResNet.layer_norm1/fc1` take `input_dim = vl_hidden_dim*A` (VLA_AdapterHeader.py:42-48, 105-106), hence the `hidden_dim == vl_hidden_dim` constraint.
  - **Depth:** 24 blocks, width `hidden_dim`, 8 heads. Block i (0-based) conditions on VLM layer `idx=i+1`: `h_t[:, i+1]` (vision span) and `h_a[:, i+1]` (action queries). They are None if the backbone has ≤ i+1 entries (VLA_AdapterHeader.py:119-140).
  - **Pro block** (`use_pro_version=True`, VLA_AdapterHeader.py:274-383):
    - Separate K/V projections for self, adapter (= [h_a ; proprio]) and task (vision).
    - RoPE on q/k_self (positions 0..T-1, T=chunk) and on adapter keys and task keys (each from position 0).
    - The RoPE is **inconsistent**: `rotate_half` is interleaved (`x[...,::2]`, `x[...,1::2]`) while cos/sin are `cat([freqs,freqs])` (half-split) (VLA_AdapterHeader.py:143-169). Copy as-is.
    - The task (vision) logits are multiplied by `tanh(gating_factor)` (init 0). The **score** is scaled, not masked, so at init the vision keys get logit 0 and still take softmax mass.
    - One softmax over the concatenation [self | adapter | task] with scale 1/sqrt(head_dim). Then o_proj, and `x = FFN(o + x)` where FFN = LN, Linear, ReLU (no outer residual around the FFN).
  - **Non-pro block** (VLA_AdapterHeader.py:172-271): shared q/k/v projections for all streams, no RoPE, and the gate multiplies the **adapter** logits instead of the task logits.
  - Zero-filled vision padding rows are **not masked**. They contribute key = bias, so outputs depend on batch composition (max_patch_len) and left padding. Bit-parity needs identical batching and padding.
  - Final: LN, Linear(hidden→A), giving [B, chunk, A].
- **Dtype:** `self.action_model = self.action_model.to(dtype=hidden.dtype)` is called every forward (QwenAdapter.py:342-344), so the head params are cast to bf16 in place. In training the head runs under the trainer's bf16 autocast. At inference it runs under `autocast(float32)` with bf16 params (QwenAdapter.py:536-546), which is a train/infer precision mismatch.
- **Loss:** `nn.L1Loss()(pred, stack(gt_actions))` over the whole gt chunk (QwenAdapter.py:352-356). There is no slicing and no mask, and gt length must equal num_actions_chunk.
- **State:** used only if `"state"` is in the example and `use_proprio`. `state.squeeze(1)` goes to the projector and is appended as one extra adapter token (QwenAdapter.py:333-339).
- **Infer:** identical, plus `resize_images` (QwenAdapter.py:387-389). Deterministic.
- **Copy-paste:** the entire hook and feature-extraction block is duplicated verbatim between forward (QwenAdapter.py:211-339) and predict_action (QwenAdapter.py:402-531).

#### 4. InternVLA-M1 (`framework/VLM4A/M1.py`, registry **"InternVLA-M1"**, class `InternVLA_M1`; the repo was originally forked from this, README.md:431)

- **Defaults** (M1.py:45-97):
  - `qwenvl.base_vlm=".../Qwen3-VL-4B-Instruct"` (no -Action), flash_attention_2.
  - `dino.dino_backbone="dinov2_vits14"`.
  - `layer_qformer.{qformer_start_layer:20, qformer_end_layer:36, num_query_tokens:64, input_dim:2048, ouptput_dim:768}`. The key really is spelled `ouptput_dim`. `input_dim` is not auto-set and must equal the VLM hidden size (2560 for Qwen3-VL-4B, 2048 for Qwen2.5-VL-3B).
  - `action_model.{action_model_type:"DiT-B", action_dim:7, future_action_window_size:15, past_action_window_size:0, repeated_diffusion_steps:4}`.
  - It also reads `action_model.action_hidden_dim` (stored only, DiTActionHeader.py:122, unused by the net) and `action_horizon`.
- **Extras:**
  - `DINOv2BackBone` (modules/dino_model/dino.py:26-120) is loaded via `torch.hub.load("facebookresearch/dinov2", name)`, which needs internet. The fallback is a local `$TORCH_HOME/hub/facebookresearch_dinov2_main` plus `{name}_pretrain.pth` (dino.py:42-57).
  - Patch-token dims: vits14 384, vitb14 768, vitl14 1024, vitg14 1408 (dino.py:58-67).
  - DINO preprocessing: torchvision `Resize((224,224))` (bilinear, antialias on PIL), `ToTensor`, ImageNet normalisation (dino.py:68-74). It runs per view in a ThreadPoolExecutor; `map` preserves order (dino.py:105-112).
  - Output `forward_features(...)["x_norm_patchtokens"]` has shape [B·V, 256, C] (dino.py:88).
  - `dino_pro` = Linear(C → VLM hidden) (M1.py:135-137). `dino_transforms.py` is unused.
- **Features:**
  - `hidden_states[start:end]`, i.e. indices 20..35 (16 tensors; index 0 = embeddings, so these are the outputs of decoder layers 20..35 counted 1-based) over the **full sequence**: left pads, system prompt, image tokens and text, with no mask.
  - Each layer is concatenated with the projected DINO tokens [B, V·256, H] (M1.py:196-206).
- **Projector:** `LayerwiseQFormer` (modules/projector/QFormer.py:49-105), built by `get_layerwise_qformer(num_heads=8)` (QFormer.py:149-182).
  - Stack all layers, apply one shared `proj` Linear(input_dim→768), unbind.
  - `query_tokens` = `randn(64, 768)` with no scaling.
  - Run 16 sequential `CrossAttentionBlock`s, one per layer: `q = LN(query)`; `nn.MultiheadAttention(768, 8, dropout=0.1, batch_first)` with K/V = raw projected features (no LN); residual; then `query + Dropout(0.1)(MLP(LN(query)))`, MLP = Linear 768→3072, GELU, Linear (QFormer.py:5-46).
  - `encoder_attention_mask` is never passed by M1. Its documented semantics ("1=keep") are also inverted relative to `key_padding_mask` (QFormer.py:38-43).
  - `scale_hook` is dead code that reads `config.vla.*` (QFormer.py:107-143).
  - Output is [B, 64, 768].
- **Head:** `ActionModel` (modules/action_model/DiTActionHeader.py:66-194), from the CogACT DiT (DiT_modules/models.py:172-293).
  - Presets: DiT-S (6, 384, 4 heads), **DiT-B (12, 768, 12 heads)**, DiT-L (24, 1024, 16) (DiTActionHeader.py:22-62). The token width comes from the preset, so the QFormer output must be 768 for DiT-B and `n_conditon_token` is fixed at 64. `num_query_tokens` must therefore be 64.
  - **In-context conditioning, no adaLN:**
    - `x_embedder` Linear(A→D) on the noisy actions.
    - `t_embedder`: sinusoidal(256) with cos first, then MLP D-SiLU-D (models.py:31-69).
    - `z_embedder` Linear(D→D) with CFG dropout (`class_dropout_prob=0.1`). Per sample, `torch.rand < 0.1` replaces the whole condition with the learned `uncondition` [64, D] when `self.training` (models.py:72-104).
    - Build `c = t[:,None] + z`, form the sequence `[c (64) ; x (T)]`, and add a learned positional embedding `scale*randn(64+T, D)` (models.py:216-223, 259-276).
    - 12 timm `Attention` + `Mlp(GELU tanh)` pre-LN blocks (LN without affine, eps 1e-6) (models.py:136-153). Final LN and a zero-initialised Linear. Output is the last T tokens.
  - **Init:** xavier_uniform on all Linear layers, normal(0.02) for the embedders, zero for the final layer (models.py:229-257).
  - `DiTCrossAttn` / `DiTBlockCrossAttn` (models.py:299-554) is **unused** anywhere in the repo.
  - **Diffusion:**
    - `create_diffusion(timestep_respacing="", noise_schedule="squaredcos_cap_v2", diffusion_steps=100, sigma_small=True, learn_sigma=False)` (DiTActionHeader.py:108-114; action_model/__init__.py:10-40) gives eps prediction, FIXED_SMALL variance and MSE.
    - Betas come from `betas_for_alpha_bar(cos((t+0.008)/1.008·π/2)^2)` with max_beta 0.999, in float64 (DiT_modules/gaussian_diffusion.py:112-137, 156).
    - Coefficients are gathered as `from_numpy(float64)[t].float()` (gaussian_diffusion.py:828-840).
  - **Train** (M1.py:211-231):
    - Under `autocast(float32)`: `actions[:, -action_horizon:]`, and both actions and condition are `.repeat(repeated_diffusion_steps=4, 1, 1)`. This tiles the batch, so per-sample noise and timesteps differ across copies.
    - `noise = randn_like`, `t = randint(0, 100, (4B,))`, `x_t = q_sample`, then `eps_pred = net(x_t, t, cond)`.
    - Loss = `((eps_pred - noise)**2).mean()` (DiTActionHeader.py:146-175).
    - **RNG order per step:** QFormer dropout masks, then `randn_like` noise, then `randint` t, then `rand` for CFG drop (inside net.forward), then timm attention dropout (0 here).
  - **Infer** (M1.py:236-364):
    - Defaults: `cfg_scale=1.5`, `use_ddim=True`, `num_ddim_steps=5`.
    - Instructions are **lower-cased at inference only** (M1.py:277), and images go through `resize_images(obs_image_size)` (M1.py:274-276).
    - VLM, DINO, QFormer and **sampling all run under bf16 autocast** (M1.py:282-364).
    - Noise is `randn(B, action_horizon, A)` cast to the net dtype.
    - **CFG:** noise is duplicated and `z=[cond ; uncondition]`, then `forward_with_cfg` runs. It takes the first half of x and duplicates it, then computes `eps = uncond + s·(cond-uncond)` and applies it to both halves (models.py:278-293).
    - **DDIM:**
      - The respaced schedule is `"ddim5"`, i.e. `{0,20,40,60,80}`, so the first step starts at t=80, not 99 (DiT_modules/respace.py:31-39).
      - `_WrappedModel` maps respaced indices to the original t (respace.py:109-121).
      - Each step calls `ddim_sample` with `eta=0` and `clip_denoised=False`, but it still calls `th.randn_like(x)` (multiplied by sigma=0), which **consumes RNG** every step (gaussian_diffusion.py:504-540, 614-660).
      - The DDIM object is created lazily and **cached**: a later call with a different `num_ddim_steps` silently reuses the old one (M1.py:344-346).
      - `use_ddim=False` gives an undefined `samples` and a crash.
    - The CFG half is dropped (M1.py:358-359).
  - `chat_with_M1` (M1.py:366-413) is VQA via `model.generate`.
- **State:** none.
- **Unused here:** `DiT_modules/timestep_sampler.py` (only uniform/loss-aware samplers; never imported). `diffusion_utils.py` is used only by the VLB loss terms, which are not used.

#### 5. Other modules in scope

- `action_model/spike_action_model_multitimestep.py` (snntorch LIF SNN MLP heads, FiLM/GRU state modulators):
  - **Not imported by any .py in the repo.**
  - It is referenced only by examples/modelExtensions/NeuralVLA/NeuroVLA_cotrain_custom.yaml:9 (`framework.name: spikevla_xiaonaoM`), a framework that does not exist in this commit. It is dead code.
- `tools.py`:
  - `Registry`: re-registering the same key silently overwrites (tools.py:136-164). `FRAMEWORK_REGISTRY` is the global registry.
  - `has_flash_attn` returns true if `torch_npu` or `flash_attn` imports (tools.py:1-17).
  - `auto_get_trainable_modules` collapses fully-trainable subtrees to their parent name (tools.py:56-98). `FrameworkTools` handles un-normalisation:
    - clip to [-1,1];
    - **gripper channel 6 binarised `<0.5 → 0 else 1`** (after the clip, so -1..0.5 → 0);
    - masked dims mapped with `0.5(x+1)(q99-q01)+q01` (tools.py:246-278).
  - `CrossAttention(d_model, d_hidden, nhead=8, kv_dim=2048)`: manual softmax attention, out_proj, dropout, `LN(q + out)` (post-norm) (tools.py:294-355).
  - `preprocess_images(target_size, mode)`: BICUBIC resize to width=target with height rounded to a multiple of 14, center crop ("crop") or white pad ("pad"), and white-pad to the batch max on mismatch (tools.py:358-450).
  - These two are used by **ABot_M0** (VGGT branch, framework/VLM4A/ABot_M0.py:31), not by the four frameworks here.
- `vlm/tools/add_qwen_special_tokens/add_special_tokens_to_qwen.py`:
  - CLI that loads **Qwen3VLForConditionalGeneration** (bf16, FA2, cuda) despite its "Qwen2.5" docs (add_special_tokens_to_qwen.py:180-185).
  - Adds tokens from `fast_tokens.txt` (`<robot_action_0>`…`<robot_action_2047>`, 2048 tokens) as `additional_special_tokens`.
  - `resize_token_embeddings(old_embed_size + added)` appends the new rows **after the existing (reserved-padded) embedding rows**.
  - New rows are initialised with avg/zero/normal(0.02); the README uses `--init-strategy normal` (add_special_tokens_to_qwen.py:20-83).
  - It saves the model, tokenizer, processor and `added_custom_token_id_map.json`.
  - The hard-coded `_ACTION_TOKEN_MIN/MAX` in the wrappers assume this exact procedure on a specific base checkpoint. Exact embedding rows of released `-Action` checkpoints must be taken from their published weights; regenerating with `normal` init is random.
  - **Relied on by QwenFast only** (label masking + decode).
  - QwenOFT/QwenAdapter use the plain "🔍" token but default to `-Action` checkpoints, so the vocab size and lm_head/embedding shapes come from the -Action model.
  - The script calls `start_debugpy_once()` unconditionally in `__main__` (add_special_tokens_to_qwen.py:230-232), so it blocks waiting for a debugger.

#### 6. Copy-paste vs real differences (within this group)

- **Common:**
  - Qwen loading and the chat template are shared through the VLM wrapper.
  - The OFT and Adapter prompt suffix is the same string template, but N differs: chunk_len for OFT, action_query_num for Adapter.
  - The `"🔍"` placeholder trick is copied between OFT and Adapter.
  - `to_pil_preserve` + `resize_images` inference preamble is copied (OFT/Adapter/M1).
  - Trailing `__main__` smoke tests and debugpy on `DEBUGPY_ENABLE=1` (QwenFast.py:289-294, fast_ActionHeader.py:136-139) are noise.
- **Real differences:**
  - FAST trains with LM CE over generated tokens.
  - OFT does a last-layer gather at the placeholders and a per-token MLP L1.
  - Adapter: embedding-hook query injection, all-layer vision-span and query features, a 24-block cross-attention MLP head, L1.
  - M1: layers 20-35 full-sequence features + DINO, a layer-wise QFormer, an in-context DiT-B eps-diffusion with CFG/DDIM.
  - Chunk key: FAST/OFT/M1 use `action_horizon`; Adapter uses `num_actions_chunk`.
  - Only M1 lowercases instructions (inference only). Only OFT supports text-discretised state. Only Adapter supports proprio via a projector token.
- **Env vars here:** `DEBUGPY_ENABLE` (debug only) and `STARVLA_DISABLE_DEEPSPEED` (trainer). There are no USE_CANONICAL_FORWARD-style switches in these four files.

#### 7. Bit-parity checklist (this group)

1. Left padding and batch composition change hidden states via position ids; Adapter additionally depends on `max_patch_len` and unmasked zero rows. M1's QFormer sees padded tokens unmasked.
2. Autocast regions:
   - VLM: bf16. OFT head: fp32. Adapter head: bf16 params, bf16 training / fp32-autocast inference. M1 DiT: fp32 in training, bf16 in inference.
   - The trainer wraps everything in bf16 autocast, and DeepSpeed bf16 holds the params.
3. RNG consumption:
   - M1 training: QFormer dropout, then noise, then t, then CFG rand.
   - M1 inference: one `randn` initial noise plus one `randn_like` per DDIM step even with eta=0.
   - QFormer dropout is active in train mode only.
4. Quirks to replicate:
   - Adapter `argmin` start=0, the interleaved/half-split RoPE mismatch, score-multiplicative gating, and the in-place embedding hook.
   - Qwen labels include the trailing `<|im_start|>assistant\n`.
   - OFT takes the *last* chunk_len placeholders.
   - M1 lowercases at inference only; DDIM5 = {0,20,40,60,80}; the DDIM cache is lazy.
5. Generation (QwenFast) depends on the checkpoint's `generation_config.json` and bf16 autocast around HF `generate`.
6. timm `Attention` may use fused SDPA depending on the timm version and `TIMM_FUSED_ATTN`, which changes M1 DiT numerics. Pin timm.

### Appendix: framework.name / base_vlm in shipped YAMLs

```
framework.name | base_vlm | yaml
QwenDiscreteDiffusion | ./playground/Pretrained_models/Qwen2.5-VL-3B-Instruct | starVLA/config/training/starvla_train_discrete_diffusion.yaml
QwenPI | ./playground/Pretrained_models/Qwen2.5-VL-3B-Instruct | starVLA/config/training/starvla_cotrain_oxe.yaml
QwenDiscreteDiffusion | ./playground/Pretrained_models/Qwen2.5-VL-3B-Instruct-Action | starVLA/config/training/starvla_train_discrete_diffusion_real.yaml
QwenGR00T | ./playground/Pretrained_models/Qwen2.5-VL-3B-Instruct | starVLA/config/training/starvla_cotrain_libero.yaml
QwenAdapter | ./playground/Pretrained_models/Qwen2.5-VL-3B-Instruct-Action | starVLA/config/training/starvla_train_adapter.yaml
<<TODO_FRAMEWORK>> | ./playground/Pretrained_models/Qwen3-VL-4B-Instruct | docs/agent_skills/integrate-starvla-dataset/assets/templates/training_config.yaml
QwenGR00T | ./playground/Pretrained_models/Qwen2.5-VL-3B-Instruct-Action | examples/modelExtensions/CoTrainVLM/train_files/starvla_cotrain_libero.yaml
spikevla_xiaonaoM | /workspace/model/models--Qwen--Qwen2.5-VL-3B-Instruct/snapshots/66285546d2b821cf421d4f5eb2576359d3770cd3 | examples/modelExtensions/NeuralVLA/NeuroVLA_cotrain_custom.yaml
MiniCPMRobotManip | openbmb/MiniCPM-RobotManip | examples/modelExtensions/MiniCPM-RobotManip/train_files/minicpm_robotmanip_libero.yaml
QwenGR00T | ./playground/Pretrained_models/Qwen2.5-VL-3B-Instruct | examples/simBenchmarks/Behavior/starvla_cotrain_behavior.yaml
QwenGR00T | ./playground/Pretrained_models/Qwen3-VL-4B-Instruct | examples/simBenchmarks/LIBERO/train_files/starvla_cotrain_libero.yaml
QwenGR00T | ./playground/Pretrained_models/Qwen2.5-VL-3B-Instruct | examples/simBenchmarks/SimplerEnv/train_files/starvla_cotrain_oxe.yaml
QwenOFT | ./playground/Pretrained_models/Qwen3-VL-4B-Instruct | examples/simBenchmarks/DOMINO/train_files/starvla_train_domino.yaml
QwenGR00T | ./playground/Pretrained_models/Qwen2.5-VL-3B-Instruct | examples/simBenchmarks/Robocasa_tabletop/train_files/starvla_cotrain_robocasa_gr1.yaml
QwenOFT | Qwen/Qwen3-VL-4B-Instruct | examples/simBenchmarks/RoboDojo/train_files/starvla_robodojo_v21_qwenoft_h50_q99.yaml
QwenPI_v3 | Qwen/Qwen3-VL-4B-Instruct | examples/simBenchmarks/RoboDojo/train_files/starvla_robodojo_v21_qwenpi_v3_h50_q99.yaml
QwenGR00T | Qwen/Qwen3-VL-4B-Instruct | examples/simBenchmarks/RoboDojo/train_files/starvla_robodojo_v21_qwengroot_h50_q99.yaml
QwenPI_v3 | ./playground/Pretrained_models/Qwen2.5-VL-3B-Instruct | examples/simBenchmarks/MetaWorld/train_files/starvla_qwenpiv3_metaworld_mt50.yaml
EvoCosmosGR00T | Cosmos-Predict2-2B-Video2World-config-f50c09f5 | examples/simBenchmarks/EvoDexBench/train_files/dual15_cosmos_h8_mean_q99.yaml
QwenOFT | Qwen/Qwen3-VL-4B-Instruct | examples/simBenchmarks/EvoDexBench/train_files/single15_qwenoft_h50_q99.yaml
QwenOFT | Qwen/Qwen3-VL-4B-Instruct | examples/simBenchmarks/EvoDexBench/train_files/dual15_qwenoft_h50_q99.yaml
EvoCosmosGR00T | Cosmos-Predict2-2B-Video2World-config-f50c09f5 | examples/simBenchmarks/EvoDexBench/train_files/single15_cosmos_h8_mean_q99.yaml
QwenOFT | ./playground/Pretrained_models/Qwen3-VL-4B-Instruct-Action | examples/simBenchmarks/Robocasa_365/train_files/starvla_qwenoft_robocasa365.yaml
QwenGR00T | ./playground/Pretrained_models/Qwen2.5-VL-3B-Instruct | examples/simBenchmarks/VLA-Arena/train_files/starvla_cotrain_vla_arena.yaml
QwenPI | ./playground/Pretrained_models/Qwen2.5-VL-3B-Instruct-Action | examples/simBenchmarks/calvin/train_files/starvla_train_calvin.yaml
QwenOFT | ./playground/Pretrained_models/Qwen2.5-VL-3B-Instruct | examples/simBenchmarks/Robotwin/train_files/starvla_cotrain_robotwin.yaml
QwenOFT | ./playground/Pretrained_models/Qwen2.5-VL-3B-Instruct | examples/simBenchmarks/Robotwin/train_files/starvla_train_arx.yaml
QwenOFT | ./playground/Pretrained_models/Qwen3-VL-4B-Instruct | examples/simBenchmarks/Robotwin/train_files/starvla_cotrain_robotwin_abs.yaml
QwenOFT | /project/vonneumann1/UMI_data/models/Qwen3-VL-4B-Instruct-Action | examples/human2robots/UMI4Pretraining/train_files/starvla_dexwild_smoke.yaml
QwenOFT | ./playground/Pretrained_models/Qwen3.5-0.8B | examples/realRobots/UnitreeG1_WholeBody/step2_training/train_files/starvla_qwenoft_g1_sonic.yaml
QwenOFT | ./playground/Pretrained_models/Qwen3.5-0.8B | examples/realRobots/RoboChallenge_table30v2/train_files/starvla_qwenoft_robochallenge_table30v2.yaml
QwenGR00T | ./playground/Pretrained_models/Qwen2.5-VL-3B-Instruct | examples/realRobots/Franka/train_files/starvla_cotrain_franka_single.yaml
QwenGR00T | ./playground/Pretrained_models/Qwen2.5-VL-3B-Instruct | examples/realRobots/Franka/train_files/starvla_cotrain_franka_dual.yaml
EgoVLA | `base_vlm` | examples/realRobots/EgoVLA/train_files/starvla_egovla.yaml
```
