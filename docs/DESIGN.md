# wam-future 训练框架设计（v0 草案）

> 日期：2026-11-05 · 状态：草案，待团队评审
> 依据：对 ~35 个开源 action model repo 的代码 + issue 调研，详细笔记见 `docs/survey/`：
> `vla_frameworks.md`（LeRobot/openpi/GR00T/StarVLA/Dexbotic/VLA Foundry/LingBot-VLA/OpenVLA）、
> `lab_vla_and_rl.md`（InternVLA/X-VLA/RDT/wall-x/Galaxea/MolmoAct/Being-H/Xiaomi + RLinf/SimpleVLA-RL）、
> `wam_repos.md`（OpenWAM×2/FastWAM/LingBot-VA/DreamZero/Cosmos Policy/GigaWorld/Motus/GE-Act/UVA/UWM/VPP/Faster-WAM 等）、
> `infra.md`（数据格式、视频 DiT 训练 infra、评测 harness、配置与复现）。
> 包名 `openram`（2026-11-28 由占位名 `actionkit` 改定）。

---

## 0. 定位：我们要的是什么样的 repo

**科研目标**：回答 "future prediction 对 action 的帮助，来自训练时塑造的 representation，还是测试时的 imagination"，并且在 ID / OOD 两种条件下都给出可信结论。

这决定了框架的第一优先级不是 "支持最多模型"，而是：

1. **消融是一等公民**：架构、可见性 mask、每流 timestep、推理 schedule、测试时对 future 的干预，全部是有类型、可枚举、有单测的配置项。
2. **结果可信**：没有静默 fallback、没有隐藏默认值、训练/评测/部署走同一套代码，评测有统计显著性。
3. **能扩到预训练规模**：同一套代码从单卡 tiny 消融到多机 14B 预训练。

调研中最反复出现的教训：**现有 repo 的结论之所以互相矛盾，很大一部分是实现差异，不是科学差异**。例如：

- Faster-WAM 声称的 "测试时 future conditioning" 在代码里其实是 **pure-noise future 槽位过一遍**（`jointwam.py:264-430`），并没有生成未来；其自己的消融显示多去噪反而 OOD 下降（73.6 → 68.3）。
- "测试时删 future" 只有当训练时 action 本来就看不到 future 才是 in-distribution；否则（如 Efficient-WAM 86.7→65.8）是混淆的。
- OpenWAM-Official 部署默认开 velocity cache + compile；LingBot-VA 代码里步数 25/50 而论文 3/10；FastWAM 的 `sigma_shift` 覆盖会同时改两条流。
- RoboTwin 各论文里 395 行报告数字只有 31 行可互相比较（vla-eval 统计）。

所以：**框架本身就是实验仪器，仪器的正确性优先于功能数量。**

---

## 1. 设计原则（每条都对应调研中踩过的坑）

| # | 原则 | 反例（来自调研） |
|---|---|---|
| P1 | **Fail loudly**：严格 config schema（未知 key 报错、每个字段必须被消费）、checkpoint 加载断言 100% key 覆盖、取样失败直接报错不换样本 | Cosmos Policy 静默跳过预训练权重（疑似 RoboCasa 42% vs 67%）；GR00T/StarVLA 死配置项；StarVLA/Dexbotic 失败样本随机替换；AlphaBrain 把 loss>100 置零 |
| P2 | **一个事实只有一份代码**：normalize、图像预处理、mask 生成、schedule 在 train/eval/serve 共用同一实现 | wall-x #113 两套 normalize 导致 eval NaN；OpenWAM #13 BGR/RGB 两个 loader 不一致 |
| P3 | **mask 是 batch 的一等字段**：`is_pad`、`action_dim_mask`、`has_action`、`has_video` 必须进 loss 和 attention，且有断言 | openpi / LeRobot pi0 / LingBot-VLA 在 padding 上算 loss；OpenWAM / Motus padding token 在 attention 里可见 |
| P4 | **没有隐藏默认**：所有推理加速（cache、step skip、compile、CFG）显式配置，并写进每条评测结果 JSON | OpenWAM deploy velocity cache、DreamZero cos>0.95 跳步 |
| P5 | **Checkpoint 自包含**：权重 + 解析后 config + processor（norm stats、action spec、相机顺序、VAE/text encoder id）+ provenance（git sha、数据指纹） | openpi 从 model type 推 norm 类型导致发布 ckpt 坏掉（#849）；LingBot-VLA ckpt 不含 norm stats |
| P6 | **真正的 resume**：模型/优化器/调度器/EMA/dataloader 位置/每 rank RNG 全部保存，测试断言 resume 后 loss bitwise 一致 | InternVLA-M1、X-VLA、StarVLA、OpenVLA 只存权重；openpi 不存数据位置；Being-H 跨实验复用 RNG 文件 |
| P7 | **随机性按 rank 正确派生**：数据 shuffle 全局一致、噪声/timestep 每 rank 不同 | DreamZero 每 rank 同 shuffle seed 导致 batch 重复（#91）；LeRobot 疑似全 rank 同 seed |
| P8 | **评测协议是命名的、可复现的、带统计的** | GR00T LIBERO 跑 200 而非 500 episode；SimplerEnv 打分口径不一 |
| P9 | **只 vendor Apache/MIT 代码**：AGPL / 非商用 / 带附加条款的只借鉴思路 | Stanford OpenWAM（AGPL）、GE-Act / Flash-WAM / Galaxea（非商用）、StarVLA / AlphaBrain（附加署名条款） |

---

## 2. 整体架构

```
openram/
├── data/            # 原始 episode → 训练样本
│   ├── store/       #   LeRobot-v3 布局 reader（自写；整数帧索引；元数据校验）
│   ├── embodiment/  #   具名槽位 action/state spec + dim mask + 控制频率
│   ├── window.py    #   采样窗口：obs/history/future 帧、action chunk、各类 mask
│   ├── mixture.py   #   mix_ratio × len^α 加权；确定性全局 sampler（seed, epoch, offset）
│   └── cache/       #   text-embedding cache（默认开）、版本化 VAE latent cache（可选）
├── processors/      # 可序列化 pipeline（normalize / resize / tile / 时间重采样），存进 ckpt
├── model/
│   ├── streams/     #   VideoStream(Wan2.2-5B, Wan2.1-14B, Cosmos…), ActionStream(ActionDiT), VLMStream(可选)
│   ├── block.py     #   统一 block 协议：prepare / pre_attn / post_attn / finalize
│   ├── compose/     #   single(vanilla|moe) / dual(joint_self|cross|cross_detached|idm) / tri
│   └── visibility/  #   声明式可见性规格 → FlexAttention BlockMask（训练）/ 剪枝后的推理图
├── flow/            # FlowConvention、每流 time sampler、loss 权重、solver、2-D 推理 schedule
├── interventions/   # ★ 测试时 future 干预（本项目的核心实验仪器）
├── train/           # Trainer + Strategy(DDP|FSDP2|HSDP) + EMA + DCP checkpoint + 指标/MFU
├── policy/          # 统一 Policy 接口（eval / serve / RL 共用）
├── serve/           # websocket + msgpack，capability 握手，RTC / async
├── eval/            # 适配 vla-evaluation-harness；协议 preset；统计检验；结果 ledger
├── probes/          # 表征分析：linear probe、干预敏感度、attention 归因
└── recipes/         # 类型化 Python 配方（= 实验定义），tyro 做叶子覆盖
tests/               # 见 §9
docs/                # 本文档 + survey/
```

依赖方向严格单向：`data → processors → model/flow → policy → train/serve/eval`；`interventions` 和 `probes` 只依赖 `policy` 接口。

---

## 3. 数据层

**格式**：采用 LeRobot v3 目录布局（parquet + 多 episode mp4 + `meta/episodes`），但**自己写 reader**：
- 按**整数帧索引**寻址，不用浮点时间戳（lerobot #5187 审计 38 个 Hub 数据集有漂移；#4976 错误 offset 静默返回错帧）。
- 加载时校验 episode 元数据（#5039：28 个 episode 指向视频末尾之外）。
- 不用 RLDS/dlimp（TF 依赖、内存增长、无法中途 resume、各 rank 非互斥分片）。

**Embodiment spec**（借鉴 RDT `state_vec.py`、wall-x `dof_config`、GR00T `ActionConfig`、LingBot-VLA robot YAML）：
```python
@dataclass(frozen=True)
class EmbodimentSpec:
    name: str
    control_hz: float
    action_slots: tuple[Slot, ...]  # 具名槽位：("right_eef_pos", 3), ("right_eef_rot6d", 6), ("right_gripper", 1) …
    state_slots: tuple[Slot, ...]
    cameras: tuple[str, ...]  # 固定顺序，写进 ckpt
    rotation_format: str  # quat_xyzw / rot6d / …；显式，杜绝 quaternion 顺序 bug（X-VLA #93）
    gripper_convention: str  # open=1 / open=0；只在 spec 里声明，不在模型 wrapper 里翻转
```
- 统一动作空间 = 所有槽位的并集，padding 到固定维度；每个样本带 `action_dim_mask`。
- 可选：按**固定未来时长**重采样 action chunk，统一不同控制频率（X-VLA `domain_handler`）。

**训练样本**（一个 dict，所有 mask 都是必填字段）：
```
obs_frames [V, T_obs, H, W, 3]   history/当前帧
future_frames [V, T_fut, …]      未来帧（WAM 的视频目标）
actions [H, D] / state [D]
is_pad_action [H], is_pad_video [T_fut], action_dim_mask [D]
has_action: bool                 # 人类视频 = False → 关 action loss，保留 video loss（DreamZero cotrain 做法）
embodiment_id, instruction, episode_id, frame_index   # provenance，用于干预实验（如 shuffle future）
```

**Mixture 与 sampler**：
- 权重 `w_d = mix_ratio_d × len_d^α`（GR00T）。
- 全局索引 = (dataset, episode, anchor_frame)，由 `(seed, epoch)` 决定的置换；resume 状态只有 `(epoch, offset)`，套 `StatefulDataLoader`；拓扑（world size）变化时显式报错或重分片（LeRobot 做法）。
- 每 rank 取互斥分片；数据 shuffle seed 全局一致，而噪声 / timestep RNG 按 `(seed, rank, step)` 派生。

**Norm stats**：按 embodiment 计算，默认 q01/q99，用直方图存储（可正确合并，避免 LeRobot "分位数取 min/max 包络" 的问题）；**绝不写回数据集目录**（InternVLA-M1 / GR00T / StarVLA 都这样做过）；只存进 run 目录与 ckpt，带数据指纹。附一个 `openram stats check` 工具（openpi #1025 的提议）。

**视频解码**：torchcodec CPU 解码在 dataloader worker 里，批量 `get_frames_at`、decoder LRU 缓存、解码时 resize。

**训练副本**（`scripts/convert_lerobot_v2_to_v30.py`）：
- **无损**（默认；要求与原始帧逐像素一致时，如复现）：FFV1，`-pix_fmt gbrp -g 1`（mkv）。必须用 RGB 像素格式：libx264 qp0 + yuv444p 仍差到 2，yuv420p crf18 差到 28。另一个也逐像素一致的是 libx264rgb `-qp 0 -pix_fmt rgb24 -bf 0 -g 16`（mp4），但随机访问慢。`tests/data/test_lossless_video.py` 在每台机器上守住 ffmpeg / torchcodec 的逐像素解码。
- **有损 H.264**（短 GOP、无 B 帧；A100 NVDEC 不支持 AV1，torchcodec #1609）：只在不要求逐像素一致时用。
- 实测（2026-11-23，<host>，`physical-intelligence/libero` 的 v2.0 PNG → v3.0；273,465 帧 × 2 相机，与 PNG（PIL 解码）全量逐帧比对 0 处不一致）：

| 存储 | 大小 | 转换（8 进程） | 随机访问（ms / 样本，2 相机） | DataLoader（样本/s，8 worker，batch 32）π0.5 / VLA-0 |
|---|---|---|---|---|
| v2.0 PNG in parquet | 33 GB | – | 18.1 | 252 / 145 |
| v3.0 FFV1 gbrp, `-g 1` | 20 GB | 6.0 min | 16.1 | 891 / 268 |
| v3.0 libx264rgb qp0, `-g 16` | 21 GB | 12.3 min | 71.9 | 128 / 98 |

**缓存**：
- Text embedding：**默认缓存**，按 instruction 字符串去重（FastWAM 报告在线 T5 约损失 10% 吞吐）。
- VAE latent：**可选的版本化派生缓存**，key = (数据 revision, VAE hash, 分辨率, fps, clip 长度, 视角布局)，Parquet/Lance 分片，记录 frame id。**消融默认在线编码**（缓存会冻结裁剪/fps/增广/VAE 版本）；预训练阶段再开缓存。缺失 latent 直接报错（LingBot-VA 会静默跳过）。
- 估算：Wan2.2 VAE 相对 uint8 RGB 压缩 ~32×；256² @15fps 约 330 GB / 1000 小时 / 每个相机。

---

## 4. 模型层

### 4.1 Stream 与 block 协议
借鉴 OpenWAM-Official 的 `mot_driver.py`：每个 stream 实现

```python
class Stream(Protocol):
    def prepare(self, batch, t) -> StreamState            # embed tokens、timestep、RoPE
    def pre_attn(self, l, state) -> QKV                   # 第 l 层 attention 之前（AdaLN、QKV 投影到共享空间）
    def post_attn(self, l, state, attn_out) -> StreamState  # 输出投影、cross-attn(text/proprio)、FFN
    def finalize(self, state) -> Prediction               # velocity head
```

Composer 只负责在每层把各流的 QKV 拼起来、按 visibility 做一次 attention、再分回去；**composer 无参数**，所有容量都在 stream 里。这样一套代码覆盖：

| 族 | 变体 | 代表 |
|---|---|---|
| single | vanilla / moe-FFN | DreamZero、Cosmos Policy |
| dual | joint-self-attn（MoT）/ cross-attn / cross-attn-detached / IDM（两阶段） | Fast-WAM、LingBot-VA、OpenWAM |
| tri | + VLM 只读尾部 | Motus |

- VideoStream 首批：Wan2.2-TI2V-5B（vendor DiffSynth/Wan 的 Apache 代码，**加前向等价测试**）、Wan2.1-I2V-14B；之后 Cosmos-Predict2.5。
- ActionStream：宽度可配置（768 / 1024），层数与视频流配对，支持 "bridge 层子集"（Faster-WAM 只在 8/30 层交互、SparseMoT）。初始化：从视频权重插值 + 方差缩放（Fast-WAM / LingBot-VA，随机初始化不稳定）。
- 权重命名稳定且与上游兼容，方便加载 FastWAM / OpenWAM 发布的 ckpt 做对照。

### 4.2 可见性（Visibility）——一个声明，两种执行
借鉴 Stanford OpenWAM 的 `chunked_attention_visibility.py`（只借思路，AGPL 不抄代码）、OpenWAM-Official `mask_modes.py`、openpi `mask_ar`：

- 序列由**有名 token 组**构成：`text?`、`obs_clean`、`history`、`future_video`、`action`、`registers`（placebo 槽位）、`vlm?`。
- `VisibilitySpec` 是 token 组之间的布尔关系 + 组内模式（bidirectional / causal / chunk-causal / first-frame-causal）+ padding 规则。
- 编译成两种执行形态：
  - 训练：FlexAttention `BlockMask`（按形状 bucket 缓存），不再退化到 dense mask + SDPA（OpenWAM / FastWAM / GigaWorld 的 OOM 根源之一）。
  - 推理：**剪枝图**——action 不可达的 token 直接不计算；若剪枝不合法（如 video 能看 action，future 依赖 action），直接拒绝。
- 预置 mode：`isolated` / `action_sees_video` / `video_sees_action` / `mutual`，以及 "padding 永远不可见"、"clean 首帧只看自己"。
- **每个 mode 都有扰动单测**：改动不可见 token，被保护 token 的输出必须 bitwise 不变（这是验证 "mask 不漏" 的唯一可靠办法）。

### 4.3 训练时的随机可见性
借鉴 FastWAM Optional-IDM（每样本 p=0.5 切换）与 Flex-π（随机可见性 dropout）：
- `visibility_dropout`：每样本以概率 p 让 action 看不到 future（或只看到 pure-noise future），其余流照常监督。
- 目的：**一个 checkpoint 让所有测试时干预臂都是 in-distribution**，否则 "删 future 掉点" 无法与 "分布外" 区分。
- 随机硬币从 rank 0 广播，避免 FSDP 各 rank 走不同分支导致 hang（Stanford OpenWAM 的做法）。

---

## 5. Flow matching 层

借鉴 LeRobot `common/flow_matching.py`：

- `FlowConvention`：显式声明 t=0 是噪声还是数据、velocity 目标方向、shift。**全仓库只有这一处定义**（调研中 LingBot / OpenWAM / FastWAM / Motus 的 t 约定和 shift 处理各不相同，且出过训练/推理 shift 不一致的 bug）。
- **每流独立 time sampler**：`independent`（覆盖整个 (t_v, t_a) 平面，OpenWAM）、`tied`、`pinned`（UWM 推理模式）、`mixture`（如 Simple-WAM：50% 样本 future 固定 pure-noise 且 loss 权重非零——修 Faster-WAM "测试在 σ=1 而训练 σ=1 处 video loss 权重为 0" 的问题）。每流各自 shift，绝不共享一个全局 `sigma_shift`。
- History 噪声增广（LingBot-VA，p=0.5，s∈[0.5,1]）作为配置项，支持 "喂回部分去噪的 future"。
- Loss：`λ_v·L_video + λ_a·L_action (+ λ_fdm·L_fdm)`，所有 mask 生效；记录每流、每 timestep bucket 的 loss。
- Solver：Euler / Heun；**2-D 推理 schedule** = (t_v, t_a) 平面上的一条路径（OpenWAM `deploy/denoise_schedule.py` 的 sync / variance-shift / linear-offset 族），外加 "video 固定在某 t"。
- 训练时 text dropout（若推理用 CFG 必须有；DreamZero、LeRobot LingBot port 推理用 CFG 而训练没 dropout）。
- "一次 backbone、多次 action 噪声采样"（InternVLA-M1、VLA Foundry `num_action_head_repeats`）作为省算力选项，对视频 backbone 尤其划算。

---

## 6. ★ 测试时干预（interventions）——本项目的核心仪器

统一接口：`policy.predict(obs, intervention=FutureIntervention(...))`，intervention 的全部参数写入结果 JSON。

| 臂 | 名称 | 含义 | 回答的问题 |
|---|---|---|---|
| a | `DELETE` | future token 不存在（剪枝图） | 纯 representation（Fast-WAM） |
| b | `NOISE_PINNED` | future 槽位存在但固定 pure noise，单次前向 | "准备未来"（Faster-WAM / Simple-WAM / GE-Act 的真实做法） |
| c | `PARTIAL(k)` | future 去噪 k/N 步（k=1…N） | 想象质量 vs 收益的剂量曲线 |
| d | `CORRUPT / SHUFFLE` | future 换成别的 episode 的 / 加噪 / 时间打乱 | action 是否**因果地使用**了 future 内容 |
| e | `ORACLE` | 真实未来 latent（离线评测可用） | imagination 的上界 |
| f | `PLACEBO_REGISTERS` | 与 future 同数量的可学 register token | 区分 "多了 token/计算" 与 "多了未来信息" |

关键点：
- (a) 与 (b) **不等价**：位置编码、计算量、backbone 先验都不同，必须分开测。
- 每个臂都同时报告：成功率、动作敏感度 `‖a_arm − a_full‖`（离线、可大批量算）、延迟。
- 只有在 §4.3 随机可见性训练过的 ckpt 上，(a)(b) 才是 in-distribution；结果 JSON 记录 ckpt 的训练可见性分布，分析脚本对不匹配的组合报警。
- 预测时长（future horizon）是显式扫描维度：FastWAM 只有 2 个未来 latent 帧对 32 个 action、OpenWAM 是 3，太短可能本身就限制了 imagination 的作用。

`probes/`：在 `encode_prefix` 的各层表征上做 linear probe（物体位姿、接触、未来位移、任务阶段），比较有/无 video loss、不同 mask 下表征编码了什么——这是 "作用于 representation" 的正面证据，而不是只靠成功率差的反证。

---

## 7. Policy 接口（eval / serve / RL 共用）

综合 RLinf `base_policy.py`、openpi、LeRobot `PolicyOutput`：

```python
class Policy(Protocol):
    spec: PolicySpec                     # action/obs spec、chunk 大小、控制频率、相机顺序 → 握手时下发
    def encode_prefix(self, obs) -> PrefixCache                       # 当前帧 + 文本 + proprio（可被多次 denoise 复用）
    def denoise_step(self, cache, x_t: StreamTensors, t: StreamTimes) -> StreamVelocities
    def predict_action_batch(self, obs, *, intervention=None, schedule=None, seed=None
                             ) -> tuple[Actions, Aux]                  # actions 已反归一化到物理单位
    # Aux.forward_inputs：完整去噪链 x_K…x_0、每步噪声水平、是否随机步、seed → RL 的 replay 记录
    def sampler_step(self, x_t, t, cond) -> tuple[Mean, Std]          # ODE/SDE 变体，供 RL 算 per-step per-dim log-prob
    def evaluate(self, forward_inputs) -> dict                         # logprob / entropy / value，与 rollout 数值一致（单测保证）
```

- "跳过视频去噪" 开关 = 干预臂 (a)/(b)，同时也是 RL rollout 省算力的开关。
- 调研发现**开源生态里还没有对 WAM 做 RL 的**：RLinf 包了 FastWAM / DreamZero / Cosmos3 但只用于 eval/SFT，RL 前向直接报错或 logprob 为 0（`fastwam_policy.py:514`、`dreamzero_policy.py:296`），OpenWAM 集成 PR 卡住（#1592）。接口按上面设计，未来可以直接给 RLinf 当插件（`RLINF_EXT_MODULE`），不让它重写我们的模型（重写导致 GELU exact/tanh 漂移，RLinf #1725）。
- RL 数值规范预先写进接口约定：per-step log-prob **求和**而非平均（RLinf #1804）、action expert 用 fp32 master weights（#1649）、FSDP2 下梯度裁剪必须生效（#1691）。

---

## 8. 训练 infra

| 项 | 选择 | 理由 / 来源 |
|---|---|---|
| 并行 | **FSDP2** `fully_shard` per block；跨机 HSDP (replicate × shard=8)；DDP 用于小模型 | 与 compile / DCP / 分片 EMA 组合好；DeepSpeed ZeRO-3 有 Wan shape bug（DiffSynth #687 #711）。Strategy 接口统一封装（wall-x） |
| 精度 | bf16 参数、fp32 梯度 reduce、norm 保持 fp32；action expert 可选 fp32 | LingBot-VLA、RLinf #1649 |
| 加载 | meta device 构建 + 流式加载 HF 权重到分片 | torchtitan / FastVideo `fsdp_load.py` |
| Attention | FlexAttention（任意 WAM mask），dense 段可选 FA3/cuDNN | 现有 WAM repo 多为 dense mask + SDPA，丢失 flash kernel |
| 显存 | per-block activation checkpoint（默认全量，可选只存 attention 输出） | FastVideo、Cosmos |
| Compile | 按 block `fullgraph=True`，按 token 数 bucket | Open-Sora / FastVideo |
| 序列并行 | Ulysses，默认关；仅 14B 省显存用；度数需整除各流 head 数（2/4/8）；**必须过 SP=1 vs SP=2 loss/grad 对齐测试** | VeOmni #420 Wan SP 梯度 bug；FastVideo #1950 只切 attention 不省显存 |
| EMA | fp32、分片、随 DCP 保存 | torchtitan `optim/ema.py` |
| Checkpoint | 异步 DCP：model/optim/sched/EMA/dataloader；DCP 完成后写每 rank RNG，再写 `.complete`；另有导出 bf16 safetensors + processor 的脚本 | FastVideo `checkpoint.py` |
| 优化 | AdamW（可选 Muon）、正确的梯度累积（`zero_grad` 在累积外，StarVLA #395）、梯度裁剪必开 | |
| 指标 | 每流 loss、按 timestep bucket 的 loss、grad norm（分流）、吞吐、按 mask 计 attention FLOPs 的 MFU | FastVideo `performance.py` |
| 日志 | logger 抽象：wandb + 本地 jsonl | |
| 环境 | uv lockfile；每个 sim 单独 Docker 镜像（digest 固定） | vla-eval 用 `:latest` 未记录 digest 的反例 |

不选的方案：直接基于 DiffSynth 训练（resume 只存权重、无 EMA、无训练时 SP，仅作为 Wan 参考实现）；整体采用 FastVideo `train/`（覆盖 ~80% 但与 Wan 强耦合、依赖重）——**可以作为 infra 参考实现与对照**。

---

## 9. 评测

- **Runner 直接接 allenai vla-evaluation-harness**：每 benchmark 固定 Docker、websocket+msgpack、capability 协商、`DimSpec` 声明捕获动作约定不匹配；已集成 FastWAM 与 LingBot-VA；单 H100 18 分钟跑 2000 个 LIBERO episode。我们只实现它的 server 协议，另外暴露 openpi 兼容端点用于真机 / RoboArena。
- **协议 preset**（命名、版本化）：`robotwin2.full`、`robotwin2.clean2random`、`libero.std500`、`libero_plus`、`simplerenv.visual_matching` 等；preset 固定 seed 列表、步数上限、指令划分、训练数据 regime。Clean2Random 与 Full 绝不混报。
- **Server 端**返回物理单位的完整 chunk + 元数据（旋转格式、夹爪约定、控制频率）；client 配置决定执行方式（replan 步数、ensembling、RTC）。每帧都发给 server（RoboTwin `update_obs` 模式），支持流式 WAM 保持状态。
- **统计**：Wilson 区间；共享 seed 列表上的配对 McNemar；头条结论 ≥3 个训练 seed。参考：90% 成功率下 500 episode 的 ±2.6pp；95% 置信检出 2pp 提升需每臂 ~1860 episode。必要时用 VLA Foundry 的序贯检验节省 rollout。
- **同时报告同步与带延迟（live / 模拟延迟）成功率**——同步评测掩盖了 WAM 延迟（DreamZero H100 约 3s/chunk）。
- 渲染与推理放不同 GPU（共享会非确定性崩溃）。
- 维护一份 **reproduction ledger**：我们复现的 FastWAM / OpenWAM / LingBot-VA 数字 vs 论文数字（vla-eval 做法）。

---

## 10. 配置与实验管理

- **类型化 dataclass 配方 + 薄 tyro CLI 叶子覆盖**（openpi `overridable_config_cli` 风格）。配方是 Python 函数，实验 = 一个注册名 + 少量覆盖。
- 选择理由：比 Hydra（FastWAM / OpenWAM / Cosmos 在用）更可复现、类型安全；代价是 sweep 便利性略差 → 用 Python sweep 文件生成配方列表来补。
- 每个 run 保存：完全解析的 config、git SHA、lockfile hash、数据指纹、环境信息。
- **配置消费检查**：构建完成后检查每个字段都被读取过，否则报错（直接针对 GR00T / StarVLA 的死配置项问题）。
- 调试模式：dry-run（1 步不保存）、截断数据集、overfit-N（GalaxeaVLA）。

---

## 11. 测试与 CI（核心，不是可选项）

| 测试 | 内容 | 来源 |
|---|---|---|
| 前向等价 | VideoStream 与上游 Wan（DiffSynth / 官方）在固定输入下输出一致 | — |
| 参考实现对齐 | 用我们的组合重现 FastWAM-uncond / Joint / IDM 与 OpenWAM dual-joint，加载其发布 ckpt，动作输出对齐 | OpenWAM 对 FastWAM 的等价测试 |
| Mask 扰动 | 每个 visibility mode：改不可见 token，受保护输出 bitwise 不变；padding 不可见 | — |
| 剪枝等价 | `DELETE` 剪枝图 ≡ 全图 + 对应 mask（在合法情形下）；FastWAM `infer_joint` 式自检 | FastWAM |
| Train/eval/serve 一致 | 真实 batch 过三条预处理路径，形状、值、mask、prompt 完全一致 | GalaxeaVLA `test_train_eval_serve_consistency.py` |
| Resume | tiny 模型 train→save→resume，loss 与不中断 bitwise 一致 | 扩展 openpi `train_test.py` |
| 并行布局对齐 | DDP vs FSDP2 vs SP=2 的 loss / grad norm 对齐（fake process group 单卡 CI） | torchtitan `loss_compare.py` |
| Golden 输出 | 发布 ckpt 的固定输入动作输出（x86 CPU） | LeRobot `test_backward_compatibility` |
| 数据 golden | 固定 episode 的帧索引、动作、mask、norm 结果 | — |
| RL 数值 | `evaluate(forward_inputs)` 与 rollout logprob 一致 | RLinf 教训 |
| Eval smoke | 1 task × 2 episode 端到端 | — |

---

## 12. 关键决策：从零写 vs fork

| 方案 | 优点 | 缺点 |
|---|---|---|
| A. Fork OpenWAM-Official（Apache） | 已有可组合架构、4 种 mask、2-D schedule、8 个 eval suite、与 FastWAM 对齐的测试、发布 ckpt 和数据 | DeepSpeed ZeRO-2 + dense mask（任何 mask 都退回 SDPA）、在线 VAE/T5、padding 可见、部署隐藏默认、Hydra；这些都是横切问题，改起来接近重写 |
| B. **新 repo，自己的核心 + vendor 模型定义（推荐）** | 横切的正确性（visibility、FSDP2+Flex、exact resume、fail-loud、干预 API）从第一天就对 | 前期工作量大；需要靠参考对齐测试建立信任 |
| C. 基于 LeRobot / FastVideo | 生态 / infra 成熟 | LeRobot 的 2k 行 modeling 文件 + forward/loss 耦合不适合消融；FastVideo 与 Wan 强耦合 |

**推荐 B**：自写 data / visibility / flow / interventions / trainer / policy；vendor Wan（DiffSynth 的 Apache 代码）与 Cosmos 的模型定义；把 **OpenWAM-Official 和 FastWAM 当作参考实现**，第一个里程碑就是在我们的框架里数值对齐它们并复现其报告数字。这样既不背它们的 infra 债，又有可信的起点。

---

## 13. 路线图

| 里程碑 | 内容 | 验收 |
|---|---|---|
| **M0 骨架**（~2 周） | 包结构、配方 + tyro、EmbodimentSpec、LeRobot-v3 reader、LIBERO / RoboTwin2 转换、Wan2.2-5B VideoStream、tiny 模型 CI | 前向等价测试、数据 golden、resume bitwise 测试通过 |
| **M1 复现**（~3–4 周） | dual-joint MoT、Visibility→FlexAttention、FlowConvention、FSDP2、DCP、EMA；FastWAM / OpenWAM ckpt 加载对齐 | 加载其 ckpt 动作对齐；从头训练在 LIBERO / RoboTwin-Full 上落在报告值误差内（注意 FastWAM #65：global batch 256 失败，需 1024） |
| **M2 仪器** | vla-eval 集成、协议 preset、统计、ledger；干预臂 a–f；随机可见性训练；probes | 所有臂在同一 ckpt 上可跑；剪枝等价与 mask 扰动测试通过 |
| **M3 第一项研究** | 2×2（训练有/无 video loss × 测试有/无 future）+ 干预臂，ID（RoboTwin-Full、LIBERO）vs OOD（Clean2Random、LIBERO-Plus），扫 future horizon，≥3 seed | 带置信区间的结论 + probe 证据 |
| **M4 规模化** | latent cache、HSDP、14B + Ulysses、人类视频 co-training（`has_action=False`）、RL 接口对接 RLinf | 多机吞吐 / MFU 报告；SP 对齐测试 |

---

## 14. 待团队拍板的问题

1. **方案 A/B/C**（推荐 B）。
2. **首批 VideoStream**：只做 Wan2.2-5B，还是同时做 Cosmos-Predict2.5 / Wan2.1-14B？（OpenWAM 显示 14B 比 5B 高 1.4 分但约 3× 参数）
3. **算力预算**：决定 M1 是 "加载发布 ckpt 对齐" 为主，还是必须从头复现（FastWAM 从头复现需 ~64×H20 × 50h）。
4. **是否纳入 VLA 基线**（如 π0.5 / StarVLA 式 VLM backbone）作为同框架对照——OpenWAM 发现 "ID 上 WAM 更好、OOD 上 VLA 更好"，这对我们的核心问题是重要对照组。
5. 包名与 license（建议 Apache-2.0）。
