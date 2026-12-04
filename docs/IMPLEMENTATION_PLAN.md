# 实现计划 v1：通用 Action Model 训练框架

> 日期：2026-11-07（2026-11-08 更新：名单加入 ImageWAM，共 9 个）· 状态：已确认，开始 M0
> 前置文档：`docs/DESIGN.md`（v0 设计，WAM 侧细节仍然有效）、`docs/survey/`（35 个 repo 的调研）
> 包名定为 `openram`（2026-11-28 由 `actionkit` 改名，项目名 OpenRAM；PyPI 上 `openram` 已被一个无关的 SRAM 编译器项目占用，如需发布到 PyPI 再另定发行名）。

## 0. 已定决策

1. **从零写**，参考 FastWAM、OpenWAM、openpi、LeRobot、GR00T 等现有 codebase（只拷贝 Apache/MIT 代码，并注明出处）。
2. **通用**：同一个框架训练 WAM、VLA（VLM + action head）、VLM-as-policy（VLA-0）、小型视觉运动策略（Diffusion Policy、ACT）。
3. **Transformers 风格**：
   - 每个模型一个目录 `models/<name>/`，内含 configuration、modeling、processing 三个文件。
   - 模型之间松耦合。
   - 只有被大量复用的东西才抽到外面。
   - 通过 base class 统一训练所需的接口。
4. **两侧都是 adapter**：
   - 左侧：数据集或仿真器 → 规范化的样本格式（canonical sample）。
   - 右侧：规范样本 → 模型张量，由每个模型自己的 processor 负责。
   - 中间的模型可以随意替换。
5. **先只做 SFT**，但接口和代码结构要为 RL 预留。
6. **TDD**：先写单测再写代码，写完做代码检查和测试。

**指导纲要（2026-11-08，适用于每一行代码和每一次 review）**

- **简单、优雅、简洁、最少。** 读者是研究者和 AI coding agent，他们会直接读、直接改代码，所以不做傻瓜式包装，不堆间接层。能用一个短函数就不写可配置的类；校验只留在能挡住"静默且常见"错误的地方（比如 config 严格加载、四元数顺序不一致），不为每一种可能的误用设防。
- **解耦、模块化。** 模型之间、组件之间互不依赖；只有很多地方都在用的代码才抽成公共 function 或 class，一两处用到就直接拷贝。
- review 时，过度设计（多余的校验、没有使用者的 helper 或选项、明显能更短的代码）和 bug 一样算缺陷。

---

## 1. 模型名单（9 个，覆盖尽量多样的类别）

### 1.1 名单与多样性矩阵

| # | 模型 | 类别 | Backbone | 动作表示 / loss | 条件注入方式 | 状态 | 额外输出 | 语言 | 参考实现（license） |
|---|---|---|---|---|---|---|---|---|---|
| 1 | **Diffusion Policy** | 小型视觉运动策略 | ResNet18 + 1D UNet（可选 transformer 版） | DDPM ε-pred | FiLM | obs history | — | 否 | real-stanford/diffusion_policy（MIT）、LeRobot（Apache） |
| 2 | **ACT** | 小型 CVAE 策略 | ResNet18 + Transformer 编码器-解码器 | L1 + KL，确定性 chunk + temporal ensembling | cross-attn | 推理时 ensembling 缓冲 | — | 否 | tonyzhaozh/act（MIT）、LeRobot |
| 3 | **VLA-0** | VLM 直接当策略 | Qwen2.5-VL-3B（HF transformers，不改结构） | 动作写成整数文本，CE loss，自回归生成 | 原生 VLM | 无状态 | — | 是 | NVlabs/vla0（license 待确认） |
| 4 | **π0.5** | VLM + flow 动作 expert | PaliGemma（Gemma 2B）+ 300M expert，MoT 共享 attention，prefix KV cache | flow matching（可选 FAST token / knowledge insulation） | MoT 共享 attn | 无状态 | — | 是 | openpi PyTorch 版（Apache） |
| 5 | **GR00T N1.x** | VLM 特征 + DiT 动作头 | VLM + DiT 通过 cross-attn 读取 VLM 特征；每种 embodiment 有独立的编解码 MLP | flow matching | cross-attn | 无状态 | — | 是 | Isaac-GR00T（代码 Apache，权重是 NVIDIA license） |
| 6 | **Fast-WAM**（含 OpenWAM 的 mask mode） | WAM，双系统 MoT | Wan2.2-TI2V-5B + 约 1B ActionDiT | 视频 + 动作联合 flow matching，两条流 timestep 独立 | 共享 attn，可见性可配置 | 无状态 chunk | 想象出的视频 latent | 是 | FastWAM（MIT）、OpenWAM（Apache） |
| 7 | **LingBot-VA** | WAM，自回归交错 | Wan2.2-5B，视频和动作交错成因果序列 | 按 chunk 的 flow matching + 噪声历史增广 | 因果 attn | **有状态（跨 step 的 KV cache）** | 视频 | 是 | Robbyant/lingbot-va（Apache） |
| 8 | **Cosmos Policy** | WAM，单系统 | Cosmos-Predict2-2B | 动作 / proprio / **value** 作为 latent 帧注入，单个 denoiser | 全双向 | 无状态 | 视频 + **value** | 是 | NVlabs/cosmos-policy（Apache） |
| 9 | **ImageWAM** | WAM，双系统 MoT，**单帧未来** | 图像编辑 DiT：FLUX.2 [klein] 4B（double + single stream）+ ActionDiT；OmniGen2 / Ovis-U1 变体后续再加 | 未来单帧图像 + 动作联合 flow matching，两条流 timestep 独立 | 共享 attn；动作只看 text + 当前图，不看目标图，推理时只 prefill 一次前缀 KV | 无状态 chunk | 想象出的未来图像 | 是 | yuyangalin/ImageWAM（MIT，arXiv 2606.19531） |

### 1.2 这 9 个模型覆盖的维度

| 维度 | 覆盖的取值 |
|---|---|
| Backbone | 无预训练（1、2）、VLM（3、4、5）、视频 DiT（6、7、8）、图像编辑 DiT（9） |
| 动作生成方式 | 扩散 ε-pred（1）、确定性 / CVAE（2）、离散 token 自回归（3）、flow matching（4、5、6、7、8、9） |
| 视觉与动作的融合方式 | FiLM、cross-attn、MoT 共享 attn、单序列、因果交错 |
| 状态 | 无状态、obs history、ensembling 缓冲、KV cache |
| 输出 | 只有动作；动作 + 单帧未来图像；动作 + 视频；动作 + 视频 + value |
| 未来预测的粒度（研究轴） | 无（1–5）；单帧（9）；多帧视频（6、7、8）。ImageWAM 和 Fast-WAM 结构几乎相同、只差未来的长度，正好构成一组对照 |
| 规模 | 约 20M（DP / ACT）到约 6B（Fast-WAM） |
| RL 角度（见 §9） | 精确 log-prob（3）；扩散链 log-prob（1、4、5、6、9）；高斯头（2）；自带 value（8） |

### 1.3 Backbone 目录

Backbone 和 Policy 分开放，统一放在 `models/backbone/<name>/`，沿用 transformers 的组合方式（LLaVA 通过 `AutoModel` 组合 vision tower，这里同理）。

归属规则：
- 我们自己 vendor 或重写的**预训练基础网络**（DiT、VAE/AE、视频生成器）放 `models/backbone/<name>/`，即使目前只有一个 policy 在用。理由：它们有独立的权重、独立的转换脚本和独立的前向等价测试，和 policy 的生命周期不同。
- 只为某个 policy 修改过的网络（例如 π0.5 改过 attention 的 Gemma）留在该 policy 的目录里。
- 文件命名和 policy 目录一致：`configuration_<name>.py`、`modeling_<name>.py`（VAE 等可以再拆一个 `modeling_<name>_vae.py`）、`convert_<name>_checkpoint.py`。
- Backbone 的 config 是普通的 frozen dataclass，**不是** `PolicyConfig`，作为字段嵌进 policy 的 config（配置系统已支持嵌套 dataclass 的严格序列化）。Backbone 不注册到 Auto，`backbone` 和 `auto` 是保留名，不能用作 `model_type`（已有测试）。
- Backbone 不跑 `PolicyTesterMixin`，而是各自做前向等价测试（对参考实现导出的 fixture）和 dtype / 加载测试。

目前的 backbone：

- `models/backbone/wan/`：Wan2.2 / 2.1 的 DiT 和 VAE。从 DiffSynth vendor（Apache），带前向等价测试。Fast-WAM 和 LingBot-VA 共用。
- `models/backbone/cosmos_predict2/`：Cosmos Policy 使用。
- `models/backbone/flux2/`：FLUX.2 [klein] 的 DiT 和 AE，ImageWAM 使用。参考实现通过外部 `FLUX2_SRC` 导入 BFL 的 flux2 仓库；我们按 P9 只在其代码 license 允许时 vendor，否则依据 ImageWAM（MIT）的适配代码重写，并做前向等价测试。权重 license 需逐个核实（据我所知 4B 是 Apache-2.0、9B 是非商用 license，入库前确认）。
- VLM（Qwen2.5-VL、PaliGemma、Eagle 等）直接 import HF transformers，**不 vendor**。
  - 唯一例外是 π0.5：它需要修改 Gemma 的 attention 来做 MoT。openpi 的做法是把 patch 拷进 site-packages 覆盖原文件，**我们不这样做**，而是在 `models/pi05/` 里放一份带 `# Copied from transformers...` 注释的修改版。

### 1.4 备选
- **X-VLA**：soft prompt 做跨 embodiment，Apache。如果 GR00T 权重的 license 有问题，用它替换 GR00T。
- **OpenWAM-α**：如果它与 Fast-WAM 的实现分叉明显，就单独开一个目录。
- **DreamZero**：14B，适合压测规模化。
- **SmolVLA**：便宜的 VLA，适合做 CI 冒烟测试。

---

## 2. 目录结构

```
openram/
├── __init__.py
├── configuration_utils.py      # PolicyConfig 基类：严格 schema、to/from json、save/from_pretrained
├── modeling_utils.py           # PreTrainedPolicy 基类（§4.5）
├── processing_utils.py         # PolicyProcessor 基类（§4.4）
├── outputs.py                  # PolicyOutput / ActionOutput / RolloutTrace 等 dataclass
├── models/
│   ├── auto.py                 # AutoConfig / AutoPolicy / AutoProcessor：按 model_type 惰性 import 模型包
│   ├── diffusion_policy/
│   │   ├── __init__.py
│   │   ├── configuration_diffusion_policy.py
│   │   ├── modeling_diffusion_policy.py
│   │   ├── processing_diffusion_policy.py
│   │   └── convert_diffusion_policy_checkpoint.py   # 原始 ckpt → 本框架格式
│   ├── act/ vla0/ pi05/ groot/ fast_wam/ lingbot_va/ cosmos_policy/ image_wam/
│   ├── backbone/               # 预训练基础网络，被 policy 组合，不注册到 Auto（§1.3）
│   │   ├── wan/                # configuration_wan.py、modeling_wan.py、modeling_wan_vae.py、convert_…
│   │   ├── cosmos_predict2/
│   │   └── flux2/
├── modules/                    # 只放 ≥2 个模型使用且接口稳定的组件（§3）
│   ├── flow_matching.py        # FlowConvention、time sampler、solver
│   ├── diffusion_schedulers.py # DDPM / DDIM
│   ├── attention.py            # sdpa / flex / flash 分发；BlockMask 缓存
│   └── action_chunking.py      # temporal ensembling、RTC 工具
├── data/
│   ├── schema.py               # canonical sample 的 key、dtype、mask 约定（§4.1）
│   ├── embodiment.py           # EmbodimentSpec、具名槽位
│   ├── requirements.py         # DataRequirements（模型声明需要什么数据，§4.2）
│   ├── sources/                # 左侧 adapter：lerobot_v3 reader；libero、robotwin、pusht 的转换脚本
│   ├── dataset.py              # 按 requirements 取窗口，输出 canonical sample
│   ├── mixture.py  sampler.py  stats.py
│   └── cache/                  # text embedding / latent 缓存（WAM 阶段再做）
├── processing/                 # 被多个 processor 复用的 step：normalize、resize、camera tile、tokenizer 包装
├── envs/                       # 仿真器侧 adapter：VectorEnv 接口（§4.8）+ pusht / libero / robotwin
├── trainer/
│   ├── training_args.py        # TrainingArguments
│   ├── trainer.py              # SFT 主循环
│   ├── strategy.py             # Single / DDP / FSDP2 / HSDP
│   ├── checkpoint.py           # DCP + RNG + dataloader 状态 + .complete 标记
│   ├── optim.py  ema.py  logging.py  callbacks.py
├── eval/                       # rollout runner（用 envs/）、协议 preset、统计、结果 JSON
├── serve/                      # websocket + msgpack policy server，capability 握手
├── rl/                         # 预留（§9），SFT 阶段只放接口与 rollout 采集
└── cli/                        # openram-train / eval / serve / convert / stats
recipes/                        # 实验配方（Python）
tests/
├── models/<name>/test_modeling_<name>.py   # 每个模型一套，继承 PolicyTesterMixin
├── models/<name>/test_processing_<name>.py
├── models/backbone/<name>/test_modeling_<name>.py   # 前向等价 + dtype + 加载
├── data/ trainer/ envs/ ...
├── fixtures/<name>/            # 参考实现导出的 golden 数据（小文件）
utils/
├── check_copies.py             # 校验 "# Copied from" 代码块与源头一致（transformers 同名工具）
├── check_repo.py               # 每个 policy 目录文件齐全、已注册到 auto、有测试、有文档；backbone 目录有前向等价测试
├── check_config_attributes.py  # config 每个字段都被代码读取（防死配置）
└── fixtures/<name>/dump_reference.py   # 在参考 repo 的隔离环境里导出 golden 数据
docs/models/<name>.md           # 每个模型的规格说明：IO、shape、loss、超参、论文与代码的出入
```

---

## 3. 复用规则

| 放在哪里 | 判断标准 | 例子 |
|---|---|---|
| `models/<name>/` | 默认放这里 | 网络结构、loss、mask、推理循环、模型专属预处理 |
| `modules/`、`processing/` | ≥2 个模型使用，**且**接口稳定、语义无歧义 | flow matching（π0.5、GR00T、三个 WAM 都用）、DDPM/DDIM、attention 后端分发、normalize、camera tile |
| `# Copied from` 拷贝 | 2 个模型用到，但未来可能分叉 | Fast-WAM 和 LingBot-VA 的部分 block；Fast-WAM 与 ImageWAM 的 MoT 共享 attention 层（两者都源自 FastWAM 代码，先 copy，接口稳定后再升级到 `modules/mot.py`）；π0.5 的 Gemma 修改 |

- `utils/check_copies.py` 在 CI 里检查所有 `# Copied from` 块与源头一致；作者可以加 `with X->Y` 做重命名。
- **不做** transformers 新引入的 modular codegen（`modular_*.py` 自动生成 modeling 文件）。我们模型少，用不着这么重的机制。
- 反面教材是 StarVLA：backbone × head 每种组合一个文件，backbone 靠路径子串选择，结果耦合过紧。正面参照是 transformers：每个模型可以独立读懂、独立修改。

---

## 4. 核心契约

### 4.1 Canonical sample：左侧 adapter 的输出

键名沿用 LeRobot 的命名，方便直接对接社区数据：

```python
{
  # 观测
  "observation.images.<role>": uint8[T_obs, H, W, 3],   # role 用规范名：head / left_wrist / right_wrist / front ...
  "observation.state": float32[T_obs, D_state],         # 统一具名槽位空间
  "observation.state_dim_mask": bool[D_state],
  # 未来观测（WAM 的视频目标；只有模型在 requirements 里声明时才提供）
  "future.images.<role>": uint8[T_fut, H, W, 3],
  "future.is_pad": bool[T_fut],
  # 动作
  "action": float32[H, D_action],                       # 统一具名槽位空间，物理单位，未归一化
  "action.is_pad": bool[H],
  "action.dim_mask": bool[D_action],
  "has_action": bool,                                   # 人类视频为 False
  # 语言与元数据
  "task": str,
  "embodiment": str,
  "meta.dataset": str, "meta.episode_index": int, "meta.frame_index": int,   # 溯源，干预实验要用
  # RL 预留（SFT 数据可以不提供）
  "reward": float32[H]?, "done": bool?, "success": bool?, "sample_weight": float32?, "condition.*": ...?
}
```

- **归一化不在左侧做。** 左侧只输出物理单位的数据；归一化方式由右侧 processor 决定（DP 用 min-max 到 [-1,1]，π0 用分位数，VLA-0 离散化成 0..1000 的整数）。统计量由数据层按 embodiment 计算后交给 processor。
- 所有 mask 都是必填字段（P3）：缺了直接报错，不允许默认补全。

### 4.2 DataRequirements：模型声明需要什么数据

```python
@dataclass(frozen=True)
class DataRequirements:
    fps: float | None  # 目标频率；None 表示使用数据原生频率
    obs_offsets: tuple[int, ...]  # 例：DP (-1, 0)；VLA (0,)
    future_offsets: tuple[int, ...] = ()  # WAM 例：(4, 8, 12, ..., 32)
    action_horizon: int = 1
    action_offset: int = 0
    camera_roles: tuple[str, ...] | None = None  # 必需的相机；None 表示全部
    needs_language: bool = False
    allow_no_action: bool = False  # 能否用人类视频（has_action=False）训练
```

`config.data_requirements()` 返回这个对象，数据层据此切窗口。这相当于 LeRobot 的 `delta_timestamps`，区别是用**整数帧偏移**而不是浮点时间（lerobot #5187 有时间戳漂移问题）。

### 4.3 EmbodimentSpec：具名槽位

数据 adapter 和 env adapter 都要把各自的原生格式映射到具名槽位，模型永远看不到原生格式（`openram/data/embodiment.py`）：

```python
Slot(name, dim, convention="")      # convention：旋转格式 / 夹爪极性 / 绝对或增量，如 "quat_xyzw"、"axis_angle_delta"、"open_high"
EmbodimentSpec(name, control_hz, action_slots, state_slots, cameras)
unified_layout(specs, "action" | "state")   # 多 embodiment 混训时的槽位并集；同名槽位必须完全相同，否则报错
```

- 同名槽位共享列，所以"含义"必须一致。早期设计（`DESIGN.md` §3）在 spec 上放一个 `rotation_format` / `gripper_convention`，再按槽位名后缀判断哪个是旋转、哪个是夹爪。review 发现这既漏判（`gripper`、`eef_quat` 不带后缀），又表达不了"状态用四元数、动作用轴角"（RT-1）。现在约定直接挂在槽位上，规则只有一条：同名就必须相同。
- `SlotLayout.pack({name: tensor})` 得到扁平向量和 dim mask，缺的槽位补零并 mask 掉。

### 4.4 PolicyProcessor：右侧 adapter，每个模型一个

```python
class PolicyProcessor(ProcessorMixin):       # 对应 transformers 的 ProcessorMixin
    def __init__(self, config, stats: NormStats | None, tokenizer=None, ...): ...
    def __call__(self, samples: list[CanonicalSample], mode: Literal["train", "infer"]) -> ModelInputs
        # 在 CPU 的 dataloader worker 里运行：归一化、resize、相机拼接、分词、打包、collate
        # 训练和推理走同一段代码（P2），mode 只决定是否需要 action / future
    def postprocess_actions(self, model_actions, obs) -> CanonicalActions   # 反归一化，映射回具名槽位
    def save_pretrained(dir) / from_pretrained(dir)   # 统计量存为 safetensors，配置存为 json，tokenizer 一并保存
```

GPU 上的预处理（VAE 编码、text encoder）放在模型 `forward` 里作为冻结子模块，可以由缓存替代（WAM 阶段实现）。

### 4.5 PreTrainedPolicy 基类

```python
class PreTrainedPolicy(nn.Module):
    config_class: type[PolicyConfig]
    processor_class: type[PolicyProcessor]
    capabilities: PolicyCapabilities      # 见下

    # ---- SFT（所有模型必须实现）----
    def forward(self, **inputs) -> PolicyOutput        # loss（标量）、loss_dict、metrics
    def predict_action(self, inputs, *, state=None, generator=None, **infer_kwargs) -> ActionOutput
        # 返回 actions [B, H, D]（模型空间，交给 processor 反归一化）、新的 state、aux（video / value / trace）
    def init_state(self, batch_size) -> PolicyState | None   # 有状态模型（LingBot-VA、DP 的 history）显式返回状态，没有隐藏的内部状态

    # ---- 训练基础设施钩子（基类提供默认实现）----
    def fsdp_wrap_modules(self) -> list[type[nn.Module]]
    def param_groups(self, args) -> list[dict]          # 按模块分 lr / weight decay（例如 video_lr、action_lr）
    def frozen_modules(self) -> list[str]
    def gradient_checkpointing_enable(self, mode="full")
    def from_pretrained / save_pretrained               # 加载时断言 key 100% 覆盖（P1）

    # ---- RL 预留（可选实现，由 capabilities 声明）----
    def encode_observation(self, inputs) -> ObsEncoding                # 前缀 / 条件特征，可缓存、可接 value 头
    def sample_actions(self, obs_enc, *, generator, trace: bool) -> tuple[actions, RolloutTrace | None]
    def log_prob(self, obs_enc, trace_or_actions) -> LogProbOutput     # logp（按步、按维，由算法决定怎么聚合）、entropy、valid mask
    def value(self, obs_enc) -> Tensor                                 # 可选
```

```python
@dataclass(frozen=True)
class PolicyCapabilities:
    stateful: bool
    outputs_video: bool
    outputs_value: bool
    action_logprob: Literal["none", "exact_ar", "diffusion_chain", "gaussian"]
    supports_prefix_cache: bool
    supports_language: bool
```

**为什么 SFT 阶段就要定义 RL 方法的签名**：`predict_action` 内部就应该写成 `encode_observation` 加 `sample_actions` 两步。之后补 RL 时只需新增 `log_prob`，不用改前向结构。这是 RLinf 里那几个 WAM wrapper（只能评测、不能 RL）留下的教训。

### 4.6 输出类型

`PolicyOutput`、`ActionOutput`、`RolloutTrace`（完整去噪链 x_K…x_0、每步的 t 和 σ、哪些步是随机的、seed，或者自回归 token 及其 logits）、`LogProbOutput`。全部是 dataclass，可以序列化。

### 4.7 推理时的随机性

所有随机采样都通过传入的 `torch.Generator` 完成，不使用全局 RNG。好处：评测可复现；RL 重算 log-prob 时能精确重放同一条采样轨迹；干预实验可以做配对比较。

### 4.8 Env adapter：仿真器侧

```python
class VectorEnv(Protocol):
    spec: EnvSpec                         # embodiment、相机、控制频率、max_steps、协议 preset 名称
    def reset(self, seeds: list[int], task_ids: list[int] | None = None) -> CanonicalObs
    def step(self, actions: CanonicalActions) -> tuple[CanonicalObs, reward, terminated, truncated, info]   # info["success"]
```

- 每个仿真器在独立进程里运行，各自一个 venv 或 Docker，通过 websocket 或 pipe 通信，避免依赖冲突（SimpleVLA-RL #50 #53 #74 就是因为依赖冲突）。
- eval runner 和未来的 RL rollout 共用这一层。
- 同时实现 vla-evaluation-harness 的 server 协议，用来跑它支持的 benchmark。

### 4.9 Auto 注册

`model_type` 就是包名：`openram/models/<model_type>/__init__.py` 导出 `config_class`、`policy_class`、`processor_class`，`models/auto.py` 按 `config.json` 里的 `model_type` 惰性 import，不需要映射表。仓库外的模型用 `auto.register(Config, Policy, Processor)`。包内的 import 错误原样抛出，不能静默吞掉（反例：LingBot-VLA 遍历包时吞掉了 import 错误）。`auto` 和 `backbone` 不是合法的 `model_type`。

### 4.10 M0 实现中定下的约定（2026-11-08，经两轮独立 review 和一轮精简后修订）

- **Config 不可变**：`@dataclass(kw_only=True, frozen=True)`，覆盖字段用 `dataclasses.replace`（会重新跑 `validate()`）。字段类型只允许 bool/int/float/str、Literal、`X | None`、`tuple[...]`、`list[X]`、`dict[str, X]`、嵌套 dataclass、Any；其他类型在加载时报错。
- **推理随机性**：噪声一律用 `randn_tensor` 从 **CPU** 上的 `torch.Generator` 采样（float32）再搬到设备上，CPU / CUDA / MPS 得到同一条随机流；`RolloutTrace` 记录 `generator_state`，用于 RL 重放。
- **状态**：`state` 同时传给 `encode_observation`、`sample_actions` 和 `log_prob`；`init_state(batch_size, device=, dtype=)`；有状态模型必须实现 `reset_state(state, done)`，用于向量化 rollout 中个别 env 结束的情况。
- **能力声明**：`default_capabilities` 是类属性；依赖 config 的模型覆写 `capabilities` property。
- **dtype**：`_keep_in_fp32_modules` 指定始终保持 fp32 的子模块（噪声调度 buffer、action expert）；统一用 `to_dtype()` 而不是 `.to(dtype)`。`from_pretrained` 先转 dtype 再上设备。
- **冻结**：`frozen_modules()` 决定不训练的参数，`eval_modules()`（默认等于前者）决定训练时保持 eval 的模块；LoRA 这类"冻结模块里有可训练参数"的情况覆写 `frozen_parameter_names()`。通用测试会检查每个 `requires_grad=False` 的参数都是声明过的。
- **Processor 额外状态**：tokenizer 等通过 `save_extra()` / `load_extra_kwargs()` 保存和加载。
- **Canonical sample 的补充**（M0.2 review）：`observation.is_pad` 必填（episode 开头的历史帧是补出来的）；某个相机的 key 不存在就表示这个样本没有这个相机，processor 据此生成相机 mask（π0.5 的 `image_mask`、GR00T 都需要）；人类视频 `has_action=False` 时 `action.dim_mask` 可以全 False；所有浮点值（包括 padding）必须有限，processor 可以直接用乘法做 mask。
- **精简（2026-11-08，按 §0 指导纲要）**：删掉了没有使用者或只防低概率误用的东西：Auto 映射表和注册冲突检查、`param_groups` / `num_parameters` / `fsdp_wrap_modules` / 梯度检查点占位（trainer 落地时再按需加）、`save_pretrained` 的 DTensor 检查、outputs 里的形状校验、config 的 Enum / Path 支持、子类必须声明 `config_class` 的检查。库代码从约 1220 行减到 783 行。
- **推迟的项**：
  - M3：`from_pretrained` 改为 meta device 构建 + `assign=True` 加载，避免大模型在内存里出现两份。
  - Trainer 阶段：FSDP2 下的保存走 DCP 的 `get_model_state_dict` 导出。

---

## 5. 训练系统（SFT）

- `TrainingArguments`（dataclass）：optimizer、schedule、batch、精度、策略、checkpoint、日志、seed。另外每个 run 有自己的 `DataConfig`（mixture、数据源、增广）和 `PolicyConfig`。
- **Trainer 主循环**是通用的，只调用 `policy(**inputs)` 拿 loss，不关心是哪种模型。
- Trainer 由可替换的部件组成，将来 RL trainer 可以直接复用：
  - `Strategy`（single、DDP、FSDP2、HSDP）
  - `CheckpointManager`
  - `Optimizer` 构建
  - `EMA`
  - `Logger`
  - `Callbacks`
- 精度：bf16 参数、fp32 梯度 reduce。是否保留 fp32 master weights 可配置，action expert 默认开。
- Checkpoint：DCP 保存 model、optim、sched、EMA、dataloader 状态和每个 rank 的 RNG，最后写 `.complete` 标记；另有导出脚本生成 safetensors + processor + config，用于推理和分享。
- 数据加载：map-style 数据集，配合 `(seed, epoch, offset)` 决定的全局采样器和 `StatefulDataLoader`。CPU worker 负责视频解码和 processor 预处理。
- 支持 `sample_weight`：loss 按样本加权。SFT 中所有样本权重为 1，将来 AWR / 过滤式 BC 直接复用。
- 训练中的评测通过 callback 触发：验证集 loss、开环动作 MSE、可选的仿真评测（异步提交到 eval 进程）。
- CLI 用 `openram-train recipes/<name>.py:<fn> --overrides ...`，基于 tyro。

## 6. 数据层（第一批）

| 数据集 | 用途 | 来源 |
|---|---|---|
| PushT | DP / ACT 冒烟和端到端（CPU 或单卡就能训） | LeRobot hub（v3） |
| LIBERO（4 个 suite） | 所有模型的第一个公共 benchmark（DP、VLA-0、π0.5、Fast-WAM、ImageWAM 都有报告数字） | HF hub 上的 v3 版本 + 我们自己的校验 |
| RoboTwin 2.0 | WAM 主战场（Full 和 Clean2Random 两种设置） | hdf5 → v3 转换 |
| LIBERO-Plus | OOD 评测 | 只用于评测 |

reader、整数帧索引、元数据校验、按 embodiment 计算统计量（直方图）、mixture 等细节与 `DESIGN.md` §3 一致。

## 7. 评测与部署

- `eval/`：本地 runner，用 `envs/` 跑 PushT、LIBERO、RoboTwin。提供协议 preset（固定 seed 列表、步数上限、episode 数）、Wilson 区间和配对检验，结果 JSON 记录所有推理参数（P4）。
- 兼容 vla-evaluation-harness 的 server 协议，用来覆盖更多 benchmark，并与它的复现对照表比较。
- `serve/`：websocket + msgpack；握手时下发 `PolicySpec`（chunk 大小、控制频率、动作约定）；支持 RTC 和异步执行。
- Fast-WAM 的测试时干预（`DESIGN.md` §6）先作为 `fast_wam` 的 `infer_kwargs` 实现。ImageWAM 是第二个需要干预臂的 WAM（DELETE、NOISE_PINNED、ORACLE 未来图、CORRUPT 等），它接入时把干预的定义（不是实现）抽到 `modules/interventions.py`，两个模型各自实现。

## 8. 测试与质量保障

### 8.1 每个模型的通用测试（`PolicyTesterMixin`，对应 transformers 的 `ModelTesterMixin`）

每个模型提供一个 tiny config，在 CPU 上几秒内跑完：

1. `forward` 返回有限的 loss，backward 后每个可训练参数都有梯度（冻结参数没有梯度）。
2. `predict_action` 的输出形状、dtype 正确；同一个 generator 两次结果 bitwise 相同。
3. `save_pretrained` 再 `from_pretrained` 后，输出 bitwise 相同；key 覆盖率 100%。
4. processor：归一化后再反归一化能还原（在容差内）；训练和推理两种模式对同一观测的输入张量一致（P2）。
5. mask 测试：修改 padding 位置的动作值或维度，loss 不变。
6. 有状态模型：`init_state` 加逐步推理，与一次性推理等价（例如 LingBot-VA 的 KV cache 与完整序列的 attention 结果一致）。
7. `capabilities` 与实际实现一致，比如声明了 `outputs_video` 就必须真的返回视频。
8. 冒烟训练：tiny 模型在一个固定 batch 上过拟合，loss 至少下降一半，**且**采样动作与训练目标的误差下降 80% 以上。（diffusion / flow 的 loss 在 t→0 附近有不可约部分，所以"loss 降 90%"不是对所有模型都成立的标准；动作误差才是真正的检查。）

另有 `tests/test_mixin_catches_bugs.py`：故意写坏的 toy 变体（推理时读 action、用全局 RNG、padding 泄漏、未声明的冻结参数、声明了 log-prob 却没实现、trace 终点与动作不一致）必须被通用测试抓住。

### 8.2 模型专属的对齐测试（parity）

- 在**参考 repo 的隔离环境**里（GPU 机器，uv 或 Docker）运行 `utils/fixtures/<name>/dump_reference.py`，导出两类数据：
  - (a) 固定 seed 的 tiny 随机初始化下，输入、中间激活和输出；
  - (b) 已发布 ckpt 在固定观测上的动作输出。
- 我们这边加载转换后的权重，断言输出一致。(a) 在 CPU 的 CI 里跑；(b) 标记为 `@slow @gpu`。

### 8.3 框架层测试

- 数据：帧索引的 golden 测试、元数据校验、mixture 权重、sampler 的确定性与 resume。
- Trainer：
  - 单卡 / DDP / FSDP2 的 loss 对齐，CI 里用 CPU gloo 加 fake process group；
  - resume 后与不中断训练相比，loss bitwise 一致；
  - 梯度累积等价于大 batch。
- 配置：未知 key 报错；`check_config_attributes`。
- 仓库一致性：`check_copies`、`check_repo`。
- 端到端：PushT 上 DP 走完训练 → 保存 → serve → 仿真 2 个 episode 的冒烟流程。

### 8.4 工具与流程

- uv 管理 lockfile、ruff 做 lint + format、pyright（basic 模式）、pytest 标记（`slow` / `gpu` / `multi_gpu`）、pre-commit、GitHub Actions 跑 CPU CI。
- 每个 PR 的流程：先写测试（应当失败）→ 实现 → 测试通过 → ruff 和 pyright → 代码审查（`/code-review` 或独立的 reviewer agent）→ 修复 → 合并。

## 9. RL 预留清单（SFT 阶段就要做到）

| 项 | SFT 阶段的做法 | RL 阶段的用途 |
|---|---|---|
| `encode_observation` 与 `sample_actions` 分开 | `predict_action` 由这两步组成 | 前缀复用、接 value 头、rollout 省算力 |
| 显式 `Generator`、`RolloutTrace` | 先实现 trace 记录（默认关闭） | 重放采样、重算 log-prob |
| 显式 `PolicyState` | 有状态模型必须这样写 | 向量化 env 上批量 rollout |
| `VectorEnv` + 规范观测 / 动作 | 用于评测 | rollout worker 直接复用 |
| `sample_weight`、`condition.*` 字段 | 默认值为 1 / 空 | AWR、过滤式 BC、优势条件化（RECAP 式）直接复用 SFT trainer |
| Trainer 由部件组成 | Strategy、Checkpoint、Optim、EMA 都能独立使用 | RL trainer 组合这些部件 |
| 参数命名稳定 + `export_weights()` | 用于导出 | 把权重同步到 rollout worker 或推理引擎 |
| fp32 master weights 可选 | action expert 默认开 | 避免 RL 小更新被 bf16 吞掉（RLinf #1649） |
| 数据 schema 预留 reward / done / success | 可选字段 | rollout 结果写回 LeRobot v3 格式，用于离线 RL 或再 SFT |

## 10. 里程碑

| 里程碑 | 内容 | 验收标准 |
|---|---|---|
| **M0 骨架** | 仓库工具链；base class、outputs、auto 注册；canonical schema、DataRequirements、EmbodimentSpec；LeRobot v3 reader；PolicyTesterMixin；Trainer（单卡 + DDP）+ checkpoint/resume；PushT env；**Diffusion Policy** | DP 通过全部通用测试和 parity 测试；PushT 端到端训练和评测达到参考水平；resume bitwise 测试通过 |
| **M1 小模型 + VLM** | **ACT**；LIBERO 数据和 env；**VLA-0**（引入 FSDP2） | ACT / VLA-0 通过 parity；VLA-0 的 LIBERO 结果落在报告值的置信区间内 |
| **M2 flow VLA** | `modules/flow_matching`；**π0.5**（加载 openpi 权重） | 已发布 ckpt 的动作输出对齐；LIBERO 微调复现 |
| **M3 WAM** | `models/backbone/wan`（前向等价）；**Fast-WAM**（mask mode、两条流独立 timestep、FlexAttention、干预臂）；`models/backbone/flux2` + **ImageWAM**（干预定义抽到 `modules/`）；RoboTwin 数据和 env；text 缓存 | FastWAM / ImageWAM 已发布 ckpt 对齐；LIBERO / RoboTwin 复现；mask 扰动测试通过；同一组干预臂在两个 WAM 上都能跑 |
| **M4 补全多样性** | **GR00T**、**Cosmos Policy**、**LingBot-VA**（有状态 KV cache） | 各自通过 parity，至少一个 benchmark 复现 |
| **M5 RL-0** | 见 RL 讨论的结论 | — |

建议顺序先做 DP，因为它最小，能在 CPU 上把数据、训练、评测整条链路打通，验证核心契约。VLA-0 放第二个，用来验证 HF VLM 集成和文本动作这类完全不同的输出形式。如果对研究进度有要求，可以把 M3（Fast-WAM）提到 M2 之前。

## 11. 单个模型的接入流程（TDD）

1. 读参考实现，写 `docs/models/<name>.md`：输入输出、shape、loss、超参、论文与代码的出入（调研发现这类出入很多）。
2. 在隔离环境运行参考代码，导出 golden fixture。
3. 写测试：继承通用 mixin，再加 parity 测试。此时测试应当全部失败。
4. 实现 configuration、modeling、processing 和转换脚本。
5. 让测试通过；跑 ruff、pyright、`check_*`。
6. 代码审查，然后修复。
7. 小规模训练加评测，复现报告数字，结果记入复现对照表。

## 12. 待确认

1. ~~模型名单~~：2026-11-08 确认，原 8 个保留，加入 ImageWAM。GR00T / X-VLA 的取舍到 M4 时按权重 license 再看。
   2026-11-18：FastWAM / ImageWAM 复现后，VLA 先做 **π0.5、VLA-0、ReconVLA**（加入 ReconVLA：Qwen2-7B + SigLIP，离散动作 token，加重建注视区域的 denoiser；代码 MIT，已发布 ckpt 只有 CALVIN ABC→D）。π0.5 另加一个对照：backbone 只用原版 PaliGemma、不用 `pi05_base`，与 WAM 一样不含机器人预训练。VLA-0 代码是 CC BY-NC，不拷贝，只按论文重写。
   2026-11-27：加入 **StarVLA**，`models/starvla/` 完全取代其仓库：其每个 framework 都是我们 config 的一个预设，
   backbone（VLM / 视频 DiT / 无）、特征读取方式、动作头是独立的 config 轴，可任意组合；其发布的 ckpt 经转换脚本直接加载，
   有 ckpt 的组合做 eval + 训练 per-bit 对齐与性能复现。分三层：核心（Qwen2.5/3-VL × OFT / GR00T / PI / FAST）、
   WM4A（Wan / Cosmos 特征）+ VM4A（ACT、Diffusion Policy，即原名单 1、2 号）、长尾 framework。
   代码是 MIT + 附加署名条款，按 P9 不拷贝，只重写；参考代码在隔离环境运行导出 fixture。验收清单见 `docs/models/starvla.md`。
   2026-11-30：完整训练复现只保留已做的 FastWAM、ImageWAM、π0.5、ReconVLA、VLA-0 和 StarVLA Qwen3-VL-OFT；其余模型
   只做 eval + 训练 per-bit 对齐（无发布 ckpt 的只做训练），包括 StarVLA 第一、二层其余 framework，以及
   **GR00T N1.7**（`nvidia/GR00T-N1.7-LIBERO`，每个 suite 一个 ckpt；取代 N1.x 的旧版本）、**Cosmos Policy**
   （`nvidia/Cosmos-Policy-LIBERO-Predict2-2B`）、**LingBot-VA**（`robbyant/lingbot-va-posttrain-libero-long`）、
   新加入的 **DreamZero**（GEAR，14B 视频扩散 WAM，`GEAR-Dreams/DreamZero-DROID`，无 LIBERO，仿真评测为 DROID
   sim-evals），以及发布后的 **GR00T 2（N2）**（基于 DreamZero）。
   其中 GR00T N1.7、Cosmos Policy、LingBot-VA 另做一次完整训练，用我们自己的配置（按我们的算力定，不必照搬官方 recipe，
   如 Cosmos Policy 官方是 64 张 H100、batch 1920），达到官方微调成绩即算复现；与官方 recipe 的差异记入各模型文档。
   2026-11-30：加入 JEPA 策略线（预测 JEPA 特征空间里的未来，补全“预测什么样的未来”这条对照轴：不预测 / JEPA 特征 /
   单帧图像 / VAE latent 视频 / 测试时规划），全部先 eval + 训练 per-bit 对齐，再做完整训练：**VLA-JEPA**（基于 starVLA，
   Qwen3-VL-2B + V-JEPA2，HF `ginwind/VLA-JEPA`）、**V-JEPA Policy**（冻结 V-JEPA 2.1 + 未来预测器，ckpt 未发布，先 T + P）、
   **JEPA-WAM**（HF `CokeAnd1ce/JEPA_WAM`，另有 π0.5 版）、**V-JEPA 2-AC**（`vjepa2-ac-vitg.pt`，DROID 训练，图像目标 MPC 规划；
   只有真机评测，只做 eval + 训练 per-bit 对齐，不做完整训练）、**LeWorldModel**（`lucas-maes/le-wm`，从像素端到端训练的 JEPA 世界模型，
   预测 loss + SIGReg，约 15M 参数，单卡几小时；PushT / TwoRoom / Reacher / OGBench Cube 上做图像目标 MPC 规划，
   ckpt 和数据在 HF `quentinll/lewm`；是“测试时规划”这一臂在仿真里可完整复现的代表）。前四者共用新的
   `models/backbone/vjepa2`。
   2026-11-30：加入 SmolVLM 系列，全部 eval + 训练 per-bit 对齐后做完整训练，共用新的 `models/backbone/smolvlm`；
   同一个 0.5B 主干配三种动作输出，构成动作头的对照：**SmolVLA**（LeRobot，flow matching 动作专家，
   `HuggingFaceVLA/smolvla_libero`）、**VLA-0-Smol**（VLA-0 配方，文本动作，LIBERO 94.1，`Robot-Learning-Collective/VLA-0-Smol`）、
   **SimVLA**（轻量连续动作头，LIBERO 98.6，`YuankaiLuo/SimVLA-LIBERO`；其受控消融显示训练过程是最大的影响因素）。
2. **算力与环境**：
   - 开发机是 Mac mini，tiny 测试可以在 CPU 或 MPS 上跑。
   - GPU 测试、fixture 导出和训练在哪里跑？集群用 Slurm 还是 k8s？
   - CI 是否能用 GPU runner？
3. 包名和 license：`openram`（已确定）+ Apache-2.0。
4. 里程碑顺序：按 M0→M5 默认顺序。RL 按建议分阶段（RL-0 迭代式 SFT → RL-1 自建 on-policy → RL-2 DSRL，保持 RLinf 插件兼容）。
