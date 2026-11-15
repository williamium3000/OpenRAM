# Remote Experiment Workflow — Agent 须知

> 把本文放在每个 project 的 `CLAUDE.md` 顶部,或每次开 CC 时贴在开头。
> 核心:**代码本地权威,产物只留远端,ssh 全程连接复用,长任务进 tmux。**

---

## 0. 角色分工

- **本地(我的工作台)**:代码在这里,我用 Grep/Glob/Read 在本地文件系统上搜索和阅读(毫秒级、不烧 ssh)。
- **远端 server(执行场)**:只负责跑实验/吃 GPU,可能**无外网**。代码我同步过去,产物留在那。
- 我**不是**预建索引来看项目,而是按任务**即时** grep/read。所以代码必须本地,否则每次搜索都变成一次 ssh 往返 → 一天上百次 ssh。

## 1. 三类文件,三种待遇(最重要)

| 类型 | 例子 | 策略 |
|------|------|------|
| **代码** | `.py` / configs / scripts | 本地权威,`sync.sh` 单向推到远端 |
| **产物** | ckpt / dataset / embeddings | **永不同步**,只留远端;我从不读其字节 |
| **观测** | `status.json` / `metrics.jsonl` / log | 远端写,我用 ssh `cat`/`tail`/`grep` 读 |

- 我需要的不是 ckpt 的字节,而是**关于它的事实**(存不存在、多大、第几步、metric 多少)——这些都是小文本,一条 ssh 秒回。
- 要 eval/resume ckpt:**把计算推到远端**,只把小结果带回,绝不把大文件拉回本地。

## 2. SSH:连接复用,解决"ssh 次数过多"

`~/.ssh/config` 必须配(只需配一次):

```sshconfig
Host gpu1 gpu2 gpu3
    User <me>
    ControlMaster auto
    ControlPath ~/.ssh/cm-%r@%h:%p
    ControlPersist 10m
    ServerAliveInterval 30
    ServerAliveCountMax 6
```

效果:几百次 `ssh gpuX "cmd"` 只握手一次,之后每条命令亚秒级、不重新认证。
→ 我用 **stateless `ssh host "cmd"`**(每条有干净 stdout + exit code),**不**钻进交互式 ssh 会话。

> stateless 的唯一坑:每条命令是新 shell,`cd`/`conda activate` 不跨命令保留。
> 解法:命令里写全前缀 → `ssh gpu1 "cd ~/proj && conda activate exp && python ..."`,或用 `run.sh` 封装。

## 3. 长实验:进远端 tmux + 写日志

```bash
# 启动:住进 tmux,立刻返回,不阻塞连接
ssh gpu1 "tmux new -d -s expA 'cd ~/proj && conda activate exp && \
          python train.py > runs/expA/train.log 2>&1'"

# 观测(stateless,秒回,有 exit code):
ssh gpu1 "tmux ls"
ssh gpu1 "tail -n 50 ~/proj/runs/expA/train.log"
ssh gpu1 "cat ~/proj/runs/expA/status.json"
ssh gpu1 "nvidia-smi"
```

- 实验住 tmux(抗断连),我「发射后轮询」,不挂着一条 ssh 等结果。
- **读进度优先读 log/`metrics.jsonl`,不要 `capture-pane` 抓屏**(抓屏会被进度条刷乱、没结构)。
- `tmux send-keys` 只在**真·交互场景**(REPL / gdb / 手动救火)才用,不是默认。

## 4. 约定的远端目录结构

```
runs/<exp>/
├── config.yaml      # 本次配置(可读)
├── metrics.jsonl    # 每 step 一行 JSON(我 tail/grep 看进展)← 我的"眼睛"
├── status.json      # {"step":4200,"best":0.91,"state":"running"}
├── train.log        # 文本日志
└── ckpt/            # 大文件,只在远端,我从不碰
```

训练脚本务必把进展写成上面这些**小文本**——这是我在本地"看见"远端发生了什么的唯一桥梁。

## 5. 同步:只推代码,排除大文件

```bash
# sync.sh
rsync -avz --exclude '.git' --exclude 'runs/' --exclude 'data/' \
      --exclude '*.pt' --exclude '*.ckpt' --exclude '__pycache__' \
      ./ gpuX:~/proj/
```

- 改完代码 → 先 `sync.sh` 再跑实验。
- 想近实时同步可用 Mutagen,但**同样排除产物目录**。
- 只有最终小产物(eval.json / 样例图 / 几十 MB adapter)才**按需**手动 `rsync` 拉回。

## 6. 每个 project 必备(帮我少猜)

- 本文 / `CLAUDE.md` 里写清:**哪台 server 干啥、哪台无外网、怎么同步、怎么启动、怎么看状态**。
- 封装脚本:`sync.sh`(只同步代码)、`run.sh <server> <exp>`(tmux 启动)、`watch.sh <server> <exp>`(拉远端状态)。我调脚本比拼裸命令更稳。

---

### TL;DR 给 Agent 的硬约束
1. 代码在本地搜索/编辑;产物**永远只在远端**,不读其字节。
2. 所有远端命令用 stateless `ssh host "cmd"`,靠 ControlMaster 复用连接;**不**进交互式会话。
3. 无外网的 server 别联网/装包。
4. 长任务进 tmux + 写日志;看状态读 `status.json`/`metrics.jsonl`,不抓屏。
5. 跑实验前先 `sync.sh`。
