# UniGameAI 模型训练整套方案与操作手册（`v1.5.0` Training Stack）

本文档是 UniGameAI 完整训练与评测流水线（`vm/` -> `fuzzer/` -> `model/` -> `train/` -> `search/`）的正式架构说明与一线操作手册，覆盖设计红线、五大子系统协作闭环、模型参数与显存规格、R-NaD 四项联合损失与三防偷背机制、三套开箱即用配置、本机 CPU / 单卡 GPU / 多卡 DDP 一键启动与续训运维、Zero-Shot 陌生新规评测及核心避坑清单。

---

## 1. 总体架构与四条不可突破的设计红线

UniGameAI 的目标是用**同一套神经网络权重**，在不提供任何游戏名称或规则类型标签的前提下，于单台普通硬件 `0 ~ 9s`（硬截断 `7.5s`）内完成跨游戏与未见过陌生新规（Zero-Shot）的高水平不完全信息博弈决策。整套训练系统严格死守以下四条红线：

1. **零游戏类型先验（Zero Game-ID）**：
   - 模型输入与推理接口绝不接收游戏名称、`rule_index`、固定人数或领域硬编码特征；
   - `MultiRuleVectorizedEnv` 返回的 `rule_indices` 在 `train/` 中**仅用于监控分桶统计**，在 `search/` 中完全剥离；
   - 所有规则语义均通过 `|V| = 1024` 闭集整型词表上的声明式规则前缀（Rule Prefix）+ 观测历史 + 合法动作结构化 Token 表达。
2. **固定守恒牌池（Fixed Conservation Pool）**：
   - 每张牌/筹码/实体在所有容器（`0..9` 座位手牌区 + `10..12` 公共隐藏区）间严格守恒；
   - 信念头通过 13 容器指针交叉注意力 + 5 步对数域 Sinkhorn-Knopp 双随机投影强行满足边缘容量与未见余牌数守恒（`max_row_err < 1e-2`, `max_col_err < 1e-2`）。
3. **单一模型 + 单一确定性 VM（`KERNEL_LEAK_HITS == 0`）**：
   - 全流程只维护唯一的 `UniCardLM` + 轻量 `FastLeafHead`（`< 0.22M`），由唯一的纯 Rust/SIMD/Rayon 确定性内核 `unigame-vm` 提供推演、分词、确定化（`clone_determinize`）与叶特征提取（`extract_leaf_deltas`）；
   - `vm/` 不含任何神经网络权重、启发式估值、树搜索或图形驱动代码，GPU 算力 100% 留给 PyTorch 训练与推理。
4. **普通硬件 `0 ~ 9s`（硬截断 `7.5s`）Anytime 搜索预算**：
   - 树搜索内部**零 Transformer 前向调用**：根节点仅执行 1 次 `UniCardLM`（复用前缀 KV-Cache）输出 `z_root`、`belief_probs` 与 Top-16 动作先验；
   - 树内节点严格按 `(infoset_key, current_seat)` 合并并按 64-bit `action_signatures` 索引统计量（防 Strategy Fusion 与偷看暗牌），叶节点批量调用 `extract_leaf_deltas` + `< 0.22M FastLeafHead` 估值，配合 L0/L1/L2/L3 四档调度与墙钟硬超时保护。

---

## 2. 五大子系统协作闭环

```text
  +--------------------+        .ugbc v2 (train / eval_holdout 严格隔离)
  |  1. vm/ (Rust VM)  |<-------------------------------------------+
  |  7-Block RISC+3VPU |                                            |
  |  |V|=1024 零拷贝   |----> AsyncDoubleBufferedEnv (Ping-Pong)    |
  |  clone_determinize |      + MultiRuleVectorizedEnv (14+Fuzzer)  |
  +---------+----------+                     |                      |
            |                                v                      |
            |               +----------------------------------+    |
            |               | 2. fuzzer/ (4 范式程序化规则合成)  |----+
            |               | shedding / trick_taking /        |
            |               | partition_draw / betting_showdown|
            |               | verify_fuzz_safe + upsert_rule   |
            |               +----------------------------------+
            |                                |
            v                                v
  +--------------------+          +----------------------------------+
  | 3. model/          |<-------->| 4. train/ (UniCardTrainer)       |
  | UniCardLM (15-30M) | 联合反传 | Stage-1 离线预热 + Stage-2 R-NaD |
  | FastLeafHead(<0.22M)|         | V-trace/NeuRD + OpponentLeague   |
  | 4 头 + KV-Cache    |          | 10% 离线回流 + Checkpoint/DDP     |
  +---------+----------+          +----------------+-----------------+
            |                                      |
            |          统一格式 latest.pt           |
            +------------------+-------------------+
                               v
            +--------------------------------------------------+
            | 5. search/ (AnytimeISMCTSSearcher + EvalArena)   |
            | 贝叶斯粒子重加权 + L0/L1/L2/L3 调度 (<= 7.5s)     |
            | 经典 14 游戏 + Zero-Shot eval_holdout 对称换座评测 |
            +--------------------------------------------------+
```

各子系统职责边界与代码位置：

| 子系统 | 目录与核心入口 | 关键职责与接口契约 |
| :--- | :--- | :--- |
| **底层虚拟机** | `vm/` (`vm/python/unigame_vm.py`) | 确定性推演、`verify_fuzz_safe` 准入、38 项零拷贝 PyTorch 张量视图、`upsert_rule` 热插拔、`AsyncDoubleBufferedEnv`、`clone_determinize`、`extract_leaf_deltas` |
| **程序化规则合成器** | `fuzzer/` (`fuzzer/cli.py`, `generators.py`, `pool.py`) | 4 大正交博弈范式族合成 Raw IR -> 编译 `.ugbc v2` -> `verify_fuzz_safe` 准入；`train` 与 `eval_holdout` 种子空间 + `checksum64` 双重硬隔离；`LiveFuzzerFeeder` 后台热插拔 |
| **统一因果世界模型** | `model/` (`unicard_lm.py`, `fast_leaf.py`, `sinkhorn.py`, `layers.py`, `config.py`) | RoPE + Pre-RMSNorm + SwiGLU + SDPA + 增量 KV-Cache；NTP / Pointer Belief(Sinkhorn) / 51 桶 Value(+3 种 `UtilitySpec`) / Two-Stage Policy(`ArgmaxVal*`) 四头；`< 0.22M FastLeafHead` |
| **生产训练引擎** | `train/` (`cli.py`, `trainer.py`, `losses.py`, `trajectory.py`, `league.py`, `offline_replay.py`, `config.py`) | Preflight 门禁、离线回流录制、Stage-1 冷启动预热 + Stage-2 R-NaD + V-trace/NeuRD + 异构对手联盟 + 动态 Fuzzer 热插拔 + AMP/DDP + 原子 Checkpoint/续训 |
| **搜索与评测靶场** | `search/` (`cli.py`, `is_mcts.py`, `bayesian_weights.py`, `agents.py`, `arena.py`) | `Belief + ChoiceFactor` 粒子权重 + ESS 监控；L0/L1/L2/L3 Anytime IS-MCTS；`load_agent_from_checkpoint`；经典游戏与未见过 `eval_holdout` 对称换座评测 |

---

## 3. 模型规格表与显存估算

`model/config.py` 内置四档 `UniCardLM` 预设，全部严格保持 `|V| = 1024` 词表与四大尺寸无关输出头，并自动匹配紧凑的 2 层残差 MLP `FastLeafHead`（参数量全部 `< 0.22M`，远低于 `< 0.40M` 上限）：

| 预设名 | `d_model` | `n_layers` | `n_heads` | `ffn_hidden` | `UniCardLM` 精确参数量 | `FastLeafHead` 精确参数量 | 典型定位 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `tiny` | 128 | 4 | 4 | 384 | `1,236,278` (`1.24M`) | `177,683` (`0.178M`) | 本机 CPU 端到端闭环验证与 CI 回归 |
| `small` | 256 | 6 | 8 | 768 | `6,289,974` (`6.29M`) | `190,099` (`0.190M`) | 轻量单卡快速消融与算法调试 |
| `base` | 384 | 8 | 8 | 1536 | **`21,257,014` (`21.26M`)** | `202,515` (`0.203M`) | **默认单卡生产主模型（严格落在 `15M ~ 30M`）** |
| `large` | 512 | 7 | 8 | 1536 | **`27,849,782` (`27.85M`)** | `214,931` (`0.215M`) | 多卡 DDP 大算力上限主模型（严格落在 `15M ~ 30M`） |

对应三套开箱即用 YAML 配置的静态内存/显存估算（由 `train.trainer.estimate_memory_budget_mb` 实测计算）：

| 配置文件 | 预设 / 精度 | `minibatch` × `max_seq_len` | 权重+AdamW+梯度 | League 参考/快照 | 估算激活峰值 | 估算总占用 |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: |
| `configs/train_dev_cpu.yaml` | `tiny` / `FP32` | `16 × 512` | `21.58 MiB` | `9.43 MiB` | `128.00 MiB` | **`159.01 MiB`** |
| `configs/train_single_gpu_20m.yaml` | `base` / `BF16` | `64 × 2048` | `327.45 MiB` | `81.09 MiB` | `6,144.00 MiB` | **`6,552.54 MiB` (~6.4 GiB)** |
| `configs/train_multi_gpu_30m.yaml` | `large` / `BF16` | `64 × 2048` (×2 accum) | `428.23 MiB` | `106.24 MiB` | `7,168.00 MiB` | **`7,702.47 MiB` (~7.5 GiB/卡)** |

> 注：单卡 24GB 显存（RTX 4090 / A100 / H100）运行 `base 21.26M`（`~6.4 GiB`）或 `large 27.85M`（`~7.5 GiB`）均有充足余量，可按需调大 `optim.minibatch_size` 或开启更长序列。

---

## 4. 四项联合损失与三防偷背机制

### 4.1 四项联合损失（`train/losses.py`）

每次优化步联合优化 `UniCardLM` 四大输出头与 `FastLeafHead`：

$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{R-NaD}} + \lambda_{\text{ntp}} \mathcal{L}_{\text{NTP}} + \lambda_{\text{bel}} \mathcal{L}_{\text{Belief}} + \lambda_{\text{leaf}} \mathcal{L}_{\text{Leaf}}$$

1. **R-NaD 正则纳什动态 + V-trace / NeuRD（$\mathcal{L}_{\text{R-NaD}}$）**：
   - 逐座位奖励正则变换：$\tilde{r}_t = r_t - \eta \bigl(\log \pi_\theta(a_t \mid s_t) - \log \pi_{\text{reg}}(a_t \mid s_t)\bigr)$，每 `rnad.reg_sync_interval` 步将主学习者同步到冻结参考网络 $\pi_{\text{reg}}$（外层迭代逼近纳什均衡）；
   - 结合行为策略 $\mu$ 的截断重要性采样（`vtrace_rho_bar`, `vtrace_c_bar`）计算逐座位反事实目标 $v_t^{\text{target}}$ 与优势 $A_t$，**仅在主学习者执子步（`is_learner_mask == True`）施加策略梯度**，从源头消除多人与团队博弈的搭便车噪声；
   - 策略梯度采用 NeuRD 阈值裁剪（`neurd_clip`）+ 熵正则（`entropy_coef`）+ Stage-1/Stage-2 一致性辅助项（`stage1_aux_coef`）；
   - 价值头监督使用基于 `SYMLOG_51_CENTERS` 的 51 桶 Two-Hot 软交叉熵（混合 R-NaD V-trace 目标与 VM 原生终局分桶目标 `vm_terminal_value_mix`）；被 `TERM_TRUNCATED_MAX_STEPS` 截断的局使用价值网络预测做 bootstrap，绝不误标 0 分。
2. **因果世界模型 NTP 损失（$\mathcal{L}_{\text{NTP}}$）**：
   - 在 `history_ntp_starts..history_ntp_ends` 历史事件区上计算因果自回归交叉熵；
   - 在正常终局步叠加无损 `last_event_tokens` 旁路监督（权重 `lambda_terminal_ntp`），补齐 `auto_reset=True` 瞬时重置前的绝杀/胡牌/摊牌动作序列。
3. **13 容器对数域 Sinkhorn Pointer Belief 损失（$\mathcal{L}_{\text{Belief}}$）**：
   - 对 13 个容器锚点（10 座位 + 3 隐藏区）与 128 种牌型计算亲和度矩阵，经 `softcap * tanh(raw / softcap)`（默认 `softcap = 2.0`）软截断与 5 步对数域 Sinkhorn-Knopp 双随机归一化后，与 VM 13 容器真值分布计算交叉熵 / KL 散度；
   - 全程监控 `sinkhorn_row_err` 与 `sinkhorn_col_err`（硬门禁 `< 1e-2`）。
4. **FastLeaf 蒸馏损失（$\mathcal{L}_{\text{Leaf}}$）**：
   - 冻结根节点表征 `z_root.detach()`，将主干 `SELF` 视角的 51 桶价值分布蒸馏至 `< 0.22M` 的 `FastLeafHead(z_root, leaf_features)`，供搜索树叶节点零 Transformer 快速评估。

### 4.2 三重防偷背与泛化保障机制

1. **实时随机对称置换（`env.permute_symmetry: true`）**：
   - 每次重置局时在 VM 内随机重排花色/牌型/逻辑编号映射，斩断模型对固定牌 ID 或经典牌序的死记硬背。
2. **30%~50% 四范式 Fuzzer 规则动态热插拔**：
   - 单 Batch 同步混训 14 款经典游戏 + 4 大家族程序化合成规则（`shedding`、`trick_taking`、`partition_draw`、`betting_showdown`），Fuzzer 占比固定在 `35% ~ 45%`；
   - 训练期 `LiveFuzzerFeeder` 后台线程持续生成并经 `verify_fuzz_safe(probe_episodes=8, max_actions_cap=4096)` 严格准入的新规，每 `env.fuzzer_swap_interval` 步通过 `upsert_rule()` 无停顿热替换进训练槽位；
   - `eval_holdout` 评测语料使用独立种子空间并显式排除 `train` 集 `checksum64`，确保 Zero-Shot 评测 100% 零泄密。
3. **异构对手联盟（`OpponentLeague`）+ `10%` 离线轨迹回流**：
   - 联盟按配置比例混排 `main`（主策略自博弈）、`past`（历史快照池）、`risk_perturbed`（高低温度/风险偏好扰动对手）与 `random`（随机合法策略），防止多人共谋与循环退化；
   - `offline.mix_ratio: 0.10` 将离线/实盘回流分片按 10% 混入在线小批量，同时在 Stage-1 提供冷启动监督预热（目录为空时自动优雅降级为 `0.0`）。

---

## 5. 四套开箱即用训练配置对比

| 参数项 | `configs/train_dev_cpu.yaml` | `configs/train_rtx5060_8gb_20m.yaml` | `configs/train_single_gpu_20m.yaml` | `configs/train_multi_gpu_30m.yaml` |
| :--- | :--- | :--- | :--- | :--- |
| 适用硬件 | 本机多核 CPU（8~16 核） | 消费级 8GB 单卡 GPU (RTX 5060 等) | 单卡 24GB+ NVIDIA GPU (4090/A100/H100) | 多卡 NVIDIA GPU (DDP `torch.distributed.run`) |
| 模型预设 / 参数量 | `tiny` (`1.24M`) | `base` (`21.26M`) | `base` (`21.26M`) | `large` (`27.85M`) |
| `device` / `amp` / `grad_ckpt` | `cpu` / `none` / `false` | `auto` / `bf16` / **`true`** | `auto` / `bf16` / `false` | `auto` / `bf16` / `false` |
| `env.batch_size` / `max_seq_len` | `32` / `512` | `64` / `2048` | `128` / `2048` | `128` / `2048` (per rank) |
| `env.max_actions` | `128` | `256` | `256` | `256` |
| Fuzzer 占比 / 池大小 / 热插拔间隔 | `35%` / `6` / 每 `20` 步 | `40%` / `32` / 每 `200` 步 | `40%` / `64` / 每 `250` 步 | `45%` / `128` / 每 `200` 步 |
| 离线预热步数 / 混训比例 | `8` 步 / `10%` | `1,000` 步 / `10%` | `2,000` 步 / `10%` | `4,000` 步 / `10%` |
| 总训练步数 / `minibatch` × `accum` | `60` 步 / `16 × 1` | `100,000` 步 / `32 × 2` | `100,000` 步 / `64 × 1` | `250,000` 步 / `64 × 2` (per rank) |
| 学习率 (`lr` -> `min_lr`) | `1.0e-3` -> `1.0e-4` | `3.0e-4` -> `3.0e-5` | `3.0e-4` -> `3.0e-5` | `2.5e-4` -> `2.0e-5` |
| R-NaD $\eta$ / 参考同步间隔 | `0.2` / `20` 步 | `0.2` / `400` 步 | `0.2` / `500` 步 | `0.2` / `1,000` 步 |
| 联盟快照上限 / 存档间隔 | `4` / `20` 步 | `8` / `1,000` 步 | `12` / `1,000` 步 | `16` / `2,000` 步 |

---

## 6. 一键启动、断点续训、日志监控与评测命令

### 6.1 一键全链路脚本（推荐）

根目录提供 `scripts/run_training_pipeline.sh`，自动完成：`libunigame_vm.so` 检查与按需编译 -> 隔离 `train` & `eval_holdout` Fuzzer 语料生成与 `inspect` -> `preflight` 门禁 -> 离线样本录制 -> 训练 ->（`dev-cpu` 含自动断点续训验证）-> 经典游戏 + Zero-Shot 陌生新规 IS-MCTS 评测。

```bash
# 1. 本机 CPU 端到端闭环验证（约 1~2 分钟，包含生成、预检、录包、60 步训练、+10 步续训、7 规则 IS-MCTS 评测）
./scripts/run_training_pipeline.sh dev-cpu --run-dir .tmp/scratch/e2e_dev_cpu_run

# 2. 仅跑预检（检查 VM、隔离 Fuzzer 池、5 头梯度、Sinkhorn 误差与显存估算）
./scripts/run_training_pipeline.sh preflight-only --config configs/train_single_gpu_20m.yaml --run-dir .tmp/scratch/preflight_20m

# 3. 消费级 8GB 单卡生产训练（21.26M base + gradient_checkpointing, RTX 5060 实测 ~4.2 GiB VRAM）
./scripts/run_training_pipeline.sh single-gpu-8gb --run-dir .tmp/scratch/prod_rtx5060_8gb_20m

# 4. 24GB+ 单卡生产训练（21.26M base, BF16 AMP, CUDA 锁页双缓冲）
./scripts/run_training_pipeline.sh single-gpu --run-dir .tmp/scratch/prod_single_gpu_20m

# 5. 多卡 DDP 生产训练（27.85M large, 4 卡 torch.distributed.run）
./scripts/run_training_pipeline.sh multi-gpu --gpus 4 --run-dir .tmp/scratch/prod_multi_gpu_30m
```

### 6.2 分步 CLI 命令与断点续训

```bash
# 生成隔离的 train 与 eval_holdout Fuzzer 语料库
uv run python -m fuzzer.cli generate --count 64 --split train --out .tmp/scratch/fuzzer_train_64
uv run python -m fuzzer.cli generate --count 8 --split eval_holdout --exclude-dir .tmp/scratch/fuzzer_train_64 --out .tmp/scratch/fuzzer_eval_8
uv run python -m fuzzer.cli inspect --dir .tmp/scratch/fuzzer_train_64 --verify-fuzz-safe

# 训练前门禁预检
uv run python -m train.cli preflight --config configs/train_single_gpu_20m.yaml --steps 4

# 录制离线回流样本（供 Stage-1 预热与 10% 离线混训）
uv run python -m train.cli record --config configs/train_single_gpu_20m.yaml --out .tmp/scratch/offline_replay_prod --steps 128

# 单卡启动训练 & 任意字段临时覆盖
uv run python -m train.cli train \
  --config configs/train_single_gpu_20m.yaml \
  --override optim.minibatch_size=128 \
  --override checkpoint.out_dir=.tmp/scratch/run_20m

# 断点续训（完整恢复模型、FastLeafHead、reg_model、AdamW、LR Scheduler、League 状态与 RNG）
uv run python -m train.cli train \
  --config configs/train_single_gpu_20m.yaml \
  --resume .tmp/scratch/run_20m/latest.pt

# 多卡 DDP 断点续训
uv run python -m torch.distributed.run --standalone --nproc_per_node=4 -m train.cli train \
  --config configs/train_multi_gpu_30m.yaml \
  --resume .tmp/scratch/run_30m/latest.pt
```

### 6.3 实时日志与指标监控

每次训练在 `checkpoint.out_dir` 下自动落盘：
- `latest.pt` / `best.pt` / `step_XXXXXXX.pt`（原子临时文件替换写入，防断电损坏，自动按 `keep_last_k` 滚动清理）；
- `metrics.jsonl` 与 `metrics.csv`（记录 `step`, `phase`, `lr`, `loss_total`, `loss_rnad`, `loss_policy`, `loss_value`, `loss_ntp`, `loss_belief`, `loss_leaf`, `entropy`, `kl_to_reg`, `mean_rho`, `learner_fraction`, `sinkhorn_row_err`, `sinkhorn_col_err`, `grad_norm`, `fuzzer_swaps`, `env_steps_per_sec`, `step_time_ms`）。

```bash
# 快速查看最近训练指标
tail -n 20 .tmp/scratch/e2e_dev_cpu_run/checkpoints/metrics.csv
```

### 6.4 Zero-Shot 陌生新规与经典游戏评测

```bash
# 用任意真实训练产出的 latest.pt 直接运行经典 3 游戏 + 隔离 eval_holdout 新规的对称换座评测
uv run python -m search.cli eval \
  --config configs/train_single_gpu_20m.yaml \
  --checkpoint .tmp/scratch/run_20m/latest.pt \
  --agent ismcts \
  --opponent random \
  --games doudizhu_54,mahjong_136,texas_holdem_nlh_52 \
  --holdout-dir .tmp/scratch/fuzzer_eval_8 \
  --episodes 2 \
  --hard-timeout 7.5 \
  --out .tmp/scratch/eval_20m_report.json

# 单步搜索吞吐与硬超时压测（可加 --unseen 强制测试 L3 陌生新规模式）
uv run python -m search.cli bench-search \
  --checkpoint .tmp/scratch/run_20m/latest.pt \
  --games doudizhu_54,mahjong_136,texas_holdem_nlh_52 \
  --steps 5 \
  --hard-timeout 7.5 \
  --unseen
```

---

## 7. 实测基线汇总与 CUDA 迁机说明

### 7.1 本机 16 核 CPU 真实端到端实测结果

在 16 核 `x86_64` CPU / 31Gi RAM、无本地 NVIDIA GPU 的环境下，执行完整测试与 `./scripts/run_training_pipeline.sh dev-cpu --run-dir .tmp/scratch/e2e_dev_cpu_run`（总耗时 **`1m47s`**），实测结果如下：

| 验证维度 | 实测指标与门禁结果 |
| :--- | :--- |
| **底层 VM 无回退** | `cargo test --release` **39/39 通过**（`1.04s`），`KERNEL_LEAK_HITS == 0` |
| **全栈 Python 单元测试** | `test_fuzzer` + `test_model` + `test_train` + `test_search` + `test_e2e_pipeline` 共 **41/41 通过**（`32.38s`） |
| **Fuzzer 隔离语料合成** | `train` `6/6` 通过（`100.0%`, `5.2 KiB`, `0.006s`）；`eval_holdout` `4/4` 通过（`100.0%`, `2.6 KiB`, `0.003s`）；4 大家族全覆盖，`checksum64` 重叠 **`0`** |
| **Preflight 门禁** | `PASS`（`7.791s`）；20 规则混训池（14 经典 + 6 Fuzzer）；5 头最大梯度全正（`ntp=4.013`, `belief=0.196`, `value=0.900`, `policy=0.329`, `leaf_distill=1.849`）；Sinkhorn 误差 `row=3.81e-6`, `col=1.19e-7`；`upsert_rule` 热插拔 PASS |
| **离线样本录制** | `32` 异步 env 步产出 `38` 条完成转移（`4` 正常终局、`0` 截断、`1` 分片，`10.007s`） |
| **60 步训练 + 10 步续训** | Stage-1 离线 `8` 步 + Stage-2 在线 `52` 步（`47.265s`, `1,088` env steps）+ `--resume latest.pt` 增量 `10` 步至 `step 70`（`12.750s`）；`loss` 由 `9.0117` (step 8) 降至 `4.8495` (step 70, `best_loss=3.0382`)；0 NaN/Inf；5 头梯度全程非零；最大 Sinkhorn 误差 `row=4.94e-3 < 1e-2`, `col=7.15e-7`；热插拔 `3` 次、`reg_sync=5`、快照 `3` 个、4 类联盟角色全参与 |
| **Zero-Shot IS-MCTS 评测** | 7 规则（3 经典 + 4 未见过 Fuzzer 家族）共 `27` 局对称换座、`1,205` 决策步（`19.19s`）：**`100.0%` 合法率（`0` 非法）**、**`0.0000` 最大零和误差**、`27/27` 正常终局；经典 3 游戏胜率 `65.0%`（`doudizhu_54` `100%`、`texas_holdem_nlh_52` `66.7%`、`mahjong_136` `37.5%`）；未见过 Fuzzer 新规非必应步 **100% 自动直入 L3**（`L0:45, L1:0, L2:0, L3:112`）；决策延迟 `P50=75.7ms`, `P95=113.3ms`, `Max=172.8ms`（远低于 `1,500ms` 硬阈值，`0` 超时） |
| **KV-Cache 与大牌池单测** | KV-Cache 增量与全序列最大数值误差 `< 2.3e-6`（门禁 `< 1e-4`）；216 张牌 `gouji_216` 5 步 Sinkhorn 误差 `1.14e-5`（门禁 `< 1e-2`） |

### 7.2 真实 NVIDIA GPU（RTX 5060 8GB, Blackwell `sm_120`）端到端实测基线

在配备 **NVIDIA GeForce RTX 5060（8,151 MiB VRAM, Blackwell `sm_120`, CUDA 13.5 / PyTorch `2.11.0+cu128`）+ 20 核 CPU / 123Gi RAM** 的 GPU 训练机上完成了全量 CUDA 实测：

1. **8GB 显存扫描（`base 21.26M` / `large 27.85M`, BF16）**：

| 配置组合 | 状态 | 峰值已分配显存 (`peak_alloc`) | 峰值预留显存 (`peak_reserved`) | 结论 |
| :--- | :---: | :---: | :---: | :--- |
| `base` + `seq=1024, mb=32, ckpt=False` | PASS | `7,098.9 MiB` | `7,234.0 MiB` | 贴近 8GB 上限 |
| `base` + `seq=2048, mb=32, ckpt=False` | OOM | — | — | 长序列需开启激活检查点 |
| **`base` + `seq=2048, mb=32, ckpt=True`** | **PASS** | **`3,064.9 MiB`** | **`3,532.0 MiB`** | **8GB 黄金甜点（已固化为 `train_rtx5060_8gb_20m.yaml`）** |
| `base` + `seq=2048, mb=64, ckpt=True` | PASS | `5,760.8 MiB` | `6,494.0 MiB` | 8GB 卡满序列大微批可行 |
| `large (27.85M)` + `seq=1024, mb=32, ckpt=True` | PASS | `2,016.8 MiB` | `2,174.0 MiB` | 8GB 卡可稳定运行 27.85M |

2. **RTX 5060 全链路真实验证结果（`configs/train_rtx5060_8gb_20m.yaml`, `21.26M base`）**：

| 验证维度 | RTX 5060 真卡实测指标 |
| :--- | :--- |
| **底层与全栈测试** | Rust `cargo test --release` **39/39**（`0.48s`）；Python 全套测试 **42/42**（含 CUDA FP16 + `gradient_checkpointing` 等价性测试）全绿；`unigame_vm.py --self-test` 真 CUDA 锁页异步 DMA 通过 |
| **VM 训练场融合吞吐** | 12 线程 Rayon：斗地主 **`1.258M env_steps/s`**（纯 FFI `1.447M/s`），14 游戏单 Batch 异构混训 **`1.092M env_steps/s`**（纯 FFI `1.350M/s`）；14 游戏动作截断与 Sinkhorn 失配均为 **`0.00%`** |
| **BF16 & FP16 Preflight** | BF16 与 FP16 + `GradScaler("cuda")` 双模式 **PASS**；46 规则池（14 经典 + 32 Fuzzer）5 头最大梯度全正、Sinkhorn 误差 `3.81e-6 / 4.77e-7`、`upsert_rule` 热插拔 PASS |
| **10,000 步长程真卡训练 (`prod_21m_v2_10k`)** | 启用 `fused=True` CUDA AdamW + 就地 Triton `compile_blocks` + `symlog` 零均值单位方差优势归一化 + BF16 紧凑联盟快照 + `batch_size=128` 翻倍新鲜对局产出，在 78 规则池（14 经典 + 64 Fuzzer）跑满 10,000 步（`652,288` env steps / `~7,700+` 局全正常终局、35 次 Reg 同步、8 个历史快照、64+ 次 Fuzzer 热插拔）：`GPU-Util 99%`，运行显存仅 **`2.40 GiB / 8.15 GiB`**，世界模型 `loss_ntp` 下探至 **`0.4939`**，`Sinkhorn` 全程 `<= 5.84e-3 < 1e-2`，0 NaN/Inf |
| **Step-10,000 13 规则 A/B 评测（5 经典 + 8 陌生新规，94 局对称换座）** | **零搜索 `PolicyOnly` (`9.5ms/步`)**：13 规则总胜率 **`63.8%`**（较 Step-0 `47.9%` 提升 **`+15.9%`**，收益 `+265.4`）；经典 5 游 **`69.4%` 全线正收益**（斗地主 `66.7%`、国标麻将 `75.0%`、德扑 `83.3%`、掼蛋 `62.5%`、拖拉机 `62.5%`）；8 款从未见过的 Zero-Shot Holdout 新规胜率 **`60.3%`**（收益 `+361.3`）。**`Anytime IS-MCTS`（含 `TOK_REL_ALLY` 阵营感知 + 波次 Virtual Loss，`P50=46.2ms`）**：经典 5 游 **`69.4%`**（收益 **`+142.8`**，斗地主 `100%`、德扑 `83.3%`、拖拉机 `75.0%`、国标麻将 `62.5%`），8 款陌生新规收益 `+301.2`，全量 **`100.0%` 合法率**与 **`0.0000` 零和误差** |

3. **多卡 NCCL DDP 说明**：
   - 多卡训练通过 `./scripts/run_training_pipeline.sh multi-gpu --gpus N`（底层 `uv run python -m torch.distributed.run --standalone --nproc_per_node=N -m train.cli train ...`）自动初始化进程组、在 `grad_accum_steps > 1` 时启用 `no_sync()`、首次生成 Fuzzer 语料时由 `rank 0` 落盘并无条件 `dist.barrier()` 同步、并在 `try ... finally` 退出时销毁进程组（已在 2-rank Gloo DDP 双场景实测通过；多卡 NCCL 硬件吞吐待多卡主机就位后直接开跑）。

---

## 8. 核心工程避坑清单

1. **PyTorch CPU `uint16` 算子限制**：VM 零拷贝张量中 `obs_tokens`、`action_tokens`、`last_event_tokens` 等为 `torch.uint16`。在 CPU 上直接调用 `.max()`、`.gather()` 或索引会触发 PyTorch 未实现算子异常，**一律使用 `model.config.safe_to_long(t)` / `safe_to_float(t)`**（先 `.view(torch.int16)` 再转换）。
2. **大牌池 5 步 Sinkhorn 数值溢出/不收敛**：如 `gouji_216` / `baohuang_216` 等 216 张牌局下，未截断的亲和度 logits 会导致 5 步 Sinkhorn 边缘误差飙升；务必保持 `sinkhorn_softcap = 2.0`（`softcap * tanh(raw / softcap)`）并在对数域执行迭代。
3. **冷启动终局稀疏与截断局误标 0 分**：训练开局若直接反传可能全批次无终局样本；必须保留 `optim.prefill_steps >= 16` 或配合 `offline.pretrain_steps` 预热，并对 `TERM_TRUNCATED_MAX_STEPS` 严格走价值网络 bootstrap。
4. **切勿泄露 `rule_indices` 或训练/评测 Fuzzer 种子重叠**：向网络新增特征时严禁传入 `rule_indices` 或游戏名；生成 `eval_holdout` 语料时务必指定 `--split eval_holdout --exclude-dir <train_corpus_dir>`，确保 Zero-Shot 评测真实可信。
5. **多线程 CPU 争抢**：在 CPU 上运行或单卡主机上调优吞吐时，需合理切分 `env.rayon_threads` 与 `env.torch_threads`（例如 16 核机器上 `dev-cpu` 设为 `8 + 8`，GPU 机器上 `4 + 16` 优先给 VM），避免 Rayon 与 OpenMP/PyTorch 线程过度订阅导致上下文切换抖动。
6. **大语料与 Checkpoint 存放路径**：所有 `.ugbc` 缓存、离线回流分片、Checkpoint 与评测报告一律存放在 `.tmp/scratch/`（已被 `.gitignore` 忽略）或仓库外部存储目录，切勿提交到 Git。
