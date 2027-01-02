# UniGameAI — 零先验通用不完全信息博弈虚拟机与世界模型训练系统

`unigameai` 构建一套**零游戏类型先验（Zero Game-Type Prior）**的通用固定粒子池博弈虚拟机（`unigame-vm v1.4.0`）以及完整的端到端因果世界模型训练、多模型外部强陪练与搜索系统（`v1.6.0` Training Stack：`fuzzer/` + `model/` + `train/` + `search/` + `teachers/`）。

## 1. 核心架构与当前能力

- **纯粹零先验 VM 底座（`unigame-vm v1.4.0`，`KERNEL_LEAK_HITS = 0`）**：
  - `vm/` 严格聚焦确定性博弈状态推进、合法动作求解、零先验分词与超高速训练场零拷贝数据供给，不内置神经网络权重、启发式估值、树搜索逻辑或图形驱动（GPU 算力 100% 留给 PyTorch 训练）。
  - **纯 7-Block RISC + 3-VPU 内核**、`sizeof(CompiledBlock) <= 64B` 扁平字节码、`.ugbc v2` 纯二进制容器（全套 17 款标准游戏含 5 款腾讯欢乐斗地主变体，零内核改动）、`verify_fuzz_safe` 微沙箱安全准入与 `--no-default-features` 零 JS 依赖极简构建（`2.13 MiB`）。
  - **稳态 `0 allocs/step` 与单次 FFI 融合编码**：16 核峰值超 **`1.0M env_steps/s`**（RTX 5060 主机 12 线程斗地主达 `1.258M env_steps/s`）；`MultiRuleVectorizedEnv` 支持 17 款标准游戏 + Fuzzer 热插拔（`upsert_rule`）同批混训，`AsyncDoubleBufferedEnv` 提供双子环境 Ping-Pong 与 CUDA 锁页异步 H2D DMA。
  - **零作弊搜索原语**：全量观察者可见 `InfoSetKey`、`clone_determinize`（遵守 `Belief-SG` 硬演绎与 `known_mask` 锁定）、`extract_leaf_deltas`、`UGST` 快照及内置可视化调试器 `vm/ui/debugger.html`。
- **完整模型训练、外部强陪练与 Zero-Shot 搜索栈（`v1.6.0` Training Stack）**：
  - **`fuzzer/`**：面向 7-Block RISC + 3-VPU 的 4 大正交博弈范式程序化合成器（`shedding` / `trick_taking` / `partition_draw` / `betting_showdown`），100% 经 `verify_fuzz_safe` 准入，严格隔离 `train` 与 `eval_holdout` 种子空间与 `checksum64`，支持训练期后台线程 `LiveFuzzerFeeder` 动态热插拔。
  - **`model/`**：尺寸无关因果世界模型 `UniCardLM`（4 档预设：`tiny 1.24M` / `small 6.29M` / `base 21.26M` / `large 27.85M`，RoPE + Pre-RMSNorm + SwiGLU + SDPA + 增量 KV-Cache），内置 NTP、13 容器 5 步对数域 Sinkhorn Pointer Belief、逐座位 51 桶 Distributional Value（支持 `linear` / `bankruptcy_cap` / `rank_step` 三种推理期免重训效用）、Two-Stage Policy（含 `ArgmaxVal*`）四大输出头与 `< 0.22M` 轻量 `FastLeafHead`。
  - **`teachers/`**：严格隔离于神经网络之外的多模型外部强陪练库与示范录制器（零 Game-ID 泄露、`permute_symmetry=True` 无损 `CARD_DEF` 解码），无缝对接真实神经网络权重（`DouZero-ResNet` + `Bid/Farmer` 覆盖 5 款欢乐斗地主变体、`DanLM_v1` `Dansformer` 覆盖掼蛋）与 4 大跨品类强专家（`DoudizhuHeuristicPro`、`MahjongShantenExpert`、`HoldemEquityExpert`、`ClimbingTrickExpert`），通过 `has_dedicated_teacher()` 门禁杜绝对 Fuzzer/未匹配规则的误污染。
  - **`train/`**：生产级多阶段训练引擎 `UniCardTrainer`（`preflight` 门禁、`record` 离线回流录制、AlphaStar 范式专家 BC 与纯净 R-NaD + V-trace/NeuRD 解耦、四项联合损失 + 异构对手联盟 `OpponentLeague` 含 `ROLE_TEACHER` + 实时 Fuzzer 热插拔 + 离线示范混训 + BF16/FP16 AMP + `compile_blocks` + NCCL DDP + 原子 Checkpoint 续训）。
  - **`search/`**：`0 ~ 9s`（硬截断 `7.5s`）Anytime 贝叶斯信息集搜索器（L0/L1/L2/L3 四档调度、树内零 Transformer、`TOK_REL_ALLY` 2v2 阵营感知、`Belief + ChoiceFactor` 粒子权重与 ESS 监控、`infoset_keys` + `action_signatures` 防 Strategy Fusion）与经典/Zero-Shot/黄金外部强教师靶场 `EvalArena`（`scripts/eval_vs_teachers.py`）。
- **`docs/`**：架构总纲与形式化规范（`00`~`06`）、完整模型训练方案与运维手册（`docs/07_training_pipeline_and_playbook.md`）、性能基线台账（`docs/baselines/perf_ledger.json`）及本地归档核心文献（`docs/references/`）。
- **`thirdparty/`**：参考子模块（`DanLM`、`FableDan`、`Mortal`、`REBEL`）。

## 2. 目录结构

```text
unigameai/
├── vm/                           # unigame-vm v1.4.0 纯 Rust/SIMD/Rayon 通用博弈虚拟机与训练场引擎
│   ├── src/                      # 64B 扁平字节码内核、.ugbc v2/UGST 容器、|V|=1024 分词器与 31 个 C-ABI 导出
│   ├── examples/                 # 热路径堆分配探针与融合吞吐基准 (bench_alloc_probe.rs)
│   ├── stdlib/                   # 外部 TypeScript 标准库 (core / cards / patterns / flows / betting)
│   ├── games/                    # 17 款跨品类外部 TypeScript 游戏规则（含 5 款欢乐斗地主变体）
│   ├── python/                   # 零拷贝 PyTorch 桥接 (unigame_vm.py)、训练场基准与烟测脚本
│   └── ui/                       # 内置现代深浅色可视化调试器 (debugger.html)
├── fuzzer/                       # 4 范式程序化规则合成器、隔离语料库管理与 LiveFuzzerFeeder 热插拔
├── model/                        # UniCardLM (tiny/small/base 21.26M/large 27.85M) 与 <0.22M FastLeafHead
├── teachers/                     # 零 Game-ID 隔离外部强陪练库 (DouZero-ResNet / DanLM_v1 / 跨品类强专家) 与示范录制
├── train/                        # R-NaD + 专家 BC 解耦 + 四项联合损失 + OpponentLeague + 离线回流 + AMP/DDP 训练器
├── search/                       # 0~9s Anytime 贝叶斯 IS-MCTS 搜索器与跨游戏 / Zero-Shot 评测靶场
├── configs/                      # 开箱即用训练配置 (dev_cpu / rtx5060_8gb_20m / rtx5060_8gb_20m_teachers / single_gpu_20m / multi_gpu_30m)
├── scripts/                      # 一键训练流水线 (run_training_pipeline.sh)、里程碑与强教师黄金靶场 (eval_vs_teachers.py)
├── tests/                        # 跨子系统单元测试与全链路集成测试 (61 项，覆盖 fuzzer/model/teachers/train/search/e2e)
├── docs/                         # 架构总纲、ISA 规范、性能台账与训练运维手册 (00 ~ 07)
└── thirdparty/                   # 参考子模块 (DanLM / FableDan / Mortal / REBEL)
```

## 3. 快速上手与常用命令

### 3.1 一键运行端到端训练与 Zero-Shot 评测流水线

完整训练方案、超参解释、显存估算与上卡运维请详见 [`docs/07_training_pipeline_and_playbook.md`](docs/07_training_pipeline_and_playbook.md)。

```bash
# 1. 本机 CPU 一键端到端闭环（自动检查 VM -> 隔离 Fuzzer 合成 -> Preflight -> 离线录包 -> R-NaD 训练 -> 续训校验 -> Zero-Shot IS-MCTS 评测）
./scripts/run_training_pipeline.sh dev-cpu --run-dir .tmp/scratch/e2e_dev_cpu_run

# 2. 消费级 8GB 单卡 GPU 训练（base 21.26M + grad_ckpt, RTX 5060 实测 ~4.2 GiB / 100% GPU 利用率）
./scripts/run_training_pipeline.sh single-gpu-8gb --run-dir .tmp/scratch/prod_rtx5060_8gb_20m

# 3. 24GB+ 单卡 GPU 生产训练（base 21.26M, BF16 AMP, CUDA 锁页双缓冲）
./scripts/run_training_pipeline.sh single-gpu --run-dir .tmp/scratch/prod_single_gpu_20m

# 4. 多卡 GPU DDP 生产训练（large 27.85M, torch.distributed.run）
./scripts/run_training_pipeline.sh multi-gpu --gpus 4 --run-dir .tmp/scratch/prod_multi_gpu_30m

# 5. 仅执行环境与模型预检（可用于上卡前显存与 5 头梯度自检）
./scripts/run_training_pipeline.sh preflight-only --config configs/train_rtx5060_8gb_20m.yaml
```

### 3.2 分模块验证与全量回归测试

```bash
# 1. 编译 VM Release 动态库并运行 Rust 全量 39 项单元测试（含 KERNEL_LEAK_HITS == 0 审计）
(cd vm && cargo test --release && cargo build --release)

# 2. 运行全部 Python 跨模块单测与端到端集成测试（61 项）
uv run python -m unittest discover -s tests -p "test_*.py" -v

# 3. 校验全部 17 款外部 TypeScript 游戏规则编译、打包 .ugbc v2 与差分审计
(cd vm && ./target/release/unigame-vm check-ts && ./target/release/unigame-vm verify-diff --rule all --episodes 32)

# 4. 录制外部强教师匿名示范池并运行黄金靶场评测（DouZero-ResNet / DanLM_v1 / 跨品类强专家）
uv run python -m teachers.generate_demos --out .tmp/scratch/teacher_demos_17g --episodes-per-rule 40
uv run python scripts/eval_vs_teachers.py --agent policy --episodes 3 --device auto

# 5. 启动内置可视化调试器
(cd vm && ./target/release/unigame-vm serve --host 127.0.0.1 --port 8765)
```
