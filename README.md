# UniGameAI — 零先验通用不完全信息博弈虚拟机与世界模型系统

`unigameai` 构建一套**零游戏类型先验（Zero Game-Type Prior）**的通用固定粒子池博弈引擎、异构加速虚拟机（`unigame-vm v1.1.0`）与贝叶斯信息集搜索 / 因果世界模型系统。

## 1. 核心架构与已落地里程碑

- **`vm/` (`unigame-vm v1.1.0`，ISA 已冻结)**：
  - **纯 7-Block RISC + 3-VPU 内核（`KERNEL_LEAK_HITS = 0`）**：内核严格收敛为 7 种纯控制流/状态基本块（`GuardJump`、`KeeperOp`、`RandomOp`、`PlayerSelect`、`CallSub`、`RetSub`、`PlayerYield`，配 8 层 `FrameStack`）与 3 个纯数学集合求解器 VPU（`VpuSubsetCompare`、`VpuPartitionTurn/Claim`、`VpuGroupTrickPlay`）。
  - **嵌入式强类型 TypeScript 规则编译器（`Oxc + Boa RuntimeLimits -> 3-Pass IR`）**：100% 游戏规则与牌型流转由外部 `vm/stdlib/*.ts` 与 `vm/games/*.ts` 定义（目前已覆盖斗地主、二人斗地主、掼蛋、四川血战麻将、136 张通用麻将、升级/拖拉机、够级、保皇、三国杀 108 扑克、无限注德州扑克、骰盅博弈、4×4 邻接图棋盘暗战、6×6 空间网格连线、非对称盲换牌共 **14 款跨品类博弈**）。
  - **CPU 多核 AVX2/NEON SIMD + WebGPU (WGSL) 异构执行**：内置零依赖现代深浅色可视化调试器与多后端基准工作台（`vm/ui/debugger.html`）。
  - **零拷贝 C-ABI 动态库与 PyTorch 张量桥（`libunigame_vm.so` + `vm/python/unigame_vm.py`）**：基于 `rayon` 与 `torch.frombuffer` 零拷贝输出 `|V| = 1024` 纯整数无先验 Token 序列、候选动作与零和收益张量。
  - **IS-MCTS 零作弊信息集确定化与单原语双边结算（`v1.1.0`）**：内建 `VmState.rng_state` SplitMix64 独立随机流、MRV + Kuhn 增广路精确二分图隐藏牌/隐藏阵营/隐藏摇点重采样、单原语秩 1 零和账本指令 `SettleBilateral`（彻底移除硬编码结算枚举）、2D 定向射线/炮架隔子跳吃图拓扑 `ReachableAlongGraph` 以及 C-ABI 批量粒子克隆与原生推演接口（`unigame_batch_clone_determinize` / `unigame_batch_rollout`）。
- **`docs/`**：形式化理论规范（`00`~`06`）、跨版本 `16,384` 局同机性能回归账本（`docs/baselines/perf_ledger.json`）及本地归档的 16 篇 GGP / FOSG / Belief-SG 核心文献（`docs/references/`）。
- **`thirdparty/`**：通用博弈与因果语言模型核心参考子模块（`DanLM`、`FableDan`、`Mortal`、`REBEL`）。

## 2. 目录结构

```text
unigameai/
├── vm/                           # unigame-vm v1.1.0 Rust/SIMD/WGSL 通用博弈虚拟机
│   ├── src/                      # 零先验 RISC/VPU 内核、3-Pass 编译器、异构调度器与 C-ABI
│   ├── stdlib/                   # 外部 TypeScript 标准库 (core / cards / patterns / flows / betting)
│   ├── games/                    # 14 款跨品类外部 TypeScript 游戏规则实现
│   ├── python/                   # PyTorch / ctypes 零拷贝批量环境桥接 (unigame_vm.py)
│   └── ui/                       # 内置现代深浅色可视化调试器 (debugger.html)
├── docs/                         # 架构总纲、形式化 ISA 规范、基准账本与 16 篇 GGP 文献库
└── thirdparty/                   # 核心参考子模块 (DanLM / FableDan / Mortal / REBEL)
```

## 3. 快速验证与常用命令

```bash
cd vm

# 1. 编译 Release 二进制与 C-ABI 动态库并运行全量测试
RUSTFLAGS="-C target-cpu=native" cargo test --release --lib
RUSTFLAGS="-C target-cpu=native" cargo build --release

# 2. 校验全部 14 款外部 TypeScript 游戏规则编译与零拷贝 Python 张量桥
./target/release/unigame-vm check-ts
python3 python/unigame_vm.py --self-test

# 3. 启动内置现代深浅色可视化调试器与异构压测工作台
./target/release/unigame-vm serve --host 127.0.0.1 --port 8765
```
