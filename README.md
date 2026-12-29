# UniGameAI — 零先验通用不完全信息博弈虚拟机与世界模型系统

`unigameai` 构建一套**零游戏类型先验（Zero Game-Type Prior）**的通用固定粒子池博弈引擎、异构加速虚拟机（`unigame-vm v1.2.0`）与贝叶斯信息集蒙特卡洛树搜索（IS-MCTS）及因果世界模型系统。

## 1. 核心架构与已落地里程碑

- **`vm/` (`unigame-vm v1.2.0`，KISS RISC ISA + 64B 扁平字节码 + 零先验 IS-MCTS)**：
  - **纯 7-Block RISC + 3-VPU 内核（`KERNEL_LEAK_HITS = 0`）**：内核严格收敛为 7 种纯控制流/状态基本块（`GuardJump`、`KeeperOp`、`RandomOp`、`PlayerSelect`、`CallSub`、`RetSub`、`PlayerYield`，配 8 层 `FrameStack`）与 3 个纯数学集合求解器 VPU（`VpuSubsetCompare`、`VpuPartitionTurn/Claim`、`VpuGroupTrickPlay`）。
  - **`<= 64B` 单 L1 缓存行扁平字节码与零寄存器溢出双 Uniform WGSL GPU 后端（`v1.2.0`）**：Pass 2 编译器直接将 AST 编译为 `sizeof(CompiledBlock) == 64B` 的零指针 `Copy` 扁平字节码、降序 `tier` 短路胡牌匹配与 `u32` 位掩码目标索引；WGSL 着色器采用 `160B` `GpuRuleHeader` + `4KB` `GpuCfgOps` 双 Uniform EU 常量缓存与标量移位寄存器调用栈，14 款全品类 `16,384` 局几何平均吞吐较 `v1.0.0` CISC 基线全面反超（**`1T +2.68%`、`16T +1.33%`、`BEST +14.71%`**，较 `v1.1.0` **`BEST +23.38%`**，峰值达 **`58.33M steps/s`**）。
  - **嵌入式强类型 TypeScript 规则编译器（`(mtime, size)` 校验 Oxc 转译缓存 + Boa 沙箱 -> 3-Pass IR）**：100% 游戏规则与牌型流转由外部 `vm/stdlib/*.ts` 与 `vm/games/*.ts` 定义，全量 14 款跨品类博弈冷校验仅 **`217.37 ms`（`15.53 ms/款`）**。
  - **通用零先验信息集蒙特卡洛树搜索（`vm/src/search.rs`）**：零游戏特化代码，内建 L0 单合法动作瞬时响应、MRV + Kuhn 精确二分图零作弊多世界确定化、HyperPlay `1/|A_legal|` 选择因子防上帝视角偏差、观察者 `InfoSetKey` 合并防策略融合、动态奖励尺度归一化与 Cowling 可用性修正 PUCT（`arena` 零先验 Tabula Rasa 96 sims / 8 worlds 对战随机智能体：4×4 图棋盘暗战胜率 **89.1%**、斗地主胜率 **83.3%**、三人无限注德州胜率 **56.2%**）。
  - **零拷贝 C-ABI 动态库、PyTorch 搜索/张量桥与现代深浅色可视化调试器**：`libunigame_vm.so` 与 `vm/python/unigame_vm.py` 提供 `|V| = 1024` 零拷贝张量环境及 `unigame_batch_search` / `ismcts_search` 搜索目标策略分布导出；`vm/ui/debugger.html` 内置深浅色主题切换、交互式 IS-MCTS AI 顾问与一键 AI 落子。
- **`docs/`**：形式化理论规范（`00`~`06`）、跨版本 `16,384` 局同机性能回归账本（`docs/baselines/perf_ledger.json`）及本地归档的 16 篇 GGP / FOSG / Belief-SG 核心文献（`docs/references/`）。
- **`thirdparty/`**：通用博弈与因果语言模型核心参考子模块（`DanLM`、`FableDan`、`Mortal`、`REBEL`）。

## 2. 目录结构

```text
unigameai/
├── vm/                           # unigame-vm v1.2.0 Rust/SIMD/WGSL 通用博弈虚拟机与 IS-MCTS 引擎
│   ├── src/                      # 64B 扁平字节码内核、零先验 IS-MCTS (search.rs)、异构调度器与 C-ABI
│   ├── stdlib/                   # 外部 TypeScript 标准库 (core / cards / patterns / flows / betting)
│   ├── games/                    # 14 款跨品类外部 TypeScript 游戏规则实现
│   ├── python/                   # PyTorch / ctypes 零拷贝批量环境与 IS-MCTS 桥接 (unigame_vm.py)
│   └── ui/                       # 内置现代深浅色可视化调试器与 AI 顾问工作台 (debugger.html)
├── docs/                         # 架构总纲、形式化 ISA 规范、基准账本与 16 篇 GGP 文献库
└── thirdparty/                   # 核心参考子模块 (DanLM / FableDan / Mortal / REBEL)
```

## 3. 快速验证与常用命令

```bash
cd vm

# 1. 编译 Release 二进制与 C-ABI 动态库并运行全量 27 项测试
RUSTFLAGS="-C target-cpu=native" cargo test --release --lib
RUSTFLAGS="-C target-cpu=native" cargo build --release

# 2. 校验全部 14 款外部 TypeScript 游戏规则编译与零拷贝 Python 张量/搜索桥
./target/release/unigame-vm check-ts
python3 -B python/unigame_vm.py --self-test

# 3. 运行零先验 IS-MCTS vs 随机智能体跨品类对战评测
./target/release/unigame-vm arena --rule board_graph_tactics_16 --episodes 32 --sims 96 --worlds 8
./target/release/unigame-vm arena --rule doudizhu_54 --episodes 24 --sims 96 --worlds 8

# 4. 启动内置现代深浅色可视化调试器、交互式 IS-MCTS AI 顾问与异构压测工作台
./target/release/unigame-vm serve --host 127.0.0.1 --port 8765
```
