# UniGameAI — 零先验通用不完全信息博弈虚拟机与世界模型系统

`unigameai` 构建一套**零游戏类型先验（Zero Game-Type Prior）**的通用固定粒子池博弈虚拟机（`unigame-vm v1.3.0`）与尺寸无关因果世界模型训练场基础设施。

## 1. 核心架构与当前能力（`unigame-vm v1.3.0`）

- **纯粹零先验 VM 职责边界（`KERNEL_LEAK_HITS = 0`）**：
  - `vm/` 严格聚焦确定性博弈状态推进、合法动作求解、零先验分词与训练场零拷贝数据供给，不内置神经网络权重、启发式估值或 MCTS 搜索树，也不耦合图形驱动（GPU 算力全部留给 PyTorch 模型训练）。
  - **纯 7-Block RISC + 3-VPU 内核**：内核收敛为 7 种纯控制流/状态基本块（`GuardJump`、`KeeperOp`、`RandomOp`、`PlayerSelect`、`CallSub`、`RetSub`、`PlayerYield`，配 8 层 `FrameStack`）与 3 个纯数学集合求解器 VPU（`VpuSubsetCompare`、`VpuPartitionTurn/Claim`、`VpuGroupTrickPlay`）。
  - **64B 扁平字节码、`.ugbc` 无 JS 运行时与 `UGST` 状态快照**：Pass 2 编译器生成 `sizeof(CompiledBlock) <= 64B` 的零指针 `Copy` 扁平字节码，配静态校验器、`strip_debug` 零字符串 `.ugbc` 容器与守恒校验 `UGST` 二进制快照；关闭 `ts-frontend` 默认特性（`--no-default-features`）即可编译极简无 JS 依赖的 `libunigame_vm.so`。
  - **嵌入式强类型 TypeScript 规则编译器（Oxc 转译缓存 + Boa 沙箱 -> 3-Pass IR）**：全部 14 款跨品类游戏规则均由外部 `vm/stdlib/*.ts` 与 `vm/games/*.ts` 定义，内置纯 CPU SIMD（AVX2 / NEON）+ Rayon 多核并行引擎与零和守恒差分审计（`verify-diff`）。
  - **零拷贝 C-ABI 动态库与 `|V| = 1024` PyTorch 训练场桥接**：`libunigame_vm.so` 与 `vm/python/unigame_vm.py` 通过 `torch.frombuffer` 共享连续内存，导出 `|V| = 1024` 纯整数观测与动作序列、锚点偏移、Sinkhorn 暗牌信念监督目标、64 维 `Fast Leaf` 特征、`InfoSetKey` 哈希、`clone_determinize` 多世界确定化与 `UGST` 槽位存取。
  - **内置现代深浅色可视化调试器**：`vm/ui/debugger.html`（`unigame-vm serve`）提供规则热编辑、单步/撤销、视角切换、信念重采样校验、`.ugbc` / `UGST` 差分审计与纯 CPU SIMD 压测工作台。
- **`docs/`**：形式化理论规范（`00`~`06`）、性能基线账本（`docs/baselines/perf_ledger.json`）及本地归档的 16 篇 GGP / FOSG / Belief-SG 核心文献（`docs/references/`）。
- **`thirdparty/`**：通用博弈与因果语言模型参考子模块（`DanLM`、`FableDan`、`Mortal`、`REBEL`）。

## 2. 目录结构

```text
unigameai/
├── vm/                           # unigame-vm v1.3.0 纯 Rust/SIMD/Rayon 通用博弈虚拟机
│   ├── src/                      # 64B 扁平字节码内核、.ugbc/UGST 容器、|V|=1024 分词器与 C-ABI
│   ├── examples/                 # 热路径堆分配探针等性能验证示例
│   ├── stdlib/                   # 外部 TypeScript 标准库 (core / cards / patterns / flows / betting)
│   ├── games/                    # 14 款跨品类外部 TypeScript 游戏规则实现
│   ├── python/                   # PyTorch / ctypes 零拷贝训练场桥接与基准脚本 (unigame_vm.py)
│   └── ui/                       # 内置现代深浅色可视化调试器 (debugger.html)
├── docs/                         # 架构总纲、形式化 ISA 规范、基准账本与 16 篇 GGP 文献库
└── thirdparty/                   # 参考子模块 (DanLM / FableDan / Mortal / REBEL)
```

## 3. 快速验证与常用命令

```bash
cd vm

# 1. 编译 Release 二进制与 C-ABI 动态库并运行全量单元测试
cargo test --release
cargo build --release

# 2. 验证零 JS 依赖的极简 .ugbc 生产动态库构建
cargo build --release --lib --no-default-features

# 3. 校验全部 14 款外部 TypeScript 游戏规则编译与跨实现差分审计
./target/release/unigame-vm check-ts
./target/release/unigame-vm verify-diff --rule all --episodes 32

# 4. 运行 Python 零拷贝 PyTorch 训练场桥接自测（需先用默认特性构建或加载 .ugbc）
uv run python -B python/unigame_vm.py --self-test

# 5. 启动内置可视化调试器
./target/release/unigame-vm serve --host 127.0.0.1 --port 8765
```
