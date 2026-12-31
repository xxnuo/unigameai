# UniGameAI — 零先验通用不完全信息博弈虚拟机与世界模型系统

`unigameai` 构建一套**零游戏类型先验（Zero Game-Type Prior）**的通用固定粒子池博弈虚拟机（`unigame-vm v1.4.0`）与尺寸无关因果世界模型训练场基础设施。

## 1. 核心架构与当前能力（`unigame-vm v1.4.0`）

- **纯粹零先验 VM 职责边界（`KERNEL_LEAK_HITS = 0`）**：
  - `vm/` 严格聚焦确定性博弈状态推进、合法动作求解、零先验分词与超高速训练场零拷贝数据供给，不内置神经网络权重、启发式估值或树搜索逻辑，也不耦合任何图形/着色器驱动（GPU 算力 100% 留给 PyTorch 模型训练）。
  - **纯 7-Block RISC + 3-VPU 内核**：内核收敛为 7 种纯控制流/状态基本块（`GuardJump`、`KeeperOp`、`RandomOp`、`PlayerSelect`、`CallSub`、`RetSub`、`PlayerYield`，配 8 层 `FrameStack`）与 3 个纯数学集合求解器 VPU（`VpuSubsetCompare`、`VpuPartitionTurn/Claim`、`VpuGroupTrickPlay`），热路径 100% 读取紧凑 `Copy` 的 `cards_rom`。
  - **64B 扁平字节码、`.ugbc v2` 纯二进制容器、Fuzzer 安全准入与 `UGST` 状态快照**：
    * Pass 2 编译器生成 `sizeof(CompiledBlock) <= 64B` 的零指针 `Copy` 扁平字节码；
    * `.ugbc v2` 纯二进制容器（兼容 `v1`）将 14 款游戏剥离调试串后的总字节码体积压缩至 **`14.5 KB`**（`389 B ~ 3,945 B/款`），静态校验器 `verify_bytecode_static` 证明纯 `GuardJump` 无环、`CallSub` 无递归且调用栈深度 `<= 8`；
    * 内置 Rule Fuzzer 安全准入器 `verify_fuzzer_rule_admission`（C-ABI `unigame_rule_verify_fuzz_safe` / Python `CompiledGameRule.verify_fuzz_safe()`）在微沙箱中拦截非让步死循环、动作组合爆炸与守恒破坏；
    * 关闭 `ts-frontend` 默认特性（`--no-default-features`）即可编译 **`2.13 MiB`** 极简零 JS 依赖的生产级 `libunigame_vm.so`。
  - **超高速零分配训练场引擎与 `|V| = 1024` 零拷贝 PyTorch 桥接**：
    * **稳态 `0 allocs/step`**：热路径消除全部隐式堆分配与冗余清零，配按观察者座位懒追加增量历史缓存 `SeatHistoryCache`；
    * **单次 FFI + 单次 Rayon 屏障融合**：`unigame_batch_encode_all` 与 `unigame_batch_step_and_encode` 在状态驻留 L1D Cache 时一步完成推演与全量编码，16 核峰值超 **`1.0M env_steps/s`**，8 核单 Batch 14 规则异构混训纯 FFI 达 **`757k env_steps/s`**；
    * **数据正确性 100% 闭环**：`ACTION_TOKEN_STRIDE = 40` + `action_token_lens` + `macro_bucket` 分层保底采样实现 **`0.00%`** 动作截断；统一 13 容器真值源实现 Pointer Belief 锚点与 Sinkhorn 守恒 **`0.00%`** 失配；补齐终局 `last_event_tokens` 旁路与非重置幂等锁、51 桶对数对称收益 Two-Hot 目标（`SYMLOG_51_CENTERS`）、相对根节点 `extract_leaf_deltas` 与显式 `history_ntp_starts..history_ntp_ends`；
    * **单 Batch 异构混训 + 锁页异步双缓冲**：`MultiRuleVectorizedEnv` 原生在同一连续张量 Batch 内混训 14 款基础游戏与热插拔（`upsert_rule`）的 Fuzzer 合成规则；`AsyncDoubleBufferedEnv` 提供双子环境 Ping-Pong 重叠与 CUDA 锁页内存异步 H2D DMA（主线程等待 VM 时间占比降至 **`~1.2%`**）。
  - **外部搜索零作弊确定化原语**：全量观察者可见 `InfoSetKey`（严防暗中断与隐藏寄存器侧信道）、`resample_hidden_for_observer` / `resample_hidden_into`（MRV + Kuhn 精确二分图与锁牌演绎一致）、共享只读历史 `clone_determinize` 与 `UGST` 二进制快照。
  - **内置现代深浅色可视化调试器**：`vm/ui/debugger.html`（`unigame-vm serve`）提供规则热编辑、单步/撤销、视角切换、信念重采样校验、`.ugbc` / `UGST` 差分审计与纯 CPU SIMD 压测工作台。
- **`docs/`**：架构总纲与形式化规范（`00`~`06`）、性能基线与回归账本（`docs/baselines/perf_ledger.json`）及本地归档的核心文献（`docs/references/`）。
- **`thirdparty/`**：通用博弈与因果语言模型参考子模块（`DanLM`、`FableDan`、`Mortal`、`REBEL`）。

## 2. 目录结构

```text
unigameai/
├── vm/                           # unigame-vm v1.4.0 纯 Rust/SIMD/Rayon 通用博弈虚拟机与训练场引擎
│   ├── src/                      # 64B 扁平字节码内核、.ugbc v2/UGST 容器、|V|=1024 分词器与 31 个 C-ABI 导出
│   ├── examples/                 # 热路径堆分配探针与融合吞吐基准 (bench_alloc_probe.rs)
│   ├── stdlib/                   # 外部 TypeScript 标准库 (core / cards / patterns / flows / betting)
│   ├── games/                    # 14 款跨品类外部 TypeScript 游戏规则实现
│   ├── python/                   # 零拷贝 PyTorch 桥接 (unigame_vm.py)、训练场基准与四头混训烟测 (smoke_train_unicardlm.py)
│   └── ui/                       # 内置现代深浅色可视化调试器 (debugger.html)
├── docs/                         # 架构总纲、形式化 ISA 规范、训练场性能账本与文献库
└── thirdparty/                   # 参考子模块 (DanLM / FableDan / Mortal / REBEL)
```

## 3. 快速验证与常用命令

```bash
cd vm

# 1. 编译 Release 二进制与 C-ABI 动态库并运行全量 39 项单元测试（含 KERNEL_LEAK_HITS == 0 审计）
cargo test --release
cargo build --release

# 2. 验证零 JS 依赖的极简 .ugbc v2 生产动态库构建（~2.13 MiB）
cargo build --release --lib --no-default-features

# 3. 校验全部 14 款外部 TypeScript 游戏规则编译、打包 .ugbc v2 与跨实现差分审计
./target/release/unigame-vm check-ts
./target/release/unigame-vm verify-diff --rule all --episodes 32

# 4. 运行 Python 零拷贝 PyTorch 桥接自测与 200 步四头 UniCardLM + FastLeafHead 14+2 混训烟测
uv run python -B python/unigame_vm.py --self-test
RAYON_NUM_THREADS=8 uv run python -B python/smoke_train_unicardlm.py

# 5. 运行热路径零分配探针与训练场基准测试
cargo run --release --example bench_alloc_probe
RAYON_NUM_THREADS=8 uv run python -B python/bench_training_ground.py

# 6. 启动内置可视化调试器
./target/release/unigame-vm serve --host 127.0.0.1 --port 8765
```
