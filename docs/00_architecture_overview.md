# EasyCardAI Next (`UniCard`) — 阶段性架构决策总纲

> 状态：阶段性设计共识已锁定（v0.2 文献落地版）
> 目录：`unigameai/docs/`
> 配套详细规范与本地文献库：
> - [`01_universal_rule_vm_spec.md`](./01_universal_rule_vm_spec.md)：零游戏标签通用规则虚拟机（Zone-Multiset VM）与规则规范化编译概念模型
> - [`02_unicardlm_and_search_spec.md`](./02_unicardlm_and_search_spec.md)：尺寸无关因果世界模型（UniCardLM）、训练范式与 0~9s 贝叶斯信息集搜索
> - [`03_vm_formal_theory_and_isa.md`](./03_vm_formal_theory_and_isa.md)：基于 `FOSG` / `Belief-SG` / `RECYCLE` / `RBG` / `Valet` 的 VM 形式化理论、栈内存布局与 24 条字节码 ISA
> - [`references/README.md`](./references/README.md)：已下载归档于本地 `references/` 的 11 篇核心理论论文全文索引与落地映射表

---

## 1. 核心愿景与设计红线

`unigameai`（代号 **UniCard**）旨在构建一套**真正零游戏类型先验（Zero Game-Type Prior）的传统固定公共牌组通用博弈系统**。

### 四条不可妥协的设计红线

1. **零游戏类型标签输入（Zero Game-ID）**
   - 绝不向模型或底层引擎输入 `DouDiZhu`、`GuanDan`、`Mahjong`、`Holdem` 等任何游戏名称、类别枚举或游戏专属插件。
   - 系统在训练期和推理期接收的全部先验与动态输入严格收敛为三项：
     1. **总卡片定义（Card Multiset $\mathcal{U}$）**：有限离散粒子集合及其整数属性维度与重数；
     2. **纯数学卡片规则（Rule AST + 跨局账本/效用映射）**：容器可见性、阶段流转、多重集组合谓词、偏序压制、结算划账规则与终局效用函数；
     3. **对弈历史或实时快照（Zone Move Log / Snapshot）**：观测者视角下的容器搬运事件流。
2. **聚焦传统固定公共牌组博弈（暂不涉及 CCG）**
   - 聚焦牌池总量恒定守恒、规则可完全数学化的公共牌组博弈（涵盖 46/48/52/54/108 张扑克体系、108/136/144 张麻将体系、UNO 等功能跑牌体系及其任意地方变体或全新合成玩法）。
   - 排除万智牌、炉石传说等每张卡自带开放自然语言技能脚本、且局中凭空衍生新卡的集换式卡牌（CCG）。
3. **单一训练模型 + 单一确定性通用虚拟机**
   - **只训练 1 个神经网络模型（`UniCardLM`）**：承担暗牌后验信念估计、世界模型动态预测、候选动作先验剪枝与局面期望价值评估。
   - **配套 1 个无需训练的确定性通用规则虚拟机（`Zone-Multiset VM`）**：用编译型语言（Rust / C++）实现，纯确定性地读取输入规则，承担「实时合法动作枚举」「0~9s 树搜索高速推演沙盘」与「训练期自动发牌结算」。
4. **普通消费级硬件 `0 ~ 9 秒` Anytime 推理预算**
   - 在普通个人电脑硬件（常规 8 核笔记本 CPU / Apple Silicon / 入门级单卡 GPU，乃至后续边缘端设备）上，单步决策耗时严格控制在 **`0 ~ 9 秒`**（算法硬截断上限默认设为 `7.5 秒`，预留 UI 交互余量）。
   - 必应步或高置信简单步 `0.03 ~ 0.15 秒` 秒出；复杂残局或首次遇到的陌生新规则自动启用在线信念引导信息集搜索（Anytime IS-MCTS），时间到即刻返回当前最优合法动作，100% 零超时、零非法动作。

---

## 2. 开源基线资产取舍决策

结合仓库 `thirdparty/` 已集成的子模块与外部前沿博弈框架，确定如下技术吸收与舍弃边界：

| 参考体系 | 核心借鉴点（纳入 UniCard） | 明确舍弃点（避免破坏零游戏标签原则） |
| --- | --- | --- |
| **OpenSpiel** (DeepMind) | 严谨的扩展式博弈 C++ 状态机契约：严格隔离上帝真状态 `State`、随机发牌节点 `Chance` 与观测者信息集 `InformationState`，以及防偷看底牌的历史重采样检查和 `R-NaD` 均衡算法 | 舍弃「每款游戏单独编写一个 C++ 子类」的模式，改为由输入的 `Rule AST` 字节码统一驱动单一 `ZoneMultisetGame` |
| **DanLM / FableDan** (`thirdparty/`) | 紧凑封闭词表的微型因果 Transformer（`TinyLM`），以 **Next-Token Prediction (NTP)** 作为自博弈的隐式牌局世界模型辅助损失，零手工统计特征习得记牌与牌权流转 | 舍弃绑定单游戏固定牌维度的 `Hand MLP` 以及无法收敛到混合诈唬均衡的纯确定性 `DMC` 单一目标 |
| **LuckyJ / REBEL / Mortal** (`thirdparty/`) | 海量隐藏信息（未知牌山与多方暗牌）下的**实时在线不完全信息搜索**、乐观/正则化价值估计与遗憾最小化混合均衡策略学习 | 舍弃针对麻将或德扑专门手工定制的二维卷积特征通道 |
| **DouZero / Danzero_plus / PerfectPaoCPP / shengji_plus / dds / RLCard** | 作为**单元测试真值对照表（Golden Oracles）**（校验通用 VM 在经典规则下的合法动作集与算分 100% 无误）以及**跨游戏标准化评测靶场** | 绝不使用其慢速 Python 环境或硬编码 `15×4` / `567` 维特征做运行时主干 |

---

## 3. 全局七大架构决策记录（ADR-01 ~ ADR-07）

经过对二人斗地主（可变人数 + 桌下盲废牌堆 + 抢庄让牌）、天地癞子/不洗牌、四人两副牌、找朋友/保皇暗盟友、川麻换三张/血战到底、立直麻将顺位战、国标 81 番以及无限注德扑边池等极端场景的逐一推演，锁定以下 7 大顶层架构根基：

### ADR-01：区域多重集自动机（Zone-Multiset VM）彻底抹除游戏分类
- 所有卡片与资源抽象为在有限容器（`Zones`）之间受控转移的离散多重集粒子 `(card_id, attr_0, attr_1, ...)`。
- 合法牌型（斗地主三带二、麻将四面子一雀头、德扑同花顺）统一表达为多重集模式代数树 `Pattern AST`（含百搭变换映射 $\phi: \mathcal{W} \to \Sigma$）；压制关系表达为分层偏序 `(Tier, OrderKey)`。

### ADR-02：基于动态锚点指针注意力的「任意人数 $N$ 与任意暗区 $M$」尺寸无关网络
- 神经网络严禁出现任何绑定玩家人数 $N$ 的固定全连接输出维度（支持 $N \in [2..9]$ 任意切换及锦标赛中途淘汰减员）。
- **输入座位关系化**：以当前决策者 `SELF` 为中心，按轮转步距动态放置 $N$ 个座位锚点 Token，并标注已知阵营关系（`ALLY / FOE / UNKNOWN`）。
- **逐座位共享价值头**：使用共享标量投影头分别读取 $N$ 个座位锚点输出并做中心化零和约束，动态输出 $V_0 \dots V_{N-1}$。
- **指针交叉注意力暗牌头（Pointer Belief Head）**：对场上当前存在的 $M$ 个隐藏容器锚点（不仅包含对手暗手牌，也统一涵盖麻将未摸牌山、二人斗地主桌下 9/17 张盲废牌堆 `Dead Pool`）做点积注意力 + Sinkhorn 容量守恒归一化，精确推理「未见大牌在对手手里还是沉在废牌堆/牌山里」。

### ADR-03：`known_mask` 观察者位图可见性与同步提交屏障
- 废除粗糙的 `Public / Owner / Hidden` 三态分类，每张牌（或子多重集）维护 **`known_mask` 位图**（第 $i$ 位为 `1` 表示座位 $i$ 确切知晓该牌身份）。
  - 原生覆盖：普通暗手牌（单 bit）、闷抓未看牌（全 0）、中途明牌（全 1）、庄家暗扣底牌（庄家 bit 为 1、闲家为 0）、**换三张 / 进贡还贡导致的局部非对称已知**（传牌者与接牌者 bit 为 1，第三方为 0）。
- 阶段状态机内置**同步提交屏障（Simultaneous Barrier）**与**优先级响应窗口（Claim Priority Window）**，同时兼容川麻换三张/定缺同步盲选与麻将「胡 $\succ$ 杠/碰 $\succ$ 吃」跳座位抢牌。

### ADR-04：托管池账本（Pot & Ledger）、动态可见阵营与跨局非线性效用
- **动态阵营 `team[0..N-1]`（带可见性位图）**：既支持固定对家/各自独立，也支持斗地主通过竞价动作动态生成 `1v2` 并移交底牌，以及保皇/找朋友升级中绑定身份牌的「暗盟友（未出牌前 `team` 本身为隐藏信息）」。
- **通用会计守恒账本**：用个人筹码栈 `stack[i]`、个人倍率 `mult[i]`、分段公共**托管池 `Pot`**（兼容德扑 All-in 边池与麻将立直供托棒）及**触发式划账规则 `Ledger`**（兼容斗地主单农民独立超级加倍、麻将点炮单赔 vs 自摸众赔）替代单一全局倍数。
- **跨局余额与终局效用 `Utility(scores)`**：显式输入各家携带上限 `cap[i]`（解决欢乐豆破产封顶风险不对称）及终局效用映射（解决立直麻将 All-Last 顺位逆转与德扑锦标赛 ICM 泡沫策略）。

### ADR-05：快慢双层推理架构（根节点 `UniCardLM` + 树内 `Fast Leaf Head`）死守 `0 ~ 9s`
- **两阶段动作剪枝**：面对两副牌+百搭高达 `2,000+` 种合法出牌的组合爆炸，根节点通过宏观模式桶先验头在 `2 ms` 内筛出 Top-16 候选分支送入搜索树。
- **快慢网络分层**：避免长牌局（如 70 巡麻将超 1,200 Token）在普通 CPU 搜索树内重复跑长序列自注意力：
  - `Rule Canonical IR` 在开局只编码 1 次为静态规则潜向量常驻缓存；
  - 完整 `UniCardLM`（`15M ~ 30M` 参数）每步仅在真实根节点增量前向 **1 次**（`5 ~ 15 ms`），产出浓缩历史隐向量 $\mathbf{z}_t$ 与暗牌信念分布；
  - 搜索树内部数千次虚拟叶节点评估交由参数量小于 `0.5M` 的超轻量 **`Fast Leaf Head`** 基于 `(\mathbf{z}_t, \Delta\text{State})` 批量计算，确保普通无独显 CPU 在 `1 ~ 6 秒` 内也能高质量展开数千节点。

### ADR-06：行动似然贝叶斯暗牌过滤（读懂抢庄/加倍/立直信号）+ 在线对手自适应
- 搜索根部重采样隐藏容器暗牌世界 $w$ 时，严禁均匀随机发牌，必须乘以对手历史高成本动作（抢地主、超级加倍、立直、3-Bet 重注）的策略似然 $\prod \pi_\theta(a_\tau \mid w)$ 进行重要性加权/拒绝采样，确保推演的假想敌底牌强度匹配其表现出的信心。
- 引入逐对手动态非理性/诈唬平滑温度 $\varepsilon_j$（默认 `0.08`，随同桌观测动态校准），防止被低分段真人盲目加倍吓死或被同源克隆自博弈默契带偏。

### ADR-07：防偷背游戏的合成规则训练（Rule Fuzzer）与实盘快照重同步
- **防作弊泛化训练**：采用 `R-NaD`（正则化纳什均衡）+ `NTP` 世界模型 + 守恒 `Belief` 三重损失联合训练；训练期对平等花色与序数做随机对称置换，并混入 `30% ~ 50%` 由 **合成规则生成器（Rule Fuzzer）** 随机拼装的全新合法卡牌游戏，配合异构对手联盟（League），迫使模型真正解析规则语法树而非按牌数偷背游戏套路。
- **规范化编译 + 16 维规则探针**：通过 `Canonical IR` 消除同义规则不同写法的歧义；长尾细碎番型表（如 81 番）由编译态 VM 精确算分，开局由 VM 自动提取 16 维静态规则统计探针喂给模型。
- **实盘快照重同步（Snapshot Reconciliation）**：原生支持 `[SNAPSHOT_RESET]` 校准帧，当 `EasyCardAI` 实盘中途接入、真人接管后交回或全屏特效漏帧时，直接依据当前可见容器计数与牌池守恒律重建合法状态继续推理。

---

## 4. 与现有 `easycard/` 实战底座的演进衔接

`unigameai` 不破坏现有 `easycard/` 已跑通的跨平台抓拍与拟人闭环点击管线（`v2.6`），两者通过清晰的边界对接：

```text
easycardai/
├── easycard/                     # 现有实战感知与执行壳层（PAL 抓拍 / YOLO+OCR / 拟人闭环选牌 / 轨迹落盘）
│   ├── vision/                   # 画面像素 -> 识别桌面牌面、按钮、癞子角标与房间变体线索
│   └── agents/                   # 新增 UniCardAgent 实现 BaseCardAgent 契约，无缝替换 DouZeroResNetAgent
└── next/                         # 下一代零先验通用固定牌池博弈核心 (UniCard)
    ├── docs/                     # 架构决策与数学协议规范（当前目录）
    ├── vm/                       # Rust/C++ 编译态通用区域多重集虚拟机 (Zone-Multiset VM + Canonical IR)
    ├── fuzzer/                   # 合成随机卡牌规则生成器与经典游戏规则 DSL 定义集（仅用于测试与冷启动对比）
    ├── model/                    # UniCardLM (15M~30M) + Pointer Belief + Fast Leaf Head
    ├── search/                   # 0~9s Anytime 贝叶斯信息集树搜索器 (Belief-Guided IS-MCTS)
    └── train/                    # R-NaD + NTP + Belief 异构联盟自博弈与实盘 JSONL 混合训练管线
```

## `v1.1.0` KISS 正交 RISC 闭环升级

1. **状态内生随机流（`VmState.rng_state`）**：`RedealEpisode`、`DrawBox`、`RollVar`、`ShuffleBox`、`PermutePartitions` 统一从 `VmState::fork_rng()`（SplitMix64）推进独立状态随机种子，彻底消除同深度状态碰撞。
2. **零作弊信息集确定化（`fork_determinized_worlds`）**：采用 MRV + Kuhn 增广路精确二分图匹配满足跨座位推理排除约束，并同步重采样未公开 `partition_group` 身份与未公开 `RollVar` 寄存器。
3. **单原语双边零和账本（`SettleBilateral`）与正交目标规则（`ItemTargetRule`）**：彻底删除 9 变体 `MatrixSettleSpec` 与特化目标枚举；全部 14 款游戏结算均由 `SeatRef::IterSeat` 向量化 `AluCompute` 计算有符号权重后交由 `SettleBilateral` 完成破产保护与防套利零和划转。
4. **划分番数（`PartitionPatternSpec.tier` / `DisjointDomainCover`）与 2D 射线越子拓扑（`BoxDecl.rays` / `ReachableAlongGraph`）**：原生覆盖多番牌型、最小坐标间距不交集覆盖、多步定向射线滑动、隔 `k` 子跳吃与粒子守恒吃子置换（`displace_to_box`）。
5. **外部搜索零拷贝粒子桥接**：导出 `unigame_batch_clone_determinize` 与 `unigame_batch_rollout`，支持 8 层 `CallSub`/`RetSub` 调用栈与批量粒子确定化推演。

## `v1.2.0 ~ v1.4.0` 纯 CPU SIMD/Rayon 零分配训练场底座演进

1. **单缓存行 `64B` 扁平字节码与纯粹 VM 边界确立（`v1.2.0 -> v1.3.0`）**：
   - Pass 2 编译器将全部基本块编译为 `sizeof(CompiledBlock) <= 64B` 的零指针 `Copy` 扁平字节码，配 `(mtime, size)` 校验的 Oxc TS->ESM 进程级缓存；
   - 彻底将树搜索与无关图形驱动/随机着色器模块剥离出 `vm/` 内核，确立 **零搜索、零启发式、零图形驱动依赖（`KERNEL_LEAK_HITS == 0`）** 的纯 CPU SIMD + Rayon 虚拟机边界，将 GPU 算力 100% 留给 PyTorch `UniCardLM` 训练；
   - 引入 `ts-frontend` 条件特性（`--no-default-features` 产出极简零 JS 动态库 `libunigame_vm.so`）与 `UGST` 守恒状态快照。
2. **`v1.4.0` 生产级 Transformer 训练场底座封板**：
   - **训练数据 100% 正确性闭环**：`ACTION_TOKEN_STRIDE = 40` + `action_token_lens` + `macro_bucket` 分层保底采样消除动作截断（`7.03% -> 0.00%`）；统一 `classify_hidden_belief_container` 13 容器真值源 + 16-bit 无损 `group_mask` + `TOK_SEAT_KNOWN_PRIVATE_CARDS (818)` 消除 Sinkhorn 锚点容量失配（`48.23% -> 0.00%`）；补齐终局 `last_event_tokens` 旁路、`episode_ids`/`acted_episode_ids` 与非重置幂等锁、51 桶对数对称收益 Two-Hot 目标（`SYMLOG_51_CENTERS`）、相对根节点差分 `extract_leaf_deltas` 与显式 `history_ntp_starts..history_ntp_ends`。
   - **零分配融合引擎与异构混训流水线**：清零热路径隐式堆分配（稳态 `0 allocs/step`）；落地按观察者座位懒追加增量历史缓存 `SeatHistoryCache`；合并 4 次分步编码为单次 C-ABI + 单次 Rayon 屏障的 `unigame_batch_encode_all` / `unigame_batch_step_and_encode`；落地支持 14 基础规则 + 热插拔 Fuzzer 规则的单 Batch 异构引擎 `MultiRuleBatchEnv`（`MultiRuleVectorizedEnv`）与支持 CUDA 锁页内存异步 H2D DMA 的 `AsyncDoubleBufferedEnv`。
   - **外部搜索确定化、Fuzzer 安全准入与 `.ugbc v2` 纯二进制化**：补齐全量观察者可见 `InfoSetKey` 防碰撞防暗中断泄密；加固 `resample_hidden_for_observer` / `resample_hidden_into` 锁牌演绎与隐藏寄存器重置；`verify_bytecode_static` 增加纯 `GuardJump` DAG 与 `CallSub` 无递归/深度证明，配套 `unigame_rule_verify_fuzz_safe` 微沙箱准入器；热路径清零 `rule.spec.cards` 直读（100% 走 `cards_rom`）并升级 `.ugbc v2` 纯二进制载荷（14 游戏总字节码压缩 `94.1%` 至 `14.5 KB`）。
   - **端到端四头混训闭环验证**：`vm/python/smoke_train_unicardlm.py` 串联 `AsyncDoubleBufferedEnv(MultiRuleVectorizedEnv(14+2 规则))` 与轻量四头 `MiniUniCardLM + FastLeafHead` 完成 200 步真实 `AdamW` 混训、热插拔与收敛门禁验证。
