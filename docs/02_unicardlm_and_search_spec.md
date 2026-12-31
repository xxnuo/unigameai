# 尺寸无关因果世界模型（UniCardLM）与 0~9s 贝叶斯信息集搜索规范

> 状态：阶段性设计定稿（v0.1 Draft）
> 职责定位：**系统中唯一需要训练的神经网络大脑（`15M ~ 30M` 参数）** + **消费级普通硬件 `0 ~ 9 秒` Anytime 在线信念引导信息集搜索器**。

---

## 1. 封闭紧凑词表与快慢分层序列结构

### 1.1 `|V| = 1024`（`u16`）封闭纯整数词表分区（零字符串 / 零牌名先验）
完全抛弃自然语言与任何固定扑克/麻将符号（`"123456JQK"`、`"万筒条"`、`title`、`label`、`block.id` 均 100% 不进入分词器），所有牌类共享 `|V| = 1024`（`0..=1023`）定长封闭整数词表（Embedding 体积 `< 800 KB`，零未登录词）：
- **`0 ..= 127`（128 个匿名置换粒子槽）**：通过单局种子随机双射（`SymmetryPermuter`）将 `0..K`（`K <= 128`）牌型随机映射到 `0..127`，同时对等价非负 `group` 做随机置换，并将静态牌表行与所有多集 `(card_tok, count)` 按置换后 `card_tok` 升序排列，彻底杜绝原始 `CardDef.id` 的行号侧信道与固定牌号死记硬背；
- **`128 ..= 512`（385 个精确非负整数槽 `0..=384`）**：单 Token 无损表示 `0..384` 的全部张数、6 副牌（324 张）余牌数、3 副牌抓分（`0..300`）、坐标、等级与寄存器索引；
- **`513 ..= 639`（127 个有符号负整数与对称对数 `Money` 分桶槽）**：`513..=544` 精确表示 `-32..=-1`；`545..=609` 为对称 $\log_2$ 金额/底池/净变动幅度桶（覆盖 $\pm 2^{31}$）；`610..=639` 为 30 档筹码深度/底池相对倍率桶（`0.0x .. >=128x`）；
- **`640 ..= 831`（192 个五大原语结构化 IR、FOSG 锚点与原子动作算子槽）**：
  - 静态前缀原语算子（`CARD_DEF`、`SEC_ZONES`、`SEC_MONEY`、`PAT_CHAIN / UNIFORM / EXACT`、`BLK_*` 控制流）；
  - 动态锚点与阵营关系（`[SEAT_ANCHOR]`、`[REL_SELF / REL_ALLY / REL_FOE / REL_UNKNOWN]` 兼容保皇/无武将扑克三国杀暗身份、`[HIDDEN_ZONE_ANCHOR]`、`[HIST_TRUNC]`）；
  - 6 大通用原子动作（`ACT_PASS`、`ACT_SELECT_OPTION`、`ACT_TRANSFER_CARDS`、`ACT_EMIT_SUBSET`、`ACT_EXPOSE_TUPLE`、`ACT_DECLARE_PARTITION`）及 Step 2 交互槽（`SEAT_REG`、`TARGET_SEAT`、`RESP_PROMPT`、`FLIP_CHK`）；
- **`832 ..= 1023`（192 个预留扩展槽）**：供后续新原语平滑扩展而不破坏已训 Embedding 矩阵形状。

### 1.2 三段式输入布局与 `max_seq_len = Some(2048)` 头尾保留动态滑窗
1. **常驻静态前缀段（`Static Prefix`，约 `180 ~ 480` Tokens，永不裁剪）**：
   编码经本局 `SymmetryPermuter` 随机置换后的完整 `Card` 属性表 + `Zone / Money / Pattern / Block` 规范化 IR，每局开局仅前向计算 1 次并常驻 KV-Cache 头部。
2. **FOSG 投影历史事件流（`Event Stream`，支持 `max_seq_len: Option<usize>`，默认 `Some(2048)`，`None` 为不设限）**：
   每步按观察者 `known_mask` 严格掩码编码（他人暗传/暗换牌仅输出 `CARD_HIDDEN` 与张数）；当超长局（如 6 副牌够级/保皇或百回合拉锯局）总长超过 `2048` 时，**100% 锁定完整静态前缀与完整当前决策帧**，仅从最早历史事件整步滑出并插入 `[HIST_TRUNC, INT(dropped_steps)]`。
3. **当前决策帧（`Current Decision Frame`，约 `90 ~ 280` Tokens，永不裁剪）**：
   - 本人已知私有容器粒子明细（`SELF_PRIV`）+ 由守恒律 100% 精确算出的未知总余牌向量 $\mathbf{u}_{\text{hidden}}(t)$（`UNSEEN_POOL`，即便早期历史被滑窗滑出也绝不丢记牌守恒精度）；
   - 按观察者相对座次排列的 **$N$ 个座位摘要锚点**（携带阵营关系、剩余手牌数、出手次数、抓分、`Money` 对数桶与筹码比值桶、公开副露区及 `Belief-SG` 演绎排除牌集）；
   - 当前场上的 **$M$ 个隐藏容器锚点**（未摸牌山 `Source`、底牌区 `Aux0`、盲废牌堆 `Aux1` 的精确未知容量 $c_m$）。

---

## 2. 人数与容器尺寸无关（Size-Invariant）的四大输出头

`UniCardLM` 主干采用 `6 ~ 8` 层 Causal Transformer（`d_model = 384` 或 `512`，RoPE 位置编码，SwiGLU，总参数量约 `18M ~ 28M`），挂载四个完全不绑定固定人数的输出头：

1. **公开事件流预测头（$\mathcal{L}_{\text{NTP}}$ —— 隐式牌局世界模型）**
   - 在增量历史事件流上做标准自回归 Next-Token Prediction，预测下一步行动者将执行的转移类型与粒子属性，迫使注意力层在零人工特征下涌现记牌、牌权判断与做牌路线感知。
2. **指针交叉注意力暗牌信念头（Pointer Belief Head —— $\mathcal{L}_{\text{Belief}}$）**
   - 对未知余牌池 $\mathbf{u}_{\text{hidden}}(t)$ 中的每种粒子 $c$，提取查询向量 $\mathbf{q}_c \in \mathbb{R}^d$，与当前决策帧中 $M$ 个隐藏容器锚点的输出键向量 $\{\mathbf{k}_{z_1}, \dots, \mathbf{k}_{z_M}\}$ 计算交叉注意力对数似然矩阵 $L_{c, m} = \mathbf{q}_c^\top \mathbf{k}_{z_m} / \sqrt{d}$；
   - 施加 **Sinkhorn-Knopp 双随机容量守恒归一化**（迭代 3~5 步），使得行和严格等于该种牌的未知余量 $u_{\text{hidden}}(c)$、列和严格等于每个隐藏容器的已知牌数容量 $c_m$；
   - **天然支持任意人数与盲废牌池**：无论面对 3 家暗手牌 + 麻将牌山（$M=4$），还是二人斗地主的「1 家对手手牌 + 桌下 9 张盲废牌堆」（$M=2$），同一套指针参数直接输出精确归属概率矩阵 $B(c, z_m)$。
3. **逐座位共享离散分布价值头（Per-Seat Distributional Outcome Head —— 克服非线性效用琴生不等式偏差）**
   - 借鉴 **Dalgaard et al. (2024)** [`2024_GO_MCTS_Observation_Space_Card_Games.pdf`, §5.1 Eq. 1] 的结局分布分类头思想：由于非高斯牌局得分回归易发散，且非线性效用满足 $\mathbb{E}[U(\text{stack} + \Delta)] \neq U(\text{stack} + \mathbb{E}[\Delta])$（如立直麻将 All-Last 逆转与欢乐豆破产截断），共享头 $\text{MLP}_V: \mathbb{R}^d \to \Delta^{B}$ 对每个座位摘要锚点输出**本局净得分变动的离散分桶概率分布 $p_{i, b}(s)$**（如 $B=51$ 个对数对称分值桶）；
   - 推理期直接与外部动态传入的任意效用函数求精确期望 $V_i(s) = \sum_{b=1}^{B} p_{i,b}(s) \cdot \text{Utility}_i(\text{stack}_i + \Delta_b)$ 并做零和中心化——**无需重训即可在推理期零误差切换现金线性局、破产封顶局与锦标赛名次阶跃局**。
4. **两阶段分层动作策略头与 `ArgmaxVal*` 先验门槛保护（Hierarchical Policy Head —— $\pi_\theta(a \mid s)$）**
   - **Stage 1（宏观模式粗筛，耗时 `~1 ms`）**：直接从当前决策帧汇聚向量输出 `（宏观模式桶 × 主序数等级）` 的先验分布，对 VM 枚举出的全部合法动作（哪怕在两副牌带百搭下多达 `2,000+` 种）快速打分，筛出 **Top-$K$（默认 $K=16$）** 高优候选动作；
   - **Stage 2（候选精排，共享 Prefix KV-Cache 批处理，耗时 `~3 ms`）**：将 Top-16 候选动作各自编码为 `2~6` 个紧凑粒子 Token，并行挂载在同一份根节点 Prefix KV-Cache 后做一次 Masked Batch Attention，输出精确混合策略分布 $\pi_\theta(a \mid s)$ 与动作优势值；
   - **先验阈值保护（`ArgmaxVal*`, `GO-MCTS` Eq. 3）**：在快速直觉落子（L1 档位）中，仅允许在归一化合法策略概率 $p_{\text{legal}}(a \mid s) \ge \lambda_{\min}$ 的动作集内取最大价值，杜绝价值头在罕见边缘合法动作上产生高分幻觉。

---

## 3. 普通硬件 `0 ~ 9 秒` 贝叶斯信息集搜索（Belief-Guided IS-MCTS）

### 3.1 为什么绝不在树内每步调 Transformer，而必须配 `< 0.5M` 的 `Fast Leaf Head`？
**Dalgaard et al. (2024)** [`2024_GO_MCTS_Observation_Space_Card_Games.pdf`, §6.1 Table 2 & Line 646] 实测表明：若在 MCTS 搜索树内部的每一次状态转移都自回归调用 GPT-2 Transformer 采样观测，单步决策耗时高达 **`25.6 秒`**（远超 `0 ~ 9s` 预算），且可能生成违反全局守恒的非法轨迹。
为此，我们采用**「编译态 Rust `unicard-vm` 精确推进状态 + 快慢双层神经网络评估」**：
- **根节点（每步仅 1 次）**：运行完整 `20M UniCardLM`（FP16 / INT8 ONNX，普通 CPU 耗时 `8 ~ 25 ms`），产出根节点**浓缩局势向量 $\mathbf{z}_{\text{root}} \in \mathbb{R}^d$**、暗牌信念矩阵 $B(c, z_m)$ 与根节点 Top-16 先验；
- **搜索树内部叶节点（数千次批量评估）**：由 `unicard-vm` 的 `Keeper Completion` [`2018_Kowalski_RBG_Regular_Boardgames.pdf`, §2] 以单核 `100k+ steps/s` 精确推进状态，叶节点调用联合蒸馏训练的超轻量 **`Fast Leaf Head`（2 层残差 MLP，参数量 `< 0.4M`）**，输入 `(\mathbf{z}_{\text{root}}, \text{当前叶节点相对根节点的容器粒子差值与账本差值})`，将 `25.6 秒` 的搜索压缩进 **`0.8 ~ 6.5 秒`**。

### 3.2 融合 `Belief-SG` 硬演绎、`Pointer Belief` 与 `HyperPlay ChoiceFactor` 的暗牌重采样
在根节点采样 $W$ 个（默认 $W = 32 \sim 64$）与当前观测相容的平行暗牌世界 $\{w_1, \dots, w_W\}$ 时，严格执行三层过滤：
1. **`Belief-SG` 硬可行域与局部已知锁定**：按 `Pointer Belief Head` 边缘概率 $B(c, z_m)$ 无放回采样，严格锁定 `known_mask` 本人已知牌（含换三张 `Shared` 与明底牌 `Taken`），并强制每个实例满足 `unicard-vm` 自动演绎维护的 `public_feasible` 位掩码（绝不给已断门的对手发该花色牌 [`2024_Morenville_Piette_Belief_Stochastic_Game.pdf`, §3.1; `2026_Valet`, §3.4]）；
2. **历史高成本动作似然与 `ChoiceFactor` 无偏加权**：
   依据 **Schofield & Thielscher (2016)** [`2016_Schofield_Thielscher_GGP_Imperfect_Information_GDL_II.pdf`, §3.5 Eq. 3–8] 的三门问题（Monty Hall）严格证明，不同暗牌世界下对手拥有的合法动作总数（`ChoiceFactor` $|\mathcal{A}_{\text{legal}}(w, \tau)|$）不同，均匀假设会导致严重后验偏差。结合逐对手非理性平滑温度 $\varepsilon_j \in [0.05, 0.35]$（默认 `0.08`），采样世界重要性权重定义为：
   $$\omega(w) \propto \prod_{(j, a_\tau) \in \mathcal{H}_{\text{sig}}} \Bigl((1 - \varepsilon_j)\,\pi_{\text{fast}}\bigl(a_\tau \mid s_j(w, \tau)\bigr) + \frac{\varepsilon_j}{|\mathcal{A}_{\text{legal}}(w, \tau)|}\Bigr)$$
   当对手做出「抢庄、超级加倍、立直、3-Bet 重注」等高成本信心动作时，烂牌世界因 $\pi_{\text{fast}} \approx 0$ 被自动剔除；即便在冷启动期（$\varepsilon_j \to 1$），第二项也自动退化为无偏的 `1 / ChoiceFactor` 粒子滤波权重。
3. **信息集节点合并搜索（防 Strategy Fusion）**：
   搜索树节点严格以**当前行动玩家的观测信息集哈希 `InfoSetHash`** 为键合并访问计数 $N(I, a)$ 与动作价值 $Q(I, a)$（采用 PUCT + 乐观/正则化价值备份），绝不允许在树内根据单一采样世界的对手明牌“偷看作弊”。

### 3.3 普通消费级硬件（8 核 CPU / 入门 GPU）单步 `0 ~ 9s` 预算调度表

| 局面复杂度分级 | 触发条件 | 目标思考预算 | 典型搜索规模与行为 |
| --- | --- | --- | --- |
| **L0 唯一必应步** | `len(legal_actions) == 1` | **`< 5 ms`** | VM 直接返回唯一合法动作 |
| **L1 直觉明朗步** | 根节点 Top-1 先验概率 `> 0.94` 且当前敞口倍率较低 | **`0.03 ~ 0.15 s`** | 仅跑根节点 `UniCardLM` + `ArgmaxVal*` 阈值保护（参考 `GO-MCTS` 单次前向 `71ms` 击败专家 PIMC） |
| **L2 常规博弈步** | 中盘正常分叉、常规倍率 | **`0.8 ~ 2.5 s`** | 采样 32 个贝叶斯相容暗牌世界，展开 `1,500 ~ 4,000` 次 VM 模拟 |
| **L3 高危胜负手 / 陌生新规** | 对手高倍加注/立直、残局分差极近（`\|Q1 - Q2\| < 0.08`）或首次遇到训练分布外新规则 | **`3.5 ~ 7.0 s`（硬截断 `7.5 s`）** | 采样 64 个暗牌世界，展开 `6,000 ~ 15,000` 次模拟；到 `7.5 s` 硬定时器立即中断并返回当前最高访问/正则化策略动作 |

---

## 4. 训练管线设计（防偷背游戏 + 消除团队搭便车噪声）

### 4.1 四项联合损失函数
$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{R-NaD}}(\pi_\theta, p_V) + \lambda_{\text{ntp}} \mathcal{L}_{\text{NTP}} + \lambda_{\text{belief}} \mathcal{L}_{\text{Belief}} + \lambda_{\text{leaf}} \mathcal{L}_{\text{FastLeafDistill}}$$
- **$\mathcal{L}_{\text{R-NaD}}$（兼顾博弈均衡与消除“猪队友搭便车”噪声）**：**清华 8 牌类微调论文** [`2025_Can_LLMs_Master_Complex_Card_Games.pdf`, §4] 明确揭示，若简单按“获胜阵营”过滤轨迹做监督微调，斗地主农民获胜时弱侧农民的低质量搭便车操作也会被当成正样本学入，导致农民角色胜率显著低于地主。采用 `R-NaD` 逐座位反事实策略梯度与分布价值更新，每个动作仅按其自身相对基线的边际优势获得正负梯度，从原理上根除搭便车污染；
- **$\mathcal{L}_{\text{NTP}}$**：历史公开转移流的自回归预测交叉熵；
- **$\mathcal{L}_{\text{Belief}}$**：训练期利用模拟器真值监督 `Pointer Belief Head` 预测未知牌在各暗容器（含牌山与盲废牌堆）中的真实分布；
- **$\mathcal{L}_{\text{FastLeafDistill}}$**：在线将完整主干的叶节点估值与策略蒸馏给 `< 0.5M` 的 `Fast Leaf Head`。

### 4.2 三重防作弊泛化机制（确保模型真正在读 `Rule IR`）
1. **等价属性与编号随机置换（Symmetry Augmentation）**：每局随机重排无偏序等价花色维度 `attr_0` 的整数编号，随机平移序数起点；
2. **合成规则模糊生成器（Procedural Rule Fuzzer，占训练局 `30% ~ 50%`）**：程序在合法 `k-straight` 语法空间 [`2018_Kowalski_RBG`, Theorem 3] 内随机生成自然界不存在的卡牌游戏（随机人数 `2..6`、随机总牌数 `24..144`、随机盲废牌池比例、随机百搭条件、随机组合谓词与获胜线），彻底阻断模型“看总牌数=54 就调斗地主死记忆”的捷径；
3. **异构对手联盟（Opponent League）+ 10% 实盘轨迹回流**：自博弈池同时维护历史快照、风险偏好扰动策略（激进翻倍型 / 铁桶防守型）并混入 `easycard/recorder` 采集的真人对局 JSONL，防止多人非合作混战局（$N \ge 3$）出现同源克隆体默契喂牌崩溃。

---

## 5. `unigame-vm v1.4.0` 落地接口契约与端到端闭环

`unigame-vm v1.4.0` 已在 `vm/src/ffi.rs` 与 `vm/python/unigame_vm.py` 完整交付上述四大输出头、`Fast Leaf Head` 与外部 IS-MCTS 所需的全部零拷贝训练场与确定化接口（共 **31 个 C-ABI 导出函数**，严格遵循 `KERNEL_LEAK_HITS == 0` 纯 CPU SIMD + Rayon 边界，零 JS 依赖构建 `--no-default-features` 仅 `2.13 MiB`）：

### 5.1 Rust C-ABI 31 项导出接口（`vm/src/ffi.rs`）

1. **规则编译、`.ugbc v2` 字节码与 Fuzzer 安全准入（11 项）**：
   - `unigame_rule_compile_file`、`unigame_rule_compile_source`、`unigame_rule_load_bytes`（支持 `.ugbc v1/v2` 与 Raw IR JSON）、`unigame_rule_to_ugbc`（默认输出纯二进制 `UGBC_VERSION = 2`）；
   - `unigame_rule_num_seats`、`unigame_rule_num_types`、`unigame_rule_total_cards`、`unigame_rule_checksum64`、`unigame_rule_probe`、`unigame_rule_free`；
   - `unigame_rule_verify_fuzz_safe(rule_ptr, probe_episodes, max_actions_cap)`：执行静态字节码 DAG/调用深度校验与微沙箱试跑，拦截非让步死循环、动作组合爆炸与守恒破坏。
2. **批量环境生命周期、单 Batch 异构多规则与热插拔（7 项）**：
   - `unigame_batch_create`、`unigame_multibatch_create`、`unigame_batch_configure_caps`、`unigame_multibatch_upsert_rule`（运行期零重建热替换/追加 Fuzzer 规则槽位）、`unigame_batch_get_rule_info`、`unigame_batch_reset`、`unigame_batch_free`。
3. **融合零分配黄金快路径与兼容分步编码/步进（8 项）**：
   - `unigame_batch_encode_all(env_ptr, enc_ptrs: *const FusedEncodePtrs, flags)`：单次 FFI + 单次 Rayon 屏障完成全量编码（`FUSED_FLAG_META=1 | FUSED_FLAG_BELIEF=2 | FUSED_FLAG_LEAF=4`）；
   - `unigame_batch_step_and_encode(env_ptr, action_indices, auto_reset, step_ptrs: *const FusedStepPtrs, enc_ptrs: *const FusedEncodePtrs, flags)`：训练主循环黄金路径，单次 FFI + 单次 Rayon 屏障内趁 `VmState` 驻留 L1D Cache 连续完成 `step_fast` 结算与下一拍编码（配合 4 路 `RowWatermarkRing` 原生适配双缓冲）；
   - 兼容分步接口：`unigame_batch_get_episode_ids`、`unigame_batch_encode`、`unigame_batch_encode_metadata`、`unigame_batch_encode_belief_targets`、`unigame_batch_encode_leaf_features`、`unigame_batch_step`。
4. **外部 IS-MCTS 确定化、相对根 `Fast Leaf` 差分与 `UGST` 快照（5 项）**：
   - `unigame_batch_extract_leaf_deltas(env_ptr, observer_seat, root_env_ptr, root_slot, root_ugst_ptr, root_ugst_len, out_leaf_deltas, err_buf, err_cap)`：支持 `UGST` 字节或跨环境 `(env, slot)` 零序列化直读，输出 `[0..32]` 观察者状态摘要 + `[32..64]` 相对根节点差分；
   - `unigame_batch_save_slot`、`unigame_batch_load_slot`（`UGST` 二进制快照）、`unigame_batch_clone_determinize`（共享 `Arc<[TokenHistoryStep]>` 零历史拷贝多世界分叉）、`unigame_batch_rollout`（零分配 `step_fast` 并行随机推演）。

### 5.2 Python 零拷贝张量契约与异步双缓冲收集器（`vm/python/unigame_vm.py`）

- **核心类与方法**：
  - `UniGameLib`、`CompiledGameRule`（含 `to_ugbc()`、`verify_fuzz_safe()`、`checksum64`、`rule_probe`）；
  - `VectorizedUniGameEnv`（`encode_all()`、`step_and_encode()`、`extract_leaf_deltas()`、`save_slot()` / `load_slot()`、`clone_determinize()`、`rollout()`、`torch_views()`，支持 CPU 连续 `torch.uint16` / `np.uint16` 零拷贝直传动作）；
  - `MultiRuleVectorizedEnv(rules, weights, batch_size, ...)`（`upsert_rule()` 运行期热插拔 Fuzzer 规则）；
  - `AsyncDoubleBufferedEnv(env_or_pair, split_sub_batches=True, device="auto", pin_memory=None, ...)`（`reset_async()`、`submit_actions_async()`、`recv_next_batch()`、`step_async()`、`upsert_rule()`，在 CUDA 机器自动启用锁页内存 + 独立 H2D Stream + Event 非阻塞 DMA，无 GPU 自动降级为 CPU 零拷贝连续张量）。
- **核心常量与 38 项零拷贝张量视图（`FusedEncodePtrs` + `FusedStepPtrs`）**：
  - 常量：`VOCAB_SIZE = 1024`、`MAX_TYPES = 128`、`MAX_SEATS = 10`、`ACTION_TOKEN_STRIDE = 40`、`BELIEF_NUM_CONTAINERS = 13`、`FAST_LEAF_FEATURE_DIM = 64`、`NUM_VALUE_BUCKETS = 51`、`SYMLOG_51_CENTERS`、`TERM_NONE/TERM_NORMAL/TERM_TRUNCATED_MAX_STEPS (0/1/2)`、`TOK_SEAT_KNOWN_PRIVATE_CARDS = 818`；
  - 观测与 NTP：`obs_tokens [B, L]`（`uint16`）、`obs_lens`、`prefix_lens`、`history_lens`、`decision_lens`、`history_ntp_starts`、`history_ntp_ends`、`last_event_tokens [B, 40]`、`last_event_lens [B]`；
  - 零截断动作与信息集：`action_tokens [B, A, 40]`、`action_token_lens [B, A]`、`legal_mask [B, A]`、`num_legal`、`choice_factors`、`action_macro_buckets`、`action_declared_keys`、`action_signatures`、`infoset_keys`；
  - Sinkhorn 13 容器信念真值：`seat_anchor_pos [B, 10]`、`hidden_zone_anchor_pos [B, 3]`、`belief_targets [B, 13, 128]`、`hidden_capacities [B, 13]`、`unseen_counts [B, 128]`（与决策帧锚点容量 100% 同源守恒）；
  - 51 桶对数收益、轨迹边界与多规则元数据：`leaf_features [B, 64]`、`current_seat`、`rule_indices`、`rule_num_seats`、`episode_ids`、`acted_episode_ids`、`prev_actors`、`terminal_flags`、`rewards [B, 10]`、`value_bucket_lo/hi/hi_weight [B, 10]`、`unit_stakes [B]`、`dones`、`winning_group`。
- **端到端四头混训烟测（`vm/python/smoke_train_unicardlm.py`）**：
  - 已构建契约对齐的轻量级 `MiniUniCardLM`（`|V|=1024, d_model=64`, 2 层 Causal Transformer, 四大尺寸无关头）+ 2 层残差 MLP `FastLeafHead`，直连 `AsyncDoubleBufferedEnv(MultiRuleVectorizedEnv(14 基础游戏 + 2 份 verify_fuzz_safe 通过的 Raw JSON 变体规则, batch_size=64))` 完成 200 步真实 `AdamW` 混训、第 100 步热插拔 `upsert_rule`、5 步对数域 Sinkhorn 误差 `< 1e-2` 与全五头梯度反传收敛验证。

### 5.3 后续系统里程碑（`model/` + `search/` + `fuzzer/` + `train/`）

1. **生产级 `UniCardLM`（`15M ~ 30M`）与 `R-NaD` 大规模分布式自博弈训练（`model/` + `train/`）**：基于 `v1.4.0` 训练场底座扩展 `6~8` 层 RoPE/SwiGLU 主干与异构对手联盟（League）；
2. **外部 `0 ~ 9s` Anytime 贝叶斯信息集搜索器（`search/`）**：组合 `clone_determinize`、`infoset_keys`、`extract_leaf_deltas` 与 `Fast Leaf Head` 落地 L0~L3 分级预算调度；
3. **程序化合成规则生成器（`fuzzer/`）**：大规模生成合法 7-Block RISC `.ugbc v2` / Raw IR JSON 规则包，经 `verify_fuzz_safe()` 准入后通过 `upsert_rule()` 持续注入训练池。
