---
slug: minicpm5-251-ane-drafter
verdict: STOP
gate: NOT_RUN
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: suite_request_reduction_vs_dspark_off_pct
metric_before: -16.30
metric_after: -18.13 (neutral achievable estimate; optimistic -20.69, hypothetical -29.88)
metric_direction: lower
metric_level: L0
cell: minicpm5-m4-agent-v1
gate_module: enginetailor.models.minicpm.gate_dspark
precision: bf16
recipe_outcomes: speculative-acceptance-beats-the-bandwidth-wall=HELD,ane-offload-marginal-trade-and-engine-contention=HELD,tap-conditioned-draft-verify-is-a-dependency-chain=NEW
direction_id: minicpm5-251-ane-drafter
direction_outcome: TESTED_STOP
direction_reason_code: ESTIMATED_STOP
direction_reason: The ANE-drafter pipeline premise fails on the shipped algorithm's data dependency — draft(r+1) consumes verify(r)'s correction token and hidden taps, so the in-request overlap window is zero — and the only remaining play (serial engine swap of a streaming-bound phase onto the same unified DRAM) bounds at +4.4 optimistic / +1.8 neutral / <=0 pessimistic request points over -16.30%, below the 5% implementation bar. Estimate from registered round-26 paired artifacts; no new device runs.
direction_evidence: RESULT.md
direction_reopen_trigger: A proposer whose next-round inputs are its own outputs (tap-free / self-conditioned drafter — lookup is contractually disabled today), which creates a real overlap window, or a measured ANE weight-streaming rate well above 94 GB/s at >=0.65 GB program volume, contradicting the round-25 curve's asymptote.
summary: ANE 承担 DSpark drafter 的流水前提不成立——draft(r+1) 的输入（最新发布 token + target 隐层 taps）是 verify(r) 的产物，请求内没有可重叠窗口；串行换引擎的上界仅 +4.4（乐观）/ +1.8（中性）/ ≤0（悲观）个百分点 → STOP，写机制，不实现。
---

# #251 第 28 轮 — ANE 承担 DSpark drafter：先估算 → STOP（流水前提被数据依赖证伪）

**本轮是纯估算轮：没有跑任何新的设备测量，没有转换任何模型，没有改任何运行
时源。** 全部耗时数字引自第 26 轮（#244）注册对照的配对工件（5 repeats × 16
cases × OFF/ON，ABBA 交替、双 Metal 锁、vm_stat 全程平坦、Swapouts delta 0），
本轮只在同一批工件上做了 draft/verify 的逐例分离（paired medians），ANE 侧
数字全部是标注了风险的外推。口径与第 26 轮一致。

## 1. Drafter 成本量化（任务项 1）

来自注册 bench 工件的逐例中位数（每例 5 次配对重复；`proposal_calls` 即轮数）。
run1 为 shipped 口径（int8=1，即 −16.30% 那次），run2 为 int8=0 对照——两臂的
draft 份额一致（26.4% / 26.3%），与第 26 轮报告的 26.5% 吻合。

| run | draft/suite·rep | verify/suite·rep | 轮/rep | draft/轮 | verify/轮 | draft 占比 |
|---|---:|---:|---:|---:|---:|---:|
| run1 (int8=1) | 3,777.8 ms | 10,542.2 ms | 142 | 26.60 ms | 74.24 ms | 26.4% |
| run2 (int8=0) | 3,822.7 ms | 10,739.3 ms | 142 | 26.92 ms | 75.63 ms | 26.3% |

**每轮分布（80 ON 行，run1 / run2）**：

| 量 | min | Q1 | 中位 | Q3 | max |
|---|---:|---:|---:|---:|---:|
| draft/轮 ms | 24.14 / 24.97 | 25.15 / 25.84 | 25.86 / 26.15 | 26.55 / 27.06 | 38.20 / 34.06 |
| verify/轮 ms | 62.84 / 65.19 | 68.61 / 71.59 | 71.66 / 72.99 | 73.96 / 74.31 | 108.40 / 90.41 |
| draft 占 (d+v) | 23.6% / 24.6% | 26.3% / 26.1% | 26.6% / 26.4% | 27.4% / 26.9% | 29.3% / 29.1% |
| 接受/轮 | 0.57 | 1.22 | 1.94 | 3.75 | 5.25 |

draft/轮在 14/16 例上压在 25–28 ms；唯二例外是两条长上下文 retrieve-exception
例（29.5–33.8 ms，drafter 自身 KV/context 更长）。emit 全程 ≈0（中位合计
5.6 ms/suite·rep，可忽略）。

**权重读取字节（每轮，沿用第 26 轮 §3 的 safetensors 口径）**：

| 组成 | MB/轮 |
|---|---:|
| drafter 本体（5 层 + fc + norms） | 513.9 |
| 共享 target `lm_head`（7 行） | 534.8 |
| `markov_w2` × 7 次提案 | 467.9 |
| **合计** | **1,516.6**（= 0.372 个 L1 步） |

嵌入表与 `markov_w1` 是行收集（每轮 ~33 KB），不计流量。

**每 token 有效算力**：一轮 draft ≈ **3.84 GMACs**（本体 GEMM 1.67 G +
`lm_head` 7 行 1.87 G + markov 0.23 G + fc/sdpa ≈0.07 G）；÷ 3.014 个发布
token = **1.27 GMACs/token**。GPU 上的有效速率 = 3.84 G / 26.6 ms =
**0.144 TMAC/s**——约为本机 GPU dense GEMM 可及峰值（~1.8 TMAC/s，第 25 轮
§10）的 8%、ANE 实测曲线（3.85–6.13 TMAC/s）的 2–4%。**draft 阶段 ~99% 是
权重流式读取，不是算力。**

## 2. ANE 可行性估算（任务项 2）

### 2a. 速率外推及其风险

第 25 轮实测曲线（M4，Core ML conv 程序，权重体积 → 有效速率）：

| 权重 | 速率 |
|---:|---:|
| 35 MB（2816 行） | 6.13 TMAC/s |
| 82 MB（6656 行，shipped） | 5.36 TMAC/s |
| 151 MB（12288 行） | 3.85 TMAC/s |

对数线性拟合 r(V) ≈ 6.13 − 1.56·ln(V/35 MB)（三点跨 1.46 个 e-fold）。drafter
程序的两个候选体积都**外推了 1.5–2.0 个 e-fold——相当于数据本身张开的全部
跨度**，方向可信（机制 = ANE 局部内存装不下程序、按 token 分块重流权重），
量级不可信：

| 程序变体 | 体积 | 外推速率 | compute/轮 |
|---|---:|---:|---:|
| A：仅本体（lm_head/markov 留 GPU） | 513.9 MB | ~1.9 TMAC/s | 0.9 ms |
| B：全量（自带 lm_head 副本） | 1,182 MB | ~0.64 TMAC/s | 6.0 ms |

另一条独立渐近线更硬：draft 每轮必须流 **1,516.6 MB**，而 ANE 与 GPU 共享同
一条统一内存 DRAM（实测 4 GB 档流式速率 94.2 GB/s）→ **流式下限 16.1 ms/轮**，
与引擎无关。GPU 自己跑 draft 的字节下限是 17.4 ms（按 OFF 臂 87.1 GB/s），
实测 26.6 ms。

**ANE 每轮 draft 预测耗时**（两变体均含 ~1.5 ms 程序固定下限与 ~0.5 ms host
往返）：

- 变体 A：ANE 本体 ≈ max(5.5 流式, 0.9 算) + 2.0 ≈ **7.5–9 ms**，GPU 侧
  lm_head 6.2 + markov ~9.5 = 15.7 ms → 合计 **23–25 ms**；
- 变体 B：≈ max(16.1 流式, 6.0 算) + 1.5 ≈ **18–24 ms**（流式与算力重叠程
  度未实测，乐观取下端）。

对比 GPU 现状 26.6 ms/轮：**串行换引擎最多省 2–8.6 ms/轮，且下端要求 ANE 在
1.18 GB 程序上贴满 94.2 GB/s 流式**——正是第 25 轮曲线说速率正在塌陷的体积区。

### 2b. 7 次 markov 能否映射成 Core ML 程序

可以，且是全部件里最容易的一件：链长固定为 7，可静态展开成**一个** MIL 程序
（gather → 256×130560 matmul → 加 logits 行 → argmax → int32 索引，逐步串接，
一次 predict）。权重 `markov_w2` 66.8 MB 内嵌；按第 25 轮机制（局部内存装不
下 82 MB 程序），7 次使用大概率各重流一遍 → 468 MB，流量与 GPU 现状相同。
两个风险：FP16 argmax 的近似并列翻转会改变提案（只损接受率，不损正确性，见
§4c）；`markov_w1`（130560×256）的 gather 在 MIL 里合法但需实测 placement。

### 2c. 每轮 draft 预测 vs GPU verify 窗口

ANE draft ≈ 18–25 ms，GPU verify ≈ 74 ms——**若**存在流水窗口，draft 藏进去
还有 ~50 ms 余量。但 §3 给出这个窗口不存在。

### 2d. Fit check（apple-ane 技能判据）

该技能明言「Sequential recurrences and T = 1 decode are poor fits」。draft 恰
好是：7-token 小块 + 7 步串行 markov 递归 + 每轮 context 行数 n∈[1,8] 动态
（需分桶/补齐形状）+ 5 条 KV cache 每轮 trim。形状适配本身就差，这还只是
§3 那个结构性问题之前的障碍。

## 3. 流水前提的证伪（本轮核心机制）

任务书的关键结构假设：「draft 与 verify 是流水关系，GPU 验证时 ANE 可以起草
下一轮」。**对 tap-conditioned drafter 不成立。** 代码事实：

- `DSparkEngine.generate` 每轮调用
  `draft.propose(state.pending_context, tokens[-1], ...)`（dspark.py:254）；
- `state.pending_context = target.last_hidden_taps[:, :len(published), :]`
  （dspark.py:282）——这是 **verify(r) 同一次前向** 产生的 1/10/20/30/39 层
  taps（engine.py:140–163，`verify_top1` 一次前向同时产出 logits 与 taps）；
- `tokens[-1]` = `proposals[:accepted] + [predictions[accepted]]` 的最后一个
  元素（dspark.py:273–285）——**也是 verify(r) 的产物**（校正 token）。

因此 draft(r+1) 的两个输入都是 verify(r) 的输出：draft 与 verify 是**一条依
赖链上的交替相位，不是流水级**。请求内的重叠窗口 = 0。三个表面上像窗口的
地方都不成立：

1. **verify(r) 进行中提前起草**：taps 里最晚的在第 39/40 层，前向 ~97.5% 处
   才齐；发布前缀长度要等 lm_head + accept 判定 → 可提前量 ≈ 一个 lm_head 尾
   巴（~2 ms 量级），不是窗口。
2. **按验收结果预起草（投机之投机）**：P(7 提案全收) ≈ 0.295⁷ ≈ 2×10⁻⁴（注册
   口径 1,465/4,970 = 29.5%/提案），且预起草需要的 taps 在 verify 前向完成前
   根本不存在——不是概率小的问题，是输入不存在。
3. **跨请求流水**：B1 工作负载，下一请求的 prefill 在 GPU 上，ANE 无可提前
   的 draft 输入。

唯一存在的玩法是**串行换引擎**（GPU 起草 ↔ ANE 起草，GPU 在 draft 相位本
来就空转，不存在争用红利），即 §2a 的 2–8.6 ms/轮。

## 4. 上界三档（任务项 3）

基准（suite·rep = 5-repeat 合计 ÷5）：OFF request 27,820 ms；ON request
23,286 ms（prefill 8,958 + decode 14,328），**−16.30%**。

### 4a. 假想档（先按任务书前提「draft 完全隐藏」算账）

| 档 | 假设 | request | vs OFF | 较 −16.30% |
|---|---|---:|---:|---:|
| 乐观 | draft 零代价隐藏、verify 不变 | 19,506 | **−29.88%** | +13.58 pts |
| 中性 | 隐藏但 DRAM 争用使 verify +10% | 20,560 | −26.09% | +9.79 pts |
| 悲观 | 只藏住一半 draft、verify +5% | 21,922 | −21.20% | +4.90 pts |

### 4b. 机制修正：4a 的窗口不存在

§3 证明对现行算法隐藏潜力恰为 0，4a 三档全部不可达。可达的只有串行换引擎
（draft 26.60 → ANE 18–25 ms/轮，142 轮/rep）：

| 档 | 假设 | request | vs OFF | 较 −16.30% |
|---|---|---:|---:|---:|
| 乐观 | ANE draft 18 ms/轮（贴满流式下限 + FP16 接受率无损 + 1.18 GB wired 不换页） | 22,065 | −20.69% | **+4.39 pts** |
| 中性 | ANE draft 23 ms/轮（流式+算力不完全重叠） | 22,775 | −18.13% | +1.83 pts |
| 悲观 | ANE ≥28 ms/轮（体积档速率继续塌）或 FP16 接受率 −5~10% | 23,286–24,450 | −14.9..−16.3% | −1.4..0 pts |

**判定用的上界 = +4.4 pts（乐观可达），< 5% → STOP。**

### 4c. 与既往 ANE 失败的一个有利差异

drafter 的提案由 GPU verify 判定，**FP16 drafter 的数值误差只侵蚀接受率，
不污染输出正确性**——这与 wavefront int8 语义 FAIL（probe-7 自由生成非语言）
形状不同，是本方向唯一真正有利的性质。但接受率正是本方向的收益货币：
a = 2.063 掉 10% → tokens/轮 3.014→2.89 → decode +4.3%，一口吃掉乐观档全
部余量（投机的盈亏线 a ≥ 0.905 很远，ANE 的余量不在这个量级上）。

## 5. 实现成本估算（任务项 4，不实现）

| 工作项 | 量级 |
|---|---|
| drafter 本体 → MIL：5 层 GQA + fc + RMSNorm + RoPE（动态 offset）+ 小 KV sdpa；动态 context 行 n∈[1,8] 分桶/补齐；5 条 KV cache 的 host 态管理与每轮 trim；embed 行收集留在 GPU（28.7 KB 交接） | 1–2 周 |
| `lm_head`：自带副本（程序 1,182 MB，wired 风险）或留 GPU（+28.7 KB 交接，首选） | 天 |
| markov 链 7 步静态展开单程序（§2b） | 天 |
| 精度验证：62 张量 BF16→FP16 转换、逐 op 对拍、MLComputePlan placement 全上 NE、**16 例自由生成接受率重基线**（本方向的质量门是接受率而非语义） | ~1 周 |
| 集成：串行换引擎无需线程；flag 默认 OFF；注册 bench 复测 | 天 |

合计 **2–4 工程周**，换 −1.4..+4.4 pts 的期望区间。另有 residency 尾部风险：
变体 B 程序权重按 probe-3 机制变成系统 wired 内存（+1.18 GB），叠在 MLX
10.13 GiB 峰值上的 16 GiB 主机处于 probe-5 需要压缩才敢跑的地带；int8 减半
到 ~0.6 GB 但叠加接受率风险。

## 6. 判定（任务项 5）

**STOP，写机制，不实现。**

1. **流水前提证伪**：draft(r+1) 消费 verify(r) 的校正 token 与隐层 taps，请
   求内重叠窗口 = 0；「GPU 验证 ‖ ANE 起草」对 tap-conditioned drafter 没有
   可重叠的工作。任务书 §关键结构 的判据（另一引擎有对等并行工作）在本算法
   下不满足。
2. **可达上界 < 5%**：串行换引擎乐观 +4.4 / 中性 +1.8 / 悲观 ≤0 pts，且乐观
   档要求每个不确定项同时落在最有利角落（流式贴满、FP16 无损、wired 不换页）。
3. **#250 交叉引用**：#250（taps/pipeline_decode 解耦）目前 OPEN 无结论。
   若恢复，verify 变快 → draft 占比上升、隐藏窗口（本已为 0）不变、依赖结构
   不变；串行换引擎的每轮绝对节省（3.6–8.6 ms）不变，换算到更小的 request
   基数上百分点略升（约 +0.2–0.4 pts），**不改变符号，不推翻 STOP**。同理，
   第 26 轮的 w4/int8=0 提名若被录取，draft/轮降到 22.96 ms，换引擎的可省
   空间同比缩小，上界更低。

**重开触发器**（写入 direction_reopen_trigger）：换成下一轮换入只依赖自身
产物的提案器（tap-free / lookup / 自条件变体——lookup 当前被契约禁用），重
叠窗口才真正存在，4a 的三档才重新变得可谈；或实测 ANE 在 ≥0.65 GB 程序体
积上的权重流式速率显著超过 94 GB/s，推翻第 25 轮曲线的渐近方向。

## 7. 相邻发现（不进本轮判定）

draft 内部 +54% 的字节超支（26.6 vs 17.4 ms）主要来自 7 次串行 markov GEMV
（每次 66.8 MB，M=1）。GPU 侧不碰 ANE 也有 ~2–4 ms/轮的可回收量（7 次串行
dispatch 的调度税），约合 +1–2 pts request——比本方向便宜一个数量级，建议
作为独立 backlog 项评估（本轮回不展开）。同轮的独立估算（#256）从字节侧给出
同一量级并补了一句判据：draft 已跑在流式峰值的 ~62%、距字节下限 3–4 ms/轮，
所以「把 draft 做快」单独也过不了 5% 的实现门槛——这条 backlog 项要进，得和
改变每发布 token 字节数的杠杆（接受率、验证宽度）一起算，不能单独立项。

## 口径与复现

- 无新设备测量；逐例/每轮分布从第 26 轮注册工件
  `devlocal/minicpm5-244-profile/results/dspark/{run1,run2-int8off}/comparison.json`
  的 80 个 ON 行提取（`stats.timing_ms.draft/verify` ÷ `proposal_calls`），
  每例 5 次配对重复取中位数；原工件本身满足 ABBA、双锁、vm_stat 口径。
- ANE 速率曲线引自 `runs/qwen-image21-round25-ane-attn-20261109/RESULT.md`
  §6a；外推模型与渐近线在 §2a 明写。
- 依赖链证据：`enginetailor/models/minicpm/dspark.py:254,273-285`、
  `enginetailor/models/minicpm/engine.py:140-163`。
- 引用的 recipes/lessons：`speculative-acceptance-beats-the-bandwidth-wall`
  （字节模型与盈亏线，本轮复核 HELD）、`ane-offload-marginal-trade-and-engine-
  contention`（边际定价与组合税，HELD）、apple-ane lessons L14/L45/L49/L50。
- 本轮新增 recipe：`tap-conditioned-draft-verify-is-a-dependency-chain`。
- 去重：同一轮另有一条独立估算线（#256，run
  `minicpm5-251-ane-drafter-estimate-20261109`，recipe
  `ane-speculative-draft-has-no-verify-window`），结论同为 STOP。两条线互为
  佐证而非重复证据：本轮从依赖链入手，#256 从 roofline 入手。按 owner 的去重
  要求只落一条，#256 独有的三个量（算术强度 2.57 MAC/B vs GPU 脊点 ~18.8、
  ANE 实测流式 30–48 GB/s 且随程序体积下滑、draft 已达流式峰值 ~62%）已并入
  本轮 recipe 的「Why the rate comparison is already lost」一节，#256 关闭。
