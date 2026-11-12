# run: dlite-prefill-step-20261113

- branch:      task/dlite-prefill-p0-20261112
- base:        7cfded5d（P1 A/B 收档后的 HEAD）
- worktree:    /Users/haiyan-mini/src/EngineTailor/dlite-prefill-p0-20261112
- host:        Apple M4 (10 cores), 16 GiB unified memory
- target:      qwen35-4b-dlite-m4-bf16-v1 (Qwen3.5-4B + DLite)
- lever:       `enginetailor/models/qwen35_dlite/engine.py:44` 的 `PREFILL_STEP = 512`
- issue:       P1 的 ②′a FAIL 后 owner 选了「先改引擎再谈 ANE」
- device_runs: **0 at the time of this commit.** 本文件在本轮任何设备运行之前落盘并
               提交；阈值此后不改。测量写入同目录 RESULT.md，不回头改本文件。

**这是第三份预注册，与前两份并列，不修订任何一份。**
`runs/dlite-prefill-p0-20261112/`（P0）与 `runs/dlite-ane-share-p1-20261113/`（P1）
**一字不动、继续有效**。本文件问的是一个**与 ANE 无关**的问题。

---

## 0. 先说会让你想取消这轮的那个数

A4（`docs/EXPERIMENT.md` §5c）要求任何 task spec 在 dispatch 时给出
**headroom citation**，并规定**天花板 <5% e2e 的条目自动 PARK**。先算这一条。

### 0.1 这个杠杆只碰 suite 的一半

`PREFILL_STEP` 只在 `prompt_tokens > 512` 时才切第二刀。注册 timing 10 例里：

| | 例 | 权重 | 加权 prefill |
|---|---|---:|---:|
| **受影响**（T>512） | documents-2048 / agent-4096 / agent-8192 / documents-8192 | **0.500** | **7.036 s** |
| 不受影响（T≤512） | 6 个 short 例（78–407 token） | 0.500 | 0.258 s |

加权 request 合计 11.752 s。**受影响部分 = 加权 request 的 59.87%。**
→ 要够到 A4 的 5% e2e 线，这个杠杆必须吃掉**受影响 prefill 墙的 8.35%**。

### 0.2 绝对天花板已经贴着（甚至低于）那条线

P0 实测 8K 整体 prefill 在 **P** 上已达同机 BF16 GEMM 峰的 **92.5%**（#325 口径）
/ **86.5%**（causal 口径）。假设 `PREFILL_STEP` 能把**剩下的全部差距**都吃掉
（任何调度改动都做不到这点，这是上界的上界）：

| FLOP 口径 | 8K 整体达成率 | prefill 上界 | **e2e 上界** |
|---|---:|---:|---:|
| #325 口径 | 92.5% | −7.5% | **−4.49%** |
| causal 口径 | 86.5% | −13.5% | **−8.08%** |

**在 #325 自己的 FLOP 口径下，这个杠杆的绝对上界 4.49% 已经低于 A4 的 5% WIN 线。**
P1 又把 MLP 模块收紧到 **T=512 时 94.8% 的 GEMM 峰**，所以 MLP 那半（占 S 的 51.9%）
最多只剩 5.2% 可拿。

**→ 这是一个 marginal 杠杆，按 A4 item 4 有被自动 PARK 的资格。**
**要不要跑，是 owner 的决定。** 我把判据写完，并把 S0 设计成**不改源码也能把这个
上界测实**——跑完 S0 就能知道该不该做 S1，代价是几小时而不是一轮 campaign。

---

## 1. 这个杠杆是什么、不是什么

`engine.py:167-171`：

```python
def prefill(self, toks, cache, capture=True):
    for s in range(0, toks.size - 1, PREFILL_STEP):
        self.forward(toks[s:min(s + PREFILL_STEP, toks.size - 1)], cache, capture=False, last_only=True)
        mx.eval([x for c in cache for x in c.state if isinstance(x, mx.array)])
    return self.forward(toks[-1:], cache, capture=capture, last_only=True)
```

P1 实测的分段数（capture，非推算）：

| T | step=512（现状） | 1024 | 2048 | 4096 |
|---:|---:|---:|---:|---:|
| 2048 | 5 段 / 4 次 sync | 3 / 2 | 2 / 1 | 2 / 1 |
| 4096 | 9 段 / 8 次 sync | 5 / 4 | 3 / 2 | 2 / 1 |
| 8192 | **17 段 / 16 次 sync** | 9 / 8 | 5 / 4 | 3 / 2 |

**可能的收益来源**（本轮要逐项测，不是假设）：

1. 去掉 `mx.eval` 同步点本身的开销——**P0/P1 都没测过它，完全未知**；
2. 更大 T 的 kernel 效率——**P1 已证明 MLP 这条几乎没有**（T=512 已 94.8%）；
3. 更少的 kernel 启动；
4. 重叠结构变化——P0 实测 8K `overlap = S − P = 6.041 s (22.9% of S)`，
   同步点变少**可能**让重叠变多，也**可能**变少。方向未知。

**代价**（同样要测）：

1. **activation 峰值**——这是硬约束。P1 的 8K capture 峰已 **10.85 GB**，
   32K gate 全 26 例实测峰 **12.64 GB**（#325），主机 16 GiB；
2. attention mask 随 `chunk × context` 增长；
3. **数值可能漂移**——GDN 是序列递归，分块大小变了，累加顺序就变了。
   这不是量化，仍属 faithful class，但**必须过注册 gate**，且先做位级比对。

**这个杠杆与 ANE 无关。** 它自己就会改变 prefill 的 overlap 结构，
收益与代价都未测。**本文件不为 ANE 做任何铺垫，也不主张它会让 P1 的 ②′a 翻过来。**

### 1.1 一个对照锚（事实，非论据）

同仓的 stock MLX lane 用 `PREFILL_STEP_SIZE = 2048`
（`enginetailor/models/mlx/bench_stock.py:50`）。dlite 的 512 由引擎创建时带入
（`fe8627fe`），**源码里没有注释说明为什么是 512**。

**这只说明 512 不是一个有记录的调优结果，不说明 2048 更好。** 不同模型、不同形状、
不同 KV 结构，不可照搬。

---

## 2. 前置

| # | 前置 | 对 S0 | 对 S1 | 谁关 |
|---|---|---|---|---|
| 1 | `README.md:63-64` 的 ANE scope amendment | **不需要** | **不需要** | — |
| 2 | `CAMPAIGNS.md` 的 dlite cell 行（OPEN） | **不需要** | **需要** | **owner** |

**第 1 条这轮用不上**：本轮不碰 ANE、不加载 Core ML、不建任何 ANE 程序。
选项 2 之所以是选项 2，正因为它绕开了那条 scope。

**第 2 条仍然挡着 S1。** A4 item 4：「The orchestrator dispatches only ELIGIBLE
backlog items belonging to **OPEN cells**.」这条管的是**所有 source 任务**，
不只是 ANE 的。改 `engine.py:44` 是 source 改动。
**2026-11-13 核验：`CAMPAIGNS.md` 全文 0 处 "dlite"，cell 仍不存在。**

A4 item 2 还要求 dispatch 时写明 (a) WIN 线 (b) 预算 (c) headroom citation：
(a)(c) 见 §0 与 §4，(b) 见 §3。**(c) 的结论是这个杠杆 marginal，这句本身就是 citation。**

---

## 3. 分两阶段：S0 不改源码，S1 才改

| | S0 | S1 |
|---|---|---|
| 改源码 | **否**（探针进程内用真实 prompt 测分块成本） | **是**（`engine.py:44`） |
| 需要 cell | **否**（archive-only 探针，与 P0/P1 同类） | **是** |
| 产出 | 同步点成本、T-scaling、峰值曲线 → **把 §0 的上界测实** | gate + bench ABBA |
| 预算 | **≤4 h 设备时间** | ≤12 h，**≤2 个候选 step 值** |
| 失败即停 | ① 或 ② 不满足 → **不进 S1** | 判据见 §4.2 |

**S0 测的是「换成更大的 step 之后，那几段 forward 加起来省多少」，
不改引擎实际发什么。** 做法见 §5.1——它只调用现有 `forward()`，和 P0 的 W3、
P1 的 A 臂同类，**不改一行 `enginetailor/`**。

**S0 不足以主张任何收益**：它测的是分段成本之和，不是生产墙钟。
`P = S − overlap`，S0 给的是 ΔS 的估计，**ΔP 要 S1 的 bench 才算数**。

---

## 4. 判据（写死，不事后调）

### 4.1 S0 — 四条

| # | 判据 | 阈值 | 不满足 |
|---|---|---|---|
| **①** | 最优 step 相对 512，在**受影响 4 例**上节省的分段时间和（ΔS） | **≥ 8.35% 的受影响 prefill 墙**（= A4 的 5% e2e，§0.1 换算） | **不进 S1**，按 A4 item 4 提 PARK |
| **②** | 该 step 下 **32K** 单请求 activation 峰 | **≤ 13.0 GB**，且窗口内 swapout 增长 = 0 | 该 step **STOP**；换更小的 step 重判 |
| **③** | 位级比对：step=S 与 step=512 的 prefill 末 logits | 报告 `max|Δ|` 与是否位等 | **无阈值**。位等 → faithful；不位等 → 记录漂移，S1 仍以注册 gate 为准 |
| **④** | 同步点自身成本：每次 cache-state `mx.eval` 的墙钟 | 报告 | **无阈值**，这是机制归因，用来解释 ① 的数从哪来 |

**① 的 8.35% 不是我挑的，是 A4 的 5% e2e 除以 59.87% 算出来的**（§0.1）。
**② 的 13.0 GB**：主机 16 GiB，#325 的 P2a 档 guard 是 14 GB，32K gate 实测峰已
12.64 GB；13.0 给 S1 的 ABBA/trace 留 1 GB，**比 14 严，不比它松**。

### 4.2 S1 — 沿用注册判据，一字不改

| # | 判据 | 阈值 | 不满足 |
|---|---|---|---|
| **G1** | 注册 gate（`python -m enginetailor.models.qwen35_dlite.gate`） | **GATE PASS** | **STOP**，不合并 |
| **G2** | 注册 bench，ABBA/BAAB，`rank_stats.timing_verdict` | 无 case 回退 **>3%** | **STOP** |
| **G3** | 加权 request | **≥5% → WIN**；稳定正增益但 <5% → **ENABLE**；否则 **STOP** | 按 #325 §3.8 的 P2a 原文 |
| **G4** | 全 26 例 gate 峰 | **≤ 14.0 GB**，swapout 0 | **STOP** |

**不改 suite、不改 bench、不改 oracle、不改 timing 权重、不改 gate 判据。**
收益只能按 `ΔP = ΔS − Δoverlap` 读（P1 META §5），**禁止**用 S0 的 ΔS 当收益主张。

---

## 5. 怎么测（与阈值同时落盘）

### 5.1 S0 的探针

- 素材：`workload.json` 的 **4 个受影响 timing 例** + **32K 的 `agent-32768`**
  （只用于 ② 的峰值，不计入 ①，因为它不在 timing 权重里）。
  `prompt_token_ids` + `prompt_ids_sha256` 钉死，**不用随机 token、不用重复文本**。
- 方法：一个进程一个 (case, step)。对每个 step ∈ {512, 1024, 2048, 4096}，
  按该 step 切出 token 切片，**依次调用现有 `self.forward(...)` 并在每段末尾做
  与引擎相同的 cache-state `mx.eval`**，分别计时「forward 段」与「sync」两部分。
  这复刻 `prefill()` 的循环而**不改它**，和 P0 的 W3 / P1 的 A 臂同类。
- `ΔS` = `Σ(段 + sync) @512 − Σ(段 + sync) @S`，同一进程内轮转 step 顺序，
  **每个 (case, step) ≥5 轮取中位**。
- ③：每个 step 跑完整 prefill 后取末 logits，与 step=512 的逐位比。
- warmup：照搬 `bench.py:71-72`（`generate(最短 timing 例, 32, EOS)`）。
  **P0 §B.11 吃过漏 warmup 的亏（短例 prefill 虚高 62%），不重犯。**

### 5.2 S1

`engine.py:44` 改一个常数，别的不动。注册 gate + 注册 bench 的 ABBA/BAAB，
baseline 用 detached worktree，一次 visit 一个新进程——**全部走注册路径，不自建**。
**≤2 个候选 step 值**（由 S0 选出，S0 之前不预选）。

### 5.3 账本与护栏（两阶段同）

- 双 Metal 锁（`/tmp/enginetailor-metal.lock` + `~/.cache/enginetailor/metal-measure.lock`），
  经 `orchestrate/lock_run.py` 跨 exec 持有；**单实例驱动**
  （P1 §I 记过一次重复 driver，虽未污染数据，流程仍要收紧）；
- 每个 run 新 `--out`；一个窗口一个新进程；
- swapout 增长 ≠ 0 → **整窗 VOID 丢弃**，原样记录，不进任何表；
- 峰值 guard：S0 **13.0 GB**，S1 **14.0 GB**；swap > 8 GB 或磁盘 < 8 GiB **立即停**；
- 不改 suite / bench / oracle / 判据；S0 不改一行 `enginetailor/`；
- **判据不放宽。** 测不了就写「本机测不了」，不写「测了不好」。

---

## 6. 事前预测（先写，测完逐条对账）

1. **① 大概率不过。** 理由：P1 实测 T=512 的 MLP 已达 GEMM 峰 94.8%，MLP 占 S 的
   51.9%；8K 只有 16 次 sync，要吃掉 8.35% 的 prefill 墙（8K 上约 **1.70 s**），
   等于每次 sync 平均要值 **106 ms**。我预计 sync 实测在 **1–20 ms** 量级，
   那样 ① 只能拿到 **0.1–2%**，差一个量级。
2. **真正可能让 ① 过的只有重叠结构变化**（§1 的第 4 项），而它方向未知——
   同步点变少也可能**减少**可重叠的独立工作。我**不预测**它的符号。
3. **② 在 step=4096 上大概率不过**：8K 的 capture 峰已 10.85 GB，
   32K + 4096 块的 mask 是 `4096 × 32768 × 2 B = 268 MB` 单层瞬态。
   我预计可行上限在 **1024 或 2048**。
4. **③ 大概率不位等**：GDN 是序列递归，分块变了累加顺序就变了。
   预计 `max|Δ|` 在 BF16 的 1–2 ULP 量级，但这**要测，不要猜**。
5. **整轮最可能的终局：S0 的 ① 不过 → 不进 S1 → 按 A4 item 4 提 PARK，
   并在 BACKLOG 里记下实测天花板。** 那样这一轮的价值是**把 §0 的纸面上界变成
   实测上界**，花几小时而不是一轮 campaign。

**预测写在此处，对错都记。P0 §B.8 我方向对机制错，P1 §H 我单位错 —— 这次把
「每次 sync 要值 106 ms」这个可证伪的量写进来，就是为了让它能当场被打脸。**

---

## 7. 本轮不主张

- 不主张 `PREFILL_STEP` 应当改；§0 的算术说它 marginal，S0 要把这句话测实。
- 不主张 512 是错的。它只是**没有记录在案的调优理由**（§1.1）。
- 不主张 S0 的 ΔS 是收益；`ΔP = ΔS − Δoverlap`，ΔP 要 S1 的 bench。
- 不主张本轮与 ANE 有任何关系；P1 的 ②′a STOP **不因本轮翻案**。
- 不主张 P0 / P1 的任何结论改变；两份 META 与 RESULT 一字不动。
- 不主张 §2 的 cell 前置已关闭——**实测未关**，S1 因此不得开始。
- 不主张 cell 状态变化，不提 closure。
