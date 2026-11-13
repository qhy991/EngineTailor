# run: dlite-decode-accept-20261113

- branch:      agent/acceptance-axis-9f9b928fd662
- base:        dc3c4649（origin/main，#339 合并后的 HEAD）
- host:        Apple M4 (10 cores), 16 GiB unified memory
- target:      qwen35-4b-dlite-m4-bf16-v1（Qwen3.5-4B + DLite）
- lever:       decode 的**接受数轴** —— 每轮提交多少 token，不是每轮多快
- issue:       #340（第 52 轮）；上游 #334 把这条轴登记为 ELIGIBLE、未测
- device_runs: **0，本轮不做设备运行**。本文件先于 RESULT 落盘；阈值与判定规则
               此后不改。RESULT 的 per-position 表来自**已归档**的 #334 收据，
               不是新一轮测量。

---

## 0. 两件先说清楚的事

### 0.1 3.86 s / 27 轮 / 4.6 token 是单例读数；判据用加权口径

dispatch 的 4.6 token/轮、29.1% 都来自 **agent-4096** 一例。#334 实测的套件加权是
**3.464 token/轮**、decode 占加权 request 的 **37.94%**（agent-4096 的 4.556 与
29.15% 只是它自己）。按 #334 的教训，单例读数不是 headroom 引用；本轮**两个口径
都算**，但判定以加权口径为准：

| 口径 | R0（token/轮） | decode 占比 | 5% e2e 需要的 R1 | 相对增幅 |
|---|---:|---:|---:|---:|
| 套件加权（A4） | 3.4638 | 37.94% | **3.9896** | **+15.18%** |
| agent-4096（dispatch） | 4.5556 | 29.15% | **5.4987** | **+20.70%** |

讽刺的是：单例口径的线**更高**（它的 decode 占比更小），所以用 dispatch 的数会
把门槛抬得更严。两个口径都算，是为了让结论不依赖选哪个。

### 0.2 「不占设备」与 teacher-forced 比对：本轮做不了后者，但前者正好够用

本轮任务写的是「用 draft 模型对 target 的 greedy 轨迹做 teacher-forced 比对」，
又写「不占设备」。这两条不能同时满足：`Draft.propose(chs, anchor)` 吃的是
target 在 anchor 处的 **12 层 hidden state**（`engine.py:93-122` 的 `propose`；
`Target.forward(..., capture=True)` 由 32 层里取 12 层），所以任何 teacher-forced
比对都必须先跑一次 4B target 的前向。本轮按纪律**不跑**。

**替代测量不是退而求其次，它量的是同一个量在「引擎实际会走到的上下文」上的值。**
引擎每轮把 draft 重新锚定在 target 已接受的 token 上（`engine.py:335`
`anchor, pivot = post[acc], chs[acc]`），而发布流被 target 逐 token 把关、就是
target 的 greedy 流。于是：若一轮走到了位置 i（前 i−1 个提案都被接受），则
第 i−1 行的输入 `d[i-1]` 已等于 target 的预测 `p[i-1]`，第 i 行的目标 argmax
`p[i]` 就是在**真实 target 前缀**上算出来的；把 `d[i]` 与 `p[i]` 比，正是
teacher-forced 的逐位置 top-1 比对。**所以 #334 收据里的 `a_r` 分布，在它走到的
每个位置上，已经是 teacher-forced 比对的输出**；由它导出的
`P(hit at i | reached i)` 就是这些上下文上的逐位置 top-1 命中率。

**唯一没量到的是「首次 miss 之后的位置」的边际命中率**（引擎永远不会走到那些
上下文）。记为**未知**，并且明确它**不是**本轮天花板口径的输入：首次 miss 之后
各行是在错误 token 上算的 argmax，不是 target 的 greedy 续写，prefix 规则用不到
它们；要用就得换验证结构 = 新算法，本轮明确排除。若 owner 仍要这条边际曲线，
§5 给出一次不点名的前向成本。

---

## 1. 天花板：同 drafter、K=7、无新算法 —— 接受数等于现值

### 1.1 结构：prefix 规则对给定的提案已是最优

`engine.py:313-335`：draft 一次给 7 个提案，target 一次验 anchor+7 行；
`acc` 是 `d[i] == p[i]` 的最长前缀（`while acc < B-1 and d[acc] == p[acc]`），
发布 `d[:acc] + p[acc]`，本轮产出 `acc+1` 个 token。

**给定这 7 个提案，没有规则能接受更多**：`acc` 之后的行，其输入 token 是第一个
错的 `d[acc]`，所以那些行的 `p` 不是 target 的 greedy 续写；要拿到真续写，必须
把 target 重新前向一遍（那是下一轮已经做的事）。因此：

> **接受数轴在本轮口径下的天花板 = 实测接受数本身。**
> 它不是「没测」，而是**规则已经把这个 drafter 能给的都拿走了**。

这条是结构性的，不依赖新测量；§1.2 只是把现值填进去。

### 1.2 现值（来自已归档的 #334 收据，不占设备）

数据：`out/k-<case>-rep<0..4>/receipt.json` 里 K=7 的全部行，49 个有效窗、10 个
注册 timing 例；按 #334 的 VOID 规则剔除 2 个（documents-8192 rep3 K=7
`swapout_delta: 508`、rep4 K=3 `+3156`），**dropped 不并回 rows**。

**一次自查**：K sweep 的 5 个 rep 是**逐 token 相同的确定性流**（逐例核对：
每个 case 的 `a_hist` 在 5 个 rep 上完全一致）。所以有效样本是**每例 1 条流、
10 条流、339 个唯一轮**；1598 轮 = 各例 5 份重复（documents-8192 只有 4 份可用），不是 5 倍独立证据。本轮一律用
339 个唯一轮，rep 重复只当一致性检查。

套件加权、published 口径（`new_tokens / rounds`，与 #334 的 3.464 同口径）：
**R0 = 3.4638 token/轮**。若按 `1 + accepted/rounds` 算是 3.4669，差 0.0031
全部来自 documents-8192 最后一轮有 4 个被接受 token 超出 256 预算、未发布；
判定用 published 口径。

逐位置命中率（唯一轮，按 case 内到达该位置的有条件比例）见 RESULT。它们是
描述性的：说明「限制在 drafter，不在规则」，不参与 §1.1 的判定。

### 1.3 换算到 e2e

一轮的成本不随接受数变（verify 照样 8 行、权重照样流一遍），所以接受数提高只
减少**轮数**：`轮数 ∝ 1/R`。加权 decode 占比 37.94% 时

> e2e 增益 = 0.3794 × (1 − R0/R1)。
> R1 = 3.9896 时正好 5%；本轮的 R1 上界 = R0 = 3.4638 → **增益 0%**。

dispatch 的 agent-4096 口径（27 轮、123 个发布 token、decode 29.15%）：
R1 = 5.4987 时轮数 27 → **22.37**，decode 省 17.15%，e2e 5%。

### 1.4 判据

**接受数轴天花板换算的 e2e 增益 ≥ 5%（A4 线）才算值得做；否则 PARK，写收据。**

代入 §1.1/§1.3：天花板增益 = **0.00%** < 5% → **PARK**。

---

## 2. 判据的边界（写死，免得测后挪动）

### 2.1 这不是「整条接受数方向死了」

它死的是**同 drafter、K=7、prefix 规则、无新算法**这一格。RESULT 会给出三条
**明确排除在本轮判据之外**的更大天花板，并说明各自的代价为何属于别的轮：

| 口径 | 接受数/轮 | 是否本轮判据 | 原因 |
|---|---:|---|---|
| 同 drafter、同规则（本轮的界） | **3.464** | 是 | 规则已最优 |
| 逐位置独立收割 `1+Σc_i`（pooled） | ≈5.62 | 否 | 需要树/多候选 = 新算法，且每轮 verify 成本未定价 |
| 完美 drafter（7/7 全收） | 8 | 否 | 需要另一个模型（新 drafter），不在「无新算法」内 |

### 2.2 可证伪点

若下列任一成立，§1.1 的「现值即天花板」就不成立，判据要重开：

1. 收据里存在某一轮：某个提案与 target 该行 argmax 相同却没有被接受（规则有
   slack）；
2. 用收据重算的加权 token/轮与 3.464 不一致（口径错）；
3. 引擎的 `pivot` 不是 target 已接受前缀的 hidden state（`engine.py:335` 反证）。

### 2.3 重新打开的触发条件

一个 drafter，其 teacher-forced 逐位置曲线（按 §5 的方式量）换算出的加权接受数
≥ **3.9896**（或 agent-4096 口径 ≥ **5.4987**）；或者一个**新算法**提案，且它
自己把每轮 verify 增量成本也定价了。二者都没有出现在本轮，故 PARK。

---

## 3. 本轮不做

- **不改一行 `enginetailor/`**，不产生候选，不跑注册 gate。
- **不跑 A/B、不占设备**（device_runs 全轮 = 0），无任何 timing 主张。
- 不测「首次 miss 后」的边际命中率（见 §0.2），不预测它。
- 不给树/多候选方案定价，也不主张它能不能过 A4。

---

## 4. 数据与卫生

- 来源：`~/Agent4Kernel/EngineTailor-research-archive/dlite-decode-receipts-20261113/`
  （#334 的仓外唯一副本；本轮核对 tar sha256 = `f1761e109b9a…`，
  与 #334 的 MANIFEST/EXPERIENCE 记录一致）。本轮只读 `out/k-*/receipt.json` 的 K=7 行。
- 本轮派生收据：`devlocal/accept/ceiling.json`（脚本 `ceiling.py`；`devlocal/`
  按 `.gitignore` 不进仓，收尾时与 RESULT 一起出仓归档，路径写入 RESULT）。
- VOID 规则照 #334：2 个 dropped 窗**不并回**任何统计；本轮 49 个有效 K=7 窗
  的全部 `swapout_delta` 为 0（#334 已核）。
- 磁盘现状 **12 GiB**，低于本轮纪律写的 15 GiB。本轮零设备运行，不受影响；
  但 §5 的设备前向必须先回收磁盘（`scripts/prune-merged-worktrees.sh`）。

---

## 5. 若 owner 要那条边际曲线的价（本轮不做）

一次 teacher-forced 前向/例：target 对 prompt+已发布轨迹做一次 prefill（等价于
一次 prefill 成本；P0 的 agent-4096 prefill 单项 **9.387 s**，模型加载
**3.518 s**），再用 draft 在每个位置取提案。10 例合计的量级**未知**（未测），
但边界是一次 prefill/例，不是一轮生成；不需要计时、不产生时机结论。
门槛：两把 Metal 锁、磁盘 >15 GiB。它**不能**改变 §1.4 的 PARK；它只能给未来
的 drafter 需求定标（逐位置曲线 vs 需要 3.9896 的增幅）。
