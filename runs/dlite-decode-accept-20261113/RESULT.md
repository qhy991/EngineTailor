---
title: dlite decode 接受数轴 —— 天花板=现值，PARK
verdict: PARK — 同 drafter/K=7/无新算法下，接受数天花板=现值 3.464 token/轮，e2e 0% < 5%
summary: 用已归档 #334 的 per-round 接受数据（49 个 K=7 有效窗、10 例、339 个唯一轮；5 个 rep 是同一确定性流）测得逐位置 top-1 命中率 0.58–0.72（case 加权 0.554–0.784），并证明 prefix 规则对给定 drafter 已最优——首次 miss 之后的行被错误 token 污染，任何规则都拿不到更多。加权现值 3.4638 token/轮；要 5% e2e 需 3.9896（+15.2%）或 agent-4096 口径 5.4987（+20.7%，27→22.4 轮）。天花板增益 0% → PARK。本轮零设备、零源码改动、零 A/B。
round: dlite-decode-accept-20261113
kind: zero-device archive analysis (no engine source touched, no candidate, no device run)
meta: runs/dlite-decode-accept-20261113/META.md (commit 1706fec9, device_runs: 0)
device_runs: 0
---

# dlite decode 接受数轴 — RESULT

```yaml
round: dlite-decode-accept-20261113
meta:    runs/dlite-decode-accept-20261113/META.md  (1706fec9, device_runs: 0)
device_runs_after_meta: 0
verdict:
  ceiling_same_drafter_K7_no_new_algorithm: 3.4638 token/round (weighted, published basis)
                                            = the realized value; e2e gain 0.00%
  criterion_5pct_e2e:                       FAIL (0.00% < 5%)
  direction:                                PARK, with a named reopen trigger
  per_position_top1:                        MEASURED from the archived #334 rounds
                                            (conditional at the contexts the engine reaches)
  marginal_after_first_miss:                NOT MEASURED (needs a target forward; round
                                            forbids device use). Not the prefix rule's
                                            ceiling input; it cannot change this verdict.
```

---

## 0. 判决

| 项 | 阈值 / 口径 | 实测 | 判 |
|---|---|---|---|
| 接受数轴天花板（同 drafter、K=7、prefix 规则、无新算法） | A4：**≥5% e2e** | **3.4638 token/轮 = 现值 → 0.00% e2e** | **FAIL → PARK** |
| 逐位置 top-1 命中率 | 无阈值，描述 | 位置 1→7：**0.705 / 0.720 / 0.645 / 0.694 / 0.675 / 0.596 / 0.581**（pooled，339 唯一轮）；case 加权 0.742 / 0.784 / 0.666 / 0.685 / 0.597 / 0.554 / 0.591 | 记录 |
| 首次 miss 之后的边际命中率 | 无阈值 | **未知**（需要 target 前向，本轮不占设备） | 记录 |
| 要过 5% 需要的接受数 | 加权 / agent-4096 | **3.9896（+15.18%）/ 5.4987（+20.70%）**；agent-4096 27 → **22.37** 轮（123 token） | 记录 |

**一句话：接受数轴不是被引擎或规则卡住，是被「同 drafter」卡住。** 规则已经把
这个 drafter 能给的 7 个提案里的最长正确前缀全部拿走；要把接受数从 3.464 提到
3.990，必须换一个更准的 drafter 或换一个验证结构（树/多候选），两者都在
「无新算法」之外，也都不在本轮。

**本轮没有改一行 `enginetailor/`，没有跑 A/B，没有设备运行，没有任何 timing 主张。**

---

## 1. 天花板为什么等于现值

### 1.1 结构：prefix 规则对给定提案已最优

`enginetailor/models/qwen35_dlite/engine.py:313-335`（本轮只读，未改）：

```python
props = self.draft.propose(pivot, anchor)          # 7 个提案
verify = mx.concatenate([anchor.reshape(1), props]) # target 一次验 8 行
...
while acc < B - 1 and d[acc] == p[acc]:             # 最长匹配前缀
    acc += 1
out.extend(d[:acc]); out.append(p[acc])             # 本轮发布 acc+1 个
anchor, pivot = post[acc], chs[acc]                 # 下一轮锚在 target 真流上
```

给定这 7 个提案，**没有规则能多接受一个 token**：`acc` 之后的行，其输入 token
是第一个错的 `d[acc]`，所以那些行的 `p` 是 target 在**错误前缀**上的 argmax，
不是 target 的 greedy 续写。要拿到真续写，必须把 target 重新前向一遍——那正是
下一轮已经在做的事。因此：

> **接受数轴在天花板口径下的上界 = 实测接受数。**
> 这不是「本轮没测」，而是**规则已经取尽**；要更高只能改 drafter 或改验证结构。

### 1.2 现值：来自已归档的 #334 收据（零设备）

数据：`out/k-<case>-rep<0..4>/receipt.json` 的 K=7 行，10 个注册 timing 例。
按 #334 的 VOID 规则剔除 2 个窗（documents-8192 rep3 K=7 `swapout_delta: 508`、
rep4 K=3 `+3156`；**dropped 不并回**），有效 K=7 窗 **49**。

**一次必须记的自查**：K sweep 的 5 个 rep 是**同一条确定性流**——逐例核对，每个
case 的 `a_hist` 在全部 rep 上完全一致（确定性 greedy；#334 的 same-K 控制在
两例上实测重跑逐 token 相同）。所以 1598 轮 = 各例 5 份
重复（documents-8192 只有 4 份可用），**有效样本是 10 条流、339 个唯一轮**。
本轮所有 per-position 统计用 339；rep 重复只作一致性检查，**不当作 5 倍独立
证据**（#334 的 pooled 直方图当时未拆这一点，数值不变，但 CI 会宽 √5 左右）。

| 口径 | 值 |
|---|---:|
| 套件加权 published（`new_tokens/rounds`，与 #334 的 3.464 同口径） | **3.4638 token/轮** |
| 套件加权 accepted（`1 + accepted/rounds`） | 3.4669 token/轮 |
| 差别 | 0.0031，全部来自 documents-8192 最后一轮被 256-token 预算截断 |
| 唯一轮 pooled（未加权） | 3.0649 token/轮 |
| 加权 a=0 的轮 | **25.8%**（pooled 29.5%） |
| 加权 a=7 的轮 | **7.0%** |

唯一轮 pooled 的 `a_r` 分布（339 轮）：
**a=0..7 = 100 / 67 / 61 / 34 / 25 / 21 / 13 / 18**（29.5% / 19.8% / 18.0% / 10.0% /
7.4% / 6.2% / 3.8% / 5.3%）——与 #334 的 1598 轮 pooled 直方图
（29.6 / 19.4 / 17.6 / 10.0 / 7.4 / 6.4 / 3.9 / 5.5%）在采样噪声内一致，
确认这次“去重复”没有改变分布。按 timing 权重加权的 `a_r` 是
**25.8 / 14.8 / 17.7 / 9.6 / 12.3 / 6.8 / 5.9 / 7.0%**。

判定用 published 的 3.4638：它是**发布 token**的口径，也是 #334 写 3.464 的口径。

### 1.3 逐位置 top-1 命中率（本轮的新数字）

`c_i = P(命中位置 i | 到达位置 i) = (a≥i 的轮数) / (a≥i−1 的轮数)`。
分母是到达该位置的轮——对每个到达的轮，前 i−1 个提案都已等于 target 的 argmax，
所以第 i 行的 `p[i]` 是在**真实 target 前缀**上算的；把 `d[i]` 与 `p[i]` 比，
就是 teacher-forced 的逐位置比对（META §0.2 的论证）。

**pooled（339 唯一轮）**：

| 位置 i | 到达轮 n | 命中 | 命中率 | Wilson 95%（naive） | case 加权（权重在有效例上重归一） |
|---:|---:|---:|---:|---|---:|
| 1 | 339 | 239 | **0.7050** | 0.654–0.751 | 0.7421 |
| 2 | 239 | 172 | **0.7197** | 0.660–0.773 | 0.7844 |
| 3 | 172 | 111 | **0.6453** | 0.571–0.713 | 0.6659 |
| 4 | 111 | 77 | **0.6937** | 0.603–0.772 | 0.6846 |
| 5 | 77 | 52 | **0.6753** | 0.565–0.769 | 0.5973 |
| 6 | 52 | 31 | **0.5962** | 0.461–0.718 | 0.5538 |
| 7 | 31 | 18 | **0.5806** | 0.408–0.736 | 0.5912 |

CI 是朴素二项（Wilson），把同一 case 内串行的轮当独立，**偏窄**；honest 的散布
看逐例表。**逐例（唯一轮，每例 1 条流）**：

| case | w | reps | 轮 | token/轮 | c1 | c2 | c3 | c4 | c5 | c6 | c7 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `code-en-test` | 0.075 | 5 | 17 | 4.588 | 0.824 | 0.929 | 0.846 | 0.909 | 0.600 | 0.833 | 0.400 |
| `code-zh-fix` | 0.075 | 5 | 5 | 3.400 | 0.600 | 1.000 | 1.000 | 1.000 | 0.000 | — | — |
| `history-zh-plan` | 0.100 | 5 | 25 | 1.960 | 0.480 | 0.500 | 0.500 | 0.667 | 0.500 | 0.000 | — |
| `agent-4096` | 0.150 | 5 | 27 | 4.556 | 0.815 | 0.909 | 0.750 | 0.867 | 0.923 | 0.750 | 0.556 |
| `agent-8192` | 0.150 | 5 | 27 | 4.630 | 0.889 | 0.875 | 0.810 | 0.765 | 0.923 | 0.583 | 0.571 |
| `documents-2048` | 0.100 | 5 | 93 | 2.742 | 0.645 | 0.633 | 0.711 | 0.630 | 0.706 | 0.333 | 1.000 |
| `documents-8192` | 0.100 | 4 | 97 | 2.629 | 0.722 | 0.643 | 0.489 | 0.545 | 0.500 | 0.667 | 0.500 |
| `retrieve-en-summary` | 0.100 | 5 | 22 | 3.364 | 0.864 | 0.737 | 0.571 | 0.625 | 0.600 | 0.667 | 0.500 |
| `tool-en-route` | 0.075 | 5 | 6 | 3.667 | 1.000 | 0.833 | 0.600 | 0.667 | 0.000 | — | — |
| `tool-zh-search` | 0.075 | 5 | 20 | 1.900 | 0.450 | 0.778 | 0.286 | 0.000 | — | — | — |

「—」= 该例在这个位置之前就再没有轮到达（不是 0）。晚位置的分母很小
（位置 7 只有 31 轮、18 命中；逐例 tool-zh-search 位置 4 只有 2 轮、0 命中），
所以逐例晚位置的 c 只能当**形状**读，不能当精确率读。

**形状**：这不是「第一个位置好、后面崩」的曲线。case 加权的逐位置率是
0.742 → 0.784 → 0.666 → 0.685 → 0.597 → 0.554 → 0.591，**大部分在 0.55–0.78
之间平台，只在 6–7 位置明显下降**；pooled 也一样（0.705 → 0.720 → … → 0.581）。
结合 a=0 的加权 25.8%，限制是**整个 drafter 的逐位置精度**，不是某一处实现。
（对比：如果是一个「首提案好、尾部坏」的 profile，位置 1 会明显高、位置 2–7
连续掉——这里不是。）

### 1.4 换算到 e2e：X 与 Y

轮成本不随接受数变（verify 照付 8 行、权重照流一遍），所以接受数只减少**轮数**：
`轮数 ∝ 1/R`。因此 `e2e 增益 = decode 占比 × (1 − R0/R1)`。

**dispatch 的 agent-4096 口径**（27 轮、123 个发布 token、decode 3.86 s / 13.243 s
= 29.15%）：

| | 现在 | 5% e2e 需要 |
|---|---:|---:|
| token/轮 | 4.556 | **X = 5.4987**（+20.70%） |
| 轮数（123 token） | 27 | **Y = 22.37** |
| decode 节省 | — | 17.15% |
| e2e | — | 5.00% |

（dispatch 写 4.6 是同一数的四舍五入，代入得 X ≈ 5.55、Y ≈ 22.1；不影响结论。）

**套件加权口径**（#334 的 37.94% decode 占比，A4 用的那条）：

| | 现在 | 5% e2e 需要 |
|---|---:|---:|
| token/轮 | 3.4638 | **3.9896**（+15.18%） |
| decode 节省 | — | 13.18% |

**本轮的 R1 上界 = R0 = 3.4638 ⇒ e2e 增益 0.00%。**

一个便于对外沟通的标尺（不是测量）：把 prefix 链拟合成**均匀**逐位置命中率 p
（`1 + Σ_{i=1..7} p^i`），现值 3.464 对应 **p ≈ 0.736**；3.990 需要
**p ≈ 0.786**。也就是说，若七个位置的精度都提 5 个点，5% 线才刚好够到——
而 case 加权的实测逐位置率在位置 5–7 只有 0.55–0.60（位置 6–7 pooled 也是 0.58–0.60）。

---

## 2. 判据与边界

### 2.1 判据

**接受数轴天花板换算的 e2e 增益 ≥5% 才算值得做；否则 PARK，写收据。** 代入
§1.1 的结构界与 §1.2 的现值：**0.00% < 5% → PARK**。

### 2.2 判定只依赖一条结构事实，per-position 表是描述不是判据

即使把逐位置表拿掉，「天花板 = 现值」也成立（§1.1 的证明不依赖任何新数字）。
逐位置表回答的是另一个问题：**限制在哪**。答案是 drafter：case 加权的位置 5–7 只有
0.55–0.60（pooled 位置 6–7 是 0.58–0.60），而位置 1–2 有 0.70–0.78；这不是规则在浪费命中，是命中本身不够。

**可证伪点（META §2.2，逐条核过）**：

1. **规则有 slack？** 没有：`acc` 的定义就是最长匹配前缀；`d[:acc]` 全被发布，
   `p[acc]` 是 bonus，`d[acc]` 之后的提案没有进入目标流。收据只记 `a`，不能独立
   审计「匹配了却没接受」；证据是 `engine.py:313-335` 的循环本身，加上 #334 的
   identity 探针（探针 K=7 臂在 4 例上与出厂 `engine.generate()` 逐 token 相同、
   轮数相同）。
2. **加权数对不上 3.464？** 对上：3.4638（published）；accepted 口径 3.4669，
   差 0.0031 来自 documents-8192 的预算截断。
3. **`pivot` 不是 target 已接受前缀的 hidden state？** `engine.py:335`
   `anchor, pivot = post[acc], chs[acc]`：`post[acc]` 是 target 在该行的 argmax，
   `chs[acc]` 是同一行的 hidden state；到达第 acc 行的前提是前 acc 个提案全中，
   所以它就在 target 的真流上。

### 2.3 本轮判据**不**覆盖的更大天花板（明确排除，免得把 PARK 读成「整条方向死了」）

| 口径 | 接受数/轮 | 为什么不是本轮判据 |
|---|---:|---|
| 同 drafter、同规则（本轮的界） | **3.464** | 规则已最优 |
| 逐位置独立收割 `1+Σc_i`（pooled） | ≈**5.62** | 需要树/多候选 = **新算法**；每轮 verify 增量成本未定价；同 drafter 每位置只给一个提案，独立收割没有实现路径 |
| 完美 drafter（7/7 全收） | **8** | 需要**另一个模型**（新 drafter / 重训），不在「无新算法」内 |

这三条的前两条给出了「如果换掉约束，能到哪」，但它们**不是**本轮判据的结果，
也**没有被本轮定价**。树/多候选的每轮 verify 成本可能把收益吃掉，那是下一轮的
题目，不是这里的结论。

### 2.4 Reopen 触发条件

一个 drafter，其 teacher-forced 逐位置曲线换算出的加权接受数 **≥3.9896**
（或 agent-4096 口径 **≥5.4987**）；或者一个**新算法**提案，且它自己把每轮
verify 的增量成本也定价了。没有这样的输入出现在本轮，故 PARK。

### 2.5 决策证据（observed / inferred / unknown，按 `docs/AGENT-OPTIMIZATION.md`）

| 主张 | 类别 | 来源与范围 | 允许的判定 / 缺的证据 |
|---|---|---|---|
| prefix 规则对给定 drafter 已最优 | **observed**（源码） | `engine.py:313-335`；8 行 verify；首次 miss 后的行被错误 token 污染 | 天花板 = 实测接受数。无缺口。 |
| 加权接受数 3.4638 token/轮 | **observed** | 49 个 K=7 有效窗 / 10 例 / 339 唯一轮；published 口径 | 本轮 R1 的上界。5 个 rep 是同一确定性流，不是 5 倍独立证据 |
| 逐位置 top-1：0.705…0.581（pooled） | **observed**（条件量） | 同一收据；分母是到达该位置的轮 | 限制在 drafter；首次 miss 后的边际率 **unknown** |
| 5% e2e 需要 R1 = 3.9896（加权）/ 5.4987（agent-4096） | **inferred**（算术） | decode 占比 37.94% / 29.15%，来自 #334 | 阈值的口径若变（换硬件/换 suite），重算 |
| `1+Σc_i ≈ 5.62` 与完美 drafter 8 token/轮 | **conditional**（反事实） | pooled 逐位置率 / 定义 | 不是本轮判据；树/多候选的 verify 成本 **unknown**，新模型不在范围 |
| 树/多候选的每轮成本 | **unknown** | 未测 | 若未来有新算法提案，它必须先自带这个数 |
| 接受数候选能否保持逐 token 语义 | **inferred / risk** | 逐 token 兜底见 `engine.py:321-331`；#334 §3 实测的是 K 通道 | 候选必须过注册 gate + 完整答案语义审阅；上下文长度通道未测 |

### 2.6 语义不变性：verifier 逐 token 兜底，但不能只靠这句话

本轮没有候选，所以没有 e2e 语义要判；但**任何后续接受数候选的语义判据必须写清**：

- **逐 token 兜底成立**：发布流里的每个 token，要么是被接受提案 `d[i]`（它等于该行
  target 的 argmax `p[i]`，而该行的上下文是真实前缀），要么是 bonus `p[acc]`；
  所以每个发布 token 都是 target 在该上下文里的选择（`engine.py:321-331`）。
- **但「同 token 序列」不能只由这句话推出**：接受数变高 → 同样的发布 token 用更少
  的轮次 → 每次 8 行 verify 的上下文长度序列变了。**这一步是否足以改变近平局仲裁，
  本轮没有测**——#334 §3 实测的是另一条通道（行数 K+1 改 GEMM 分块/归约顺序；
  documents-2048 首次分歧那步 top1 = top2 = 21.625，精确平局；同 K 重跑逐 token
  相同，控制组通过）。上下文长度对同一个 8 行 kernel 的影响记为**风险，不是观察**。
  「verifier 兜底」保证的是**每个 token 都被 target 选过**，不是**与基线逐 token 相同**。
- 因此：接受数轴的候选必须过**注册 gate（teacher-forced top-1 ≥98% + 控制）+ 完整
  答案语义审阅**；一个只证明「比基线接受更多」的 probe **不能**声称语义不变。本轮是
  archive-only，没有候选，不跑 gate、不主张任何语义结论。

---

## 3. 本轮没测的（明确写，不补成区间）

1. **首次 miss 之后的边际逐位置命中率 = 未知。** 它需要 target 对
   prompt+轨迹做一次前向（draft 吃 target 的 12 层 hidden state），而本轮纪律
   是「不占设备」。它**不是** prefix 规则天花板的输入（§1.1），所以不影响 PARK。
   要它的话：每例一次 prefill 级别的成本（P0 的 agent-4096 prefill 单项
   **9.387 s**；模型加载 **3.518 s**），10 例合计**未知**；需两把 Metal 锁、
   磁盘 >15 GiB（本机现在 **12 GiB**，低于本轮纪律写的 15 GiB——本轮零设备，
   不受影响，但下一次设备前向先回收）。
2. **树/多候选的成本模型 = 未定价。** 所以 §2.3 的 5.62 不是「可获得的收益」。
3. **注册 gate = 未跑。** 没有候选；archive-only。

---

## 4. 知识复用与可迁移的两条

**用到的现有材料**：recipe `speculative-acceptance-beats-the-bandwidth-wall` ——
它的机制 2（最优提案数不是最大提案数）在 #334 已被实测检验（K≠7 都 FAIL），本轮
不重复；机制 1（宽度 ≤4 保持位精确）**不可迁移**：dlite 的 block=8 烧在 checkpoint
里，且 #334 §3 已证 K 改变的是 GEMM 归约顺序/平局仲裁，不是「窄宽度安全」；
机制 3（M-scoped 量化 lane 与多行 verify 互斥）不适用——本路径的 draft 头已是
w4g32、target 没有被 M 限定的量化 lane。recipe 的「accepted token/轮 是配置指纹」
这条本轮用上了：5 个 rep 的 `a_hist` 逐例完全一致，正是这个指纹，也是把
1598 轮还原成 339 唯一轮的依据。skills：`enginetailor-engine-design`（沿生产
调度追、把 observed/inferred/unknown 分开、不用历史未配对差定义分辨率）与
`enginetailor-hillclimb`（选一个能改变下一决定的 bounded diagnostic；没有锚的
量不编区间；方向关闭要带 reopen 条件）。

1. **对「verifier 按最长前缀接受」的投机 lane，接受数轴的天花板就是现值，
   除非换 drafter 或换验证结构。** 这不是测得慢，是结构：第一次 miss 之后的行
   已经被错误 token 污染，任何「更聪明的接受规则」都拿不到它们。要判断一条
   decode 方向还值不值得做，先问「它的度量是 ms/轮 还是 ms/accepted-token」，
   再问「同一 drafter 下，接受规则还有没有 slack」——后者一次源码阅读 + 一次
   算术就够，不需要设备。
2. **K sweep 的 5 个 rep 是同一确定性流，不是 5 倍独立证据。** 本轮核对：
   每个 case 的 `a_hist` 在全部 rep 上完全一致，所以 1598 轮 = 339 唯一轮 × 重复。
   pooled 的**率**不受影响，但 CI 会偏窄 √5；逐例散布才是 honest 的分散度。
   以后引用 #334 的 pooled 直方图时一并带上这句，不改它的任何数值。

---

## 5. 收据与复现

| 项 | 值 |
|---|---|
| 来源 | `~/Agent4Kernel/EngineTailor-research-archive/dlite-decode-receipts-20261113/`（#334 的仓外唯一副本） |
| 来源校验 | tar sha256 `f1761e109b9ad4bb976e1a470647701393b9b4e655998e349323e4502232f8d8`，与 #334 的 MANIFEST/EXPERIENCE 一致 |
| 本轮脚本 | `ceiling.py`，sha256 `7a885e5d6f83b1941c51e8154d0c7592e5ae8dfb96fe918740e6efb4db80fe47` |
| 本轮派生收据 | `ceiling.json`，sha256 `7ba2e81e9f44a5c3907bfd67e7df19aba6474d5d235f9e3ab30855c4e6cdd76f` |
| 出仓归档 | `~/Agent4Kernel/EngineTailor-research-archive/dlite-decode-accept-20261113/`（+ 同级 `.tar.gz`，sha256 `ff5c648490fc2b64cc94a27e393e42307279284ca09dd1c932e7b8e4d6d04dad`；含脚本、收据、`MANIFEST.md`、`SHA256SUMS`） |
| 重跑 | `python3 ceiling.py > ceiling.json`，确定性，无模型/MLX/随机性 |
| 引擎差异 | `git diff dc3c4649..HEAD -- enginetailor/` = 空 |
| 设备 | 0 次运行；无 Metal 锁；无 timing 主张 |
| VOID | 2 个 dropped 窗不并入；49 个有效 K=7 窗的 `swapout_delta` 全 0（#334 已核） |

脚本只读 `receipt.json` 的 `K==7` 行：按 case 聚合 `a_hist`（并断言 rep 之间
逐字节一致）、算 `c_i` 与 Wilson CI、用 `weight` 加权、再用
`e2e = share × (1 − R0/R1)` 反解 X。没有模型、没有 MLX、没有随机性。
