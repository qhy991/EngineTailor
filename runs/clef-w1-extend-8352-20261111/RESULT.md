---
slug: clef-w1-extend-8352-20261111
verdict: KEEP at the owner's median+parity+swap bar (median +3.87%, 5/5 blocks, 8-case max|dp|=0.0155); target 3% per-case guard FAIL, so not a clean landing and the default stays 5632
gate: NOT_RUN (protocol_contract.DATA_ROOT for chip m4 absent on this host; campaign deadline 2026-10-11 also passed)
device_runs: 32-layer census (1 process) + 10 residency processes + 4 A/A + 10 ABBA arms + timeline arms
metric_name: request geomean ms (engine-native, registered 8-case timing suite)
metric_direction: lower is better
metric_level: L1 (measured this host, swapout-guarded timed windows)
cell: clef-flash9b-4bit-m4-text-b1-4k
related: issue #300/#305 (rounds 39/41), PR #301 (draft/opt-in), issue #297/#299 (the probe this verifies), PR #298
---

# 第 39 轮 — Clef W1 扩展到 78.125%：engine-native 证据

设备 Apple M4 / 16 GiB，环境 `clef-m4-ane-env`（MLX 0.32.3, coremltools 9.0），
snapshot `clef-flash-4bit-b5adbe2`。候选 `b229209d`，shipped 基线 `03f17029`。

**本轮不是落成（landing）。注册验收 gate 跑不了，扩展保持 opt-in、PR 保持 draft。**

## 0. 事前预报（在本轮任何测量之前已记录）

#299（`runs/clef-ane-layer-timing-probe-20261110/RESULT.md`）的逐层探针给出：

| 份额 | ANE 总神经元 | MLP 关键路径 | 请求级预报 |
|---|---|---|---|
| 68.5% | 8416（7168 int8 + 1248 FP16） | −28.4…−29.4% | **−12.7%** |
| 78.125% | 9600（8352 int8 + 1248 FP16） | −37.2…−43.1% | **−19.2%** |

#295 原本把悬崖定位在"神经元数 ~9440"，据此判 78% 在悬崖错侧；#299 重跑把机理
重定位为 **down-conv 分块宽度恰为 4096**（2.1–2.4× 慢，算的答案是对的，所以任何
census 或字节守卫都抓不到），于是 8352 → 3×2784 是安全形状。`b229209d` 的
`_down_chunks` 把这条规则变成会抛异常的硬约束。

本轮要回答的是：**这个探针口径的预报，在 engine-native 口径下是否复现。**

## 1. 32 层 census（`results/census32.json`）

一个进程，本 checkout 自己的 builder，逐层建 shipped 与 extended 两个 MLP 程序，
paced 0.2 s/程序，整个 build 窗口带 activation swapout 守卫。

```
placement 全 ANE          32/32
G1（先 isfinite，再 corr）  32/32 PASS   corr_min ∈ [0.999604, 0.999850]
  — 对照物是每个程序自己的 CPU_ONLY twin，输入是该层自己捕获的真实激活
warm_cpu_ratio            min 0.474  med 0.556  max 0.665
rel-RMSE vs FP64 oracle   min 0.00449  med 0.01286  max 0.01766（报告，不作判据）
timing voids retaken      0
verdict                   census_failures []  survey_abort_layers []  passed true
```

逐层 predict survey（ABBA×3、swapout 守卫、取中位）：

```
predict_ms shipped    med 15.171   Σ 506.9
predict_ms extended   med 20.541   Σ 654.0
ratio ext/ship        min 1.183  med 1.311  max 1.455     32/32 层 > 1
```

**这个 ratio 的口径必须说清楚，否则会被读反。** 它量的是 `m.predict(feeds)` —— Core ML
程序**单独**的耗时，只是 ANE 那一臂，不含 GPU 臂、也不含二者并发。ANE 份额从 5632
涨到 8352，ANE 臂变慢是设计上要付的代价，换的是 GPU 臂从 5408 神经元降到 2688。
`ABORT_RATIO = 1.5` 是**塌缩守卫**（4096 分块那种 2.1–2.4× 才触发），不是性能判据。
32 层全部落在 1.18–1.46 < 1.5，所以 `passed: true` 的含义是**没有塌缩**，不是"更慢"。
关键路径的方向只能由 §3 的 engine-native ABBA 回答。

## 2. 驻留（`results/residency-share{78,56}-{1..5}.json`）

每臂 5 个 fresh process，`engine.load`，paced 0.2 s/程序，load 窗口带 activation
守卫（阈值 1024 页），激活后记 free。

```
                 load_s(med)  activation(med)  load 期 swapout      ANE 权重   mlx_peak
share78 (9600)      74.8 s        4989 ms      +0 页（5/5 过守卫）   3.97 GiB   6.00 GiB
share56 (6880)      71.1 s        8263 ms      +10k…+40k 页（0/5）   2.98 GiB   6.99 GiB
```

**78.125% 自身的驻留是干净的**：5/5 的 load 窗口零 swapout，激活 `ok`，激活后 free
0.098–0.185 GiB。ANE 权重涨 1 GiB，但 MLX 侧峰值降 ~1 GiB —— 份额往 ANE 挪，GPU
那边少持一份权重。

**但两臂不可直接对比**：share56 的 5 个进程跑在 share78 的 5 个之后，承接了更差的
主机状态，它 0/5 的守卫失败是次序混杂，不是份额属性。本轮只把 share78 的**绝对**
结果当证据；"78% 驻留更好"这句话没有干净的次序对照，不写。

## 3. engine-native 计时 ABBA（`results/abba4/report.json`）

本轮把上一版的占位替换成完成的主机实测。测量由同一 PR 的 concurrent duplicate lane 在
`abba4/` 完成（同一 baseline/candidate、同一 8 例 timing suite、同一 fresh-child/ABBA 协议）；
本 ticket 独立校验了每臂的 commit/share 与 timed-window guard 后采用其 receipts。

4 臂 A/A（shipped，fresh process）geomean = **2239.8 / 2241.2 / 2230.7 / 2254.3 ms**，
本机噪声底 **1.056%**（最大相邻漂移）。5 个 interleaved block（AB BA AB BA AB）：

| block | order | A ms | B ms | gain |
|---:|---|---:|---:|---:|
| 0 | AB | 2256.7 | 2160.3 | **+4.27%** |
| 1 | BA | 2313.7 | 2240.8 | **+3.15%** |
| 2 | AB | 2265.1 | 2204.4 | **+2.68%** |
| 3 | BA | 2264.8 | 2177.1 | **+3.87%** |
| 4 | AB | 2296.8 | 2187.3 | **+4.77%** |

- 请求 geomean **2265.1 → 2187.3 ms（+3.87%）**；5/5 block 正（符号检验 one-sided p=0.031），
  中位高于本机 A/A 噪声底。
- 逐 case 中位：inventory-064 **−19.0%**、inventory-128 **−17.0%**、tools −1.5%、
  inventory-024 −0.2%；**短 case 回退**：incidents **+6.5%**、routing **+5.0%**、
  eligibility +2.9%、inventory-008 +1.7%。**target 的 3% per-case 门 FAIL**（worst +6.5%），
  所以 driver 的 `stable_gain_passed=False`，verdict = "direction positive, stability not established"。
- timed-window swapouts：A/B 全部 0（5×2 臂）。zero-page guard 在本机把 +100 页（1.6 MB）
  也作废过一次；被采用的臂均为 0。作废记录留在 driver log：aa-0 +64,412、block-0-A +11,696、
  block-1-B +100/+14,656、block-3-A +2,484/+1,780 页。
- 8 例 candidate-vs-shipped probability drift：max|Δp| = **0.01548**（≤ owner 的 0.035），
  max mean|Δp| = 0.00437。
- **峰值（逐 case 中位）**：A 6.56–7.02 GiB → B 4.96–5.45 GiB（**−1.6 GiB**）；份额移到 ANE
  后 MLX 侧少持一份 GPU 权重，per-case peak 与延迟同向。

### 3.1 计时守卫窗口的修正（必须记录）

第一版 `arm_child` 把 swapout 账记在 `after_load → end` 整段上、任何增长即 VOID。
本机一发 pilot 臂在该窗口量到 **+105,996 页**，14 个臂会全部 VOID。
`guard_probe.py`（`results/guard-probe-*.json`）把这些页逐段定位：

```
PREPASS eligibility-01-en   3014 ms  +19356   ← ~10 GiB 工作集首次触达
PREPASS inventory-128-en   10458 ms  +98832   ← 最长 case 的激活形状首次分配
PREPASS 其余 6 个 case                 +0
TIMED  全部 8 个 case                  +0
LOAD→PREPASS_END +118188   PREPASS_END→END +3848   TIMED_WINDOWS +0
```

全部增长都是**首次触达**，在 16 GiB 主机上每个 fresh process 必然重演一次，与
"计时期被污染"无关。因此每个臂改为先对每个 case 跑一遍 pre-pass，守卫收紧到
**计时窗口本身**（`common.py` 写的就是 "host swapouts flat across a measured run"）。
这比原实现**更严**，不是放宽；pre-pass 与整段增长仍留在每份 receipt 里供复核。

## 4. 语义复核：GPU-only 参照（`results/semantic-compare.json`）

**本轮未跑 542 请求 × 4 臂的完整语义复核**：ABBA 先给出了 8 例 e2e 的 candidate-vs-shipped
drift（max|Δp| = 0.0155，≤ 0.035），而 target 的 per-case 稳定性门已经 FAIL。完整 4 臂
（share78/gpuonly/share56/share78b）仍是 PR #301 的 landing 证据，未完成，不能当作已过。

已给出的 parity 只是 timing-suite 的 8 例、不是冻结 stock gate：Clef 的注册 gate 用
margin-aware at-risk（164/542）与 ACCEPTED_FLIPS，仍因 m4 data root 缺失而不可运行。
`42/42` 是 qwen-image 的 40 denoise step + latent + RGB 检查点口径，不套到 Clef 的单次前向；
本目标的对应物是 542 请求 / 2386 问题的语义复核（未跑）。

注册 gate 缺的是**冻结 stock 输出**（`campaigns/.../original/outputs.jsonl`）。
评测语料本身在仓内、且被 `protocol_contract.BINDINGS` 哈希绑定，所以语义复核不依赖
缺失数据：参照物改用**同 session、同 snapshot 下的 GPU-only 路径**（`CLEF_ANE=off`，
12288 个神经元全留在 GPU 自己的 4-bit kernel 上，没有任何神经元被重编码到 ANE）。

语料：注册 target 的全部 6 个评测套件，**542 请求 / 2386 问题**，6 个文件逐一对过
`BINDINGS` 的 sha256；题型 `noul` 726 / `choice` 742 / `score` 918。无挑选、无抽样。

四臂（fresh process，同一三锁串行）：

| 臂 | 配置 | 作用 |
|---|---|---|
| `share78` | `CLEF_ANE_INT8=8352` | 候选 |
| `gpuonly` | `CLEF_ANE=off` | 参照 |
| `share56` | 默认（无 override） | shipped，给出"shipped 自己离参照多远" |
| `share78b` | `CLEF_ANE_INT8=8352` | 确定性地板（与 `share78` 分列首尾，吃进主机漂移） |

判据：**无语义回归 = 候选离 GPU-only 参照的距离不劣于 shipped 离同一参照的距离**，
翻转数对照同 session 测出的确定性地板读。不是"候选与参照绝对一致"——任何 ANE
份额都做不到那个，shipped 也做不到。

`prediction.predict` 走 `model.logits` 单次前向给选项 token 打分，没有采样、没有
生成，所以这些分布**本来就是 teacher-forced 的**，argmax 一致率即 tf 一致率。

## 5. 阻塞（注册 gate / control 未跑）

`protocol_contract.PROTOCOLS["m4"]["DATA_ROOT"]` =
`/Users/haiyan-mini/Agent4Kernel/clef-m4-phase0-20261017/data` —— 本机不存在（两机确认）。
`original/identity.json` 与 `original/manifest.json` 内嵌冻结时的 wall-clock 时间戳，
`validate_bindings()` 逐文件哈希，所以该语料无法按字节重建。另外
`bench.paired` / `measure_current` / `explore_gate` / `gate` 都要过
`remaining_seconds()`，而硬编码的 2026-10-11 campaign 截止已过。

未跑且如实标注：`qualify`（margin-aware at-risk 164/542）、`gate.faithful`、
`controls`、`explore_gate`、`bench.paired` / `measure_current`。

§3 的计时沿用 `bench.paired` 的结构（每臂 fresh child、AB BA AB BA AB ×5、逐臂
commit 校验、每请求 `validate_probabilities`、swapout 守卫），但**无法**把输入绑到
冻结原始编码、也无法把输出绑到冻结 stock —— 每份 receipt 都写明了这一点。
§4 的语义复核是**同 session GPU-only 参照**，不是冻结 stock gate，也没有套用
campaign 的 accepted-flip 预算。

## 6. 结论与建议

**KEEP（按 owner 的 median + parity + swap 口径）**：median **+3.87%**，5/5 block 正，
A/A floor 1.056%，8 例 max|Δp|=0.0155≤0.035，timed-window swapouts 0。

**但不是 clean landing**：target 的 3% per-case 稳定性门 **FAIL**（incidents +6.5%、
routing +5.0%），收益集中在长 case（−17~−19%），短 case 的 ANE 固定开销把
equal-stratum geomean 压到 +3.87%。driver 的 `stable_gain_passed=False`。
**默认仍 5632**：注册 gate 仍缺 m4 data root / deadline 已过，且 per-case 门未过；
PR #301 保持 opt-in/draft，e2e 证据已补。完整 542 语义复核仍未跑。

**探针 vs 实机**：探针的 −19.2% 是 MLP 关键路径；实机长 case −17~−19% 与之一致，
但请求级 equal-stratum geomean 只有 +3.87%。不能把 −19.2% 当请求级预报——这与
MiniCPM5 的探针高估教训同型。

**下一 bounded 方向 = 68.5%（7168 int8 + 1248 fp16，ANE 8416）**：减少短 case 的 ANE
固定开销，预期保留长 case 收益、压短 case 回退；用同一 5-block ABBA + per-case 门复测。
若 68.5% 仍不能过 per-case 门，W1 列切扩展线按 owner 的 STOP 规则关闭。
