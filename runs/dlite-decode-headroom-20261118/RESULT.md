---
slug: dlite-decode-headroom-20261118
title: dlite decode 余量的第一性原理拆解（零设备）
verdict: PLAN（零设备；派出只读探针 #524 与 #525）
device_runs: 0
gate: NOT_RUN（无候选）
cell: qwen35-dlite-m4
issue: '#523'
summary: ANE 在 B=1 decode 上被带宽、调用开销、依赖链三条实测约束各自否决；decode 未到顶，之前三处 STOP 是范围或 kernel 条件（target 精度、R>8、跨请求 batching），由 #524 形状网格与 #525 w8 筛查判定；lookup drafter 离线估算 1.47 token/轮，不及 DLite 的 3.46。
---

# dlite decode 余量的第一性原理拆解

Owner 2026-11-18 在 chat 中要求两件事：从第一性原理复核「ANE 能否加速 decode」，找出
Qwen3.5-4B+DLite 在 M4 上 decode 剩下的真实余量。本轮零设备，不改 `enginetailor/`。
唯一新数字是第 5 节的 lookup drafter 离线估算，它**先跑后落盘**，不是预注册结果。

Owner 决定（2026-11-18，chat）：本 PR 推送后即可执行 #524，不必等合并。

## 0. 结论

1. ANE 在 B=1 decode 上没有杠杆。带宽、调用开销、依赖链三条约束各自就足以否决，三条都有仓内实测（第 2 节）。
2. decode 没有到顶。之前的 STOP 里有三处是范围或 kernel 条件，不是物理约束（第 3 节）。
3. 这个混合模型上，多出来的算力更可能该花在并发上，而不是更宽的投机。这是预测，由 #524 的 D2/D3 判定（第 4 节）。
4. lookup drafter 在本 suite 上不成立，加权 1.47 token/轮，DLite 实测 3.46（第 5 节）。
5. 执行顺序：#524 先跑，#525 后跑。两者共用一条 GPU lane，#525 复用 #524 的计时方法（第 6 节）。

## 1. decode 的成本方程

每个 accepted token 的时间 = (每轮字节 ÷ 带宽 + 非字节部分) ÷ 每轮 token 数。

| 量 | 值 | 出处 |
|---|---:|---|
| 每轮 | 120.124 ms（draft 17.365 / verify 101.794 / select 0.965） | `runs/dlite-decode-p0-20261113` §3 |
| 每轮 token | 3.4638 | `runs/dlite-decode-accept-20261113` |
| 每 token | 34.68 ms | 上两行相除 |
| 每轮权重字节 | 9.748 GB，verify 占 86.3% | `runs/dlite-decode-p0-20261113` §5 |
| verify 逐行边际 m | 1.6391 ms/行（只测 R ∈ {4,6,8}） | `runs/dlite-decode-tree-pricing-20261113` |
| M=8 投影 GEMM / M=1 | 1.020，7.14 GB 上 92–97 GB/s | `runs/dlite-batch-verify` |
| M4 DRAM 纯读上限 | 97–98 GB/s | ANEWeave `receipts/R9-m4/summary.md` |
| GPU BF16 GEMM 峰 | 约 3.1 TFLOPS（8K prefill 2.87 TFLOPS = 92.5%） | `runs/dlite-prefill-p0-20261112` |

## 2. ANE 的三条约束

**带宽。** R9 在 M4 上让 GPU 与 ANE 同时读权重（M=1，256 MiB，五种比例，每比例 3 个新进程）。
GPU 单独 88–96 GB/s，同时读的总和 87–94 GB/s，没有一只臂超过单引擎读上限，两个引擎各掉到一半左右。
ANE 单独 62 GB/s。ANE 最多填 GPU 与上限之间 3–20% 的缝，把 GPU kernel 写好拿到的是同一份收益。
这个测法是可信的：每臂新进程，`MLComputePlan` 核过全部 op 在 ANE，活跃窗口重叠 0.999–1.000，
lead 注里如实标了基线敏感性。

**调用开销。** Jev/M4 #442 实测 ANE 每次 predict 的调用开销 2.40 ms（GPU 空闲）到 5.23 ms（GPU 忙）。
dlite 一层 decode 约 3 ms（101.8 ms ÷ 32 层）。按层切给 ANE，开销就和整层工作一样大。

**依赖链。** DLite 读 target 12 层的隐层，DSpark 读到第 39 层（共 40 层）。
下一轮起草要等这一轮 verify 几乎跑完，同一请求内的重叠窗口为零（`runs/minicpm5-251-ane-drafter-20261109`）。
把 drafter 整个串行换到 ANE 上也更慢，30.13 ms 对 GPU 26.60 ms（`runs/minicpm5-275-ane-drafter-probes-20261110`），与 R9 的 62 对 88 GB/s 一致。

三条合起来，ANE 只有在**跨请求**时才有独立的工作可做。那是把另一个请求的 prefill 卸到 ANE，属于第 6 节的 T5，不是 decode。

## 3. 审计：哪些 STOP 只在现有条件下成立

| 判定 | 物理上成立吗 | 缺口 | 由谁判 |
|---|---|---|---|
| B4 轮成本轴 PARK | 成立，字节解释 86–91% | target verify 的权重精度被写成 out of scope（`runs/dlite-decode-p0-20261113` §5.2）。它占每轮字节 86.3%，是最大的杠杆 | #525 |
| B6 树形 STOP | 只在 R ≤ 8 内成立 | R > 8 全是外推，而最优形状要 25 行；逐行成本落在哪个分段没有测 | #524 D1、D3 |
| B5 接受规则 PARK | 成立 | 它只说明接受规则已经最优，不限制换 drafter | 本文第 5 节 |
| batching | 没有测过 | target README:70 把并发划出范围 | #524 D2 |

还有一处两份收据对不上。`runs/dlite-batch-verify` 的投影 GEMM 在 7.14 GB 上跑 92–97 GB/s，折合 74–78 ms。
`runs/dlite-verify-split` 把投影记为 verify 的 56–59%，按 101.8 ms 折合 57–60 ms，低于字节下界 73 ms。
两者不可能同时对。#524 D4 用绝对毫秒重测，并与字节下界对账。

## 4. 免费行的预算（预测，不是测量）

GEMM 在行数低于 R* 时受带宽限制，多加的行接近免费。
R* ≈ b × F ÷ (2 × BW)，其中 b 是每个权重的字节数，F 是 GPU 算力，BW 是带宽。
代入 F = 3.1 TFLOPS、BW = 97.5 GB/s：BF16 的 R* ≈ 32 行，int8 约 16 行，int4 约 8 行。
`runs/dlite-batch-verify` 的 1.020 与此一致，M=8 的投影确实免费。

所以 m = 1.64 ms/行不在投影里，只能在 GDN 递推、全注意力或 lm_head 里。
GDN 递推按 token 顺序执行，行数加一，递推就多一步，这是延迟，不是带宽。
批量里的不同序列在 GDN 里并行，不互相等待。由此预测：在这个混合模型上，
把「免费行」花在并发上比花在更宽的投机上划算。#524 的 D2 与 D3 判定这个预测。

## 5. lookup drafter 离线估算（先跑后落盘）

lookup drafter 每轮的输入来自自己的输出，按理能绕开第 2 节的依赖链。它被 DSpark 合同禁用，之前没有人测过它在本 suite 上的接受数。

方法：对 26 例冻结 greedy 答案，每轮取上下文末尾 n 个 token（n = 4..1）最近一次出现之后的 K = 7 个 token 作提案，
取与冻结答案相同的最长前缀，再加 target 自己的下一个 token。成本用 `verify(rows) = 90.181 + 1.6391 × rows` ms。

```bash
python3 probe/dlite_lookup_estimate.py      # 测试：python3 -m unittest tests.test_dlite_lookup_estimate
```

输入：`workload.json` sha256 `3f44660ad926b4a8…`，`reference/originals.json` sha256 `1bc152b072ff5811…`。

| 读法 | lookup | DLite 实测 |
|---|---:|---:|
| 加权 token/轮 | 1.47 | 3.46 |
| 加权 ms/token | 69.9 | 34.7 |
| 26 例平均 token/轮 | 1.37 | — |

最好的是 `tool-en-read` 2.14、`code-en-test` 1.93，最差的是 `code-zh-fix` 1.00。
本 suite 的答案短，很少照抄上下文，DLite 的 drafter 已经好得多。
限制：这是单轮 suite。多轮改代码的 agent 循环可能重复得更多，那需要另一个 workload 才能判。

## 6. 任务拆解与顺序

| 任务 | 内容 | 设备 | 被谁阻塞 | 判定什么 |
|---|---|---|---|---|
| T1 #524 | verify 前向形状网格：rows × batch × ctx，加分段计时 | 只读，≤ 75 min | 本 PR 推送 | D1 树形能否重开；D2 并发空间；D3 逐行成本在哪；D4 两份收据谁对 |
| T2 #525 | target w8 筛查：teacher-forced 一致率、投机自洽、verify 字节账 | 只读，≤ 60 min | #524 | 要不要派 w8 候选任务 |
| T3（未开 issue） | w8 候选：引擎开关 + `gate_final` + 负控制 + bench ABBA + 语义评审 | 候选 | #525 DISPATCH | 准入 |
| T4（未开 issue） | 并发 serving 目标：B ≤ 4，总 token/s 加每请求延迟上限 | 新 target | #524 D2 = OPEN，且 owner 修订 README:70 的范围 | 新 cell |
| T5（未开 issue） | 跨请求 ANE prefill + GPU decode，只在 MiniCPM5-2B 上 | 新探针 | T4 存在 | prefill 卸载是否抵得过带宽争用 |

T5 只选 MiniCPM5-2B。Qwen3.5-4B 要给 ANE 再放一份约 8.4 GB 的 fp16 权重，加上 GPU 的 8.4 GB，超过 12 GB 进程上限。

不做的事：ANE drafter（#251、#275 已 STOP）、ANE decode 份额、lookup drafter、#524 未重开前的树形投机。

## 7. 写在探针之前的预测

| # | 预测 | 把握 |
|---|---|---|
| 1 | #524 D1：R ∈ [8,32] 的逐行边际仍在 1.4–2.0 ms/行，B6 PARK 被确认 | 中 |
| 2 | #524 D2：verify 层面 B=2 吞吐 ×1.8，B=4 ×3.0，D2 = OPEN | 低到中 |
| 3 | #524 D3：GDN 分段承担一半以上的逐行边际；批量的逐行等价边际不到行数边际的一半 | 中 |
| 4 | #524 D4：投影分段的绝对时间贴近 73 ms 字节下界，`dlite-batch-verify` 对，`dlite-verify-split` 的占比读法错 | 中 |
| 5 | #525：总体一致率过线，zh 贴线（余量只有 0.89 pp）；verify(8) 比值约 0.66 | 低 |
