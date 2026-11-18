---
slug: dlite-verify-shape-grid-20261118
title: dlite verify 前向形状网格（预注册）
kind: 只读设备探针，不改 `enginetailor/`，不加载 Core ML，不产生候选
device_runs: 0
gate: NOT_RUN（无候选，本轮不声称任何验收）
cell: qwen35-dlite-m4
issue: '#524'
related: '#523（拆解与预测），#525（复用本轮计时方法）'
---

# META：dlite verify 前向形状网格

**本文件在任何设备运行之前提交并推送，`device_runs: 0`。测后一字不改。** 测量写进同目录 `RESULT.md`。
拆解与动机见 `runs/dlite-decode-headroom-20261118/RESULT.md`。

## 0. 问题

Qwen3.5-4B target 的 verify 前向，成本怎样随行数 R（单序列）和批量 B（独立序列）增长？边际成本落在哪个分段？
本轮回答四件事：

- **D1**：树形投机能否在 R ≤ 32 内重开（`runs/dlite-decode-tree-pricing-20261113` 的 reopen 条款）。
- **D2**：GPU 上的跨请求 batching 有没有空间。
- **D3**：逐行成本来自投影 GEMM、GDN 递推、全注意力还是 lm_head。
- **D4**：`runs/dlite-batch-verify` 与 `runs/dlite-verify-split` 的投影时间谁对。

本轮**不是**：不是候选，不改默认，不主张任何 e2e 收益，不重判 K（`#334` ① 已 TESTED_STOP）。
范围：target README:70 把 batching 与并发划出候选引擎的范围。本轮是只读测量，不是候选引擎，
与 `runs/dlite-ane-share-p1-20261113` §9 的推理相同。

## 1. 网格（写死）

| 组 | B | R | ctx |
|---|---|---|---|
| 行数扫描 | 1 | 1, 2, 4, 8, 12, 16, 24, 32 | 512, 4096 |
| 批量扫描 | 2, 4 | 1, 4, 8 | 512, 4096 |
| 分段计时 | (1,1), (1,8), (1,32), (4,8) | 同左 | 512, 4096 |

**输入。** 用 `workload.json` 中 prompt 至少 ctx + 32 个 token 的 case。B 条序列取 B 个不同的 case，按 case id 字母序取前 B 个。
每条序列先 prefill 前 ctx 个 token，再 verify 紧接着的 R 个真实 prompt token。
token 内容不影响计时，用真实 token 是为了让 D2 的正确性守卫有意义。

**前向。** B = 1 直接调用生产路径 `Target.forward(toks, cache, capture=True)`，与投机环的 verify 相同，带 12 个隐层 tap。
B > 1 由探针自己写一个批量版前向，逐行照抄 `Target.forward`，只把 `toks[None]` 换成 `[B, R]`。
cache 用生产的 `_snapshot` / `_restore` 在每次重复之间复原，复原不计时。

**计时。** 每个点先热身 5 次，再计时 30 次，报中位数与 IQR。每次重复前后各 `mx.synchronize()`，`mx.eval` 的对象是 argmax 加 tap，与生产相同。

**分段计时。** 在同形状、同 dtype、同一份真实权重上单独计时四类操作，求和后与整前向对账：

1. 32 层内全部 `nn.Linear`，输入 `[B, R, in]`；
2. 24 个 GDN 层的 `gated_delta_kernel`，T = R，batch = B，dtype 与生产相同；
3. 8 个全注意力层的 SDPA，形状 (B, R, ctx)；
4. lm_head `embed_tokens.as_linear`，输入 `[B·R, 2560]`。

**进程。** 每个 ctx 两个新进程，一个按网格正序跑，一个按逆序跑，共 4 个进程。每个点的值是两个进程中位数的均值，两者之差另报。

## 2. 正确性守卫（不过则对应数据作废）

- **G1**：B = 1 时，探针的批量前向与 `Target.forward` 在每个 ctx 的 (1,8) 点上 logits 逐位相等。不等则批量版全部作废。
- **G2**：B > 1 时，每条序列的 B·R 个位置上 top-1 与该序列单独 B = 1 前向的一致率 ≥ 0.99，并报 max|Δlogit|。不过则该 ctx 的批量点作废。
- **G3**：`_restore` 之后的下一次前向与第一次 logits 逐位相等。不等则该进程作废。

## 3. 作废规则与卫生

- 最外层一条 `orchestrate/lock_run.py` 持两把 Metal 锁（`~/.cache/enginetailor/metal-measure.lock`、`/tmp/enginetailor-metal.lock`），`--acquire-timeout 600`。不在 `lock_run` 里再套 `lock_run`。
- 开测前预检：swap used < 3 GB，磁盘 ≥ 15 GB，thermal 0，1 分钟 load < 4。记录 uptime、`vm.swapusage`、load1。用 `enginetailor/models/qwen35_dlite/window.py` 的预检、心跳与超时。
- 每个进程开头和结尾各测一次锚点 (B=1, R=8)。两次相差超过 3% 则整个进程作废。
- 每个点记录 swapout 增量。非零则该点作废。
- 峰值 RSS ≤ 12 GB，超过即停。
- 一个作废的进程允许重跑一次，原因写进 RESULT。不为了好看的数字重跑。

## 4. 判定（写死）

记 v(B, R) 为 ctx = 4096 下的 verify 中位毫秒。ctx = 512 同样报告，判定只用 4096。

**D1 树形重开。** 对 R ∈ {8, 12, 16, 24, 32} 的 v(1, R) 做最小二乘，斜率为 m_hi，95% CI 用按重复重采样的 bootstrap（2000 次）。
`runs/dlite-decode-tree-pricing-20261113` 的盈亏平衡线是 1.3869 ms/行（draft 免费的最有利读法）。

- CI 上界 < 1.3869：**REOPEN**，B6 的 reopen 条款成立（仍需另测 k > 1 覆盖率才能主张收益）。
- CI 下界 > 1.3869：**PARK 确认**，R ≤ 32 内无树形空间。
- 其余：**INCONCLUSIVE**。

**D2 并发空间。** 吞吐比 T(B) = B × v(1, 8) ÷ v(B, 8)。

- T(2) ≥ 1.6 且 T(4) ≥ 2.5：**OPEN**。
- T(2) < 1.3：**CLOSED**。
- 其余：**MARGINAL**。

另报一个轮级投影，用 draft 17.365 ms、select 0.965 ms：最差读法 draft 与 select 随 B 线性增长，最好读法不随 B 增长。
轮级投影只是参考，不参与判定，因为批量 draft 没有测。

**D3 逐行成本的来源。** 每个分段在 (1,1)、(1,8)、(1,32) 之间的斜率，与整前向斜率相比。

- 某分段斜率 ≥ 整前向斜率的 50%：记为「该分段承担逐行成本」。
- 批量逐行等价边际 (v(2, 8) − v(1, 8)) ÷ 8 < 0.5 × m_hi：记为「批量比加行便宜」。

**D4 对账。** 四个分段之和与整前向之差在 ±10% 以内，分段才可以作为归因。
投影分段与字节下界 7.14 GB ÷ 97.5 GB/s = 73.2 ms 比较：低于 0.95 × 73.2 ms 说明计时有缺陷，此时不出归因结论，先查清楚。
RESULT 写明 `runs/dlite-batch-verify` 与 `runs/dlite-verify-split` 的投影时间哪个与本轮一致。

## 5. 预测（写在测量之前）

| # | 预测 | 把握 |
|---|---|---|
| 1 | v(1, 1) ≈ 90 ms，在字节下界 86 ms（8.41 GB ÷ 97.5 GB/s）之上 | 中 |
| 2 | 投影分段从 R = 1 到 R = 16 涨幅 ≤ 10%，到 R = 32 才开始上升 | 中 |
| 3 | D1：m_hi 在 1.4–2.0 ms/行，PARK 确认 | 中 |
| 4 | D2：T(2) ≈ 1.8，T(4) ≈ 3.0，OPEN | 低到中 |
| 5 | D3：GDN 分段承担逐行成本；批量比加行便宜 | 中 |
| 6 | D4：投影分段贴近 73 ms，`dlite-batch-verify` 对 | 中 |

## 6. 预算与产出

- 设备总墙钟 ≤ 75 min，单进程硬超时 20 min。
- 探针 `probe/dlite_verify_shape_grid.py`，CPU 单元测试 `tests/test_dlite_verify_shape_grid.py`。测试覆盖网格展开、点值合成、D1–D4 判定函数，以及 G1–G3 的比较逻辑。
- 原始 receipt 写到 mini 的 `~/Agent4Kernel/EngineTailor-research-archive/dlite-verify-shape-grid-20261118/`，RESULT 引用每个文件的 sha256。
- RESULT 用 D1–D4 逐条判定，作废的点和进程单独列表，第 5 节每条预测逐条对账，对错都记。
