---
slug: qwen-image21-round35-1328-20261110
title: 第 35 轮 text-K/V 缓存的 1328² 覆盖（未跑完；双派发）
verdict: DROPPED
summary: 1328² 跨分辨率命中与 text 段节省已实测（W/A1/B1/B2），A2 未跑，无双对 ABBA；#282 关闭后按未完成实验归档，1024² 半已有独立 STOP 归档。
date: 2026-11-17
issue: 463
originating_issue: 282
round: 35
base: 3e5bf676
archive_only: true
source_worktree: /Users/haiyan-mini/src/EngineTailor/bounded-direction-35-646d69990b74
---

# RESULT — 第 35 轮 1328² half（未完成归档）

## 这次实验是什么

#282 第 35 轮自选方向：给 round-30/31/32 已合入的跨请求 DiT text-K/V 磁盘缓存
补上 **1328²** 分辨率覆盖，并证明 cache key 分辨率无关（512² 播种、1328² 命中）。
测量-only，引擎零改动；预登记 ABBA 四臂 W → A1 → B1 → B2 → A2，1328² 单请求
long-zh seed 44。该轮被**双派发**到本线（1328²）与兄弟线（1024²）。

## 已经测到什么

`experiments/qwen-image21-round35-1328-20261110/RESULT.md`（原文已归档）记录了
W/A1/B1/B2 四臂；A2 未跑。关键读数：

| 臂 | KV | text_encode | text_cache | denoise | generate s | peak GiB | drift |
|---|---|---|---|---|---|---|---|
| W @512² | miss | 15.718 | 12.378 | 99.281 | 135.095 | 6.239 | 0.990 |
| A1 @1328² | 跨分辨率 HIT | 0.616（KV load 0.605） | 0.000（calls=0） | 1176.558 | 1239.660 | 6.645 | 0.992 |
| B1 @1328² | off（legacy） | 0.043（encode 缓存跨分辨率 HIT） | 9.660 | 1170.632 | 1242.567 | 6.645 | 0.993 |
| B2 @1328² | off（反序复跑） | 0.065 | 9.652 | 1169.153 | 1241.618 | 6.645 | 0.997 |

pair 1（B1−A1）= **+2.907 s**（A 更快）：文本段 A 省 ~9.09 s，但去噪段
B1 反快 5.93 s（窗口噪声 ~0.5%）把它部分吸收。1328² 档的命中收益约
0.2–0.7% e2e，与去噪噪声同量级，原计划靠第二对 A2/B2 平均；A2 从未跑出。

## 为什么没合、为什么删

- **未完成**：A2 缺失，F2/F3/parity/verdict 各节从没填；runner 在 2026-11-10
  结束后没有恢复。A1 的 `kv_hit=1` 与 text 段读数已经证明跨分辨率命中机制成立，
  但按预登记判据不足以给出 KEEP/STOP。
- **方向已被覆盖**：1024² 半在兄弟线跑完并已归档（`runs/qwen-image21-round35-kv-1024-20261110/`，
  verdict = 值门未达 STOP：long 命中配对 −0.68%，低于 1% 门）；1328² 半的剩余
  价值只是补齐分辨率轴，不影响已合入的 round-30 默认行为。
- **#282 已关闭**（#463 起因写明 HOLD 已解除），没有继续该现场的任务。

## 归档与删除

- `evidence/experiment/`：实验原文（PLAN、RESULT、analyze/run/timeline 三脚本，
  8 文件）。
- `evidence/original-runs/`：worktree 里未完成的 runs 骨架 RESULT/META 原文。
- `evidence/ROUND35-IN-PROGRESS.md`：交接 note（runner 状态、/tmp/r35-1328 路径）。
- 删除 worktree 不丢数据：以上内容 + `SHA256SUMS` 均在本地归档。分支保留。
