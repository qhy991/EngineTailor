---
slug: bounded-direction-pick-0bbcf6da60e4
title: round-35 双派发兄弟树 — 1024² 半已有归档，1328² 数据为逐字节副本
verdict: DROPPED
summary: 该 worktree 是 #282 的第二次派发；其 1024² 结果已在 main 归档，1328² 的 5 个文件与兄弟树逐字节相同，无独有数据。
date: 2026-11-17
issue: 463
originating_issue: 282
round: 35
base: 3e5bf676
archive_only: true
source_worktree: /Users/haiyan-mini/src/EngineTailor/bounded-direction-pick-0bbcf6da60e4
---

# RESULT — round-35 重复派发的兄弟树

## 这次实验是什么

#282 第 35 轮被同时派发两次：本 worktree（`agent/bounded-direction-pick-0bbcf6da60e4`）
与 `bounded-direction-35-646d69990b74`。两条线各自登记，都从 round-32 未覆盖清单
第 1 条（分辨率轴）出发；1024² 半后来在本 worktree 完成，1328² 半在兄弟树。

## 实际结果

- **1024² 半已完整归档在 main**：`runs/qwen-image21-round35-kv-1024-20261110/{RESULT.md,META.md}`
  （verdict = 值门未达 STOP：F1 parity 位级 PASS、F2 peak −0.54 GiB PASS、
  long 命中配对 −0.68% < 1% 门；证据在 `devlocal/...` 与历史 receipt 中）。
- **1328² 数据是副本**：本树的
  `experiments/qwen-image21-round35-1328-20261110/{PLAN.md,RESULT.md,analyze_round35.py,run_round35.py,timeline_round35.py}`
  与 `runs/.../META.md` 和兄弟树逐字节相同（5 个 experiment 文件与 META 的 sha256
  见 `evidence/duplicate-of-round35-1328/SHA256SUMS`；两份 META 同哈希）。
- 本树没有产出 unique cells、日志或 receipt；`/tmp/r35` 与 `/tmp/r35-1024` 的原始
  receipt 不在仓内，兄弟线交接 note 已说明。

## 为什么没合、为什么删

本树是双派发的副现场，工作已由两条兄弟线各自归档；保留它只会重复数据。
没有任何被 main 取代的源码改动（HEAD `fe8627fe` 是 `origin/main` 祖先）。

## 归档与删除

- `evidence/duplicate-of-round35-1328/`：5 个副本文件（保持可核对）。
- `evidence/duplicate-of-round35-1328/SHA256SUMS`：逐文件哈希。
- 已归档的 1024² 结果不在此重复；见上列 main 路径。
- 删除 worktree 不影响任何已归档内容；分支保留。
