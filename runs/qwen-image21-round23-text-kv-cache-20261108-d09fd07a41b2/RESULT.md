---
slug: qwen-image21-round23-text-kv-cache-20261108-d09fd07a41b2
title: 第 23 轮 B+ 的第二份实现（run_round23 互补；从未测量）
verdict: DROPPED
summary: 与 607 树同属 round-23 B+ 的另一次派发；4 个脚本与另一份不重复（run/analyze/render/capture 各不同），但没有 receipt，方向由第 30 轮取代。
date: 2026-11-17
issue: 463
originating_issue: 239
round: 23
base: 3e5bf676
archive_only: true
source_worktree: /Users/haiyan-mini/src/EngineTailor/next-bounded-direction-d09fd07a41b2
---

# RESULT — round-23 B+ 第二实现（未测量归档）

## 这次实验是什么

#239 round-23 B+（DiT text-K/V 跨请求缓存）的第二次派发现场。与
`next-bounded-direction-607cd33bae3b` 不是副本：本树的 4 个文件是另一套实现：

- `run_round23.py`（13,028 B；607 树为 12,431 B，内容不同）
- `analyze_round23.py`（6,545 B；607 树为 3,555 B）
- `capture_hw.py`（5,389 B，607 树没有）
- `render_gpu_timeline.py`（7,072 B；607 树是 `render_round23.py`）

## 实际结果

**没有测量结果。** 本树没有 `runs/` 目录、没有 receipt/log/image，也没有提交。
只有 runner/分析/渲染脚本。和 607 树一样，方向后来由第 30 轮完整实现并实测
KEEP（`runs/qwen-image21-round30-text-kv-cache-20261110/`），本树的脚本没有被采纳。

## 为什么没合、为什么删

- 未产生任何数据或结论；两套实现都停留在 runner 草稿阶段。
- 被第 30 轮取代：键/值格式、原子写、LRU、命中跳过 encode+text_cache 的机制
  在第 30 轮实现中定型并归档。
- HEAD `1f4a747d` 是 `origin/main` 祖先，无源码改动。

## 归档与删除

`evidence/experiment-d09/`：4 个脚本（40 KiB）+ `SHA256SUMS`。删除 worktree
后两套 round-23 草案都仍可在本地归档中比对。
