---
slug: qwen-image21-round23-text-kv-cache-20261108
title: 第 23 轮 B+ DiT text-K/V 跨请求缓存（脚本齐、从未测量；由第 30 轮取代）
verdict: DROPPED
summary: round-23 B+ 的 runner/分析脚本齐全但 RESULT 只有骨架，从未跑设备；该方向第 30 轮已实测 KEEP 并归档。
date: 2026-11-17
issue: 463
originating_issue: 239
round: 23
base: 3e5bf676
archive_only: true
source_worktree: /Users/haiyan-mini/src/EngineTailor/next-bounded-direction-607cd33bae3b
---

# RESULT — round-23 B+ text-K/V cache（未测量归档）

## 这次实验是什么

#239 第 23 轮在 round-22 text-encode 输出缓存（B，已 KEEP）之后选 B+：
把 `dit::text_cache` 的 32 个 block 后 RoPE text K/V 也落盘，命中时连
`text_encode` 与 `text_cache` 两段一起跳过。设计要点（键 = 截断 ids + 编码器
pin + DiT shard pin + FORMAT_VERSION，值 = 单文件 SafeTensors，[1,32,T,128]
BF16，原子写 + LRU）写在 `evidence/experiment-607/run_round23.py` 和未完成的
runs RESULT 骨架里。

## 实际结果

**没有测量结果。** worktree 里 `runs/qwen-image21-round23-text-kv-cache-20261108/RESULT.md`
只有标题、机制选型、实现说明和 `<!-- ANALYZE -->` / `<!-- VERDICT -->` 占位；
`experiments/` 只有 runner、分析、渲染、GPU table 导出和 PR body 草稿，没有
receipt、log 或 PPM。HEAD `1f4a747d` 是 round-22 的 main 提交，没有本轮的
引擎/脚本提交。

## 为什么没合、为什么删

该方向后来在**第 30 轮**以完整实现与测量收口：
`EXPERIENCE.md` 第 30 轮行、`runs/qwen-image21-round30-text-kv-cache-20261110/`、
`experiments/qwen-image21-round30-text-kv-cache-20261110/`（B+ 实测 KEEP）。
本轮的脚本是同一方向的早期实现草案，没有任何被采纳的 commit；保留它只增加
未完成现场。删除不丢结论。

## 归档与删除

- `evidence/experiment-607/`：6 个未跟踪脚本/草稿（analyze、run、render、
  timeline、export_gpu_table、pr_body_draft），52 KiB。
- `evidence/original-runs-RESULT-skeleton.md`：未填写的 RESULT 骨架原文。
- 该 worktree 另有一个互补实现（`next-bounded-direction-d09fd07a41b2`），
  已单独归档；二者都不是副本。
