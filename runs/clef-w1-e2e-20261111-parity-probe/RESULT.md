---
slug: clef-w1-e2e-20261111-parity-probe
title: Clef W1 e2e parity 探针（只启动一次就放弃；main 已有完整 e2e 文件）
verdict: DROPPED
summary: 3 个 parity 脚本 + 1 行 run_probe.log；第一臂 01:39:12 启动后再无输出。main 的 experiments/clef-w1-e2e-20261111 已含 semantic/timeline 完成件。
date: 2026-11-17
issue: 463
originating_issue: 306
round: 42
base: 3e5bf676
archive_only: true
source_worktree: /Users/haiyan-mini/src/EngineTailor/post-w1-direction-15763b1a2275
---

# RESULT — Clef W1 e2e parity probe（中途放弃）

## 这次实验是什么

在 Clef W1 68.5% 扩展（#306 round 42）之后，试做一个端到端 parity 探针：
`parity_driver.py` + `parity_child.py` + `run_probe.sh`，逐臂跑 T=512 的
extension 对照，检查候选与 baseline 的 probability 漂移。

## 实际结果

`run_probe.log` 只有一行：

```
=== RUN arm=ext T=512 01:39:12 ===
```

之后再无输出，也没有 receipt、summary 或图像。探针在第一个臂启动时被放弃；
没有可用的 parity 结果。

## 为什么没合、为什么删

- 没有结果，脚本只是半成品 driver。
- 同一实验目录在 `main` 上已有完整交付：`experiments/clef-w1-e2e-20261111/`
  的 `semantic_verdict.py`、`summarize_abba.py`、`timeline_probe.py`、
  `timeline_render.py`、`timeline.png`（来自 #299/#301 线）。
- HEAD `03f17029` 是 `origin/main` 祖先，无源码改动。

## 归档与删除

`evidence/experiment/`：4 个文件（3 脚本 + 1 行 log，20 KiB）+ `SHA256SUMS`。
删除树不丢任何完成结果。
