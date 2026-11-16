---
slug: op-atlas-20261107-scripts
title: op-atlas 未被合并的两份脚本（747+131 行；main 已用 atlas_probe.py 交付）
verdict: SUPERSEDED
summary: 本树有 878 行 measure_atlas.py/finalize_atlas.py 与 main 的 904 行 atlas_probe.py 仅约 34 行相同；main 的实现已产出 cells 与 RESULT，这份从未产出数据。
date: 2026-11-17
issue: 463
originating_issue: 211
round: 14
base: 3e5bf676
archive_only: true
source_worktree: /Users/haiyan-mini/src/EngineTailor/op-atlas-slice-4fa8447ce20e
---

# RESULT — op-atlas 未合并脚本（归档）

## 这次实验是什么

#211 operator capability/cost atlas 的一个 vertical-slice 实现：
`measure_atlas.py`（747 行）+ `finalize_atlas.py`（131 行）在一个进程里测
MLP/QKV/norm/RoPE/SDPA/handoff 的 ANE×GPU 单元 cell，写
`enginetailor.op-atlas.cell/1` JSON 并生成 manifest/index。README 与 `.gitignore`
也在本树。

## 实际结果与 main 的关系

- **没有任何 cells 或 RESULT 产出**：本树只有 4 个未跟踪文件，没有 `cells/`、
  `manifest.json` 或运行日志。
- **已被 main 的完整实现取代**：`origin/main` 的
  `experiments/op-atlas-20261107/`（commit `180ee224`，PR #215）包含
  `atlas_probe.py`（904 行）、完整 `cells/*.json`、`RESULT.md` 与 README。
  两份实现按非空行比较只共享 **~34 行**；本树多出 **598 行**独有代码，所以
  不能简单判“同文件旧版”，但本树没有数据、也没有被采纳的 commit。
- op-atlas 是 advisory/measurement-only，不改变运行时；两份实现都不构成
  admission。

## 为什么没合、为什么删

main 已交付了完整且带 cell 数据的替代实现；本树的脚本是另一条实现路线，
从未产出 cell，保留没有可复用结论。按要求，**598 行独有脚本全部进入归档**
（`evidence/experiment/scripts/`），删除树不丢代码。

## 归档与删除

`evidence/experiment/`：README.md、.gitignore、scripts/{measure_atlas.py,
finalize_atlas.py}（4 文件，56 KiB）+ `SHA256SUMS`。分支保留。
