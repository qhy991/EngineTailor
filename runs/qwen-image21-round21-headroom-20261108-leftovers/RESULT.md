---
slug: qwen-image21-round21-headroom-20261108-leftovers
title: 第 21 轮 headroom 命中率分析的未提交数据与 runner 变体
verdict: SUPERSEDED
summary: 该轮 RESULT/META 已在 main；worktree 独有 hit_rate.json、hitrate_analysis.py 与一份 223 行 diff 的本地 runner。数字已被 canonical RESULT §3 引用。
date: 2026-11-17
issue: 463
originating_issue: 228
round: 21
base: 3e5bf676
archive_only: true
source_worktree: /Users/haiyan-mini/src/EngineTailor/profile-encode-reuse-35b9ecf2fc62
---

# RESULT — round-21 headroom 的未提交分析文件

## 这次实验是什么

#228 第 21 轮：对当前 tip 做分段画像并评估文本编码跨请求复用（B/B+/A/C 候选、
真实提示词命中率 suite）。该轮结论已在 `main`：

- `runs/qwen-image21-round21-headroom-20261108/{RESULT.md,META.md}`
- `experiments/qwen-image21-round21-headroom-20261108/`（runner、分析、prompts 等）

## worktree 里独有什么

本树 HEAD `25cc37ac` 是 `origin/main` 祖先（PR #224 的 squash 提交），没有
未合并 commit；独有的是三个未跟踪文件：

| 文件 | 大小 | 状态 |
|---|---:|---|
| `experiments/qwen-image21-round21-headroom-20261108/hit_rate.json` | 4.8 KiB | 真实提示词命中率 suite 的结构化结果；canonical RESULT §3 引用了它的数字，但文件本身从未入库 |
| `.../hitrate_analysis.py` | 6.3 KiB | 生成上述 json 的分析脚本（tokenizer 交叉验证） |
| `.../run_round21.py` | 9.2 KiB | 本地 runner 变体，与 main 版有 223 行 diff（main 版 9.3 KiB） |

## 为什么没合、为什么删

- 实验已完成且结论已归档；这些是支撑数据/本地 runner 草稿，canonical 归档只
  track RESULT/META，所以它们按策略留在本地。
- 已确认没有独有的实验结论依赖这些文件之外的内容；runner 变体没有被采纳。

## 归档与删除

`evidence/`：上述 3 个文件 + `run_round21-vs-main.diff`（223 行）+ `SHA256SUMS`
（4 文件，44 KiB）。删除 worktree 后仍可复算命中率表。
