---
slug: clef-w1-extend-7168-20261111
title: 第 42 轮 Clef W1 68.5% ANE share（7168 int8 variant，draft 未完成）
verdict: DROPPED
summary: 7168+1248 的 ANE 程序 A/B 方案只走到 draft：注册 gate 缺 DATA_ROOT 跑不了，结果各节 TBD；同线 8352 版本已归档且 3% per-case 门 FAIL，PR #301 仍 draft。
date: 2026-11-17
issue: 463
originating_issue: 306
round: 42
base: 3e5bf676
archive_only: true
source_worktree: /Users/haiyan-mini/src/EngineTailor/pick-next-lever-c409823307af
---

# RESULT — Clef W1 68.5% 7168 variant（未完成归档）

## 这次实验是什么

#306 第 42 轮：把 Clef W1 的 ANE 程序从 shipped 5632+1248（6880/12288）推到
7168+1248（8416/12288 = 68.5%，GPU 3872），用更小的 ANE 固定开销压短 case 回退。候选 `2617107e`（含 `CLEF_ANE_INT8` 选择器，`b229209d`），
baseline `03f17029`；8 例注册 timing suite、ABBA×5、三 Metal 锁、swapout
守卫。第 41 轮（8352 版本）median +3.87%、5/5 block 正，但 3% per-case 门
FAIL（incidents +6.5%、routing +5.0%）。

## 实际结果

**没有完成结果。** 本树只有：

- `runs/clef-w1-extend-7168-20261111/META.md`（协议与状态说明），
- `devlocal/clef-w1-extend-7168-20261111/` 16 个文件：A/B driver、arm child、
  semantic/timeline 脚本、`RESULT.draft.md`、`selftest-abba4/` 的 3 个
  self-test 输出。

`RESULT.draft.md` 的 §3–§8 全是 TBD；`META.md` 明确记录
`protocol_contract.DATA_ROOT`（`clef-m4-phase0-20261017/data`）在本机不存在，
注册 gate/control **NOT RUN**；实际 68.5% ABBA 数据是 adopted from preceding
lane，本 ticket 只做了 ledger 复核，没有产出正式判定。

## 为什么没合、为什么删

- 没有完成的测量/判定，注册 gate 不可运行；PR #301 一直是 draft/opt-in。
- 同线的 8352 版本已归档（`runs/clef-w1-extend-8352-20261111/`）并已记录
  3% per-case 门 FAIL；7168 只是另一个切分点，不改变该结论。
- HEAD `03f17029` 是 `origin/main` 祖先；VAR 改动在候选分支，不在本树。

## 归档与删除

`evidence/devlocal/`：16 个未跟踪脚本/自测文件（164 KiB）；`evidence/
original-runs-META.md`：worktree 的 META 原文。共 172 KiB + `SHA256SUMS`。
