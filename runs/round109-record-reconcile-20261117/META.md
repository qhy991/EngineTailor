---
run: round109-record-reconcile-20261117
issue: 506
round: 109
kind: record repair / archive_only
device_runs: 0
lock_held: none
base: 9b7b6478
verdict: RECONCILE —— 106-C §4.4.1 的三处归档缺口补了两处（seams v2 WIN、KV 实质抽签），并补全被截断的台账行；campaigns 目录与原始收据不可恢复，如实登记。可测量的新方向在本机/现行判据下没有（理由见 §2），本轮不硬做设备轮。
date: 2026-11-17
---

# META — 第 109 轮：106-C 归档缺口与台账一致性

- 触发：issue [#506](https://github.com/qhy991/EngineTailor-internal/issues/506)。
- 起点 `9b7b6478`（#505 之后）。
- **零设备**：没有加载模型、没有取 Metal 锁、没有跑 gate/bench、没有改
  `enginetailor/`、`targets/`、oracle 或任何判据。
- 产物：两份重构归档、一条台账行的补齐、一个台账/归档一致性检查
  (`scripts/check_ledger_archive.py`)、一个门 (`tests/test_ledger_archive.py`)、
  一条 `docs/ARCHIVE.md` 约定。

## 判据（机械、可复核）

1. `EXPERIENCE.md` 的每条 `campaign-merge` 行，其 slug 必须有
   `runs/<slug>/RESULT.md`。
2. 行内带 `<metric> before->after` 且归档 front matter 带
   `metric_before`/`metric_after` 时，两侧数值必须相等（1e-6 容差）。
3. 归档 RESULT 不是该行所描述的抽签时，归档 `META.md` 可用
   `substantive_run` / `later-substantive-run` 指向真正的抽签；检查只跟随一次，
   目标缺失或无数值对即违规。
4. 归档早于“机器可读数值对”约定时，行报 **unverified** 而不是违规——
   不能把“无法比较”伪造成“通过”。

## 重建记录的红线

两份重构归档都写死 `reconstructed: true`、`primary_evidence: unavailable` 和
逐条来源表，并声明不得作为新的准入/合并证据。数字全部**抄自已跟踪文件**，
没有重测、没有补造历史 `campaign-merge` 行、没有改任何既有 RESULT。
