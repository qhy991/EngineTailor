---
run: round106c-m1pro-stop-audit-20261117
issue: 499
round: 106-C
kind: 判据审计（零设备；只读 EXPERIENCE.md、runs/、targets/、tasks/、bench 代码；无新测量、无模型加载、无锁、无生产代码改动）
device_runs: 0
device_time: 0 s（本轮没有任何设备命令）
lock_held: 未取（零设备）
base: 10f4bd01
verdict: AUDIT —— 21 条 STOP 中 6 条在"变快"的情况下被判掉；其中 4 条是判据/量测误伤（MLX floor 1 条、1K TTFT 慢模式 3 条，均已由 owner/协议修复），1 条是真实的 16K prefill 代价，1 条没有有效块；M1 Pro 只有部分 A/A 记录、没有完成的注册校准；未发现"M4 判据套到 M1 Pro"的证据
date: 2026-11-17
---

# META — 第 106-C 轮：M1 Pro 的 21 次 STOP 判据审计

## Scope

issue #499 要求（全部零设备）：

- **Part A**：把 M1 Pro 的 21 次 STOP 按"变快 / 变慢 / 相同"分类，逐条给 before → after，
  并对"变快但 STOP"给出确切理由。
- **Part B**：`qwen3-06b-m1pro-bf16-ctx` 与 `qwen3-06b-m4-*` 的注册判据是同一份还是各自
  的；若是同一份，M4 上校准的 A/A 地板搬到 M1 Pro 是否还成立；M1 Pro 有没有自己的 A/A
  校准记录。
- **Part C**：给出"N 条变快、M 条因判据未过而非无收益"的清单与每条缺什么，或说明判据
  没问题、确实无收益，并给出下一步。

纪律：零设备优先；**不改判据、不放宽**；不把 M4 结论直接套到 M1 Pro；归档不全就明说。

## 本轮做了什么

- 读 `EXPERIENCE.md` 的 M1 Pro 账本行（`m1pro` / `m1p-`），按 task slug 去重得到
  **23 条 [STOP] 行 / 21 个唯一 STOP 任务**、3 条 [ENABLE] 行 / 2 个唯一任务、1 条 [WIN]，
  另有 1 条 M1 Pro [FAIL] 不在 21 条内。
- 逐条读 `runs/<slug>/RESULT.md` 的 front matter 和正文，提取 before → after、gate、
  A/A twin、判据字段。
- 读注册判据的来源：`targets/qwen3-06b-m1pro-bf16-ctx/{OBJECTIVE,optimization-v2,experiment}.json`、
  `targets/qwen3-06b-m4-bf16-ctx/*`、`targets/qwen3-06b-m4-bf16/*`、
  `tasks/qwen3-{m1pro,m4}-ctx.md`、`enginetailor/models/mlx/bench_context.py`、
  `skills/enginetailor-measurement-design/scripts/rank_stats.py`。
- 对比 M4 的 A/A 记录（`runs/m4ctx-*`）与 M1 Pro 的 A/A 记录
  （`runs/m1pro-starting-source-*`、`runs/m1p-minicpm-calibration`）。
- 用 `experiments/round106c-m1pro-stop-audit-20261117/stop_census.py`（纯 stdlib、只读）
  复现分类计数，并检查账本行与归档 RESULT 的一致性。

## 边界（必须与结论一起读）

- 本审计只审**已归档的证据**。M1 Pro 两个 context campaign 的 `campaigns/` 目录
  （`qwen3-m1pro-ctx-20261024`、`qwen3-m1pro-ctx-20261025`）和 MiniCPM5 M1 Pro 的
  `campaigns/minicpm5-m1pro-ctx-20261028b` 都不在 main；v2 seams 的 [WIN] 归档也缺失。
  因此有些"为什么"只能追到 owner 修订、集成 commit 和跨文档引用，不能追到 campaign 的
  manager 记录（见 RESULT §5）。
- 本审计**没有**重跑任何候选、没有取 Metal 锁、没有动判据、bench、gate、oracle 或源
  代码。所有数字都来自已归档的 RESULT / EXPERIENCE / 注册文档。
- "变快 / 变慢 / 相同"按各 run 自己记录的 primary metric 判断；只读 run 的 before →
  after 不是候选对 base 的比较，单独标注（RESULT §2.3）。

## 输入（全部是仓内已合并证据）

| 用途 | 路径 |
|---|---|
| M1 Pro 账本行 | `EXPERIENCE.md:594-606, 670-750` |
| 21 个 STOP 归档 | `runs/m1pro-*/RESULT.md`、`runs/qwen3-m1pro-ctx/RESULT.md`、`runs/m1p-minicpm-*/RESULT.md` |
| M1 Pro 注册判据 | `targets/qwen3-06b-m1pro-bf16-ctx/OBJECTIVE.md`、`tasks/qwen3-m1pro-ctx.md` |
| M4 context 判据 | `targets/qwen3-06b-m4-bf16-ctx/OBJECTIVE.md`、`tasks/qwen3-m4-ctx.md` |
| 老 M4 判据（512→128，不同 lane） | `targets/qwen3-06b-m4-bf16/OBJECTIVE.md` |
| bench / 准入实现 | `enginetailor/models/mlx/bench_context.py`、`skills/enginetailor-measurement-design/scripts/rank_stats.py` |
| M4 A/A 记录 | `runs/m4ctx-final-tip/RESULT.md`、`runs/m4ctx-parity-seams-r2/RESULT.md` |
| M1 Pro A/A 记录 | `runs/m1pro-starting-source-measure/RESULT.md`、`runs/m1pro-starting-source-r8a6df469/RESULT.md`、`runs/m1pro-hostsync-carry/RESULT.md`、`runs/m1p-minicpm-calibration/RESULT.md` |
| 计数脚本 | `experiments/round106c-m1pro-stop-audit-20261117/stop_census.py` |

## 复现

```bash
python3 experiments/round106c-m1pro-stop-audit-20261117/stop_census.py
```

不 import MLX，不访问网络，不写任何文件；只读 `EXPERIENCE.md` 与 `runs/*/RESULT.md`。
