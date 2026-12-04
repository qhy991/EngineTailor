---
run: clef-gate-blockers-20261114
issue: 389
round: 67
device_runs: 0
lock_held: none
verdict: 待 RESULT.md
date: 2026-11-14
---

# #389 第 67 轮：gate 的多重阻拦普查 —— 判据先落盘

> 这份普查是给 owner 做「78.125% 能否从 opt-in 转正式验收」决定的输入，
> **不代替决定**。本 run 不写 KEEP/STOP，不对 78.125% 本身表态。

## 1. 要回答什么

#300 只记了 `protocol_contract.DATA_ROOT`(m4) 缺失这一条。owner 要的是
**完整的**阻拦清单：五个注册子 gate 各自的前置、在这台 mini 上在不在、
缺失时挡住谁；两条路径（重建 / 修订验收）各要改什么、能跑起哪几个 gate。

## 2. 判据（落盘后不改）

**C1 —— 现场检测，不是会过期的清单。** 守卫必须从真实模块常量
（`DATA_ROOT` / `BINDINGS` / `CAMPAIGN_PATH` / `EXECUTION_CAMPAIGN_PATH` /
`DEADLINE` / 当前环境）解析路径和环境，并对每项做实际的 `exists` / `sha256` /
`environ` / deadline 求值；不得在源码里写死数据根或「DATA_ROOT 缺失」结论。
验收：`--hash-snapshot` 可加，但默认输出已带每项实际证据。

**C2 —— 五个子 gate 分开列。** `qualify` / `gate.faithful` / `controls` /
`explore_gate` / `bench.paired` 各自列出输入与缺失；`qualify --images` 的
vision 语料单独列，因为它不是默认 text 路径的前置。

**C3 —— 输出形状。** 每项 `{gate, requires, present, blocked}`，
`blocked == not present`；`blocked` 只表示现场验证不通过。

**C4 —— 可重复。** `python -m enginetailor.tools.gate_blockers` 可重复运行；
同一 `--now` 下除生成时间外结果稳定。

**C5 —— 与 #300 对账。** 输出必须包含 ≥5 个被拦子项（五个子 gate）；
若 <5 则报 #300 记录有误；发现 #300 未记的项，在 `new_since_300` 与
RESULT 的「新阻拦项」一节单独标出。

**C6 —— 两条路径。** 重建（要造什么、量、谁能造）与修订验收
（改哪个文件、改完哪些 gate 能跑、代价）；两者都只陈述，不替 owner 选。

**C7 —— 零设备、不改判据。** 不加载模型、不导入 MLX、不取 Metal 锁、
不跑 gate；不改 oracle / 判据 / 任何既有 run 的证据。守卫只读仓库、
数据根、git 状态和当前解释器的包元数据。

## 3. 不在本轮范围

- 不恢复 `DATA_ROOT`，不重建任何受信证据；
- 不改 `DEADLINE`、任何 BINDINGS、任何 gate/oracle 语义；
- 不判断 78.125% 是否应转正式验收；
- 不把守卫的结论当作验收结论。
