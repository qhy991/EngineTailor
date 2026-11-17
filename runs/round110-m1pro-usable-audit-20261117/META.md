---
run: round110-m1pro-usable-audit-20261117
issue: 508
round: 110
kind: A/A `usable` 判定 + `host_check` / `admission_power` 补算（零设备；只读归档 + CPU 统计 + 本机 host_check；无模型加载、无锁、无判据/源改动）
device_runs: 0
device_time: 0 s（本轮没有任何设备命令）
lock_held: 未取（零设备）
base: 0a88fa62
verdict: AUDIT —— Qwen3 M1 Pro 的 twin usable=true（10 块，已算完）；MiniCPM5 8 块 aggregate proxy true，但注册 6-cell family 在 8 块上恒真，缺第 9/10 块；21 次 STOP 的置信度仍缺 admission power 与 M1 Pro host_check
date: 2026-11-17
---

# META — 第 110 轮：M1 Pro 的 `usable` / `host_check` / `admission_power`

## Scope

issue #508 要求（全部零设备）：

- **Part A**：找到仓里 `usable` 的定义；读 `admission_power.py` / `host_check.py`
  源码，说明输入、输出、什么条件叫 `usable`；若定义只在文档而不在脚本，明说。
- **Part B**：用归档里 MiniCPM5 的 8 块、Qwen3 的 10 块算 `usable`；若缺块才能算，
  明说缺哪 2 块、影响什么；输出判定结果 + 每块关键数（HL、twin 漂移）。
- **Part C**：`host_check.py` 需要什么输入；能否用 M1 Pro 已知参数跑；能在本机
  （M4 mini）跑就跑了报数，但不能代替 M1 Pro。
- **Part D**：二选一——`usable=True` 所以 21 次 STOP 判据可用，或 `usable=False /
  无法判定，缺 Y`，并列出补齐需要什么。

纪律：零设备；**不改 `admission_power.py` / `host_check.py` 的判定逻辑**；不为了让
`usable` 变 True 调参；定义只在文档没实现要明说；数据不在本机要明说。

## 本轮做了什么

- 读 `skills/enginetailor-measurement-design/scripts/{rank_stats,admission_power,host_check}.py`
  与 `SKILL.md`，确认 `usable` 在 `rank_stats.py:100-104`，`admission_power.py` 只是
  同一条规则的重采样 power 估计，`host_check.py` 不判 usable。
- 从 `runs/m1p-minicpm-calibration/RESULT.md:74-98` 重建 MiniCPM5 的 8 个
  per-block equal-cell TTFT sum，按 aggregate ABBA 块重新计算 HL、最坏块、p 与
  `usable`（1-cell proxy），并证明注册 6-cell family 在 8 块上必然 usable。
- 用**未改**的 `admission_power.py` 跑 aggregate receipt（8 块，以及从 8 块模拟
  10 块），记录 `calibration_usable_rate`、假准入率、0.1–0.5 % 的 power。
- 从 `runs/m1pro-starting-source-measure/RESULT.md:178-259` 复算 Qwen3 的
  `tpot_twin` / `ttft_twin` usable（10 块、8 检验、阈值 0.00625），并记录 per-cell
  median 漂移；确认 raw blocks 不在 main，power 无法重跑。
- 在**本机 M4 mini** 用未改的 `host_check.py` 跑了一份对照 JSON；读 M1 Pro 的已知
  部分事实（MacBookPro18,3、14-core G13X、8 核、16 GB、macOS 26.x、MLX 0.31.2），
  列出缺的 host_check 字段与补齐动作。
- 给出 Part D 的第二项结论，并把“重估”限定到 5 条 A/A 相关 STOP，引用 #499 的
  分类，不重审 21 条。

## 边界（必须与结论一起读）

- 本审计只审**已归档的证据**。raw A/A blocks（Qwen3 与 MiniCPM5）都不在 main；
  MiniCPM5 的 `bench_longctx.py` 也不在 main，所以 6-cell / 14-test family 是**推断**。
- MiniCPM5 的 power 是 aggregate 1-cell、TTFT sum 的估计；不是 Qwen3 TPOT、不是
  6-cell family 的 power。
- M4 mini 的 `host_check` 只是控制机对照；它没有 MLX（解释器无 MLX）和 xctrace，
  不能代替 M1 Pro。
- 本轮**没有**重跑候选、没有取 Metal 锁、没有改判据/bench/gate/oracle/源。
- 没有新 timing 数；所有数字都来自归档 RESULT / verdict 摘要或由它们重算的统计量。
- GitHub Project 的 tracking 更新需要 `read:project` scope；本 worker 的 token 只有
  `repo/read:org/gist`，无法读写 Project #1。这是权限缺口，已在报告里记下，不影响
  本报告的判定。

## 输入（全部是仓内已合并证据）

| 用途 | 路径 |
|---|---|
| `usable` 判定 | `skills/enginetailor-measurement-design/scripts/rank_stats.py:79-109` |
| power / 假准入 | `skills/enginetailor-measurement-design/scripts/admission_power.py:21-87` |
| host facts | `skills/enginetailor-measurement-design/scripts/host_check.py:81-110` |
| skill 规则 | `skills/enginetailor-measurement-design/SKILL.md:96-120, 151-163` |
| Metal host 差异 | `skills/enginetailor-measurement-design/references/metal.md:87-94` |
| Qwen3 bench twin 调用 | `enginetailor/models/mlx/bench_context.py:469-494` |
| MiniCPM5 8 块 | `runs/m1p-minicpm-calibration/RESULT.md:74-137` |
| Qwen3 10 块 twin verdict | `runs/m1pro-starting-source-measure/RESULT.md:178-259` |
| Qwen3 另两个锚点 | `runs/m1pro-starting-source-r8a6df469/RESULT.md:97-106`、`runs/m1pro-hostsync-carry/RESULT.md:163-181` |
| 21 条 STOP 分类 | `runs/round106c-m1pro-stop-audit-20261117/RESULT.md` §2、§4.3 |

## 复现

```bash
python3 experiments/round110-m1pro-usable-audit-20261117/usable_audit.py
python3 skills/enginetailor-measurement-design/scripts/host_check.py \
  --output experiments/round110-m1pro-usable-audit-20261117/host-check-m4-mini.json
```

不 import MLX，不加载模型，不取锁，不改 skill 脚本；只读归档数据，写本目录的
receipt / power / host JSON。

## Addendum — 2026-11-17（round 110b）：§5.2 第 2 条撤回

RESULT §2.2 的注与 §5.2 第 2 条说 `runs/m1p-minicpm-calibration` §1.2 的
`p_faster` / `p_slower` 与 `rank_stats` “正好互换”。**这条说法是错的，撤回。**
`rank_stats.timing_verdict` 的 `p_faster` 是“B 更快”的 p 值：B 更快时它小，B 更慢
时它大。用归档的 8 块重算，twin 是 `p_faster=0.7695`、`p_slower=0.2734`，candidate
是 `0.6289 / 0.4219`——正是归档的 `0.770 / 0.273` 与 `0.629 / 0.422`。本 run 自己的
`experiments/round110-m1pro-usable-audit-20261117/usable_audit.py` 在 `summarise()` 里算出的
也是这两个数（写入 `usable-audit.json`），错误只存在于报告文字。`min p` 与 `usable` 在两种读法下都不变，因此本轮的判定
没有被这条错误改变。归档数值一个都不用改；复算与 family 源码见
`runs/round110b-minicpm-calibration-recheck-20261117/`。
