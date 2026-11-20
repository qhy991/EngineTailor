---
slug: round141-ab68-long1873-20261120
title: 第 141 轮：68.5% ANE share 在 T=1873（1024–2047 段）的判定性 A/B
kind: measurement-only / archive_only（预注册；不改源码、不改判据）
device_runs: 0 at pre-registration (planned: 1 measured run, 14 arms)
gate: NOT_RUN（无候选，不主张 e2e 验收）
issue: '#599'
related: '#343/#348（J1–J7）、#306（68.5% 方向）、#309（length × domain 网格）、#593/#594（short5 测不出）、#596（解除条件）、#574（分辨率规则）'
---

# 第 141 轮预注册 — 68.5% 在 1024–2047 段的判定性 A/B

本文件在任何设备测量之前写下并推送。它只预登记这次窗口要做什么、为什么这一格
可分辨、判据是什么、什么情况下停；不改 `enginetailor/`、`targets/`、oracle、
gate、driver 或任何既有判据。

## 1. Owner 的请求（#599，2026-11-20T04:00:17Z）

> 第 141 轮：第 139 轮已把 68.5% A/B 跑成「测不出」（底噪 3% > 效应 0.2%），
> 第 140 轮已把解除条件写进 EXPERIENCE。现在回主线：挑一个**分辨率够**的方向
> （效应 > 底噪）来推进。磁盘 22GiB。守红线；结论写回本 issue。

本轮把「68.5% ANE share」方向推进到它唯一**效应大于底噪**的一格：注册套件的
`inventory-064-zh`（T=1873，1024–2047 段）。**不重跑 short5、不改默认、
不主张方向 KEEP/STOP。**

## 2. 为什么是这一格：效应 vs 底噪

#139 已证明 0–511 段在本机分不开（A/A 地板 3.02%，效应 ~0.18%）。#596 的重开
条件 ① 是「预注册一个期望效应 > A/A 地板的 case，必须用独立的先验证据选」。
这一格的先验证据有三条，互相独立：

| 先验来源 | 量 | 值 |
|---|---|---:|
| #309 length × domain 网格（8352 vs 5632，1024–2047 段 T=1832–1878，5/5 block，4 domain 同向） | 该段 gain | **+13.06%**（A/A 0.48%） |
| #43 T=1873 before/after timeline（5632 → 7168） | natural 请求 | **5269 → 4826 ms（−8.4%）**；GPU share −21.8%，exposed bubble 2 ms |
| 2026-11-11 未完成的 4-block run（7168） | `inventory-064` 逐例 | **−12.86%**（同批 `inventory-128` −12.71%；该 run 有内存压力，只作方向旁证） |

因此 **7168 在 T=1873 的期望效应是 8–13%**；本机同类底噪有两个独立读数：
#309 长段的 A/A **0.48%**、#139 short5 的 A/A **3.02%**。#574 的分辨率规则要求
在定通过线前算 `R95`；本设计（4 条 A/A + 5 个 block、fresh process）先用
**实测 A/A 地板**做门槛，而不是预填一个数：

- 若地板落在 0.5–1%（#309 长段量级），期望效应是地板的 **8–26 倍**；
- 若地板仍像 #139 的 3.02%，期望效应仍是地板的 **2.6–4.3 倍**。

两种情形下「效应 > 底噪」都成立，这正是 short5 缺的那一格。**这一格只判
1024–2047 段的方向读数；注册 8 例的方向 KEEP/STOP 仍被 `inventory-128`
（T=3514）的 16 GiB 内存墙挡住（#343 §6.1 / #348）。**

## 3. 臂与设计（沿用 #343 §6.1 / #348 的协议，未改）

| 项 | 值 |
|---|---|
| A 臂 | shipped baseline `03f17029c88a64dc1f85364d776617732002a817`，默认 5632 int8 + 1248 FP16 = 6880 / 12288（56.0%） |
| B 臂 | 本轮 dispatch base `b6cb3faab458611337f05fc9713f95e54307997d`，`CLEF_ANE_INT8=7168` → 7168 + 1248 = 8416 / 12288（**68.5%**） |
| 用例 | `inventory-064-zh`，suite `length-probes`，**T=1873**，stratum `inventory/1024-2047`；suite sha256 `16c571a1…`（已核对） |
| 设计 | 4 条 A/A 臂 + 5 个 `AB BA AB BA AB` block；每臂 fresh process；反序由 `BA` block 覆盖；单 case ⇒ 指标就是该请求的 complete-request ms |
| 环境 | `/Users/haiyan-mini/Agent4Kernel/clef-m4-ane-env/bin/python`（MLX 0.32.3，coremltools 9.0）；模型 `.../models/clef-flash-4bit-b5adbe2` |
| 判据 | J1–J7 与 #343 §6.1 / #139 逐字相同（见 §4） |

**A/B 只差 share 这一层**：`03f17029` 与 `b6cb3faa` 的 `m4a012.py` 差异是
「让 `_ANE_INT8` 可由环境选择 + 拒绝 4096 宽 down-conv chunk」；默认路径在
5632/1248 下行为与 baseline 相同，B 臂只把 share 改成 7168/1248。`vis009.py`
等其它模块不在 clef 的 `predict` 路径上。

## 4. 判据 J1–J7（冻结，一字不改）

| # | 判据 | 说明 |
|---|---|---|
| J1 | 5 个 block aggregate gain **全 > 0** | 单 case 时即该 case 的 5 个 AB/BA 对 |
| J2 | 5 block 中位 gain **> 本机 A/A 噪声底** | 地板 = 4 条 A/A 的相邻最大相对差（与 #139 同式） |
| J3 | 逐 case 臂中位回退 **≤ 3%** | 本设计只有 1 个 case |
| J4 | parity `max\|Δp\| ≤ 0.035` | candidate-vs-shipped 真实请求概率漂移；不是冻结 stock gate |
| J5 | timed-window swapout 增量 **≤ 1024 页** | 超了该臂作废，最多重跑 3 次；三连 VOID 即停，不写 KEEP/STOP |
| J6 | MLX peak **≤ 8.0 GiB**、OS `ru_maxrss` **≤ 10.0 GiB** | 逐例报告 |
| J7 | 测量窗口内新增 ANE 包 **= 0** | 当前 cache 64 包（5632+7168，6,675.7 MiB），`--allow-new-ane-packages` 不开 |

**结论边界**：本设计是 `--cases` 补充子集，不是注册 8 例覆盖。J1–J7 全过只能写
「该 case（1024–2047 段）有判定性读数」，**不能**替代注册 8 例、不能据此把
68.5% 方向写成 KEEP；任一不过也只能写「该 case 有回退/分不开」，不能据此判
方向 STOP（#343 §6.1）。

## 5. 预登记读法（避免测后挑）

- **H1（可分辨增益）**：5/5 block gain > 0 且中位 > A/A 地板 → 写
  「68.5% 在 T=1873 更快 X%（A/A 地板 Y%），效应是地板的 Z 倍；方向在这一段
  可分辨，仍未覆盖注册 8 例」。
- **H2（仍分不开）**：中位 gain ≤ A/A 地板 → 写「即便用先验效应最大的长例，
  本机仍分不开；#596 重开条件 ① 需要更强的先验或更低噪设计」。
- **H3（回退）**：中位 gain < 0 且该 case 回退 > 3% → 写「长例回退，与
  timeline 的 −8.4% 相反；方向需要重新审计（先查 share 是否真的生效）」。
- **VOID**：任一臂三连 swapout 污染 → 写「host limit，未测」，不写 KEEP/STOP。

## 6. 开窗现场（`ab68_driver.py --preflight`，2026-11-20T04:07Z）

| 门槛 | 实测 | 阈值 | |
|---|---:|---:|---|
| 磁盘 `/System/Volumes/Data` | **22.35 GiB** | ≥ 20 | PASS |
| swap used | **886.6 MiB** | < 3072 | PASS |
| Metal 三锁 | **0 持有者** | 无 | PASS |
| load1 | **2.4** | < 4.0 | PASS |
| thermal | **0** | 0 | PASS |
| 内存余量（16 − 7.02） | **8.98 GiB** | ≥ 1 | PASS |
| ANE cache | **64 包 / 6,675.7 MiB，5632+7168 齐** | 需在 | PASS |

`host.ok: true`、`failures: []`；`--dry-run --cases inventory-064-zh --blocks 5
--aa-runs 4` 的 plan 合法（1 例 × 14 臂，`ready_to_run: true`），唯一 warning 是
「supplementary subset」。

## 7. 中止条件（与判据同样冻结）

**运行中**（驱动硬停，保留回执，不自动重启）：

- swap used **> 8 GiB** → 停（owner 红线）；
- 磁盘 < **8 GiB**；
- MLX peak > **8.0 GiB** 或 OS RSS > **10.0 GiB**；
- 单臂硬超时 **900 s**、心跳 **180 s** 无增长、整轮 **10800 s** deadline；
- timed-window swapout > **1024 页** → 该臂 VOID，最多重试 3 次；三连 VOID → 停，
  写「host limit，未测」，**不写 KEEP/STOP**。

**红线**：独占（外层 `orchestrate.lock_run` 三个锁路径）；每臂 fresh process；
`AB BA AB BA BA` 反序由 `--blocks 5` 的 `AB BA AB BA AB` 覆盖；不 terminate/
不抢占其它 lane；不改任何已落盘判据；不新增 ANE 包。

## 8. 命令

```bash
DRV=experiments/clef-ab-preflight-20261113/ab68_driver.py
BASE=03f17029c88a64dc1f85364d776617732002a817
LOCKS=(--lock /tmp/enginetailor-metal.lock --lock "$HOME/.cache/enginetailor/metal-measure.lock" --lock /tmp/enginetor-metal.lock)

# 0) 只读开窗门
python3 "$DRV" --preflight

# 1) 参数/路径校验（不加载模型、不取锁、不创建输出目录）
python3 "$DRV" --dry-run --repo . --baseline "$BASE" \
  --cases inventory-064-zh --blocks 5 --aa-runs 4 \
  --out runs/round141-ab68-long1873-20261120/ab64

# 2) measured：4 A/A + 5 blocks，缓存已在，J7 应保持 0
python3 -m orchestrate.lock_run "${LOCKS[@]}" --acquire-order argument --acquire-timeout 600 -- \
  python3 "$DRV" --run --lock-held --repo . --baseline "$BASE" \
  --cases inventory-064-zh --blocks 5 --aa-runs 4 \
  --out runs/round141-ab68-long1873-20261120/ab64
```

## 9. 交付

- `runs/round141-ab68-long1873-20261120/ab64/report.json` 的
  `verdict / median_gain / calibration.noise_floor / per_stratum /
  case_median_regressions / parity.max_abs / void_events / ane_cache` 写进
  RESULT 与 #599；
- 逐 block 表与 A/A 表从回执复算，不手填；明确写「未测」与「测了但分不开」的
  区别；
- 已知文本缺陷（不修、不改判据）：driver 的 `claim_scope` / `metric_definition`
  字符串是按 short5 写的，本设计是单长例补充子集，RESULT 会以数值字段为准并
  显式指出这两行不描述本轮运行。
