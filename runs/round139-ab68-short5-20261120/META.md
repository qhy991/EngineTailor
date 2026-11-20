---
slug: round139-ab68-short5-20261120
title: 第 139 轮：宽裕窗口补跑欠下的 68.5% A/B 最小子集（short5）
kind: measurement-only / archive_only（预注册；不改源码、不改判据）
device_runs: 0 at pre-registration (planned: 1 cache-preparation run + 1 measured short5 run)
gate: NOT_RUN（无候选，不主张 e2e 验收）
issue: '#593'
related: '#343/#348（J1–J7 判据）、#486、#541（上一次 VOID：ANE 缓存 + J7）'
---

# 第 139 轮预注册 — 68.5% A/B 最小子集（short5）

本文件在任何设备测量之前写下并推送。它只预登记这次窗口要做什么、判据是什么、
什么情况下停；不改 `enginetailor/`、`targets/`、oracle、gate 或任何既有判据。

## 1. Owner 的请求（#593，2026-11-19T21:00:12Z）

> 第 139 轮：磁盘 37GiB、swap 1.3G、锁空闲，是近期最好的窗口。跑欠下的测量
> （68.5% A/B 最小子集 或 第 138 轮 F_NOCACHE 的验证，优先前者）。
> 守红线（独占、fresh process、反序复跑、swap>8GB 停）。结论写回本 issue。

本轮只做前者：**short5（注册 suite 的 5 个 0-511 例）的 68.5% A/B**。
不做 F_NOCACHE/S3 验证，不改生产默认，不主张方向 KEEP/STOP。

## 2. 臂与环境（沿用 #343 §6.1 / #348，未改）

| 项 | 值 |
|---|---|
| A 臂 | baseline commit `03f17029c88a64dc1f85364d776617732002a817`，默认 `CLEF_ANE_INT8=5632` |
| B 臂 | 本轮 dispatch base `a86fc812ddc5d80cbe23f8cad7f20db7bde4f31d`，`CLEF_ANE_INT8=7168`（68.5% = (7168+1248)/12288） |
| suite | `.../bootstrap/timing-suite.json`，sha256 `16c571a18e24196e7c6af421f7930398f10c97a019d2a0dba4514b5777162e91`（已核对） |
| 用例 | `routing-06-en` 367、`tools-05-zh` 400、`eligibility-01-en` 405、`incidents-06-zh` 434、`inventory-008-en` 448 |
| 设计 | 4 条 A/A 臂 + 5 个 `AB BA AB BA AB` block；每臂 fresh process；反序由 `BA` block 覆盖 |
| 指标 | 5 例同步 complete-request ms 的几何均值（**不是**注册 8 例的 ~2.25 s 指标） |
| 环境 | `/Users/haiyan-mini/Agent4Kernel/clef-m4-ane-env/bin/python`（MLX 0.32.3）；模型目录 `.../models/clef-flash-4bit-b5adbe2` |

## 3. 判据 J1–J7（冻结，一字不改）

| # | 判据 | 说明 |
|---|---|---|
| J1 | 5 个 block aggregate gain **全 > 0** | 符号检验 p=0.031 只对注册 8 例；short5 只报描述量 |
| J2 | 5 block 中位 gain **> 本机 4 臂 A/A 噪声底** | 底噪按相邻 A/A 臂几何均值最大相对差计算 |
| J3 | 逐 case 臂中位回退 **≤ 3%** | short5 的唯一实质护栏 |
| J4 | parity `max\|Δp\| ≤ 0.035` | candidate-vs-shipped 真实请求概率漂移；不是冻结 stock gate |
| J5 | timed-window swapout 增量 **≤ 1024 页** | 超了该臂作废，最多重跑 3 次；三连 VOID 即停，不写 KEEP/STOP |
| J6 | MLX peak **≤ 8.0 GiB**、OS `ru_maxrss` **≤ 10.0 GiB** | 逐例报告 |
| J7 | 测量窗口内新增 ANE 包 **= 0** | 见 §5 的缓存前置 |

**结论边界（#343 §6.1 原文）**：short5 只作短例回归护栏。任一行不满足 ≠ 方向 STOP；
全过 ≠ 方向 KEEP，也不能替代注册 8 例。注册 8 例仍被 16 GiB 内存墙挡住
（`inventory-128-en` 的 pre-pass wired + 7.02 GiB 峰值）。

## 4. 开窗现场（`ab68_driver.py --preflight`，2026-11-19T21:09Z）

| 门槛 | 实测 | 阈值 | |
|---|---:|---:|---|
| 磁盘 `/System/Volumes/Data` | **36.55 GiB** | ≥ 20（见 §5b：建缓存后 16 GiB，按 #348 的 12 GiB 授权开窗） | PASS |
| swap used | **874.9 MiB** | < 3072 | PASS |
| Metal 三锁 | **0 持有者** | 无 | PASS |
| load1 | **3.68** | < 4.0 | PASS |
| thermal | **0** | 0 | PASS |
| 内存余量（16 GiB − 7.02） | **8.98 GiB** | ≥ 1 | PASS |
| ANE cache | **0 包（缺 5632+7168）** | 需在 | **见 §5** |

`host.ok: true`、`failures: []`；`--dry-run --case-set short5` 的 plan 合法
（5 例 × 14 臂），唯一 `blocked_by` 是 `ane_cache_7168`。

## 5. ANE cache 前置：owner 本次指令覆盖「重建」这一步

`~/.cache/enginetailor/clef-ane` 不存在（0 包）。short5 的 A 臂需要 5632 组、
B 臂需要 7168 组：

| 组 | 包数 | 单包（记录值） | 合计 |
|---|---:|---:|---:|
| 5632 | 32 | 95.3 MiB | 2.98 GiB |
| 7168 | 32 | 113.3 MiB | 3.54 GiB |
| 合计 | 64 | | **6.52 GiB** |

#541 把上一次尝试判成 VOID 的决定性原因是 J7（测量窗口内新增 ANE 包 = 0）。
owner 在本轮 #593 直接指定「跑欠下的测量」且点名 37 GiB 是近期最好的窗口；磁盘
36.55 − 6.52 ≈ **30 GiB**，仍远高于 8 GiB 硬停。本轮的解读与边界：

1. 这只是**为执行 owner 指定的这次测量**而重建恰好 5632 + 7168 两组；
   **不建 8352**，不改默认，不把缓存当作方向验收。
2. 重建放在**测量窗口之前的独立 preparation run**里完成（`--allow-new-ane-packages`），
   **测量窗口本身仍守 J7 = 0**；若测量窗口出现任何新包，`check_no_new_ane` 会中止并记账。
3. 若 6.52 GiB 建完后磁盘低于 8 GiB，或构建失败，则停止并如实报「未测」，不硬上。

## 5b. 测量前开窗门修正：磁盘 20 → 12 GiB（pre-measurement，2026-11-20T05:18Z）

Preparation run 实测建完 64 包 / **6.5 GiB**，`/System/Volumes/Data` 可用 **16 GiB**。
20 GiB 默认门已不适用；但**本 lane 的 owner 在 #348 已明确把磁盘门放宽到 ≥12 GiB**
（运行中 <8 GiB 立即停），#486 对 short5 再次按 12 GiB 执行。故 measured run 用
`--gate-disk-gib 12` 开窗。**这是主机安全门，不是判定阈值**：

- J1–J7 一字未改；
- swap < 3 GiB、三锁空闲、load1 < 4.0、thermal 0、内存余量 ≥ 1 GiB 全部不变；
- 运行中磁盘 < 8 GiB 硬停不变。

## 6. 中止条件（与判据同样冻结）

**开窗前**：`--preflight` 必须 `ok: true`（磁盘 ≥ 20 GiB、swap < 3 GiB、三锁空闲、
load1 < 4.0、thermal 0、内存余量 ≥ 1 GiB）；缓存必须已含 7168 组。

**运行中**（驱动硬停，保留回执，不自动重启）：
- swap used **> 8 GiB** → 停（owner 红线）；
- 磁盘 < **8 GiB**；
- MLX peak > **8.0 GiB** 或 OS RSS > **10.0 GiB**；
- 单臂硬超时 **900 s**、心跳 **180 s** 无增长、整轮 **10800 s** deadline；
- timed-window swapout > **1024 页** → 该臂 VOID，最多重试 3 次；三连 VOID → 停，
  写「host limit，未测」，**不写 KEEP/STOP**。

**红线**：独占（外层 `orchestrate.lock_run` 三个锁路径）；每臂 fresh process；
`AB BA AB BA AB` 反序；不 terminate/不抢占其它 lane；不改任何已落盘判据。

## 7. 预登记读法（避免事后挑结论）

#348 在同协议 short5 上测得 A/A 跨度 **3.98%**，大于 0-511 的预期效应 **+3.31%**
（#309 网格）。因此本轮先写下：

- **H1（护栏）**：若 J3 通过（逐例中位回退 ≤3%），只能写「short 回退未超 3%」。
- **H2（分辨率）**：若本轮 A/A 底噪 ≥ 3.31%，即使 J1 全正，结论也只能是
  **「本窗口分不开 0-511 效应」**，不是方向 KEEP/STOP。
- **H3（负结果）**：若某 block 为负或 J3 失败，只说明 short 段有回退/测不出，
  按 #343 §6.1 不能据此判 68.5% 方向 STOP。

## 8. 命令

```bash
DRV=experiments/clef-ab-preflight-20261113/ab68_driver.py
BASE=03f17029c88a64dc1f85364d776617732002a817
LOCKS=(--lock /tmp/enginetailor-metal.lock --lock "$HOME/.cache/enginetailor/metal-measure.lock" --lock /tmp/enginetor-metal.lock)

# 0) 只读开窗门
python3 "$DRV" --preflight

# 1) preparation：只建 5632+7168 两组，不算测量
python3 -m orchestrate.lock_run "${LOCKS[@]}" --acquire-order argument --acquire-timeout 600 -- \
  python3 "$DRV" --run --lock-held --repo . --baseline "$BASE" --case-set short5 \
  --aa-runs 2 --blocks 1 --allow-new-ane-packages \
  --out runs/round139-ab68-short5-20261120/prepare-cache

# 2) measured：4 A/A + 5 blocks，缓存已在，J7 应保持 0
python3 -m orchestrate.lock_run "${LOCKS[@]}" --acquire-order argument --acquire-timeout 600 -- \
  python3 "$DRV" --run --lock-held --repo . --baseline "$BASE" --case-set short5 \
  --aa-runs 4 --blocks 5 \
  --out runs/round139-ab68-short5-20261120/short5
```

## 9. 交付

- `runs/round139-ab68-short5-20261120/short5/report.json` 的
  `verdict / median_gain / calibration.noise_floor / max_case_regression /
  parity.max_abs / void_events / ane_cache` 写进 RESULT 与 #593；
- 逐例表与臂表从回执复算，不手填；
- 明确写「未测」与「测了但分不开」的区别，不把 short5 写成方向 KEEP/STOP。
