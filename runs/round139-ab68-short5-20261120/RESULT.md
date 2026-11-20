---
slug: round139-ab68-short5-20261120
title: 第 139 轮：宽裕窗口补跑 68.5% A/B 最小子集（short5）——已实测，仍分不开
kind: measurement-only / archive_only
device_runs: 2 device sessions（1 次缓存准备 + 1 次 14 臂 measured run）；measured run 0 VOID
gate: NOT_RUN（无候选，不主张 e2e 验收）
issue: '#593'
related: '#343/#348（J1–J7）、#486、#541（上一次 VOID：ANE 缓存 + J7）'
---

# 第 139 轮：68.5% A/B 最小子集（short5）

- 预注册：`runs/round139-ab68-short5-20261120/META.md`（`7c5166f3`，经 `922fa6aa` 修正命令、
  `75605c17` 追加 §5b 磁盘门；均在 measured run 之前推送）。
- 起点 `a86fc812`；测量在 `75605c17` 的 checkout 上执行（`enginetailor/`、`targets/` 未改）。
- **本轮与 #541 的区别：这次真的测了。** 14 条臂全部完成，0 VOID、0 重试，
  J4–J7 全过；但 **J1/J2/J3 不过，short5 仍分不开 0-511 的效应**，所以
  **不写 KEEP，也不写 STOP**。

## 0. 结论先行

| 项 | 结果 |
|---|---|
| 测量状态 | **已实测**：4 条 A/A + 5 个 `AB BA AB BA AB` block，14 条 fresh process，14/14 干净 |
| J1（5 block gain 全 > 0） | **FAIL**：3/5 正（+0.18 / −4.87 / +1.12 / +0.38 / −5.19 %） |
| J2（中位 gain > A/A 底噪） | **FAIL**：中位 **+0.18%** < 底噪 **3.02%** |
| J3（逐 case 中位回退 ≤ 3%） | **FAIL**：`routing-06-en` **+5.03%**、`eligibility-01-en` **+3.16%** |
| J4（parity ≤ 0.035） | PASS：`max|Δp| = 0.0255` |
| J5（timed swapout ≤ 1024 页） | PASS：14 臂 timed swapout **全 0**，0 VOID |
| J6（MLX ≤ 8 / RSS ≤ 10 GiB） | PASS：峰值 **6.575 / 5.691 GiB**；进程 RSS 最大 **4.135 GiB** |
| J7（测量窗口新增 ANE 包 = 0） | PASS：cache **64 → 64**，new `[]` |
| 方向结论 | **未决**。short5 只作短例护栏；按 #343 §6.1，它失败 **不等于** 68.5% 方向 STOP，全过也不等于 KEEP |

**一句话**：欠下的 short5 A/B 补上了，而且是在干净窗口里完整跑完的；但它自己的
A/A 底噪（全局 3.02%，逐 case 2.82–5.87%）仍然大于它要测的 0-511 效应，
block 中位 +0.18% 落在噪声里，两个短例的 >3% 回退也在各自的 per-case 噪声内。
**这个子集测不出方向，只留下“护栏未过”的记录。** 注册 8 例仍被 16 GiB 内存墙挡住。

## 1. 请求与预注册

owner 在 [#593](https://github.com/qhy991/EngineTailor-internal/issues/593)：

> 第 139 轮：磁盘 37GiB、swap 1.3G、锁空闲，是近期最好的窗口。跑欠下的测量
> （68.5% A/B 最小子集 或 第 138 轮 F_NOCACHE 的验证，优先前者）。
> 守红线（独占、fresh process、反序复跑、swap>8GB 停）。结论写回本 issue。

只做前者。判据沿用 #343 §6.1 / #348 的 J1–J7，**一字未改**；`META.md` 在
任何设备测量之前推送。

## 2. 窗口、缓存准备与红线

### 2.1 开窗现场（measured run 的 `preflight`，2026-11-19T21:19Z）

| 项 | 值 | 门槛 |
|---|---:|---:|
| 磁盘 `/System/Volumes/Data` | **16.57 GiB** | ≥ 12（#348 owner 授权；见 META §5b） |
| swap used | **878.2 MiB** | < 3 GiB |
| Metal 三锁 | **0 持有者** | 无 |
| load1 | **3.60** | < 4.0 |
| thermal | **0** | 0 |
| 内存余量（16 − 7.02） | **8.98 GiB** | ≥ 1 |
| ANE cache | **64 包 / 6.52 GiB，5632+7168 齐** | 需在 |

`failures: []`、`cache_prepared: true`。运行中 swap 峰值约 **1.33 GiB**（远低于
8 GiB 红线），磁盘最低约 **11 GiB**（高于 8 GiB 硬停），整轮 **20 分 04 秒**
（21:19:16Z → 21:39:20Z）。

### 2.2 ANE 缓存：为执行本单重建恰好 5632+7168

`~/.cache/enginetailor/clef-ane` 当时为 0 包。#541 的 VOID 决定性原因就是 J7；
本轮 owner 直接指定跑这个测量、并点名 37 GiB 是近期最好的窗口，故按 META §5
重建**恰好** 5632 + 7168 两组，**不建 8352**，不改默认：

| 阶段 | 结果 |
|---|---|
| preparation run | 4 臂（2 A/A + 1 block）；建成 **64 包 / 6,675.7 MiB**，mean 104.3 MiB（95.3–113.3） |
| measured run | `allow_new_ane_packages: false`；cache **64 → 64**，new `[]` — **J7 = 0** |

preparation run 只用于建缓存，**不计入 J1–J7**（它自己的 1 个 block 为 −2.14%，
A/A 1318.1/1317.4，仅说明缓存可用）。measured run 的判据与臂序完全按预注册执行。

### 2.3 红线

独占（外层 `orchestrate.lock_run` 三个锁路径，`--acquire-order argument`）；
每臂 fresh process；`AB BA AB BA AB` 反序；不 terminate/不抢占别的 lane；
swap > 8 GiB 或磁盘 < 8 GiB 硬停；未改任何已落盘判据、未删例、未挑样本。

## 3. 结果

### 3.1 A/A 底噪（4 条 A 配置臂，fresh process）

| 臂 | aa-0 | aa-1 | aa-2 | aa-3 |
|---|---:|---:|---:|---:|
| geomean ms | 1294.1 | 1333.2 | 1320.5 | 1301.6 |

- 全局 A/A 底噪（相邻臂最大相对差）= **3.02%**；
- 逐 case 的 A/A 底噪更高：`tools-05-zh` 5.87%、`eligibility-01-en` 5.29%、
  `incidents-06-zh` 4.87%、`routing-06-en` 4.36%、`inventory-008-en` 2.82%。

### 3.2 5 个 block（gain = 1 − B/A，正 = candidate 更快）

| idx | order | A ms | B ms | gain |
|---:|:---:|---:|---:|---:|
| 0 | AB | 1320.5 | 1318.2 | **+0.18%** |
| 1 | BA | 1323.5 | 1387.9 | **−4.87%** |
| 2 | AB | 1362.1 | 1346.9 | **+1.12%** |
| 3 | BA | 1360.6 | 1355.4 | **+0.38%** |
| 4 | AB | 1340.0 | 1409.5 | **−5.19%** |

中位 gain **+0.18%**（< 3.02% 底噪），3/5 为正（符号检验 p=0.5）。
未配对的两个中位臂是 1340.0（A）→ 1355.4（B ms），即 B 慢 1.15% ——
**block 间噪声大于任何可读的效应**，这正是 J2 不过的原因。

### 3.3 逐 case（B/A − 1；正 = candidate 更慢）

| case | tokens | A 中位 ms | B 中位 ms | B/A−1 | 该 case 的 A/A 底噪 |
|---|---:|---:|---:|---:|---:|
| routing-06-en | 367 | 1149.6 | 1207.4 | **+5.03%** | 4.36% |
| tools-05-zh | 400 | 1400.5 | 1400.7 | +0.02% | 5.87% |
| eligibility-01-en | 405 | 1367.8 | 1411.1 | **+3.16%** | 5.29% |
| incidents-06-zh | 434 | 1391.3 | 1388.4 | −0.21% | 4.87% |
| inventory-008-en | 448 | 1395.1 | 1393.2 | −0.14% | 2.82% |

逐 block 看，同一 case 的 B/A 在 −5.0% 到 +11.1% 之间摆动（例如
`routing-06-en`：−4.97 / +8.65 / +0.29 / −4.86 / +11.13 %）。**两个 >3% 的
“回退”与 per-case 噪声同量级，但没有满足预注册的 3% 门。**

### 3.4 parity 与资源

| 项 | 值 |
|---|---|
| parity `max|Δp|` / `mean|Δp|` | **0.0255** / 0.0026（门 0.035，PASS） |
| 最大单例 MLX peak A / B | **6.575 / 5.691 GiB**（门 8.0） |
| 进程 `ru_maxrss` 最大 A / B | **4.134 / 4.135 GiB**（门 10.0） |
| timed-window swapout | **14 臂全 0**（门 1024 页） |
| VOID / 重试 | **0 / 0** |
| 窗口内新增 ANE 包 | **0**（64 → 64） |

## 4. 读法与边界

1. **“已实测”不等于“已判定”。** 本轮补上了 #541 的欠账，而且跑得干净
   （J4–J7 全过，0 VOID）；但 short5 的 A/A 底噪 3.02%（逐 case 到 5.87%）
   仍大于它要测的 0-511 效应。#309 网格的 +3.31% 是 **8352 vs 5632（W1）** 那一对臂的读数，
   不能直接搬来当 7168 的效应；2026-11-11 的 4-block 未完成运行给过 +0.91% 中位、
   0.93% 地板，也不是本轮的判据。**本窗口的 block 中位 +0.18% 落在噪声内。**
2. **J3 不过 ≠ 方向 STOP。** #343 §6.1 原文：short5 任一行不满足只能说明
   短例有回退/测不出，**不能据此判 68.5% 方向的 STOP**；全过也不能判 KEEP，
   不能替代注册 8 例。本轮的实际意义是：**short5 在这台 16 GiB 机器上，
   即使缓存/锁/swap/磁盘都干净，也分不开方向——再跑一次 short5 不是通往判定的路。**
3. **注册 8 例的墙没有变。** `inventory-128-en`（T=3514）的 pre-pass wired
   9.17–10.24 GiB + 7.02 GiB 峰值越过 16 GiB 物理内存（#348 第 66 轮）。
   本轮没有、也不能用 short5 代替它。
4. **T=1873 单点证据不重复、不替代。** #348 的 reconstructed −14.2% /
   natural −11.7% 仍是旧的单点读数；它不是注册矩阵，本轮没有新增或推翻它。
5. **缓存边界。** 为执行 owner 指定的这次测量，本轮重建了恰好 5632+7168
   （6.52 GiB），**没有建 8352、没有改默认、没有把缓存当验收**。measured run
   的 J7 仍是 0；若后续不再需要，两组缓存可按本 lane 的“用完就删”纪律回收
   （本轮保留，便于复算/复跑）。

## 5. 判据对照（J1–J7，冻结未改）

| # | 判据 | 结果 |
|---|---|---|
| J1 | 5 block gain 全 > 0 | **FAIL**（3/5，+0.18/−4.87/+1.12/+0.38/−5.19 %） |
| J2 | 中位 gain > 本机 A/A 底噪 | **FAIL**（+0.18% < 3.02%） |
| J3 | 逐 case 中位回退 ≤ 3% | **FAIL**（routing +5.03%、eligibility +3.16%） |
| J4 | parity `max|Δp| ≤ 0.035` | **PASS**（0.0255） |
| J5 | timed swapout ≤ 1024 页 | **PASS**（14 臂全 0；0 VOID） |
| J6 | MLX peak ≤ 8 / RSS ≤ 10 GiB | **PASS**（6.575/5.691；4.135） |
| J7 | 测量窗口新增 ANE 包 = 0 | **PASS**（64 → 64） |

**未写 KEEP/STOP。** short5 的结论是「短例护栏未过，方向仍未决」；
注册 8 例仍是唯一的 KEEP/STOP 路径，仍需要 32 GiB 级主机或 owner 修订验收矩阵。

## 6. 证据

- `runs/round139-ab68-short5-20261120/META.md` — 预注册（含 §5b 磁盘门修正）。
- `runs/round139-ab68-short5-20261120/short5/report.json` — sha256
  `20ebc61d1be957e87a7dbff62d463ca2a1ea081020726966c2e8132a487bc08b`；
  `plan.json` — `8e3266f7a822929120d0732e2e52cbfd5ca125ddd2eda1e0c144a8aa0cf4b410`。
- 14 个臂回执 `aa-{0..3}.json`、`block-{0..4}-{A,B}.json` 与日志按
  `.gitignore` 留在本盘（不进 Git），可由 `report.json` 复算。
- 驱动：`experiments/clef-ab-preflight-20261113/ab68_driver.py`；判据来源
  `experiments/clef-ab-preflight-20261113/CHECKLIST.md` §6.1 与
  `runs/clef-ab68-prep-20261114/META.md`。
- 缓存准备回执：`runs/round139-ab68-short5-20261120/prepare-cache/report.json`
  （64 包 / 6,675.7 MiB；仅准备，不作判定）。

## 7. 下一步（owner 选择，不由 worker 自派）

1. **32 GiB 级主机**跑注册 8 例——唯一能给方向 KEEP/STOP 的路径；
   直接复用 #348 的 META 判据与 `ab68_driver.py`，不需要重新设计；
2. 或 owner **修订验收矩阵**（把 8 例裁成内存安全的子集），但必须在设备运行前
   另行预登记；不能拿本轮 short5 代替；
3. **不再重跑 short5**：本轮已经证明它在 16 GiB 上的 A/A 底噪 ≥ 3%，
   重跑只会重复“分不开”。

## 8. 本次没做什么（边界）

- 未改 `enginetailor/`、`targets/`、oracle、gate、`--accepted-swapout-pages`、
  `--max-case-regression`、`--parity-max-dp` 或任何已落盘判据；
- 未跑注册 8 例、未建 8352、未切默认、未主张 e2e 收益；
- 未 terminate/抢占任何别的 lane；未删例、未挑样本、未平均 VOID 臂；
- 未把 preparation run 的 1-block 数字当成本轮判定。
