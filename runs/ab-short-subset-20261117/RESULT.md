# RESULT — 第 103 轮：68.5% A/B 短例子集（367–448）——未测，纸面结案（#486）

- kind: **measurement-request / archive_only**（`device_runs: 0`；不取锁、不加载模型、不建 ANE 包、不跑 gate/bench）
- 起点 `703c3fc3`；唯一改动是 `runs/ab-short-subset-20261117/{META.md,RESULT.md}`
- 判据沿用 #343 §6.1 / #348 §2，**一字未改**；不写 KEEP，也不写 STOP
- 本轮的「纸面」不等于新分析：它是把「为什么仍测不了」与本 lane 已有 short5 证据的边界写清楚

---

## 0. 结论先行

1. **未测。** 没有跑任何 A/A 臂、没有跑任何 A/B block、B 臂一次都没起；
   没有加载模型、没有取 Metal 锁、没有编译 ANE 包。
2. **不是执行器并发的问题了。** 本轮开始前执行器已降到 1；挡路的是主机状态 +
   红线：ANE cache 为空（重建 = 新增 ANE 编译产物）、swap used 5.24–5.48 GiB
   （> owner 的 3 GiB 开窗门）、以及另一条持续运行的独占 lane 持有两把 Metal 锁。
   按 owner 放宽后的 **12 GiB 磁盘门**，磁盘本身 **PASS**（14.91–18.41 GiB）。
3. **纸面结论不变：short5 只能设 3% 回退护栏，不能判 68.5% 方向。**
   已有 short5 数据没有触发 >3% 回退；但它在 2026-11-14 的同协议 A/A 跨度
   （3.98%）大于 0-511 的预期效应（+3.31%），统计上分不开。
   注册 8 例的墙仍是 **16 GiB 物理内存**（`inventory-128-en`），
   需要 32 GiB 级主机或 owner 修订验收矩阵。

---

## 1. 请求与预登记

owner 在 [#486](https://github.com/qhy991/EngineTailor-internal/issues/486)：
执行器并发已降到 1，重试 68.5% A/B 最小子集（短例 367–448）；磁盘 12 GiB，
不足就改纸面；守红线；结论写回本 issue。

预登记（不动的部分）：

| 项 | 值 |
|---|---|
| A 臂 | baseline checkout `03f17029c88a64dc1f85364d776617732002a817`，默认 `CLEF_ANE_INT8=5632` |
| B 臂 | 当前 checkout（`703c3fc3`），`CLEF_ANE_INT8=7168`（68.5% = (7168+1248)/12288） |
| 用例 | 注册 suite 的 5 个 0-511 例 |
| 设计 | 4 条 A/A + 5 个 `AB BA AB BA AB` block；每臂 fresh process；反序由 block 交织覆盖 |
| 指标 | 5 例同步 complete-request ms 的几何均值（**不是**注册 8 例的 2.25 s 指标） |
| J1 | 5 block aggregate gain 全 > 0 |
| J2 | 5 block 中位 gain > 本机同配置 4 臂 A/A 底噪 |
| J3 | 逐 case 臂中位回退 ≤ 3% |
| J4 | parity `max\|Δp\| ≤ 0.035` |
| J5 | timed-window swapout ≤ 1024 页 |
| J6 | MLX peak ≤ 8.0 GiB / OS RSS ≤ 10.0 GiB |
| J7 | 新增 ANE 包 = 0 |
| 结论边界 | short5 只作短例回退护栏；任一行不满足 ≠ 方向 STOP；全过 ≠ 方向 KEEP |

dry-run 通过（plan 合法，5 例 × 14 臂）：

```
cases = routing-06-en 367, tools-05-zh 400, eligibility-01-en 405,
        incidents-06-zh 434, inventory-008-en 448
plan  = 4 A/A arms + 5 blocks; baseline 03f17029; candidate 703c3fc3
```

## 2. 现场（只读，2026-11-17 +08）

| 量 | 15:16:10 | 15:30:24 | 15:33:18（12 GiB 门） | 门槛 |
|---|---:|---:|---:|---:|
| 磁盘 `/System/Volumes/Data` | 12.04 GiB | 18.41 GiB | **14.91 GiB** | ≥ 12 |
| swap used | 5366.8 MiB | 5502.4 MiB | **5607.1 MiB** | < 3072 MiB |
| load1 | 3.81 | 2.84 | 3.09 | < 4.0 |
| thermal | 0 | 0 | 0 | 0 |
| 内存余量（16 GiB − 7.02） | 8.98 GiB | 8.98 GiB | 8.98 GiB | ≥ 1 GiB |
| Metal 锁 | PID 17651 | PID 27061 | PID 27061 | 无持有者 |
| ANE cache | 0 包 | 0 包 | 0 包 | 5632+7168 在 |

驱动命令与退出码：

```
--preflight --gate-disk-gib 12  -> exit 3, failures=['swap','lock']
--dry-run   --gate-disk-gib 12 -> valid=true, ready_to_run=false,
                                   blocked_by=['swap','lock','ane_cache_7168']
```

依赖项全部在位：模型目录
`/Users/haiyan-mini/Agent4Kernel/models/clef-flash-4bit-b5adbe2`；
`clef-m4-ane-env`（CPython 3.12.10，`mlx.core` 可导入，默认 device=GPU）；
注册 suite sha256 `16c571a1…`；请求文件与 baseline commit 均可读。

**另一条 lane 不是「等几分钟就空」的窗口。** 15:07–15:29:43 是
`ef3_matrix.py --cell t1024 --round 2`（PID 17651）；它一结束，
同一个 `launch_ef3_m4_v2.sh`（PPID 73151）**立刻**起了
`t0311/r3`（PID 27061），仍持 `/tmp/enginetailor-metal.lock` 与
`~/.cache/enginetailor/metal-measure.lock`。它自己的 Core ML 缓存每臂约
3.7 GiB，重建/删除使磁盘在 12.0–18.4 GiB 间波动。**不 terminate、不抢占。**

## 3. 为什么这一轮没有开始

### 3.1 ANE cache 为空，重建触碰红线

`~/.cache/enginetailor/clef-ane` 不存在（0 包）。两组成本（按包内 `weight.bin` 实测）：

| 组 | 份额 | 包数 | 单包 | 合计 |
|---|---:|---:|---:|---:|
| 5632 | 56.0% | 32 | 95.3 MiB | **2.98 GiB** |
| 7168 | 68.5% | 32 | 113.3 MiB | **3.54 GiB** |
| 合计 | | 64 | | **6.52 GiB** |

#310 的红线是**「不新增 ANE 编译产物」**；#348 §2 J7 把它固化为「新增 ANE 包 = 0」。
驱动只有在显式 `--allow-new-ane-packages` 下才允许运行中生成新包——那是
**owner 豁免**的入口，不是默认路径。本轮 #486 没有给豁免，所以不重建。

磁盘账也说明「12 GiB」现场不够：12.04 − 6.52 = **5.48 GiB < 8 GiB 硬停**。
后来另一条 lane 释放缓存，盘面回到 18.41 GiB（建完 ~11.9 GiB）又落到
14.91 GiB（建完 ~8.4 GiB，仅比硬停高 0.4 GiB）。**盘面只是勉强波动够用；
决定性的是红线。** 不能把「等盘」当结论。

### 3.2 swap 已过开窗门

15:16 / 15:30 / 15:33 的 swap used 分别是 5366.8 / 5502.4 / 5607.1 MiB，
全部高于 owner 在 #348 授权的「**swap 已用 >3GB 不开**」。驱动在创建输出目录前
就会以退出码 3 拒绝。按纪律不改 `--gate-swap-gib 3.0`，也不改
`--swap-used-cap-gib 8.0`。这不是靠 wait 能解决的：三个时刻连续观测为
5.24 → 5.37 → 5.48 GiB，未见回落。

### 3.3 没有独占窗口

见 §2：ef3 启动器会连续起格，锁没有预计的空档。红线要求不 terminate、不抢占；
即便抢到，3.1/3.2 仍独立成立。

### 3.4 不是门槛问题

load、thermal、内存余量都 PASS；磁盘在 owner 放宽的 12 GiB 门下也 PASS。
J1–J7 一条没改。**这是「按现行红线本机测不了」，不是「测了不好」。**

---

## 4. 纸面证据：short5 能回答什么、不能回答什么

| 来源 | 样本/条件 | 读数 | 能用来判什么 |
|---|---|---|---|
| 2026-11-11 4-block 未完成运行（同一 7168 候选，内存压力下 4/5 block，**不是干净结果**） | short5 5 例 | 中位 gain **+0.91%**；A/A 地板 **0.93%**；block +0.37 / +1.45 / **−6.32** / +3.57%；最差逐 case `tools-05-zh` **+1.34%** | 只能提示 short 回退未超 3%；不能判方向 |
| 同上，长例（不在 short5） | `inventory-064`、`inventory-128` | **−12.86% / −12.71%** | 内存脏样本，不能当长例回退结论 |
| 2026-11-14 第 66 轮（#348） | 同协议 short5；5 例在 4 条 A/A 臂里 swapout 全为 0（整臂 aa-1 因 `inventory-128` 三连 VOID） | A/A 跨度 **3.98%**；6 例干净子集 3.11%；8 例 9.95% | short5 自身噪声 > 0-511 预期 +3.31% → 分不开 |
| 2026-11-12 #309 4×4 网格 | 0-511 / 512-1023 / 1024-2047 | **+3.31% / +3.17% / +13.06%**；地板 **0.77% / 0.37% / 0.48%**；12/12 band×domain 全正；42 臂 timed swapout 全 0 | 证明「安静窗口可以分开」，但不是注册 8 例，也不是 short5 |
| 2026-11-16 第 91 轮 | 现场复核 | short5 仍是 3.98% > 3.31%；8 例仍是 16 GiB 内存墙；cache 缺失，重建 6.52 GiB 不改变内存墙 | 重复确认，无新设备读数 |
| #348 T=1873 单点 before/after | 单点 timeline | reconstructed **5463.3 → 4685.1 ms（−14.2%）**；natural **5458.9 → 4821.9 ms（−11.7%）**；exposed ANE tail 18.5 ms | 单点正面证据；不是注册矩阵，不能替代 8 例 |

**读法：**

- short5 的预期效应（0-511，+3.31%）在本机同协议噪声（3.98%）之下。
  按 J2 的「中位 > A/A 底噪」，点估计 +3.31% < 3.98%，这个窗口很可能失败
  —— 这是统计上分不开，不是方向为负。要分开它，需要一次 A/A 地板
  < ~3.3% 的安静窗口；#309 的 0.37–0.77% 说明本机并非不可能，但纸面不能保证。
- 即使某次 short5 全部通过，它也只证明「0-511 没有 >3% 回退」，
  **不能**写 KEEP，更不能替代注册 8 例。
- 注册 8 例的墙是 **16 GiB 物理内存**：`inventory-128-en`（T=3514）的
  pre-pass wired 9.17–10.24 GiB + 7.02 GiB 峰值越过 16 GiB；
  第 66 轮该例 A/A 三次 swapout 46,764 / 13,492 / 153,144–167,788 页（门槛 1024；两处记录相差 14,644 页）。
  这解释了为什么 68.5% 方向至今没有注册 8 例 A/B——**不是盘，也不是执行器并发**。

## 5. 判据对照（J1–J7）

| # | 判据 | 本轮结果 |
|---|---|---|
| J1 | 5 block aggregate 全 > 0 | **未测**（0 block） |
| J2 | 中位 gain > A/A 底噪 | **未测**（0 臂） |
| J3 | 逐 case 回退 ≤ 3% | **未测** |
| J4 | parity `max\|Δp\| ≤ 0.035` | **未测** |
| J5 | timed swapout ≤ 1024 页 | **未测** |
| J6 | MLX peak ≤ 8 / RSS ≤ 10 GiB | **未测**（未加载模型） |
| J7 | 新增 ANE 包 = 0 | **保持 0**（未编译任何包，但也没有运行可判） |

**未测 ⇒ 不写 KEEP/STOP。** 本 lane 的既有方向结论仍是：
68.5% 单点正面、注册 8 例未决、short5 只作回退护栏。

## 6. 要真跑，最小的解锁动作

1. **owner 明确豁免**「重建恰好 5632 + 7168 两组」（+6.52 GiB，按 #348 实测约
   4 分钟；不建 8352），并给一个 **swap < 3 GiB、锁空闲**的独占窗口。
   这只够跑 short5（回退护栏），仍不判方向 KEEP/STOP。
2. **32 GiB 级主机**跑注册 8 例——唯一能给方向 KEEP/STOP 的路径。
   直接复用 #348 的 `META.md` 判据与 `ab68_driver.py`，不需要重新设计。
3. 或者 owner **修订验收矩阵**（例如把 8 例裁成内存安全的子集），
   但必须在设备运行前另行预登记，不能拿本轮 short5 代替。

## 7. 红线与「没做什么」

- 未 terminate / 未抢占任何别人的进程；ef3 lane 自己结束并续格，本轮只做只读观测。
- 未新增任何 ANE 编译产物；`~/.cache/enginetailor/clef-ane` 保持不存在。
- 未加载模型、未取 Metal 锁、未跑 gate/bench。
- 未改 `--accepted-swapout-pages`、`--max-case-regression`、`--parity-max-dp`、
  `--gate-swap-gib` 或任何已落盘判据；未删例、未挑样本。
- 未改 `enginetailor/`、`targets/`、oracle、gate。

## 8. 证据与引用

- 预登记与判据：#343 `experiments/clef-ab-preflight-20261113/CHECKLIST.md` §2/§6；
  #348 `runs/clef-ab68-prep-20261114/META.md` §2。
- 驱动：`experiments/clef-ab-preflight-20261113/ab68_driver.py`（`--preflight` /
  `--dry-run` / `--run`），子进程 `arm_child.py`，主机页计数 `common.py`。
- 本轮只读回执：`runs/ab-short-subset-20261117/receipts/preflight-20261117-153318.json`、
  `dryrun-20261117-153318.json`（按 `.gitignore:24` 留在盘上，不进 Git）。
- 历史读数：`runs/clef-ab68-prep-20261114/RESULT.md`（第 66 轮）；
  `runs/clef-tkeyed-dispatch-20261112/RESULT.md` §3；
  `runs/round91-clean-window-20261116/RESULT.md` §1.2–1.3；
  #309 网格见 `runs/clef-length-domain-abba-20261112/` 与 EXPERIENCE.md
  2026-11-12 条目。
- #310 红线与 host-limit 裁定：issue #310 owner 评论（2026-11-12）。
