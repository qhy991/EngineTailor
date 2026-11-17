---
run: ab-short-subset-20261117
issue: 486
round: 103
device_runs: 0
lock_held: none
verdict: 未测 — host limit（ANE 缓存缺失 + 红线），纸面结案；短例子集不判 KEEP/STOP
date: 2026-11-17
---

# #486 第 103 轮：68.5% A/B 短例子集（367–448）——未测，纸面结案

> **本文件在任何设备运行之前落盘，`device_runs: 0`。**
> 本轮不取 Metal 锁、不加载模型、不编译 ANE 包、不跑 gate/bench，
> 不改源码、不改 oracle/gate、不放宽任何判据。
> 唯一进 Git 的写入是本 run 目录的 `META.md` / `RESULT.md`（只读回执 JSON 留在盘上）。

## 0. 本轮要做什么

owner 在 issue [#486](https://github.com/qhy991/EngineTailor-internal/issues/486)
明确：

> 第 103 轮：执行器并发已降到 1（此前 2 worker + 评估共享配额导致模型超时）。
> 请重试补测 68.5% A/B 最小子集（短例 367–448）；磁盘 12GiB，若不足就改纸面。
> 守红线；结论写回本 issue。

即：在上一轮（#483）因执行器超时未完成的 68.5% ANE share A/B 上，重试**最小可测
子集**（注册 timing suite 的 5 个 0-511 短例）。owner 已预授权「磁盘不足就改纸面」，
并要求守三条红线（#310）：**不新增 ANE 编译产物、不 terminate 别人的进程、
swap > 8 GB 停**。

## 1. 预登记判据（沿用，一字不改）

来源：#343 `CHECKLIST.md` §6.1、#348 `META.md` §2。

| 项 | 值 |
|---|---|
| 用例 | 注册 suite 的 5 个 0-511 例：`routing-06-en` 367、`tools-05-zh` 400、`eligibility-01-en` 405、`incidents-06-zh` 434、`inventory-008-en` 448 |
| 设计 | 4 条 A/A 臂 + 5 个 `AB BA AB BA AB` block；每臂 fresh process；反序由 block 交织覆盖 |
| 指标 | 5 例同步 complete-request ms 的几何均值；**不是**注册 8 例指标 |
| J1 | 5 个 block 的 aggregate gain 全 > 0 |
| J2 | 5 block 中位 gain > 本机同配置 4 臂 A/A 噪声底 |
| J3 | 逐 case 臂中位回退 ≤ 3% |
| J4 | candidate-vs-shipped probability drift `max\|Δp\| ≤ 0.035` |
| J5 | timed-window swapout 增长 ≤ 1024 页（任一臂超 → 该臂 VOID，重跑至多 3 次） |
| J6 | MLX peak ≤ 8.0 GiB、OS `ru_maxrss` ≤ 10.0 GiB |
| J7 | 新增 ANE 包 = 0（本对本来不需要新建） |
| 结论边界 | **short5 只作短例 3% 回退护栏**；任一行不满足 ≠ 方向 STOP；全过 ≠ 方向 KEEP，也不替代注册 8 例 |

开窗门槛（#348，owner 已放宽磁盘）：磁盘 ≥ **12 GiB**、swap used < **3 GiB**、
三把 Metal 锁无持有者、load1 < 4.0、thermal = 0、物理内存 − 7.02 GiB ≥ 1 GiB；
运行中硬停：磁盘 < 8 GiB、swap > 8 GiB、MLX peak > 8 GiB、OS RSS > 10 GiB、
单臂 900 s、心跳 180 s、整轮 10800 s、出现新 ANE 包、别人抢锁。

## 2. 现场快照（只读，2026-11-17 +08）

| 检查 | 15:16:10 快照 | 15:30:24 快照 | 门槛 | 结论 |
|---|---:|---:|---:|---|
| 可用磁盘 `/System/Volumes/Data` | **12.04 GiB** | **18.41 GiB** | ≥ 12 | PASS（按 owner 放宽值；按原 20 GiB 则 FAIL） |
| swap used | **5366.8 MiB** | **5502.4 MiB** | < 3072 MiB | **FAIL** |
| 1-min load | 3.81 | 2.84 | < 4.0 | PASS |
| thermal pressure | 0 | 0 | 0 | PASS |
| 物理内存 − 7.02 GiB 峰值 | 8.98 GiB | 8.98 GiB | ≥ 1 | PASS |
| Metal 锁 | PID **17651** 持 2/3 把 | PID **27061** 持同样 2 把 | 无持有者 | **FAIL** |
| ANE cache | 路径不存在，**0 包** | 同左 | 5632 + 7168 两组在 | **FAIL** |

锁的持有者从 17651 换成了 27061，但**不是窗口变空了**：同一个
`launch_ef3_m4_v2.sh`（PPID 73151，已连续跑 1 h 26 m）在 t1024/r2 收尾后
**立刻**起了下一格 `t0311/r3`。两条都是别的项目的独占 lane，
各持 `/tmp/enginetailor-metal.lock` 与
`~/.cache/enginetailor/metal-measure.lock`；第三条
`/tmp/enginetor-metal.lock` 一直空闲。**不 terminate、不抢占。**

驱动 dry-run（**默认 20 GiB 门**，`ab68_driver.py --dry-run --case-set short5`）结论：
`valid: true`、`ready_to_run: false`、`blocked_by: [disk, swap, lock, ane_cache_7168]`、
5 例、14 臂；已固定 baseline `03f17029c88a64dc1f85364d776617732002a817`。
依赖项均在位：模型目录、`clef-m4-ane-env`（CPython 3.12.10，`mlx.core` 可导入）、
注册 suite（sha256 `16c571a1…`）、请求文件、baseline commit。

15:33 用 **owner 的 12 GiB 磁盘门槛**复跑：

```
preflight: ok=false, failures=['swap','lock'], disk=14.91 GiB (PASS), swap=5607.1 MiB (FAIL)
dry-run:   valid=true, ready_to_run=false, blocked_by=['swap','lock','ane_cache_7168']
```

即：**盘在 owner 放宽后的 12 GiB 门下已 PASS；真正挡住的仍是 swap、锁与缓存。**
两份原始 JSON 在 `runs/ab-short-subset-20261117/receipts/`（按仓规不进 Git）。

另一条 lane 的缓存（每条臂约 3.7 GiB、约 5 分钟）在同一台 16 GiB 主机上
建立/删除，导致磁盘在 **12.0–18.4 GiB** 之间波动。**按红线不 terminate、
不抢占；但也不能把「等它结束」当解锁路径——它的启动器会立刻续下一格。**

## 3. 为什么这一轮仍然不能上机

### 3.1 决定性原因：ANE cache 为空，重建属红线

`~/.cache/enginetailor/clef-ane` **不存在（0 包）**。68.5% A/B 需要两组：
5632 组（32 × 95.3 MiB = **2.98 GiB**）与 7168 组（32 × 113.3 MiB = **3.54 GiB**），
合计 **6.52 GiB**。在 owner 给的 **12 GiB** 现场，建完只剩 **5.48 GiB
< 8 GiB 运行硬停**，测不了。

更关键的是红线本身：#310 起就写着**「不新增 ANE 编译产物」**；#348 §2 J7 把它
固化成「新增 ANE 包 = 0」。驱动的 `--allow-new-ane-packages` 是**显式豁免开关**，
不是默认路径；本轮 #486 没有给这个豁免。因此**不能**为了补测去重建两组。

> 15:30 另一条 lane 释放其 3.7 GiB 缓存后，盘面回到 **18.41 GiB**；15:33 又因
> 下一格 lane 重建缓存回落到 **14.91 GiB**。按 18.41 算，重建 6.52 GiB 后剩
> **~11.9 GiB**；按 14.91 算只剩 **~8.4 GiB**（刚过 8 GiB 硬停）；按 owner
> 报的 12.00 GiB 算则只剩 **5.48 GiB**（低于硬停）。所以**卡住的是红线，
> 盘面只是勉强在波动中够用**——这一点必须说清楚，不能把「等盘」当成结论。

### 3.2 swap 已过开窗门

15:16 实测 swap used **5366.8 MiB**，15:30 为 **5502.4 MiB**，15:33 为
**5607.1 MiB**，都高于 owner 在 #348 授权的 **3 GiB 才开窗**；驱动会以退出码 3
拒绝启动。按「判据不放宽」的纪律，不改 `--gate-swap-gib 3.0`、不改
`--swap-used-cap-gib 8.0`。这也不是本轮能靠 wait 解决的：三个时刻连续观测为
5.24 → 5.37 → 5.48 GiB，未见回落；不假设它会自行降到 3 GiB 以下，
也没有做任何回收/重启级动作。

### 3.3 没有独占窗口

15:07 起 ef3 lane（PID 17651，t1024/r2）持有两把 Metal 锁；15:29:43 它自然结束后，
同一个启动器**立刻**起了 PID 27061（t0311/r3），仍持同样两把锁。
按红线不 terminate、不抢占；而且这不是一个「等几分钟就空」的窗口，
3.1 与 3.2 也仍然独立成立。

### 3.4 不是「门槛定高了」

load / thermal / 物理内存余量都 PASS；磁盘是 owner 已放宽过的 12 GiB，
本轮不碰。J1–J7 一条没改。**这是「本机（按现行红线）测不了」，不是「测了不好」。**

## 4. 纸面结论（不增设备运行，只整理已有证据）

1. **short5 不是 68.5% 方向的判决器。** 它的注册定位就是 3% 回退护栏
   （#343 §6.1）：全过只说明 0-511 没有 >3% 回退，不能判方向 KEEP；
   任一行不过也不能判方向 STOP。它不能替代注册 8 例。

2. **short5 在本机噪声下多半分不开 +3.31%。** 2026-11-14 第 66 轮（#348）
   同协议测到的 short5 A/A 跨度是 **3.98%**，大于 0-511 的预期效应
   **+3.31%**（#309 网格）——short5 那 5 例在四条 A/A 臂里 swapout 全为 0
   （整臂 aa-1 因 `inventory-128-en` 三连 VOID）也还是分不开。2026-11-11 那次
   4-block 未完成运行里 short5 中位收益 **+0.91%**，A/A 地板 **0.93%**，
   也在同一量级。**要分开它，需要一次 A/A 地板 < ~3.3% 的安静窗口**；
   本机不是不可能（#309 4×4 网格的地板是 0.37–0.77%），但那需要独占窗口
   且窗口本身安静，不能由纸面保证。

3. **已有 short5 数据没有触发 3% 回退护栏。** 唯一带 B 臂的干净 short5 读数
   （2026-11-11 未完成运行）逐 case 最差是 `tools-05-zh` **+1.34%**（≤3%）；
   第 66 轮没有跑到任何 B 臂（A/A 阶段三连 VOID），所以它不能补充回退证据。
   这是「未触发」，不是「已验证无回退」。

4. **8 例矩阵的墙仍是 16 GiB 物理内存，不是盘。** `inventory-128-en`（T=3514）
   一例把 pre-pass wired 推到 9.17–10.24 GiB，加 7.02 GiB 峰值越过 16 GiB；
   第 66 轮该例 A/A 三次 swapout 46,764 / 13,492 / 153,144–167,788 页（门槛 1024；两处记录相差 14,644 页）。
   这解释了为什么 68.5% 方向至今没有注册 8 例 A/B，也解释了为什么 owner 的
   「磁盘 12 GiB」窗口即使够盘也仍不够内存。**触发条件是 32 GiB 级主机，
   或 owner 修订验收矩阵；不是再调一次门槛。**

5. **68.5% 的正面证据仍只有单点。** #348 的 T=1873 before/after：
   reconstructed 5463.3 → 4685.1 ms（**−14.2%**）、natural 5458.9 → 4821.9 ms
   （**−11.7%**），exposed ANE tail 18.5 ms。单点不是注册矩阵；
   它与 2026-11-11 那次未完成运行里 `inventory-064` / `inventory-128`
    的 **−12.86% / −12.71% 收益**（即 B 更慢）方向相反；后者是内存脏样本。
   **两条都不能单独当方向结论**——这正是需要 8 例注册 A/B 的原因。

## 5. 要真跑，最小的解锁动作

按优先级：

1. **owner 明确豁免**「重建恰好 5632 + 7168 两组」（+6.52 GiB，实测约 4 分钟），
   并给一个 swap < 3 GiB、锁空闲的独占窗口；跑 short5 只作 3% 回退护栏。
2. **32 GiB 级主机**跑注册 8 例（复用 #348 的 META/判据与
   `ab68_driver.py`，不需要重新设计）——这是唯一能给方向 KEEP/STOP 的路径。
3. 或者 owner **修订验收矩阵**（例如把 8 例裁成内存安全的子集），
   但那需要在设备运行前另行预登记，不能用本轮 short5 代替。

## 6. 本轮产出

- `runs/ab-short-subset-20261117/META.md`（本文件）
- `runs/ab-short-subset-20261117/RESULT.md`
- 不改 `enginetailor/`、`targets/`、oracle/gate/判据；不建 ANE 包；不取锁。
