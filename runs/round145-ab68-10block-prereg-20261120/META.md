---
slug: round145-ab68-10block-prereg-20261120
title: 第 145 轮预注册：68.5% 在 T=1873 的 10-block 量级下界确认（两窗 × 5 block）
kind: measurement-only / archive_only（预注册；不改源码、不改判据）
device_runs: 0 at pre-registration (planned: 2 sessions × (4 A/A + 5 blocks × 2 arms) = 28 arm processes)
gate: NOT_RUN（无候选；m4 DATA_ROOT 缺失，不主张 e2e 验收）
issue: '#605'
related: '#599（5-block 首测）、#601/#602（默认化决定）、#604（解除清单）、#343/#348（J1–J7）、#596（解除条件）、#574（分辨率规则）'
---

# 第 145 轮预注册 — 68.5% 在 T=1873 的 10-block 量级下界确认

## 0. 一句话

第 144 轮的注册 gate 解除清单已合并（PR #606），gate 本身仍在等 owner 授权；
本轮取「backlog 预登记」分支：用**两个独立窗口各 4 A/A + 5 个 ABBA block**
（共 10 个 block），把 #599 的「均值 t95 下界 3.48% vs A/A 地板 3.61%」这一条
收紧到可判的程度。**只预注册，不测量；不替代 gate、不替代注册 8 例、不改默认。**

## 1. Owner 请求与为什么选这一支

owner 在 [#605](https://github.com/qhy991/EngineTailor-internal/issues/605)：

> 第 145 轮：服务刚重启，请接单。继续写注册 gate 的阻塞解除清单
> （DATA_ROOT/deadline），或从 backlog 挑方向预登记。磁盘 11GiB，不测量。
> 结论写回本 issue。

第 144 轮已经把解除清单写完并合入 main（`runs/round144-gate-unblock-20261120/RESULT.md`，
PR #606）：27 份 `BINDINGS` 里 16 份仓内可用、1 份旧 checkout 可用、10 份必须重造；
deadline 已过 40.2 天；可执行路径是 owner 批准的新 M4 protocol/campaign。**在 owner
给出新 deadline / 数据根 / 32 GiB 主机之前，清单这一支没有新的可执行步骤**，重复
写只会是同一份文档。

所以本轮选第二支：**把 #601/#602 三条缺口里的第 2 条（幅度下界）单独预注册掉**。
第 1 条（注册 gate）与第 3 条（542/2386 语义复核）需要 owner 授权和 32 GiB 主机；
第 2 条不需要，16 GiB 主机现在就能跑。**这不是方向的 KEEP/STOP，也不是默认化。**

## 2. 要补的是哪一条

#599 在 `inventory-064-zh`（T=1873）给出的 5-block 读数：

| 量 | 值 |
|---|---:|
| block gains（`1 − B/A`，正 = B 快） | +17.32 / +3.54 / +10.50 / +7.56 / +9.72 % |
| 中位 | **+9.72%** |
| A/A 地板（4 条 A 臂相邻最大相对差） | **3.61%** |
| 均值 t95 CI | **[+3.48%, +15.97%]** |
| 符号检验 | 5/5，p=0.031 |

「有没有增益」已被 5/5 同向与 p=0.031 说死；「快多少」的下界只到 **3.48%**，
刚好在地板 3.61% 之下。**第 2 条缺口就是这个下界**，不是点估计。10 个 block 的
目标是把下界抬到地板之上，或明确说抬不上去。

**先算分辨率再定通过线（#574）**：用 #599 的点估计 9.728% 与样本 SD 5.03%
（由 t95 半宽 6.25 / 2.776 / √5 反推）做预测：

| 设计 | 预期 t95 半宽 | 预期下界 | 下界 > 3.61% 所需的最小真实均值 |
|---|---:|---:|---:|
| 5 block（#599 实测） | 6.25% | 3.48% | — |
| **10 block（本预注册）** | **3.60%** | **≈6.13%** | **≈7.21%** |
| 10 block（若窗口把 SD 推到 6.55%） | 4.69% | ≈5.04% | ≈8.30% |

**读法**：点估计 9.7% 高于 7.21–8.30% 的最小均值，所以 10-block 有真实机会把
下界抬过地板；但如果真实效应只有 7% 左右，这个设计**不保证**过线。这是一次
确认性尝试，不是必胜设计。**10 block 是固定设计，不做测后加块。**

## 3. 设计与臂

沿用 #599/#343 §6.1 的协议；只把「一个窗口 5 block」改成「两个窗口各 5 block」。

| 项 | 值 |
|---|---|
| A 臂 | shipped baseline `03f17029c88a64dc1f85364d776617732002a817`，默认 5632 int8 + 1248 FP16 = 6880 / 12288（56.0%） |
| B 臂 | **`a43eaa4d`**（#599 预注册提交；`enginetailor/` 与 `b6cb3faa` 逐字节相同），`CLEF_ANE_INT8=7168` → 7168 + 1248 = 8416 / 12288（**68.5%**） |
| 用例 | `inventory-064-zh`，suite `length-probes`，**T=1873**，stratum `inventory/1024-2047`；suite sha256 `16c571a1…` |
| 窗口 | **2 个 session**，每个 **4 条 A/A + 5 个 `AB BA AB BA AB` block**；每臂 fresh process；两个 session 都持同一把外层三锁（合计 28 条臂进程） |
| 环境 | `/Users/haiyan-mini/Agent4Kernel/clef-m4-ane-env/bin/python`（MLX 0.32.3 / mlx-lm 0.32.0 / mlx-vlm 0.7.4） |
| 模型 | `/Users/haiyan-mini/Agent4Kernel/models/clef-flash-4bit-b5adbe2`（5.8 GiB，已在盘） |
| 输出 | `runs/round145-ab68-10block-prereg-20261120/session-{1,2}/`（各 `plan.json` / `report.json` / 逐臂回执） |

**为什么是两个窗口而不是一个 10-block 序列**：现有 driver 的
`BLOCK_ORDERS` 只到 5（`--blocks` 上限 5，硬编码），改它属于源码改动；本轮是
预注册，不动源码。两个 5-block 会话用**同一 driver、同一协议**，每个 session
自带 4 条 A/A 臂，仍能给出 10 个配对 block。每个 session 是独立窗口；A/A 地板
分别算，合并时取较大者（保守）。**B 源固定 `a43eaa4d`**，与 #599 的 B 臂相同；
新预注册提交只在 `runs/` 下，不改变被测源码。

**窗口 2 的进入条件（防止把坏窗并进来）**：session 1 的 4 条 A/A 地板
`f1 ≤ 6.0%` 且没有三连 VOID 才跑 session 2；否则停在 session 1，写「窗口
不稳定，未测」，不拼 10 block。6.0% 是预登记的资源门槛（≈ #599 地板的
1.66×），不是结果判据。

## 4. 统计量（预登记，测后不改）

设 10 个 block 的增益为 `g_i = 1 − B/A`（正 = B 快），`m = mean(g)`，
`s = sample SD(g)`，`n = 10`。

- **每个 session 的地板** `f_s` = 该 session 4 条 A/A complete-request ms 的
  **相邻最大相对差**（与 #599 同式）；合并地板 `F = max(f1, f2)`。
- **主判据 J8（新）**：双侧 95% 下界
  `L = m − t(9, 0.975) · s / √10`，其中 `t(9, 0.975) = 2.262`；
  **PASS 要求 `L > F`**。
- **辅判据**：`median(g) > F`；`≥9/10` 个 block 为正（单侧符号
  p=0.0107；10/10 时 p=0.00098）；J4–J7 全过。
- **不合并的条件**：`max(f1,f2) / min(f1,f2) > 2` → 两个窗口视为不同环境，
  **不拼 10 block**，分别报告，结论写「窗口不稳定，未测」。
- **不使用**任一 session 的 `report.json` 里的 `verdict` 作为合并结论；
  `verdict` 的 `all(gain>0)` 是 5-block 规则，合并结论从两份 `gains` 重算。
- **工具残留**（#599 已记录，未修）：`per_stratum.gains` 的符号与顶层
  `1 − B/A` 相反；本设计只用顶层 `gains` 与 `calibration.noise_floor`。

## 5. 判据与中止（J1'–J7 是护栏，J8 是问题）

| # | 判据 | 说明 |
|---|---|---|
| J1' | `≥9/10` block gain > 0 | 10-block 的符号护栏；原 5/5 的 J1 不直接适用 |
| J2' | 10 block 中位 > `F` | 与 #599 的 J2 同义 |
| J3' | 单 case 中位回退 ≤ 3% | 本设计只有 1 个 case |
| J4 | parity `max\|Δp\| ≤ 0.035` | candidate-vs-shipped 真实请求概率漂移；不是冻结 stock gate |
| J5 | 每臂 timed-window swapout 增量 ≤ 1024 页 | 超了该臂 VOID，最多重跑 3 次；三连 VOID 即停 |
| J6 | MLX peak ≤ 8.0 GiB、`ru_maxrss` ≤ 10.0 GiB | 逐例报告 |
| J7 | 窗口内新增 ANE 包 = 0 | 当前 cache 64 包；`--allow-new-ane-packages` 不开 |
| **J8** | **`L > F`** | **本轮要回答的问题** |

**运行中止**（与 #599 同款，驱动硬停）：swap used > 8 GiB；磁盘 < 8 GiB；
MLX peak > 8.0 GiB 或 RSS > 10.0 GiB；单臂 900 s、心跳 180 s、整轮 10800 s；
J5 超限按 VOID 重试，三连 VOID 停。**本机磁盘 11 GiB（owner 报；dry-run 时 13.7 GiB），低于 #599 开窗时的
22 GiB**：预注册把 `--gate-disk-gib` 从默认 20 改为 **9.0**、硬停保持 8.0；
如果开窗时不足 9 GiB，停，不跑。

## 6. 预登记读法（避免测后挑）

- **P1（下界抬过地板）**：`L > F` 且 J1'–J7 全过 → 写「10-block 下界 X% > 地板
  Y%，#601/#602 的第 2 条缺口在本 case 上关闭；仍不替代 gate / 注册 8 例 /
  默认化」。**不写方向 KEEP。**
- **P2（仍抬不过）**：`L ≤ F` → 写「10-block 下界仍 ≤ 地板；第 2 条缺口未关闭，
  报告新 CI；不据此判方向 STOP」。若 `L` 落在 `[F−1%, F]`，只能写「未定」，
  不写「没收益」。
- **P3（窗口不稳）**：`f` 比 > 2、或 session 1 地板 > 6%、或三连 VOID → 写
  「host window 不稳定，未测」，不写 KEEP/STOP，不拼 10 block。
- **P4（回退）**：中位 gain < 0 且该 case 回退 > 3% → 写「长例回退，与 #599
  相反；先查 `CLEF_ANE_INT8` 是否真的生效，再谈方向」，不直接判 STOP。

## 7. 命令（预登记；本轮不执行）

**只读预检（非测量，已做）**：用上面的 `--repo /tmp/cib-145-a43`、`--suite "$SUITE"`、
`--gate-disk-gib 9.0` 跑 `--dry-run`，两个 session 都返回
`valid: true, ready_to_run: true`、`blocked_by: []`；host 现场 disk **13.7 GiB**、
ANE cache **64 包 / 6,675.7 MiB**、expected peak **7.02 GiB**。dry-run 不加载模型、
不取锁、不创建输出目录。`--out` 的 `session-1/2` 仍不存在，留给授权窗口。

```bash
DRV=experiments/clef-ab-preflight-20261113/ab68_driver.py
BASE=03f17029c88a64dc1f85364d776617732002a817
CAND=a43eaa4d            # #599 的预注册提交；enginetailor/ 与 b6cb3faa 相同
SUITE=/Users/haiyan-mini/Agent4Kernel/EngineTailor/campaigns/clef-flash9b-m1pro-mlx-12h-20261010/bootstrap/timing-suite.json
SUITE_SHA=16c571a18e24196e7c6af421f7930398f10c97a019d2a0dba4514b5777162e91
LANE=/Users/haiyan-mini/Agent4Kernel/clef-m4-ane-env/bin/python
WT=/tmp/cib-145-a43      # B 源 worktree；不把新 main 的注释差异带进 B 臂
LOCKS=(--lock /tmp/enginetailor-metal.lock --lock "$HOME/.cache/enginetailor/metal-measure.lock" --lock /tmp/enginetor-metal.lock)

git worktree add "$WT" "$CAND"

# 0) 只读开窗门：11 GiB 主机用 9 GiB gate，硬停 8 GiB
$LANE "$DRV" --preflight --gate-disk-gib 9.0 --disk-hard-gib 8.0

# 1) 参数/路径校验（不加载模型、不取锁、不创建输出目录）
$LANE "$DRV" --dry-run --repo "$WT" --baseline "$BASE" \
  --cases inventory-064-zh --blocks 5 --aa-runs 4 \
  --suite "$SUITE" --suite-sha256 "$SUITE_SHA" \
  --gate-disk-gib 9.0 --disk-hard-gib 8.0 \
  --out runs/round145-ab68-10block-prereg-20261120/session-1
$LANE "$DRV" --dry-run --repo "$WT" --baseline "$BASE" \
  --cases inventory-064-zh --blocks 5 --aa-runs 4 \
  --suite "$SUITE" --suite-sha256 "$SUITE_SHA" \
  --gate-disk-gib 9.0 --disk-hard-gib 8.0 \
  --out runs/round145-ab68-10block-prereg-20261120/session-2

# 2) 实测：同一外层三锁下顺序跑两个 session；session 1 不满足进入条件就不跑 2
#    整段作为一个 lock_run 的 argv；不要在锁外单独跑 --run。
$LANE -m orchestrate.lock_run "${LOCKS[@]}" --acquire-order argument \
  --acquire-timeout 600 -- \
  bash -c "$LANE $DRV --run --lock-held --repo $WT --baseline $BASE \
    --cases inventory-064-zh --blocks 5 --aa-runs 4 \
    --suite $SUITE --suite-sha256 $SUITE_SHA \
    --gate-disk-gib 9.0 --disk-hard-gib 8.0 \
    --out runs/round145-ab68-10block-prereg-20261120/session-1 && \
  $LANE $DRV --run --lock-held --repo $WT --baseline $BASE \
    --cases inventory-064-zh --blocks 5 --aa-runs 4 \
    --suite $SUITE --suite-sha256 $SUITE_SHA \
    --gate-disk-gib 9.0 --disk-hard-gib 8.0 \
    --out runs/round145-ab68-10block-prereg-20261120/session-2"
```

> 命令块是给下一次授权窗口的；本轮不执行、不取锁、不加载模型。实测段已经
> 把两条 `--run` 包在 **一个** `orchestrate.lock_run` 的 `bash -c` 里；
> 不要在锁外单独跑 `--run`，否则两个 session 之间可能被别的 lane 插入。
> 预注册提交（本文件）的 commit 必须在任何设备运行之前推送；
> `report.json` 的 `candidate_commit` 应为 `a43eaa4d`，`baseline_commit`
> 应为 `03f17029`。

## 8. 交付与证据

- 预注册提交：本 `META.md` 的 commit（运行前推送；运行后不再改本文件）。
- 运行后：`session-1/report.json`、`session-2/report.json`；从两份 `gains`
  重算 `m / s / L / F / median / 正 block 数`，写进 `RESULT.md` 与 #605。
- 原始逐臂回执（`.gitignore` 下）留在 `runs/round145.../session-*/`；
  进仓的只有 `META.md` 与 `RESULT.md`。
- 复算脚本/手算步骤写在 RESULT；不手填逐 block 表。

## 9. 本轮不做什么

- 不建数据根、不改 `DEADLINE`/`BINDINGS`/oracle/判据、不跑 gate、不加载模型、
  不取 Metal 锁、不测任何设备；不预登记 32 GiB / 8 例 / gate 那一支（仍等 owner）。
- 不改 driver 的 5-block 上限；10 block 由两个 5-block session 拼成，不改源码。
- 不把这次预注册当作方向 KEEP/STOP 或默认化证据；它只补第 2 条缺口。
