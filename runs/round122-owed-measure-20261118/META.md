---
slug: round122-owed-measure-20261118
title: 第 122 轮：补跑欠下的测量——68.5% 短例 A/B（VOID 判据）与 #533 未跑的 head/capture/f 臂（#541）
kind: 只读测量 / 预注册；不加载整模型权重、不改 enginetailor/、oracle、gate、workload、判据，不产生候选
device_runs: 0
gate: NOT_RUN（无候选，本轮不主张验收或 e2e 收益）
cell: qwen35-dlite-m4 / clef-flash-9b-m4（两条已冻结的测量线）
issue: '#541'
related: '#486（第 103 轮：68.5% 短例 A/B 未测）、#343/#348（该 A/B 的判据 J1–J7 与开窗门槛）、#533（第 120 轮：M 跳变探针，ladder 已测、head/capture/f 未测）'
---

# META：第 122 轮——补跑欠下的测量

**本文件在任何本轮设备运行之前 commit + push，`device_runs: 0`。测后不改任何判据。**
第 122 轮 owner 指令（issue #541）：

> 磁盘 27GiB、锁空闲、swap 低，是干净窗口。优先跑欠下的测量：① 68.5% A/B 最小子集
> （短例 367-448）；② 120 轮那个 M=12→16 GEMM 跳变的验证。若硬件约束导致 VOID
> 就记录并跳过。守红线（独占、fresh process、反序复跑、swap>8GB 停）。结论写回本 issue。

本轮只做这两件**已预注册**的测量，不新开方向、不改阈值。起点 `10a462a7`；探针
`probe/dlite_proj_gemm_jump.py` 的 blob 为 `e975b9ff3678afc2e9ab778bd6dde85628bcd721`，
本轮不改它。第 120 轮预注册的 blob 为
`7d84d0017e29920ad43a2c2279aa7d7d68f762aa`（`runs/dlite-proj-gemm-jump-20261118/META.md`）。

## 0. 两条欠账的口径（先写死再测）

### ① 68.5% A/B 最小子集（短例 367–448）

- **判据**：一字不改沿用 `experiments/clef-ab-preflight-20261113/CHECKLIST.md` §6.1
  与 `runs/clef-ab68-prep-20261114/META.md` §2（J1–J7）；短例只作 **3% 回退护栏**，
  不判 68.5% 方向的 KEEP/STOP，也不替代注册 8 例。
- **开窗门槛**：#343 §2 / #348 §2（磁盘 ≥ 12 GiB、swap used < 3 GiB、三把 Metal
  锁无持有者、load1 < 4.0、thermal 0、内存余量 ≥ 1 GiB）；运行中硬停磁盘 < 8 GiB、
  swap > 8 GiB、MLX peak > 8 GiB、RSS > 10 GiB、出现新 ANE 包、别人抢锁。
- **J7（写死）**：新增 ANE 包 = **0**（除非 owner 明确豁免）。驱动在没有
  `--allow-new-ane-packages` 时对缺失的 7168 组直接拒绝启动。
- **本轮预登记的处理**：若 `~/.cache/enginetailor/clef-ane` 的 7168 组缺失且本轮没有
  owner 豁免，则 ① 按 **J7 + owner 的「硬件约束导致 VOID 就记录并跳过」** 记为
  **VOID（未测）**，不重建 ANE 包、不改 J7。重建 6.52 GiB 包即使磁盘够，也会让 J7
  失败，按冻结判据本来就不能产出有效结论——这一点写在此处，避免测后争论。
- 只读的 `--preflight` / `--dry-run --case-set short5` 允许在 META 之前/之后跑；
  它们不加载模型、不取锁、不创建输出目录、不写 ANE 包。

### ② #533 的 M 跳变验证（补跑 head / capture / f）

- **判据**：一字不改沿用 `runs/dlite-proj-gemm-jump-20261118/META.md`（blob
  `7d84d001…`）§2–§8 与**附记 A/B**：M 网格、7 种形状、实现阶梯、FIXABLE = 85.0 ms、
  NOT FIXED = 110.7 ms、M ≤ 8 的 1.05× 守卫、数值守卫（≤10× 实现 a）、对账
  `W(a,8)=76.1 / W(a,32)=131.35`（±15%）全部不变。
- **已付费的部分**：第 120 轮 ladder（a/c4/b/c1/c2/c3/d8/d32，fwd + rev 两个进程）
  已测并已合入 main（#535）；本轮**不重测 ladder**，只补当时 `PREFLIGHT_FAIL` 的
  **head / capture / f** 三个窗口。
- **f 的两个形态**（附记 B 冻结）：`f`（`grid_x=1`）与 `gx`（`grid_x=ceil(M/5)`），
  同一份 kernel 源码，168 个点；组合形态 `f-prod` / `gx-prod`（M=1 用 a，M≥4 用
  自写 kernel）按附记 A 由同批点合成，不需要额外设备时间。
- **反序复跑（owner #541 红线）**：head 按预注册跑 fwd + rev 两个 fresh 进程；
  f 的预注册是单进程，本轮**额外**跑一个 `--direction rev` 的 fresh 进程，两个进程
  都有效时点值取两者中位数的均值（沿用 §4 规则），只有一个有效时标
  `single-process`。**这只增加证据，不改任何阈值**；rev 进程同样在
  `window --run` 守卫与双 Metal 锁内启动。capture 只做一次（机制证据，不参与判定）。
- **归档**：新建 `~/Agent4Kernel/EngineTailor-research-archive/dlite-proj-gemm-jump-retry-20261118/`，
  不覆盖第 120 轮的原始收据；把原始 ladder 的 `window-ladder.json`、
  `ladder-fwd.json`、`ladder-rev.json` **复制**进来，与 retry 收据一起重算完整
  `summary.json`（原始文件保持原样）。f 的 fwd/rev 两个收据用探针自己的
  `points_from_receipts / aggregate / decide` 重算，结果写进 RESULT 并在归档里保留
  一个 `summary-combined.json` 与生成它的命令。
- **预算**：head ≤ 3 min、capture ≤ 1 min、f 每个方向 ≤ 30 min；合计 ≤ 64 min。
  超预算或窗口被别的 lane 抢走时，按 §8 记录 `skipped`/`PREFLIGHT_FAIL`，不另起
  不知情的重试。

## 1. 本轮不做

- 不重建 ANE 包；不申请 `--allow-new-ane-packages`；不把 ① 的 VOID 写成 KEEP/STOP。
- 不重跑 #524 的整前向网格；不加载 Qwen3.5-4B 模型权重；不读 T7 外置盘。
- 不改 `enginetailor/`、oracle、gate、workload、判据；不改探针的阈值/网格。
- 不把 M4 的结论外推到 M1 Pro / M2；不主张 e2e 收益。

## 2. 现场快照（只读，预注册时刻，2026-11-18 +08 / UTC）

| 项 | 值 | 门槛 | 结论 |
|---|---:|---:|---|
| 磁盘 `/System/Volumes/Data` | 26.3 GiB | ≥ 12 GiB（①）/ ≥ 8 GiB（②） | PASS |
| swap used | 625.3 MiB（总量 2.0 GiB） | < 3 GiB / 运行中 < 8 GB | PASS |
| load1 | 2.19 | < 4.0 | PASS |
| thermal | 0 | 0 | PASS |
| 三把 Metal 锁 | 均无持有者（`--preflight` 读数） | 无 | PASS |
| 物理内存 − 7.02 GiB | 8.98 GiB | ≥ 1 GiB | PASS |
| `~/.cache/enginetailor/clef-ane` | **不存在（0 包）** | ① 的 7168 组要在 | **① VOID 的依据** |

① 的 `--preflight` 已用默认 20 GiB 门跑过：`ok: true`、`failures: []`。同刻
`--dry-run --case-set short5`：`valid: true`、`ready_to_run: false`、
`blocked_by: ["ane_cache_7168"]`，警告原文：

> ANE cache is absent at /Users/haiyan-mini/.cache/enginetailor/clef-ane; a B arm
> will compile packages and the artifact guard will abort unless allowed

## 3. 判定式（写死）

- **①**：`VOID（未测）` —— ANE 缓存缺失且无 owner 豁免，重建会违反 J7。保留只读
  快照与 dry-run 回执；不写 KEEP/STOP，不把短例结果当方向结论。
- **②**：沿用 #533 §7 的三选一。完整 W 取自本轮归档的合并 `summary.json`；
  `f`/`gx` 的 168 点若全部有效，则它们参与 FIXABLE / NOT FIXED 判定；缺任何点
  按 §7 的 PARTIAL 规则报缺失。数值守卫失败或 anchor 漂移 > 3% 的进程按 §8 作废，
  不挑好的那次。
- **结论面**：两条测量都写回 issue #541；②的结论带上「完成了哪些欠账、f/gx 的最优
  W(M=32)、离 85.0 的差距、数值误差、以及是否达到 FIXABLE」。不产生候选任务。

## 4. 预测（写在测量之前，对错都记）

| # | 预测 | 把握 |
|---|---|---|
| 1 | ① 本轮仍为 VOID：ANE 缓存 0 包，且没有豁免；磁盘/swap/锁都不是阻碍 | 高 |
| 2 | head（tied embedding 1.27 GB）在 M ≤ 8 与 M=32 的 GB/s 形态与投影不同，但也会出现 M≥16 的下降；不进判定 | 中 |
| 3 | capture 能列出 H/M=15 与 H/M=16 实际使用的 pipeline 名（gemv_wide vs steel GEMM/split-K），作为机制旁证 | 中 |
| 4 | f/gx 的自写 kernel 在 H/F 上把 GB/s 拉回 90 GB/s 量级，`W(f-prod, 32)` 落在 75–90 ms；若成立则本轮 PARTIAL → **FIXABLE** | 中 |
| 5 | f（grid_x=1）与 gx（grid_x=ceil(M/5)）数值等价，差异只在调度；gx 在高 M 上可能更快 | 中 |
| 6 | 若 f 在某个形状的 max_rel 超过实现 a 的 10 倍，则该实现按 §5 作废，判定退回 PARTIAL/NOT FIXED | 低—中 |

## 附录 C：f 臂的探针 plumbing 修复（2026-11-18T08:38Z，早于任何有效的 f 测量）

本轮第一次 f 臂（08:35:36Z，冻结探针 `e975b9ff…`）在第一个点就失败，驱动却把
`void` 记成空——两个问题都要在重跑前写死：

1. **编译失败（探针缺陷，不是 kernel 算法）**：`custom()` 把 `k, n, m, k, k` 按
   Python int 传给 `mx.fast.metal_kernel`，MLX 把它们绑定成 thread scalar，而 kernel
   源码写的是 `k_in[0]`/`n_out[0]`/…（device buffer 索引），于是
   `Unable to build metal library from source ... subscripted value is not an array`。
   修复：这 5 个标量改为 `mx.array([v], dtype=mx.int32)`，并按 `(k, n, m)` 缓存
   （生产形态也会把常量提出循环，缓存不改变被测 kernel）。**kernel 源码、`nv=5`、
   `kl=16`、`grid_x` 定义、M 网格、7 形状、85.0/110.7 ms 阈值、数值守卫、判定式
   一律不变。**
2. **零点的静默记账洞（驱动缺陷）**：`process_void_reasons` 只看 anchor 漂移和
   returncode，未把「非 capture 臂 0 个测量点」判为作废，于是 08:35 的失败进程
   在 `window-f.json` 里 `void: []`、`points: 0`。修复：非 capture 臂没有
   `points` 时追加 `no measured points`（作废后驱动按 §8 至多重跑一次）。
   08:35 的 `f-fwd.json` 不是 f 的数据，保留在归档但不参与任何判定。

**修复后的诊断（非测量，08:37Z，双 Metal 锁、fresh process）**：H/M=8、H/M=32、
F/M=16、KV/M=16 四个点全部编译通过，与实现 a 的 `rel_vs_a = 0.0`（逐元素相同）。
这只证明 kernel 可用；f/gx 的正式测量仍按 §3/§4 在下方两个 fresh 进程里跑。

本附录和探针修复在 **f 的任何有效测量之前** commit + push；此后不再改。
