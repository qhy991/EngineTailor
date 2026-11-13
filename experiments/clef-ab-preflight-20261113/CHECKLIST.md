# 68.5% A/B 上机前检查清单（#343 第 50 轮）

适用：issue [#343](https://github.com/qhy991/EngineTailor/issues/343)、方向
[#306](https://github.com/qhy991/EngineTailor/issues/306) 的 68.5% ANE share
（`CLEF_ANE_INT8=7168`，ANE 8416 / GPU 3872），注册 timing suite sha256
`16c571a18e24196e7c6af421f7930398f10c97a019d2a0dba4514b5777162e91`。

> **状态：只做上机前准备，不测量、不碰 Metal 锁、不加载模型。**
> 本目录的驱动 `ab68_driver.py` 已参数化并通过 `--dry-run`；`--preflight`
> 在本机 2026-11-13 15:16 +08 的结论是 **磁盘 14.76 GiB < 20 GiB，不能开窗**。
> 第 43 轮 owner 已把 8 例判为「16 GiB 本机不可测、不再重试」；本清单不重开测量，
> 只把下一次 owner 批准窗口所需的前置、判据和中止条件固定下来。

## 1. 当前主机快照（`--preflight`，只读）

| 项 | 值 | 门槛 | 结论 |
|---|---:|---:|---|
| 可用磁盘（`/System/Volumes/Data`） | **14.76 GiB** | ≥ 20 GiB | **FAIL** |
| swap used | **885.6 MiB** | < 3 GiB（严格小于 3072 MiB） | PASS |
| Metal 锁（`lsof` 三个路径） | 0 个持有者 | 空闲 | PASS |
| 1-min load | 1.98 | < 4.0 | PASS |
| thermal pressure | 0 | 0 | PASS |
| 物理内存 − 预期 A 峰值 | 8.98 GiB | ≥ 1 GiB | PASS |
| ANE cache | 32 包 × 95.3 MiB ≈ 2.98 GiB | 见 §4 | **7168 组缺失**（`cache_prepared=false`） |

当前快照只说明「此刻」；开窗前必须重跑：

```bash
python3 experiments/clef-ab-preflight-20261113/ab68_driver.py --preflight
```

退出码：0 = 主机门槛（磁盘/swap/锁/load/thermal/内存余量）可开窗；
3 = 有主机门槛未过。缓存另看 `host.cache_prepared`。`--preflight` 只调用
只读命令（`lsof`/`statvfs`/`sysctl`/`notifyutil`），不取锁、不加载模型、不写输出。

## 2. 开窗门槛（全部满足才允许 `--run`）

| 门槛 | 值 | 原因 |
|---|---:|---|
| 磁盘 | **≥ 20 GiB** | 7168 组若缺失要 +3.5 GiB；且 #43 的 VOID 不是磁盘造成，但 20 GiB 是 owner 本轮明确的门槛 |
| swap used | **< 3 GiB** | 比 #43 的 8 GiB 红线更严；先给 16 GiB 主机留出压缩余量 |
| Metal 锁 | 三个锁文件均无持有者 | 不终止也不抢占别人的 lane |
| 1-min load | < 4.0 | 排除别的构建/渲染把内存和 CPU 打满 |
| thermal | 0 | 热压会改变 ANE/GPU 的相对速度 |
| 内存余量 | 物理内存 − 7.02 GiB ≥ 1 GiB | 预期 A 峰值见 §3 |
| ANE cache | 7168 组存在，或 owner 明确允许新包 | 见 §4 |

> 驱动的 `--run` 会在**创建输出目录之前**再跑一次同样的门槛；当前磁盘不过，
> 所以现在即使误敲 `--run` 也只会退出 3，不会开始测量。
>
> **缓存不是 `--preflight` 退出码的一部分**：它由同一份输出的
> `host.cache_prepared` / `host.ane_cache_note` 报告；`--run` 在创建输出目录前会
> 强制它（未就绪且未加 `--allow-new-ane-packages` 时退出 3）。

## 3. 预计峰值与 swap（来自既有回执，不是承诺）

68.5% 的 4-block 未完成运行（2026-11-11 19:44–20:24，`block-4-B` 缺失）逐例
MLX peak：

| case 集 | A = 5632+1248 | B = 7168+1248 | 峰值来源 |
|---|---:|---:|---|
| 注册 8 例 | **7.02 GiB** | **6.13 GiB** | `inventory-128-en`（3514） |
| 5 短例（367–448） | **6.58 GiB** | **5.65 GiB** | `inventory-008-en`（448） |

- 短例 A 峰值 6.56–6.58 GiB、B 5.63–5.65 GiB；长例是峰值来源，也是 #43 三连
  VOID 的同一形状（`inventory-064` 1873、`inventory-128` 3514）。
- **计时期 swapout 必须为 0**（阈值 1024 页，任一臂超过即 VOID，重跑最多 3 次）。
  #43 的失败是 timed-window 增长 +16,736 / +41,092 / +40,596 页，不是 load 期。
- load / pre-pass 的 swapout 会达到 57k–122k 页（first touch 必然发生），**只记录，
  不作为 VOID 依据**；这是 #305/#43 已经修正过的口径。
- 驱动阈值：MLX peak ≤ **8.0 GiB**，OS `ru_maxrss` ≤ **10.0 GiB**（本 lane 尚未
  实测 OS RSS，首次合法窗口必须把 `process_max_rss_gib` 写进回执）；运行中
  swap used > **8 GiB** 或磁盘 < **8 GiB** 立即硬停。
- 空闲内存不是门槛：macOS 会把大部分 RAM 用于缓存；只看压缩器/swap 和峰值余量。

## 4. ANE cache 前置（本机当前不满足）

68.5% 的 B 臂需要 7168 组（32 个 `mlpackage`）。当前
`~/.cache/enginetailor/clef-ane` 是 **32 包 × 95.3 MiB = 5632 组**（99.9 MB/包），
7168 与 8352 组都已不在（第 43 轮记录为 96 包；当前 32 包，清理/重建的具体原因
没有留在回执里）。

后果：

1. 若直接跑 B 臂，会新建 32 个 7168 包（每包约 113 MiB，合计约 **3.5 GiB**），
   违反 #310 的「不新增 ANE 编译产物」红线；驱动的产物守卫默认会 **中止**。
2. 磁盘 14.76 GiB 再减 3.5 GiB 只剩约 11 GiB，仍然过不了 20 GiB 开窗门槛。
3. 所以下一窗口必须先做其一：
   - **首选**：在 owner 授权的独立准备窗口里预建 7168 组（本身占设备，不能在本
     ticket 的「不碰锁、不测量」范围内做），并保证预建后仍有 ≥20 GiB；
   - 或者 owner 明确豁免产物红线，运行时加 `--allow-new-ane-packages`，并把
     3.5 GiB 计入预算、把新增包记进回执。
4. 驱动的 `--dry-run` 会在 `warnings` 和 `host.ane_cache_note` 里明确写
   「looks like the 5632 group only」。

## 5. 注册 8 例：判据（与 #306 一致，不改）

- 5 个 `AB BA AB BA AB` block 的 aggregate gain **全部 > 0**；
- 5 block 中位 gain > 本机 4 臂 A/A 噪声底；
- 逐 case 臂中位回退 ≤ **3%**（target 的 per-case 门）；
- candidate-vs-shipped probability drift `max|Δp| ≤ 0.035`；
- timed-window swapout 增长 ≤ 1024 页（否则 VOID 重跑，3 次仍脏即停）；
- MLX peak ≤ 8.0 GiB、OS RSS ≤ 10.0 GiB；
- 无新增 ANE 包（除非 owner 豁免）。

全部满足 = **KEEP**（仍不是 landing：注册 gate 仍 `NOT_RUN`，m4 `DATA_ROOT`
缺失，542 请求语义复核未跑；速度不是验收）。任一不满足 = **STOP**；三连 VOID
= 不写 KEEP/STOP，保留回执。

## 6. 最小可测子集：5 个短例（367–448）

若 8 例在本机仍会 VOID，唯一内存安全的补充是注册 suite 里的 5 个 0-511 例：

| id | tokens | 0-511 内 |
|---|---:|---|
| `routing-06-en` | 367 | ✓ |
| `tools-05-zh` | 400 | ✓ |
| `eligibility-01-en` | 405 | ✓ |
| `incidents-06-zh` | 434 | ✓ |
| `inventory-008-en` | 448 | ✓ |

驱动：`--case-set short5`（自动从 suite 选出 `total_tokens ≤ 512` 的 5 例，并校验
恰好 5 例、全部在 0-511）。

### 6.1 判据（只做短例回归，不做方向 KEEP）

- 5 block gain 全 > 0、中位 > 本机 5 例子集的 A/A 地板、逐 case 回退 ≤3%、
  parity `max|Δp| ≤ 0.035`、timed swapout 干净、RSS/磁盘/锁同 §2/§3；
- **任一行不满足**：只能说明短例有回退/测不出，**不能**据此判 68.5% 方向的
  STOP；
- 全部满足：只能说明 0-511 这 5 例没有回退、可能有一点点收益，**不能**据此判
  KEEP，也**不能**替代注册 8 例；W1 保持未决。

### 6.2 为什么它不是「更小的 8 例」

2026-11-11 那次 4-block 未完成运行（同一 7168 候选，内存压力下完成 4/5 block，
**不是干净结果**）给出的短例证据：

| 量 | 值 |
|---|---:|
| 5 短例子集 4-block 中位 gain | **+0.91%** |
| 同子集 4 臂 A/A 地板 | **0.93%** |
| block gains | +0.37% / +1.45% / **−6.32%** / +3.57% |
| 逐 case 最差回退 | `tools-05-zh` **+1.34%**（在 3% 门内） |
| 长例（不在子集） | `inventory-064` −12.86%、`inventory-128` −12.71% |
| 全 8 例中位 | +4.4%（被长例拉动） |

短例的预期效应就在它自己的噪声底附近，而且有一个 block 为负；把 5 短例当
「小号 8 例」会得到 **inconclusive** 的结论。它的正确用途是：**在内存安全的前提下
给短例回退设一条 3% 的护栏**，以及为将来更大内存机器的 8 例保留方向。子集指标
（~1.37 s）与注册 8 例指标（~2.25 s）不可比，报告里不得混用。

## 7. 中止条件与 VOID

**开窗前**（主机门槛看 `--preflight`，任一失败即退出 3，不创建输出；缓存看
`host.cache_prepared`，`--run` 在创建输出目录前强制）：

- 磁盘 < 20 GiB；
- swap used ≥ 3 GiB；
- 三个 Metal 锁任一有持有者；
- load1 ≥ 4.0，或 thermal > 0；
- 物理内存 − 7.02 GiB < 1 GiB；
- 7168 组缺失且未获新包豁免 → `--run` 退出 3（`--preflight` 只报
  `cache_prepared=false`，不改主机退出码）。

**运行中**（驱动硬停；保留回执，不自动重启）：

- 磁盘 < 8 GiB；
- swap used > 8 GiB；
- MLX peak > 8.0 GiB 或 OS RSS > 10.0 GiB；
- 单臂硬超时 **900 s**；日志心跳 **180 s** 无增长（子进程每 90 s 打一行）；
- 整轮 **10800 s**（3 h）deadline；
- 出现新的 ANE 包（未加 `--allow-new-ane-packages`）；
- 另一个 lane 抢锁/启动（不 terminate 别人）。

**VOID**（单臂作废，不是整轮结论）：

- timed-window swapout 增长 > 1024 页；
- 该臂重跑最多 3 次，3 次仍脏即停；不平均、不挑好的那次；
- 作废臂的 receipt 和 log 移到 `<out>/voids/`，不删除。

**三连 VOID**：停止，写「host limit，未测」，**不写 KEEP/STOP**（与 #306 F3 一致）。

## 8. 命令

```bash
cd /Users/haiyan-mini/src/EngineTailor/ab-preflight-687802d65ee5
DRV=experiments/clef-ab-preflight-20261113/ab68_driver.py
PY=/Users/haiyan-mini/Agent4Kernel/clef-m4-ane-env/bin/python
BASE=03f17029c88a64dc1f85364d776617732002a817

# 0) 只读开窗门槛（当前应退出 3：磁盘 14.76 < 20）
python3 "$DRV" --preflight

# 1) 参数/路径校验：不加载模型、不取锁、不创建输出目录
python3 "$DRV" --dry-run --repo . --baseline "$BASE" \
  --out devlocal/ab68-full --case-set registered
python3 "$DRV" --dry-run --repo . --baseline "$BASE" \
  --out devlocal/ab68-short5 --case-set short5

# 2) 测量（只在 owner 批准窗口、磁盘/缓存都就绪后）
#    整个窗口一条外层 lock_run；驱动内层不重复取锁。
python3 -m orchestrate.lock_run \
  --lock /tmp/enginetailor-metal.lock \
  --lock "$HOME/.cache/enginetailor/metal-measure.lock" \
  --lock /tmp/enginetor-metal.lock \
  --acquire-order argument --acquire-timeout 600 -- \
  "$PY" "$DRV" --run --lock-held --repo . --baseline "$BASE" \
  --out devlocal/ab68-full --case-set registered

# 短例子集把最后一行换成 --case-set short5。
```

开窗前把 `--preflight` 的输出贴进 issue/PR 回执；测量后把 `report.json` 的
`verdict / median_gain / max_case_regression / parity.max_abs / void_events` 写回
issue，`RESULT.md` 记录结论。

## 9. 证据与引用

- 驱动：`experiments/clef-ab-preflight-20261113/ab68_driver.py`（`--dry-run` /
  `--preflight` / `--run`），每臂子进程 `arm_child.py`，主机页计数 `common.py`。
- 68.5% 的 4-block 未完成回执与峰值：本机
  `clef-w1-extend-bf858e3dc6c7/devlocal/clef-w1-extend-8352/results/abba7168/`；
  摘要在 `runs/clef-tkeyed-dispatch-20261112/RESULT.md` §3。
- 第 43 轮 host-limit 裁定：issue #310 的 owner 评论（2026-11-12T02:00Z）。
- 方向与判据：#306 F1–F5；A/A/ABBA/parity 口径：#305、#309、#310。
- 注册 suite：`campaigns/clef-flash9b-m1pro-mlx-12h-20261010/bootstrap/timing-suite.json`
  （sha256 `16c571a1…`），8 例 = 上面 5 短例 + `inventory-024-zh` 853 +
  `inventory-064-zh` 1873 + `inventory-128-en` 3514。
- 本轮未跑：任何模型加载、任何 arm、任何 Metal 锁、任何 gate/bench。
