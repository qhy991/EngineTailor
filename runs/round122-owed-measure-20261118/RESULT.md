---
slug: round122-owed-measure-20261118
title: 第 122 轮：补跑欠下的测量——① 68.5% 短例 A/B 记 VOID；② #533 的 head/capture/f/gx 补齐（#541）
kind: 只读测量 + 探针 plumbing 修复；不加载整模型权重、不改 enginetailor/、oracle、gate、workload、判据，不产生候选
device_runs: 5（head fwd/rev、f fwd/rev、capture 1 次；① 0 次）
gate: NOT_RUN（无候选，本轮不主张验收或 e2e 收益）
cell: qwen35-dlite-m4 / clef-flash-9b-m4
issue: '#541'
related: '#486（① 的第 103 轮未测）、#343/#348（① 的判据 J1–J7）、#533/#535（② 的冻结预注册与 ladder）、#540（M≥16 修复的后续单）'
---

# RESULT — 第 122 轮：补跑欠下的测量（#541）

- 预注册：`runs/round122-owed-measure-20261118/META.md`（`754f94b8`，`device_runs: 0`，在本轮任何
  测量之前推送）；f 臂修复的附录 C 在 f 的任何**有效**测量之前推送（`ca7ee590`）。
- 起点 `10a462a7`；本轮分支 `agent/owed-measure-545c6fe20892`。
- 结论先行：① 仍然是 **VOID（未测）**，但这次卡点不是磁盘/swap/锁（全绿），而是 **7168 组 ANE 缓存
  0 包 + 不新增 ANE 产物的 J7 红线**；② 的 head/capture/f 三个欠账窗口已补跑，`f`/`gx` 的 168 点
  两个方向都有效，**gx 把 M=16/20 的加权投影压到 99.5/102.1 ms（比生产 a 快 22–24%）**，但在
  M≥24 回退 27–30%，`W(gx,32)=178.4 ms`，**FIXABLE（85.0 ms）仍未达到**，冻结判定保持 **PARTIAL**。

## 0. 两条欠账的结论

### ① 68.5% A/B 最小子集（短例 367–448）——VOID（未测）

1. **没有跑任何 A/A 臂、没有跑 A/B block、B 臂一次都没起**；没有加载模型、没有取 Metal 锁、
   没有建 ANE 包。
2. **这次主机门槛全绿**（与 #486 时不同）：磁盘 26.33 GiB ≥ 20 GiB、swap used 625.3 MiB
   < 3 GiB、三把锁无持有者、load1 2.42 < 4.0、thermal 0、内存余量 8.98 GiB。
3. **决定性约束是 ANE 缓存 + J7**：`~/.cache/enginetailor/clef-ane` **不存在（0 包）**；
   5632/7168 两组都要重建（合计 ~6.52 GiB），而 #343 §6.1 / #348 §2 的 **J7 = 新增 ANE 包 0**
   是这条 A/B 自己的冻结判据（#486 已确认它需要 owner 豁免，本轮 #541 没有给）。
   `--dry-run --case-set short5` 因此给出
   `valid: true, ready_to_run: false, blocked_by: ["ane_cache_7168"]`，规划本身合法（5 例 × 14 臂，
   baseline `03f17029`，candidate `10a462a7`）。
4. **不把「重建后能跑」当结论**：即使磁盘够、重建成功，J7 仍然失败，按冻结判据本来就不能产出
   KEEP/STOP；owner 的「硬件约束导致 VOID 就记录并跳过」在这里按 host/artifact 约束处理。
5. **短例结论不变**：short5 只作 3% 回退护栏，不判 68.5% 方向，也不替代注册 8 例；注册 8 例的
   内存墙（`inventory-128-en`，~7.02 GiB 峰值）仍需 32 GiB 级主机或 owner 修订验收矩阵。

### ② #533 的 M 跳变验证——head/capture/f/gx 补齐

**已付费的 ladder 结论不重测**：跳变边界是 **M = 15→16**（加权投影 89.1 → 128.0 ms，+44%），
另有 M=12→13 的 +12% 台阶；机制是 MLX 0.32.3 的 `gemv_wide` 只在 `passes=(M+4)/5 ≤ 3`（M≤15）
启用。本轮把第 120 轮 `PREFLIGHT_FAIL` 的 head/capture/f 补上：

| 欠账 | 本轮结果 | 对判定的作用 |
|---|---|---|
| **head**（tied embedding，1.27 GB） | fwd+rev 两个 fresh 进程，12 点 ×2，anchor 漂移 0.34% / 0.10%；M=1/4 约 98–100 GB/s，M=8 77.6，M=12 56.8，M=13–15 约 52，M=16+ 约 58 | **不进判定**；它证明「M≥16 一定更慢」不是普适的——HEAD 没有 15→16 台阶 |
| **capture**（机制旁证） | **不可用**：`metal::start_capture: Failed to start: Capture layer is not inserted`（M=15/16 两次都失败），没有 trace 文件 | 预注册写明捕获失败不影响任何判定；机制仍由第 120 轮的源码 + 边界证据支撑 |
| **f**（`grid_x=1`） | fwd+rev，168 点 ×2，0 error，42/42 数值守卫有效；`W(f,8)=111.8`、`W(f,16)=197.3`、`W(f,32)=327.8` | 比生产 a 慢得多（M=12 +98.8%，M=32 +138.3%），**不是修复** |
| **gx**（`grid_x=ceil(M/5)`） | fwd+rev，168 点 ×2，0 error；`W(gx,8)=76.0`、`W(gx,16)=99.5`、`W(gx,20)=102.1`、`W(gx,24)=171.9`、`W(gx,32)=178.4` | **M=16/20 比 a 快 22–24%，M≤15 与 a 持平（−8.5%…+1.8%），M≥24 慢 26.5–29.7%**；`W(32)` 仍 > 85，FIXABLE 不成立 |

**gx 的收益是形状特异的、机制可读的**：M=16/20 的收益全部来自 **H/Q/Z**（K<N，生产在 M≥16
落到 steel GEMM 的形状）：

| 形状 | M=16 a → gx | M=20 a → gx | 读法 |
|---|---:|---:|---|
| H (2560→9216) | 59.33 → 41.60（**−29.9%**） | 59.78 → 40.34（**−32.5%**） | 主要收益 |
| Q (2560→8192) | 26.31 → 18.27（**−30.5%**） | 26.47 → 18.72（**−29.3%**） | 主要收益 |
| Z (2560→4096) | 10.54 → 6.85（**−35.0%**） | 10.57 → 6.95（**−34.2%**） | 主要收益 |
| O (4096→2560) | 9.47 → 9.12（−3.6%） | 11.19 → 9.58（−14.3%） | 小收益 |
| F (9216→2560) | 19.67 → 21.11（+7.3%） | 23.04 → 23.94（+3.9%） | 略差 |
| KV / AB | +0.7% / −8.9% | −13.0% / −12.4% | 权重小，噪声级 |

**M≥24 的回退也是机制可读的**：`gx = ceil(M/5)` 让每个 input-row chunk 由一个 x-threadgroup
处理，而每个 threadgroup 都要把**自己的那部分权重行重新读一遍**，所以权重流量随 `gx` 增加；
M=24（gx=5）起，H 的 59.8→70.6 ms、F 的 24.1→38.4 ms、Q 的 26.5→31.6 ms 同时出现台阶式上升，
到 M=32 时 gx 的 178.4 ms 已比 a 的 137.6 ms 慢 29.7%。这与「gx 用并行度换权重重读」的预期一致，
不是某一形状的异常点。

**判定（冻结，不改）**：

- 冻结 `--summarize`：**PARTIAL**，最好实现仍是 **c4 = 107.76 ms**（差 85.0 线 22.76 ms）；
  `complete` 含 a/c4/b/c1/c2/c3/d8/d32/f/gx，缺完整网格的只有 **e（MLX 0.32.4，未测）**。
- **f / gx / f-prod / gx-prod 都不 FIXABLE**：`W(32)` 分别 327.8 / 178.4 / 327.8 / 178.4 ms；
  gx-prod 的 M≤8 守卫通过（M=4 +1.8%、M=8 −1.0%），但 32 行这一档离 85.0 太远。
- **对 #540 的可搬事实**：M=15→16 的台阶有可控旋钮——gx 在 16–20 行把它收回（−22–24%）；
  但 24–32 行的代价是权重重读。若下一轮做**按 M 的分派**（M≤15 用 a、16–20 用 gx、24+ 用 c4），
  32 行仍然是 c4 的 107.8 ms > 85.0，**这个方向本身不足以把 FIXABLE 打开**；要过 85 线还需要
  在 24–32 行再找一个有独立证据的机制（不是本轮范围）。
- **e 仍未测**：0.32.4 的隔离 venv 不存在；第 120 轮已记录源码级判据（M4 非 NAX 路径与 0.32.3
  相同，`gemv.h` 逐字节相同），本轮不重新开这个口子。

## 1. 请求与预注册

owner 在 [#541](https://github.com/qhy991/EngineTailor-internal/issues/541)：

> 第 122 轮：磁盘 27GiB、锁空闲、swap 低，是干净窗口。优先跑欠下的测量：① 68.5% A/B 最小子集
> （短例 367-448）；② 120 轮那个 M=12→16 GEMM 跳变的验证。若硬件约束导致 VOID 就记录并跳过。
> 守红线（独占、fresh process、反序复跑、swap>8GB 停）。结论写回本 issue。

预注册 `META.md` 的要点（测后未改）：① 沿用 #343 §6.1 / #348 §2 的 J1–J7；② 沿用
`runs/dlite-proj-gemm-jump-20261118/META.md` 的 §2–§8 与附记 A/B；只补 head/capture/f，不重测
ladder；f 额外加一个 rev fresh 进程以满足 owner 的「反序复跑」红线（只增加证据，不改阈值）。
f 第一次尝试因探针 plumbing 失败，修复以**附录 C** 在有效测量之前推送（见 §7）。

## 2. 运行环境与窗口

| 项 | 值 |
|---|---|
| 主机 | `haiyan-Mac-mini.local`（Apple M4 10 核 GPU，16 GiB，macOS 27.0.1，build 26A434） |
| 环境 | `/Users/haiyan-mini/Agent4Kernel/clef-m4-env`（MLX **0.32.3**、mlx-lm 0.32.0、CPython 3.12.10）；未安装、未修改 |
| 分支/提交 | `agent/owed-measure-545c6fe20892`；head 测量在 `754f94b8`，f 测量在 `ca7ee590`（附录 C 之后） |
| 锁 | 每条外层 `orchestrate/lock_run.py`（`~/.cache/enginetailor/metal-measure.lock` + `/tmp/enginetailor-metal.lock`，`--acquire-order argument --acquire-timeout 600`，独占） |
| 守卫 | 每个测量进程一条 `python -m enginetailor.models.qwen35_dlite.window --run --timeout 1200 --rss-cap-mb 2048 --swap-growth-cap-mb 512 --disk-min-gb 8` |
| 预检 | 每个窗口 `window.preflight`：磁盘 ≥ 8 GiB、swap < 3000 MB、load1 < 4、thermal 0；head/f/capture 全部 `ok: true`、`failures: []` |
| 资源 | f 进程 max sampled RSS **58.17 MB**、`ru_maxrss` 59.09 MB、MLX peak 827.3 MB；swap used 625.31→625.31 MB（growth 0）；thermal 0；磁盘最低 26.29 GiB |
| 锚点 | H/M=8/a：head fwd 0.335% / rev 0.102%；f fwd 0.670% / rev 0.557%（阈值 3%） |

窗口（UTC，均在本轮 `META` / 附录 C 推送之后）：

| 窗口 | 时间 | 进程 | 点数 | 结果 |
|---|---|---:|---:|---|
| head | 08:35:06–08:35:27 | head-fwd, head-rev | 12 + 12 | OK |
| capture | 08:35:27–08:35:28 | capture | 0 | 捕获层不可用（§6） |
| f 第一次 | 08:35:36–08:35:39 | f-fwd | 0 | **失败**：标量输入 plumbing（§7），保留为 `failed-scalars/`，不作数据 |
| f fwd | 08:37:07–08:39:01 | f-fwd | 168 | OK |
| f rev | 08:39:15–08:41:11 | f-rev | 168 | OK |

## 3. head（tied embedding，1.27 GB）——不进判定

同一 M 网格、实现 a、1 次调用/rep、fwd/rev 均值；floor = 1271.40 MB ÷ 96.7 GB/s = **13.15 ms**。

| M | chain ms | GB/s | floor× |
|---:|---:|---:|---:|
| 1 | 12.91 | 98.5 | 0.98 |
| 4 | 12.75 | 99.7 | 0.97 |
| 8 | 16.39 | 77.6 | 1.25 |
| 10 | 17.24 | 73.8 | 1.31 |
| 12 | 22.40 | 56.8 | 1.70 |
| 13 | 24.35 | 52.2 | 1.85 |
| 14 | 24.32 | 52.3 | 1.85 |
| 15 | 24.30 | 52.3 | 1.85 |
| 16 | 21.85 | 58.2 | 1.66 |
| 20 | 21.92 | 58.0 | 1.67 |
| 24 | 21.98 | 57.8 | 1.67 |
| 32 | 22.04 | 57.7 | 1.68 |

读法：HEAD（K=2560 ≪ N=248320）在 M=1/4 已达带宽地板，M=8 起逐步下降，**最低在 M=12–15**，
M≥16 反而略好；**没有 15→16 的台阶**。所以第 120 轮的 44% 台阶不是「M≥16 的普遍规律」，而是
7 个层内投影形状（尤其 H/Q/Z）在 steel GEMM 上的形状效应。HEAD 不进 §7 判定（预注册如此）。

## 4. 投影的 f / gx（168 点 × 2 方向）

点值 = fwd/rev 两进程中位数的均值（§4）；168 点全部有效，`errors = []`，42/42 数值守卫有效。
表中为加权投影合计 `W(i, M)`（7 形状，7.138 GB，ms/前向）：

| M | a（生产） | c4（原最好） | f（grid_x=1） | gx（grid_x=ceil(M/5)） | gx vs a |
|---:|---:|---:|---:|---:|---:|
| 1 | 77.5 | 78.6 | 76.7 | 75.7 | −2.3% |
| 4 | 75.8 | 95.1 | 77.8 | 77.2 | +1.8% |
| 8 | 76.8 | 96.1 | 111.8 | 76.0 | −1.0% |
| 10 | 78.2 | 98.4 | 111.8 | 76.8 | −1.8% |
| 12 | 78.2 | 97.5 | 155.5 | 79.5 | +1.6% |
| 13 | 87.3 | 98.0 | 154.4 | 80.5 | −7.8% |
| 14 | 88.1 | 98.9 | 154.4 | 80.9 | −8.1% |
| 15 | 89.1 | 100.0 | 154.4 | 81.5 | −8.5% |
| **16** | **128.0** | 100.5 | 197.3 | **99.5** | **−22.2%** |
| **20** | **133.9** | 107.5 | 196.7 | **102.1** | **−23.8%** |
| 24 | 135.9 | 108.5 | 239.5 | 171.9 | +26.5% |
| 32 | 137.6 | **107.8** | 327.8 | 178.4 | +29.7% |

- **f 与 gx 的数值都与生产逐元素相同**：42 个 (形状, M∈{8,16,32}) 点里，f/gx 的
  `max_rel` 与实现 a 的 `max_rel` 比值全部 **1.00**（例如 H/M=16 两者都是 2.516e-03），
  远低于 10× 守卫；不是「快了但算错」。
- **f 不可用**：`grid_x=1` 让一个 threadgroup 串行走完所有 chunk，M=12 起就比 a 慢近一倍，
  M=32 是 a 的 2.38 倍；它只在 M=1/4 与 a 同级。
- **gx 的适用区间是 16–20 行**：收益来自 H/Q/Z（§0 表）；M≤15 与 a 持平或略好；M=24/32
  因每 threadgroup 重读权重而变差。**gx-prod（M=1 用 a、M≥4 用 gx）的 W(32) 仍是 178.4 ms**。
- fwd/rev 稳定性：f 的加权 W 差 0.2–1.3%，gx 的加权 W 差 0.6–4.5%；逐点有 34/168 个点
  被 `>5%` 标记（集中在 O/KV/AB/Z 的毫秒级小形状和 gx 的 H/Z），但**加权结论不受影响**
  （gx M=16 的 H 单形状 fwd/rev 是 39.58/43.62 ms，两者都远低于 a 的 59.33 ms）。

## 5. 与 #524 对账（冻结）

| M | W(a) 本轮 | #524 目标 | 偏差 | 结论 |
|---:|---:|---:|---:|---|
| 8 | 76.75 ms | 76.1 ms | **+0.85%** | 在 ±15% 内 |
| 32 | 137.57 ms | 131.35 ms | **+4.74%** | 在 ±15% 内 |

与第 120 轮记录的 +0.85% / +4.7% 一致；单层孤立计时复现了生产现象。

## 6. capture：不可用（不影响判定）

`capture.json` 的两个点都是：

```
RuntimeError: [metal::start_capture] Failed to start: Capture layer is not inserted.
```

M=15 与 M=16 各一次，`capture/` 目录为空，没有 `.gputrace`。预注册 §3 写明捕获失败不影响任何
判定；第 120 轮的机制证据仍是「源码 `gemv_wide_config` + 实测 15→16 边界」，本轮没有新的
pipeline 名证据。

## 7. 过程记录：f 臂的 plumbing 失败与修复（附录 C）

第一次 f 运行（08:35:36Z，探针 blob `e975b9ff…`）在第一个点就失败：

```
[metal::Device] Unable to build metal library from source
... error: subscripted value is not an array, pointer, or vector
    const int in_vec_size = k_in[0];
```

原因：`custom()` 把 `k, n, m, k, k` 按 Python int 传给 `mx.fast.metal_kernel`，MLX 绑定为
thread scalar，而 kernel 源码按 device buffer 索引。修复：5 个标量改为
`mx.array([v], dtype=mx.int32)` 并按 `(k, n, m)` 缓存；**kernel 源码、`nv=5`、`kl=16`、
`grid_x` 定义、M 网格、阈值、判据全部不变**。修复后的非测量诊断（08:37Z，双锁、fresh process）
在 H/M=8、H/M=32、F/M=16、KV/M=16 上与实现 a 的 `rel_vs_a = 0.0`，随后才跑正式 168×2 点。

同时补了一个**测量完整性**的洞：`process_void_reasons` 原先不把「非 capture 臂 0 个测量点」
判为作废，08:35 的失败进程在 `window-f.json` 里是 `void: [] / points: 0`。修复后这种进程
会记 `no measured points` 并触发至多一次重跑。失败证据保留在
`failed-scalars/{window-f-failed-scalars.json,f-fwd-failed-scalars.json,f-fwd-failed-scalars.stderr.log}`，
**不参与任何聚合**（重跑前已从 `window-*.json` 的扫描范围移出）。

## 8. 判定与边界

- **①**：`VOID（未测）`。不写 KEEP/STOP；短例只能作 3% 回退护栏。
- **②**：冻结判定 **PARTIAL**（最好 c4 107.76 ms，差 22.76 ms 到 85.0；缺 e 的完整网格）。
  f/gx/f-prod/gx-prod 都不 FIXABLE；gx 的 16–20 行收益是**本轮新测到的、可复现的**，但它
  不改变 32 行的结论。
- **不是**候选、**不是** e2e、**不是**对 #524 整前向网格的重测；不把 M4 结论外推到 M1 Pro/M2。
- **对 #540 的交接**：gx 给出了「按 M 分派」的具体形状级收益与代价；若 #540 继续，32 行仍需
  另一个独立机制，且 `W(32) ≤ 85` 的 FIXABLE 线仍未打开。

## 8.1 本轮检查（CPU-only，除 §2 的设备窗口外）

| 检查 | 命令 | 结果 |
|---|---|---|
| 探针单测 | `python3 -m unittest tests.test_dlite_proj_gemm_jump` | **Ran 44 tests, OK** |
| 探针 CPU selftest | `clef-m4-env/bin/python probe/dlite_proj_gemm_jump.py --selftest` | `ok: true`（CPU device 路径） |
| 全仓 smoke | `TORCH_COMPILE_DISABLE=1 enginetailor-mac-venv/bin/python -m enginetailor.smoke` | **SMOKE PASS** |
| 冻结汇总 | `probe/dlite_proj_gemm_jump.py --summarize --archive <retry>` | `verdict PARTIAL, c4 107.76` |
| 合并分析 | `analyze_combined.py` | 852 点、426 个 numeric、0 invalid |

（`clef-m4-env` 没有 torch，smoke 用 `enginetailor-mac-venv`；两者都不含本轮之外的包改动。）

## 9. 证据（归档在 mini 上，不进 Git）

根目录 `~/Agent4Kernel/EngineTailor-research-archive/dlite-proj-gemm-jump-retry-20261118/`
（原第 120 轮目录 `dlite-proj-gemm-jump-20261118/` 未被覆盖；ladder 三个文件是**复制**进来的）：

| 文件 | sha256 | 内容 |
|---|---|---|
| `window-head.json` | `588e55027b3114743d6e4727a8b5cb9f2cfde77b175f2a70424f12390f9d174c` | head 驱动（preflight, 两进程, void=[]） |
| `head-fwd.json` / `head-rev.json` | `9c2e62dd…` / `007cec41…` | 12 点 ×2、anchor、numeric |
| `window-capture.json` | `3c702cb2…` | capture 驱动（OK，0 点） |
| `capture.json` | `47e8d5a9…` | 两次 `start_capture` 失败 |
| `window-f.json` | `cb8d5699…` | f 驱动（OK，168 点，void=[]） |
| `f-fwd.json` | `8e0480d5…` | 168 点，fwd，0 error |
| `f-rev.json` | `1a9c3547…` | 168 点，rev，0 error |
| `summary.json` | `972a9536…` | 冻结 `--summarize`（ladder+head+capture+f-fwd） |
| `summary-combined.json` | `fb5d0d16…` | 合并 fwd+rev 的完整分析（852 点，426 numeric） |
| `analyze_combined.py` | `4ad33022…` | 合并分析脚本（复用探针函数） |
| `failed-scalars/*` | 见 `shasum` | 08:35 失败证据，不聚合 |

① 的只读证据在 `~/Agent4Kernel/EngineTailor-research-archive/round122-owed-measure-20261118/`：
`ab68-preflight.json`（`9dc56328…`，`ok: true`、`failures: []`）、
`ab68-dryrun-short5.json`（`66ad41b8…`，`blocked_by: ["ane_cache_7168"]`）。

复算：

```bash
/Users/haiyan-mini/Agent4Kernel/clef-m4-env/bin/python probe/dlite_proj_gemm_jump.py \
  --summarize --archive ~/Agent4Kernel/EngineTailor-research-archive/dlite-proj-gemm-jump-retry-20261118
python3 ~/Agent4Kernel/EngineTailor-research-archive/dlite-proj-gemm-jump-retry-20261118/analyze_combined.py
```

## 10. 本轮不做什么

- 不重建 ANE 包、不申请 `--allow-new-ane-packages`；不把 ① 的 VOID 写成 KEEP/STOP。
- 不重测 ladder、不加载 Qwen3.5-4B 权重、不读 T7、不跑整前向网格、不主张 e2e。
- 不改 oracle/gate/workload/判据；不把 gx 的 16–20 行收益当成 32 行的修复。
