---
slug: dlite-proj-gemm-knobs-20261118
title: 第 122 轮：M≥16 投影的 44% 落差——可控旋钮清单与一次预注册的修复测量（#540）
kind: 预注册 + 只读设备探针；不加载模型权重，不改 `enginetailor/`、oracle、gate、workload、判据，不产生候选
device_runs: 0
gate: NOT_RUN（无候选；本单只测算子级，不下 e2e 结论）
cell: qwen35-dlite-m4
issue: '#540'
related: '#533 / PR #535（跳变定位到 M=15→16，机制 = gemv_wide 的 passes ≤ 3）；#524（形状网格）；#488（96.7 GB/s / 3.6266 TFLOP/s 天花板）'
---

# PLAN：M≥16 投影的可控旋钮（预注册）

**本文件在任何设备运行之前 commit + push，`device_runs: 0`。测量之后不改本文。**
探针与 CPU 测试与本文同一次 commit 推送；设备上测量的探针就是这一版（`probe/dlite_proj_gemm_jump.py`，
本轮新增 `--arm knobs`，`--plan` 可见 343 点/进程）。测量写进同目录 `RESULT.md`。

## 0. 已付费的事实与本轮缺口

#533 / PR #535 已测（M4，MLX 0.32.3，`~/Agent4Kernel/clef-m4-env`）：

| 事实 | 数 |
|---|---|
| 生产路径 `nn.Linear` 的加权投影 W(M) | M≤8 76–78 ms；M=12 78.2；M=13/14/15 87.3/88.1/89.1；**M=16 128.0；M=32 137.6** |
| 跳变 | M=15→16 **+44%**，另有 M=12→13 的 +12% 小台阶 |
| 机制（源码 + 边界一致） | MLX 0.32.3 `gemv_wide` 只在 `passes=(M+4)/5 ≤ 3`（M≤15）启用；M≥16 落到 steel GEMM / SIMD split-K（47–61 GB/s，gemv_wide 94） |
| 阶梯最好臂 | c4 转置方向 `(w @ x.T).T`：M=16 100.5 ms，M=32 107.8 ms；但 M≤8 96.1 ms（比 a 的 76.8 慢 25%） |
| 未测 | (f)/(gx) 自定义 `mx.fast.metal_kernel`（`gemv_wide` 移植）与 HEAD：上一轮因 Metal 锁被另一条 lane 占用而未跑 |
| 判定 | PARTIAL（85.0 ms FIXABLE 线，差 22.8 ms） |

本轮只回答一个问题：**M≥16 的 44% 落差，有没有一个我们可控的旋钮把它压下去？** 只测算子级，e2e 留给下一轮。
不重跑 #524 的整前向网格，不重测已测阶梯上的其它组合。

## 1. 本轮要产出的三件事（对应 #540 的判据）

1. **Part A：可控旋钮清单**（零设备，读安装版本源码）：逐条写可行性、代价和是否触红线；
2. **Part B：一次预注册的算子级测量**（本文 §3–§5），至多两个最有希望的臂；
3. **Part C：三选一结论**：
   - **「找到可控旋钮 X：M=16 从 128.0 → Y ms（Z%），对 M≤8 无影响」** → 下一轮做 e2e；
   - **「MLX 不暴露 kernel 选择：唯一路径是自定义 Metal kernel」** → 给出**上界**（理想 kernel 能到多少）
     和本轮实测的 f/gx 值；
   - **「全部不可行」** → 明确关闭这条方向。

## 2. 候选旋钮（Part A 的清单；源码结论写 RESULT §1，零设备）

| id | 旋钮 | 预期处置 |
|---|---|---|
| K1 | MLX 0.32.3 的显式 kernel 选择（`mx.matmul` 之外的 API / 环境变量 / 编译标志） | 读安装版本的 Python API 与 C++ dispatch 后判定；不改 MLX 源码、不重编 MLX |
| K2 | `passes` 的来源及输入/权重布局能否让它“以为 M≤15” | `gemv_wide_config` 的 M 是输出行数，batch 合并后仍等于总行数；布局只能关掉 `b_transposed` 前置条件（更差） |
| K3 | 行填充 / 拆分：M=16 拆成 15+1（或 8+8） | 每改一次调用就重读一遍 7.14 GB 权重：代价 = W(15)+W(1)；本单用 `s15` 实测 M=16 的代价 |
| K4 | 调用方按 M 切换：M≤15 用生产路径，M≥16 用 c4 | **可切换、不改 MLX**；`ms` 臂直接测这个复合 |
| K5 | 自定义 `gemv_wide` 移植（`mx.fast.metal_kernel`，grid_x=1 / grid_x=passes） | **唯一可能摸到 85 ms 线的路径**；`f`/`gx` 臂就是上一轮预注册但没跑的内核 |
| K6 | 换 MLX 版本 / 打开 NAX | 0.32.4 在 M4 上无差异（上一轮源码级判据）；NAX 需 arch gen≥17，M4 是 g16 |
| K7 | 量化权重 / 改 dtype / 改语义 | **红线**：不在本单，改语义或数值契约 |

**红线（写死）：** 不改 MLX 源码、不重编 MLX、不装/改共享 venv；不改 oracle/gate/`enginetailor/`；
不产生候选、不主张 e2e 收益；M4 的结论不外推到 M1 Pro / M2。

## 3. 测量臂（写死）

沿用 #533 的形状清点（`probe/dlite_proj_gemm_jump.py` 的 `frozen_shapes()`）与计时单元
（每个形状一次前向的全部 C 次调用串成一条链，一次 `mx.eval`；5 次热身 + 30 次计时；中位数），
本轮新增 `--arm knobs`：

| impl | 定义 | M 点 |
|---|---|---|
| `a` | 生产 `nn.Linear`（`x @ w.T`，bf16） | 1, 4, 8, 12, 15, 16, 20, 32 |
| `c4` | `mx.contiguous((w @ x.T).T)` | 同上 |
| `ms` | M 开关：M≤15 调 `a`，M≥16 调 `c4` | 同上 |
| `f` | #533 预注册的 `gemv_wide` 移植，`nv=5`、`kl=16`、`grid_x=1` | 完整 M 网格 1,4,8,10,12,13,14,15,16,20,24,32 |
| `gx` | 同一内核源码，`grid_x=ceil(M/5)` | 同上 |
| `s15` | M=16 拆成一次 15 行 + 一次 1 行（两个完整权重流） | 仅 16 |

每进程 343 点 × 7 形状。方向两遍：`fwd`（上表顺序）与 `rev`（全序反转），点值取两个有效进程的中位数均值；
两个方向相差 > 5% 标 `unstable` 并报两个值。只有一个有效进程时用该值并标 `single-process`（判定仍成立，
但 RESULT 必须写明）。锚点 `(H, M=8, a)` 在进程首尾各测一次，漂移 > 3% ⟹ 进程作废、最多重跑一次。

**复合臂**（不额外占设备时间，由已测点合成）：

- `f-prod`：M=1 用 `a`，M≥4 用 `f`（#533 附记 A 的生产形态）；
- `gx-prod`：M=1 用 `a`，M≥4 用 `gx`；
- `f-sw` / `gx-sw`：M≤15 用 `a`，M≥16 用 `f`/`gx`（本单的“可切换”形态；若 f/gx 在 M≤8 有污染，这个形态仍可纯赢）。

**HEAD 不测**（它不进投影 W，本单也不判它）。

## 4. 指标（写死）

- `W(i, M) = Σ_{s∈{H,F,Q,O,Z,KV,AB}} chain_ms(s, M, i)`，单位 ms/前向，只含 7.138 GB 的 32 层投影；
- 下限：M=16 时仍是带宽下限 **73.82 ms**（7.138 GB ÷ 96.7 GB/s；算力下限 31.5 ms，不绑定）；
- 对账（先看对账再下结论）：`W(a,8)` 对 **76.1 ms**、`W(a,16)` 对 **128.0 ms**（#533 同主机同环境），
  允许 **±15%**；超出则 RESULT 必须先写“本轮没有复现上一轮的基线”，逐条说明，再执行 §5 的判定。

## 5. 判定式（写死，此后不改）

阈值：**110.0 ms**（本轮最低有用线，约比 128.0 低 14%）与 **85.0 ms**（#533 的 FIXABLE 线 = 1.15×73.82）。
污染规则：`W(i,8) ≤ 1.05 × W(a,8)`；复合臂按它在 M=8 实际使用的实现算（`ms`/`f-sw`/`gx-sw` 在 M=8 用 `a`）。
数值守卫沿用 #533 §5：每个形状在 M∈{8,16,32}（`s15` 仅 16）与 fp32 oracle 比，
`max_rel ≤ 10 × max_rel(a)` 且输出有限。

- **KNOB-STRONG**：存在臂 i 使 `W(i,16) ≤ 85.0` **且** `W(i,32) ≤ 85.0`，且污染规则与数值守卫全过；
- **KNOB-AT-LEAST**：存在臂 i 使 `W(i,16) ≤ 110.0`，且污染规则与数值守卫全过；
- **PARTIAL**：某个臂 `W(i,16) < W(a,16)` 但不满足上面任一条（含“只赢 M≥16、但 M≤8 被拖慢且没有可切换形态”的臂）；
- **NO KNOB**：没有任何臂 `W(i,16) ≤ 110.0`（含数值/污染不达标）。

优先级 STRONG > AT-LEAST > PARTIAL > NO KNOB。报告每个臂的 `W(16)`、`W(32)`、`W(8)`、污染比、
数值最大 `max_rel`、离 85.0 的差；并单独报 `s15` 的实测代价（Part A 第 3 条）。

## 6. 设备运行卫生与预算（写死）

- **锁**：每次启动一条外层 `orchestrate/lock_run.py`，两把锁
  （`~/.cache/enginetailor/metal-measure.lock`、`/tmp/enginetailor-metal.lock`）独占，
  `--acquire-order argument --acquire-timeout 600`；不在 `lock_run` 里再套 `lock_run`。
- **守卫**：每个测量进程一条 `python -m enginetailor.models.qwen35_dlite.window --run --label … --timeout 1200
  --rss-cap-mb 2048 --swap-growth-cap-mb 512 --disk-min-gb 8 --log-dir <archive>/guard -- <cmd>`
  （由探针的 `--window` 驱动自动调用）。
- **预检**：swap used < 3000 MB、磁盘 ≥ 8 GB、thermal 0、1 分钟 load < 4；失败则本窗口不测、5 分钟后重试一次。
- **预算**：`knobs` 臂合计 **≤ 20 min**（两个方向 + 数值点），超过则按 `a → c4 → ms → f → gx → s15` 的优先级
  跳过剩余点并记录 `skipped`；不为好看的数字重跑。
- **内核首次上机**：f/gx 是上一轮写好的内核在**本轮第一次**上机。若它因机械错误（编译失败、索引/守卫错误）
  不能跑或数值无效，允许只修机械错误：把 diff 与新的文件 blob 作为**日期附记**先 commit + push，再做确认测量；
  不允许根据性能改几何（`nv`、`kl`、`grid_x` 的取值）——那属于下一轮的新预注册。
  若 f/gx 仍失败，`a/c4/ms/s15` 照常测完，RESULT 把 f/gx 记为“不可用”，不把它算进判定。
- **不读 T7、不加载权重**：探针只从冻结的 `text_config` 派生形状（`--check-config` 只在准备阶段跑一次 CPU）。
- **不改共享 venv**：测量用 `~/Agent4Kernel/clef-m4-env`（MLX 0.32.3 / mlx-lm 0.32.0）。

## 7. 预测（写在测量之前，对错都记）

| # | 预测 | 把握 |
|---|---|---|
| P1 | MLX 0.32.3 没有 matmul kernel 选择 API；`passes` 由输出行数 M 决定，布局无法让 16 行“变成 15” | 高 |
| P2 | `s15` 在 M=16 约 **160–175 ms**（两个权重流），比 a 的 128 慢，不是可行旋钮 | 高 |
| P3 | `ms` 在 M=16 约 **100–106 ms**（= c4），M≤8 与 a 相同 → **AT-LEAST**，但到不了 85 | 中高 |
| P4 | `f`（grid_x=1）在 M=16 落在 **85–110 ms**；若行块真的驻留缓存，可能接近 85 | 中 |
| P5 | `f` 在 M=32 落在 **80–100 ms**；若行块重读回 DRAM，会 >110 | 中 |
| P6 | `gx` 在 M=16/32 比 `f` 慢（并行度高、行块经 L2 广播），但可能仍好于 steel GEMM | 中 |

## 8. 不做什么

- 不加载模型权重、不建 target/engine、不跑整前向网格、不读 T7。
- 不改 `enginetailor/`、oracle、gate、workload、判据；不产生候选，不主张 e2e。
- 不改 MLX 源码或重编 MLX；不装/改共享 venv；不量化、不改 dtype、不改语义。
- 不把 M4 的结论外推到 M1 Pro / M2；不重判 #524 的 D1–D4。

## 9. Receipt 与复算

原始数据在 mini 的 `~/Agent4Kernel/EngineTailor-research-archive/dlite-proj-gemm-knobs-20261118/`：
`window-knobs.json`（驱动：commit、dirty、预检、每个子进程的 window receipt、作废原因、跳过点）、
`guard/<label>.{stdout.log,stderr.log,heartbeat.jsonl}`、`knobs-{fwd,rev}.json`（点表、数值守卫、锚点）、
`summary.json`（`--summarize` 从进程 receipt 重算，含 `knob_verdict`）、`launch.txt`。
RESULT 引用每个文件的 sha256。

```bash
python3 probe/dlite_proj_gemm_jump.py --arm knobs          # 计划，无 MLX、无设备
python3 probe/dlite_proj_gemm_jump.py --selftest           # 只走 CPU device 的代码路径
python3 -m unittest tests.test_dlite_proj_gemm_jump        # CPU 测试
python3 orchestrate/lock_run.py --lock ~/.cache/enginetailor/metal-measure.lock \
    --lock /tmp/enginetailor-metal.lock --acquire-order argument --acquire-timeout 600 -- \
  ~/Agent4Kernel/clef-m4-env/bin/python probe/dlite_proj_gemm_jump.py \
    --window --execute --arm knobs --python ~/Agent4Kernel/clef-m4-env/bin/python \
    --archive ~/Agent4Kernel/EngineTailor-research-archive/dlite-proj-gemm-knobs-20261118
python3 probe/dlite_proj_gemm_jump.py --summarize \
    --archive ~/Agent4Kernel/EngineTailor-research-archive/dlite-proj-gemm-knobs-20261118
```

## 10. 附记 A（2026-11-18T08:12Z，早于确认测量）：自定义内核的机械编译错误

首次窗口（commit `0221a1fa`，probe blob `715f2a7a…`）于 08:10:00–08:11:34Z 跑完 fwd：`a/c4/ms/s15`
共 175 点与数值守卫有效（锚点漂移 0.54%，RSS 64 MB）；**`f`/`gx` 的 168 点全部在编译期失败**：

```
RuntimeError: [metal::Device] Unable to build metal library from source
k_in[0] / n_out[0] / m_in[0] / ld_in[0] / vld_in[0]:
subscripted value is not an array, pointer, or vector
```

这是上一轮写好的内核第一次上机暴露的机械错误：MLX 的 `mx.fast.metal_kernel` 把 Python `int` 输入
生成为标量 `const int`，不是数组。按 §6 只修机械错误：

- 5 个标量改为直接读：`= k_in;` … `= vld_in;`；
- 内核名 `gemv_wide_jump` → `gemv_wide_knobs`（避免复用失败编译的缓存名）；
- 新增 CPU 回归测试 `test_custom_kernel_takes_scalar_arguments`。

**不改** `nv=5`、`kl=16`、`grid_x`（f=1 / gx=ceil(M/5)）、M 网格、阈值与判定式。新 probe blob
`17138e61…`（sha256 `a27f70ad…`）与本次附记在确认测量之前 push。确认测量用新窗口；旧的 fwd 回执保留为
编译失败的证据（`knobs-fwd-precompile-fix.json`），不参与判定。rev 在旧 fwd 结束后启动，得知编译错误后
被主动停止（7 点），同样不参与判定。
