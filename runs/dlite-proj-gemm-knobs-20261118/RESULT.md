---
slug: dlite-proj-gemm-knobs-20261118
title: 第 122 轮：M≥16 投影的 44% 落差——可控旋钮与一次预注册的修复测量（#540）
verdict: KNOB-AT-LEAST（M 开关：M=16 W 119.39→94.88 ms，−20.5%；M≤8 不变；85 线差 9.88 ms）
device_runs: knobs 臂 1 个有效窗口（fwd+rev，2/2 进程有效）；另有一次 pre-fix 窗口（f/gx 编译失败，仅 a/c4/ms/s15 有效，不参与判定）
gate: NOT_RUN（无候选；本单只测算子级，不下 e2e 结论）
cell: qwen35-dlite-m4
issue: '#540'
summary: MLX 0.32.3 没有 matmul kernel 选择；passes=(M+4)/5 只由行数 M 决定，布局/拆分都改不了（s15 实测 157.26 ms，+31.7%）。可控旋钮是调用方的 M 开关：M≤15 生产 a、M≥16 c4，M=16 加权投影 119.39→94.88 ms（−20.5%），M≤8 保持 a（0.98×），数值全过；判定 KNOB-AT-LEAST，但离 85.0 的 FIXABLE 线还差 9.88 ms。#533 预注册的自定义 kernel 首次上机：f（grid_x=1）M=16 197.67、M=32 328.44；gx（grid_x=ceil(M/5)）M=16 102.69、M=32 185.35，都比 c4 差、M≥20 退化。到 85 仍需新的 kernel 几何（理想下界 73.82，参照 76.8）。
---

# RESULT：M≥16 投影的可控旋钮（单层算子）

预注册：`runs/dlite-proj-gemm-knobs-20261118/PLAN.md`（`device_runs: 0`，先于任何设备运行 commit + push：
`0221a1fa`；附记 A 的机械修复 `a062dba2` 也在确认测量之前 push）。探针：
`probe/dlite_proj_gemm_jump.py` 的 `--arm knobs`（blob `17138e61…`），CPU 测试
`tests/test_dlite_proj_gemm_jump.py`。不改 `enginetailor/`、oracle、gate、workload、判据；不加载模型权重，
不读 T7，不产生候选，不主张 e2e。

## 0. 结论

1. **可控旋钮存在，但只到最低线：调用方按 M 切换。** M≤15 用生产 `a`，M≥16 用转置方向 `c4`
   （`(w @ x.T).T`；纯调用方，不改 MLX、不改语义）。本窗口 M=16 的加权投影从 a 的 **119.39 ms** 降到
   **94.88 ms（−20.5%）**；M≤8 仍走 a（W8 74.34 对 a 75.48，0.98×，差是噪声）；数值守卫全过
   （max rel 0.309%，与 a 相同）。判定 **KNOB-AT-LEAST**。**没有到 85.0 的 FIXABLE 线**：差 **9.88 ms**
   （94.88 / 73.82 = **1.285×** 下限）。
2. **MLX 侧没有可控旋钮。** 0.32.3 不暴露 matmul kernel 选择；`passes = (M+4)/5 ≤ 3` 里的 M 是输出行数，
   是 M 的纯函数，布局/stride/batch 都改不了它；让 `b_transposed` 变假的布局反而关掉 gemv_wide；拆分只
   增加权重流（`s15` 实测 M=16 **157.26 ms**，比 a 的 119.39 慢 31.7%）。见 §1 A1–A3、§3。
3. **自定义 kernel（#533 预注册的 nv=5 移植）第一次上机，但没有摸到 85 线。**
   `f`（grid_x=1）：M=16 **197.67 ms**（比 a 慢 65.6%）、M=32 **328.44**；
   `gx`（grid_x=ceil(M/5)）：M=16 **102.69**（−14.0% vs a）、M=32 **185.35**（+47.6% vs a）。
   gx 在 M=16 与 c4 同级、M≤8 无污染（1.02×），但 M≥20 迅速退化（同一 4 行权重块被更多 threadgroup
   重读）。理想上界仍是 **73.82 ms**（M=8 的 94 GB/s 参照 76.8 ms），这一版几何没有接近它。
4. **Part C 归属：C1**（找到可控旋钮 X，M=16 119.39→94.88 ms，−20.5%，对 M≤8 无影响）→ 下一轮可做 e2e。
   但必须同时记住：85.0 的 FIXABLE 线仍未到；唯一能到 85 的路径仍是**重新设计自定义 kernel 几何**
   （不是 MLX 旋钮，也不是本轮这版 kernel），上界 73.82 ms。

## 1. Part A：可控旋钮（零设备，安装版源码）

**A1. `passes` 从哪来，布局能不能改它。**
MLX 0.32.3 的 `Matmul::eval_gpu`（`mlx/backend/metal/matmul.cpp:1497`）与 `AddMM::eval_gpu`
（`:1639`）在进入 GEMM 前先把共享权重的 batch 合进 M：

```cpp
// :1538-1545 (Matmul) / :1705-1712 (AddMM)
if (batch_size_out > 1 && !a_transposed && batch_shape.size() == 1 &&
    a.strides()[a.ndim() - 2] == K && A_batch_stride.back() == M * K &&
    B_batch_stride.back() == 0) {
  M *= batch_shape.back();
  ...
}
```

然后 `!a_transposed && b_transposed` 时先试 `gemv_wide`（`:1566` / `:1724`）；`gemv_wide_config`
（`:1345`）里：

```cpp
int passes = (M + 4) / 5;            // :1385
if (passes > 3) return std::nullopt; // :1386
```

`M` 是 activation 的行数（`A.shape(-2)`），`passes` 是 M 的纯函数；stride、offset、batch 形状都不进入它。
调用方能改的只有：M（行数）、dtype（bf16/fp16）、16 B 对齐、以及 `b_transposed` 方向。结论：
**没有布局能让 16 行“看起来像 15 行”**。让 `b_transposed` 变假的布局（预转置权重）直接关掉 `gemv_wide`
（#533 的 b 臂 M≥4 全程 130–142 ms）；padding 只会增大 M；共享权重的 batched 调用被合回总 M；
复制权重的 batched 调用会阻止合并，但每个 batch 重新流一遍权重（2 份 7.14 GB 副本，且仍不是单流）。

**A2. 显式 kernel 选择 API。**
安装版 0.32.3 的 Python 面：`mx.fast` = {cross_entropy, cuda_kernel, gated_delta_update, layer_norm,
metal_kernel, precompiled_cuda_kernel, rms_norm, rope, scaled_dot_product_attention}；
`mx.metal` = {clear_cache, device_info, get_active_memory, get_cache_memory, get_peak_memory,
is_available, reset_peak_memory, set_cache_limit, set_memory_limit, set_wired_limit, start_capture,
stop_capture}。**没有 matmul kernel selector**。C++ 的 `env::get_var` 只服务 conv / SDPA / gated-delta /
TF32 / NAX；`MLX_METAL_JIT`、`MLX_METAL_DEBUG`、`MLX_METAL_NO_NAX` 是编译期 CMake 选项（要重编 MLX），
`MLX_METAL_NO_NAX` 只去掉 NAX——M4 的 arch gen 16 本来就没有 NAX。唯一受支持的“显式 kernel”是
`mx.fast.metal_kernel`（A5）：它不是选 MLX 的 kernel，而是替换它。

**A3. 行填充 / 拆分 15+1。**
权重 7.138 GB 远大于 M4 的 32 MB 级 SLC pool 判据（#533 §3 的 pool 口径），每次独立 matmul 都要重新从
DRAM 流一遍权重。M=16 拆成 15+1 的代价 = W(15)+W(1) ≈ 89.1+77.5 = **166.6 ms**（比 128.0 慢 30%）；
8+8 ≈ 153.5 ms。padding 到 8/32 #533 已实测更差（d8/d32）。本轮 `s15` 臂实测这个代价（§3）。

**A4. 调用方按 M 切换（生产 a ↔ 转置方向 c4）。**
M≤15 走生产 `nn.Linear`（gemv_wide，94 GB/s 量级），M≥16 走 `(w @ x.T).T`（#533 实测 M=16 100.5、
M=32 107.8 ms）。不改 MLX、不改语义；M≤8 保持生产路径，所以“M≤8 慢 25%”不会发生。上限：c4 只把
DRAM 效率从约 50 提到约 72 GB/s，离 94 还有距离。本轮 `ms` 臂直接测这个复合。

**A5. 自定义 `gemv_wide` 移植。**
`mx.fast.metal_kernel` 把 M≤15 的快速机制（每个 4 行权重块流一遍、对 ≤5 个输入向量复用；行块循环留在
内核里）扩展到任意 M，`grid_x=1`（f）或 `ceil(M/5)`（gx）。理想上界 = 带宽下限 **73.82 ms**；实测参照是
同一机制在 M=8 的 **76.8 ms**（1.04× 下限）。这是唯一可能摸到 85 ms 线的路径。

**A6. 版本 / NAX。** 0.32.4 的非 NAX 路径与 0.32.3 相同（#533 的源码 diff：只有 NAX-gated 的新增）；
M4 g16 < 17，NAX 不可用。不是旋钮。

**A7. 量化 / 改 dtype。** 红线（改语义/数值契约），不在本单。

**小结**

| 旋钮 | 可行性 | 代价 / 上限 | 红线 |
|---|---|---|---|
| K1 显式 kernel 选择 | **不可行**（0.32.3 无 API，env 无 matmul override） | — | 重编 MLX = 越界 |
| K2 布局让 passes≤3 | **不可行**（passes=f(M)，M 是行数） | 改 `b_transposed` 反而关路径 | 无 |
| K3 15+1 拆分 | 可做但**不划算** | 实测见 §3（≈166 ms） | 无 |
| K4 M 开关 a↔c4 | **可行**（纯调用方） | 实测见 §3 | 无 |
| K5 自定义 kernel | **可行**（公开 API） | 上界 73.82；参照 76.8 | 无 |
| K6 换版本/NAX | 不可行（M4 无 NAX） | — | 重编/换环境 = 越界 |
| K7 量化 | 红线 | — | **禁止** |

## 2. 环境与运行

| 项 | 值 |
|---|---|
| 主机 | `haiyan-mac-mini`（Apple M4 10 核 GPU，16 GB，macOS 27.0.1） |
| 环境 | `~/Agent4Kernel/clef-m4-env`（MLX **0.32.3**、mlx-lm 0.32.0、Python 3.12.10）；未安装、未修改 |
| 探针 | `probe/dlite_proj_gemm_jump.py`（blob `17138e61…`，附记 A 之后；`--arm knobs`，343 点/进程） |
| 锁 | 外层 `orchestrate/lock_run.py`，两把 Metal 锁独占，`--acquire-order argument --acquire-timeout 600` |
| 守卫 | 每个进程 `python -m enginetailor.models.qwen35_dlite.window --run --timeout 1200 --rss-cap-mb 2048 --swap-growth-cap-mb 512 --disk-min-gb 8` |
| 预检 | 1-min load 2.09 / swap used 633.31 MB / thermal 0 / 磁盘 26.44 GiB；全过 |
| 窗口 1（pre-fix） | 08:10:00–08:11:46Z；fwd 94.4 s 有效但 f/gx 编译失败；rev 主动停止（7 点）；**不参与判定** |
| 窗口 2（确认） | 08:15:35–08:22:20Z，**404.99 s**；fwd 203.98 s / rev 200.94 s，343+343 点，2/2 进程有效，`outcome: OK` |
| 资源 | 窗口 2 max RSS 61.5 / 62.3 MB；MLX peak 824.2 / 824.5 MB；swap used 625.31 → 625.31 MB；swapouts 11106132 → 11106132；thermal 0；磁盘 26.43 GiB |
| 锚点 | (H, M=8, a) fwd 30.657→30.718 ms（0.20%），rev 30.852→30.577 ms（0.89%），均 < 3% |

**附记 A 的机械修复（先于窗口 2）：** 首次上机的 f/gx 在编译期失败：`mx.fast.metal_kernel` 把 Python
`int` 输入生成为标量 `const int`，不是数组，`k_in[0]` 因此不可下标。按 PLAN §6 只修机械错误：5 个标量
直接读、内核改名 `gemv_wide_knobs`、加 CPU 回归测试；`nv/kl/grid_x`、M 网格、阈值、判定式都没改。
窗口 1 的 fwd/rev 回执保留在仓库外的 `knobs-{fwd,rev}-precompile-fix.json`，不参与判定。

## 3. 测量结果

**加权投影合计 W(impl, M)**（ms/前向，7.138 GB 的 32 层投影；fwd/rev 两个有效进程中位数的均值）：

| impl | M=1 | 4 | 8 | 12 | 15 | 16 | 20 | 32 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **a** 生产 `nn.Linear` | 75.67 | 73.11 | 75.48 | 74.63 | 81.47 | **119.39** | 123.93 | 125.55 |
| **c4** 转置方向 | 76.36 | 91.16 | 92.95 | 93.70 | 95.66 | 95.12 | 102.46 | 102.45 |
| **ms** M 开关（≤15 a / ≥16 c4） | 74.95 | 72.85 | 74.34 | 74.19 | 81.64 | **94.88** | 102.06 | 103.26 |
| **f** 自写 kernel，grid_x=1 | 75.86 | 77.40 | 111.40 | 155.02 | 154.66 | 197.67 | 197.15 | 328.44 |
| **gx** 自写 kernel，grid_x=ceil(M/5) | 76.88 | 77.78 | 77.03 | 80.92 | 84.74 | 102.69 | 107.02 | 185.35 |
| **s15** 15+1 拆分 | — | — | — | — | — | **157.26** | — | — |

f/gx 的完整网格还有 M=10 / 13 / 14 / 24：f = 111.99 / 154.72 / 154.10 / 239.96；gx = 76.75 / 81.01 /
83.29 / 176.10。M=16 的下限是 **73.82 ms**（7.138 GB ÷ 96.7 GB/s；算力下限 31.5 ms，不绑定）。

**M=16 逐形状**（ms；最后一列是该形状的带宽下限）：

| 形状 | a | c4 | ms | f | gx | 下限 | ms 的 GB/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| H (2560→9216)×64 | 54.44 | 39.28 | 39.52 | 76.11 | 43.42 | 31.23 | 76.4 |
| F (9216→2560)×32 | 18.90 | 19.04 | 19.18 | 49.16 | 22.01 | 15.61 | 78.7 |
| Q (2560→8192)×32 | 24.68 | 17.34 | 16.97 | 34.06 | 18.48 | 13.88 | 79.1 |
| O (4096→2560)×32 | 8.83 | 9.55 | 9.30 | 20.69 | 9.13 | 6.94 | 72.2 |
| Z (2560→4096)×24 | 9.92 | 7.14 | 7.16 | 13.35 | 7.05 | 5.20 | 70.3 |
| KV (2560→1024)×16 | 1.60 | 1.66 | 1.65 | 2.88 | 1.58 | 0.87 | 51.0 |
| AB (2560→32)×48 | 1.02 | 1.11 | 1.11 | 1.41 | 1.01 | 0.08 | 7.1 |
| **合计** | **119.39** | **95.12** | **94.88** | **197.67** | **102.69** | **73.82** | **75.2** |

**读法。** a 在 M=15→16 从 81.47 跳到 119.39（+46.5%；#533 是 89.1→128.0、+44%）；ms 在 M=16 把
H/Q/Z 从 55.5/54.4/50.7 GB/s 提到 76.4/79.1/70.3 GB/s，F/O 基本不变，合计 94.88 ms（75.2 GB/s）。
c4 单臂在 M≤8 是 92.95（+23.1%），所以它本身不是纯赢；`ms` 用 M 开关避开了这段。f 在 M≥12 就崩到
155–197–328 ms：grid_x=1 让每个 threadgroup 串行走完所有行块，行块没有留在 L1/L2，权重被反复从 DRAM 读；
gx 在 M=16 借 MLX 自己的并行度追到 102.69，但 M≥20 同样被行块重读拖垮（M=32 185.35）。

**与 #533 对账**（先看对账再下结论）：`W(a,8) = 75.48` 对 76.1（**−0.8%**）、`W(a,32) = 125.55` 对
131.35（**−4.4%**）、`W(a,16) = 119.39` 对 128.0（**−6.7%**），全部在 ±15% 内。本轮主机比 #533 的窗口
略快，所以下面一律用**本窗口的 a** 作分母；跨轮数字只作参考。

## 4. 污染与数值守卫

**污染（`W(i,8) ≤ 1.05 × W(a,8)`，a 的 W8 = 75.48）：**

| impl | W(8) | 比值 | 判定 |
|---|---:|---:|---|
| c4 | 92.95 | 1.231 | **否**（#533 已知的 25% 代价） |
| f | 111.40 | 1.476 | **否** |
| gx | 77.03 | 1.021 | 是 |
| ms | 74.34 | 0.985 | 是（M=8 就是 a 路径；2% 是噪声） |
| f-sw / gx-sw | 75.48 | 1.000 | 是（M≤15 用 a） |

**数值守卫**（每个进程 112 个点，M∈{8,16,32}，s15 仅 16；fp32 oracle）：a/c4/ms/f/gx/s15 的最大
`max_rel` 都是 **0.3093%**，等于 a 自身；没有 `numeric_errors`。f/gx 没有引入额外舍入：它们与 a 用同样的
K 序、float 累加、bf16 输出。

**进程卫生：** fwd/rev 的锚点漂移 0.20% / 0.89%（<3%）；max RSS 61.5 / 62.3 MB（<2048）；MLX peak
824.2 / 824.5 MB；swap used 与 swapouts 全程不变；thermal 0。两进程都有效，点值取两者均值。
稳定性：343 个点里 **56 个（16.3%）** fwd/rev 差 >5%，集中在 O/AB 等小形状与 c4/gx（#533 是 24%）；
判定相关的 M=16 大形状差：a H 0.0 / F 0.7 / Q 0.4 / Z 0.8%，ms H 3.0 / F 1.5 / Q 0.7 / Z 1.0%，
ms-O 8.1%（绝对 0.7 ms）。这组噪声远小于离 85.0 的 9.88 ms 差距，不改判定。

## 5. 判定

`--summarize` 的 `knob_verdict`（PLAN §5，冻结）：

| arm | W(8) | W(16) | W(32) | 污染 | 数值 | at_least | strong |
|---|---:|---:|---:|---|---|---|---|
| a | 75.48 | 119.39 | 125.55 | — | ✓ | 否 | 否 |
| c4 | 92.95 | 95.12 | 102.45 | **否** | ✓ | 否 | 否 |
| **ms** | 74.34 | **94.88** | 103.26 | ✓ | ✓ | **是** | 否 |
| f | 111.40 | 197.67 | 328.44 | 否 | ✓ | 否 | 否 |
| gx | 77.03 | 102.69 | 185.35 | ✓ | ✓ | 是 | 否 |
| gx-sw | 75.48 | 102.69 | 185.35 | ✓ | ✓ | 是 | 否 |
| f-sw | 75.48 | 197.67 | 328.44 | ✓ | ✓ | 否 | 否 |
| f-prod | 111.40 | 197.67 | 328.44 | 否 | ✓ | 否 | 否 |
| gx-prod | 77.03 | 102.69 | 185.35 | ✓ | ✓ | 是 | 否 |
| s15 | 75.48 | 157.26 | — | ✓ | ✓ | 否 | 否（不完整） |

**KNOB-AT-LEAST，impl = `ms`，W(16) = 94.88 ms**（比 a 低 20.5%），离 **85.0** 还差 **9.88 ms**
（1.285× 下限）；W(32) = 103.26 也高于 85，所以 **KNOB-STRONG 不成立**。`gx`/`gx-sw` 也过 at-least
（102.69），但不比 ms 好，且 M=32 更差；f、f-prod、f-sw 全部出局。

## 6. 预测对账

| # | 预测（PLAN §7） | 实测 | 对/错 |
|---|---|---|---|
| P1 | MLX 无 kernel 选择 API；passes 只由 M 决定，布局改不了 | 源码 + 实例一致（§1 A1/A2） | 对 |
| P2 | s15 在 M=16 约 160–175 ms | **157.26** ms（+31.7% vs a） | 方向对，数值略低于区间 |
| P3 | ms 在 M=16 约 100–106 ms，M≤8 不变 → AT-LEAST | **94.88** ms；本窗口 a=119.39（比 #533 低 6.7%）→ 相对 −20.5%，AT-LEAST | 方向对，绝对区间偏高 |
| P4 | f（grid_x=1）M=16 在 85–110 ms | **197.67** ms | **错**：行块没留在缓存 |
| P5 | f 在 M=32 在 80–100 ms | **328.44** ms | **错** |
| P6 | gx 在 M=16/32 比 f 慢 | gx **102.69 / 185.35**，比 f 快得多 | **错** |

**新事实（预测之外）：** gx 在 M=16 与 c4 同级（102.69 vs 95.12），M≤8 无污染（1.021）；但 M≥20 迅速
退化（M=20 107.02、M=24 176.10、M=32 185.35）。机制：`grid_x=ceil(M/5)` 让同一 4 行权重块被更多
threadgroup 重读，M=32 时 7 个 threadgroup 共享一个块，L2/DRAM 流量和 x 重读都上来了。

## 7. 限制与不做的事

- 权重与输入是随机 bf16，不是 checkpoint 权重；计时与数值稳定性不受数值影响（#524 同法）。
- 每个点是一条“该形状一次前向的全部 C 次调用”的链，含 Python 构图与一次 `mx.eval`，不含 target 的
  RMSNorm/SDPA/GDN；本轮只回答投影 GEMM。
- 同实现的批间差约 5%（#533 的 a vs d32 在 M=32 是同一调用，137.6 vs 131.9）；不把 <5% 的差异当结论。
- 共享主机：点值取 fwd/rev 两个有效进程的中位数均值；|差| > 5% 的点标 `unstable`，两个值都报。
- 不把 M4 的结论外推到 M1 Pro / M2；不重判 #524 的 D1–D4；不产生候选，不主张 e2e。
- HEAD（lm_head）不测：它不进投影 W，本单也不判。
- 本轮的 f/gx 是 #533 预注册的那一版几何（nv=5，kl=16）。若它不达标，**不**在本轮现场改几何
  （那会是性能驱动的几何搜索）；上界与下一轮该试的几何写进 §6/§7。

## 8. Receipt 与复算

全部在 mini 的 `~/Agent4Kernel/EngineTailor-research-archive/dlite-proj-gemm-knobs-20261118/`：

| 文件 | sha256 | 内容 |
|---|---|---|
| `knobs-fwd.json` | `86aa36f7…` | 确认窗口 fwd 进程：343 点 + 数值守卫 + 锚点 |
| `knobs-rev.json` | `56ac0812…` | 确认窗口 rev 进程（全序反转） |
| `window-knobs.json` | `1e413cb0…` | 驱动：commit、dirty、预检、guard、void、跳过点 |
| `summary.json` | `b383e8da…` | `--summarize` 从进程 receipt 重算；含 `knob_verdict` |
| `guard/knobs-{fwd,rev}.stdout.log` | `e3b0c442…` | 空（无 stdout） |
| `guard/knobs-{fwd,rev}.stderr.log` | `9c3651de…` | 只有 MLX 弃用告警 |
| `guard/knobs-fwd.heartbeat.jsonl` | `f09f195c…` | 30 s 心跳 |
| `guard/knobs-rev.heartbeat.jsonl` | `bba89ab5…` | 30 s 心跳 |
| `knobs-fwd-precompile-fix.json` | `ec0d74fe…` | 窗口 1 的 fwd（f/gx 编译失败证据，不参与判定） |
| `knobs-rev-precompile-fix.json` | `2aa3330d…` | 窗口 1 的 rev（主动停止） |
| `precompile-fix-window.json` | `da33b1ff…` | 窗口 1 的驱动记录 |

复算：

```bash
python3 probe/dlite_proj_gemm_jump.py --summarize --archive <archive>   # 重写 summary.json
python3 -m unittest tests.test_dlite_proj_gemm_jump                     # 53 个 CPU 测试
python3 probe/dlite_proj_gemm_jump.py --selftest                        # CPU device 路径
```
