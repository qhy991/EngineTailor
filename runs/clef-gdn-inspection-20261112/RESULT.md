---
slug: clef-gdn-inspection-20261112
verdict: INSPECTION DELIVERED（只剖析，无源码改动）— GDN 桶 571–579 ms（38.5–39.0% 墙钟）里 投影 89.1–92.6%、递归 5.5%、操作数准备 3.7–5.1%、调度上界 1.9%；按预注册判据 fused_prep NO-BUILD、chunked-scan NO-BUILD、投影效率不具资格（90.8% 同机 GEMM 峰）→ GDN 方向 STOP
gate: NOT_RUN（剖析轮；注册 m4 gate 仍因 protocol_contract.DATA_ROOT 缺失不可跑）
device_runs: 2 个 fresh process（forward T=480：3 natural + 1 coarse + 2 fine + micro；micro：T=480 全量微基准 + 递归 T∈{137,480,1024}）
metric_name: GDN 段分解（ms / 24 层；占 GDN 段与请求墙钟）
metric_direction: n/a (profiling)
metric_level: L1
cell: clef-flash9b-4bit-m4-text-b1-4k
related: issue #322（第 47 轮）；#316 / PR #317（第 45 轮墙钟分解）、#318 / PR #319（第 46 轮 attention 方向）、d3lite `gdn_block=fused_prep`、recipes 三条 GDN CONDITIONAL
---

# 第 47 轮 — GDN 内科检查：676 ms 里递归 / 投影 / 调度各占多少

**只剖析，不改源码。** 本轮用两个 fresh process（各自双锁、paced load、swapout 台账）在
shipped m4a012 上把 GDN 段拆到算子级，并回答 issue 的两个工程形态问题。没有编辑
`enginetailor/`、`targets/` 或任何判据。

## 0. 一句话结论

T=480（wall **1482.6 ms**，padded 512 行）的 GDN 段 = **23.79 ms/层（中位层）× 24 = 571.0 ms
= 38.5% 墙钟**；逐层中位求和是 578.6 ms（39.0%），两者差 1.3%，下面的份额一律用中位层：

| 组 | ms/层 | 24 层合计 | 占 GDN 段 | 占墙钟 |
|---|---:|---:|---:|---:|
| **投影**（`in_proj_qkv`+`in_proj_z`+`in_proj_b/a`+`out_proj`） | 21.19 | **508.5 ms** | **89.1%** | **34.3%** |
| **递归**（`s12_gdn_packed_lookahead`，1 个 kernel 含全部 T 步） | 1.32 | **31.6 ms** | **5.5%** | **2.1%** |
| **操作数准备**（conv+SiLU+split 视图+2×rms_norm+2×scale+g/beta+zeros+门控 norm） | 1.21 | **29.0 ms** | **5.1%** | 2.0% |
| **调度/launch 上界**（28 dispatch/层 × 672/请求 × 空 kernel 提交成本） | — | **≤27.8 ms** | ≤4.9% | **≤1.9%** |

两条独立方法给出同一形状（fine 逐算子 fence：投影 89.1%；micro 纯 GPU 边际：投影 92.6%），
差 3.5 pp（差在准备段：micro 的 core 复合量是次可加的）；**结论不依赖这个差**。

按 META.md 里**测量前写死**的判据：
**fused_prep NO-BUILD**（调度上界 ≤1.9% 墙钟，阈值 10%，差 5.3 倍）、
**chunked-scan NO-BUILD**（递归只占 5.5–5.6%，且现成 chunked 实现在 GPU 上比 shipped 慢 1.28 倍）、
**投影效率不具资格**（3.243 TFLOP/s = 同机 BF16 GEMM 峰的 **90.8%**，判据要求 ≤85%；
同数学天花板 46.9 ms = 3.2% 墙钟，低于 5% 材料门；两条腿都不满足），
故 **GDN 方向 STOP**，机制见 §6：这一桶是**按本机 GEMM 速率跑的算术**，没有可回收的调度或递归浪费。

## 1. 口径与证据（先写清楚，否则数字不可加）

- **wall**：shipped `model.logits(record)` 全程，无 hook，3 次通过取中位（1487.8 / 1479.6 / 1482.6 ms）。
- **coarse（段级）**：每个 mixer/MLP 槽前后各一次 fence（`mx.eval` + `mx.synchronize`），
  槽时长互不相交。三个槽合计 1480.1 ms，对 wall 的残差 **+2.54 ms（0.17%）** ——
  即本轮分解**可加**，未归属时间只有 0.17%。
- **fine（算子级）**：在 layer 的 shipped 调用顺序上逐算子 fence，
  `in_proj_qkv → in_proj_z → in_proj_b → in_proj_a → [core] → out_proj`，
  24 层 × 2 个交错 pass，取每 (层, 算子) 中位。
- **fence 成本 f 由本轮自标定**：`Σfine − coarse = (n_ops − 1)·f` → **f = 0.201 ms**；
  空 kernel 微基准给 0.118 ms（isolated−gpu），同量级。算子成本 = `fine_i − f`，再归一化到 coarse 槽。
  这一点很关键：issue 里担心的"同步开销"在**生产上不存在**（整个请求一次 `mx.eval`），
  fine pass 的 0.2 ms/fence 是探针自己加的，不能算进 GDN 成本。
- **micro（纯 GPU 边际）**：build 全部 reps 图 → 一次性 `async_eval` 提交 → 单次
  `synchronize`，窗口内只有 GPU 执行（build 成本单独记）。这是"队列满时每个算子的边际成本"，
  即生产上真正累加到 GPU 时间线上的量。
- **twin**：GDN core 的计时孪生只重写编排胶水，用的是 frontier 自己的
  `m4a012._CAUSAL_CONV_SOURCE`、`m4a012.eight_lane_recurrence()`、`gdn._normalize_qk`、
  `m4a012._compute_g_beta`、`gdn.norm`。**与 shipped `_core` 闭包逐位相同**
  （`bitwise_equal=true`，`max_abs_diff=0.0`，forward run）。
- **环境**：M4 10 核 / 16 GiB / macOS 27.0.1，MLX 0.32.3，mlx-vlm 0.7.4；两个进程各自
  `orchestrate.lock_run` 双锁、paced load（0.2 s/program）、swapout 台账。
  开始 20.7/20.6 GiB free（issue 门 ≥20 GiB ✓）、swap 0.79/1.17 GiB（门 ≤3.5 GiB ✓）；
  峰值 MLX 7.25 GiB；两次 load 均 32/32 ANE cache hit、0 compile。

## 2. GDN 段在墙钟里的位置

| 槽 | 层数 | 中位 ms/层 | 逐层中位求和 ms | 占墙钟 |
|---|---:|---:|---:|---:|
| **GDN** | 24 | 23.79（23.4–24.9，1 个 28.1 离群） | **578.6**（中位层×24 = 571.0） | **39.0%** |
| MLP（handoff+GPU share+ANE 隐藏+merge） | 32 | 22.15 | 726.5 | 49.0% |
| full attention | 8 | 21.30 | 175.0 | 11.8% |
| 其余（embedding/各层 norm/残差/head） | — | — | 2.5 | 0.17% |
| **合计** | | | **1480.1**（wall 1482.6） | 99.8% |

与 #316（45 轮）的 592.9 ms / 1552 ms 同量级（本轮 wall 低 4.5%）；issue 表里的
**676 ms / 44.2% 是 sibling lane 的 W 模式口径**，与本轮不可混用——它的三个投影
（301.3+210.4+151.9=663.6）加完已占 676 的 98%，只给"整个 core"留 12.4 ms，
而本轮单是递归就要 31.6 ms。本轮用可加口径重测，结论只用本轮的份额。

## 3. 拆到底：每个算子（T=480，ms/层）

| 算子 | fine（减 f 后） | micro 纯 GPU | dispatch |
|---|---:|---:|---:|
| `in_proj_qkv` | 10.397 | 10.500 | 5（pad + decode_lo + gemm_lo + decode_hi + gemm_hi） |
| `in_proj_z` | 5.302 | 5.262 | 5 |
| `out_proj` | 5.275 | 5.132 | 5 |
| `in_proj_b` | 0.118 | 0.078 | 1（quantized_matmul，bias 融合） |
| `in_proj_a` | 0.097 | 0.087 | 1 |
| `conv`（因果深度卷积） | 0.255 | 0.235 | 1 |
| `silu` | 0.211 | 0.195 | 1 |
| `rms_norm(q,k)` | 0.097+0.090 | 0.157（pair） | 2 |
| `scale(q,k)` | 0.060+0.055 | 0.146（pair） | 2 |
| `g/beta`（`@mx.compile`） | 0.139 | 0.088 | 1 |
| `state=zeros` | 0.015 | 0.082 | 1 |
| **`recurrence`** | **1.316** | **1.265** | **1** |
| 门控 norm（rms_norm + swiGLU） | 0.112+0.177 | 0.244（pair） | 2 |
| split / reshape 视图 | 0 | 0 | **0（视图）** |
| **合计** | **23.72** | 23.47 | **28** |

两条方法逐算子吻合到 1–3%（视图不产生 dispatch，按 0 记；`shipped_core` 复合量比逐项之和
低 0.3 ms，是队列内的次可加）。`in_proj_qkv` 单算子就是 **10.4–10.5 ms = 44% 的 GDN 段**。

### 3.1 投影里到底花在哪：算术，还是每调用的 4-bit decode + pad？

三个投影都不只是 GEMM：`_g20_linear` 每次调用做 pad → decode 半幅权重到 FP16 →
GEMM → decode 另半幅 → GEMM（5 个 dispatch）。用**同机同形状的纯 BF16 GEMM**（`mx.matmul`，
M=512）做分母；它测出的 3.573 TFLOP/s 与仓库先前记录的 3.609 TFLOP/s（qwen-image round 8，
同机同 MLX）差 1%，所以这个分母不是临时凑的：

| 投影 | 实测 GPU ms | 同形状纯 GEMM ms | 差（decode+pad） |
|---|---:|---:|---:|
| `in_proj_qkv` (N=8192) | 10.500 | 9.616（3.573 TFLOP/s） | **+0.884（8.4%）** |
| `in_proj_z` (N=4096) | 5.262 | 5.025（3.419 TFLOP/s） | +0.237 |
| `out_proj` (N=4096) | 5.132 | 5.025 | +0.107 |

即**每调用 decode+pad 合计 1.23 ms/层 = 29.5 ms/请求 = 2.0% 墙钟**，其余 ~90% 是 GEMM 本身。
三个投影合计 21.06（micro）/21.19（fine）ms/层，**有效速率 3.24–3.26 TFLOP/s = 同机 GEMM 峰的
90.8%（fine 口径）/91.3%（micro 口径）**。
（顺带一个口径事实：480 token 被 pad 到 512 行，**6.25% 的 GEMM FLOPs 花在 padding 上**
= 32 ms/请求 = 2.2% 墙钟；注册 8 例的 pad 浪费是 1.4%–8.7%。）

## 4. 工程形态 a：这条链有几段？每段固定开销多少？

**不是 6–7 段，是 19 个编排步 / 28 个 GPU dispatch**（每层；×24 = **672 dispatch/请求**）：

- 投影 17 个：`in_proj_qkv`/`in_proj_z`/`out_proj` 各 5（pad+2 decode+2 GEMM），`in_proj_b/a` 各 1；
- core 11 个：conv、SiLU、2×rms_norm、2×scale、g/beta、zeros、recurrence、门控 rms_norm、swiGLU；
- 视图 0 个：`mx.split` 加 4 处 reshape 都不产生 dispatch。

固定开销的上界（空 kernel 提交 0.0414 ms × 672）是 **27.8 ms = 1.9% 墙钟**；
下界（图构建 0.0007 ms × 672）是 0.5 ms。两者都远低于 issue 的 10% 门（148.3 ms）。
更强的证据是**链自身的 GPU 时间已经次可加**：逐算子纯 GPU 相加 23.47 ms > 整槽
`fast(x)` 22.73 ms（1.03×），说明队列里**没有**正的段间空隙可回收——合并这 28 段
最多省 launch，省不到时间。**fused_prep 类合并 NO-BUILD。**

## 5. 工程形态 b：八通道递归能否分块并行？

先纠正问题的坐标：递归的并行轴**不是**通道，而是时间。shipped kernel 已经把 8 lane ×
2 value 行、32 个 value head、16 个 dv 块都并行掉了（grid 32×16×32 = 16 384 线程 = 512
SIMD group），**串行的是时间轴**：

- **串行依赖长度 = T 个时间步（本请求 480，支持上限 4096），装在一个 kernel 里**，
  不是 480 次 dispatch；kernel 内部还做了 t+1 的 packed lookahead 预取。
  单步内临界路径约 16 个依赖 FMA + 两次 3 级 shuffle reduce。
- **实测是线性、低效但无固定成本**：T=137/480/1024 → 0.434/1.251/2.727 ms
  （3.16/2.61/2.66 µs/步，截距 ≈0）；按约 6 FLOP/状态元素估算有效 **0.99–1.21 TFLOP/s**（T=137 最小）
  （同机 GEMM 峰的 ~33%，是估算量，不是计数器读数）。
- **chunked/parallel scan 现成可用**：mlx-vlm 0.7.4 自带 `gated_delta_chunked`
  （intra-chunk 并行 matmul + C 步三角解 + T/C 步 inter-chunk 扫描）。在**同一批真实
  q/k/v/g/beta** 上测：

| C | GPU ms | vs shipped | host build ms/层 | rel-RMSE | max\|Δ\| |
|---:|---:|---:|---:|---:|---:|
| 32 | 1.624 | **0.78×（更慢）** | 5.9 | 6e-7 | 3.1e-5 |
| 64 | 2.087 | 0.61× | 8.6 | 5e-7 | 3.1e-5 |
| 128 | 2.346 | 0.54× | 21.2 | 2.2e-6 | 2.4e-4 |
| shipped（顺序） | **1.265** | 1.00× | 0.0035 | — | — |

  即：**现成 chunked 实现在 M4 上比 shipped kernel 慢 1.28–1.85 倍**（小 matmul + 每 chunk
  多次 dispatch），host 侧还要 5.9–21.2 ms/层（24 层 = 141–509 ms/请求）的图构建。
  数值上它与 shipped 几乎一致（rel-RMSE ≤2.2e-6），**数值风险很低，问题在速度**。
- 手写融合 chunked kernel 可以把临界路径从 T 降到 C+T/C（C=64 时 72 vs 480），
  但它能赢回的天花板就是整条递归 **31.6 ms = 2.1% 墙钟**；按 2× 算只有 15.8 ms = 1.1% 墙钟，
  低于仓库 5% 的材料门。**chunked-scan NO-BUILD（纪录天花板，不排队）。**

## 6. 预注册判据的判定（判据见 META.md，写死在测量之前）

| 判据 | 阈值 | 实测 | 结论 |
|---|---|---|---|
| 1. 固定开销 ≥10% 墙钟 → GO fused_prep | ≥148.3 ms | **≤27.8 ms（1.9%）** | **NO-BUILD**（差 5.3×） |
| 2. 递归 ≥50% GDN 且 chunked ≥2× → GO | ≥50% / ≥2.0× | **5.5–5.6% / 0.78×** | **NO-BUILD** |
| 3. 投影 ≥90% GDN 且占用 ≤85% 峰 且可回收 ≥5% 墙钟 → 开投影效率探针 | 全满足 | **89.1%** ✗ / **90.8%** ✗ / 3.2% ✗ | **不具资格**（三条腿都不满足） |
| 4. 1、2 NO-BUILD 且投影占用 >85% → STOP 并写清机制 | — | 三条同时成立 | **STOP** |

**机制**：GDN 段 ~90% 是投影 GEMM，实测 3.24 TFLOP/s = 同机 BF16 GEMM 峰 3.573 的 90.8%
（扣掉每调用 decode+pad 后，纯 GEMM 部分是同形状纯 GEMM 的 94%）；递归占 5.5–5.6% 且已经比
现成 chunked 快 1.28×；准备段占 5.1%；调度上界 1.9%。**没有可回收的调度或递归浪费**，
剩下的每一块钱都在本机 GEMM 速率上。按 issue 自己的第 3 条，这就是 **STOP** 的形状。

### 6.1 被点名但不立项的四条腿（按 issue 要求给：收益 / 数值风险 / 语义验证）

| 腿 | 预期收益（#316 桶口径） | 数值风险 | 语义验证方式 |
|---|---|---|---|
| 准备段融合（conv+SiLU+split+l2norm+scale，即 d3lite `gdn_fused_prep`） | ≤29.0 ms = 2.0% 墙钟（全部免费的上界） | 去掉了中间 BF16 舍入，d3 recipe 明确"是数值论证、不是实测收益" | 542 例 at-risk qualify + M4 rules（`qualify.RULES["m4"]`） |
| chunked/融合扫描 | ≤31.6 ms 全免费；2× 时 15.8 ms = 1.1% | 实测 rel-RMSE 6e-7（C=32），低 | 同上；且需 state 语义逐位复核 |
| 投影内 decode+pad 融合（免 FP16 落地/免 pad kernel） | ≤29.5 ms = 2.0% 墙钟 | 同数学可做到 bit-exact；改 tiling 会改求和顺序 | 数值门 + `qualify --full` 542 例 |
| 投影 GEMM 效率（换 tiling/更大 M 打包） | ≤46.9 ms = 3.2% 墙钟（同数学上界） | 求和顺序变化；bit-exact 需保持 K 序 | `qualify --full` + 冻结语料复核 |

四条腿各自都低于 5% 材料门，且**全部理想化后合计 ≈137 ms = 9.2% 墙钟**；这不是本轮要开的
方向，但它是 GDN 这条线上"理论上还剩多少"的诚实上界。

### 6.2 与第 46 轮建议的关系

#319（46 轮，纸面）说"attention 投影路径不宽裕，下一杠杆应转 GDN"。本轮实测把这个建议**推翻**：
GDN 的投影割已经在本机 GEMM 峰的 90.8%，比 #319 成本模型给 attention 投影的 81.7%
（**模型估计，未测**）更接近天花板。若真要做"投影效率"这条横切腿，按已有证据应在
attention / MLP 的投影上做（那里占用更低、且 #319 已设计好探针），而不是在 GDN 上重开。

## 7. 边界与未做

- **单 T、单芯片、单次**：T=480（padded 512）、M4、暖机、engine-native；不是 ABBA 配对，
  份额比绝对值稳健（#316 与本轮的 wall 差 4.5%）。
- **无 xctrace/Instruments**：本机 `xcrun xctrace` 不可用（`unable to find utility "xctrace"`），
  所以没有 GPU 时间线/队列空隙的直接证据；调度结论来自空 kernel 微基准 + 次可加性，
  两者方向一致。
- **fenced 重建不是生产调度**：coarse 每槽一次 fence、fine 每算子一次 fence；生产是**一次**
  `mx.eval`（`logits` 末尾）+ 32 次 ANE join。fence 成本已单独标定并从算子成本里扣除。
- **676 ms 与 571 ms 的差**未在本轮解决（sibling lane 的 W 模式口径不同）；本轮结论只用
  本轮的份额，两条独立方法在 3.5 pp 内一致。
- **一个探针瑕疵（诚实记录）**：forward 进程的第一版 micro 段把"未求值的惰性图"当成了
  执行时间（`mx.synchronize()` 不触发 lazy 求值），整段作废；`micro-T480.json` 是修正后
  （build / gpu / isolated 三只钟分开）的复测。coarse/fine 两段每步都显式求值，不受影响。
- **另一个探针瑕疵**：micro 进程里的 twin 校验行把 `_core` 输出与 `out_proj(_core 输出)`
  相比（探针 bug），其 `bitwise_equal=false, max_abs=17.37` 是这个错配，不是孪生漂移；
  权威校验是 forward 进程的 `true / 0.0`。
- **磁盘口径**：issue 的 ≥20 GiB 开测门在两个进程开始时都满足（20.74 / 20.63 GiB）。
  每次 load 期间 Core ML 会临时物化约 5 GiB 的编译缓存并在进程退出时释放（进程结束时
  16.6–16.8 GiB，load 中最低观察到 18.2 GiB）；它在计时窗口之外，不影响数字，但解释了
  为什么这个门必须留 20 GiB。为凑门删除了可再生产物（明细见 META.md）。
- **未做**：注册 gate（`protocol_contract.DATA_ROOT`(m4) 仍缺失）；其他 T/芯片；
  decode 路径（该 frontier 每请求一次前向，无 decode）；HTTP/服务层。

## 8. 复现

```bash
PY=/Users/haiyan-mini/Agent4Kernel/clef-m4-ane-env/bin/python
LOCK="$PY -m orchestrate.lock_run --lock /tmp/enginetailor-metal.lock \
      --lock $HOME/.cache/enginetailor/metal-measure.lock --"
$LOCK $PY experiments/clef-gdn-inspection-20261112/gdn_probe.py --phase forward --t 480 \
  --output runs/clef-gdn-inspection-20261112/evidence/forward-T480.json
$LOCK $PY experiments/clef-gdn-inspection-20261112/gdn_micro.py \
  --output runs/clef-gdn-inspection-20261112/evidence/micro-T480.json
python3 experiments/clef-gdn-inspection-20261112/analyze_gdn.py \
  --forward runs/clef-gdn-inspection-20261112/evidence/forward-T480.json \
  --micro runs/clef-gdn-inspection-20261112/evidence/micro-T480.json \
  --out runs/clef-gdn-inspection-20261112/evidence/summary.json
```

（`gdn_probe.py --phase scaling` 的旧路径已作废：它的 `Cap` 类在换 T 时重复子类化导致
RecursionError；T 缩放改在 `gdn_micro.py` 里用一次包装完成，结果见 §5。）
