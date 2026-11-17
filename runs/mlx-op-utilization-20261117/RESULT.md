---
run: mlx-op-utilization-20261117
issue: 488
round: 104
kind: 利用率普查（只测不改；无内核实现、无模型加载、无落盘张量）
device_runs: 2
lock_held: /tmp/enginetailor-metal.lock + ~/.cache/enginetailor/metal-measure.lock
device_time: 51.5 s（两遍合计；预算 40 min）
verdict: 23 个 op 类中 20 个平台利用率 60.8–104.9%；3 个低于线，机制全部测出
date: 2026-11-17
---

# RESULT — 第 104 轮：MLX 常见算子的算力利用率普查

一个脚本（`experiments/mlx-op-utilization-20261117/probe_ops.py`）、一份报告（本文）。
判据、分母口径、指标选择规则在任何测量之前写定并提交于
`experiments/mlx-op-utilization-20261117/PLAN.md`（commit `2e857fc7`，分母修订
`d6a97790` 也在首次测量之前）。测量之后只补观测，未改规则。

## 0. 结论（PLAN §6.1 预登记的两种句式，两半都报）

**第一半 —— 接近极限的部分：**

> **20 个 op 类在平台的利用率是 60.8%–104.9%（达到本机可实测峰值的比例），
> 因此 MLX 在这些算子上已接近本机极限。**

共 23 个满足判据 3（≥4 档）的 op 类。按曲线计是 32 条曲线中 27 条 ≥60%。

**第二半 —— 明显低于线的部分：**

> **有 3 个 op 类低于 60% 线：`elem.silu`（平台 36.4% / 40.2%）、
> `embed.gather`（47.6%）、`sdpa.decode.d256`（39.2%）。机制全部测出，是两种，
> 都不是「MLX 内核写得差」：**
>
> 1. **`elem.silu` 是会计口径造成的，不是内核慢。** MLX 把 `x*sigmoid(x)` 执行成
>    **两个未融合的 kernel**。拆开测：`sigmoid` 单独 88.9 GB/s（**91.9%**）、
>    `mul` 单独 91.2 GB/s（**94.3%**）—— 两个 kernel 各自都在平台上。按**真实两
>    kernel 流量**重算同一次调用得 96.8 GB/s = **100.1%**。36–40% 这个数字来自本
>    报告统一采用的**理想流量**口径（假设一个 kernel 读一次写一次），而这个 op 实
>    际走了两趟内存。**这是一个融合缺口，不是内核质量缺口。**
> 2. **`embed.gather` 和 `sdpa.decode.d256` 受搬运尺寸限制，不是内核限制。**
>    二者生产形状的流量只有 **18.9 MB** 和 **14.4 MB**；流式 kernel 自己在同样
>    尺寸下也到不了 1 GiB 的平台。按**同尺寸基**（§3.1 诊断 2）重算，
>    `embed.gather` 是 **143.4%**、`sdpa.decode.d256` 是 **118.1%** ——
>    **都已经超过纯搬运 kernel 在同样字节数下的速率。**

全部 32 条曲线中，只有 `elem.silu` 一条在同尺寸基下仍明显低于 100%（47.9%）。
**所以本轮只找到一个真实的 MLX 侧空间：SiLU 的 sigmoid×mul 未融合。**

**这一条不推翻 #481 的方向判断**：它是融合缺口，与 #481「剩下的 Metal 空间只在
MLX 没覆盖的形状上」相容，而且量级很小（见 §5.1 末尾的份额说明）。

---

## 1. 分母：全部本机实测，不用 datasheet

**Apple 不公布 M4 GPU 的 BF16 TFLOPS，本报告不使用任何 datasheet 数字。**
下面每一个分母都由 `probe_ops.py` 在本机、同一个进程、两把 Metal 锁独占下测出。
全文的表述统一为「**达到本机可实测峰值的 X%**」。

### 1.1 测量条件（随数字一起报）

- fresh process；`orchestrate.lock_run` 持两把 Metal 锁独占
- 每个 (op, shape) 先 `mx.eval` 预热一次，**预热不计入样本**
- 计时口径沿用仓内既有的 `experiments/qwen-image21-sdpa-20261106/probe_sdpa.py:172`
  的 `time_fn`：**每个样本 = 一次调用 + 一次 `mx.eval`**，即含一次提交和一次完成同步
- 取**中位数**，同时报 min / max 与相对离散度 `(max-min)/median`
- 默认 31 reps（天花板 matmul 9 / 8192³ 5 reps，提交地板 99 reps）
- 不锁线程、不改 QoS、不改 wired limit、零模型加载、零落盘张量

### 1.2 实测天花板

| 量 | 值 | 测法 | 离散度 |
|---|---|---|---|
| matmul bf16 4096³ | 3.6250 TFLOP/s | 9 reps 中位 | 7.3% |
| matmul bf16 2304×4096×4096 | 3.6172 TFLOP/s | 9 reps 中位 | 1.4% |
| matmul bf16 1024×4096×4096 | 3.6266 TFLOP/s | 9 reps 中位 | 7.6% |
| matmul bf16 8192³ | 3.5811 TFLOP/s | 5 reps 中位 | 3.0% |
| stream R+W 4 MB | 32.1 GB/s | `mx.negative`，2×nbytes | 55.1% |
| stream R+W 16 MB | 56.7 GB/s | 同上 | 65.5% |
| stream R+W 64 MB | 81.3 GB/s | 同上 | 82.6% |
| stream R+W 256 MB | 91.4 GB/s | 同上 | 88.2% |
| stream R+W 512 MB | 93.6 GB/s | 同上 | 101.9% |
| **stream R+W 1024 MB** | **96.7 GB/s** | 同上 | 95.0% |
| stream read 1024 MB | 101.7 GB/s | `mx.sum`，1×nbytes（仅诊断） | 7.6% |

- `C_compute` = **3.6266 TFLOP/s**
- `C_bw_rw` = **96.7 GB/s**（R+W op 的分母）
- `C_bw_read` = 101.7 GB/s（仅用于诊断纯读 op，不做主分母）
- `AI*` = **37.49 FLOP/byte**
- 提交地板 `t_floor` = **0.1007 ms**，跨形状跨度 0.0155 ms，**与形状无关：True**

**两个独立对照**（都不是本轮数据）：

1. `C_bw_rw` = 96.7 GB/s 与仓内已合并的
   `runs/minicpm-prefill-gemm-efficiency/RESULT.md:59` 的 1 GiB BF16 copy
   **96.67 GB/s** 在 0.03% 以内吻合。两次是独立的进程、独立的脚本。
2. `C_compute` = 3.6266 TFLOP/s 落在 PLAN §1 预登记的先验带 **3.295–3.610** 的
   上沿（高出 max 0.46%），无异常。fp16 4096³ 交叉核对 3.4051 TFLOP/s。

### 1.3 `C_bw_rw` 没有进平台 —— 必须随数字读

1 GiB 与 512 MB 两档相差 **3.2% > 3%**，脚本自动把
`stream_rw_plateaued` 置为 **False** 并写进 JSON。含义：

> **真实的可达带宽峰 ≥ 96.7 GB/s，所以 `C_bw_rw` 是一个下界，
> 本报告所有带宽利用率因此是 _上界_。**

没有把分母外推成一个更大的数 —— 那会是一个没测过的数字。本轮的处理是：
**保留实测值当分母，并把方向性标明**。1 GiB 已是本机 24 GB 内存下敢在
一个进程里反复分配的上限（R+W 需 2 GiB 常驻）。

### 1.4 口径带来的方向性（必须随数字读）

| 口径 | 方向 | 后果 |
|---|---|---|
| bytes 按**理想流量**（每输入读一次、每输出写一次） | 真实流量 ≥ 理想流量 | 带宽利用率是**下界** |
| `C_bw_rw` 未进平台（§1.3） | 分母偏低 | 带宽利用率是**上界** |
| `util_floor_sub` 扣掉提交地板 | 地板里含少量真实 kernel 时间 | 扣地板利用率是**上界** |

前两条方向相反，**不互相抵消也不互相证明**，各自独立成立。§0 结论里唯一依赖
理想流量口径的是 `elem.silu`，而它恰恰被第一条命中 —— 所以本报告没有把 36.4%
当成结论，而是把真实流量测出来了（§5.1）。

---

## 2. 指标怎么选：机械的 roofline 规则，不经手

**不允许按数字好看与否选指标。** 规则在测量前写定（PLAN §2），由脚本执行：

1. 每个 cell 算算术强度 `AI = FLOP / bytes`
2. 算交叉点 `AI* = C_compute / C_bw_rw`（两个天花板都是本轮实测，所以规则**自洽**）
3. `AI ≥ AI*` → 报 **TFLOPS**，分母 `C_compute`
4. `AI < AI*` → 报 **GB/s**，分母 `C_bw_rw`

**防「悄悄换指标」的机制**：脚本对**每一个 cell 同时算出 TFLOPS 和 GB/s、以及两个
利用率**，全部写进 `census.json`；主表只按上面的规则显示其中一个，另一个随时可复算。
任何人拿同一份 JSON 可以复算这个选择。

**为什么这些配对是对的**（判据 2 要求说明理由）：

| op 类 | 指标 | 理由 |
|---|---|---|
| prefill GEMM / 量化 GEMM（M≥64） | TFLOPS | `AI≈60–1365 ≫ AI*`；权重被复用 M 次，算术主导 |
| **decode GEMV（M=1）** | **GB/s** | `AI≈1`（BF16）/ `≈3.6`（q4）`≪ AI*`；权重流过一遍、几乎无复用 |
| SDPA prefill（长 q_len） | TFLOPS | `AI≈525`（Tq=1024）；QK^T 与 PV 两个矩阵乘主导 |
| **SDPA decode（q_len=1）** | **GB/s** | KV 读主导，Q 只有一行 |
| RMSNorm / LayerNorm / RoPE / softmax / 逐元素 | GB/s | 无矩阵乘，`AI<1` |
| embedding gather / cross-entropy | GB/s | 纯搬运 / 纯读归约 |
| conv1d（GDN，k=4 深度可分离） | GB/s | `AI≈2`，按规则落在带宽侧 |
| transpose / copy / cast | GB/s | 定义上就是搬运 |

注意 **GEMM 与 GEMV 被拆成两个 op 类**。这不是为了凑数：`M=1` 的 decode 投影与
prefill GEMM 跨越了 roofline 交叉点，是两个不同的物理机制。把它们放进同一条曲线
再取「最高利用率」，等于在一列里混用算力天花板和带宽天花板 —— 这正是 issue 纪律里
「不许拿带宽 op 的 GB/s 去和计算天花板比」的反向形态。同理 `sdpa.prefill.d128` 在
Tq=55 处低于交叉点、Tq≥448 处高于交叉点，报告里按两个 regime 分开列。

**这个缺陷是在第一遍数据上被抓出来并修掉的**（commit `a3046263`）：修法不是改规则，
是把 `metric` 并进曲线的分组键，让一条曲线内不可能再混两个天花板。

---

## 3. 平台值 vs 小 shape 值（判据 3）

定义在测量前写定，由 `make_report.py` 对每个 op 机械套用：

- **平台值** = 该 op 所有档中**最高**的利用率
- **平台起点** = 利用率首次进入「最高值 95% 以内」的**最小**那一档
- **小 shape 值** = 该 op **最小**那一档的利用率

小 shape 值普遍是 0.1%–40%，平台值普遍是 60%–100%。**如果本轮只报单点，
结论会完全取决于挑了哪一档** —— 这正是判据 3 存在的原因。

### 3.1 「小 shape 低是提交开销」—— 测出来，不是说出来

两个独立的诊断，分别排除两种「不是内核的错」的可能：

1. **提交地板 `t_floor`**：对 1 / 16 / 256 / 4096 元素的同一个 op 各测 99 reps。
   四个形状得 0.1142 / 0.1025 / 0.0986 / 0.0989 ms，**跨度 0.0155 ms，
   中位 0.1007 ms，跨度占 15.4% < 25%** —— 形状无关性**成立**，才允许用来相减。
   然后报 `util_floor_sub = 工作量 / (t_measured − t_floor)` 对天花板的比。
2. **同尺寸基 `util_bw_size_matched`**：带宽天花板本身是搬运尺寸的函数（§1.2 的
   扫描曲线：4 MB 只有 32.1 GB/s）。拿 1 GiB 的平台值去量一个 19 MB 的 op，等于
   向它收取流式内核在同样尺寸下也要付的代价。所以另取「字节数不超过该 cell 的
   最大一档天花板」作参照。

**主分母仍然是平台值**（PLAN §1.2 的预登记口径未变）；这两列是诊断，用来回答
「低是因为什么」，不是用来替换分母。

**地板诊断的效力示例**：`rms_norm T1xD4096` 的 0.1681 ms 中有 0.1007 ms 是提交地板
—— 即 **60% 的时间根本不在 kernel 里**。`softmax.f32` 最小档 6.6% → 扣地板 40.4%，
`conv1d.depthwise.k4 T1` 0.9% → 14.2%。小 shape 的低，是发射开销主导，不是内核差。

---

## 4. 主表：每个 op 的平台值与小 shape 值

「同尺寸基」列只对带宽侧 cell 有意义，计算侧显示 n/a。来源列中
`qwen-image21-*` 全称为 `qwen-image21-m4-mlx-affine-q4-mixed-bf16-t2i-dual-v1`。

| op | 固定形状 | 指标 | 平台值 | 平台档 | 平台起点 | 平台(同尺寸基) | 小 shape 值 | 小 shape 档 | 扣地板后 | 小shape(同尺寸基) | 档数 | 判定 | 来源 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `cross_entropy` | L* V130560 | gbs | **104.9%** | L1024 | L1024 | 124.8% | 3.6% | L1 | 11.4% | 11.0% | 4 | GOOD | minicpm5-2b-m4-bf16-agent-v1 |
| `gemm.bf16` | M*xK4096xN4096 | tflops | **100.5%** | M1024 | M448 | n/a | 71.3% | M64 | 81.1% | n/a | 5 | GOOD | qwen-image21-* |
| `softmax.f32` | B1 H32 *x* | gbs | **97.9%** | 2304x2359 | 1024x1079 | 101.1% | 6.6% | 55x55 | 40.4% | 20.0% | 4 | GOOD | qwen-image21-* |
| `elem.add` | T*xD12288 | gbs | **95.5%** | T4096 | T4096 | 113.6% | 0.4% | T1 | 1.1% | 1.4% | 6 | GOOD | qwen-image21-* |
| `gemm.bf16` | M*xK12288xN4096 | tflops | **94.7%** | M448 | M448 | n/a | 75.0% | M64 | 78.4% | n/a | 5 | GOOD | qwen-image21-* |
| `gemm.bf16` | M*xK2048xN2048 | tflops | **93.9%** | M4096 | M2304 | n/a | 38.0% | M64 | 51.3% | n/a | 5 | GOOD | minicpm5-2b-m4-bf16-agent-v1 |
| `gemm.q4_g64` | M*xK4096xN4096 | tflops | **89.6%** | M448 | M448 | n/a | 68.9% | M64 | 78.0% | n/a | 10 | GOOD | qwen-image21-* |
| `gemv.bf16` | M1xK*xN4096 | gbs | **86.8%** | K12288 | K12288 | 148.3% | 46.9% | K2048 | 64.5% | 141.3% | 4 | GOOD | minicpm5-2b-m4-bf16-agent-v1 |
| `elem.gelu` | T*xD12288 | gbs | **85.4%** | T4096 | T2304 | 101.6% | 0.4% | T1 | 2.2% | 1.2% | 6 | GOOD | qwen-image21-* |
| `gemm.q8_g64` | M*xK2048xN2048 | tflops | **85.3%** | M4096 | M2304 | n/a | 38.0% | M64 | 51.3% | n/a | 5 | GOOD | minicpm5-2b-m4-bf16-agent-v1 |
| `cast.bf16_to_f32` | T*xD4096 | gbs | **84.9%** | T4096 | T4096 | 145.1% | 46.3% | T448 | 78.3% | 139.3% | 4 | GOOD | qwen-image21-* |
| `gemm.q4_g64` | M*xK12288xN4096 | tflops | **84.1%** | M2304 | M448 | n/a | 77.9% | M64 | 81.4% | n/a | 5 | GOOD | qwen-image21-* |
| `sdpa.prefill.d128` | H32 Tq* Tkv* D128 | tflops | **83.9%** | Tq2304 | Tq1024 | n/a | 65.5% | Tq448 | 70.6% | n/a | 5 | GOOD | qwen-image21-* |
| `conv1d.depthwise.k4` | T* C8192 | gbs | **81.6%** | T3514 | T3514 | 139.4% | 0.9% | T1 | 14.2% | 2.8% | 5 | GOOD | clef-flash9b-4bit-m4-text-b1-4k-v1 |
| `layer_norm` | T*xD4096 | gbs | **79.5%** | T4096 | T4096 | 135.7% | 0.2% | T1 | 0.4% | 0.5% | 6 | GOOD | qwen-image21-* |
| `rms_norm` | T*xD4096 | gbs | **77.8%** | T4096 | T4096 | 132.9% | 0.2% | T1 | 0.4% | 0.5% | 6 | GOOD | qwen-image21-* |
| `elem.add` | T*xD4096 | gbs | **76.3%** | T2304 | T2304 | 130.2% | 0.2% | T1 | 1.3% | 0.6% | 6 | GOOD | qwen-image21-* |
| `sdpa.decode.d128` | H32/kv32 Tkv* D128 | gbs | **74.3%** | Tkv4096 | Tkv4096 | 126.9% | 32.6% | Tkv512 | 52.3% | 98.1% | 4 | GOOD | qwen-image21-* |
| `elem.gelu` | T*xD4096 | gbs | **70.0%** | T4096 | T2304 | 119.6% | 0.1% | T1 | 1.3% | 0.4% | 6 | GOOD | qwen-image21-* |
| `sdpa.prefill.d256` | H16/kv4 T* D256 causal | tflops | **68.7%** | T3514 | T3514 | n/a | 27.1% | T367 | 29.7% | n/a | 4 | GOOD | clef-flash9b-4bit-m4-text-b1-4k-v1 |
| `copy.contiguous` | T*xD4096 | gbs | **68.5%** | T2304 | T2304 | 117.0% | 33.1% | T448 | 58.9% | 99.6% | 4 | GOOD | qwen-image21-* |
| `transpose.bhtd` | B1 H32 T* D128 | gbs | **65.4%** | T4096 | T4096 | 111.7% | 36.5% | T448 | 70.7% | 109.9% | 4 | GOOD | qwen-image21-* |
| `conv1d.depthwise.k4` | T* C4096 | gbs | **65.4%** | T3514 | T3514 | 111.6% | 0.5% | T1 | 5.2% | 1.4% | 5 | GOOD | minicpm-ocr-jev-m1pro-bf16-v1（仅形状；在 M4 上测，非其宿主） |
| `rms_norm` | T*xD2048 | gbs | **63.8%** | T4096 | T4096 | 108.9% | 0.1% | T1 | 0.2% | 0.2% | 6 | GOOD | minicpm5-2b-m4-bf16-agent-v1 |
| `rope.d256` | H16 T* D256 | gbs | **62.9%** | T2304 | T2304 | 107.3% | 0.2% | T1 | 12.3% | 0.5% | 5 | GOOD | clef-flash9b-4bit-m4-text-b1-4k-v1 |
| `gemv.q4_g64` | M1xK*xN4096 | gbs | **62.0%** | K12288 | K12288 | 186.6% | 23.1% | K2048 | 43.9% | 69.4% | 4 | GOOD | minicpm5-2b-m4-bf16-agent-v1 |
| `rope.d128` | H32 T* D128 | gbs | **60.8%** | T2304 | T2304 | 103.7% | 0.1% | T1 | 0.3% | 0.3% | 5 | GOOD | qwen-image21-* |
| `embed.gather` | L* V130560 D2048 | gbs | **47.6%** | L2304 | L2304 | **143.4%** | 0.0% | L1 | 0.1% | 0.1% | 5 | MARGINAL | minicpm5-2b-m4-bf16-agent-v1 |
| `elem.silu` | T*xD12288 | gbs | **40.2%** | T4096 | T2304 | **47.9%** | 0.3% | T1 | 0.7% | 0.9% | 6 | MARGINAL | qwen-image21-* |
| `sdpa.decode.d256` | H16/kv4 Tkv* D256 | gbs | **39.2%** | Tkv3514 | Tkv3514 | **118.1%** | 7.6% | Tkv367 | 14.9% | 22.9% | 4 | LOW | clef-flash9b-4bit-m4-text-b1-4k-v1 |
| `elem.silu` | T*xD4096 | gbs | **36.4%** | T4096 | T2304 | **62.2%** | 0.1% | T1 | 0.6% | 0.4% | 6 | LOW | qwen-image21-* |
| `sdpa.prefill.d128` | H32 Tq55 Tkv55 D128 | gbs | 8.6% | — | — | 25.9% | 8.6% | Tq55 | 16.1% | 25.9% | **1** | 不可引用 | qwen-image21-* |

**档数 <4 的曲线（不满足判据 3，其「平台值」不得当平台引用）：**
`sdpa.prefill.d128` 的**带宽 regime** 只有 Tq=55 一档（生产的 text 前缀长度）。
一个点分不出平台与小 shape，所以报告里不把 8.6% 当平台值引用。同一个 op 的**计算
regime**（Tq≥448）有 5 档，平台 83.9%，那一条才是可引用的。

**曲线级计数：GOOD 27 / MARGINAL 2 / LOW 3（共 32 条）。GOOD 组平台区间 60.8%–104.9%。**
**op 类级计数（取每类最高曲线，仅计 ≥4 档者）：GOOD 20 / MARGINAL 2 / LOW 1（共 23 类）。**

---

## 5. 低于线的 op：逐条机制

PLAN §6 要求 MARGINAL 和 LOW **必须给机制，不得直接算作「好」，也不得悄悄换指标**。
下面每一条的主分母仍是 §1.2 的平台值，机制证据是**另外测的 cell**，不是换算。

### 5.1 `elem.silu`（36.4% / 40.2%）—— 未融合的两个 kernel，是会计口径

这是本轮唯一一个**同尺寸基也救不回来**的 op：201 MB 的流量下同尺寸基只有 47.9%，
而同样 201 MB 的 `elem.add` 是 95.5%、`elem.gelu` 是 85.4%。所以这不是尺寸问题。

在 `elementwise.decomposition` 段把 `x*sigmoid(x)` 拆开测（T4096×D12288，31 reps）：

| cell | 中位时间 | GB/s（理想流量口径） | 占本机可实测峰 |
|---|---|---|---|
| `elemdec.sigmoid_only` | 2.2658 ms | 88.9 | **91.9%** |
| `elemdec.mul_only` | 3.3097 ms | 91.2 | **94.3%** |
| `elemdec.silu_composite`（= `elem.silu`） | 5.1725 ms | 38.9 | 40.2% |
| `elemdec.silu_actual_traffic`（同一次调用，按两 kernel 真实流量计） | 5.1978 ms | 96.8 | **100.1%** |

**两个 kernel 各自都在平台上（91.9% / 94.3%）。** 组合体 5.1725 ms 与两段之和
5.5755 ms 相差 7.2%，说明确实是两次独立的内存往返，没有被融合掉。
把流量按真实的两趟计，同一次调用达到 **100.1%**。

**结论**：`elem.silu` 的低数字是**本报告统一采用的理想流量口径**与**MLX 实际执行
两个 kernel** 之间的差，不是内核质量问题。**真实的空间是融合**：若 sigmoid 与 mul
融成一个 kernel，理想流量下该调用可从 5.17 ms 降到约 2.2 ms（按 95% 的 `elem.add`
水平外推，201 MB ÷ 92 GB/s）。这是**纸面外推，未测**。

**本轮不给端到端份额数字。** 理由有二：(a) MLX 在 `mx.compile` 或 `nn.silu` 的
`fast` 路径下是否已经融合了它，本轮既没查源码也没测；(b) 生产图里它是否与相邻的
gate/up mul 一起被融，同样没测。所以这条只登记为「存在一个可验证的融合缺口」，
留给后续轮次按 `enginetailor-measurement-design` 的口径单独验。

### 5.2 `embed.gather`（47.6%）与 `sdpa.decode.d256`（39.2%）—— 受搬运尺寸限制

二者的生产流量都很小。带宽天花板**本身是尺寸的函数**（§1.2：4 MB 只有 32.1 GB/s，
是 1 GiB 平台的 33%）。按同尺寸基重算：

| op | 生产档 | 流量 | 实测 | 对 1 GiB 平台 | **对同尺寸基** |
|---|---|---|---|---|---|
| `embed.gather` | L2304 V130560 D2048 | 18.9 MB | 46.1 GB/s | 47.6% | **143.4%** |
| `embed.gather` | L1024 | 8.4 MB | 31.7 GB/s | 32.7% | 98.6% |
| `sdpa.decode.d256` | H16/kv4 Tkv3514 | 14.4 MB | 38.0 GB/s | 39.2% | **118.1%** |
| `sdpa.decode.d256` | Tkv1873 | 7.7 MB | 26.7 GB/s | 27.6% | 83.0% |
| （对照）`sdpa.decode.d128` | Tkv4096 | 67.1 MB | 71.9 GB/s | 74.3% | 126.9% |
| （对照）`rope.d128` | H32 T2304 | 37.8 MB | 58.8 GB/s | 60.8% | 103.7% |

**两个都已经超过纯搬运 kernel 在同样字节数下的速率**（143.4% / 118.1%）。
`embed.gather` 甚至是随机索引的 gather，比顺序 copy 更难，仍然超过。

**结论**：这不是「MLX 的 gather / decode SDPA 内核差」，是「decode 阶段的 KV 与
embedding 搬运量本来就只有十几 MB，这个尺寸下任何 kernel 都到不了 1 GiB 的平台」。
**要提高它们对 1 GiB 平台的比值，唯一的办法是增大单次搬运量（更大 batch、更长
上下文），不是改内核。**

同一机制也解释了三个勉强过线的 op：`rope.d128`（60.8%）、`transpose.bhtd`（65.4%）、
`copy.contiguous`（68.5%）的同尺寸基分别是 103.7% / 111.7% / 117.0%，
**全都已经打平或超过流式 kernel**。

### 5.3 `sdpa.prefill.d256`（68.7%）—— 过线，但记下一条已知事实

`clef-flash9b` 的 d256 prefill 过线（68.7%），但它的曲线形状与别的 op 都不一样：
T367 / T853 / T1873 三档是 **27.1% / 32.3% / 35.1%**，缓慢爬升，然后 T3514 一跳到
**68.7%**，接近翻倍。这不是普通的「小 shape 被提交开销主导」—— 那种曲线应该是
平滑收敛，而不是在最后一档突变。

这与 #481 / #482 已记录的事实一致：**MLX 对 `head_dim=256 && q_len>8` 的 prefill
主动选 unfused SDPA**。本轮**没有强制 fused 重测**（那会超出「普查」范围，
且 #482 已经做过，实测 lane 2.0%），所以**这个跳变的成因本轮未测**，只把曲线登记在案。

---

## 6. 超过 100% 的 cell —— 分母/流量类别不匹配的证据，不是「超过极限」

| op | shape | 指标 | 对 `C_bw_rw` | 对 `C_bw_read`（纯读基） | 实测 |
|---|---|---|---|---|---|
| `cross_entropy` | L1024 V130560 | gbs | 104.9% | **99.8%** | 101.5 GB/s |
| `gemm.bf16` | M1024xK4096xN4096 | tflops | 100.5% | — | 3.644 TFLOP/s |
| `elemdec.silu_actual_traffic` | T4096xD12288 | gbs | 100.1% | 95.2% | 96.8 GB/s |

三条各有解释，**都没有改分母**：

1. **`cross_entropy` 104.9%**：它是**读主导**的归约（读 1024×130560 的 logits，
   写一个标量），而 `C_bw_rw` 是读写各半的 copy 天花板。换成纯读天花板
   `C_bw_read` = 101.7 GB/s 就是 **99.8%** —— 严丝合缝。**预登记的分母保持不变**
   （PLAN §1.2），这一列是诊断，说明 104.9% 是流量类别不匹配而非超限。
2. **`gemm.bf16` 100.5%**：3.644 TFLOP/s vs `C_compute` 3.6266（取自 1024³）。
   天花板本身的离散度是 7.6%，0.5% 远在噪声内。这恰恰说明**分母取对了** ——
   生产 GEMM 与天花板 matmul 跑的是同一个内核。
3. **`elemdec.silu_actual_traffic` 100.1%**：见 §5.1，同样在 `C_bw_rw` 的
   离散度内，且 `C_bw_rw` 本身是下界（§1.3）。

---

## 7. 旁证：量化 GEMM 的融合分解（不是利用率）

顺带测了 `qmm` 的融合价值，用于核对 #481 的方向判断。不是本轮的判据对象。

| M | 融合 qmm (ms) | 两段式 dequant+matmul (ms) | 融合/两段式 | dequant 单独 (ms) |
|---|---|---|---|---|
| 1（decode） | 0.2783 | 1.0452 | **0.266** | 0.6907–0.7835 |
| 448（prefill 短） | 4.7143 | 4.8003 | 0.982 | 同上 |
| 2304（prefill 长） | 23.4447 | 22.1665 | **1.058** | 同上 |

**decode 的融合价值是 3.8×**（权重流量被省掉一整趟）；**prefill 长档融合反而慢
5.8%** —— M=2304 时权重被复用 2304 次，dequant 的一次性成本摊薄了，而融合 kernel
的算力（3.298 TFLOP/s）低于纯 BF16 GEMM（3.488）。这与 §4 里
`gemm.q4_g64` 平台 84–90% 低于 `gemm.bf16` 94–100% 是同一件事的两种看法。

---

## 8. 设备纪律与复跑

### 8.1 设备账

| 项 | 值 |
|---|---|
| 预算 | 40 min |
| 第一遍 wall | 8.4 s |
| 第二遍（最终）wall | **43.06 s** |
| 合计 | **51.5 s**（预算的 2.1%） |
| 排队等锁时间 | 不计入（按仓内惯例） |
| `device_runs` | 2 |

两把锁：`/tmp/enginetailor-metal.lock` + `~/.cache/enginetailor/metal-measure.lock`，
经 `python -m orchestrate.lock_run` 持有，默认 sorted+blocking 公平排队。

### 8.2 swapouts 与热

**16 个段，swapouts Δ 全部 = +0，thermal 全程 = 0，无 VOID 段，
`stopped_early_at = None`。** 每段前后各取一次 `vm_stat`，Δ>2000 页即把该段判 VOID；
本轮一次都没触发。磁盘：**零落盘张量**，全部用 `mx.random.normal` 直接在目标 dtype
生成（最大单块 130560×2048 bf16 ≈ 535 MB，不经过 f32 临时量）。

| 段 | cells | wall s | swapouts Δ | thermal |
|---|---|---|---|---|
| ceilings | 0 | 4.63 | +0 | 0 |
| submission_floor | 0 | 0.07 | +0 | 0 |
| gemm.bf16 | 15 | 11.03 | +0 | 0 |
| gemv.decode | 8 | 0.24 | +0 | 0 |
| gemm.quantized | 20 | 14.89 | +0 | 0 |
| sdpa.prefill | 10 | 5.63 | +0 | 0 |
| sdpa.decode | 8 | 0.18 | +0 | 0 |
| norm | 18 | 0.27 | +0 | 0 |
| elementwise | 36 | 1.30 | +0 | 0 |
| elementwise.decomposition | 4 | 0.61 | +0 | 0 |
| softmax | 4 | 0.80 | +0 | 0 |
| rope | 10 | 0.14 | +0 | 0 |
| conv1d | 10 | 0.23 | +0 | 0 |
| quantized.decomposition | 9 | 1.92 | +0 | 0 |
| gather_and_ce | 9 | 0.68 | +0 | 0 |
| layout | 12 | 0.29 | +0 | 0 |

### 8.3 怎么复跑

```bash
# 必须持两把 Metal 锁
python -m orchestrate.lock_run \
  --lock /tmp/enginetailor-metal.lock \
  --lock ~/.cache/enginetailor/metal-measure.lock \
  -- /Users/haiyan-mini/Agent4Kernel/clef-m4-env/bin/python \
     experiments/mlx-op-utilization-20261117/probe_ops.py \
     --out /tmp/census.json --budget-s 2400 --reps 31

# 表格全部由 JSON 机械生成，不手写
/Users/haiyan-mini/Agent4Kernel/clef-m4-env/bin/python \
  experiments/mlx-op-utilization-20261117/make_report.py --census /tmp/census.json
```

`--device cpu` 可在不占 GPU 的情况下验证脚本本身（会打 WARNING 并把 device 写进 JSON）。
`census.json` 按 `.gitignore` 的 `runs/*/` 规则不跟踪；跟踪的是脚本、PLAN、本文与 META。

**环境**：MLX **0.32.3**，`/Users/haiyan-mini/Agent4Kernel/clef-m4-env/bin/python`，
device `Device(gpu, 0)`，reps 31，173 个 cell。

---

## 9. 限制（必须随结论读）

1. **`C_bw_rw` 未进平台**（512 MB → 1 GiB 还涨 3.2%）。真实带宽峰 ≥ 96.7 GB/s，
   所以**所有带宽利用率是上界**。1 GiB 是本机 24 GB 内存下的实际上限。
2. **bytes 按理想流量计**，真实流量 ≥ 理想流量，所以带宽利用率同时也是**下界**。
   两个方向不互相抵消。唯一被这条实质影响的结论（`elem.silu`）已单独用真实流量测过。
3. **`util_floor_sub` 是上界**：提交地板里含少量真实 kernel 时间，扣多了。
4. **单次 run，没有跨 run 复现**。离散度随每个数字报出（天花板 matmul 1.4%–7.6%；
   stream 的离散度很大 —— 55%–102% —— 因为首样本含分配与冷页；取的是中位数，
   且 1 GiB 值与仓内独立测量 96.67 GB/s 吻合到 0.03%）。
5. **`conv1d.depthwise.k4 T* C4096` 的形状来自 minicpm-ocr-jev-m1pro-bf16-v1，
   但在 M4 上测**，不是它的宿主机（M1 Pro）。只能当形状覆盖，不能当该 target 的
   利用率。表里已标注。
6. **`sdpa.prefill.d128` 的带宽 regime 只有 1 档**，不满足判据 3，其 8.6% 不作
   平台值引用。
7. **没有测 `mx.compile` 下的数字**。全部是 eager 逐 op 调用，每个样本含一次提交
   和一次完成同步。生产图里的融合与批量提交会改变绝对时间；本轮的利用率回答的是
   「单个 op 的内核本身离本机峰有多远」，不是「端到端还剩多少」。后者是 #476 的题目。
8. **`elem.silu` 的融合收益只有纸面外推，没有端到端数**（§5.1 末）。
9. **shape 来自四个 target 的仓内 spec，但每个 op 只覆盖了其中出现的形状族**，
   不是穷举。小 shape 档里的 M64 / Tq1536 / Tq3072 等标为 `synthetic-small`，
   只用于画曲线，不代表生产形状（PLAN §5 允许，表中「来源」列只取非 synthetic 的）。
