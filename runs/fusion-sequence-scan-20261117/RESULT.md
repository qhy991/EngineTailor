---
run: fusion-sequence-scan-20261117
issue: 492
round: 105-B
kind: 未融合多 kernel 序列普查（只测不改；无融合实现、无模型加载）
device_runs: 3（1 GPU smoke + 2 正式；run 1 因汇总单位缺陷作废，最终表来自 run 2）
device_time: ~83 s（smoke 3.4 s + run 1 40.3 s + run 2 39.6 s；预算 20 min）
lock_held: /tmp/enginetailor-metal.lock + ~/.cache/enginetailor/metal-measure.lock
base: 29ec6d66
verdict: 6 条候选中没有额外的可实施融合缺口；SiLU 是孤例（且它在 compiled 生产块里已被融合）
date: 2026-11-17
---

# RESULT — 第 105-B 轮：未融合多 kernel 序列普查

一个脚本（`experiments/fusion-sequence-scan-20261117/probe_sequences.py`）、
一份机械报表（`make_report.py`）、一份报告（本文）。判据、流量口径、同尺寸基、
`mx.compile` 融合判据在任何测量之前写定于
`experiments/fusion-sequence-scan-20261117/PLAN.md`（`86eb4545`；步进口径修订
`95aea60c`；脚本 `7def034b`；测量后的分析修订 `69201395`，两条都在最终 run 之前）。

## 0. 结论

**6 条候选、3 条在各自生产口径下仍低于同尺寸基的带宽序列（B 73.4%、C 75.2%、D 96.5%），
但 C/D 已经融合，B 是唯一真正未融合的带宽受限序列；B 的 space 只占生产一步的 0.09%，
低于预登记的 1% 门槛。所以没有额外的可实施缺口。**

> **SiLU 是孤例（无可实施缺口）。**

比这句话更强的观察是：**`elem.silu` 的 #488 缺口在 compiled 生产块里也不存在。**

- `A.silu_mul`：eager **3.0780 ms** → `mx.compile` **1.9540 ms**（中位降 **36.52%**，
  稳态中位 36.52%，min 37.94%，三个稳健估计一致）。#488 的 36–40% 是 **eager-only**
  数字；qwen-image21 的 image step 由 `mx.compile(self._image_forward)` 包住
  （`qwen21_transformer.py:111-113`），fc25 每 block 也是 `mx.compile(forward)`
  （`fc25/candidate/engine.py:133-161`）。**不能把 eager 的 SiLU 缺口外推成生产缺口。**
- **唯一的未融合序列是 B（residual add → norm）**：compiled 与 eager 都是两 kernel
  （1.2317 vs 1.2320 ms，编译融合 0.02%）；space **0.3280 ms/block**，
  占该序列 **26.63%**，但只占完整一步 **0.09%**（11170 ms/step 的分母，见 §2.6）。
  低于预登记的 1% 门槛 → **不做**。
- `A`/`E` 是 compute-bound：A 的流量差额 3.7712 ms（1.93% 序列 / 1.08% 步进）但
  compute floor 192.60 ms 已占满 195.60 ms；E 的 layout 是 view（0 ms 差额），
  chain 112.37 ms vs compute floor 110.25 ms。内存差额不在关键路径上。
- `C`/`D`/`F` 已融合：C 的 geometry 每 prompt 一次并缓存、apply 是单 kernel；
  D 的 softmax 在 SDPA 内、`mx.softmax` 是单 primitive；F 是 `mx.fast.cross_entropy`
  单 kernel（eval-only）。

**Top-1 近似缺口（not worth）**：B，0.3280 ms/block，26.63% of sequence，
0.09% of step。完整数字见 §3。

---

## 1. 分母：全部本机实测，不用 datasheet

本机：Apple M4（Mac16,10，16 GiB），macOS 27.0.1，MLX **0.32.3**，
`/Users/haiyan-mini/Agent4Kernel/clef-m4-env/bin/python`（Python 3.12.10）。
qwen-image21 的 mflux pin 是 `f0bf9cf0506a2ae15115af1c72e3dc0093e41597`；
**没有加载 mflux / 任何权重**，序列用随机张量按源码结构复现。

| 量 | 值 | 测法 | 离散度 |
|---|---|---|---|
| matmul bf16 4096³ | 3.6054 TFLOP/s | 9 reps 中位 | 40.2%（一个冷样本） |
| matmul bf16 2304×4096×4096 | **3.6126 TFLOP/s** | 9 reps 中位 | 3.2% |
| matmul bf16 1024×4096×4096 | 3.6063 TFLOP/s | 9 reps 中位 | 8.8% |
| matmul bf16 8192³ | 3.5916 TFLOP/s | 5 reps 中位 | 1.2% |
| stream R+W 4 MB | 33.6 GB/s | `mx.negative` | 69.4% |
| stream R+W 16 MB | 63.2 GB/s | 同上 | 65.9% |
| stream R+W 64 MB | 83.6 GB/s | 同上 | 69.6% |
| stream R+W 256 MB | 94.8 GB/s | 同上 | 161.8% |
| stream R+W 512 MB | 94.9 GB/s | 同上 | 95.6% |
| **stream R+W 1024 MB** | **97.2 GB/s** | 同上 | 470.9% |
| stream read 512 MB | 101.6 GB/s | `mx.sum`（仅诊断） | 13.8% |
| 提交地板 `t_floor` | **0.1197 ms** | 1/16/256/4096 元素 ×99 reps 中位 | 跨度 0.0500 ms，**shape-independent=False** |

- `C_compute` = **3.6126 TFLOP/s**（取 4 个 matmul 形状最好者）
- `C_bw_rw` = **97.2 GB/s**（取 R+W 扫描最好者；512→1024 MB 只差 2.36%，脚本判
  `stream_rw_plateaued=True`）
- `C_bw_read` = 101.6 GB/s（仅诊断，不作主分母）
- `AI*` = **37.15 FLOP/byte**

**两个独立对照（不同轮次）**：#488 在同一台机器上量到 `C_compute` 3.6266 TFLOP/s、
`C_bw_rw` 96.7 GB/s。本轮是 **−0.39% / +0.55%**，两次独立进程吻合；这也说明分母没有
被这轮的冷样本系统性推歪（4096³ 的 40.2% 与 1 GiB 的 470.9% 都是单样本离群，
中位仍落在预期带内）。

**`t_floor` 不满足形状无关**（n=1 的 0.1539 ms 明显高于 n≥16 的 0.10–0.13 ms），
所以本文**没有把地板从任何主数字里扣掉**；它只是诊断列。这一点与 #488 不同，如实报告。

---

## 2. 方法（照抄 #488 诊断 2；测量前写定）

### 2.1 理想/实际流量

- **实际流量 `W_actual`** = 生产图中每个 op 各自读写的字节数之和（每个 op 各读各写，
  中间张量按真实 dtype/shape 计；见 PLAN §3 的逐候选公式）。
- **理想流量 `W_ideal`** = 融成一个执行域后只保留序列边界的读写：外部输入各读一次、
  外部输出各写一次、权重各读一次，中间张量不落 global memory。
- **差额 `ΔW = W_actual − W_ideal`**；按同尺寸基折算成 `Δt_mem`。

### 2.2 同尺寸基

`B_base(W) = max{ stream R+W gbs : rung.mb <= W/MB }`（不超过该字节数的最大扫描档；
<4 MB 用 4 MB 档）。主分母仍是平台值；同尺寸基是诊断，和 #488 一致。

### 2.3 roofline 护栏（为什么不能只看 ΔW）

MLP/attention 含大 GEMM/SDPA，它们的理想时间由计算地板决定，`ΔW` 不能直接兑现：

```
AI = FLOPs / W_actual;   AI* = C_compute / C_bw_rw = 37.15
AI >= AI*  → compute-bound：报告 Δt_mem 及 Δt_mem/t_meas，不把它当可回收时间
AI <  AI*  → bandwidth-bound：按 u_seq = (W_ideal/t_meas)/B_base(W_ideal) 判
```

`Δt_mem/t_meas < 5%` 的 compute-bound 序列判「即使全额回收也不到序列时间的 5%」。
5% / 1% 都是**报告阈值**，不是验收规则。

### 2.4 「值得做」的预登记条件

带宽受限 + 生产路径未融合 + `u_seq < 100%` + `space_ms >= 5% × t_meas` +
`space_frac_step >= 1%`（`space × units_per_step / step_ms`；qwen 的 step 是
11170 ms = 32 blocks × 349 ms，minicpm 是 33.0 ms/token × 42 layers）。
外部分母来自 `fc25/README.md:137-140`、`fc25/protocol.json:6`、`EXPERIENCE.md:4`，
只用于折算，**不是本轮测量**。

### 2.5 `mx.compile` 融合怎么判

对相邻 elementwise 子链分别测 eager 与 `mx.compile`，比较三个稳健统计量
（全样本中位、去掉前 5 个样本的稳态中位、min）；三者都 ≥5% 降幅才判「compiled 融合」。
预登记的 max-min spread 被单个冷样本放大（silu eager 24.9% / compiled 42.5%），
原始 `2×spread` 噪声项因此不可用；改用三个稳健估计是**收紧**，原始 drop/spread
仍随 JSON 报出。见 PLAN §9。

---

## 3. 主表

`W_ideal/W_actual` 单位 MB；`u_seq` 只对带宽受限序列有意义，`n/a` = compute-bound。
`space` 是「实际 − 同尺寸基理想」；已融合行的 space 不当作缺口（表中显示 `—`）。
`% 步进` 用外部分母折算，**不是本轮测量**。

| id | 序列 | 源层 | shape | 理想 MB | 实际 MB | ΔW MB | 实测 ms | 理想 mem ms | u_seq | regime | 已融合? | 值得做? | space ms | % 序列 | % 步进 |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---|---|---|---:|---:|---:|
| A | gate/up GEMM → silu*proj → down GEMM | qwen-image21 mflux MLP / fc25 block | M2304 K4096 I12288 bf16 | 339.7 | 698.4 | 358.6 | 195.6015 | 3.5850 | n/a | compute | no | no | 3.7712 | 1.93% | 1.08% |
| B | residual add → norm | qwen-image21 block add→img_norm2 | T2304 D4096 bf16 | 75.5 | 94.4 | 18.9 | 1.2317 | 0.9036 | **73.37%** | bandwidth | no | no | 0.3280 | 26.63% | 0.09% |
| B2 | residual add → rms_norm (decode) | minicpm5 decode | T1 D2048 bf16 | 0.020 | 0.025 | 0.004 | 0.1794 | 0.0006 | n/a | bandwidth (launch) | yes | no | — | — | — |
| C | rope cos/sin → apply (q,k) | qwen-image21 rope geometry→apply | H32 T2304 D128 bf16 | 75.5 | 75.5 | 0.0 | 1.2020 | 0.9035 | 75.17% | bandwidth | yes | no | — | — | — |
| D | softmax max→sub→exp→sum→div | qwen-image21 SDPA / mx.softmax | B1 H32 2304×2359 f32 | 1391.4 | 4869.9 | 3478.5 | 14.8245 | 14.3101 | 96.53% | bandwidth | yes | no | — | — | — |
| E | qkv → reshape/transpose → SDPA → transpose/reshape → out | qwen-image21 attention layout | M2304 H32 Tkv2359 D4096 bf16 | 323.9 | 323.9 | 0.0 | 112.3668 | 3.4175 | n/a | compute | no | no | 0.0000 | 0.00% | 0.00% |
| F | cross-entropy log-softmax → gather | MLX cross-entropy | L1024 V130560 f32 | 534.8 | 1604.3 | 1069.5 | 5.4435 | 5.6431 | 103.67% | bandwidth | yes | no | — | — | — |

**逐 op 明细（31 cells）** 见 §8 的机械报表输出；关键分解如下。

---

## 4. 逐候选机制

### A. `gate/up GEMM → silu*proj → down GEMM`（qwen-image21，M2304）

源层：mflux `qwen21_feed_forward.py:20-23`（`gate, proj` 后 `self.out(nn.silu(gate) * proj)`），
生产由 `qwen21_transformer.py:111-113` 的 `mx.compile(self._image_forward)` 包住；
fc25 的同一路径在 `fc25/candidate/engine.py:151-157`，每 block `mx.compile(forward)`。
我们自己的 C011 引擎已把 gate/proj/silu 融进 MPP epilogue
（`enginetailor/models/qwen_image21/engine.py:456-520`）。

实测：

| cell | ms | 说明 |
|---|---:|---|
| gate GEMM | 64.4838 | 3.597 TFLOP/s |
| up GEMM | 64.1625 | 3.615 TFLOP/s |
| down GEMM | 66.9608 | 3.464 TFLOP/s |
| silu*proj eager | 3.0780 | sigmoid + mul，两个 kernel |
| silu*proj compiled | **1.9540** | 一次 `mx.compile` 子链，−36.52% |
| chain eager | 199.1321 | 4 ops |
| chain compiled | **195.6015** | 生产口径 |

`W_ideal = 339.7 MB`，`W_actual = 698.4 MB`，`ΔW = 358.6 MB`，`Δt_mem = 3.7712 ms`。
`AI = 996.3 ≫ AI* = 37.15`，`compute floor = 192.60 ms`。195.60 ms 的实测里，
计算已占 192.60 ms；3.77 ms 的流量差额**不在关键路径上**，而且中间张量在 GEMM
边界上（compile 不跨 GEMM 融合）。**不做。**

**关键子结论**：`silu*proj` 的 eager 缺口在 compiled 生产块里被消掉（3.078 → 1.954 ms）。
#488 的 `elem.silu` 36.4% / 40.2% 是 eager-only；**105-A 若在 compiled 路径上做，
应先确认它要回收的缺口是否真实存在**（本轮只提供证据，不替 105-A 下结论）。

### B. `residual add → norm`（qwen-image21，T2304 D4096）

源层：mflux `qwen21_transformer_block.py:43-47`
（`hidden_states = hidden_states + ...` 后 `img_norm2(hidden_states) * (1+scale2)`；
LayerNorm 是 `affine=False`），compiled 同上。

| cell | ms | GB/s |
|---|---:|---:|
| add | 0.8791 | 64.4 |
| layer_norm | 0.6761 | 55.8 |
| chain eager | 1.2320 | 76.6 |
| chain compiled | **1.2317** | 76.6 |
| eager 逐 op 和 | 1.5552 | —（isolated cells 的冷/分配差异） |

`mx.compile` **没有**融合 add+norm（降幅 0.02%；min 的 5.49% 是噪声）。
`W_ideal = 75.5 MB`（4 趟：读 x + 读 delta + 写 residual + 写 normed；生产 fused kernel
必须同时写 residual，见 minicpm packed 的先例），`W_actual = 94.4 MB`（5 趟），
`u_seq = 73.4%`，`space = 0.3280 ms`（26.63% of sequence）。
但 **0.3280 × 32 blocks / 11170 ms = 0.09% of step**，低于 1% 门槛 → **不做**。

这是本轮**唯一真正未融合的带宽受限**序列；它也是唯一把「有缺口」和「值得做」分开的候选。
minicpm5 的同一序列已经在 admitted decode 路径里用 packed kernel 融合
（`candidate.py:115-175`），正好说明「值得做」的条件确实出现过 —— 那是在 T=1 的
42 层 decode 上（§B2），不是在 qwen-image21 的 32 block prefill 上。

### B2. `residual add → rms_norm`（minicpm5 decode，T1 D2048）

源层：`enginetailor/models/minicpm/candidate.py:115-175` 的 `_make_packed_residual_norm`
（一个 kernel 同时写 residual 和 normed×weight），由 `step_call` 的 `packed_rows`
在 `candidate.py:468,490-548,559` 使用。

孤立微基准：packed **0.1794 ms** vs eager `mx.fast.rms_norm(x+delta)` **0.1793 ms**
（差 −0.0001 ms，−0.07% of packed）。**0.32.3 上没有可测差异**；minicpm5 target
自钉 MLX 0.31.2，且它的准入 bench 才是该 lane 的权威。本轮只报「已融合」，
**不据此声称 packed kernel 快或慢**。

### C. `rope 的 cos/sin 计算 → 应用`（qwen-image21）

源层：`qwen21_rope.py:17-33` 在 `__init__` 预生成 `_cos_tables/_sin_tables`；
`qwen21_transformer.py:336-367` 按 `(text_len, latent_h, latent_w)` 缓存 geometry；
q/k 的 norm+rope 由 `fused_qk_norm_rope` 融合（`qwen21_attention.py:117-154`）。
minicpm5 同样在 `table()` 一次预计算（`candidate.py:263-282`），`block_call:409` 只取
当前行。

| cell | ms |
|---|---:|
| geometry（55 text + 64×36 image 的 gather/concat） | 0.4690 |
| rope q | 0.7496 |
| rope k | 0.7329 |
| rope q+k | 1.2020 |

**cos/sin 不是每层重算**：geometry 每 prompt 一次并跨 40 steps 缓存；如果每层重算，
按 32×0.4690 = **15.0067 ms/step**（0.13% of step），但源码与实测都表明没有这件事。
apply 是单 kernel；`u_seq = 75.2%` 是单 kernel 相对同尺寸基的效率（#488 在 37.8 MB
的单 tensor 上量到 103.7%，量纲不同，不能直接比），**不是序列缺口**。

### D. `softmax max → sub → exp → sum → div`（qwen-image21，B1 H32 2304×2359 f32）

源层：生产 attention 直接调 `mx.fast.scaled_dot_product_attention`
（`qwen21_attention.py:49-63`）；softmax 在 SDPA 内，不物化。`mx.softmax` 是单 primitive。

| cell | ms | 相对 fused |
|---|---:|---:|
| `mx.softmax` fused | **14.8245** | 1.00× |
| 手写五步 | 62.9352 | **4.24×** |
| SDPA（生产路径） | 27.3325 | — |

`W_actual = 4.87 GB`（五步 4R+3W）vs `W_ideal = 1.39 GB`（1R+1W）；
fused 的 `u_seq = 96.5%`（#488 是 97.9% / 同尺寸基 101.1%，同一量级）。
**已融合**；生产根本不物化 softmax。

### E. `qkv 投影 → reshape/transpose → SDPA → transpose/reshape → out`

源层：`qwen21_attention.py:117-158` 的 `_project`/`_unproject`；生产 qkv 用 packed
权重时是一次 GEMM（`:196-199`）。minicpm5 同样的模式在 `candidate.py:371-380,531-545`。

| cell | ms | 说明 |
|---|---:|---|
| qkv GEMM | 63.4716 | packed `x @ Wqkv.T` |
| layout in | 0.0191 | reshape+transpose，floor 级 |
| SDPA | 27.2767 | Tq2304 / Tkv2359 |
| layout out | **0.0131** | transpose+reshape，floor 级 |
| layout out + 显式 contiguous | 0.0122 | 也在 floor，未强制物化 |
| out GEMM | 21.3252 | |
| chain eager | 112.7800 | |
| chain compiled | **112.3668** | 生产口径 |

`layout_out` 与 `layout_in` 都在提交地板（0.12 ms）附近；显式 `mx.contiguous` 也没有
强制出一次 37.7 MB 的 copy。**生产里的 transpose/reshape 是 view 级**，
没有额外的内存往返；`W_ideal = W_actual`，`ΔW = 0`。整个序列 `AI = 1229.8`，
compute floor 110.25 ms，实测 112.37 ms —— **compute-bound，没有序列缺口**。
#488 的 `transpose.bhtd` 65.4% / 同尺寸基 111.7% 是**强制 contiguous** 的 cell，
不是这里的生产表达式；两者不要混用。

### F. `cross_entropy 的 log-softmax → gather`（minicpm5 vocab，L1024 V130560）

源层：MLX `mlx/nn/losses.py:107-113`：GPU + 整数 target + axis=-1 + 无 smoothing 时走
`mx.fast.cross_entropy` 单 kernel。生产生成图没有 CE（gate/bench 才有）。

| cell | ms | 相对 fused |
|---|---:|---:|
| fused fast path | **5.4435** | 1.00× |
| `mx.logsumexp` only | 5.2499 | 诊断 |
| `logsumexp + subtract + gather` | 17.0900 | **3.14×** |

`W_ideal = 534.8 MB`（1 read），`W_actual = 1.60 GB`（3 趟）；fused 的
`u_seq = 103.7%`。**已融合**；CE 是 eval-only，不作为生产缺口。
（MLX 0.32.3 没有 `mx.log_softmax`，所以手写分解是 logsumexp+subtract+gather，见 PLAN §9。）

---

## 5. 「找到 N 个额外缺口」还是「SiLU 是孤例」

按 PLAN §4 的预登记规则，`N = 0`（没有同时满足未融合 + 带宽受限 + space ≥5% 序列 +
≥1% 步进的序列）。

- **B 是唯一未融合的序列**：`u_seq 73.4%`，`space 0.3280 ms/block`，26.63% of sequence，
  但 **0.09% of step** → 不做。
- C/D 的 `u_seq` 75.2% / 96.5% 是**单 kernel 效率**，不是序列缺口（生产没有第二次
  内存往返）；C 的 geometry 缓存一次，D 的 softmax 在 SDPA 内。
- A/E 是 compute-bound；F 是 eval-only 已融合。
- **SiLU 本身**：compiled 生产路径已融合（−36.52%）；eager 的 36–40% 不外推。

**结论句：**

> **SiLU 是孤例（无可实施缺口）。** 唯一可提的额外未融合序列是 residual add→norm，
> 但它的 0.3280 ms/block 只占生产一步的 0.09%，低于预登记的 1%，不值得实现。
> 而且 SiLU 自己的 #488 缺口在 compiled 生产块里已经不存在（3.078 → 1.954 ms）。

---

## 6. 与其它轮次的关系（只陈述观察，不替它们下结论）

- **#488 / 第 104 轮**：它的 `elem.silu` 36.4%/40.2% 是 eager 逐 op 口径；本轮证明
  compiled 生产块会把它融掉。两轮不矛盾：一个测内核，一个测生产图。
- **105-A（#491，SiLU 融合）**：若该任务的目标 lane 是 `mx.compile` 的 image step /
  block，则它要回收的缺口在本轮的生产口径里已经不存在；若目标 lane 是 eager 或
  compile 未覆盖的路径，则仍然成立。**本轮的证据只能说明「compiled 生产路径已融合」，
  不能替 105-A 决定 CLOSE。**
- **105-C（#493，decode d256）**：不同的 op，本轮未触及。

---

## 7. 设备账与复跑

### 7.1 设备账

| 项 | 值 |
|---|---|
| 预算 | 20 min（1200 s） |
| GPU smoke（preflight，`--smoke`） | 3.4 s；cells 有效，但只用于脚本校验 |
| 正式 run 1 | 40.3 s；**作废**：汇总单位缺陷（bytes/base 是秒，写进 ms 漏乘 1000）；cells 保留但未使用 |
| **正式 run 2（最终）** | **39.62 s** |
| 设备合计 | **~83 s**（预算的 ~7%） |
| `device_runs` | **3**（1 smoke + 2 正式） |
| 两把锁 | `/tmp/enginetailor-metal.lock` + `~/.cache/enginetailor/metal-measure.lock`，经 `python -m orchestrate.lock_run` 排序阻塞持有 |
| swapouts | 全部 8 段 **Δ+0**；thermal 全程 0；无 VOID；`stopped_early_at=None` |
| 落盘张量 | 0；只有 `census.json` 与日志 |

### 7.2 怎么复跑

```bash
python -m orchestrate.lock_run \
  --lock /tmp/enginetailor-metal.lock \
  --lock ~/.cache/enginetailor/metal-measure.lock -- \
  /Users/haiyan-mini/Agent4Kernel/clef-m4-env/bin/python \
  experiments/fusion-sequence-scan-20261117/probe_sequences.py \
  --out /tmp/fusion-seq/census.json --budget-s 1200

/Users/haiyan-mini/Agent4Kernel/clef-m4-env/bin/python \
  experiments/fusion-sequence-scan-20261117/make_report.py \
  --census /tmp/fusion-seq/census.json
```

`--device cpu --smoke` 可验证脚本；本机 CPU 的 MLX elementwise 编译因 macOS 27 SDK
的 `arm64e.tbd` 链接失败（`ld: unknown architecture`），GPU 走 Metal 编译不受影响。

---

## 8. 逐 op 明细（run 2）

| section | op | shape | method | ms | GB/s | TFLOP/s | bytes MB | spread |
|---|---|---|---|---:|---:|---:|---:|---:|
| A | A.gate_gemm | M2304xK4096xN12288 | eager | 64.4838 | 2.7 | 3.597 | 176.2 | 3.41% |
| A | A.up_gemm | M2304xK4096xN12288 | eager | 64.1625 | 2.7 | 3.615 | 176.2 | 4.39% |
| A | A.silu_mul_eager | T2304xD12288 | eager | 3.0780 | 55.2 | — | 169.9 | 24.86% |
| A | A.silu_mul_compiled | T2304xD12288 | compiled | 1.9540 | 86.9 | — | 169.9 | 42.51% |
| A | A.down_gemm | M2304xK12288xN4096 | eager | 66.9608 | 2.6 | 3.464 | 176.2 | 2.85% |
| A | A.chain_eager | M2304 K4096 I12288 | eager | 199.1321 | 3.5 | 3.494 | 698.4 | 3.15% |
| A | A.chain_compiled | M2304 K4096 I12288 | compiled | 195.6015 | 3.6 | 3.557 | 698.4 | 1.91% |
| B | B.add | T2304xD4096 | eager | 0.8791 | 64.4 | — | 56.6 | 46.50% |
| B | B.layer_norm | T2304xD4096 | eager | 0.6761 | 55.8 | — | 37.8 | 27.81% |
| B | B.chain_eager | T2304xD4096 | eager | 1.2320 | 76.6 | — | 94.4 | 32.78% |
| B | B.chain_compiled | T2304xD4096 | compiled | 1.2317 | 76.6 | — | 94.4 | 33.01% |
| B | B.mc_eager | T1xD2048 | eager | 0.1793 | 0.1 | — | 0.020 | 40.88% |
| B | B.mc_packed | T1xD2048 | production | 0.1794 | 0.1 | — | 0.025 | 150.98% |
| C | C.geometry | text55 img64x36 | production | 0.4690 | 3.9 | — | 1.8 | 112.31% |
| C | C.apply_q | H32 T2304 D128 | eager | 0.7496 | 50.4 | — | 37.7 | 66.78% |
| C | C.apply_k | H32 T2304 D128 | eager | 0.7329 | 51.5 | — | 37.7 | 46.59% |
| C | C.apply_qk | H32 T2304 D128 | eager | 1.2020 | 62.8 | — | 75.5 | 66.49% |
| D | D.fused | B1 H32 2304x2359 | eager | 14.8245 | 93.9 | — | 1391.4 | 99.15% |
| D | D.manual | B1 H32 2304x2359 | eager | 62.9352 | 77.4 | — | 4869.9 | 20.38% |
| D | D.sdpa | B1 H32 2304x2359 | eager | 27.3325 | — | — | — | 3.40% |
| E | E.qkv_gemm | M2304 K4096 N12288 | eager | 63.4716 | 2.8 | 3.653 | 176.2 | 1.98% |
| E | E.layout_in | 1x2304x32x128 | eager | 0.0191 | — | — | 0.0 | 138.4% |
| E | E.sdpa | Tq2304 Tkv2359 H32 Dh128 | eager | 27.2767 | 2.8 | 3.266 | 76.4 | 2.99% |
| E | E.layout_out | 1x32x2304x128 | eager | 0.0131 | 2885.3 | — | 37.7 | 225.8% |
| E | E.layout_out_contiguous | 1x32x2304x128 | eager | 0.0122 | 3092.1 | — | 37.7 | 49.8% |
| E | E.out_gemm | M2304 K4096 N4096 | eager | 21.3252 | 3.3 | 3.627 | 71.3 | 3.93% |
| E | E.chain_eager | M2304 H32 Tkv2359 | eager | 112.7800 | 3.2 | 3.493 | 323.9 | 0.90% |
| E | E.chain_compiled | M2304 H32 Tkv2359 | compiled | 112.3668 | 3.2 | 3.505 | 323.9 | 1.28% |
| F | F.fused | L1024 V130560 | eager | 5.4435 | 98.2 | — | 534.8 | 26.30% |
| F | F.logsumexp_only | L1024 V130560 | eager | 5.2499 | 101.9 | — | 534.8 | 13.78% |
| F | F.manual | L1024 V130560 | eager | 17.0900 | 93.9 | — | 1604.3 | 44.45% |

---

## 9. 限制（必须随结论读）

1. **只在 MLX 0.32.3 上测**；minicpm5 target 自钉 0.31.2，B2 行不是该 lane 的判据。
2. **不加载模型 / 权重**：qwen-image21 的序列用随机张量按源码结构复现；fc25 的
   1024×576 自定义 MPP projection 不复制，A/E 用 `@` 的 BF16 GEMM 代替。序列的
   **中间流量**与 projection 内核选择无关，但绝对时间不同；不要把本文的 195.6 ms
   当作 fc25 的 MLP 实际耗时。
3. **`mx.compile` 的融合是时间推断，不是 kernel 计数**。MLX 不暴露 kernel 数；
   子链 36.5% 的降幅是强证据，但不是「kernel 数从 2 变 1」的直接观测。
4. **同尺寸基仍是理想流量口径**：真实流量 ≥ 理想流量 → 带宽利用率同时是下界；
   `C_bw_rw` 的 1 GiB 档离散度 470.9%（单样本离群），分母本身有不确定性。方向不抵消。
5. **单次最终 run**；各 cell 的 spread 随表报出。4096³ 的 40.2% 与 1 GiB 的 470.9%
   都是冷样本离群，中位数仍在预期带内；`t_floor` 形状无关性不成立，未从主数字里扣。
6. **CE 不在生成图中**；F 只确认 fast path。
7. **C/D 的 `u_seq` <100% 不是序列缺口**：C 是单 rope kernel 相对同尺寸基的效率
   （#488 在 37.8 MB 单 tensor 上量到 103.7%，本轮的 q+k 是 75.5 MB，量纲不同）；
   D 的 `mx.softmax` 是单 primitive（#488 97.9% / 同尺寸基 101.1%）。
8. **`E.layout_out_contiguous` 也在 floor**：这个 shape/测量没有强制出 37.7 MB 的
   copy，所以它不能当作「强制 contiguous」的参照；生产 `_unproject` 是 transpose+reshape
   view，与源码一致。
9. **生产步进的分母来自仓内已合并记录**（`fc25/README.md:137-140`、`EXPERIENCE.md:4`），
   不是本轮测量，只用于折算 space 的份额。
10. **只测 qwen-image21 1024×576 与 minicpm5 T1**；512×512、其他上下文长度、
    其他 target 的形状未测。结论只对这 6 条候选 × 这些 shape × 0.32.3 成立。
11. **B 的 `u_seq 73.4%` 依赖同尺寸基的档位选择**（64 MB 档 83.6 GB/s vs 256 MB 档
    94.8 GB/s）；按 `B_base(75.5 MB)=83.6` 算是 73.4%，按更大的档会更高。空间
    0.328 ms 与「0.09% of step」的结论不变（step 份额远低于 1%）。
12. **B2 的 packed vs eager 差异在 0.32.3 上小于噪声**（0.1794 vs 0.1793 ms，
    packed spread 151%）；不要把它读成融合收益或损失。

---

## 10. 未做 / 下一轮可做（都不是本轮的判据）

- 没有实现任何融合（issue 明确「普查，不实现」）。
- 没有测 512×512（M1024）的完整序列；形状变小后 B 的 step 份额会变，但 A/E 的
  compute-bound 性质不变。
- 没有测 `mx.compile` 对 B 的其它写法（例如把 add 折进 layer_norm 的自定义 kernel）；
  minicpm5 的 packed kernel 是现成先例，但 qwen-image21 的 D=4096、T=2304 版本未实现。
- 没有验证 105-A 的候选是否落在 compiled 路径上；这是 105-A 自己的前提检查。
