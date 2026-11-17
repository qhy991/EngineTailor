---
run: round105a-silu-fusion-20261117
issue: 491
round: 105-A
kind: 源码审计 + 有界机制核对（不加载模型、不改 oracle/gate、无生产代码改动）
device_runs: 3
device_time: probe 内部合计 13 s（三遍，wall ≈ 6 s/遍含 import；预算 30 min）
lock_held: /tmp/enginetailor-metal.lock + ~/.cache/enginetailor/metal-measure.lock
base: 354a5ec0（预登记与首遍）/ 9a703f9d（末遍，补外层 compile 诊断 cell）
verdict: CLOSE —— 两 kernel 只存在于裸 eager 表达式；生产 API 与三个目标均已是一 kernel
date: 2026-11-17
---

# RESULT — 第 105-A 轮：SiLU 融合（`sigmoid × mul`）

一个脚本（`experiments/silu-fusion-20261117/probe_silu.py`）、一份报告（本文）。
预登记在任何本机测量之前写定并提交（`354a5ec0`）；末遍之前只**补**了一个外层
compile 的诊断 cell（`9a703f9d`，判据未动）。本轮**不改** oracle / gate / 生产代码。

## 0. 结论：CLOSE

> **第 104 轮普查的 `sigmoid → mul` 两 kernel 结构，只存在于裸 eager 表达式
> `x * mx.sigmoid(x)` —— 也就是普查脚本里那一行。**在两个钉住的 MLX 版本
> （0.31.2 = minicpm5 目标环境；0.32.3 = qwen-image21/clef 与普查环境）里：
>
> - 生产 API `nn.silu` 本身就是 `@mx.compile(shapeless=True)`，实测**一 kernel**、
>   按一趟流量计（88.9 GB/s，本机实测平台的 92%），且与两 kernel 序列**逐位相等**
>   （`mx.array_equal` 全 True，
>   `max|Δ| = 0`）；
> - `mlx_lm.models.activations.swiglu`（两个目标环境的 llama 都调它）也已 compiled，
>   实测**一 kernel**，与裸三 kernel 表达式逐位相等；
> - 外层 `mx.compile`（candidate 的 `step_call`/`block_call` 就是这种形态）以 tracer
>   内联嵌套 compiled 函数，实测仍是**一 kernel**（3.25 ms，不是 5.2/8.4 ms）；
> - 三个被点名目标已经用到**更强**的形态：qwen-image21 与 clef 把 SwiGLU 折进 GEMM
>   epilogue（一 kernel，中间量根本不落 memory），minicpm5 走上游 compiled `swiglu`
>   （prefill 与 decode 都是一 kernel）。
>
> 因此本 op 在真实目标上的**可回收 e2e = 0**。按 issue 纪律：不写新 kernel、
> 不跑 e2e、不加载模型，直接 CLOSE。判据 ①（成本结构实测）已满足；②③ 的实现分支
> 不触发；④ 以 CLOSE 结案（issue 明确允许）。

普查自己的限制条目就写着：「MLX 是否已在某些路径下融合它、生产图里是否与相邻 mul
一起被融，本轮都未查未测」（`runs/mlx-op-utilization-20261117/META.md` Caveats）。
本轮查清并实测了这两点：**在 API 层已融合；在模型的大 compile 里不会退化。**

## 1. 成本结构实测（普查的那个 op，BF16）

两套环境 × 三遍（每遍 5 预热 + 31 样本取中位，`mx.eval` 计入区间），下面是三遍
**中位数**（范围是最小–最大遍）：

| cell（T4096×D12288） | 中位 ms | 范围（遍/环境） | 真实 HBM 流量 | GB/s |
|---|---:|---|---:|---:|
| `sigmoid` 单独（1 kernel, 1R+1W） | 2.278 | 2.255–2.367 | 201,326,592 B | 88.4 |
| `mul` 单独（1 kernel, 2R+1W，sigmoid 预算好） | 3.300 | 3.248–3.366 | 301,989,888 B | 91.5 |
| **裸表达式 `x*mx.sigmoid(x)`（2 kernel）** | **5.300** | 5.192–5.521 | 503,316,480 B | 95.0 |
| **`nn.silu(x)`（1 kernel）** | **2.265** | 2.189–2.278 | 201,326,592 B | 88.9 |
| 裸 `silu(g)*u`（3 kernel） | 8.436 | 8.230–8.654 | 805,306,368 B | 95.5 |
| `nn.silu(g)*u`（2 kernel） | 5.238 | 5.186–5.430 | 503,316,480 B | 96.1 |
| **`mlx_lm.swiglu(g,u)`（1 kernel）** | **3.258** | 3.175–3.384 | 301,989,888 B | 92.7 |
| `mx.compile` 扁平 `g*sigmoid(g)*u`（1 kernel） | 3.262 | 3.248–3.641 | 301,989,888 B | 92.6 |
| 外层 `mx.compile(mlx_lm.swiglu)`（内联） | 3.252 | 3.252–3.253 | 301,989,888 B | 92.9 |
| 外层 `mx.compile(nn.silu(g)*u)`（内联） | 3.233 | 3.209–3.256 | 301,989,888 B | 93.4 |

末两行「外层 compile」是末遍新增的诊断 cell：两套环境各一遍，范围是两环境之间的差，
不是三遍离散度。其余 cell 是三遍 × 两环境。

| cell（T4096×D4096） | 中位 ms | GB/s |
|---|---:|---:|
| 裸表达式 `x*mx.sigmoid(x)`（2 kernel） | 1.907 | 88.0 |
| `nn.silu(x)`（1 kernel） | 0.968 | 69.3（67 MB，小尺寸提交占比） |
| `nn.silu(g)*u`（2 kernel） | 1.919 | 87.4 |
| `mlx_lm.swiglu(g,u)`（1 kernel） | 1.227 | 82.1 |
| 外层 `mx.compile(mlx_lm.swiglu)`（内联） | 1.224 | 82.4 |

**中间张量字节数是 `.nbytes` 实测**（不按 dtype 猜）：
`sigmoid(x)` 在 T4096×D12288 = **100,663,296 B（96 MiB）**，在 T4096×D4096 =
**33,554,432 B（32 MiB）**。裸表达式多付的正是它的写 + 读。

数值逐位核对（两套环境、两个 shape；前四条三遍全测，末两条为末遍新增 cell；全部相同）：

| 比较 | `mx.array_equal` | `max|Δ|` |
|---|---|---|
| `nn.silu(x)` vs `x*mx.sigmoid(x)` | True | 0.0 |
| `mlx_lm.swiglu(g,u)` vs `g*mx.sigmoid(g)*u` | True | 0.0 |
| `nn.silu(g)*u` vs `mlx_lm.swiglu(g,u)` | True | 0.0 |
| 扁平 `mx.compile` SwiGLU vs `mlx_lm.swiglu` | True | 0.0 |
| 外层 compile 的 `mlx_lm.swiglu` vs `mlx_lm.swiglu` | True | 0.0 |
| 外层 compile 的 `nn.silu(g)*u` vs `mlx_lm.swiglu` | True | 0.0 |

**与普查对上了**：普查在 0.32.3 上测的裸表达式 5.1725 ms / 96.8 GB/s（真实流量），
本轮同环境同 shape 是 5.24–5.52 ms / 91–97 GB/s。新的观测是：同一个调用换成生产
API 就变成 2.27 ms，恰好一趟流量 —— 两 kernel 是**那一行裸表达式**的属性。

## 2. 三个目标的调用链审计（零设备，源码级）

| 目标 | SiLU/SwiGLU 站点 | 提交形态 | kernel 数 |
|---|---|---|---|
| qwen-image21（MLX 0.32.3） | `engine.py:456-484 _swiglu`，`engine.py:717` 绑定，`engine.py:757` MLP | 自定义 `mx.fast.metal_kernel` `qwen21_gate_proj_swiglu_device_b_mpp_64x64x64`：64×64×64 MPP matmul2d，**SwiGLU 在 epilogue 里从 accumulators 算出**，只写一次 `g*sigmoid(g)*p` | **1**（无独立 activation kernel） |
| clef-flash9b（MLX 0.32.3） | `m4a012.py:2104 _c14_create_mlp`、`2786 create_mlp` | 自定义 `a13_steel_gate_swiglu`（`m4a012.py:2119`）；epilogue `A13SwiGLU`（`m4a012.py:2061-2067`）在 MMA `store_result` 里算 `sigmoid(gate)*gate*up` | **1**（GPU 份额）；ANE 份额在融合 MIL 程序里 |
| minicpm5-2B（MLX 0.31.2 + mlx_lm 0.31.3） | 上游 `mlx_lm/models/llama.py:121` MLP；candidate `candidate.py:383`/`:548` | `mlx_lm.models.activations.swiglu` 是 `@partial(mx.compile, shapeless=True)`（`activations.py:9-11`）；`nn.silu` 同样 compiled（MLX `activations.py:134`） | **1**；decode 的大 compile（`candidate.py:559`）以 tracer 内联嵌套 compiled（实测见 §1 末两行） |

MLX 侧的机制依据（v0.31.2 与 v0.32.3 都有）：

- 融合资格 = unary/binary/ternary/broadcast：`mlx/compile.cpp` `is_fusable`
  （v0.31.2:77，v0.32.3:79）；`x*sigmoid(x)`、`silu(g)*u` 都在内。
- 嵌套 compiled 在外层 trace 时返回原始图，不产生新的 Compiled 节点：
  `compile.cpp` v0.31.2:1115-1119 / v0.32.3:1137-1141。
- 融合 kernel 的每个 tape 节点按**自己的 dtype** 生成临时量，不把中间值升到 FP32：
  `mlx/backend/metal/compiled.cpp` v0.31.2:202-212。这就是融合后仍**逐位相等**的原因。
- `mx.fast` 在 0.31.2/0.32.3 里都**没有** silu/sigmoid/gelu 激活原语（查过
  `dir(mx.fast)`）；`mx.fast.metal_kernel` 有，但结论是**不需要**：现网已是一 kernel。

**统计**：三个目标共 5 个生产 SiLU/SwiGLU 站点（qwen21 1、clef GPU 1 + ANE 1、
minicpm5 prefill 1 + decode 1），**5/5 都是一次融合**（Metal 侧 1 kernel；clef 的 ANE
份额是单个融合 MIL 程序，不是逐 op kernel）。

## 3. 为什么 CLOSE 而不是硬写一个 kernel

- 写自定义 MSL 只会重复 `nn.silu` / `swiglu` 已经做的事，或者重复 qwen21/clef 已有的
  epilogue。`metal-kernelwiki` 的 M4/MLX 0.31.2 实测（`wiki/mlx-swiglu.md`）已经比过
  三路：库内 compiled 已是 1 kernel；**BF16 custom 会改变舍入**（与两者都不是逐位
  等价，最大路径差 0.25）；M512 下 compiled 与 expression 轮次反转；结论「无模型
  收益」。本轮的位级核对与那条先例一致。
- 仓内先例同向：`recipes/m1-row4-packed-projection-with-fused-swiglu.md`（MLX
  `mx.compile` 融合 SwiGLU，byte-exact）；`recipes/gemm-swiglu-epilogue-fusion.md`
  （epilogue 融合把独立 activation kernel 删掉 —— qwen21/clef 已是这一形态）。
- e2e 上界（纸面，不编数）：若生产链真是两 kernel，minicpm5 每 token 每层多付
  `2×6144×2B = 24,576 B`，42 层 = **1.032 MB/token**；4K prompt = 4.23 GB，
  按实测组合体 96.7 GB/s ≈ **43.7 ms**（TTFT 上界）。**生产链不付这笔**，所以可回收
  e2e = 0；本轮的贡献是把这个「若」证实为假，而不是把纸面上界报成收益。

## 4. 残余站点（本轮不动，登记给后续，避免下次重查）

1. `minicpm/dspark.py:109`（DSpark 5 层 draft，`nn.silu(g)*up`）**是** 2 kernel：
   在普查 shape（T4096×D12288）上 5.24 vs 3.26 ms/层。但 draft 每次只跑 7 行，成本是
   提交而非流量：5 层 ≈ 多 5 次提交（纸面 ~15–25 µs/draft forward）；且 DSpark 是
   独立 target spec 手动选择的 lane，不在默认 agent bench 路径上。**若将来接入默认
   路径**，换成 compiled `swiglu` 即可
   （本轮已测逐位相等）。不是本 op 在默认 lane 上的缺口。
2. `clef_flash/m4a012.py:2500` GDN causal-conv → `nn.silu`：silu 本身是 1 kernel；
   把 silu 折进自定义 conv kernel 是 **conv epilogue** 杠杆（省 conv_out 一趟），
   与 census 的 `sigmoid×mul` 不是同一件事。
3. `qwen35_dlite/engine.py:116` 的 proposal 路径把 `sigmoid(g)*g*up` 写成裸表达式
   （3 kernel/层）——不同 lane，issue 未点名，仅登记。

## 5. 设备账与纪律

| 项 | 值 |
|---|---|
| 预算 | 30 min（issue 硬约束） |
| 实际 | 3 遍，probe 内部合计 **13 s**，wall ≈ 6 s/遍（含 import），≈ 预算的 1% |
| 锁 | `/tmp/enginetailor-metal.lock` + `~/.cache/enginetailor/metal-measure.lock`，经 `python -m orchestrate.lock_run` 持有 |
| swapouts | pass2/pass3 前后均 **211,862,769**（Δ=0）；Pageouts 1,630,026 不变；swap used 5182.62 MB 不变 |
| 热 | `pmset -g therm` 无 warning level（0） |
| 落盘 | 零张量；只写 JSON 到 `/tmp` |
| 模型 | 未加载；未跑 gate/bench |
| host | Mac16,10 / Apple M4 / 10 GPU cores / macOS 27.0.1 / 16 GiB；`host_check.py` load1 1.59–2.48，两把锁空闲 |

## 6. 限制（随结论读）

- **kernel 数是「流量匹配的计时 + 源码」推出来的，不是 GPU trace**：没有
  MTLCapture/profiler 计数（与普查同方法）。若需要硬计数，下一步是 6 s 的捕获。
- 只测两个普查 shape、BF16；未测 FP16/F32、非连续输入、广播、NaN/Inf。
- **没有跑 e2e**（CLOSE 的设计结果，issue 允许）。"生产链没有缺口"的依据是源码审计
  + 外层 compile 的内联实测，不是模型级 trace 或 gate。
- §3 的 43.7 ms 是纸面上界（用实测 96.7 GB/s 与该模型 config 的 I=6144/42 层），
  该 lane 的 prefill 时间本轮未测，所以没有折算成 e2e 百分比。
- §4 的 DSpark 估计是纸面（未在 7 行 draft 形态上测）。
- 主机与其他 lane 共享；设备段在锁内、swapouts 平、thermal 0，但未暂停同机其他进程。

## 7. 引用

- skills：`enginetailor-measurement-design`（host_check、cells/审计口径）、
  `enginetailor-profiling`（先命名瓶颈再改 kernel；本轮的"瓶颈"是 API 选择而非内核）。
- recipes：`m1-row4-packed-projection-with-fused-swiglu`（MLX compile 融合、byte-exact）、
  `gemm-swiglu-epilogue-fusion`（epilogue 删掉独立 activation kernel）、
  `epilogue-transcendental-lowering`（epilogue 里激活的 lowering 代价）。
- 知识库：`metal-kernelwiki` 页 `wiki/mlx-swiglu.md`（2026-10-07，M4/MLX 0.31.2/
  MLX-LM 0.31.3；库已 compiled、BF16 custom 改舍入、无模型收益）。
- 仓内：`runs/mlx-op-utilization-20261117/RESULT.md` §5.1 与 `META.md` Caveats
  （普查的 5.17 ms 与"未查 compile"的限制）；`experiments/mlx-op-utilization-20261117/probe_ops.py:727,760`
  （裸表达式就是普查的基线）。
- 源码：`mlx/compile.cpp` v0.31.2:77,1115-1119 / v0.32.3:79,1137-1141；
  `mlx/backend/metal/compiled.cpp` v0.31.2:202-212；
  `mlx_lm/models/activations.py:9-11`；`mlx_lm/models/llama.py:121`。
