---
run: round95-gated-delta-price-20261117
issue: 461
round: 95 (continuation after #455 closed C3 on SDPA)
kind: measurement / light (no model, no ANE, no gate, no source change)
device_runs: 0
lock_held: both Metal locks via orchestrate/lock_run.py
base: c763b4f9
date: 2026-11-17
---

# #461 第 95 轮：`gated_delta` 的单价地板 —— Metal 顺序 kernel vs 自带 chunked 平行路径

> **判据在本文件落盘、并推上分支之后才开始设备测量。**
> 本轮不加载模型、不建/不载任何 ANE 程序、不跑 gate/bench、不改 `enginetailor/` 源码。
> 只测一个算子在同一组精确形状上的两种实现，以及它们的数值差。

## 0. 为什么选这一项

第 94 轮（#455，PR #456）按预登记判据把 C3 的 SDPA 分支判为 CLOSE；owner 已关闭
#455。第 94 轮 §8 的待决表里，`gated_delta` 是**唯一仍没有已测地板的大项**：

- 第 89/92 轮账本：**3.91 ms/unit × 36 units = 140.76 raw = 98.2 lane ms**
  （`k = g_lane / g_inv = 0.69732`），占 GPU lane 8.6%；
- 它当时被排除在 C3 合计之外，理由是“自定义 chunked kernel，没有已测地板”。
  这个“没有地板”不是测量结论，是**没有做过的测量**。

本轮把它补上。选择这一项而不是 forced-fused 的独立 ENABLE，理由有二：

1. **信息量/成本最大**：98.2 lane 是已识别项里最大的一项；本轮只需秒级、无模型、
   无 ANE 的算子测量。forced-fused 的 ENABLE 路线需要 real arm + 源码开关 + gate + e2e，
   在 swap 当前 6.3 GiB 的 16 GiB 主机上不是“轻量测量”。
2. **reuse-first**：`mlx_vlm 0.7.11` 自带一份 chunked 平行 gated-delta 实现
   （`gated_delta_chunked`，非 Metal 后端使用）。先测它在这台机器上的价格，
   再决定要不要写任何新内核。

## 1. 现行路径与替代路径（零设备，源码钉住）

Jev 配置（`MiniCPM-OCR-Jev-56960237/config.json`）：

```
linear_num_key_heads = linear_num_value_heads = 16
linear_key_head_dim = linear_value_head_dim  = 128
num_hidden_layers = 24, full_attention_interval = 4  -> 18 个 GDN 层
wavefront K=2 -> 每个 GDN 层两个 chunk (T = 1393, 1393)
=> 36 个 GDN unit/请求
```

调用链：`Qwen3_5GatedDeltaNet.__call__` → `gated_delta_update(use_kernel=True)`
→ `gated_delta_kernel(...)`。在 `T > 1`、`mask is None`、`Dk = 128`、`Dv % 8 == 0`、
`g` 为 fp32、`state` 为 fp32 时，它走 **`gated_delta_step_packed_btree`**
（`gated_delta.py::_make_gated_delta_packed_kernel`）：每个 SIMD-group 打包 8 个
value row、4 lanes/row，**沿 T 顺序循环 1393 次**，每次两个 SIMD 归约。

同一文件的 `gated_delta_chunked(q,k,v,g,beta,state,mask=None,C=64)` 是**已 vendored**
的 chunked parallel scan（float32 内部、`_invert_unit_lower` 三角求解 + 分块 matmul），
注释写明它在没有 fused kernel 的 CUDA 上约快 20×，并已验证与顺序参考的
rel-err < 1e-3（fp32）。当前 Metal 路径**没有**用它，因为 `use_kernel=True` 优先走
fused Metal kernel。

本轮要回答的正是：**在这台 M4 的 Metal 后端上，这份 chunked 平行路径比顺序
packed kernel 快还是慢，快多少，数值差多大。**

## 2. Arms（同一组张量、同一进程、交错测量）

形状：`B=1, T=1393, Hk=Hv=16, Dk=Dv=128`；`q/k/v = fp16`，`g = fp32`，`beta = fp16`，
`state = fp32`（与 production 路径一致；`beta` 由 `mx.sigmoid` 保持 `b` 的 fp16）。
`g` 与 `beta` 由 `_compute_g_beta` 从随机 `a/b/A_log/dt_bias` 现算，两个 arm 共用。

| arm | 调用 | 说明 |
|---|---|---|
| `kernel` | `gated_delta_kernel(q,k,v,g,beta,state,None)` | 现行 production Metal 顺序 kernel（packed） |
| `chunked_C16` | `gated_delta_chunked(..., C=16)` | 已 vendored 的 chunked 路径 |
| `chunked_C32` | `... C=32` | |
| `chunked_C64` | `... C=64` | vendored 默认值 |
| `chunked_C128` | `... C=128` | |

- 计时：每个 arm 先 5 次 warm；然后 **两遍交错**（顺序与反序各一遍），
  每遍每 arm 21 次，`mx.eval` + `mx.synchronize` 包住每次调用；
  报每遍中位与合并 42 次的中位。**这是第 94 轮发现的冷启动/时钟爬升问题的直接修正**
  （round 94 §3.2：单次顺序测量的第一个 arm 会上偏 3–23%）。
- 数据无关性对照：再用 `q=k=v=0`、`g=1`、`beta=0` 的 zeros 组合同样测一遍
  `kernel` 与 `chunked_C64`，确认两种实现的计时是形状主导、不是数据相关分支。
- 数值：全 T 上 `chunked_C*` 对 `kernel` 的 `y` 与 `state` 报 rel-RMSE / max|Δ|；
  另在 `T=128` 上用 `gated_delta_ops`（逐 token 顺序参考）对 `kernel` 与
  `chunked_C64` 各做一次等价性检查。**这些不是 gate，只用于判断实现是否语义可用。**

## 3. 判据（运行前落盘，不改）

记 `kernel_med`、`best_chunked_med`（chunked 各 C 中中位最低者）。

```
saved_unit   = kernel_med - best_chunked_med            # ms / GDN unit
saved_raw    = 36 * saved_unit                         # 18 GDN layers x 2 chunks
saved_lane   = saved_raw * 0.69732                     # lane ms
```

**R0 环境对照**：`kernel_med` 应落在 **[3.1, 4.7] ms**（A2 的 3.91 ±20%；探针实现用
精确的 ±20% = [3.128, 4.692]，本文件的区间是同一规则的取整写法）。
落在区间外只记“session 漂移”，不改变本轮的同进程配对判定；若 `kernel_med` 与 3.91
差超过 2×，先报环境异常、不把本轮数当 A2 的替代。

**R1 数值**：`chunked_C64`（或最佳 C）对 `kernel` 的 `y` rel-RMSE ≤ 5e-3、
`state` rel-RMSE ≤ 5e-3，且 `T=128` 上与 `gated_delta_ops` 的 rel-RMSE ≤ 2e-3。
任一不满足 → 该 arm 标记 `semantically_divergent`，只报价格、不开候选。

**R2 判定**（按 `saved_lane`）：

| saved_lane | 判定 | 动作 |
|---:|---|---|
| **≥ 90.2**（1803.5 ms 墙的 5%） | **A4-CLASS** | 下一轮实现 + 注册 gate |
| **30 – 90.2** | **ENABLE-CLASS** | 下一轮做 bounded ENABLE + gate（任意稳定正增益可入） |
| **10 – 30** | **MARGINAL** | 只报数，不开候选 |
| **< 10 或 chunked 更慢** | **CLOSE** | `gated_delta` 按当前成本定价，不再当作未定价大项 |

> 90.2 的换算依据：第 90 轮测得 1 ms GPU lane work ≈ 1 ms 墙；1803.5 ms 是 row 655
> 的文本 forward 墙（#442）。30 lane 的下限沿用第 93/94 轮“30 lane 以下不值得开候选”
> 的筛选口径。**所有 e2e 值都是投影，不是本轮实测。**

**R3 VOID**：任一窗口 swapouts 增长或 thermal > 0 → 该窗口 VOID，不进判定。

**R4 资源红线**：swap 门默认 **8192 MiB**（owner 第 94/95 轮红线）；本轮无模型，
预期新增内存 < 200 MiB。超门不启动。

## 4. 本轮明确不做

- 不加载 `MiniCPM-OCR-Jev` 模型、不建/不载 ANE 程序、不跑 gate/bench；
- 不改 `enginetailor/` 源码，不写 KEEP/STOP，不开候选；
- 不测 real in-lane 输入（A2 的 3.91 是 real 输入上的 forced-eval 价；本轮用同形状
  随机张量定价。**算子无数据相关分支，形状与 dtype 与 production 一致**；
  但输入连续性、cache 更新、`_compute_g_beta` 的外围成本不在本轮内 —— 见 §6）；
- 不外推到其它 T、K、层数或其它模型；
- 不判 C3 是否应重开（C3 已由 owner 关闭；本轮是独立于 C3 的算子定价）。

## 5. 预期（写下来便于事后对账）

- 若 chunked 只是“在 CUDA 上比逐 token 循环快 20×”，在 Metal 上相对一个**已经融化的**
  packed kernel 未必有优势；**我预期 best_chunked 与 kernel 同量级（0.8–1.5×），
  即 saved_lane 可能在 0–25 之间，落在 MARGINAL/CLOSE**。
- 若 chunked 的分块 matmul 真能把这 1.1 GFLOP/unit 从 ~10% 的效率拉到 40%+，
  `best_chunked` 可能到 1.0–1.5 ms，`saved_lane` 60–90 → ENABLE/A4 边缘。
- 两种都是有用的结论：前者把最后一个“未定价大项”关掉，后者给出下一轮候选。

## 6. 边界

- synthetic 张量 ≠ real in-lane；本轮的 `saved_unit` 是**算子级地板差**，不是 e2e 收益。
  真正入候选前必须用真实 forward 重测（下一轮）。
- `gated_delta_chunked` 的数值与 production kernel 不是 bit-exact（归约顺序不同），
  本轮只报误差，不判 gate。
- chunked 路径内部有 Python 层 `for c in range(nC)` 循环；本轮计时包含它。
  如果它在 M4 上成为瓶颈，结论是“这份实现不适合”，不是“chunked 数学不可行”。
- 只测 row 655 的 chunk 形状（T=1393）；不外推 2786 或其它行。
- 本轮 CI 可能仍因账户计费不启动（第 92–96 轮同一问题）；本地静态检查与 CPU 测试
  是本轮代码交付的验证。
