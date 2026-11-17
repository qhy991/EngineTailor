---
slug: host-dispatch-split-c1fa3e8369a9
title: 第 101 轮：m4-host-dispatch 的 65.69% 拆解 —— 提交层能拿回多少
verdict: CLOSE
issue: 476
round: 101
kind: measurement / paper + archived paired evidence
device_runs: 0
metric_name: synchronized_decode_ms_per_token
metric_direction: lower
summary: 65.69% 是反事实上界：提交层已实测入账 ≈1.26–1.36 ms/token（≈7.2% of wall），当前 tip 剩余 <1%；其余 ≈11 ms 不可由提交层回收。CLOSE，device_runs 0。
---

# 第 101 轮：`m4-host-dispatch` 的 65.69% 拆解 —— 提交层能拿回多少

**结论先行：65.69% 不是可回收量。** 按同 workload / 同 gate / 同硬件的已归档配对证据，
Metal 提交层（`mx.compile` / 编译 seam / 整段 step 编译）在这条路径上已经实测拿回
**≈1.26–1.36 ms/token（≈7.2% of the 18–19 ms wall；≈10.2–11.0% of 12.415 ms 包络）**；
**剩余可回收 <0.2 ms/token（<1%）**，低于 1% 配对门。其余 ≈11.0–11.1 ms 不是“免费 host 时间”：
它是 barriered 诊断暴露出来的、在真实同步 decode 中大部分被 GPU 工作掩盖或属于必须执行的
per-dispatch 编码 / 状态发布。**本轮判 CLOSE，不上设备。**

---

## 0. 问题的口径（先把 65.69% 的定义钉死）

`runs/mac-qwen3-opt-bootstrap/RESULT.md:23-26` 的分解决定于
`enginetailor/models/mlx/runtime.py:91-111` 的 `profile_decode_top1`：

```
t0--t1  decode_logits()                  -> lazy_graph_build_ms
t1--t2  mx.argmax(logits)                -> argmax_graph_build_ms
t2--t3  mx.async_eval(pred, cache_state) -> async_schedule_ms
t3--t4  mx.synchronize()                 -> sync_wait_ms
t4--t5  pred.item()                      -> scalar_control_ms
```

`profile.py:215-238` 把 `lazy + argmax + async + scalar` 相加，称为
`host_control_zero_cost_ceiling`，**明确排除 `sync_wait_ms`**，并注明这是
“upper bound if measured host graph-build, submission, and scalar-control roles
became free”。被引用的 17.990644 ms 是另一种五重复同步 decode 指标，诊断墙是
18.898654 ms；原报告已警告 **“the two measurement modes have different barriers;
do not mix their absolute numbers into a paired optimization claim.”**
本轮所有判定只用同一 session 的配对同步 decode，不把两者的绝对数混算。

65.69% 的组成（`runs/mac-qwen3-opt-bootstrap/RESULT.md:23-26`）：

| role | ms/token | share of 18.898654 | 物理含义 |
|---|---:|---:|---|
| async_schedule | 10.633893 | 56.27% | `mx.async_eval` 的 host 调度 + 逐 primitive 的 Metal 编码/提交（不含 GPU 执行） |
| lazy_graph_build | 1.777771 | 9.41% | Python/C++ 构造 lazy 模型图 |
| argmax + scalar | ≈0.003732 | ≈0.02% | top-1 依赖与标量返回 |
| **host/control envelope** | **12.415396** | **65.69%** | 反事实上界，不是可回收量 |
| sync_wait（不计入） | 6.483258 | 34.31% | GPU 执行 + 队列/命令缓冲推进，不是 kernel time |

---

## 1. Part A — 纸面分解（零设备）

### 1.1 一次 decode step 的 op 数从哪来

可核对的实测锚是 `enginetailor/models/mlx/variants.py:241` 记录的
**“1748 → 1071 non-view decode primitives/token (−677, −38.7%)”**，来源是已归档的
`task/mlx-compile-parity-seams`（`59ad058`）的 `mx.export_to_dot` 计数。1748 正是
本轮 profile 所用的 memoized fusion 路径；677 是编译 RMSNorm/RoPE seam 消掉的
non-view primitive 数。

计数方法（`scripts/mlx_decode_roofline_probe.py:533-615`，已存在、本轮未重跑）：
对“未求值”的一步 `argmax(logits) + all mutated KV state` 调 `mx.export_to_dot`，
矩形节点即 MLX primitive；扣除 view/metadata 后得到下界，全量得到上界。
MLX 在未编译时通常一个 non-view primitive 对应一个 Metal kernel，但 SDPA/量化等
可能发多个 kernel、view 可能不发，因此这是 **primitive 计数，不是精确的 Metal
dispatch 计数**。仓里唯一的精确 dispatch 计数是另一个算术路径（accepted
compiled-W8-scoped：1046；Metal-QK 候选：626，`scripts/mlx_qk_norm_rope_product_ab.py:50-51`），
**不是本轮 profile 的 BF16 fusion 路径**；后者的精确 dispatch 数没有归档。

### 1.2 每 op 成本：仓里有没有实测锚？

- **#188 / #237 不是这个锚**：它们是 Qwen-Image 的 qmm GEMM 达成率/tile 审计，
  测的是 shape 级 TFLOPS 与 dequant 份额，不是 per-op host submission。仓里没有
  “纯 Metal encode 每 op µs”的独立归档。
- **有的锚是配对差分**：编译 seams 消掉 **677 个 primitive**，同一 session 五块
  AB/BA 的同步 decode 中位增益 **5.211628%**，臂中位
  **17.588073 → 16.772755 ms/token**（`runs/m4-compile-parity-seams/RESULT.md:154-155`）。
  折算 **0.815 ms / 677 = 1.20 µs 每被删 primitive（E2E 兑换率）**。
- 同一对的诊断 profile 包络是 13.813839 → 9.460326 ms（`…:100-106`，**unpaired，
  两次独立 session**），差分 4.354 ms / 677 = **6.43 µs/primitive**。
  这给出一个可检验的比率：**诊断 host 时间只有约 18.7% 进入同步 wall**
  （1.20 / 6.43）。它不是精确因果分解（session/时钟不同），但方向和量级与
  “barrier 放大 host、真实 decode 有重叠”一致。
- 聚合一致性：10.633893 ms / 1748 = **6.08 µs/primitive**，与 6.43 的差分同量级；
  lazy 1.777771 / 1748 = **1.02 µs/primitive**。所以 **≈7.1 µs/primitive 是诊断
  host 账的合理上界，不是每 op 的 Metal encode 成本**。

### 1.3 映射到 Metal 机制：哪些属于哪一类

| 包络成分 | 对应机制 | 能不能消 | 已归档实测 |
|---|---|---|---|
| lazy_graph_build 1.778 ms | `mx.compile` / 图缓存 / 更大编译边界 | 能消“Python 构图 + 调度器重走图”，但**不自动减少剩余 kernel 的 Metal 编码**；compiled graph 仍要 eval/提交 | compile seams 后 lazy 2.161→1.141（unpaired）；block compile 后剩余 1.238 ms；whole-step 的 0.954 是恢复源码后的另一 session，不能当作其收益 |
| async_schedule 10.634 ms 的 per-op 部分 | 更大粒度 op（fusion）/ 更少 primitive | 只有减少 primitive 数才减 per-dispatch 编码；编译本身主要省的是 Python/调度器遍历 | 677 primitive 减少 → 0.815 ms E2E；整段 compile 的配对中位 0.913% ≈ 0.17 ms |
| async_schedule 的 command-buffer 提交部分 | `MLX_MAX_OPS_PER_BUFFER` / `MLX_MAX_MB_PER_BUFFER` 批量提交 | 只减“每 command buffer 的 commit/queue”次数，不减每 op 的编码 | 仓里有 knob（`scripts/mlx_qk_norm_rope_product_ab.py:59-60`），**没有 M4 上的归档 sweep**；本轮不把它当已知收益 |
| async_schedule 的 allocator / driver / validation | 我们无法控制 | 基本必须付 | 无本地 Instruments/Metal capture 可分离（本机无完整 Xcode/Instruments；`docs/MLX-METAL.md:230-232`） |
| argmax + scalar ≈0.004 ms | top-1 依赖、`pred.item()` | 在 127 次同步调用下不可去 | 必须付 |
| sync_wait 6.483 ms | GPU 执行 + 队列推进 | 不属于提交层；不在 65.69% 内 | 必须付 / 已有 EXCLUDED |

### 1.4 哪些是“必须付”

- **GPU 执行**：`sync_wait` 6.483 ms 已排除在包络外；任何 host 侧改动都不把它变 0。
- **剩余 ~1071 个 non-view primitive 的逐 op 编码**：编译 seams 已把最便宜、
  最容易暴露的 677 个（tiny norm/RoPE）拿走；剩下的包含 28 层 QKV/O/GateUp/Down
  GEMM、SDPA、elementwise residual。它们单个 GPU 工作更长，host 提交更容易被
  掩盖，所以“再编译一次”不等于再拿回 10 ms。
- **56 个 KV cache 数组的状态发布 + 1 + 56 个 output 的 eval 枚举**：
  `async_eval(pred, cache_state)` 的叶子输出是 1 + 56 个数组；这是固定状态工作，
  不是可删的图构造。
- **top-1 标量依赖**：同步 decode 的下一步依赖 `pred.item()`，127 次调用下不可去
  （延续报告已写：“Required scalar synchronization cannot be removed under 127
  synchronized-call timing”，`runs/m4-continuation-final-qualification/RESULT.md:162`）。
- **Python head/tail**：embedding、final norm/tied head、以及每步的生成循环在
  block compile 边界之外；整段 compile 也只能覆盖一部分。

---

## 2. Part B — 预登记判据（在动设备之前）

**纸面最低门槛 X 的推导。** 记当前 lazy 份额为 `s`。若 `mx.compile` 消掉 `X` 比例的
lazy graph build，并且这部分的兑换率是 100%（最乐观），则 wall 增益 ≈ `X · s`。
要过 1% 的工程门（当前 ~18.6 ms 的 1% = 0.186 ms），最低要求：

```
X_min = 1% / s
```

- 按被引用的 65.69% 分解，`s = 9.41%` → **X_min = 10.6%**。
- 按已接受 block-compile tip 的剩余 lazy（1.238 ms / 19.107 ms = 6.44%）→
  **X_min = 15.5%**。**取较严的 15.5%**（实现是在当前 tip 上做，不是在 bootstrap 上做）。

**判据（本轮预登记，事后不改）：**

> 一个“`mx.compile` 包住 decode step”的候选，只有在**同一 session** 里
> (a) 消掉 **≥15.5% 的剩余 lazy graph build**（≥0.19 ms），**并且**
> (b) 五块 AB/BA 配对同步 decode **5/5 为正、中位 ≥1%**，gate/语义不变，
> 才进入实现。若 (a) 不满足，不上设备，直接 CLOSE；若 (a) 满足但 (b) 不满足，
> 也不实现。

为什么 (b) 不能省：profile 的两种 barrier 不可混，`X_min` 只是诊断外推；
上面 18.7% 的诊断→wall 兑换率说明“lazy 消掉”不等于“wall 消掉”。

**对照已归档的 whole-step compile（这正是 Part C 要测的机制）：**

- 配对结果 **5/5 为正、中位 0.913431309%**（`runs/m4-full-decode-step-compile/RESULT.md:31,89`），
  低于 1%；
- 独立 manager 复证 **4/5 为正**，含一个 −0.039394%
  （`runs/m4-continuation-final-qualification/RESULT.md:158`），不是稳定正增益；
- 它的 final profile（lazy 0.954258 ms，`:128`）是**恢复源码后的另一次 session**，
  报告自己写明与早期 18.8 ms 的差异不是候选收益；因此**不能**把它当成
  “whole-step 只消掉多少 lazy”的配对证据，也不能把 0.954 与 baseline 1.081 相减。

→ 这个机制在配对门上已被实测否决；Part A 也没有给出“换一种写法能过 15.5% 且
  过 1%”的 source-distinct 理由。**CLOSE；Part C 不启动。**

---

## 3. Part C — 有界设备测量：不启动

**没有上设备，device_runs: 0。** 理由不是省时间，而是判据已经由已归档的同机制、
同 workload、同 gate 的配对测量回答：

1. `m4-full-decode-step-compile` 已经测了“把 decode step 整体 `mx.compile`”：
   5/5 正、中位 0.913%，gate 220/222、control PASS、语义复核通过；低于 1%。
2. 独立 manager 复证 4/5 正（一个负项），不是稳定正增益；owner-amended 稳定门
   也没有把它变成可集成。
3. 本轮没有找到任何 source-distinct 的证据表明“换一种 `mx.compile` 写法”能在当前
   tip 上同时满足 ≥15.5% lazy 与 ≥1% 配对；已归档的同机制在配对门上只有 0.913%。
   按预登记判据直接 CLOSE，再花 ≤20 分钟只会重复同一个机制。

**如果未来仍要上设备，唯一值得测的是**：在同一 session 内对当前 tip 做
`MX_MAX_OPS_PER_BUFFER` / `MX_MAX_MB_PER_BUFFER` 的 command-buffer sweep，
并同时记录 `lazy_graph_build` 与 `async_schedule`，而不是再测一次 `mx.compile`。
但这需要一个新的、有 source-distinct 收益假说的任务，不是本轮。

---

## 4. 可回收估计（一个数 + 区间）

把已归档的配对结果按“机制链”串起来（每项都是相对其前一项 accepted tip）：

| # | 机制 | 来源 | 配对中位增益 | Δ ms（同 session 臂中位） | 计入 |
|---:|---|---|---:|---:|---|
| 1 | 编译 RMSNorm/RoPE seams（1748→1071 primitives） | `runs/m4-compile-parity-seams/RESULT.md:154-155` | 5.211628% | 0.815318 | 已入账 |
| 2 | 编译完整 decoder block（显式 hidden/full KV/index/table/weights） | `runs/m4-decoder-block-compile/RESULT.md:42` | 2.095172% | 0.446755 | 已入账 |
| 3 | 编译完整 decode step（immutable-weight closure） | `runs/m4-full-decode-step-compile/RESULT.md:31,42` | 0.913431%（manager 复证 4/5） | 0.267（臂中位；配对中位折算 ≈0.17） | **不计入**（未过 1%/不稳定） |

串行复合（仅 1+2）：

```
1 - (1 - 0.052116284) × (1 - 0.020951715) = 7.198%
在 17.588–18.9 ms 基线上 ≈ 1.266–1.360 ms/token
```

把未过门的 whole-step（+0.913%）再叠上：

```
1 - (1 - 0.052116284) × (1 - 0.020951715) × (1 - 0.009134313) = 8.045%
在 17.588–18.9 ms 基线上 ≈ 1.415–1.521 ms/token
```

**可回收估计：**

- **已实测入账：≈1.26–1.36 ms/token**（0.815 + 0.447 = 1.262；按 7.198% ×
  17.588–18.9 ms 得 1.266–1.360），即 **≈7.2% of wall**、
  **≈10.2–11.0% of 12.415 ms 包络**。
- **把未过门的 whole-step 也算进来：≈1.42–1.52 ms/token**（≈8.0% of wall、
  ≈11.4–12.2% 包络），但它没有独立稳定复证，不能作为已交付收益。
- **当前 tip 的剩余可回收：<0.2 ms/token（<1%）**；whole-step 的 0.913% 是上界，
  且 manager 复证 4/5，低于 1% 条。
- **必须付 / 不可由提交层回收：≈11.05–11.15 ms**（≈89–90% 的 65.69% 包络）。
  这不是“已经证明物理不可省”，而是“没有任何已测提交层机制能把它变成 wall；
  它要么是必须执行的 per-dispatch/状态工作，要么已在 GPU 执行下重叠”。
  “剩余 <0.2 ms”指的是**唯一已测的 whole-step 机制**（0.913% ≈ 0.17–0.27 ms）；
  其他提交层机制（command-buffer sweep、进一步 fusion）没有已测支持，不能被当作已知收益。

**所以对“65.69% 里有多少是提交层能拿回的”的回答是：**
**≈1.26 ms（区间 1.26–1.36 ms）/ token 已经被拿回；剩余 <0.2 ms 低于判据门。**
把 65.69% 当作“还有 12.4 ms 可挖”会高估约 **9–10 倍**。

---

## 5. 与既有结论的关系（防止重复计数）

- 本轮不重跑 profile；所有 profile 数只用于解释角色，不作为新收益。
- `m4-compile-parity-seams` 的 5.21% 是从 **memoized fusion** 到 **compiled seams**
  的增量；它已经包含在最终 `public → fusion` 的 6.13% 里
  （`runs/m4-final-qualification/RESULT.md`），**不能在这 6.13% 上再加**。
- `m4-decoder-block-compile` 的 2.095% 是在 compiled seams 之上的增量；
  `m4-full-decode-step-compile` 的 0.913% 又是在 block 之上，且未入账。
- 最终交付的 M4 target 含 block compile（`targets/qwen3-06b-m4-bf16/target-spec.p512-o128.json`
  的 `enginetailor/models/mlx/m4/kernels.py`）；本轮的“剩余 <1%”是对这条已接受路径说的。
- `m4-host-dispatch` 在 `BACKLOG.md:1219` 仍写 “achievable gain unknown”；本轮的
  建议是把它改成 **TESTED_STOP / CLOSED**，摘要用
  “提交层已入账 ≈1.26 ms/token；剩余 <1%，低于判据门；65.69% 是反事实上界”。
  这只是建议，不在本 worker 的授权内改 backlog 状态。

---

## 6. 局限（必须随结论一起读）

1. **角色是 barriered 诊断，不是 wall 归因**；`lazy + async + sync` 的绝对数不能与
   17.990644 ms 的同步指标混算。原报告的三条警告全部保留。
2. **没有独立 per-op Metal encode 锚**；6.08 / 6.43 µs 是聚合/差分，不是纯 encode。
   #188/#237 的 qmm 审计不提供这个数。
3. **没有精确的 Metal dispatch 计数**给这条 BF16 fusion 路径；1748/1071 是
   non-view primitive，不是 dispatch。1046/626 是另一条 W8/Metal-QK 路径。
4. **没有 kernel-level 归因**：本机无完整 Xcode/Instruments（`docs/MLX-METAL.md:230-232`），
   `sync_wait` 不是 GPU-busy。不能把“剩余 11 ms”说成物理下限。
5. 编译 seams / block / full-step 的配对来自后续 tip，不是对 17.99 bootstrap 的
   单一配对实验；它们绑定的是同 model / M4 / P512-O128 / ctx2048 / 同 gate 的机制，
   不是同一 session 的 A/A。
6. 本轮的 1.26–1.36 ms（含未过门项 1.42–1.52 ms）是 **机制链的串行估计**，
   不是一次联合 A/B；各项的基线墙在 17.588–19.169 ms 间变化，百分比不能简单相加。

---

## 7. 复现入口

- 分解定义：`enginetailor/models/mlx/runtime.py:91-111`、
  `enginetailor/models/mlx/profile.py:199-238`。
- primitives 计数方法：`scripts/mlx_decode_roofline_probe.py:533-615`。
- per-dispatch 校准方法（本轮未跑）：`scripts/mlx_decode_roofline_probe.py:355-430`。
- 已归档配对：`runs/m4-compile-parity-seams/RESULT.md`、
  `runs/m4-decoder-block-compile/RESULT.md`、
  `runs/m4-full-decode-step-compile/RESULT.md`、
  `runs/m4-continuation-final-qualification/RESULT.md:158`。
- 被引用的 bootstrap 分解：`runs/mac-qwen3-opt-bootstrap/RESULT.md:23-26`。
