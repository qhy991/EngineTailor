---
title: qwen-image21-round8-sdpa-m4 — attention / SDPA kernel: STOP
verdict: STOP
summary: Round-8 candidate attention/SDPA kernel falsified at the call site and priced out below the protocol. 8 bit-exact same-math invocation variants x 2 real shapes x 2 independent locked runs: none faster beyond the measured control band (-1.5..+0.8% op-level) — force-fused -0.75% on 512x512 is inside the provably-no-op contig control (-0.74%) and vanishes on 1024x576 (+0.01%); query/head splits +2.1..3.9%; pad-K +3.0..10.7% (mask path slower even prebuilt). Stock sits at 87.1%/90.0% of a measured 3.609 TFLOP/s attainable BF16 GEMM peak, so a perfect same-math kernel could save at most 0.95 s (0.47%) at 512x512 and 3.51 s (0.74%) at 1024x576 — 3-5x below the campaign's demonstrated paired repeatability of 1.6-2.7 pp. No custom kernel written, no e2e arms, no timeline pair; archive_only.
---

# #192 Round 8 — attention / SDPA kernel → **STOP**

**Issue**: [#192](https://github.com/qhy991/EngineTailor/issues/192)
(第 8 轮自选方向；选择+机制+falsifier 已先行评论：
[#192 comment](https://github.com/qhy991/EngineTailor/issues/192#issuecomment-6676571248)) ·
**PR**: [#193](https://github.com/qhy991/EngineTailor/pull/193)（archive_only）·
**Branch**: `agent/sdpa-kernel-tuning-bf558ba7a47b` ·
**Target**: `qwen-image21-m4-mlx-affine-q4-mixed-bf16-t2i-dual-v1` ·
**Model**: `JoyFusionAI/Qwen-Image-2.1-MLX-4bit` rev `c78c0880dfa969d42a406e6abfadc2375bfa118d` ·
**Host**: Mac mini M4 16 GB · MLX 0.32.3 · mflux 0.22.0 · macOS 27.0.1 ·
**Workload**: 512×512 + 1024×576, 40 steps, guidance 1, linear, low_ram, seed 42, `composition-en` ·
**Meas. commit**: `09eaaec6ad04a23f328e0ca59a8a5b32611ac54f`（main，#189 已合，PR #191 未合）·
**Receipts**: `experiments/qwen-image21-sdpa-20261106/runs/probe-final{1,2}.json`（local/gitignored）·
**archive_only**: `true`（measurement-only；源码不合并，无运行时面）

---

## 0. TL;DR

- **源需求**：从候选池自选方向，先在 issue 写选择+机制+falsifier，再测量；设备与双 Metal 锁空闲。
  自选候选 #1（attention / SDPA kernel）；候选 #2（step-cache / TeaCache）**不在本轮实现**——
  #175 已标注“改像素，须 owner 质量口径裁定”，在裁定前只写方案与判定建议（见 §12）。
- **选择理由**：3.86% stages（7.47 s/图 @512）；现实收益 0.75–1.5 s；同数学 kernel 或复用 MLX
  变体；需 A/A 复核。
- **机制假设**：stock `mx.fast.scaled_dot_product_attention` 在真实形状上可能未选到最有利的
  dispatch/tile；同数学的调用层变体（`force_fused`、输入连续性、query/head 分组、K/V 对齐到
  `bk=16`）可能改变选中的 kernel 或 grid 而不改数学。
- **Op-level probe**（2 次独立 locked run，fresh process，stock/variant/stock bracket）：
  **8 个同数学变体、2 个真实 shape，全部 bit-exact（`max_abs_diff=0.0`），全部不更快
  ——超出实测控制带（op 级 −1.5% ~ +0.8%）者为零。**
  force-fused 在 512 上 −0.75%，但与**可证明为 no-op 的** `contig-qkv` 控制（−0.74%）同量级、
  且在 1024 上消失（+0.01%）；query 二/四分 +2.34~3.86%；H=8 分组 +2.08~3.14%；
  pad-K（`align_K`）**即使预构建也 +2.96~3.73%**，逐调用 padding +7.24~10.65%。
- **F1（已预注册的调用层 falsifier）→ FIRED**（无 arm 在全 shape 两次 run 均为负且脱离控制带）
  → 调用层关闭。
- **F1b（roofline falsifier）→ NOT FIRED**：stock 有效吞吐 / 可达 BF16 GEMM 峰 =
  **0.869/0.874**（512）与 **0.902/0.898**（1024×576），低于 0.909 门槛（1024 run1 的 0.902
  接近）。诚实记录：数字门槛未触发。
- **但可组合上界把 kernel 路由关掉**：`1 − stock_eff/peak` = **12.88% / 10.00%**，乘 attention
  绝对时间（7.37 s / 35.10 s）→ **≤0.95 s（0.47% e2e）** 与 **≤3.51 s（0.74% e2e）**，
  且该上界假设 softmax 为零（不可能）。同 campaign 已实测的配对协议重复性为 **1.6–2.7 pp**
  （round 6：−5.1219%/−6.7380%；round 7：−4.0142%/−6.7074%）。**上界比重复性低 3–5×**，
  即“完美 kernel”也无法被同一门禁区分于噪声 → kernel 路由在写码前即定价关闭。
- **未做**：无 e2e 配对臂（无 op 级 winner，协议未到 F2）、无 before/after timeline 对
  （无 candidate 臂；对不存在的候选伪造前后对比违反“真实采集”）、无自定义 kernel 尝试
  （被上界否决）、无 GPU counters（上界无需 profiler 即成立；列为 reopen 路径，见 §11）。
- **Conclusion**：调用层 falsifier 触发 + kernel 路由可组合上界低于协议重复性 → **STOP**；
  archive_only，源码不合并。

---

## 1. 源需求与范围

#192 第 8 轮给三个候选：(1) attention / SDPA kernel；(2) step-cache / TeaCache（须 owner
质量裁定）；(3) 新机制。要求：**先写选择+机制+falsifier，再测量**；一候选一测、同 recorder
before/after timeline、KEEP 需 gate/control + 配对 AB/BA + twin/contended 复核且逐 case 无
回退，否则 STOP + 回执 + recipe；STOP 后继续下一候选。

**本轮范围**：候选 #1 的同数学调用层变体与 kernel 路由定价（op-level + roofline）。**不在范围**：
oracle/judge 语义、pinned site-packages、Core AI、step-cache 实现（待裁定）、自定义 MSL
attention kernel（被定价否决，见 §9）、guidance≠1、其他 resolution。

---

## 2. 机制与调用点

### 2.1 真实调用点

mflux `Qwen21Attention.image_attention`，**每个 block × 每 step 一次**：

```python
query   = self.to_q(normed).reshape(B, H, Lq, D)          # [1,32,1024,128]
key     = concat(text_k, image_k, axis=-2)                # [1,32,1079,128]
value   = concat(text_v, image_v, axis=-2)                # [1,32,1079,128]
output  = mx.fast.scaled_dot_product_attention(           # scale = 128**-0.5
              query, key, value, scale=0.08838834764831845, mask=None
          )
```

真实形状：512×512 → `B1 H32 Tq=1024 Tkv=1079 D=128` BF16，无 mask；
1024×576 → `Tq=2304 Tkv=2359`。`text_attention` 为 `T=55` 因果，每 block 一次（一次性）。

### 2.2 库层 dispatch（MLX 0.32.3，源码级）

`mlx/backend/metal/scaled_dot_product_attention.cpp`：

```cpp
bool is_nax_available() {
  if (get_system_version() < macOS_26_2) return false;   // macOS 27.0.1 ✓
  auto arch_suffix = metal::device::get_architecture_suffix();
  int arch_gen = metal::device::get_architecture_gen();
  if (arch_suffix == 'p') arch_gen = 18;
  return arch_gen >= 17;
}
```

`mx.device_info()["architecture"] = "applegpu_g16g"` → **gen 16 < 17 → NAX 不可用** →
stock 必然走 **非 NAX** `steel_attention_bfloat16_bq32_bk16_bd128_bv128_wm4_wn1`
（与 #175 shader 逐行计数一致：每 block 每 step 正好 1 个 `steel_attention…bk16…`）。
`mx.fast.metal_kernel` 生成的 `const device <T>* q [[buffer(0)]]` 签名证实
`steel_attention_bfloat16` 的首个签名首参是 plain `bfloat16_t* q`。

dispatch 传入 Q/K/V/O 的**行主序 strides**（`AttnParams{q.strides(), k.strides(), …}`
——source L413–416），即 stride 由参数携带、无隐式 contiguous copy。已做调用点核对：
输入在 live path 上是 row-contiguous（fused prologue 写 Q、concat 写 K/V），故
`contig-qkv` 预期为 no-op —— 实测它是本 probe 的**控制带标尺**（见 §5）。

`MLX_SDPA_PAD_HEAD_DIM` 仅覆盖 head_dim ∈ {72, 80} → 128 不受影响。

---

## 3. 基线与 rollback 口径

基线即安装回滚路径，逐字节同一代码：`stock` 臂是 live path 上的
`mx.fast.scaled_dot_product_attention(query, key, value, scale=128**-0.5, mask=None)`
（及因果 shape 的 `mask="causal"`）。**每个 receipt 的 `baseline_receipt` 字段**记录
baseline 臂、每个 arm 实际调用的函数、以及“STOP/archive_only → 本分支不交付任何源码变更，
mflux `image_attention` 仍走 stock 调用，安装回滚路径即 baseline 臂”（AGENTS 的
probe-receipt 口径要求）。所有其他臂与 stock 只差本轮杠杆。

回滚 = 不集成（本轮无源码）；未来若再开，回滚 = 删除 harness 臂或 `stock` 即默认，无需 env 开关。

`text-55` 形状非绑定：32 次调用 × ~0.19 ms ≈ 6 ms，且其 bracket drift 达 ~19%
（微型 launch-bound kernel 在宽形状加热后 DVFS 摆动），见 §5.3。

---

## 4. 方法

工具：`experiments/qwen-image21-sdpa-20261106/probe_sdpa.py`（README 同目录）；
runner `run_probe.sh`。

协议（一次一测、前台、双锁）：

1. `orchestrate.lock_run --lock /tmp/enginetailor-metal.lock --lock ~/.cache/enginetailor/metal-measure.lock`；
   每次 run 前后做 twin/contention 快照（**不在 run 进行中**做，避免把本 run 记成自己的 twin）。
2. **两次独立 locked run**，fresh process，同一测量 commit `09eaaec`，同一协议同一 cell 集。
3. 每 shape 一组确定性输入（`mx.random.seed` + normal → `astype(bfloat16)`），
   **所有臂共享** → A/A 比较无输入差。
4. 每臂先 warmup（`reps` 次 + `mx.eval`）再计时 → 每进程 Metal JIT 不计入。
5. 每变体 **bracket**：stock-before / variant / stock-after；`ref = mean(two stocks)`；
   `stock_bracket_drift_pct` = 两次 stock 的相对差 → **op 级噪声地板**。
6. 每臂 `mx.array_equal` + `max_abs_diff` vs stock。
7. Floors：`x @ w.T`（BF16）在 M∈{1024,2304,4096}、K=N=4096，各 9 reps 取中位 → 可达
   BF16 GEMM 峰；`uint4` 只读 floor（读 Q+K+V，写一个 float），**诊断用、乐观下界**。

**Timing 边界**：`fn()` 构图 + `mx.eval(out)`；`fn()` 只含 SDPA primitive 及其 astypes。
host 构图 ~0.05 ms 已含在内（5.76 ms 的 ~1%），不构成偏向。

---

## 5. Op-level 结果

### 5.1 `image-512`（B1 H32 Tq=1024 Tkv=1079 D=128，无 mask；reps=21）

stock ref：run1 **5.7767** ms / run2 **5.7405** ms（均值 **5.7586** ms）。

| 臂 | run1 Δ% | run2 Δ% | 均值 Δ% | bit-exact | 判读 |
| --- | ---: | ---: | ---: | :---: | --- |
| `stock`（自 bracket 控制） | −0.399 | +0.673 | +0.137 | ✓ | 噪声 |
| `force-fused` | −0.864 | −0.643 | **−0.753** | ✓ | **落在控制带内**（见下） |
| `contig-qkv`（**控制**） | +0.027 | −1.500 | **−0.736** | ✓ | **可证明 no-op** → 控制带标尺 |
| `tq-half` | +3.899 | +2.810 | +3.354 | ✓ | 更慢 |
| `tq-quarter` | +3.553 | +4.162 | +3.857 | ✓ | 更慢 |
| `heads-8` | +2.487 | +3.786 | +3.136 | ✓ | 更慢（4 次 launch） |
| `kpad-1088`（含 padding） | +11.454 | +9.852 | +10.653 | ✓ | padding 成本压倒 |
| `kpad-prebuilt` | +3.749 | +2.168 | **+2.958** | ✓ | **kernel 侧也更慢**（mask 路径） |

**`force-fused` 的 −0.753% 为何不采信**：`contig-qkv` 对 row-contiguous 输入调用
`mx.contiguous` 是**代数恒等的 no-op**（MLX 对已是 contiguous 的数组返回自身），
却测出 **−0.736%**（与 force-fused 的 −0.753% 同量级），故该量级即 harness/DVFS 噪声，
不是可回收机制。旁证：(a) 在 1024×576 上 force-fused 为 −0.115/+0.143（均值 +0.014%）
→ 信号消失；(b) 跨本 probe 全部 4 次执行该协议，force-fused 符号翻转
（+0.021 / +0.108 / −0.864 / −0.643）；(c) 即便假设 −0.75% 为真，e2e =
0.75% × 3.61% share = **0.027%**，比协议重复性低 **60×**，不可能被采信。
→ **任何 arm 都没有脱离控制带的正效应。**

### 5.2 `image-1024x576`（B1 H32 Tq=2304 Tkv=2359 D=128，无 mask；reps=11）

stock ref：run1 **27.3598** ms / run2 **27.4792** ms（均值 **27.4195** ms）。

| 臂 | run1 Δ% | run2 Δ% | 均值 Δ% | bit-exact |
| --- | ---: | ---: | ---: | :---: |
| `stock`（自 bracket 控制） | −0.247 | +0.095 | −0.076 | ✓ |
| `force-fused` | −0.115 | +0.143 | +0.014 | ✓ |
| `contig-qkv`（控制） | +0.649 | +0.149 | +0.399 | ✓ |
| `tq-half` | +2.229 | +2.461 | +2.345 | ✓ |
| `tq-quarter` | +2.557 | +2.737 | +2.647 | ✓ |
| `heads-8` | +2.298 | +1.869 | +2.084 | ✓ |
| `kpad-1088`（含 padding） | +6.669 | +7.802 | +7.236 | ✓ |
| `kpad-prebuilt` | +3.316 | +4.133 | +3.725 | ✓ |

### 5.3 `text-55`（B1 H32 T=55，因果；reps=101）— 非绑定

`heads-8` +35.948%/+22.375%（4 次 launch 对 0.19 ms kernel 是全部成本）。
其余臂在 **−4.3% ~ +1.2%** 间摆动，bracket drift 达 ~19%（run2 stock 自身 −2.851%、
drift −18.5%）。此形状 launch-bound、单次调用（合计 ~6 ms），其数字**不参与判决**；
如实记录噪声，不选择性引用。

### 5.4 汇总

**没有任何变体在任一真实 shape 上产生脱离控制带的正效应。**
两个 no-op 控制（stock 自身、`contig-qkv`）给出 op 级控制带 **−1.5% ~ +0.8%**；
唯一两个落在带内的负值（512 上 force-fused −0.75%、contig −0.74%）由控制论证互消。
tq/heads/kpad 三类机制**一致地更慢**（宽形状上 +2.1~7.2%），符号跨 run 稳定 → 不是噪声，
是机制方向本身为负（额外 launch、mask 路径、padding 流量）。

---

## 6. Floors

### 6.1 BF16 GEMM 峰（F1b 分母；`x @ w.T`，BF16，9 reps 中位）

| shape (M×K×N) | run1 | run2 |
| --- | ---: | ---: |
| 4096×4096×4096 | 38.1032 ms / **3.6070** TFLOP/s | 38.1740 ms / **3.6003** |
| 1024×4096×4096 | 9.5539 ms / 3.5963 | 9.6340 ms / 3.5664 |
| 2304×4096×4096 | 21.4752 ms / 3.5999 | 21.4164 ms / **3.6099** |
| **best（用作分母）** | **3.6070** | **3.6099** |

**可达峰（两 run 均值）= 3.6085 TFLOP/s。**
⚠️ 注意：该实测值比 #175 报告里引用的 `3.2949664 TFLOP/s` **高 9.5%**。按
`ceiling-estimates-expire-when-the-tip-moves` 与本仓“分母必须实测”的纪律，本轮以**本轮
同时段实测**为准；旧值不再作为分母（这会使上界更严，方向结论不变）。

### 6.2 同 layout 只读 floor（诊断）

读 Q+K+V（bf16）+ 写一个 float，字节数 = 34,455,552 B（Q 8,388,608 + K 8,839,168 +
V 8,839,168 + O 8,388,608）；最优 4096 threads：run1 **64.19 GB/s**（0.53675 ms），
run2 **63.60 GB/s**（0.54175 ms）。

→ stock 5.759 ms 是该 byte floor 的 **10.7×**。表面上像 `attention-tile-quantization-
not-bandwidth` 的“10× 离 DRAM floor”签名；**但 §7 证明这 10.7× 不是字节**，而是 compute：
stock 有效吞吐已到可达 GEMM 峰的 87–90%。这正是该 ANTI recipe 的警告本身——大 floor 比
不蕴含可回收带宽。

---

## 7. F1b 与可组合上界

有效吞吐 = `4 · Tq · Tkv · D · H / stock_ms`（QK^T + PV 的 matmul FLOPs；softmax 不计入
FLOPs 但计入时间）。

| 量 | 512×512 | 1024×576 |
| --- | ---: | ---: |
| FLOPs/call | 18.23 GFLOP | 89.05 GFLOP |
| stock（两 run 均值） | 5.7586 ms | 27.4195 ms |
| stock 有效吞吐 | **3.1436 TFLOP/s** | **3.2477 TFLOP/s** |
| / 可达峰 3.6085 | **0.871** (run: 0.869 / 0.874) | **0.900** (run: 0.902 / 0.898) |
| F1b 门槛 ≥0.909 | **NOT FIRED** | **NOT FIRED** |
| max kernel 收缩 `1 − eff/peak` | **12.88%** | **10.00%** |
| attention 绝对时间（calls=1280） | **7.371 s** | **35.097 s** |
| **max 绝对节省** | **0.950 s** | **3.509 s** |
| **max e2e**（/204.26 s、/472.81 s） | **0.47%** | **0.74%** |
| attention wall share | 3.61% | 7.42% |

口径来源：`stock_ms × 1280 calls`；512 侧与 #175 的 scaled 绝对值一致
（#175：5.84 ms/call × 1280 = 7.47 s = 3.66% of 204.3 s；本轮 probe 5.759 ms → 7.37 s）。

**这个上界是最乐观情形**：假设 SDPA 的 matmul 达到大 GEMM 峰 **且 softmax 为零**。
`stock_eff/peak < 1` 的差额就是 softmax + 全部低效的总预算，所以上界 = `1 − eff/peak`。
现实可达增益 = `(1 − eff/peak) − softmax 占 stock 时间比`，后者在无 counters 时未知但
必为正 → 现实增益 < 上界。

### 7.1 与协议重复性比较（关闭 kernel 路由）

同 campaign 已实测的配对 AB/BA **对同一 candidate** 的两对 spread：

- round 6（#188/#189）：−5.1219% / −6.7380% → **1.62 pp**
- round 7（#190/#191）：−4.0142% / −6.7074% → **2.69 pp**

→ 配对协议的**实测重复性为 1.6–2.7 pp**（round 6 自身亦记录“无 block 校准的
admission_power.py”为方法学局限）。

**上界 0.47% / 0.74% 比该重复性低 3–5×。** 即使写出数学上完美的同数学 kernel，其 e2e
效应也落在两对配对结果的散布之内，按 F2“两对任一非正”规则有高概率被判非正，
按诚实口径根本无法被该协议区分于噪声。**因此 kernel 路由在写码前即被定价关闭。**

这与 AGENTS 的 PARK 口径一致：“park only when the expected effect cannot be
distinguished under the declared protocol or the implementation/maintenance cost is not
justified”——此处两者同时成立。

---

## 8. Falsifier 判决

| Falsifier（#192 评论预注册） | 判决 | 依据 |
| --- | --- | --- |
| **F1**（op 级 A/A）：无变体 bit-exact 且比 stock 快（两次独立 run、全 shape `faster_all`） | **FIRED** → 调用层关闭 | §5：无 arm 在全 shape 两次 run 均为负且脱离控制带；force-fused 512 −0.75% 被 no-op 控制 −0.74% 互消、1024 上 +0.01%；控制带 −1.5~+0.8% |
| **F1b**（roofline）：stock 有效吞吐 / 可达 GEMM 峰 ≥ 0.909 | **NOT FIRED**（诚实记录） | 0.869–0.902 < 0.909（1024 run1 的 0.902 接近） |
| F2（配对 AB/BA）：两对任一非正 | **NOT REACHED** | 无 op 级 winner，按协议未到 e2e |
| F3（RGB 质量） | **NOT REACHED** | 同上；无候选不产生像素 |
| F4/F5 | **NOT REACHED** | 无 candidate 臂 |

**F1b 数字门槛未触发，但 §7.1 的“上界 < 协议重复性”把 kernel 路由关掉** —— 这是比
预注册门槛**更严**的判定，方向因此为负而非未决。写明以免被读作“roofline 通过了所以还有戏”。

---

## 9. 为什么自定义 kernel 不写

候选原文：“同数学 kernel 或复用 MLX 变体”。变体已穷尽（F1）；剩下“同数学 kernel”。
不写的三条理由（均为本轮实测或同 campaign 实测）：

1. **可回收上界 0.47%/0.74% < 协议重复性 1.6–2.7 pp**（§7.1）。
2. **工程面**：要超过 stock 必须在 M4 上写出 ≥3.1 TFLOP/s 有效吞吐的 flash attention
   （MLX steel attention 已在此值附近），需 `simdgroup_matrix` MMA + 正确 online softmax
   + BF16 in/FP32 acc；写到“至少不输 stock”已不易，写到“逼近大 GEMM 峰且 softmax 不回退”
   是更大的门。Medium gate risk（MSL 自定义、需 A/A + 若非 bit-exact 需 #169 tolerance），
   换来的是低于噪声的 e2e。
3. **证据强度已足够闭环**：bit-exact 穷举 + no-op 控制论证 + 实测 roofline + 同 campaign
   配对重复性，四件独立证据同向。缺的只是 kernel 内 matmul/softmax 拆分——它只能把上界
   **收紧**，不能抬高（softmax 分数未知但必 >0）。

**未测项如实列出**：kernel 内 matmul vs softmax 时间拆分（需 GPU counters/shader capture）、
`align_K` 在 MLX kernel 内的逐 tile 成本、真实 mflux 调用中 strides 的逐元素运行时 dump
（本轮以调用点静态核对 + `contig-qkv` no-op 控制双重旁证）。

---

## 10. Timeline 交付

**未采集 before/after timeline 对。** 理由：本轮无 candidate 臂（F1 后无 winner），
对同一 `stock` 采集两次 8-step trace 并标注 before/after 会**伪造一个不存在的对比**，
违反“真实采集、不得用 mockup 充当上一版”。owner 规则“读不出 timeline 的收益声明不接收”
在本轮为空真：**本轮不作任何收益声明。**

若未来重开且出现 op 级 winner，timeline 对必须在配对 e2e 同 recorder 下补齐（window =
generate 阶段，报告阶段和 / GPU busy% / overlap% / bubble% 四类桶）。

---

## 11. Recipes 咨询与是否成立

| recipe | 状态 |
| --- | --- |
| [`attention-tile-quantization-not-bandwidth`](../../../recipes/attention-tile-quantization-not-bandwidth.md) (ANTI) | **调用层成立**：所有调用层变体都落在同一个 kernel binary 上，无法改 tile 量化/寄存器分配 → 与 Oasis 的 13 个 invocation cell 一致，none qualified。**其自定义-kernel 前提（FLOPs 远低于能力）在本目标不成立**（87–90% of peak）→ 本轮改用“有效吞吐定价”而非 flat-sequence sweep。 |
| [`decode-attention-at-floor-plus-math`](../../../recipes/decode-attention-at-floor-plus-math.md) (ANTI) | **方法成立（先量三 floors），decode 判决不迁移**：长序列 attention 的 binding roof 是 compute ceiling（3.61 TFLOP/s），不是 KV byte floor（63.6–64.2 GB/s，10.7× below stock）。half-Q-head 的“算术占比”技巧对 decode 有用，对 prefill-like 无效（matmul 本就是主体）。 |
| [`single-launch-bytes-set-the-bandwidth-roofline`](../../../recipes/single-launch-bytes-set-the-bandwidth-roofline.md) (ANTI) | **成立**：分母用**实测可达线**（3.6085 TFLOP/s）而非 datasheet。并发现旧引用值 3.2949664 已偏 9.5% → 与 `ceiling-estimates-expire-when-the-tip-moves` 一致，以本轮实测为准。 |
| [`sdpa-layout-dispatch`](../../../recipes/sdpa-layout-dispatch.md) (WIN) | **前提不成立（已核对）**：live path 调用点输入已是 `[B,H,T,D]` 4-D contiguous，无 broadcast、无 contiguous cast、无 3-D concat → 无 silent fallback 可翻。NAX off（gen 16）下 stock 已在 steel kernel 上。 |

**写出**：[`attention-effective-tflops-prices-the-kernel-route`](../../../recipes/attention-effective-tflops-prices-the-kernel-route.md)
（ANTI）—— 长序列 attention 的 kernel 路由定价法，即 `decode-attention-at-floor-plus-math`
的长序列对应物。smoke 的 recipe schema 环节对其 `OK`（§13）。

---

## 12. 候选 #2（step-cache / TeaCache）— 本轮不实现

候选池明文：候选 #2 “改像素，须 owner 质量口径裁定；未裁定前只写方案与判定建议，不实现”。
owner 触发消息亦重申“step-cache 需质量裁定”。**故本轮未写、未测 step-cache 任何代码。**

**判定建议（提交 owner 裁定）**：

- **收益**：#175 第 1 位，23–29% stages（512 侧 ~11.1–13.9 s/图 = **5.4–6.8% e2e**；
  1024 侧按 attention/qmm share 结构放大，上界更大）——**是本 workload 剩余最大的单候选**。
- **代价**：TeaCache/step-cache 复用上一步残差近似跳过整步，**直接改去噪轨迹 → 改 RGB**。
  这不是容差协议能覆盖的类别：#169 tolerance 只为 bit-exact 失败的 kernel 服务，不能为
  “主动丢弃步间差异”背书。必须由 owner 定义**质量口径**（相对什么参考：frozen RGB？
  FID/CLIP/人工盲评？容许的像素/感知漂移？逐分辨率是否同一口径？）。
- **若裁定 GO，最小闭环**：(1) owner 书面质量口径 + 参考集；(2) 在**未优化** stock 上冻结
  参考输出与口径阈值（real-question 协议的 frozen originals）；(3) 单 candidate 一测：
  gate/control（该口径的数值门）+ trace-OFF 配对 AB/BA + 双分辨率 + 同 recorder timeline
  + 逐 case 无回退；(4) F2 任一非正 → STOP 回执 + recipe。
- **建议**：GO 但**仅作为独立、单独裁定的 ticket**，不要与 kernel 类候选混在一轮
  （像素口径未定时任何 e2e 时间线都无法附质量结论）。

---

## 13. 秩序 / 校验

- **锁**：两次 run 各持有 `/tmp/enginetailor-metal.lock` 与
  `~/.cache/enginetailor/metal-measure.lock`（`orchestrate.lock_run`）；run 前后 twin/
  contention 快照无本机 measure/xctrace/probe 进程（`runs/contention-probe-final{1,2}.json`）。
- **trace**：本轮全程 trace-OFF（probe 不起 recorder），性能数字无 trace 折损。
- **JIT**：每臂 warmup 后计时；receipt 无 JIT 计入。read floor 的 `metal_kernel` 在 warmup
  中编译，不计时。
- **内存/swap**：probe 进程 `ru_maxrss` 51,953,664 / 51,904,512 B，`nswap=0`，`majflt=0/0`。
  probe 非 e2e 臂，不按 e2e 臂表报告 peak/swap；e2e 未跑故无 candidate peak 对比。
- **py_compile**：`probe_sdpa.py` 通过。
- **smoke**（`/tmp/qwenane313/bin/python -m enginetailor.smoke`）：recipe schema 环节
  `recipe attention-effective-tflops-prices-the-kernel-route OK`、`recipe INDEX OK`；
  全仓唯一失败为 **pre-existing** `enginetailor.models.qwen35_dlite.engine` →
  `No module named 'mlx_lm'`（rounds 5–7 同，与本轮无关）→ `SMOKE FAIL`。
  （用系统 `python3` 跑会因缺 torch 产生大量无关 FAIL，故以带 torch 2.14.1 的 venv 为准。）
- **recipe_browser --check**：`recipes=153 changed=1 errors=13 warnings=3`；
  13 个 error 全部落在 **pre-existing `recipes/PRINCIPLES.md`**（无 frontmatter、不在 INDEX，
  与本轮无关）；3 个 warning 落在 `m4-blocking-ane-predict-yields-no-gpu-concurrency`、
  `mlx-defer-prefix-wait-to-first-token`、`mlx-token-lookahead-presized-kv`（均非本轮文件）。
  **本轮 recipe 无 error、无 warning。**

---

## 14. 风险与局限

| 项 | 状态 |
| --- | --- |
| op 级控制带 | **−1.5% ~ +0.8%**（两 run、两 shape、两 no-op 控制）→ 对 ≥2% 机制方向结论稳健；对 force-fused 这类 <1% 现象不具分辨力（已论证其不可能 e2e 成立） |
| F1b 门槛 | **未触发**（0.869–0.902 < 0.909）——上界关闭不是该门槛关闭 |
| 配对协议分辨率 | 无本轮 A/A 校准；引用 rounds 6/7 的**实测**对间 spread 1.6–2.7 pp 作保守代理 |
| matmul/softmax 拆分 | 未测（GPU counters）；只能收紧上界，不能抬高 |
| e2e / 质量 | **未跑**；无候选，故不产生任何 e2e 或 RGB 声明 |
| 环境 | 测量基于 main `09eaaec`（PR #191 运行时 qmm 路径未合）；SDPA 杠杆与 qmm 路径独立，且本轮无 e2e，差异不进入数字 |
| smoke / browser | 各有 pre-existing 失败，均非本轮文件（§13） |

---

## 15. Reopen 触发

1. **owner 校准配对协议**：在 sub-1% effect 上跑 A/A calibration（`admission_power.py`）
   并证明两对 spread < ~0.5 pp → 512 上界 0.47% 仍不达标、需 <0.4%；或放宽协议重复性
   要求 → 届时自定义 kernel 尝试才有意义。
2. **GPU counters/shader capture** 发现 12.88%/10.00% 缺口中有一块**不在 softmax/matmul**
   （如 occupancy cliff、mis-tiling、`align_K` 谓词成本超预期）→ 可绕过“达到大 GEMM 峰”
   的前提直接修机制。
3. **target 形状/精度变更**（如 D=96、FP16 计算、分辨率档变化）改变 stock kernel 的 tile
   经济学 → 重新定价。
4. **MLX 升级**改变 steel attention 实现或 NAX 可用性（如 g17+ / macOS 26.2+ 在新硬件上）
   → 重新核对 dispatch 与峰。

---

## Conclusion

**STOP — 调用层关闭 + kernel 路由定价关闭。**

8 个同数学调用层变体在真实形状上 bit-exact，但没有任何一个产生脱离 no-op 控制带
（−1.5% ~ +0.8%）的正效应（F1 fired）；stock 已运行在可达 BF16 GEMM 峰的 87.1%/90.0%，
故同数学 kernel 的可回收上界为 0.95 s（0.47%）/ 3.51 s（0.74%）e2e，且假设 softmax 为零；
该上界低于同 campaign 实测的配对协议重复性 1.6–2.7 pp 达 3–5×。**自定义 kernel 即使写出
也无法被现有门禁区分于噪声**，故在写码前停止。无源码变更、无运行时面、无 e2e、无
timeline 对；archive_only。step-cache（候选 #2）待 owner 质量裁定，本轮只给判定建议（§12）。
