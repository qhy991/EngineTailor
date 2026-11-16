# RESULT — 第 93 轮：SDPA 派发路径核对 + 同几何探针改成可执行（#453）

- kind: **paper-code / archive_only**（device_runs: 0；不加载模型、不取锁、不建 ANE 包）
- base `7a7f7012`；新增 `probe/jev_sdpa_dispatch.py`、`tests/test_jev_sdpa_dispatch_probe.py`、
  本目录 `META.md` / `RESULT.md`
- 不改 `enginetailor/` 源码，不改 oracle/gate，不写 KEEP/STOP，不声称任何 C3 候选成立
- 预登记判据在 §5；**设备运行之前落盘**

---

## 0. 结论先行

1. **13.38 ms 的 SDPA 不是“bd256 没有融合内核”，也不是 MLX 版本差异。**
   MLX 0.32.4 的 `ScaledDotProductAttention::use_fallback` 对 `head_dim == 256`、
   `q_len > 8` 的 prefill **主动选择 unfused fallback**，源码注释是
   “Unfused path is faster for following shapes”（`scaled_dot_product_attention.cpp:1458-1460`）。
   bd256 的 `steel_attention` 内核确实在 `mlx.metallib` 里，只是这条形状不走它。
   第 92 轮拿 bd128 atlas 锚（2.744 ms）比 8×256 的 13.38 ms，比的是
   **fused 与 fallback 两条派发路径**；4.98× 的主要解释是派发路径，
   版本不再是必要解释（A0 仍会确认 0.32.4 上 atlas 的价格）。

2. **波前的 K=2 切分可能自己制造了这笔 fallback 费用。** 同一份源码里，
   non-NAX + `head_dim == 256` + `q_len >= 2048` + `q_len == kV_len` 会走 **fused**
   （`:1452-1455`）。在 non-NAX（M4）上，stock 路径的 T=2786 满足这条，而波前的每个 chunk 是
   `q_len=1393`（chunk 1 是 `1393 vs 2786`），落到 `:1460` 的 fallback。
   也就是说：**stock 的 FA 走 fused，波前把它推到了 fallback**；
   C3 账本里的“SDPA 贵”可能有一部分是波前切分的派发代价，不是注意力本身的代价。

3. **下一枪不是手写 split，而是 `force_fused=True`。** MLX 已经把同几何的
   bd256 steel_attention 暴露为 `force_fused`（`mlx/core/fast.pyi:101`）。
   第 92 轮 Q2 的手写 split 与 MLX 的 fallback 同属物化 scores 的
   `matmul + softmax + matmul` 路线（`fast.cpp:835-886`），手写 Python 的
   blocked 循环不太可能靠 dispatcher 层拿到数量级收益。真正要测的是：
   **在 1393/1393 与 1393/2786 两个形状上，forced fused 是否真的比 fallback 快。**
   这是一个**无模型、无 ANE、10 秒级**的测量；若快，候选可能只是一行
   `force_fused=True`（在 Jev 的注意力包装里按形状开启）。

4. **决策门槛（预登记）**：C3 需要 114.7 lane ms；其它已识别项合计 49.1 lane，
   所以 SDPA 需要 **≥65.6 lane ms**（= 94.05 raw ms）。探针按 **12 个 FA unit 求和**
   （6 层 × 2 chunk），不再用第 92 轮的 `median × 12`：
   - 总节省 ≥ 65.6 lane（94.0 raw）→ **CANDIDATE**（下一轮实现 + gate）；
   - 30–65.6 lane → **MARGINAL**（只报数，不开候选、不关 C3）；
   - < 30 lane 或 forced fused 更慢 → **CLOSE**（SDPA 在这条路径上没有可回收量）。

5. **本轮 device_runs: 0。** swap used 5898 MiB（owner 门槛 < 3072 MiB），
   不满足开测条件；探针、判据、静态检查、单元测试已就绪，swap 回落后一条命令即可。

---

## 1. 源码证据（零设备，钉住版本）

版本与产物：

| 项 | 值 | 来源 |
|---|---|---|
| MLX | **0.32.4** | `jev-m4-env/.../mlx-0.32.4.dist-info/METADATA` |
| mlx-vlm | **0.7.11** | 同上 |
| MLX 源码 tag | `v0.32.4` = `36969c094354086e15d2a327a9c50feb20b9cf11` | `gh api repos/ml-explore/mlx/commits/v0.32.4` |
| bd256 fused 内核 | 存在 | `strings mlx.metallib \| grep steel_attention_.*bd256_bv256` |

内核产物（运行时，非推断）：

```
steel_attention_float16_bq32_bk16_bd256_bv256_wm4_wn2_maskbool_
steel_attention_float16_bq32_bk16_bd256_bv256_wm4_wn2_maskfloat16
steel_attention_bfloat16_bq32_bk32_bd256_bv256_wm4_wn2_maskbool_
```

派发关键路径（`mlx/backend/metal/scaled_dot_product_attention.cpp`，tag `v0.32.4`）：

```cpp
// :1452-1455  non-NAX + bd256 + q_len>=2048 + q_len==k_len  -> fused
if (!metal::is_nax_available() && q.dtype() != float32 && do_causal &&
    query_head_dim == 256 && query_sequence_length >= 2048 &&
    query_sequence_length == k.shape(2)) {
  return false;                      // false = use fused kernel
}

// :1458-1460  everything else with bd256 prefill -> fallback
// Unfused path is faster for following shapes.
if (query_sequence_length > 8) {
  return query_head_dim == 192 || query_head_dim == 256;
}
```

`force_fused`（`:1404-1413`）在 `has_fused_kernel` 通过时直接 `return false`，
即绕过上面的 fallback 选择；bd256 在 `has_fused_kernel` 的 white list 里
（`:967-972`）。

Fallback 的实现（`mlx/fast.cpp:819-886`）是**物化 scores** 的三步：

```cpp
auto scores = matmul(q, swapaxes(k, -1, -2, s), s);   // :835
...
int offset = kL - qL;                                 // :842 右对齐 causal
return greater_equal(q_idx, k_idx, s);
...
scores = softmax(scores, {-1}, true, s);              // :878  fp32 softmax
auto out = matmul(scores, v, s);                      // :886
```

对 row 655 的 chunk 1（q 1393 / kv 2786 / 8 q heads / 2 kv heads / bd256）：

```
scores [1, 2, 4, 1393, 2786] fp16  ≈ 59.2 MiB
softmax 输入 fp32                 ≈ 118.4 MiB（再加输出）
```

这解释了为什么 fallback 的 13.38 ms 与 bd128 fused 锚不在一个量级：
fallback 要把 59–118 MiB 的 scores 写出来、读回去，fused 则在 tile 里在线 softmax。

NAX 分支：`is_nax_available()` 要求 macOS 26.2+ 且 GPU gen ≥17
（`device.cpp:978-995`）。按源码的 gen≥17 条件，M4 属于 non-NAX 分支；
这是推断，探针的 `stock_full` arm 会在真实主机上验证（见 §5.2 R1）。

---

## 2. 这对 C3 账本意味着什么

### 2.1 第 92 轮的 4.98× 比较需要改口径

第 92 轮：

```
atlas bd128 T=1408 fused      2.744 ms
按 T 归一到 1393             2.686 ms
Jev 8×256 fallback          13.38 ms
比值                          4.98×
```

源码显示两者不是同一条派发路径：atlas 的 bd128 走 fused，Jev 的 bd256 prefill
走 fallback。差值里混着 **kernel 实现**（fused vs fallback）与 **几何**
（16×128 vs 8×256）两个变量。第 92 轮把 Q0 设计成“排版本”，现在看还不够：
**Q0 只能证明 0.32.4 上 atlas 仍是 2.7 ms，不能把 2.686 当成 8×256 的 fused 地板。**
真正的同几何地板是 `force_fused=True` 的 bd256 steel_attention。

### 2.2 stock 与波前的派发差异

| 路径 | q_len | kV_len | 派发（non-NAX，bd256，causal） | 依据 |
|---|---:|---:|---|---|
| stock 全序列 | 2786 | 2786 | **fused** | `q_len >= 2048 && q_len == k_len` |
| 波前 chunk 0 | 1393 | 1393 | **fallback** | `q_len < 2048`，落到 `:1460` |
| 波前 chunk 1 | 1393 | 2786 | **fallback** | `q_len < 2048`，落到 `:1460` |

所以第 89 轮 `gpu_only` lane 里的 SDPA 价格，包含一项**波前切分带来的派发代价**：
stock 本来可以走 fused，K=2 之后走 fallback。这不是“注意力算子贵”，
而是“切分改变了派发”。如果 forced fused 在 chunk 形状上明显更快，
那么候选的最低成本实现就是**在波前的注意力入口按形状加 `force_fused=True`**，
不需要新内核、不需要新 ANE 程序。

### 2.3 修正后的决策算术

其它项沿用第 92 轮（都是 forced-eval 上界）：

| 项 | per unit 节省 | ×unit | raw ms | lane ms（×0.69732） |
|---|---:|---:|---:|---:|
| `out_proj` | 0.788（4.52−3.732） | 36 | 28.368 | 19.78 |
| `o_proj`+gate | 1.64（5.84−4.20） | 12 | 19.680 | 13.72 |
| `normalize_qk` | 0.62（2.32−1.70） | 36 | 22.320 | 15.56 |
| **合计** | | | **70.368** | **49.06 ≈ 49.1** |

```
C3 门槛                         114.7 lane
其它项上界                       49.1 lane
=> SDPA 必须贡献               65.6 lane
=> 对应 raw                    65.6 / 0.69732 = 94.05 raw ms
```

探针的 `saved_raw` = 12 个 FA unit 的 `default_ms − fused_ms` 之和。
等价地，`6 × (c0_saving + c1_saving)`。判定：

| saved (lane) | 判定 | 动作 |
|---:|---|---|
| **≥ 65.6** | CANDIDATE | 下一轮实现按形状 `force_fused`，跑注册 gate，再谈 C3 |
| 30–65.6 | MARGINAL | 只报数；不开候选、不关 C3；其它项需重新定价才可能过线 |
| < 30 或 < 0 | CLOSE | SDPA 在这条路径上没有可回收量；C3 按第 92 轮 §5 关闭 |

> 60 lane 是第 92 轮 R2 的“候选筛选线”；本轮仍报它，但 **C3 的硬线是 65.6**。
> 落在 60–65.6 的数只算“SDPA 有空间”，不等于 C3 过线。这是本轮修正的一处
> 判据不一致（第 92 轮 R2=60、R3=114.7，两者之间没有换算）。

### 2.4 median × 12 与逐 unit 求和

第 92 轮的 160.56 raw = `13.38 × 12`，其中 13.38 是 12 个 FA unit 的**中位**。
波前的 12 个 unit 是两种形状（chunk 0 / chunk 1）各 6 个，中位只在 6/6 且形状内
价格一致时才等于均值。本轮探针：

- zeros arm 分别测 c0、c1，再用 `6 × (c0 + c1)` 合成；
- real arm 对 12 个真实 unit 逐个测，直接求和；
- receipt 同时报 `13.38 × 12`，差值 >10% 时标注“第 92 轮的 median×12 需要修正”。

不预判差值有多大；本轮只把口径固定下来。

---

## 3. 本轮交付的代码

### 3.1 `probe/jev_sdpa_dispatch.py`

- **默认行为是静态检查**（不 import MLX）：版本、`force_fused` 绑定、
  mlx-vlm 的 `scaled_dot_product_attention` 签名、Jev 的 `Wavefront`/`Engine`、
  双锁路径、swap/thermal 门、git 干净度。退出码 0/1。
- **`--run --execute`** 才做设备测量；`--execute` 是第二道确认，防止误触。
- **锁**：必须由祖先进程 `orchestrate.lock_run` 持有双 Metal 锁；脚本用
  `inherited_lock_fds` 按 dev/inode 验证，不认环境变量。
- **owner 的 swap 门**：`swap used > 3072 MiB` 直接拒跑；thermal>0 拒跑。
- **zeros arm**（无模型、无 ANE）：四个形状 × `default` / `force_fused`：
  - `atlas_bd128_T1408`（16,2,1408,1408）——环境对照；
  - `jev_c0_bd256`（8,2,1393,1393）；
  - `jev_c1_bd256`（8,2,1393,2786）；
  - `stock_full_bd256`（8,2,2786,2786）——验证 stock 的 2048 阈值行为。
- **可选 real arm（`--real`）**：用 `ane.Wavefront` 的**GPU-MLP twin** 跑真实
  row 655，捕获 12 个 FA unit 的真实 q/k/v（不建 ANE 程序、不加载 Core ML），
  逐 unit 测 default/fused，并报 forced-fused 对 default 的 `max|Δ|` / rel-RMSE。
  twin 只改 MLP 的执行设备，schedule/形状/cache/mask 与生产波前一致；twin 的
  数值不是生产 ANE 数值，不能用来做端到端语义判定。
- 每个 arm 前后记 swapouts/thermal/load；swapouts 增长或 thermal>0 的窗口标 VOID。
- receipt 同时写 raw / lane / 判定 / 未运行原因；拒绝覆盖已有 receipt。

### 3.2 `tests/test_jev_sdpa_dispatch_probe.py`

7 个 CPU 单元测试（不 import MLX）：右对齐 causal offset、6×2 求和、swap 解析、
C3 65.6 线、30/60 边界、负节省、账本常量。用于防止后续改动静默移动判据。

---

## 4. 本轮实际执行的检查

```text
$ python3 -m py_compile probe/jev_sdpa_dispatch.py        -> OK
$ python3 probe/jev_sdpa_dispatch.py                      -> ok: true, errors: []
  mlx_version 0.32.4 / mlx_vlm_version 0.7.11
  vlm_sdpa_signature: {cache, scale, mask, sinks, ...} ✓
  force_fused_binding ✓ / wavefront_module ✓ / engine_module ✓
  swap_gate: false  (5898 MiB > 3072 MiB —— 正确地拒绝开测)
$ python3 -m unittest tests.test_jev_sdpa_dispatch_probe -v -> 7 tests OK
```

`strings mlx.metallib` 的 bd256 内核存在性见 §1。
**没有加载模型、没有取锁、没有 Metal 调用、没有 ANE 程序、没有 gate/bench。**

---

## 5. 预登记判据（设备运行之前，v2）

### 5.1 Arms

| arm | 形状 | 作用 |
|---|---|---|
| A0 atlas control | 16 q heads / 2 kv / 1408×1408 / bd128 | 环境/版本对照 |
| A1 chunk 0 | 8 / 2 / 1393×1393 / bd256 | 波前 chunk 0 |
| A2 chunk 1 | 8 / 2 / 1393×2786 / bd256 | 波前 chunk 1 |
| A3 stock full | 8 / 2 / 2786×2786 / bd256 | 验证 stock 走 fused |
| R1–R12 real | 12 个真实 unit | 真实输入确认 + 数值差 |

每个 arm 都是 `default` 与 `force_fused=True` 两臂；5 warm + 21 次中位。

### 5.2 判据

- **R0（环境）**：A0 的 default 与 fused 中位都落在 **[1.8, 4.0] ms**，否则
  版本/派发漂移，A1–A3 的解释作废（只报数，不判 C3）。
- **R1（stock 阈值）**：A3 的 default 与 fused 应该接近（都走 fused）。
  若 default 明显慢于 fused，说明本机走了另一条派发分支（如 NAX），
  “波前把 fused 推成 fallback”的机制需要重写；此时只报 A1/A2 的
  default-vs-fused，不引用 §2.2 的 stock 对照。
- **R2（chunk 节省）**：`c0_saving = A1.default − A1.fused`，
  `c1_saving = A2.default − A2.fused`；
  `saved_raw = 6 × (c0_saving + c1_saving)`。
- **R3（C3）**：按 §2.3 判定 CANDIDATE / MARGINAL / CLOSE。
- **R4（数值）**：real arm 的 `max|Δ|` 与 rel-RMSE **只作信息**，不是 gate；
  若相对误差 >1e-2，任何候选在进 gate 前先做局部误差说明。本轮不判 gate。
- **VOID**：任一窗口 swapouts 增长或 thermal>0 → 该窗口 VOID；VOID 不进判定。

### 5.3 设备预算（下一轮）

- zeros arm：4 形状 × 2 臂 × 26 次 ≈ **5–10 s**，无模型，峰值约 300 MB
  （chunk 1 的 fallback 要物化 59 MiB fp16 scores + 118 MiB fp32 softmax 输入）；
- real arm（可选）：模型 load ~10 s（4.1 GB 权重，与既有 Jev 路径同量级）+
  vision/twin ~5 s + 12 unit × 2 臂 × 26 次 ≈ 10–15 s；模型释放后 timing 阶段
  峰值约 500 MB；总 **< 1 min**；
- 不建 ANE 程序、不跑 gate/bench、不改源码。

### 5.4 运行命令

```bash
python3 orchestrate/lock_run.py \
  --lock /tmp/enginetailor-metal.lock \
  --lock ~/.cache/enginetailor/metal-measure.lock -- \
  /Users/haiyan-mini/Agent4Kernel/jev-m4-env/bin/python \
  probe/jev_sdpa_dispatch.py --run --execute --real \
  --out runs/round93-sdpa-dispatch-20261117/receipt.json
```

前置条件：`swap used < 3072 MiB`（owner 门槛）、thermal 0、clean checkout。

---

## 6. 未运行与边界

- **本轮没有运行任何设备 arm**：§5 的探针是代码，不是结果；A0–A3/R1–R12 的数
  一个都还没有。
- **源码分支未在真机确认**：`is_nax_available()` 的 gen 判断来自源码；M4 属于
  non-NAX 是推断，A3 的 stock 对照专门验证它。
- **wheel 与 tag 的对应**：按 `mlx-0.32.4` + tag `v0.32.4` 引用；若 Apple 的 wheel
  打了私有补丁，派发可能不同。metallib 内核存在性与静态检查只能降低、不能消除
  这个风险。
- **GPU-MLP twin 不是生产路径**：real arm 的 q/k/v 来自 GPU MLP（非 ANE MLP），
  所以只用于“真实形状 + 数值差”，不能用于端到端语义或 ANE lane 的定价。
- **zeros arm 的数据无关性**：attention 内核没有数据相关分支；zeros 的价格对
  C3 判定足够，real arm 是确认而不是替代。
- **其它项 49.1 仍是上界**：若 R2 落在 30–65.6 的边际带，需要重新定价
  out_proj/o_proj/qknorm，C3 才可能过线；本轮不预支。
- **不声称 C3 成立或关闭**，不产生 candidate，不改 cell 状态。

---

## 7. 复现命令（零设备）

```bash
# 1) 源码派发（v0.32.4）
curl -sL https://raw.githubusercontent.com/ml-explore/mlx/v0.32.4/mlx/backend/metal/scaled_dot_product_attention.cpp \
  | sed -n '1390,1464p'
curl -sL https://raw.githubusercontent.com/ml-explore/mlx/v0.32.4/mlx/fast.cpp \
  | sed -n '819,890p'

# 2) 产物里的 bd256 内核
strings /Users/haiyan-mini/Agent4Kernel/jev-m4-env/lib/python3.12/site-packages/mlx/lib/mlx.metallib \
  | grep -o 'steel_attention_float16_bq[0-9]*_bk[0-9]*_bd256_bv256[a-z0-9_]*' | sort -u

# 3) 静态检查 + 单元测试
python3 probe/jev_sdpa_dispatch.py
python3 -m unittest tests.test_jev_sdpa_dispatch_probe -v
```

---

## 8. 待决

| 项 | 现场 | 需要谁 |
|---|---|---|
| 本探针 | 代码/判据已就绪，未运行 | swap <3 GiB 的窗口，worker 直接跑 |
| forced fused 若 ≥65.6 lane | 下一轮：按形状在 Jev 注意力入口开 `force_fused`，跑注册 gate | worker |
| 若 30–65.6 | 重新定价 out_proj/o_proj/qknorm，再判 C3 | worker |
| 若 <30 / 更慢 | 按第 92 轮 §5 关闭 C3 的 SDPA 分支 | owner 确认关闭 |
| #230 A2 表不在 main | 第 92 轮 §8 已记；本轮未动 | owner 裁定是否搬进 main |

没有“待合并的算法改动”：本轮不产生 candidate。
