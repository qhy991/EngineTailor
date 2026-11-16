# RESULT — 第 92 轮：C3 余量账本核对 + SDPA 几何探针预登记（#447）

- kind: **paper-code / archive_only**（device_runs: 0；不加载模型、不取锁、不建 ANE 包）
- base `d4d1a284`；只新增 `runs/round92-c3-ledger-20261116/{META.md,RESULT.md}`
- 不改源码、不改 oracle/gate、不写 KEEP/STOP、不声称任何 C3 候选成立
- 预登记探针的判据在 §6，**设备运行之前落盘**

---

## 0. 结论先行

1. **第 91 轮引用的“剩余 25.2% + 11.7% = 36.9%”是三个可复现口径里最低的一个。**
   用同一份第 89 轮 receipt 的逐 unit 求和，剩余组是 **564.6 lane ms（49.2%）**；
   用 #229/A2 的每 unit 中位，是 **527.2 lane ms（46.0%）**。差距来自两点：
   GDN 行**漏掉了 q/k L2 normalize**（2.32 ms/unit × 36 = **58.2 lane ms**），
   以及 GDN 行用中位、FA 行用求和，**同一张表混了两种口径**。方向不变，
   但“还剩多少要定价”被低估了约 **100–140 ms**。

2. **修正后的最大单项不是投影，是 FA 的 SDPA：13.38 ms/unit × 12 = 160.6 raw ms（112.0 lane ms）。**
   同主机、同总宽度、同 FLOPs 的一个独立锚（op-atlas，16 heads × 128，T=1408，causal，fp16）
   只要 **2.744 ms**；Jev 的 8 heads × 256 几何是它的 **4.98×**。这不是“没有融合内核”：
   `mlx.metallib` 里有 `steel_attention_*_bd256_bv256` 融合内核，也有 `sdpa_blocked` 分块兜底。
   但 atlas 是 MLX 0.31.2、第 89 轮是 0.32.4，**版本是必须先排掉的混淆**。

3. **C3 的 114.7 ms 门槛只能作为“SDPA 必要条件”问题来判定。**
   已识别的其余可回收项（out_proj 19.8 + o_proj 13.7 + q/k normalize 15.6）
   合计只有 **49.1 lane ms**，单独不够 114.7；SDPA 的上限 **89.5 lane ms** 也只有和它们
   相加才过线（保守 138.6 / 乐观 148.3）。所以：**SDPA 的 split/blocked 实现若不比现在的
   融合路径快，C3 就关闭；若快 ≥60 lane ms，C3 才继续。** 这个数是下一轮探针的第一判据。

4. 本轮**不判定 C3 成立或关闭**，只把账本修正、把探针预登记。设备成本约 **3–5 分钟**
   （stock 文本路径、JEV_ANE_WAVEFRONT=0、不建包、不跑 gate），有窗口即可执行。

5. 合并/待决清单见 §7：唯一待合 PR 仍是 **#170**（MERGEABLE，owner 动作）；
   三个欠账 A/B 仍 VOID；本仓库没有可用的 merge CLI，PR 由人合并。

---

## 1. 证据与口径

### 1.1 三个锚

| 锚 | 量 | 值 | 口径 |
|---|---|---:|---|
| 第 89 轮 `gpu_only` | GPU lane `g_lane` | **1147.3 ms** | 同一 schedule，ANE 不调用 |
| 第 89 轮 `inventory` | 串行 GPU 总时 `g_inv` | **1645.27 ms** | 每子层单独 `mx.eval`（上界） |
| 跨 run 缩放 | `k = g_lane / g_inv` | **0.69732** | 只用于把串行价映射到 lane 占比 |

`g_inv` 的构成（`/tmp/r229/out-1/report.json`，48 units = 36 GDN + 12 FA）：
`in_layernorm 37.8 + mixer_total 1489.6 + residual 37.3 + post_layernorm 29.7 + build_feed 51.0 = 1645.3`。

### 1.2 两个被引用的“剩余组”

第 89 轮 §7 的表（本轮核对对象）：

| 行 | 占 GPU lane | est ms |
|---|---:|---:|
| GDN `in_proj_qkv` | 30.0% | 344.1 |
| **GDN conv1d+递推+norm+`out_proj`** | **25.2%** | **289.4** |
| **FA RoPE+SDPA+`o_proj`** | **11.7%** | **134.6** |
| GDN `in_proj_z` | 10.7% | 122.2 |
| FA `q_proj` | 8.6% | 98.8 |
| `build_feed` / 两个 norm / 残差 / `in_proj_b,a` / `k_proj` / `v_proj` | 13.8% | 158.2 |
| **“全部输入投影”** | **65.3%** | **749.3** |

---

## 2. 账本核对：三处需要修正

### 2.1 GDN 行漏了 q/k L2 normalize（58.2 lane ms）

用 #229/A2 的每 unit 中位（同一行 655、同一 chunk 1393、同主机）复现该行：

```
conv1d+silu   2.40
gated_delta   3.91      (= 递推)
gdn_norm_z    0.85
out_proj      4.52
-------------
合计         11.68 ms/unit × 36 = 420.48 raw ms × 0.69732 = 293.2 lane ms
```

表里是 **289.4**，差 **+1.3%**，落在 A2 与第 89 轮两次 session 的漂移量级内。
**但 `_normalize_qk`（q/k 的 L2/RMS normalize）不在这个和里**：
A2 记 **2.32 ms/unit**，× 36 = 83.52 raw ms = **58.24 lane ms**。
它在 §7 表里**没有任何一行**（`in_proj_a/b`、`k_proj`、`v_proj` 各自有行，唯独它没有）。
若把 “norm” 按字面理解成包含它，该行应是 **17.00 ms/unit**、不是 11.68。

> 这是本轮最实在的一处：**第 91 轮说“25.2% 还没定价”，实际还没定价的是 30.3%**
> （25.2% + 58.2/1147.3 = 5.1%）。

### 2.2 “全部输入投影 65.3% / 749.3”把 FA 组算进去了

六个投影行相加：

```
qkv 344.1 + z 122.2 + q 98.8 + ba 18.4 + k 17.5 + v 13.7 = 614.7  (53.6% of lane)
749.3 − 614.7 = 134.6  = 恰好是 FA 组那一行
```

所以这个“合计”行是**投影 + FA 组**，不是“全部输入投影”。第 91 轮实际用的是
**53.5%（614.7 / 1147.3 = 53.6%）**，所以第 91 轮的“投影覆盖 53.5%”是对的；
错的是第 89 轮 §7 的合计行，不应再被引用。

### 2.3 GDN 行用中位、FA 行用求和：同一张表两种口径

- GDN 行（293.2）可从中位 ×36 复现（见 2.1）；
- FA 行（134.6）= inventory 的 **求和** `mixer_rest 192.97 × 0.69732`，逐位复现；
- 而 inventory 的 GDN `mixer_rest` **求和**是 616.70 raw → **430.0 lane ms**（37.5%），
  比表里的 289.4 高 140.6 lane ms —— 因为求和把少数慢 unit 的尾巴也算进来，
  中位×36 不含尾巴。

两种口径没有对错，但**不能在同一张表里混用**。修正后的预算必须两列都报（§3）。

---

## 3. 修正后的逐算子预算

A2 的每 unit 中位（`#230` commit `88785f0f`，`runs/jev-m4-pipeline-scan/RESULT.md` 的
“Mixer stage attribution”表；MLX 0.32.4、row 655、chunk 1393、forced-eval）。
`raw = 中位 × unit 数`；`lane = raw × 0.69732`。

| 算子 | 类别 | 中位/unit | n | raw ms | lane ms | 占 lane |
|---|---|---:|---:|---:|---:|---:|
| **SDPA** | FA | **13.38** | 12 | **160.56** | **112.0** | **9.8%** |
| **`out_proj`** | GDN | **4.52** | 36 | **162.72** | **113.5** | **9.9%** |
| **`gated_delta`** | GDN | **3.91** | 36 | **140.76** | **98.2** | **8.6%** |
| `conv1d`+silu | GDN | 2.40 | 36 | 86.40 | 60.2 | 5.2% |
| `normalize_qk` | GDN | 2.32 | 36 | 83.52 | 58.2 | 5.1% |
| `o_proj`+gate | FA | 5.84 | 12 | 70.08 | 48.9 | 4.3% |
| `gdn_norm_z` | GDN | 0.85 | 36 | 30.60 | 21.3 | 1.9% |
| FA `q_norm`+`k_norm`+rope | FA | 1.78 | 12 | 21.36 | 14.9 | 1.3% |
| **合计（剩余组）** | | | | **756.0** | **527.2** | **46.0%** |

**两种口径的合计**：

| 口径 | 剩余组 lane ms | 占 lane |
|---|---:|---:|
| 第 89 轮 §7 表 | 424.0（289.4 + 134.6） | 36.9% |
| A2 中位 × unit | **527.2** | **46.0%** |
| inventory 求和（GDN+FA `mixer_rest`） | **564.6** | **49.2%** |

**结论：剩余组的账面是 424–565 lane ms，取决于口径；第 91 轮引用的 424 是最低值。**
本轮探针按 **中位口径** 设计（它对应“典型 unit”），并把求和口径的 +37 lane ms 尾巴作为未测。

---

## 4. 关键发现：SDPA 是决定性的单项（上限 89.5 lane ms）

### 4.1 同 FLOPs、同主机的独立锚：2.744 ms vs 13.38 ms

`experiments/op-atlas-20261107/cells/sdpa__sdpa__m5__T1408__gpu__fp16.json`（tracked on main）：

```
shape:   heads=16, kv_heads=2, head_dim=128, T=1408, causal=true, fp16
timing:  median 2.74396 ms (p25 2.7394, p75 2.8259)
notes:   mlx.fast.scaled_dot_product_attention mask='causal',
         native GQA (kv heads not repeated)
```

Jev 的 FA：`heads=8, kv_heads=2, head_dim=256, T=1393, causal, fp16`。
**总 q 宽度都是 2048**（16×128 = 8×256），所以 QKᵀ/PV 的 FLOPs 相同；
KV 字节 Jev 是 2×（2×256 vs 2×128），在总流量里是小项。
按 T 归一：`2.744 × (1393/1408)² = 2.686 ms`。Jev 的 13.38 / 2.686 = **4.98×**。

这不是同一个 session 的数（atlas 是 2026-11-07、MLX 0.31.2；A2 是 0.32.4），
所以它**只能当筛选锚，不能当结论**。但它把可疑点从“SDPA 贵不贵”缩到
“**geometry（8×256 vs 16×128）还是 MLX 版本/dispatch**”。

还有一个结构差异要一起写：**atlas 有 16 个独立 head-block，Jev 只有 8 个**。
M4 GPU 是 10 核；如果 prefill kernel 按 head 分块，8 个 block 本身就可能跑不满，
而 16 个 block 可以。这个假设与“bd256 内核慢”是两件事，Q0/Q1 能把它们分开。

### 4.2 不是“没有 bd256 融合内核”

检查 `jev-m4-env` 的 MLX 运行时产物：

- `mlx/lib/mlx.metallib` 含 `steel_attention_*_bq32_bk16_bd256_bv256_wm4_wn2_maskbool`
  （fp16 与 bf16、causal/maskbool 变体），与 bd128/bd192 的同类内核并列存在；
- `include/…/kernels/sdpa_blocked.h` 提供 `sdpa_blocked_scale_copy` /
  `sdpa_blocked_causal_mask`（分块、物化 scores 的兜底路径）；
- `sdpa_vector.h` 的 `L=256` 变体是 decode/vector 路径，不是这里的 prefill。

**所以“head_dim 256 没有融合内核，只能走慢路径”这个假设不被产物支持**，
本轮把它记为**已排除的猜测**。剩下要测的是：同一版 MLX 上，bd256 与 bd128 的
实际价格差多少，以及差在 kernel 还是 dispatch。

### 4.3 上限（筛选，不是可回收估计）

```
SDPA 上限 = (13.38 − 2.686) × 12 = 128.3 raw ms × 0.69732 = 89.5 lane ms
```

89.5 < 114.7，**单靠 SDPA 也不够过 C3 门槛**；它必须和 §5 的其它项相加。
而 2.686 是“另一个 geometry 的融合价”，**不是** 8×256 的 split 实现价；
真正的分母是 §6 的 Q2（同 geometry 的手工 split/blocked 参考）。

---

## 5. C3 组合判定：SDPA 是必要条件

用已测地板（§3 的中位 + 第 91 轮纯 GEMM 价 + atlas 的 norm/rope/conv 价）做筛选。
**地板取保守端**（小项的可回收宁可少算）：

| 项 | in-lane/unit | 已测地板（保守） | 可回收/unit | raw ms | lane ms | 依据 |
|---|---:|---:|---:|---:|---:|---|
| **SDPA（8×256）** | 13.38 | 2.686（16×128 锚） | 10.69 | 128.3 | **89.5** | atlas，跨版本 |
| `out_proj` | 4.52 | 3.732（同形纯 GEMM） | 0.79 | 28.4 | 19.8 | 第 91 轮 §2.2 |
| `o_proj`+gate | 5.84 | 4.20（GEMM 3.732 + transpose/gate ~0.47） | 1.64 | 19.7 | 13.7 | 第 91 轮 §2.2 |
| `normalize_qk` | 2.32 | 1.70（atlas rmsnorm ×2 + 2 scalar mul） | 0.62 | 22.3 | 15.6 | atlas norm |
| `gdn_norm_z` | 0.85 | 0.85（rmsnorm+swiglu 已在地板） | **0** | 0 | 0 | atlas norm |
| `conv1d`+silu | 2.40 | 4.52（atlas 8192ch × 6144/8192 折算） | **0** | 0 | 0 | 已在地板下 |
| FA norm+rope | 1.78 | 2.12（atlas rope + 2 norm） | **0** | 0 | 0 | 已在地板下 |
| `gated_delta` | 3.91 | **无** | 未知 | — | — | 自定义 chunked kernel |

**合计（保守端，不含 gated_delta）**：`89.5 + 19.8 + 13.7 + 15.6 = 138.6 lane ms`。
若 qknorm 用 1.4、o_proj 用 3.93 的乐观端，合计约 **148.3**；两端都不改变下面的判定。

```
过 C3 门槛（114.7）的两种情形：
  有 SDPA：138.6（保守）– 148.3（乐观） ≥ 114.7  ✓（SDPA 占 89.5，是必要条件）
  无 SDPA： 49.1（保守）– 62.7（乐观） < 114.7  ✗
```

**所以：C3 的下一步不是“再定价一个组”，而是“先判 SDPA 的 split 是否真的更快”。**
SDPA 若被证伪，C3 在剩余组上关闭（49–63 < 114.7）；SDPA 若成立，
它是 89.5 lane ms 的主项，其余三项只是补充。`gated_delta`（98.2 lane ms）
没有地板，是唯一可能改变这个结论的未知项——见 §6 Q5。

---

## 6. 预登记探针设计（device_runs: 0；判据在运行前落盘）

### 6.1 范围

- 模型/行：`MiniCPM-OCR-Jev-56960237`，row 655（T=2786），K=2，lens [1393, 1393]。
- 路径：**stock 文本路径**（`JEV_ANE_WAVEFRONT=0`、`JEV_FP16_COMPUTE=1`）；
  不建/不加载任何 ANE program，不付 44.9 s 程序加载，不引入 ANE 侧内存。
- 环境：`jev-m4-env`（MLX 0.32.4、mlx-vlm 0.7.11、coremltools 9.0）。
- 锁：一个 `orchestrate.lock_run`（双 Metal 锁）；不终止任何 lane。
- 账本：每个窗口前后记 swapouts/swap/thermal/load；任一 swapout 增长或 thermal>0 → 该窗口 VOID。
- 预算：模型 load ~7 s + warm ~4 s + 计时；**设备 ≤5 min**，磁盘不新增（无包），内存不高于
  第 89/91 轮同路径。
- 不改源码、不写 gate、不产生 candidate。

### 6.2 Arms

**Q0 —— 版本/主机对照（先跑，后跑各一次）**
`mx.fast.scaled_dot_product_attention` 于 atlas 形状：
q `[1,16,1408,128]`，k/v `[1,2,1408,128]`，causal，fp16。
目的：确认 0.32.4 上仍是 ~2.7 ms。**这是后续所有比较的分母。**

**Q1 —— Jev 几何（真实输入）**
从真实 forward 的 **layer-3 `self_attn` 的 SDPA 入口**捕获 `queries/keys/values`
（即 `_prepare_projected_qkv` 返回后、`scaled_dot_product_attention` 之前；
cache 已 `update_and_fetch`，形状 `[1,8,1393,256] / [1,2,1393,256]`）。
在**不改变模型**的前提下，用同一对张量重复调用 `mx.fast.scaled_dot_product_attention`
（`mask="causal"`），5 warm + 21 次取中位；前后各测一次取较慢值。
对照：同形状 zeros 输入（检查数据相关性）+ A2 的 13.38 ms。

**Q2 —— 同 geometry 的 split/blocked 参考（决定性 arm）**
按 8×256 的数学手工实现一次（不追求成为候选，只求给出“同 geometry 的地板”）：

```
for half in (0, 128):
    s_h = (q[..., half:half+128] @ k[..., half:half+128].T) * scale   # [B,8,1393,1393]
s = s_h0 + s_h1
s = s + causal_bias            # -inf above diagonal
p = mx.softmax(s.astype(mx.float32), axis=-1).astype(mx.float16)
out = cat([p @ v[..., 0:128], p @ v[..., 128:256]], axis=-1)
```

- 计时只包 s/softmax/PV（q/k/v 已在手），不包捕获；
- 同时报**完整物化**（s 为 `[1,8,1393,1393]` fp16 ≈ 31 MB）与**分块**（s 按 128 行分块）两个变体；
- 对拍融合 8×256 的输出：报 `max|Δ|`、`rel-RMSE`、argmax 是否改变（**不是 gate**，
  只用于判断“split 是否把语义改出量级”）；
- 再测一个“两个 128 维融合 SDPA”的**下界**（两次调用各自 softmax，数学上不等价，
  仅给出 split-score 内核的成本下界，必须标注“非等价、不是候选”）。

**Q3 —— in-lane SDPA**
在真实 stock forward 里把 `lang.scaled_dot_product_attention` 包一层计时（只计时，
不改值），逐 unit 记 SDPA 墙钟；与 Q1、A2 13.38 对照。目的：区分“A2 的 forced-eval 数”
与“真正在 lane 里的数”。

**Q4 —— 两个 GEMM**
`out_proj`（`[1393,2048]×[2048,2048]`）与 `o_proj`（同形状）的纯 fp16 GEMM，
真实捕获输入 + 模型权重，5 warm + 21 次中位；与 A2 的 4.52 / 5.84 对照。
判据沿用第 91 轮 Q1：纯 GEMM ≥0.90× in-lane → 关闭；≤0.80× → 成立；中间只报数。

**Q5 —— GDN 逐算子隔离（只报数，无地板不判候选）**
真实 chunk 输入上分别计时 `conv1d`+silu、`normalize_qk`、`gated_delta`、`gdn_norm_z`；
与 A2 的 2.40 / 2.32 / 3.91 / 0.85 对照。`gated_delta` 没有已测地板，本轮设计只要求
“测出它在 lane 里的真实价格”，不预设判据；若 Q1–Q4 已过线，Q5 可以顺延。

### 6.3 判据（预登记，运行前不改）

- **R0（版本对照）**：
  - Q0 中位 ∈ [1.8, 4.0] ms → atlas 锚在本版本可用，继续；
  - Q0 > 4.0 ms → **版本/dispatch 变了**，atlas 锚不可用；报“无法用 atlas 锚判定 geometry”，
    不拿 2.686 当分母，只用 Q2 的同 geometry 参考。
- **R1（in-lane 确认）**：
  - Q3 的 in-lane SDPA ≥ 0.8 × 13.38 = 10.70 ms/unit → A2 数在 lane 里成立；
  - < 10.70 → A2 是串行化上界，**决策用 Q3**，13.38 只作历史。
- **R2（SDPA 候选）**：设 `s = Q3`（in-lane）、`m = Q2` 的同 geometry 最优（分块或物化）。
  - `(s − m) × 12 × 0.69732 ≥ 60 lane ms` 且 `m ≤ 0.80 × s` → **SDPA 记为候选**，
    下一轮做正式实现 + gate（split-head 融合或 256-dim blocked）；
  - `(s − m) × 12 × 0.69732 < 30 lane ms` → **SDPA 关闭**；
  - 30–60 → 边际，只报数，不候选。
- **R3（C3 总判定）**：
  - 可回收合计 = R2 的 SDPA + Q4 的 out_proj/o_proj（按 0.90/0.80 判据）+ Q5 的 qknorm；
  - 合计 **≥114.7 lane ms** → C3 继续，下一轮做最大项；
  - **<114.7** → **C3 关闭**，记录原因（SDPA 被同 geometry 参考证伪，其余项不够）。
- **R4（语义）**：Q2 的 `max|Δ|` / rel-RMSE 若大于第 89 轮 gate 标尺 0.0249 的量级，
  任何 split 实现在进入 gate 前先做局部误差说明；本轮不判 gate。

### 6.4 方法与混淆

- 计时：`mx.eval` + `mx.synchronize` 包住每次调用；5 warm + 21 次中位；Q0/Q1 在 forward
  前后各一次取较慢值（抵 clock 漂移）。
- 真实输入：Q1/Q2/Q4/Q5 全部用真实 forward 捕获的张量，不用随机数定价；
  Q1 另加 zeros 对照。
- 混淆（先写）：
  1. **MLX 版本**（0.31.2 atlas vs 0.32.4 本轮）：Q0 专门排它；
  2. **A2 是 forced-eval**：Q3 专门排它；
  3. **Q2 的 split 会改归约顺序**：不是 bit-exact，必须报 `max|Δ|`，不能因快而候选；
  4. **只测 row 655 / 一层 FA 权重**：不外推其他 T/层；
  5. **lane 缩放 k=0.6973** 来自另一次 run；所有 raw ms 与 lane ms 分开报，不混。
- 不做：不建 ANE 包、不跑 gate/bench、不声称速度验收、不改源码。

### 6.5 预期（写下来，便于事后对账）

- Q0 ≈ 2.7 ms；Q1 若 ≈13 ms → geometry 可疑；Q1 若 ≈3–5 ms → A2 被高估，SDPA 直接关闭。
- Q2 若 ≈4–6 ms → SDPA 可回收 `(13.38−m)×12×0.6973` ≈ **62–78 lane ms（过 60 线）**；
  若 ≈8–10 ms → ≈ **28–45 lane ms（关闭）**。
- 最可能的结果：**Q2 落在 6–9 ms 的边际带**，即“split 有空间但不到 60 lane ms”，
  这时 C3 的结论会是“关闭”，除非 `gated_delta` 另有大头（Q5）。

---

## 7. 合并/待决清单（issue 要求的“整理合并清单”）

| 项 | 现场 | 需要谁 |
|---|---|---|
| **PR #170** | OPEN，`MERGEABLE`，head `f9850fa1`；第 88 轮 4 处 hashing 违规已在该 head 修掉；body 已声明“数值容差 PASS ≠ 语义质量通过” | **owner 合并**（本仓库 merge CLI 不覆盖，round 91 已确认） |
| issue #439（第 88 轮） | OPEN；其交付物就是 #170 | owner 合并 #170 后可关 |
| issue #440（第 86 轮） | OPEN；三个 A/B 仍 VOID：68.5% 8 例（16 GiB 物理内存 + `inventory-128-en`）、W1（DATA_ROOT/DEADLINE）、7168（同一 A/B 的 B 臂） | 32 GiB 级主机，或 owner 修订注册矩阵/期限 |
| issue #445（第 91 轮） | OPEN；PR #446 已合并；投影 GEMM 路线关闭 | 无 worker 待办；本轮把剩余组账本修正了 |
| issue #447（本轮） | 本文件 | owner：决定是否开 SDPA 探针（§6） |
| 其它 open PR | **无**（`gh pr list --state open` 只有 #170） | — |

**没有“待合并的算法改动”**：本轮不产生 candidate；第 91 轮也没有。
唯一待人动作是 #170 的 merge 与 §6 探针的“开不开”决定。

---

## 8. 未测与边界

- **没有运行任何设备探针**：§6 的所有数都来自已归档的测量；Q0–Q5 是设计，不是结果。
- **A2 不在 main 上**：#230 是 closed（非 merged），逐算子表现在只存在于
  commit `88785f0f` 的分支与 issue #229 的评论里。本文件把它的数值抄录并标注了来源；
  这本身是“第 91 轮的下一次推荐依赖了一份不在 main 的证据”的一个可修问题。
  （是否把 A2 表正式搬进 main 由 owner 定；本轮不擅自扩 main 的归档。）
- **atlas 的版本**：0.31.2；与 0.32.4 的差异未测，Q0 就是为它设计的。
- **`gated_delta` 没有地板**：98.2 lane ms 是最大的未知项；本轮不算进 138.6/148.3 的合计。
- **只核对了 row 655**：其他三行（T=2733/2676/2288）的逐算子表没有。
- **45–49% 的剩余组不是“一个 lever”**：它是 SDPA + 4 个小项 + 一个未知项；
  任何“C3 还有 46% 可压”的说法都必须先有逐项地板。
- 不声称 gate、不声称 candidate、不声称 C3 成立或关闭。

---

## 9. 复现命令（零设备）

```bash
# 1) 第 89 轮 §7 的 GDN/FA 行 → inventory receipt 的求和
python3 /tmp/r229/analyze.py /tmp/r229/out-1/report.json   # host-local；若 /tmp 已清，见下条
# 归档里能复现的部分：FA mixer_rest = 192.97 raw → ×0.69732 = 134.6 lane ms
#                    GDN mixer_rest = 616.70 raw → ×0.69732 = 430.0 lane ms

# 2) A2 逐算子表（#230 的 closed 分支，不在 main）
git show 88785f0f:runs/jev-m4-pipeline-scan/RESULT.md | \
  sed -n '/### Mixer stage attribution/,/### Candidate sublayer ANE prices/p'

# 3) atlas 的 SDPA/norm/rope/conv 价（tracked on main）
python3 - <<'PY'
import json, glob
for f in ("sdpa__sdpa__m5__T1408__gpu__fp16.json",
          "norm__rmsnorm__m5__T1408__gpu__fp16.json",
          "rope__rope__m5__T1408__gpu__fp16.json",
          "conv__conv1d_depthwise_causal__q35__T1408__gpu__fp16.json"):
    d = json.load(open("experiments/op-atlas-20261107/cells/" + f))
    print(f, d["timing_ms"]["median"], d["shape"])
PY

# 4) bd256 内核是否存在（不是猜）
strings /Users/haiyan-mini/Agent4Kernel/jev-m4-env/lib/python3.12/site-packages/mlx/lib/mlx.metallib \
  | grep -o 'steel_attention_[a-z0-9]*_bq[0-9]*_bk[0-9]*_bd256_bv256[a-z0-9_]*' | sort -u
ls /Users/haiyan-mini/Agent4Kernel/jev-m4-env/lib/python3.12/site-packages/mlx/include/mlx/backend/metal/kernels/sdpa_blocked.h
```

---

## 附：探针骨架（未运行；设备轮次直接用）

```python
# stock path, no ANE; run under orchestrate.lock_run (both Metal locks)
import time, statistics, mlx.core as mx
from mlx_vlm.models.qwen3_5 import language as lang

def timeit(fn, warm=5, iters=21):
    for _ in range(warm):
        mx.eval(fn())
    mx.synchronize()
    ts = []
    for _ in range(iters):
        t = time.perf_counter()
        y = fn()
        mx.eval(y)
        mx.synchronize()
        ts.append(1e3 * (time.perf_counter() - t))
    return statistics.median(ts), y

def causal_mask(S, dtype=mx.float16):
    return mx.where(mx.arange(S)[None, :] <= mx.arange(S)[:, None], 0.0, -float("inf")).astype(dtype)

def manual_split_attention(q, k, v, scale, block=None):
    # q [1,8,S,256], k/v [1,2,S,256]; q heads repeat 4x for kv heads
    k = mx.repeat(k, q.shape[1] // k.shape[1], axis=1)
    v = mx.repeat(v, q.shape[1] // v.shape[1], axis=1)
    S = q.shape[2]
    if block is None:                      # full materialization
        s = (q[..., :128] @ k[..., :128].swapaxes(-1, -2)) * scale
        s = s + (q[..., 128:] @ k[..., 128:].swapaxes(-1, -2)) * scale
        s = s + causal_mask(S)
        p = mx.softmax(s.astype(mx.float32), axis=-1).astype(q.dtype)
        return mx.concatenate([p @ v[..., :128], p @ v[..., 128:]], axis=-1)
    outs = []                              # row-blocked: never materialize S x S
    bias = causal_mask(S)[None, None]      # hoisted: one [1,1,S,S] bias, sliced per block
    for i in range(0, S, block):
        qb = q[:, :, i:i + block]
        s = (qb[..., :128] @ k[..., :128].swapaxes(-1, -2)) * scale
        s = s + (qb[..., 128:] @ k[..., 128:].swapaxes(-1, -2)) * scale
        s = s + bias[..., i:i + block, :]
        p = mx.softmax(s.astype(mx.float32), axis=-1).astype(q.dtype)
        outs.append(mx.concatenate([p @ v[..., :128], p @ v[..., 128:]], axis=-1))
    return mx.concatenate(outs, axis=2)

# capture hook (timing only, no value change)
orig = lang.scaled_dot_product_attention
def timed(q, k, v, cache, scale, mask, sinks=None):
    t = time.perf_counter()
    out = orig(q, k, v, cache=cache, scale=scale, mask=mask, sinks=sinks)
    mx.eval(out)  # force the kernel; value is unchanged
    REC.append(1e3 * (time.perf_counter() - t))
    CAPTURE.setdefault("qkv", []).append((q, k, v, scale))
    return out
lang.scaled_dot_product_attention = timed
```

> 说明：`block` 版本把 causal bias 按行块切片，不会物化完整的 S×S；
> 两个变体都要测，因为物化版与分块版的成本可能差一倍。`timed` 只做计时，
> 不改任何值；正式探针还要把 `q,k,v` 的 `id`/形状/首个元素记进 receipt。
