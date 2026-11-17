# 第 105-B 轮 #492 — 未融合多 kernel 序列普查：预登记

**本文件在任何测量之前写定并提交。** 判据、流量口径、同尺寸基的选择、`mx.compile`
融合的判定方式、结论句式全部在这里固定；测量之后只允许**补**观测，不允许改规则。
若某条规则在执行中被证明不可用，必须在 RESULT 里写明「规则 X 在测量后被改动，原因 Y」，
而不是悄悄改。

提交锚点：本文件所在的 commit。RESULT.md 会引用它。**本 commit 的 `device_runs` = 0。**

---

## 0. 本机与软件（测量前采集）

| 项 | 值 | 来源 |
|---|---|---|
| 机器 | Apple M4，16 GiB 统一内存（Mac16,10） | `sysctl hw.model hw.memsize` |
| OS | macOS 27.0.1 (26A434) | `sw_vers` |
| MLX | **0.32.3**，`/Users/haiyan-mini/Agent4Kernel/clef-m4-env/bin/python` | `import mlx.core` |
| Python | 3.12 | 同上 |
| 仓内基线 | `29ec6d66`（#490 合入后的 main 形状） | `git log -1` |
| qwen-image21 pin | mflux `f0bf9cf0506a2ae15115af1c72e3dc0093e41597` | `fc25/README.md:20-21` |
| 空闲磁盘 | 17 GiB | `df -h /` |
| 起始 swap | used 5.06 GiB / 6.0 GiB | `sysctl vm.swapusage` |

**版本边界**：`minicpm5-2b` 的 target 自钉 **MLX 0.31.2**（#488 PLAN §0），本轮无法在
同一台机器同一进程里同时装两个 MLX；本轮所有数字是 **0.32.3**。minicpm5 的行只回答
「这些序列在 0.32.3 上是什么状态」，不是对 0.31.2 lane 的利用率背书。这条写进 RESULT §限制。

**mflux 源码**：本机没有可用的 mflux 安装。源层引自
`mflux-community/mflux@f0bf9cf` 的 `src/mflux/models/qwen21/...`（`gh api` 读的原文件，
行号固定）以及仓内 `fc25/candidate/engine.py`。**不加载 mflux 模型、不加载任何权重。**

---

## 1. 问题与候选

#488 逐个 op 测完，唯一同尺寸基仍 <100% 的是 `elem.silu`（47.9%）。本轮问的是：
**把相邻 op 串起来看，是否还有第二种「每 op 各读各写」的序列缺口？**

候选按 issue 正文的六个，挑 **6 条**（allow 4–6；这里全做，因为源码核对已经把
「是否构成序列」缩小到可测的集合）。每条都给出源层、生产路径、shape、理想/实际流量。

| id | 序列 | 来源层（生产图） | 生产执行方式 |
|---|---|---|---|
| A | `gate/up GEMM → silu × proj → down GEMM` | qwen-image21：mflux `qwen21_feed_forward.py:20-23`；fc25 同名路径 `fc25/candidate/engine.py:151-157`；我们自己的 C011 引擎已把 gate/proj/silu 融进 MPP epilogue（`enginetailor/models/qwen_image21/engine.py:456-520`） | mflux 的 image step 由 `mx.compile(self._image_forward)` 包住（`qwen21_transformer.py:111-113`）；fc25 每 block `mx.compile(forward)`（`engine.py:133-161`）。**所以先测 eager，再测 compiled**，以 compiled 为生产口径。 |
| B | `residual add → norm（+ modulate）` | qwen-image21：mflux block `qwen21_transformer_block.py:43-47`（add 后 `img_norm2`，`LayerNorm(affine=False)`）；compiled 同上。minicpm5：`candidate.py:115-175` 的 packed residual+norm 自定义 kernel，decode 路径在 `:468,490-548,559` 使用；prefill 用上游分离 op。 | qwen-image21 测 eager 与 `mx.compile`；minicpm5 测 eager 与**生产 packed kernel**（T=1,D=2048）。 |
| C | `rope 的 cos/sin 计算 → 应用` | qwen-image21：`qwen21_rope.py:17-33` 在 `__init__` 预生成 `_cos_tables/_sin_tables`，`_geometry` 按 `(text_len,h,w)` 缓存（`qwen21_transformer.py:336-367`）；q/k 的 norm+rope 已由 `fused_qk_norm_rope` 融合（`qwen21_attention.py:117-154`）。minicpm5：`table()` 一次预计算，`block_call:409` 只取当前行。 | **零设备核对 + 一次设备确认**：测一次 geometry 生成 vs 每层 rope apply，回答「cos/sin 是否每层重算」。 |
| D | `softmax 的 max → sub → exp → sum → div` | qwen-image21：生产 attention 直接调 `scaled_dot_product_attention`（`qwen21_attention.py:49-63`），softmax 在 SDPA 内，不物化。MLX `mx.softmax` 是单 primitive。 | 测 fused `mx.softmax` vs 手写五步 chain；并注明生产根本没有这一步。 |
| E | `qkv 投影 → reshape/transpose → SDPA → transpose/reshape → out` | qwen-image21：`qwen21_attention.py:117-158`（`_project`/`_unproject`）；生产 qkv 可 pack 成一个 GEMM（`:196-199`）。minicpm5：`candidate.py:371-380,531-545`。 | 测 production expression（transpose 是 view）与显式 `mx.contiguous` 的差；eager 与 compiled 各一。 |
| F | `cross_entropy 的 log-softmax → gather` | MLX `nn/losses.py:107-113`：GPU + 整数 target + axis=-1 + 无 smoothing 时走 `mx.fast.cross_entropy` 单 kernel。生产生成图里没有 CE（gate/bench 才有）。 | 测 fused fast path vs `mx.log_softmax + take`；结论只作确认，不当生产缺口。 |

**不算候选**：`embed.gather` / `sdpa.decode.d256` 已由 #488 证明是搬运尺寸限制，
同尺寸基 143.4% / 118.1%；`elem.silu` 本身由 #488 测过，本轮只在 A 的 compiled 口径里
回答「生产 compiled 路径是否已经把它融掉」。

---

## 2. 方法（照抄 #488 的诊断 1/2，只加一个必要的 roofline 护栏）

### 2.1 分母：本机实测，不用 datasheet

- **`C_compute`**：MLX BF16 matmul `(M,K,N)` = 4096³、2304×4096×4096、1024×4096×4096
  各 9 reps，8192³ 5 reps；取**最高** TFLOP/s。理由同 #488：只测立方体会把分母压低下，
  而仓内已合并的 2304×4096×4096 实测 3.6099 就是同一台机器。
- **`C_bw_rw`**：`mx.negative`（1R+1W）在 **4/16/64/256/512/1024 MB** 每缓冲上各 9 reps。
  这是所有 R+W 带宽 op 的分母。
- **`C_bw_read`**：`mx.sum`（纯读）1 GiB，9 reps，**只作诊断**，不作主分母。
- **提交地板 `t_floor`**：1/16/256/4096 元素各 99 reps；先证明形状无关（跨度 <25%）
  才允许在诊断列里相减。
- `AI* = C_compute / C_bw_rw`。

**测量条件**：fresh process；两把 Metal 锁独占（`orchestrate.lock_run`，排序阻塞）；
每个 cell 先 `mx.eval` 预热一次，**预热不计入样本**；计时沿用 #488 的 `time_fn`：
每个样本 = 一次调用 + 一次 `mx.eval`，含一次提交和一次完成同步；取**中位数**，
同时报 min/max/相对离散度；默认 31 reps（天花板 9/5，地板 99）。
不锁线程、不改 QoS、不改 wired limit、零模型加载、零落盘张量。

### 2.2 同尺寸基（#488 诊断 2）

对字节数 `W`：

```
B_base(W) = max{ gbs(r) : r.mb <= W / 2^20 }        （取不超过 W 的最大扫描档）
```

若 `W < 4 MB` 用 4 MB 档；若 `W > 1 GiB` 用 1 GiB 档并在 RESULT 标注外推。
若 512 MB→1 GiB 两档仍差 >3%，`stream_rw_plateaued=False`，**所有带宽利用率是上界**，
不得把分母外推成没测过的数。

### 2.3 理想流量 vs 实际流量

对每条序列，**bytes 都按「每个输入读一次、每个输出写一次」**计：

- **实际流量 `W_actual`** = 生产图中每个 op 各自读写的字节数之和
  （每个 op 各读各写；中间张量按真实 dtype 和 shape 计）。
- **理想流量 `W_ideal`** = 把整串融成一个执行域后，只保留**序列边界**的读写：
  外部输入各读一次、外部输出各写一次，权重各读一次；中间张量不落 global memory。
- **流量差额 `ΔW = W_actual − W_ideal`**。
- `t_actual_mem = W_actual / B_base(W_actual)`，`t_ideal_mem = W_ideal / B_base(W_ideal)`，
  `Δt_mem = t_actual_mem − t_ideal_mem`（按同尺寸基折算的差额时间）。

**实际时间 `t_meas`** 一律取生产口径（compiled，若生产用了 `mx.compile`；否则 eager）；
同时测 eager 作为对照。`t_meas` 是实测中位数，不是 `t_actual_mem` 的估计。

### 2.4 必要的 roofline 护栏（为什么不能只看 `ΔW`）

issue 的方法隐含假设序列是**带宽受限**的。MLP 与 attention 含大 GEMM/SDPA，
它们的理想时间由计算地板决定，`ΔW` 折算出来的毫秒数**不可能**直接兑现。
所以沿用 #488 已经在用的 roofline 规则，不改判据：

```
AI = FLOPs / W_actual
若 AI >= AI*  →  compute-bound：t_floor_compute = FLOPs / C_compute
                报告 Δt_mem 以及 Δt_mem / t_meas；不把 Δt_mem 当成可回收时间
若 AI <  AI*  →  bandwidth-bound：按 §2.3 的同尺寸基口径判定（§3 的 u_seq）
```

`Δt_mem / t_meas < 5%` 的 compute-bound 序列，按「即使全额回收也不到序列时间的 5%」
判为**不值得做**。这个 5% 是普查的**报告阈值**，不是验收规则；Top-1 的原始数字
无论是否过线都会给出。

### 2.5 同尺寸基利用率与「缺口」判定

对**带宽受限**序列：

```
u_seq = (W_ideal / t_meas) / B_base(W_ideal)
space_ms = t_meas - W_ideal / B_base(W_ideal)
```

- `u_seq >= 100%` → 序列在理想流量下已经打平/超过同尺寸流式基 → **不是缺口**。
- `u_seq < 100%` → 有流量差额；只有同时满足以下三条才判**值得做**：
  1. 生产路径确实**未融合**（源码 + compiled/eager 实测）；
  2. `space_ms >= 5% × t_meas`（且至少大于该行 `max-min` 的半宽，防噪声）；
  3. `space_frac_step = space_ms × units_per_step / step_ms >= 1%`
     （用 §2.6 的外部分母折算，标明是折算；1% 是普查的报告阈值）。
- 否则记「有差额但不值得做」，并给出原始 space 与 `space_frac_step`。

**小 shape 纪律**：prefill 只报 `T >= 448` 的 cell；`T = 1` 的 decode 不以带宽利用率
判缺口（#488 已证那是提交/搬运尺寸伪影），改为报「消除一次 kernel launch 的毫秒数」，
并明确它是否已在生产路径里被消除。**不许把小 shape 的低利用率当缺口。**

### 2.6 外部 e2e 分母（只在折算份额时引用，标明不是本轮测量）

| 序列所在步进 | 分母 | 来源 |
|---|---|---|
| qwen-image21 1024×576 **完整一步**（32 blocks） | 446.672 s / 40 steps = **11170 ms/step**；每 block **349 ms** | `fc25/README.md:137-140`、`fc25/protocol.json:6`（40 steps） |
| qwen-image21 512×512 **完整一步**（32 blocks） | 208.325 s / 40 steps = **5208 ms/step**；每 block **162.8 ms** | 同上 |
| minicpm5 decode 每 token | **33.0 ms/token**（历史中位，非本轮测量） | `EXPERIENCE.md:4`（2026-11-10 行，DSpark 七提案记录） |

`space_frac_step = space_ms × units_per_step / step_ms` 里的 `step_ms` 是**完整一步**
（qwen：11170 ms，units=32；minicpm：33.0 ms/token，units=42 layers）。这些只用于
「space 占生产步进的比例」的折算；RESULT 必须把「折算」和「实测」分开写。

### 2.7 `mx.compile` 是否融合：用时间判，不用断言

对每个相邻序列，分别测：

1. **eager**：逐个 op 调用，`mx.eval`；
2. **compiled**：`mx.compile` 同一个数学表达式（与生产一致的 shape），预热后计时；
3. **逐 op 求和**：eager 每个 op 的中位时间之和（含各自的提交地板）。

判定：若 `t_compiled <= 0.95 × t_eager_sum` 且降幅超过 `2 × (spread_compiled + spread_eager)`
（或超过 5%），记为「compiled 已融合掉至少一次内存往返」；否则「compiled 未融合」。
这是**时间证据**，不是 kernel 计数；MLX 不暴露 kernel 数，RESULT 必须这样写。
生产若用 `mx.compile`，**compiled 是生产口径**。

---

## 3. 每个候选的 shape、cell 与字节公式

dtype 一律 BF16（除 D 的 softmax 用 FP32、C 的 cos/sin 用 FP32）。`e = 2` bytes（BF16）。
`M = 2304`（qwen-image21 1024×576 的 image token 数；**生产 shape**），
`K = D = 4096`，`I = 12288`，`H = 32`，`Dh = 128`，`Tkv = 2359`（55 text + 2304 image）。
另有 512×512 的 `M = 1024` 作为第二档（`Tkv = 1079`），只用于确认序列空间随 token 数变化，
不作主结论。

### A. MLP（qwen-image21，`M=2304`）

cells：
- `A.gate_gemm` = `x @ Wg.T`，`(M,K,I)`
- `A.up_gemm` = `x @ Wu.T`
- `A.silu_mul_eager` = `nn.silu(g) * u`
- `A.silu_mul_compiled` = `mx.compile(lambda g,u: nn.silu(g)*u)`
- `A.down_gemm` = `h @ Wd.T`，`(M,I,K)`
- `A.chain_eager`：gate/up → silu_mul → down，逐个调用
- `A.chain_compiled`：同一表达式一次 `mx.compile`（生产口径）

bytes / FLOPs：
```
W_actual = (3·M·K + 3·I·K + 6·M·I)·e
W_ideal  = (2·M·K + 3·I·K)·e
FLOPs    = 6·M·K·I
```
（中间张量：gate 写 M·I、up 写 M·I、silu 读 2·M·I、h 写 M·I、down 读 M·I = 6·M·I；
x 被 gate/up 各读一次，实际 2·M·K，理想 1 次。）

### B. residual add → norm（qwen-image21 `T=2304,D=4096`；minicpm5 `T=1,D=2048`）

qwen-image21 用 `LayerNorm(affine=False)`；minicpm5 用 RMSNorm。
cells：
- `B.add` = `x + delta`
- `B.norm` = `mx.fast.layer_norm(x, None, None, 1e-6)` / `mx.fast.rms_norm(x,w,eps)`
- `B.chain_eager` = add 再 norm
- `B.chain_compiled` = `mx.compile(lambda x,d,w: norm(x+d, w, eps))`
- `B.mc_packed` = 生产 `_make_packed_residual_norm(mx, eps)`（T=1,D=2048；它同时写
  residual 和 normed×weight，正是生产形状）
- `B.mc_eager` = minicpm 的 eager `x+delta` 再 `mx.fast.rms_norm`

bytes：
```
W_actual = (5·T·D + D)·e
W_ideal  = (4·T·D + D)·e      # 必须同时写 residual 和 normed；生产 packed kernel 正是 4 趟
W_ideal_lower_bound = (3·T·D + D)·e   # 只有 normed 被消费时；只作下界，不作主判据
FLOPs ≈ 2·T·D（可忽略，仍按 roofline 规则判为带宽侧）
```

### C. rope geometry → apply（qwen-image21 `T=2304,H=32,Dh=128`）

cells：
- `C.geometry`：mflux `Qwen21Rope.__call__(text_len=55, h=64, w=36)` 的等价 gather/concat
  （表 `[9216,8]/[9216,28]/[9216,28]` f32，生成 `[2359,64]` 的 cos/sin；只生成一次）
- `C.apply_q` / `C.apply_k`：`mx.fast.rope(q, Dh, traditional=False, base=10000, scale=1, offset=0)`
- `C.apply_qk`：q、k 各一次
- `C.if_per_layer`：`32 × geometry`（反事实，用来说明「每层重算」的代价；生产不这样做）

bytes：
```
W_geometry = (T·64 读 + 2·T·64 写)·4          # T=2359 的 cos/sin 长度
W_apply_qk = 4·H·T·Dh·e                       # q、k 各 1R+1W
```
生产：geometry 每 prompt 一次且跨 40 steps 缓存；apply 每层每 step 一次。
判据：apply 是单 kernel；#488 的 `rope.d128` 同尺寸基 103.7%（不是缺口）。
「cos/sin 每层重算」若为真，代价是 `32×W_geometry`；源码与实测一起回答。

### D. softmax 分解（qwen-image21，`B=1,H=32,Tq=2304,Tkv=2359`，FP32）

cells：
- `D.fused` = `mx.softmax(x, axis=-1)`
- `D.manual` = `m=max; y=x-m; e=exp(y); s=sum(e); p=e/s`（每个 op 单独 eval，模拟未融合）
- `D.sdpa` = `mx.fast.scaled_dot_product_attention`（生产路径；softmax 在里面）

bytes：
```
size = B·H·Tq·Tkv
W_ideal  = 2·size·4          # 1R+1W
W_actual = 7·size·4          # max/sub/exp/sum/div 各自读写：4R+3W
FLOPs = 0
```
生产不物化 softmax；D 只回答「它是不是已经融合」。

### E. qkv → layout → SDPA（qwen-image21，`M=2304,H=32,Dh=128,Tkv=2359`）

生产 qkv 用 packed 权重（`_qkv_weight`）时是一次 GEMM；fc25 dense 1024×576 用三次
MPP projection。**本轮主口径取 packed 一次 GEMM**（mflux 默认 `use_packed_projections=True`），
并在限制里注明 fc25 的三投影变体不同。
cells：
- `E.qkv_gemm`：`x @ Wqkv.T`（`M×(3D)`）
- `E.layout_in`：`reshape → transpose`（view；测它是否真的零成本）
- `E.sdpa`：`mx.fast.scaled_dot_product_attention(q,k,v, scale=Dh**-0.5)`
- `E.layout_out`：`transpose → reshape`
- `E.layout_out_contiguous`：显式 `mx.contiguous` 对照（#488 的 `transpose.bhtd` 口径）
- `E.out_gemm`：`y @ Wo.T`
- `E.chain_eager`、`E.chain_compiled`

bytes：
```
W_qkv   = (M·D + 3·D·D + 3·M·D)·e
W_sdpa  = (M·D + 2·Tkv·Dh + M·D)·e     # k/v 各 Tkv·Dh（H=32 时 k/v 也是 H 头；按生产 qwen21 是 32 头）
W_out   = (M·D + D·D + M·D)·e
W_actual = W_qkv + W_sdpa + W_out + (2·M·D·e 若 layout_out 物化)
W_ideal  = W_qkv + W_sdpa + W_out
FLOPs    = 2·M·D·(3D) + 4·B·H·M·Tkv·Dh + 2·M·D·D
```
（`layout_in` 的 transpose 若是 view，字节为 0；`layout_out` 的 reshape 是否物化由实测时间判。
**注意** qwen-image21 是 32 个 q 头、32 个 kv 头（`num_attention_heads=32`），不是 GQA；
`W_sdpa` 里 k/v 按 32 头计。）

### F. cross-entropy（minicpm5 vocab，`L=1024,V=130560`，FP32）

cells：
- `F.fused` = `nn.losses.cross_entropy(logits, targets)`（GPU fast path）
- `F.manual` = `mx.log_softmax(logits, axis=-1)` 再 `mx.take_along_axis(...)`
- `F.logsoftmax_only`（分解用）

bytes：
```
W_ideal  = (L·V + L)·4
W_manual = 2·L·V·4 + L·4      # log_softmax 1R+1W + gather 读选中行（结构口径）
W_actual = W_manual
FLOPs = 0
```
生产生成图没有 CE；只作确认，不作为生产缺口。

---

## 4. 结论规则（先写死）

对每条序列，按 §2.5 得到 `u_seq` / `space_ms` / 是否值得做。最终结论二选一：

- 若**值得做**的序列数 `N >= 1`：
  > **找到 N 个额外缺口，Top-1 = <序列>（space = X ms，占该序列 Y%，按外部分母折算占生产步进 Z%）**
- 若 `N = 0`：
  > **SiLU 是孤例**（本轮没有找到在同尺寸基下仍 <100% 且值得实现的其他序列）

**不强制二选一**：如果所有序列都因为 compute-bound / 已融合 / 小 shape 被排除，
结论句仍然是第二种，但 RESULT 必须把每个候选的 `u_seq`、`ΔW`、`space_ms`、
「为何不值得」逐条写出来，不能只写一句「silu 是孤例」。

---

## 5. 设备纪律与预算

- **设备上界 20 分钟**（`--budget-s 1200`）；超预算立即停止并写 `stopped_early_at`。
- **两把 Metal 锁**：`/tmp/enginetailor-metal.lock` + `~/.cache/enginetailor/metal-measure.lock`，
  经 `python -m orchestrate.lock_run` 排序阻塞持有。不得绕过。
- 每个 section 前后各取一次 `vm_stat` swapouts；**Δ > 2000 页判该段 VOID**，
  并在 RESULT 里列出。thermal 也逐段记。
- 零落盘张量：随机张量直接在目标 dtype 生成；最大单块 130560×2048 bf16 ≈ 535 MB。
- **普查，不实现**：不写融合 kernel、不改 MLX、不改 oracle/gate、不改任何 target 源码。
  新增跟踪文件只有 `experiments/fusion-sequence-scan-20261117/{PLAN.md,probe_sequences.py,make_report.py}`
  与 `runs/fusion-sequence-scan-20261117/{RESULT.md,META.md}`；`census.json` 不跟踪。
- 单次正式 run；若因脚本缺陷重跑，RESULT 记 `device_runs` 与两次的 wall 时间。

---

## 6. 产出与复跑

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

`--device cpu` 可在不占 GPU 的情况下验证脚本（会跳过 Metal 自定义 kernel 的 cell，
并把 device 写进 JSON）。

---

## 7. 已知限制（先写，结果必须随限制读）

1. **只在 MLX 0.32.3 上测**；minicpm5 target 自钉 0.31.2，其行不是该 lane 的利用率。
2. **不加载 mflux / 权重**：qwen-image21 的序列用随机张量按源码结构复现；
   fc25 的 1024×576 自定义 MPP projection（`_wide_mpp_projection`）不复制，A/E 用
   `@` 的 BF16 GEMM 代替。序列的**中间流量**与 projection 内核选择无关，但绝对时间不同。
3. **`mx.compile` 的融合是时间推断，不是 kernel 计数**。MLX 不暴露 kernel 数；
   compiled 时间下降也可能是提交减少，不必然是 elementwise 融合。RESULT 必须分开写
   「整串 compiled」与「只编译 elementwise 子链」两个证据。
4. **同尺寸基的字节口径仍是理想流量**：真实流量 ≥ 理想流量，所以带宽利用率同时是下界；
   `C_bw_rw` 若未进平台则是上界。两个方向不抵消，RESULT 沿用 #488 的写法逐条标。
5. **单次 run**，无跨 run 复现；离散度随每个数字报。
6. **CE 不在生成图中**；F 只确认 MLX 的 fast path，不作为生产缺口。
7. **minicpm5 的 packed kernel 是 T=1、D=2048 的固定几何**；它的 4 趟流量不能外推到
   其他 shape，也不能把它的融合收益当成 qwen-image21 的收益。
8. **生产步进的分母来自仓内已合并记录**（`fc25/README.md:137-140`、`EXPERIENCE.md:4`），
   不是本轮测量；只用于折算份额，必须标注。

---

## 8. 预登记声明

- 本文件写完并提交时，**设备上的测量次数 = 0**。
- 本文件之后若修改 §2–§4 的任何规则，必须在 RESULT 里记录「改了什么、为什么、
  改之前有没有测量」，并按 #488 的纪律处理。
- 本轮的结论只对「这 6 条候选 × 这些生产 shape × MLX 0.32.3」成立。

---

## 9. 修订记录（测量后、最终 run 之前）

以下三条是**第一遍正式测量之后**发现并在最终 run 之前处理的。第一遍的 31 个 cell
原始计时保留；被丢弃的只是它的 `sequences` 汇总（脚本缺陷），最终 run 重新测量。

1. **汇总单位缺陷（脚本，不是判据）**：`W / B_base` 的单位是秒，脚本直接写进了
   `*_ms` 字段，导致 A/E 行的 `t_ideal_mem` 等大了 1000 倍、B 的 `space_ms` 被
   `max(0, …)` 截成 0。修法是乘 1000；**流量公式、分母、判据线一条未动**。
   第一遍的 cells 仍然有效（它们不含这个换算），但最终表全部来自第二遍。
2. **`mx.compile` 融合的噪声项**：预登记的 `spread_rel` 是 max-min，被一个小 cell
   的单个冷样本放大（`A.silu_mul` eager 26.0% / compiled 29.9%），使
   `2×(spread_e+spread_c)` 达到 112%，而中位降幅是 35.7%。最终判定改为**三个稳健
   估计都必须 ≥5%**：全样本中位、去掉前 5 个样本的稳态中位、min。这是**收紧**
   而不是放宽；原始的 `drop_frac` 与 `noise_2x_spread` 仍随 JSON 报出。
3. **MLX 0.32.3 没有 `mx.log_softmax`**（`hasattr(mx, "log_softmax") == False`）。
   F 的手写分解因此是 `logsumexp + subtract + gather`（logits 读两遍 + 写一遍 +
   gather 读选中行），不是 PLAN §3 F 写的 `mx.log_softmax` 两趟。F 的生产 fast path
   仍是 `mx.fast.cross_entropy` 单 kernel，结论不受影响；`F.manual` 的 bytes 按
   三趟计。

另外记录一个观察（不作为判据）：`B.mc_packed` 在 0.32.3 的 T=1 微基准里比
`add + mx.fast.rms_norm` 慢 0.041 ms；minicpm5 target 自钉 0.31.2，且其准入 bench
才是该 lane 的权威。本轮只报观测，不据此否定该 kernel。
