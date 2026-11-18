---
slug: chunk-step-ulp-20261119
title: 第 126 轮：chunk≠step 的 2 BF16 ulp —— 逐 op 归因、可修性与替代验证规则（#557）
verdict: 归因为 bf16 matmul 的 M=1 GEMV 与 M>1 GEMM 内核分裂（短上下文 100%；conv/SDPA/norm 在相同输入下逐位相同）。不是批量归约的数学定律，用现成 MLX 内核无法消除；唯一"可修"路径是两路共用按行同序的多行内核（内核工程，非开关、非 FP32 累加）。容差/gap 规则不能恢复 token 精确性。
device_runs: 6
gate: NOT_RUN（无候选、无生产代码改动）
issue: '#557'
summary: 在 MLX 0.31.2、LFM3 lane 的 bf16 引擎上，把同一输入分别喂给 chunk 形调用与 step 形调用：10 条投影 + tied lm_head 在 CPU 上 21–31% 的 bf16 输出不同（M=8 结果偏离正确舍入值 24–28%，M=1 仅 1e-4），GPU 上只有 0.02–0.11% 不同（两路都正确舍入）。rms_norm、QK-norm、conv1d vs 7-tap window、`_conv_shift_add`、短上下文 SDPA 全部逐位相同；CPU 的 full-attention SDPA 在 KV≥256 时才出现差异，GPU 的 full-attention 到 512 仍逐位相同（GPU 的 sliding band 只有近零元素 ≤3.1e-5 的微小差异）。整机复现 #548：logits max|Δ| 4.38e-1/3.91e-1（CPU/GPU），k/v 状态全局相对 6.7e-3/5.4e-3，argmax 8/8——但首处分歧是第 0 层 conv 的 in_proj 矩阵乘（x_in 与 normed 逐位相同）。因此 2 ulp 不是"一次 batch 多个 token"的必然，而是"两路调用了不同 matmul 内核"的实现后果；修它需要按行同序的多行内核，FP32 累加与容差验证都不能恢复与 step 流逐 token 相同。
---

# RESULT：chunk≠step 的 2 BF16 ulp —— 归因、可修性与替代验证规则

工单：[#557](https://github.com/qhy991/EngineTailor-internal/issues/557)（第 126 轮）。
前置事实：[#548](https://github.com/qhy991/EngineTailor-internal/issues/548) 与
`runs/lfm3-prompt-lookup/RESULT.md`（LFM3 lane，branch `agent/lfm3-prompt-lookup`）。
本轮只做诊断，不改 `enginetailor/`、oracle、gate、workload 或任何默认开关；没有候选，
因此没有 gate 重跑。探针在
[`experiments/chunk-step-ulp-20261119/`](../../experiments/chunk-step-ulp-20261119/)；
原始 receipt 是可再生成的测量输出，放在本地 run archive
`runs/chunk-step-ulp-20261119/receipts/`（不提交 Git，见 §6/META）。

## 0. 结论（对应工单四条判据）

1. **逐 op 归因**：短上下文下，2 ulp 的**唯一来源是 bf16 矩阵乘的 M=1 vs M>1 内核分裂**
   （每层 5–8 个投影，合计 7 种权重形状，再加 tied `lm_head`）。相同输入下，`rms_norm`、QK-norm、`conv1d`
   vs 7-tap window、`_conv_shift_add`、短上下文 SDPA 都逐位相同。CPU 设备上
   full-attention SDPA 在 KV 长度 ≥256 后成为第二个来源；GPU（生产设备）的
   full-attention 到 512 仍逐位相同，sliding band 只有近零元素 ≤3.1e-5 的差异。
2. **可修性**：**不是"批量归约顺序"的数学必然，但用现成 MLX 内核不可消除**。
   - 让 chunk 逐行调用 M=1 内核 → 逐位精确，但权重流要读 T 次，比逐步解码还慢 → 无意义。
   - FP32 累加 → 不改变两边不同的求和顺序，仍会翻转 bf16 位；权重字节翻倍 → 更慢。
   - **唯一同时保住精确性与收益的路径**：写一个多行 kernel，每个输出元素对每一行保持
     与 M=1 内核相同的归约顺序，并让 **step 与 chunk 共用它**；再把验证注意力改为逐行
     SDPA（对每行自己的 key 切片调用与 step 相同的形状）。这是内核工程，不是配置项。
3. **替代验证规则**（容差 ε / top-2 gap 阈值）：**不能恢复与 step greedy 流逐 token 相同**。
   ε 无法在不做 step 的情况下评估；实测 max 只是样本上界，不是保证；即使每行 argmax
   都判对，提交的仍是 chunk 状态，下一步的参考状态已偏离。逐 token 精确只有"用 step 验证"
   一条路，而那没有收益。
4. **明确结论**：
   - **现成 MLX 内核 + 现有 token 精确契约：不可做**（严格推测解码）。
   - **重写共享的按行同序多行内核：可修**，且能保留权重流摊薄；但需要独立立项与 spike，
     不在本轮授权内。
   - **换验证规则：不成立**（除非 owner 明确把"与 step 流逐 token 相同"改成更弱的契约）。

一句话：**2 ulp 不是"定律"，是"两路用了不同内核"；修它要换内核，不是换规则。**

## 1. 证据边界（先读，否则会误读 #548）

- **#548 的数字是在 MLX CPU device 上取的，不是 Metal GPU。**
  `runs/lfm3-prompt-lookup/RESULT.md` §2 明写 "Device: MLX CPU device for every number
  in this document, not the GPU"；当时两把 Metal 锁被别的 campaign 占着，CPU 是退路。
  生产引擎（`Engine()` 默认）走 GPU。本轮 **CPU 与 GPU 都测了**，两者结论不完全一样：
  - CPU：chunk 的 M>1 矩阵乘不仅顺序不同，**精度也更低**（见 §2.2）；
  - GPU：两路矩阵乘都正确舍入，只在 bf16 舍入边界上偶发翻转，但级联后仍得到同样量级的
    状态漂移。
- 源码绑定：LFM3 分支 `origin/agent/lfm3-prompt-lookup` tip `b5185ee3`；
  `runtime.py` sha256 `727d0641…64aaea`、`lookup.py` sha256 `f8fa4c55…aa85ae`；
  MLX **0.31.2**（lane venv）；M4 / 16 GiB。
- 实测配置：`bench_lookup.IDENTITY_PROMPTS[0]`（真实问题套件第 1 条），T=8；
  权重为 `weights-local/LFM3-1.7B`（3,457,635,448 B，286 tensors，sha256 与 `LANE.md`
  一致）。没有 4-bit / int8（那会把差异放大成"不同权重"，不是 ulp 问题）。
- 设备预算：6 次进程（CPU/GPU × op/layer/accuracy），GPU 三次都在两把锁内，单次约 4 s；
  总设备时间 < 1 min，远低于工单的 15 min 上限。窗口状态：load 2.56、swap used 601.69 MB /
  2048 MB、无 MLX/ef3 进程；锁由 `orchestrate/lock_run.py` 按 argument 顺序取得。

## 2. Part A — 漂移的具体来源

### 2.1 A.3：MLX 的 M=1 与 M=8 是同一个 kernel 吗？——不是

**Metal（生产）**，MLX 0.31.2 `mlx/backend/metal/matmul.cpp`：

- `Matmul::eval_gpu` 在 `std::min(M, N) == 1` 时直接 `return gemv(...)`（L1282–1283）。
  step 的每个投影都是 `[1,1,K] @ [K,N]` → **专用 GEMV kernel**。
- 否则走 `steel_matmul`。chunk 的 M=8 进入 `steel_matmul_axpby` 后按形状再分：
  `_tm*_tn <= threshold && _tk >= 8 && K >= max(M,N)` 时走 **SIMD split-K**
  （L923–925，K 被切成若干 partition，L530 决定 partition 数，fp32 partial 再合并）；
  否则走 regular steel GEMM。LFM3 的 chunk 形状里，`in_proj/w1/w3/lm_head` 走 regular，
  `q/k/v/o/w2/gate` 走 split-K（`K >= max(M,N)`）。
- 两条路径的 K 归约顺序、分块、partial-sum 树都不同；`gemv` 与 steel GEMM 不是同一份代码。

| 投影 | N | K | step（M=1） | chunk（M=8，源码判定） |
|---|---:|---:|---|---|
| conv.in_proj | 6144 | 2048 | `gemv` | steel GEMM regular |
| conv.out_proj | 2048 | 2048 | `gemv` | steel split-K |
| mlp.w1 / w3 | 7680 | 2048 | `gemv` | steel GEMM regular |
| mlp.w2 | 2048 | 7680 | `gemv` | steel split-K |
| q / o | 2048 | 2048 | `gemv` | steel split-K |
| k / v | 512 | 2048 | `gemv` | steel split-K |
| gate | 16 | 2048 | `gemv` | steel split-K |
| lm_head (tied) | 128000 | 2048 | `gemv` | steel GEMM regular |

本机 `mx.device_info()` 的 `architecture = applegpu_g16g`（gen 16）；MLX 0.31.2 的 NAX
路径要求 `gen >= 17`（`mlx/backend/metal/device.cpp` `is_nax_available()`），因此 M4 上
`use_nax = false`，上面的 split-K 是 `steel_gemm_splitk_axpby` 的非-NAX 版本。换到更高
代数 GPU 时 split-K 的具体子 kernel 可能变成 NAX 版本，但**仍然不是 `gemv`**，结论不变。

**CPU（#548 的实际测量设备）**：`mlx/backend/cpu/matmul.cpp` 对所有 M 都调
`matmul_general → matmul_dispatch<T>`；macOS 构建在 `MLX_BUILD_ACCELERATE` 下选用
`gemms/bnns.cpp`（bf16/fp16），否则才用 MLX 自己的 `gemms/simd_bf16.cpp`。安装的
wheel 链接 Accelerate。实测（§2.2）M=1 与 M=8 的结果在 21–31% 的元素上不同，说明
BNNS 对这两个形状走了不同的内部算法。

**没有配置开关**：`matmul.cpp` 里与选择有关的只有 `env::enable_tf32()`（仅 fp32）和
`is_nax_available()`；没有"固定 kernel / 固定 split-K"的用户入口。`mx.compile` 也不改
每形状的 kernel 选择（LANE.md 已测：compiled vs eager 逐位相同、无融合）。

### 2.2 A.1/A.2：逐 op、相同输入下的差异表

探针 `probe_ops.py`/`probe_accuracy_sdpa.py`：把**同一批输入行**同时喂给 chunk 形调用
和 step 形调用，比较 bf16 位。这样排除"隐状态已经漂移"的干扰，只看算子本身。

| 算子（相同输入） | CPU 位不同 | CPU mean ulp | GPU 位不同 | GPU mean ulp |
|---|---:|---:|---:|---:|
| conv.in_proj | **26.79%** | 0.65 | **0.114%** | 0.004 |
| conv.out_proj | 27.10% | 0.54 | 0.000% | 0 |
| mlp.w1 | 26.76% | 0.71 | 0.052% | 0.001 |
| mlp.w3 | 27.32% | 0.70 | 0.026% | 0 |
| mlp.w2 | 27.05% | 0.73 | 0.049% | 0.001 |
| q_proj | 23.68% | 0.60 | 0.049% | 0 |
| k_proj | 21.48% | 0.61 | 0.000% | 0 |
| v_proj | 22.27% | 0.32 | 0.000% | 0 |
| o_proj | 24.61% | 0.63 | 0.000% | 0 |
| gate_proj | 31.25% | 0.31 | 0.000% | 0 |
| lm_head | 28.08% | 0.67 | 0.022% | 0.001 |
| `rms_norm`（hidden） | **0** | 0 | **0** | 0 |
| QK-norm（4-D, head_dim） | **0** | 0 | **0** | 0 |
| `conv1d` vs 7-tap window | **0** | 0 | **0** | 0 |
| `_conv_shift_add` vs 7-tap window | **0** | 0 | **0** | 0 |
| SDPA（KV=40，T=8） | **0** | 0 | **0** | 0 |

结论：**在相同输入、短上下文/full-attention 下，只有矩阵乘不同。** conv、norm 没有
归约顺序差异；full-attention SDPA 在 CPU 上 ≥256 keys 才有差异，GPU 上到 512 没有，
sliding band 只有近零元素的 ≤3.1e-5 差异。

**精度（不是顺序）**：与"fp64 正确和再舍入到 bf16"比较同一批输出：

| 设备 | 投影 | chunk vs 正确值 | step vs 正确值 |
|---|---|---:|---:|
| CPU | in_proj | **26.61%** 元素错 | 0.008% |
| CPU | q_proj | 24.43% | 0.012% |
| CPU | w1 | 27.66% | 0.013% |
| CPU | w2 | 27.26% | 0.024% |
| GPU | in_proj | 0.055% | 0.049% |
| GPU | q_proj | 0.000% | 0.006% |
| GPU | w1 | 0.026% | 0.010% |
| GPU | w2 | 0.031% | 0.006% |

CPU 上 chunk 的 M=8 结果**不是**"同一 fp32 和的另一种舍入"：27% 的元素偏离正确值约 1 ulp，
而 M=1 只有 1e-4。这只能由"M>1 路径降低了累加精度"解释（BNNS 内部实现不可见，但现象
明确）。GPU 上两路都是正确舍入，差异只在 bf16 边界。

**SDPA 的 KV 长度扫描**（相同 q/k/v；chunk = T 个 query + mask，step = 每行自己的
key 切片）：

| KV 长度 | CPU | GPU |
|---:|---|---|
| 40 / 64 / 128 / 192 | 逐位相同 | 逐位相同 |
| 256 | 不同（max 3.0e-8，全局 7.1e-9） | **逐位相同** |
| 300 | 不同（max 4.9e-4，全局 1.6e-4） | **逐位相同** |
| 512 | 不同（max 3.1e-5，全局 1.1e-5） | **逐位相同** |
| sliding 256 / 300 / 512 | 256 同；300 差（4.5e-7） | 256/300/512 差，但 max ≤3.1e-5（近零元素） |

所以 #548 注释里把 "masked multi-token SDPA vs single-token SDPA" 列为来源，**在 GPU 上
不成立**；在 CPU 上只在长 KV（≥256）时成立。生产设备（GPU）的短/中上下文里，SDPA 不是来源。

### 2.3 首个分歧在哪一层？

`probe_layers.py` 逐层记录 `(x_in, normed 输入, operator 输出)`，把 chunk 的 8 行与
step 的 8 次比较：

- **CPU 与 GPU 的首个分歧都在第 0 层（conv）的 operator 输出**；
  第 0 层的 `x_in` 与 `normed`（RMSNorm 后）**逐位相同**。
- CPU：第 0 层 8/8 行都不同；GPU：6/8 行不同。
- 第 0 层 conv 分支里，`n` 相同 → 分歧只能来自 `in_proj`（M=8 vs M=1）。随后
  `b*z`、conv、`c*`、`out_proj` 把这一点差异扩散到整行；第 1 层开始 `x_in` 已不同，
  之后全是级联。

这与 §2.2 的算子结论一致：**首因是投影矩阵乘，不是 conv 的算法。**

### 2.4 整机复现 #548

`probe_ops.py` 的 engine 段：同一 prefill 后，把同一条 8-token 轨迹分别按 8 次
`step()` 和 1 次 8-token `prefill(positions=...)` 走完，比较 8 行 logits、k/v 状态与
conv window。

| 量 | #548（CPU） | 本轮 CPU | 本轮 GPU |
|---|---:|---:|---:|
| logits max abs | 4.38e-1 | **4.375e-1** | **3.906e-1** |
| logits 位不同 | — | 85.6% | 81.5% |
| argmax 一致 | 64/64（5-token chunks） | 8/8 | 8/8 |
| k/v 全局相对 L2 | 7.03e-3 | **6.73e-3** | **5.42e-3** |
| k/v bf16 位不同 | — | 28.3% | 26.6% |
| conv window 全局相对 L2 | 9.04e-3 | 1.45e-2 | 1.18e-2 |
| conv bf16 位不同 | — | 87.0% | 78.1% |

数值与 #548 同量级（prompt/chunk 长度略有不同）。**"2 ulp" 是状态级累积量，不是某个
算子一次算错 2 ulp**：单个投影只有 0.02–0.11%（GPU）或 21–31%（CPU）的元素差约 1 ulp，
24 层 × 8 token 的级联把它放大到状态级 ~2 ulp 和 logits 0.4。

### 2.5 对工单三个 A 子问题的直接回答

- **attention 的 softmax 归约轴一样长吗？** 对某一行 query，可见 key 集合一样
  （mask 保证），但 chunk 的 **调用** K 轴是 `cache+T`（带 mask），step 是 `cache+j+1`。
  CPU 的 full-attention 在 ≥256 时因此出现差异；GPU 的 full-attention 到 512 仍逐位
  相同，sliding band 只有近零元素 ≤3.1e-5 的差异。结论：**不是短上下文的来源**。
- **conv/depthwise：chunk 多行 vs step 一行？** 算法逐位相同（`conv1d` 与 7-tap window、
  `_conv_shift_add` 与 7-tap window 都是 0 位不同）。conv 的差异全部来自输入 `z` 已经漂移。
- **2 ulp 是哪个 op 引入的？** 短上下文：**bf16 matmul（全部投影 + lm_head）**。
  CPU 长上下文（≥256）：SDPA 叠加第二个来源。GPU：只有 matmul。

### 2.6 对 #548 注释的修正

#548 的后续注释把来源列为三处：短 conv 的 `conv1d` vs window、masked SDPA vs
single-token SDPA、phase-routed projections。按本轮的相同输入测量：

1. **conv 不是来源**（逐位相同）；它只是把已漂移的 `z` 继续传下去。
2. **SDPA 在 GPU 上不是来源**；CPU 上只在长 KV（≥256）时是。
3. **projection 的 phase 标签不是来源**（bf16 下 `prefill`/`decode` 都是
   `x @ weight.T`）；真正的来源是 **M 决定的 kernel 选择**。这是 #548 注释漏掉的机制。

## 3. Part B — 可修性

### 3.1 唯一的来源：bf16 matmul 的 M 依赖

要在 `x @ W.T` 上让 chunk 的第 j 行与 step 的第 j 行逐位相同，必须让**每一行的 K 归约
顺序与精度完全相同**。现成 MLX 做不到：

- Metal：M=1 → `gemv`，M=8 → steel GEMM / split-K（§2.1）；
- CPU：M=1 与 M=8 走 BNNS 的不同内部算法，且 M=8 精度更低（§2.2）；
- 没有 API/env 能固定某个形状的 kernel；`mx.compile` 也不改。

### 3.2 每条"修法"的正确性与代价

| 修法 | chunk == step？ | 代价 | 判定 |
|---|---|---|---|
| chunk 逐行调用现成 M=1 内核 | **是**（同一 kernel、同一输入） | 权重流读 T 次；验证 T 个 token 的成本 ≈ T 次 step + 额外注意力/draft → 比基线更慢 | 正确但无收益 |
| 两路都用 FP32 累加 | **否**（求和顺序仍不同，bf16 边界仍翻转） | 权重 2× 字节，带宽受限的 decode ~2× 慢；基线数值也变 | 不是修复，且更慢 |
| **两路共用"按行同序"的多行 kernel** | **是，按构造** | 为 7 种投影形状 + lm_head 写 MSL kernel（每行保持 M=1 的 K 顺序与 fp32 累加），替换 step 的投影路径，chunk 一次读权重算 T 行；注意力改为逐行 SDPA；重跑 gate | **唯一同时保精确与收益的路径**（内核工程） |
| 容差 / gap 阈值验证 | **否**（概率近似） | 无 | 契约变更，不是修复（§4） |
| 重定义"目标模型"为 chunk 前向 | 相对 chunk 是"精确" | 非投机解码与投机解码的输出不再一致；破坏 trace 重放/确定性 | 产品/契约决策 |

**性能方向（估算，不是测量）**：decode 是权重流受限——3.46 GB/token、~70 GB/s →
~49 ms/token（LANE.md）。多行 kernel 每 chunk 只读一遍权重，per-token 权重流量 ≈ 3.46/T GB；
每 token 的 FMA 数不变；逐行 SDPA 的 KV 流量与 T 次 step 相同（每行读自己的 key 切片），
只多 T× 的 dispatch（~微秒级 × 11 层）。因此理论上界接近 `tokens per chunk = 1 + accept`；
按 #547 实测的 draft 接受率（27.3% / 47.5%），现实区间约 **1.5–2.5×**。若多行 kernel 变成
compute-bound，收益会缩小——必须实测。注意：这不是"把 chunk 改成逐行 M=1"，而是"写一个
一次读权重、按行同序算 T 行"的 kernel；两者性能方向相反。

### 3.3 为什么不是"批量归约顺序的必然"

"一次 batch 多行"本身**不**要求不同的归约顺序：一个多行 kernel 完全可以让第 r 行按与
单行完全相同的 K 序列累加，只是把同一权重元素复用到 T 个 accumulator。当前的分裂来自
**MLX 为不同 M 准备了不同 kernel**，不是 batch 的数学性质。因此：

- **相对于"现成 kernel + 现有 phase 路由"**：这是必然的（没有开关能改）；
- **相对于"batch 多行"这件事**：不是必然，是实现可以消除的——代价是内核工程。

## 4. Part C — 若不做内核，替代验证规则能否成立

现有契约（#547 预登记）：投机路径的 greedy token ids 必须与 baseline step 路径
**逐 token 相同**（≥64 tokens × ≥4 prompts）。下面逐条对照。

### 4.1 容差验证（|Δlogit| < ε）

"比较 chunk row 与 step row 的 logit 差"要求 **step row 存在**；算 step row 就是你要省掉
的那 k 次前向。若用离线标定的全局 ε：

- ε 是**样本 max**，不是对所有输入的界；新 prompt/新上下文可以超过它；
- 即使每行 argmax 都判对，**提交的状态仍由 chunk 计算**，下一步的参考状态已经偏离
  step 路径；误差会沿请求累积，不是单行独立事件；
- 因此它只能降低翻转概率，**不能保证**与 baseline 流相同。

### 4.2 只在 top-2 gap > 噪声时接受，gap 小则退回 step

- chunk 的 margin > τ 只是"step argmax 很可能相同"的证据，不是证明：当该行
  `||R_chunk - R_step||∞ > τ/2` 时仍可翻转，而 τ 不是逐行上界；
- "退回 step"若只对那一行重算，**已接受前缀的 chunk 状态仍然被提交**，后续行继续偏离；
- 若要让整条流等于 step 流，必须对每个被接受 token 都用 step 重算并提交 step 状态——
  这就是 k 次 step，收益为 0。

### 4.3 验证用 step 而非 chunk

**正确性：是**（同一 kernel、同一状态推进）。**性能：** 每个被验证 token 一次 step，
再加 draft 开销 → 严格慢于基线。不是可行的投机方案。

### 4.4 重定义契约

把"目标模型"定义为 chunk 前向，则投机路径相对它是"精确"的；但**非投机解码与投机解码
的输出不再一致**，同一请求的 token 流取决于是否开投机。这直接破坏 agent trace 的
可复现性，也正是 #548 里 D2 replay 扰动那一类问题。它是产品/契约决策，不是数值修复。

| 规则 | 与 step 流逐 token 相同？ | 性能 | 结论 |
|---|---|---|---|
| 容差 ε | 否（概率） | 无收益来源 | 不成立 |
| top-2 gap + step 回退 | 否（前缀状态仍是 chunk） | 部分行 step | 不成立 |
| 验证用 step | **是** | 0 收益 / 更慢 | 正确但无意义 |
| 重定义目标为 chunk | 相对 chunk 是 | 保留 | 契约变更，破坏确定性 |

## 5. 结论与建议

**判定：**

- **现成 MLX 内核 + 现有 token 精确契约 → 不可做。** 不是"测不出来"，也不是"再多跑几个
  窗口就能修"：只要 chunk 走 M>1 的 GEMM/BNNS、step 走 M=1 的 GEMV，逐位相等就不成立，
  而 24 层的 bf16 级联会把任何一处 1-ulp 翻转放大到状态级 ~2 ulp 和 logits ~4e-1。
- **换成共享的"按行同序"多行内核 → 可修，且能保留收益。** 这是唯一既能精确、又不会让
  batch 比 step 慢的路径；代价是内核工程 + 重跑 gate（step 路径的数值会变，baseline 需重新
  冻结）。它不在本轮授权内，也不是配置项。
- **换验证规则 → 不成立。** 容差/gap 只能做概率近似，且状态提交问题独立存在；在
  "不许放松正确性"的纪律下不应采用。若 owner 明确接受"投机输出可以不同于非投机输出"，
  那是契约变更，应单独记录，而不是伪装成数值修复。

**建议的下一步（供 owner 决策，不是本轮执行）：**

1. 若愿意投入：做一个**有界内核 spike**——只做 `q_proj`（2048×2048）+ `lm_head` +
   一层逐行 SDPA，断言"同一状态、同一 token 序列下 chunk 行与 step 行逐位相同"，并测
   chunk 时间 vs T 次 step。通过则扩展到 7 个形状；不通过则彻底关闭。
2. 若不愿投入：**关闭严格推测解码方向**，把 #548 的结论改写成"不是 batch 的定律，而是
   现成内核分裂；除非换共享内核，否则不可做"，避免下一个人再从"容差验证"重走一遍。
3. **不要**把 `ENGINETAILOR_LFM3_LOOKUP_SPEC` 打开；它现在仍是默认 OFF，rollback 不变。

## 6. 复现

```bash
BR=origin/agent/lfm3-prompt-lookup   # runtime.py 727d0641…, lookup.py f8fa4c55…
export ENGINETAILOR_LFM3_DIR=$HOME/lfm3-spec/weights-local/LFM3-1.7B

# 1) 逐 op（CPU / GPU）
PYTHONPATH=<branch checkout> .venvs/lfm3/bin/python \
  experiments/chunk-step-ulp-20261119/probe_ops.py --device cpu
PYTHONPATH=<branch checkout> .venvs/lfm3/bin/python \
  experiments/chunk-step-ulp-20261119/probe_accuracy_sdpa.py --device cpu

# 2) GPU（两把锁）
orchestrate/lock_run.py --lock /tmp/enginetailor-metal.lock \
  --lock ~/.cache/enginetailor/metal-measure.lock \
  --acquire-order argument --acquire-timeout 120 -- \
  /usr/bin/env ENGINETAILOR_LFM3_DIR=... PYTHONPATH=... \
  .venvs/lfm3/bin/python experiments/chunk-step-ulp-20261119/probe_ops.py --device gpu

# 3) 首个分歧层
... probe_layers.py --device {cpu,gpu}
```

原始 receipt 是可再生成的测量输出，按 `docs/ARCHIVE.md` **不提交 Git**；本轮实测副本在本地
run archive `runs/chunk-step-ulp-20261119/receipts/`（`attrib_{cpu,gpu}.json`、
`layers_{cpu,gpu}.json`、`extra_{cpu,gpu}.json`，sha256 见 `META.md`）。probe 源码与运行
说明见 [`experiments/chunk-step-ulp-20261119/README.md`](../../experiments/chunk-step-ulp-20261119/README.md)。

## 7. 限制与未测

- **单 prompt、单 draw**：用冻结真实问题第 1 条、T=8；不是 #547 的 4×64 gate。本轮的结论是
  机制与首因，不是接受率或速度结论。argmax 8/8 只是这一 draw 的观察，不构成"不会翻转"。
- **只覆盖 bf16**：`packed4-decode` 下 prefill 是 bf16、decode 是 4-bit，两路连权重都不同，
  推测验证的差异只会更大；不在本轮范围。
- **CPU 精度结论依赖安装的 BNNS 版本**：源码不可见，只能从"27% 元素偏离正确值 ~1 ulp、
  M=1 只偏离 1e-4"推断 M>1 路径降低了累加精度；换 MLX 版本/构建（例如非 Accelerate）需重测。
- **SDPA 结论只测到 KV=512**：更长的 agent 上下文（8k/32k）未测；但 GPU 到 512 仍逐位相同，
  且即便 SDPA 在更长 KV 变成来源，也不改变"投影 matmul 是首因/唯一可修关键"的结论。
- **没有性能测量**：§3.2 的 1.5–2.5× 是带宽/接受率的算术估算，不是窗口；没有候选，也没有
  gate 重跑。spike 之前不应把它当承诺。
- **没有改任何生产代码**；`ENGINETAILOR_LFM3_LOOKUP_SPEC` 仍默认 OFF。
