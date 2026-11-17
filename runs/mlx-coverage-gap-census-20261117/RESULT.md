# RESULT — 第 102 轮：MLX 覆盖缺口普查（#481）

- kind: **paper / archive_only**（`device_runs: 0` —— 零设备、不取锁、不加载模型、不跑 gate/bench）
- 只加本目录 `RESULT.md`，**零代码改动**；不改 `enginetailor/`、不改 runtime / oracle / gate / 判据
- 源码为 **真实 MLX 树**，经 `gh api` 取自 tag `v0.31.2` / `v0.32.3` / `v0.32.4`，
  落在 `/tmp/r102/src/<tag>/`（仓外，只读）
- 全部结论可由本文件引用的「文件:行号」与仓内已合并 RESULT 复核

---

## 0. 结论先行 —— 二选一

> **三个目标的生产形状上，落到 MLX 覆盖缺口里的只有 1 个，Top-1 预计 e2e 上界 0.10%
> （最宽松读法 0.26%），远低于 Part D 的 1% 门槛 → 本轮 CLOSE，不上设备。**

而且这唯一的一个缺口，正是 issue 举的那个实例 —— 它**已经被第 94 轮实测并按预登记判据判为
CLOSE**（21–23 lane ms ≈ 2.0% lane < 30 lane 的 CLOSE 线，`runs/round94-sdpa-fused-20261117/RESULT.md:16-25`），
而且**生产 stock 路径根本不踩它**：踩进去的是 ANE 波前自己的 K=2 切分。

---

## 1. 三条必须先说的前提更正

### 1.1 issue 指定的源码路径只有 5 个文件，且**不含**本轮要查的那个分支

`~/.codex/worktrees/qwen-image21-layer-flame-8h/notes/sources/fc08-mlx-v0.32.3/mlx/`
实际只有 **5 个文件 / 2,550 行**：

```
fast.cpp                          1195
backend/metal/normalization.cpp    440
backend/metal/kernels/layer_norm.metal  433
backend/common/metal_kernel.cpp    378
backend/metal/custom_kernel.cpp    104
```

抽查的 4 个与真实 v0.32.3 **逐字节一致** —— 快照是真的，只是它是一份 layer-norm 专题摘录，
不是 MLX 源码树。它里面只有 2 个 `use_fallback` 定义（`RMSNorm`、`LayerNorm`，都只判
`device == cpu`），**`ScaledDotProductAttention::use_fallback` 不在里面** —— 也就是说，
issue 整个方向所依据的那个分支，用它查不到。

因此本轮换成 `gh api` 取真实树，三个 tag 都取了（见 §1.2）。**版本不是「核对不了」，是核对过了。**

### 1.2 不存在「本机装的 0.32.4」—— 每个目标自己钉版本，而且**三个版本都不同**

| 目标 | MLX | 依据 |
|---|---|---|
| `qwen-image21-m4-mlx-affine-q4-mixed-bf16-t2i-dual-v1` | **0.32.3** | `fc25/requirements.txt:26`、`fc25/environment.json`（`mlx` / `mlx-metal` 均 0.32.3）|
| `minicpm5-2b-m4-bf16-agent-v1` | **0.31.2** | `environment.lock:48`、`:54`（`mlx-metal==0.31.2`）|
| `minicpm-ocr-jev-m1pro-bf16-v1` | **0.32.4** | `CALIBRATION.md:5`、`ecosystem/intake.json:80`；第 93 轮另有 `dist-info/METADATA` 回执 |

本机 venv 里 0.26.1 / 0.31.2 / 0.32.3 / 0.32.4 共存。所以 issue 的版本核对题**有三个答案**，
而 **0.31.2 那个答案与另外两个性质不同**（§2.3）。

### 1.3 issue 举的那个实例已经关过了，而且它不是生产形状

issue 写：

> MLX 0.32.4 对 `head_dim == 256`、`q_len > 8` 的 prefill 主动选 unfused →
> 强制 fused 实测 **21–23 lane ms（~2.0% lane）**

这组数来自 `runs/round94-sdpa-fused-20261117/RESULT.md`。把它完整读出来：

- 第 94 轮按第 93 轮**预登记**的判据（`≥65.6 lane` CANDIDATE / `30–65.6` MARGINAL /
  `<30` CLOSE）实测，得 `22.97 lane`（receipt）/ `21.16 lane`（warm 对照）→ **判定 CLOSE**
  （`RESULT.md:16-25`）。
- 更要紧的是机制：**stock 走的是 fused**。`stock_full` 2786×2786 的
  `default 12.916` vs `fused 12.880`（+0.28%），两臂同路径（`RESULT.md:36-41`）。
  踩进 fallback 的是**波前自己的 K=2 切分**（`q_len=1393 < 2048`）。
  原文：「**切分造成的派发代价约 24 lane，forced fused 能收回其中的 21–23 lane**」。

所以这个实例证明的不是「MLX 的覆盖缺口可以换来收益」，而是「我们自己的切分把一条
本来走 fused 的形状推进了 fallback，而且把它推回来也只值 2.0% lane，低于自己的 CLOSE 线」。
**它不支持 #481 的方向判断，它削弱这个判断。**

---

## 2. Part A — 缺口普查（零设备）

### 2.1 `use_fallback` 家族：**恰好 7 个 primitive**

`fast.cpp` 的 `if (!X::use_fallback(...))` 判定点共 8 处（`:113`、`:233`、`:374`、`:621`、
`:930`、`:983`、`:1152`、`:1176`），对应 7 个 primitive。逐条列触发条件 + fallback 去向 + 行号
（行号为 **v0.32.4**）：

| # | primitive | 定义位置 | 触发条件 | fallback 到哪 | 我们能触发？ |
|---|---|---|---|---|---|
| G1 | `RMSNorm` | `backend/metal/normalization.cpp:13` | `s.device == cpu` | CPU eager 组合式 | **否** —— 生产全在 GPU stream |
| G2 | `LayerNorm` | `backend/metal/normalization.cpp:215` | `s.device == cpu` | 同上 | **否** |
| G3 | `RoPE` | `backend/metal/rope.cpp:10` | `s.device == cpu` | 同上 | **否** |
| G4 | `CrossEntropy` | `backend/metal/cross_entropy.cpp:46` | `s.device == cpu` | 同上 | **否** —— 推理无 loss |
| G5 | `ScaledDotProductAttention` | `backend/metal/scaled_dot_product_attention.cpp:1390-1464` | **形状相关，见 §2.2** | `fast.cpp:819-886` 的物化 `matmul + softmax + matmul` | **是（仅 jev）** |
| G6 | `ScaledDotProductAttentionVJP` | 同上 `:1641` | 反向传播 | 同上 | **否** —— 推理无反向 |
| G7 | `GatedDeltaUpdate` / `…VJP` | `backend/metal/gated_delta_update.cpp:68` / `:234`，白名单在 `:40-47` | `has_mask`，或 `Dk != 128 \|\| Dv != 128`，或 `(Hk,Hv) ∉ {(24,24),(32,32),(16,32),(16,48),(16,16),(16,64)}`；VJP 另有 `GATED_DELTA_VJP_FALLBACK` env | `fast.cpp:1077-1163` 的 eager 逐 token 递推 | **否（jev 在白名单内）** |

G1–G4、G6 的触发条件只有 `device == cpu` / 训练，**不含 dtype / shape / head_dim / group_size /
bits 中的任何一项** —— 按 issue 的分流规则，这 5 条属于「触发条件是别的东西」，不是候选。
真正形状相关的只有 **G5** 与 **G7**。

### 2.2 G5 展开：SDPA 的派发顺序（v0.32.4，`:1390-1464`）

按源码求值顺序，共 3 条「提前判 fused」的逃逸 + 4 条「判 unfused」的规则：

```
:1404-1413  force_fused=true  且 has_fused_kernel 通过      -> fused（绕过下面全部）
:1414-1417  use_blocked_d512(...)                            -> fused   [E1]
:1418-1420  !has_fused                                       -> UNFUSED [G5a]
:1422-1425  output_logsumexp                                 -> fused
:1431-1441  head_dim==512 && q_len>8，不满足 eligible         -> UNFUSED [G5d]
:1445-1450  NAX && (tf32||!f32) && q_len>=1024 && hd==256
            && (causal||arr_mask)                            -> fused   [E2]
:1452-1456  !NAX && !f32 && causal && hd==256
            && q_len>=2048 && q_len==k_len                   -> fused   [E3]
:1458-1460  q_len>8  && (hd==192 || hd==256)                 -> UNFUSED [G5b]
:1461-1463  q_len<=8 && hd==v_hd==192                        -> UNFUSED [G5c]
```

`E1` 的定义在同文件 `:20-33`：
`gpu && !NAX && (f16||bf16) && hd==512 && v_hd==512 && q_len>=1024 && q_len<=k_len
&& causal && !arr_mask && !sinks && !logsumexp`。

`G5a` 的全部具体理由在 `has_fused_kernel`（`:934-1051`），每条都带一句人读的 `reason`：

| 行号 | 触发条件 | 含义 |
|---|---|---|
| `:943-945` | `s.device != gpu` | 非 Metal stream |
| `:947-952` | `output_logsumexp && has_arr_mask` | 反向 + array mask |
| `:963-981` | `q_len>8` 且 head_dim ∉ `{64,72,80,96,128,192,256}`（q/v 同维），也不是 `(96,64)`，也不是 `512`+NAX | **full kernel 的 head_dim 白名单** |
| `:982-989` | `q_len>8` + causal mask 且 `q_len > k_len` | causal 要求 q 不长于 k |
| `:991-1005` | `q_len<=8` 且 head_dim ∉ `{64,96,128,192,256,512}`（q/v 同维），也不是 `(192,128)` / `(96,64)` | **vector kernel 的 head_dim 白名单 —— 注意比 full 少了 72 和 80** |
| `:1006-1012` | `q_len<=8` 且 `q_len > k_len` | |
| `:1013-1018` | `q_len<=8` 且 `q_len * gqa_factor > 32` | GQA 展开上限 |
| `:1022-1047` | `q_len<=8` + hd==512 的四条默认限制（`q_len!=1` / `gqa!=8` / `has_arr_mask` / `k_len < MLX_SDPA_D512_MIN_KL`，默认 1024） | 可用 env 放开 |

> **`:963-981` 与 `:991-1005` 的不对称是一个真缺口**：`head_dim == 72` 和 `80` 在 prefill
> 有 fused kernel，在 `q_len<=8` 的 decode **没有**。本轮三个目标的 head_dim 是 128/128/256，
> 都不是 72/80，所以踩不到。
>
> **`clef-flash9b` 也踩不到这条，核实如下（2026-11-17 补）。** 它的 head_dim 72 只属于
> **vision tower**（`config.json` `vision_config.hidden_size 1152 / num_heads 16` → 72），
> 而 vision tower 只在带图请求里跑、且永远是 `q_len>8` 的 prefill，所以撞不上
> `q_len<=8` 的 vector 白名单；仓内 `enginetailor/models/clef_flash/vis009.py:6,51`
> 正是在它的 prefill 侧用 `force_fused=True`。它的**文本 decode** head_dim 是
> **256**（`config.json` `text_config.head_dim 256`，`num_attention_heads 16 /
> num_key_value_heads 4`），256 在 `:991-1005` 的 vector 白名单内、`q_len×gqa = 1×4 = 4 <= 32`
> → decode 判 **fused**。**所以没有「已交付目标在走无内核 fallback」这回事。**

### 2.3 版本核对：三个 tag 都核过了

**0.32.4 vs 0.32.3** —— `ScaledDotProductAttention::use_fallback` 的 diff 只有 4 处：
0.32.4 多了 `has_sinks` 形参、删掉了 0.32.3 的 `is_training -> unfused` 规则、
新增 `E1`（`use_blocked_d512`）逃逸、新增 `output_logsumexp -> fused`。

> **`G5b` / `G5c` / `G5d` / `E2` / `E3` 在两版里逐字节相同。**
> 也就是说 issue 关心的那条缺口，在 qwen-image21 钉的 0.32.3 上和在 jev 钉的 0.32.4 上**完全一样**。

`QuantizedMatmul::eval_gpu`（`backend/metal/quantized.cpp:1884-1978`）在 0.32.3 与 0.32.4 之间
**逐字节相同**（`diff` 无输出）。

**0.31.2 则是另一回事**（`scaled_dot_product_attention.cpp:588-637`）—— 它的结构完全不同，
没有 `E1/E2/E3`，也没有 `force_fused`，而且白名单窄得多：

```cpp
// :622-623   full kernel（q_len > 8）
sdpa_full_supported_head_dim = q_hd == v_hd && (q_hd == 64 || q_hd == 80 || q_hd == 128);
// :618-621   vector kernel（q_len <= 8）
sdpa_vector_supported_head_dim = q_hd == v_hd && (q_hd == 64 || q_hd == 96 || q_hd == 128 || q_hd == 256);
```

**在 0.31.2 上，`head_dim ∈ {72, 96, 192, 256}` 的 prefill 根本没有 fused kernel** ——
那是「not implemented at all」，不是「主动选 unfused」。缺口在 0.32.3 换了性质：
从「没内核」变成「有内核但启发式不选 + 三条逃逸」。
`minicpm5-2b` 钉的正是 0.31.2，所以对它必须用这套窄白名单判（§3.2）。

### 2.4 非 `use_fallback` 的派发缺口（内核选择，不是 fallback 到 CPU）

| # | 位置（v0.32.4） | 触发条件 | 落到哪 |
|---|---|---|---|
| Q1 | `quantized.cpp:488` + `:151-153` | `K % qmv_fast_k_alignment(bits) != 0`（Q4 → 512，Q8 → 256） | 慢的通用 `qmv` |
| Q2 | `quantized.cpp:1911-1917` | `qmm_splitk` 只在 `transpose_ && B == 1`；batched 量化 matmul 永不 split-K | 普通 `qmm` |
| Q3 | `quantized.cpp:1180-1198` | `n_tiles * m_tiles >= 512` 时 `split_k` 退化为 1 | 普通 `qmm` |
| Q4 | `quantized.cpp:1077-1079`、`:1298-1299`、`:832`、`:945` | `!metal::is_nax_available()` | 非 NAX kernel —— **硬件门，写 MSL 填不了** |
| Q5 | `quantized.cpp:1110`、`:1232`、`:862` | `N % 32 != 0`（nax 路径 `N % 64`） | `_alN_false` 通用变体 |
| Q6 | `quantized.cpp:1856`、`:1849` | `qmv_quad` 仅 `K ∈ {128,64}`；affine 的 `qmv_wide` 需 `arch_gen >= 15` | 普通 `qmv` |
| M1 | `matmul.cpp:971-974` | split-K 需 `!use_nax && B==1 && tm*tn<=1024 && tk>=8 && K>=max(M,N)` | 普通 steel gemm（这是**优化路径**不是 fallback）|
| M2 | `matmul.cpp:995-997` | `steel_gemm_thin_nax` 需 NAX | **硬件门** |
| M3 | `matmul.cpp:1584-1585` | 末两维既非行连续也非列连续 | `check_transpose` 物化一次连续拷贝 |
| C1 | `conv.cpp:1452`、`:106-108` | winograd 需 `!flip && stride==1 && kdil==1 && idil==1`；再被显存预算卡成 <32 gemm rows/tile | implicit gemm |

**关于 NAX（Q4 / M2 / E2 / G5d-eligible）：在我们所有主机上都不可达。**
仓内已实测：`mx.device_info()["architecture"] = "applegpu_g16g"` → **gen 16 < 17 → NAX 不可用**
（`runs/qwen-image21-round8-sdpa-m4-20261106/RESULT.md:95-99`，M4）。M1 Pro 代际更低，同样非 NAX。
**这是硬件缺口，不是 MLX 覆盖缺口 —— 写内核填不上，必须和可填的缺口分开计。**

---

## 3. Part B — 对照三个目标的生产形状（参数全部从仓内读，附出处）

### 3.1 `qwen-image21-m4-mlx-affine-q4-mixed-bf16-t2i-dual-v1`（MLX 0.32.3，M4）

生产参数（`enginetailor/models/qwen_image21/engine.py`，以及 tracked 探针
`experiments/qwen-image21-sdpa-20261106/probe_sdpa.py:48-54`）：

| 项 | 值 | 出处 |
|---|---|---|
| qk / out / value proj `(K,N)` | `(4096, 4096)` | `engine.py:491`、`:563` |
| MLP down `(K,N)` | `(12288, 4096)` | `engine.py:529` |
| 量化 | affine，`group_size=64`，`bits=4` | `engine.py:512,547,581` |
| T 约束 | 64 的倍数，64..4096 | `engine.py:474,509` |
| SDPA | `B=1, H=32, head_dim=128`, bf16, **mask=None** | `engine.py:723-724` |
| image-512 | `Tq=1024, Tkv=1079` | `probe_sdpa.py:49` |
| image-1024x576 | `Tq=2304, Tkv=2359` | `probe_sdpa.py:50` |
| text-55 | `Tq=55, Tkv=55`, mask="causal" | `probe_sdpa.py:51` |

**踩不踩：**

- **G5 — 不踩。** `head_dim=128` 在 full 白名单（`:969`）与 vector 白名单（`:993`）里都有；
  image 形状 `mask=None` 所以 `:982-989` 的 causal 检查跳过；`has_fused=true`。
  往下：非 d512、非 logsumexp、非 NAX、`do_causal=false` 所以 `E3` 不触发，
  终局 `:1459-1460` 要求 `hd==192||256` → 128 **判 fused**。
- **Q1–Q6 — 全部不踩，因为 `QuantizedMatmul::eval_gpu` 根本不在它的 live path 上。**
  7 个生产 GEMM 全是 `mx.fast.metal_kernel` 自带 MSL（`engine.py` 7 处），
  权重走 `mx.dequantize`（4 处）；**整个模块一次 `mx.quantized_matmul` 都没有**。
  这与 #237「生产融合 GEMM 已达 MLX matmul 的 95–103%」一致 —— 它不走 MLX 的 qmm，
  所以 MLX qmm 的派发缺口与它无关。
- **M3 — 不踩。** 第 8 轮已逐行核过 live path 上 q/k/v 行连续，`contig-qkv` 臂实测是 no-op
  控制带（`runs/qwen-image21-round8-sdpa-m4-20261106/RESULT.md:105-112`）。
- **Q4 / M2（NAX）— 不可达硬件，不计。**

> 顺带核一条：`MLX_SDPA_PAD_HEAD_DIM` 只覆盖 `head_dim ∈ {72,80}`，128 不受影响
> （同上 `RESULT.md:114`）。

### 3.2 `minicpm5-2b-m4-bf16-agent-v1`（MLX **0.31.2**，M4，ctx 4096 / out 256）

生产参数（**已注册 contract**，不是印象）：

| 项 | 值 | 出处 |
|---|---|---|
| hidden / layers / q heads / kv heads / vocab | `2048 / 42 / 16 / 2 / 130560` | `enginetailor/models/minicpm/contract.py:34-36` |
| head_dim | **128**（`2048/16`，另见同模块 `dspark_contract.py:75`） | |
| ctx / max_new_tokens | `4096 / 256` | `targets/.../experiment.json`（`max_context`、`max_new_tokens`）|
| 量化 GEMV | `GROUP_SIZE=64`、`BITS=8`，**仅 `x.shape[1] == 1` 那一行** | `candidate.py:64-65`、`:107-109` |

**踩不踩：按 0.31.2 的窄白名单判（§2.3）。**

- **G5 decode — 不踩。** `candidate.py:370-379`：`q_len=1`，`head_dim=128`，array mask，
  `gqa_factor = 16/2 = 8`。0.31.2 `:631-634` 的 `supports_sdpa_vector`：
  `q_len<=8` ✓、`q_len<=k_len` ✓、`128 ∈ {64,96,128,256}` ✓、`1×8 = 8 <= 32` ✓ → **fused**。
- **G5 prefill — 不踩。** `candidate.py:536-545`：`head_dim=128 ∈ {64,80,128}`
  （0.31.2 `:622-623`）→ **fused**。
  （若 head_dim 是 96 / 192 / 256，在 0.31.2 上 prefill 会是硬缺口 —— 它不是。）
- **Q1 — 不踩。** `bits=8` → `qmv_fast_k_alignment(8) = 4*2*32 = 256`，`K=2048`，
  `2048 % 256 == 0` → 走 `qmv_fast`。
- **Q2/Q3/Q5/Q6 — 不踩。** 量化调用被 `x.shape[1] == 1` 限死，恒在 `M=1` 的 vector 分支，
  永远到不了 `qmm` / `qmm_splitk`。
- **G7 — 不适用**（不是 GDN 架构）。

### 3.3 `minicpm-ocr-jev-m1pro-bf16-v1`（MLX **0.32.4**）

生产参数：

| 项 | 值 | 出处 |
|---|---|---|
| 文本塔 hidden / layers | `2048 / 24`（`model_type == "qwen3_5"`）| `enginetailor/models/jev/contract.py:78-79` |
| 文本 attention | **8 q heads / 2 kv heads / head_dim 256**，causal，B=1 | `runs/jev-profile-r3/RESULT.md:211` |
| 层构成 | attention ×6、GDN ×18 | `runs/jev-profile-r3/RESULT.md:140-147` |
| timing 套件 | **8 行，266–2786 token**，等权求和 | `targets/.../README.md:16-17,24-27` |
| 套件总墙 | **20252 ms class** | `runs/jev-profile-r3/RESULT.md:26` |

**踩不踩：**

- **G7（GDN）— 不踩。** `hidden 2048 / Dk=Dv=128` → `Hk=Hv=16`，`(16,16)` 在白名单内
  （`gated_delta_update.cpp` 的 `supported_gated_delta_shape`）；`ssm_mask is None`。
  仓内账本也直接写成「**GDN recurrence (fused kernel)**」（`RESULT.md:143`）。
  第 95 轮另已证明 vendored chunked 平行路径比现行 kernel **慢 4.4–4.7×**
  （`runs/round95-gated-delta-price-20261117/RESULT.md:16-26`）—— 这条没有余量。
- **G5 decode — 不踩。** `q_len=1 <= 8`，`head_dim 256 ∈ {64,96,128,192,256,512}`（`:995`）→ fused。
- **G5b prefill — ✅ 这是三个目标里唯一踩到的一条。** 但要按逃逸分两段：
  - `q_len >= 2048` 的行：`E3`（`:1452-1456`，`!NAX && !f32 && causal && hd==256 &&
    q_len>=2048 && q_len==k_len`）先触发 → **已经是 fused**。
    第 94 轮真机证实：`stock_full` 2786×2786 `default 12.916` vs `fused 12.880`，+0.28%。
  - `8 < q_len < 2048` 的行：逃逸不触发，落到 `:1459-1460` → **unfused**。

---

## 4. Part C — 排序（份额 × 上界）

落在生产形状上的候选只有 **1 条**。

### Rank 1 — G5b 残余：jev 文本 prefill，`8 < T < 2048` 的行

| 项 | 内容 |
|---|---|
| 源码行 | `mlx/backend/metal/scaled_dot_product_attention.cpp:1459-1460`（v0.32.4；v0.32.3 逐字节相同）|
| 触发条件 | `q_len > 8 && head_dim ∈ {192,256}`，且 `:1452-1456` 的 `E3` 逃逸不成立（即 `q_len < 2048`）|
| fallback 到哪 | `fast.cpp:819-886`：物化 `scores` 的 `matmul → softmax(fp32) → matmul` |
| 目标 / 阶段 | `minicpm-ocr-jev-m1pro-bf16-v1`，文本塔 prefill，6 个 attention 层 |

**份额算式**（全部引自 `runs/jev-profile-r3/RESULT.md`，fp16 tip 列 `:215-221`，×6 层）：

| T | ms/层 (fp16) | ×6 层 | `T >= 2048`？ | 派发 |
|---:|---:|---:|---|---|
| 2786 | 20.54 | 123.2 | 是 | fused（`E3`）|
| 2733 | 19.22 | 115.3 | 是 | fused |
| 2676 | 18.09 | 108.5 | 是 | fused |
| 2288 | 9.15 | 54.9 | 是 | fused |
| **531** | **2.64** | **15.8** | 否 | **unfused ← 缺口** |
| **266** | **0.73** | **4.4** | 否 | **unfused ← 缺口** |

> 口径自洽检查：T=2786 的 `20.54 × 6 = 123.2 ms`，与同一份报告独立测的
> `Attn SDPA 116.4 ms = 2.92%`（`RESULT.md:142` 表，请求中位 3981.7 ms）一致 —— 两条独立行对得上。

```
缺口上的 SDPA 总量   = 15.8 + 4.4                 = 20.2 ms
套件总墙             =                              20252 ms
预计 e2e 上界        = 20.2 / 20252                = 0.100%
```

**这个 0.100% 已经是「把缺口完全填满」的读法 —— 它假设这两行的 SDPA 变成 0 ms，
而 fused kernel 做不到这件事。** 按第 94 轮在 bd256 上实测的最有利比值（c0 `1.73×`，省 42%），
现实上界是 `20.2 × 0.42 = 8.5 ms → 0.042%`。

**最宽松的读法**：timing 套件 8 行里有 2 行不在上表（jev-profile-r3 只列了 6 行）。
假设这 2 行也都 < 2048、且每行都和 T=531 一样贵（+15.8 ms 各）：

```
20.2 + 2 × 15.8 = 51.8 ms  →  51.8 / 20252 = 0.26%（SDPA 归零读法）
                               现实读法 × 0.42 = 0.11%
```

**填这个缺口的代价**：`force_fused=True` 在 0.32.4 的 Python 绑定里**已经暴露**
（`python/src/fast.cpp:319,322`；第 93 轮另引 `mlx/core/fast.pyi:101`），
所以代价只是在注意力入口按形状加一个 kwarg —— **不需要写 MSL**。
> 顺带更正一处仓内陈述：`runs/jev-profile-r3/RESULT.md:231-233` 写「安装的 0.32.4 签名
> 不暴露 `force_fused`，所以无法做内核选择探针」。**这条不成立** —— 0.32.4 的 C++ 与
> Python 绑定都有它。第 93 轮已独立发现并用上了（`RESULT.md:38-44`）。
> 这不改变本轮结论（代价本来就不是瓶颈，上界才是），但它是一条会误导后续轮次的记载。

### 被排除的候选与排除理由

| 候选 | 为什么不进排序 |
|---|---|
| G5b 在 `q_len>=2048` 的行 | `E3` 逃逸先触发，**本来就是 fused**（第 94 轮真机证实 +0.28%）|
| G5b 在波前 K=2 切分上 | 第 94 轮已实测 21–23 lane（2.0% lane）并判 **CLOSE**；且是自造的，不是 MLX 的缺口 |
| G5a head_dim 72/80 的 decode 不对称（`:991-1005`）| 真缺口，但三个目标 head_dim 是 128/128/256，**踩不到**；`clef-flash9b` 的 72 是 **vision tower**、只在带图 prefill 跑，它的文本 decode head_dim 是 **256**，同样踩不到（§2.2 已核）|
| G7 GDN | jev 的 `(16,16,128,128)` 在白名单内，账本记为 fused；第 95 轮另证 chunked 替代慢 4.4–4.7× |
| G1–G4、G6 | 触发条件只有 `device == cpu` / 训练，与 dtype/shape 无关 |
| Q1–Q3、Q5、Q6 | qwen-image21 不调 `mx.quantized_matmul`；minicpm5 恒在 `M=1` vector 分支且 `K` 已对齐 |
| Q4、M2、E2、G5d | **NAX 硬件门**，M4 实测 gen 16 < 17、M1 Pro 更低 —— 写内核填不上 |
| M1 | split-K 是优化路径不是 fallback；minicpm5 prefill `K=2048 < N=6144`，条件本就不成立 |
| M3 | qwen-image21 已核 live path 行连续，`contig-qkv` 实测 no-op |
| C1 | winograd 需 `stride == 1`（`conv.cpp:1452`）；jev 的 `patch_embed` 是 strided patchify conv，**进不了 winograd 分支**，C1 不可达 |

---

## 5. Part D — 不做

门槛是 **Top-1 预计 e2e 上界 ≥ 1%**。本轮 Top-1 = **0.10%**（最宽松 0.26%），
差一个数量级以上。**本轮 `device_runs: 0`，不上设备、不取锁、不跑 gate。**

---

## 6. 判据对照

| issue 的判据 | 本文件 |
|---|---|
| 缺口清单带**源码行号 + 触发条件** | §2.1 表（7 个 primitive）、§2.2 表（SDPA 9 条派发规则 + `has_fused_kernel` 8 条理由）、§2.4 表（10 条内核选择缺口）|
| 每个候选缺口都回答「我们踩不踩」 | §3.1 / §3.2 / §3.3 逐目标逐条；§4 末表给被排除项的理由 |
| 排序表有「份额 × 上界」的算式 | §4 Rank 1，两段式（SDPA 归零读法 / 实测比值读法），两种套件假设都算了 |
| 明确二选一 | §0：**有 1 个缺口落在生产形状上，Top-1 上界 0.10%**（最宽松 0.26%）→ **CLOSE** |
| 版本不对齐就明说 | §1.1（指定快照不含该分支，已换真实树）、§1.2（三个目标三个版本）、§2.3（三 tag 逐条 diff，0.31.2 性质不同）|
| 不许实现任何内核 | 本轮零代码改动 |
| 不改 runtime / gate / 判据 | 未改 |

---

## 7. 未做与边界

- **没有上设备**，所以本文件里的任何 ms 都不是本轮测的 —— 全部引自已合并的
  `runs/jev-profile-r3`、`runs/round94-sdpa-fused-20261117`、
  `runs/round95-gated-delta-price-20261117`、`runs/qwen-image21-round8-sdpa-m4-20261106`。
- **timing 套件 8 行里有 2 行的 T 与 SDPA 单价未知** —— `jev-profile-r3` 的 lever 1 表只列了 6 行。
  §4 用「两行都 < 2048 且都和 T=531 一样贵」的最坏假设给了上界 0.26%，没有假装知道真值。
- **wheel 与 tag 的对应未在运行时验证**。本轮读的是 GitHub 上的 tag 源码；若 Apple 的 wheel
  打了私有补丁，派发可能不同。第 93 轮用 `strings mlx.metallib` 确认过 bd256 fused 内核存在，
  能降低但不能消除这个风险。
- **`minicpm5-2b` 的 0.31.2 分支未在真机确认** —— 结论来自 `v0.31.2` tag 源码 `:588-637`
  与 `environment.lock:48` 的版本钉。没有跑过它的 SDPA。
- **M1 Pro 的 `is_nax_available()` 未实测**。M4 的 gen 16 是仓内实测值；M1 Pro 代际更低
  因此也非 NAX，这一步是推断。该推断若错，只会让更多 NAX 分支变成可达 —— 不会把
  0.10% 的上界抬上去。

---

## 8. 附录 —— `clef-flash9b` 复核（2026-11-17 追加，零设备）

起因：#482 指出 0.31.2 的 full-kernel 白名单只有 `{64,80,128}`，于是问「`clef-flash9b`
是已交付目标，如果它的 decode head_dim 落在 72，就意味着交付路径一直在走无内核 fallback」。
逐条核完：**三个前提里有两个不成立，结论是 CLOSE。**

### 8.1 head_dim —— 从模型 config 读，不是猜

快照 `~/models/clef-flash-4bit-b5adbe2/config.json`（`contract.py:10-12` 钉的
`mlx-community/clef-flash-4bit` @ `b5adbe2c…`；`snapshot_contract.py` 钉 `config.json`
blob `8118c27c…`）：

| 路径 | 字段 | 值 |
|---|---|---|
| 文本 decode | `text_config.head_dim` | **256** |
| | `num_attention_heads` / `num_key_value_heads` | 16 / 4 → **gqa = 4** |
| | `num_hidden_layers` / `layer_types` | 32，`full_attention_interval 4` → **8 层 full attention + 24 层 linear (GDN)** |
| vision tower | `vision_config.hidden_size / num_heads` | 1152 / 16 → **72** |

**72 是 vision tower 的，不是 decode 的。** 而且 vision tower 只在带图请求里跑
（`vis009.py:6-12`：`Model.get_input_embeddings` 只对有图的请求调它），且永远是
`q_len>8` 的 prefill —— 它**结构上就撞不到** `q_len<=8` 的 vector 白名单。
两个目标又都叫 `-text-b1-4k`（纯文本工作负载，`intake.json:121`），图路径根本不在注册套件里。

### 8.2 钉的 MLX 版本 + 该版本对 head_dim 256 有没有内核

`targets/clef-flash9b-4bit-m1pro-text-b1-4k/delivery/requirements.lock.txt:23,26` →
**`mlx==0.32.3` / `mlx-metal==0.32.3`**；实际 venv `clef-m4-env/lib/python3.12/site-packages/`
里是 `mlx-0.32.3.dist-info`，**与 lock 一致**。所以不是 0.31.2，`{64,80,128}` 那张窄白名单
与它无关。

0.32.3 的两张白名单（`scaled_dot_product_attention.cpp:749-754` / `:773-779`，与 0.32.4
逐字相同）：

| | 白名单 | 256 在内？ |
|---|---|---|
| full（`q_len>8`） | `{64,72,80,96,128,192,256}` + `(96,64)` + 512@NAX | 是 |
| vector（`q_len<=8`） | `{64,96,128,192,256,512}` + `(192,128)` + `(96,64)` | **是** |

decode 走完整条派发（0.32.3 `:837-906`，`E2` `:888-893` / `E3` `:894-899` / 终局 `:901-905`）：`E1` 否 → `has_fused_kernel` **通过**
（256 在 vector 白名单内；`q_len×gqa = 1×4 = 4 <= 32`，满足 `:795` 的限制）→
`output_logsumexp` 否 → hd≠512 → `E2` 需要 NAX（M4 是 `applegpu_g16g`，gen 16 < 17，不可达）→
`E3` 需要 `q_len>=2048`（decode 是 1）→ 终局 `q_len>8` 为假，走 else：
`hd == v_hd && hd == 192`？256≠192 → **`return false` = 用 fused**。

> **decode 不是缺口。** `clef-flash9b` 的文本 decode 走的是 fused vector kernel。

### 8.3 那它踩不踩别的？踩 —— 还是 `G5b`，还是 prefill，还是同一条

生产 SDPA 调用点：`mlx_vlm/models/qwen3_5/language.py:893` → `models/base.py:422`
→ `mx.fast.scaled_dot_product_attention(mask=...)`；mask 由 `base.py:263-277`
的 `create_attention_mask` 给：`N==1` → `None`（decode），否则 → **`"causal"` 字符串**
（prefill），即 `do_causal=true` 且 `q_len==k_len`，bf16。

所以 prefill 的分段和 jev 完全同形：

| 注册 8 例的 T（`runs/clef-attention-direction-20261112/RESULT.md:66`） | `T>=2048`？ | 派发 |
|---|---|---|
| 367 / 400 / 405 / 434 / 448 / 853 / 1873 | 否 | **unfused ← 缺口** |
| 3514 | 是 | fused（`E3` 逃逸） |

份额用**已有的** lane 分解，不新测（`runs/clef-attention-direction-20261112/RESULT.md:97-102`，
该轮同样 `device_runs: 0`，口径是「SDPA 归零」的 same-math 理想天花板占请求墙钟）：

| T | attention ms | 占墙钟 | 反解请求墙钟 | SDPA 天花板 | SDPA ms |
|---:|---:|---:|---:|---:|---:|
| 448 | 157.7 | 10.79% | 1461.5 | 0.13% | 1.90 |
| 853 | 323.6 | 12.41% | 2607.6 | 0.27% | 7.04 |
| 1873 | 748.7 | 13.62% | 5497.1 | 0.62% | 34.08 |
| 3514 | 1539.0 | 15.18% | 10138.3 | 1.18% | 119.6（**不是缺口**） |

四条短行（367/400/405/434）原表没列；按 SDPA∝T² 从 T=448 外推得
`1.27+1.52+1.55+1.78 = 6.12 ms`，墙钟各按 448 的 1461.5 ms 取上界（它们更短，所以这是放大分母）：

```
缺口上的 SDPA 总量 = 1.90 + 7.04 + 34.08 + 6.12 = 49.1 ms
套件总墙（8 例）   = 1461.5+2607.6+5497.1+10138.3+4×1461.5 = 25550.5 ms
套件上界           = 49.1 / 25550.5 = 0.19%
单请求最差（T=1873）=                              0.62%
```

**0.19% / 0.62% 都是「SDPA 变 0 ms」的读法。** 按第 94 轮在 bd256 上实测的最有利比值
（1.73×，省 42%）折算，现实读法是 **0.08% / 0.26%**。

### 8.4 顺带两条

- **GDN 不经过 MLX 的白名单。** `mlx_vlm/models/qwen3_5/gated_delta.py:109,540` 是
  `mx.fast.metal_kernel` 自带 MSL，不调 `mx.fast.gated_delta_update`，所以
  §2.3 的 `supported_gated_delta_shape` 对 clef 无效 —— 与 qwen-image21 不调
  `mx.quantized_matmul` 同形：**厂商白名单只对真的走进去的调用有意义。**
  （顺带：它的 `(Hk,Hv,Dk,Dv) = (16,32,128,128)` 即便走进去也在白名单内。）
- **「78.125% ANE share 的已交付目标」这个说法要收窄。** 78.125% 是 **MLP 中间列的
  ANE 份额**（`CLEF_ANE_INT8=8352`，9600/12288），与 attention 无关；而且
  `docs/PROGRESS.md:191-197` 写明它是 **opt-in 候选、不是 shipped default**
  （默认仍是 5632+1248 = 6880/12288 = 56.0%），注册 gate 因
  `protocol_contract.DATA_ROOT(m4)` 缺失 **NOT RUN**。所以它不是一条「已交付的
  78.125% 路径」，更不是一条 attention 路径。

### 8.5 判定

| 问题 | 答 |
|---|---|
| decode head_dim 是 72 吗 | **否，是 256**；72 是 vision tower，只在带图 prefill |
| 钉的 MLX 对它有内核吗 | **有**。0.32.3，256 在 full 与 vector **两张**白名单里 |
| 有「交付路径在走无内核 fallback」吗 | **没有** |
| 有缺口吗 | 有一条，和 jev 同一条：`G5b` 的 prefill 残余，`8<T<2048` |
| 份额 | 套件 **0.19%**（单请求最差 0.62%），现实读法 0.08% / 0.26% |

**远低于 1% → CLOSE，不上设备。**

**边界**：8.3 的四条短行是外推不是测量（已用放大分母的方式给上界）；
`clef-attention-direction` 本身是纸面轮，它的占用率 81.7%/65.2% 是模型假设
（该轮 `:124-126` 自己标注了）；M1 Pro 那个目标未单独核 venv，但它的 lock 同样钉 0.32.3，
而且模型相同、head_dim 相同。

### 8.6 产出的 recipe

本轮的可迁移教训已写成 `recipes/resolve-the-call-site-before-the-kernel-whitelist.md`
（verdict **ANTI**）：**厂商的内核白名单是对「一次调用」的谓词，不是对「一个模型」的谓词**，
所以一个脱离调用点的 config 字段根本无法与它比对。本轮三个疑似缺口 0 个成立
（§8.1 的 `vision_config` vs `text_config`、§3.1 的 qwen-image21 不调
`mx.quantized_matmul`、§8.4 的 clef GDN 不调 `mx.fast.gated_delta_update`），
三条失败形状各不相同，所以 recipe 给的是四问顺序：**哪个调用点 → 哪个子模块的字段 →
该调用点钉死了哪个 regime → 哪个版本（按 target 钉，不按机器）**，答完再查白名单。
