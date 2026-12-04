---
slug: clef-attention-direction-20261112
verdict: PROBE DESIGN DELIVERED（纸面，零设备）— 方向选定 = attention 投影路径；SDPA/K-V 布局/ANE 分担三条被成本模型或既有证据定价出局；未开 A/B：本机磁盘 15.6 GiB < issue 的 20 GiB 开测门，且两条 Metal 锁均被 sibling lane 的活跃 decompose 持有
gate: NOT_RUN（纸面轮，未加载模型、未跑注册 gate；注册 m4 gate 仍因 protocol_contract.DATA_ROOT 缺失不可跑）
device_runs: 0
metric_name: attention 段分解（ms / 8 层）与 same-math 天花板（占请求墙钟 %）
metric_direction: lower is better（天花板是收益上界，不是预测）
metric_level: L0（成本模型只用已归档测量做校准；本轮不产生新计时）
cell: clef-flash9b-4bit-m4-text-b1-4k
related: issue #318（第 46 轮）、issue #316 / PR #317（第 45 轮剖析）、issue #309（注册 8 例与 A/A 地板）、#299、qwen-image round 8 / round 25b
---

# 第 46 轮 — attention 的 bounded 方向：先给投影路径定价，再决定是否开 A/B

**本轮零设备、零源码改动。** 交付的是成本模型 + 探针设计；没有 before/after
timeline，因为按 issue 第 3 条，本机不适合测时只交这两样，不伪造"after"臂。

## 0. 一句话结论

按第 45 轮的两个实测锚点（T≈480 的 attention 179.6 ms、T≈1850 的 725.4 ms）反解，
**attention 的 4.04× 超线性几乎全部来自 SDPA，但 SDPA 在已注册的 ≤3514 token 工作负载里
只占该段的 3.5%→22.3%、占请求墙钟 0.4%→3.4%**。same-math 天花板为：

| 路径 | T=448 | T=853 | T=1873 | T=3514 |
|---|---:|---:|---:|---:|
| 投影路径（q/k/v/o）理想天花板 | 1.79% | 2.01% | 2.04% | 2.03% |
| SDPA 路径理想天花板 | 0.13% | 0.27% | 0.62% | 1.18% |

**方向选定 = attention 投影路径**（73–91% 的 attention 段，模型占用率 79–87% 的实测可达峰，
天花板 ~2.0% 墙钟），因为它是唯一在理想上界上达到 A/A 地板量级的 attention 杠杆；SDPA 路径
（"随 T 超线性"的那一段）在 ≤1873 时天花板 ≤0.62%，只有到 3514 才接近地板。
**但两者都不宽裕**：投影路径按"缺口只回收一半"计约 1.0% 墙钟，落在 0–511/512–1023 的
A/A 地板（1.87%/1.64%）之下；所以本轮的建议是**先用探针把 81.7% 这个占用率钉住**
（它是模型假设，不是测量），再决定是否花一个 A/B。若探针显示投影 GEMM-only 已在
≥90% 峰，attention 整条线按"先算天花板"关闭，下一杠杆应转 GDN（24 层、36–38% 墙钟，
约为 attention 的 2–3 倍）。

## 1. 为什么本轮不开测（不是"没时间"，是三条独立的停止条件同时成立）

采集于 **2026-11-12T08:10Z**（见 META.md）：

| 门 | issue/round-45 规则 | 实测 | 结论 |
|---|---|---|---|
| 磁盘 | ≥20 GiB 才开测 | **15.6 GiB free**（460 GiB 卷，97% used） | FAIL |
| swap | 起始 ≤3.5 GiB | **2.44 GiB used** / 3 GiB total | 边缘但单独不挡 |
| 内存 | 16 GiB 统一内存，模型 + 3.2 GB ANE 程序 | free 0.33 GiB + inactive 3.33 GiB | 不适合再起一条全模型 lane |
| Metal 锁 | 不得抢/碰别人的锁 | 两把锁都被 `clef-w1-extend` 的 `decompose_child.py`（PID 71900/71899，T=1024-2047 段）持有 | **不碰** |
| 红线 | 不碰别人的进程 | 同上有活跃测量进程 | 不干预 |

issue 的 fallback 条款（"若本机内存/磁盘不适合测，就只交成本模型 + 探针设计，不开测量"）
正好覆盖这一状态。本轮没有加载模型、没有排队等锁、没有删除任何缓存来凑 20 GiB
（第 45 轮为过门删过 regenerable 缓存，那是测量轮的必要动作，本轮复制它没有授权）。

## 2. 成本模型：两个实测锚点 + 一个可解释的残差

### 2.1 输入（全部来自已归档测量）

- **attention 段**：T=480（4 tiles）**179.6 ms**、T=1850（15 tiles）**725.4 ms**，
  8 层之和，fenced window 口径（`runs/clef-short-context-breakdown-20261112/RESULT.md`，PR #317）。
- **请求墙钟**：同一探针 natural 口径 **1552 / 5430 ms**。
- **形状**：hidden 4096，16 q heads，4 kv heads，head_dim 256，q_proj 出 8192
  （query+gate 各半），k/v 各 1024，o 4096；8 层 full attention（配置
  `clef-flash-4bit-b5adbe2/text_config`）。
- **可达 BF16 GEMM 峰**：同机同 MLX 0.32.3 实测 **3.609 TFLOP/s**
  （qwen-image round 8；本机分母，不是 datasheet）。本轮没有重测，探针必须重测。
- **注册 8 例的 token 数**（#309 普查）：367 / 400 / 405 / 434 / 448 / 853 / 1873 / 3514。

### 2.2 分解

投影 FLOPs/层 = `2·pad64(T)·4096·14336`；SDPA 全量 FLOPs/层 = `4·16·T²·256`
（因果核约做一半，两个口径都报）。投影随 padded 行数线性（512→1856，3.625×），
SDPA 随 T²（14.85×），非矩阵乘残差随 T 线性。

两个锚点、三个未知量（P、S、O）欠定，所以把 **T=480 的非矩阵乘残差 O 作为唯一自由参数**
（norms/RoPE/gate/pad/launch，8 层合计，默认 10 ms），S 由两个锚点的增长率解出：

```
S480 = (A1850 − 3.625·A480 − O·(3.854 − 3.625)) / (14.85 − 3.625)
```

**S 对 O 不敏感**（O=5/10/20 ms → S480 = 6.52/6.42/6.21 ms），因为第二锚点把二次项钉住了；
P 随 O 移动。中央假设 O=10 ms：

| 量 | 值 | 口径 |
|---|---:|---|
| 投影 P480 / P1850 | 163.2 / 591.5 ms | 8 层，fenced 重建（1850 复算 = 725.4，按构造吻合） |
| SDPA S480 / S1850 | 6.42 / 95.3 ms | 全量 FLOPs 口径，因果核实际约一半 |
| 非矩阵乘 O480 / O1850 | 10.0 / 38.5 ms | 假设线性 |
| 投影有效率 | **2.95 TFLOP/s = 81.7% 峰** | 79.3–86.9%（O=20–5 ms 括号） |
| SDPA 因果有效率 | **2.35 TFLOP/s = 65.2% 峰** | 64.2–67.3%（对 O 稳健） |

**自检**：用 480 的分解外推 1850 得 725.4 ms，与实测一致（模型的两个锚点被同一个解穿过，
所以这不是独立验证；独立验证只能靠第 3 个 T 点，见探针）。

### 2.3 注册长度的外推（模型，非测量）

| T | pad M | attention ms | 占墙钟 | 投影占段 | SDPA 占段 | 投影占用 | SDPA 占用 | 投影天花板 | SDPA 天花板 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 448 | 448 | 157.7 | 10.79% | 90.5% | 3.5% | 81.7% | 65.2% | 1.79% | 0.13% |
| 853 | 896 | 323.6 | 12.41% | 88.2% | 6.3% | 81.7% | 65.2% | 2.01% | 0.27% |
| 1873 | 1920 | 748.7 | 13.62% | 81.7% | 13.1% | 81.7% | 65.2% | 2.04% | 0.62% |
| 3514 | 3520 | 1539.0 | 15.18% | 72.9% | 22.3% | 81.7% | 65.2% | 2.03% | 1.18% |
| 480* | 512 | 179.6 | 11.57% | 90.9% | 3.6% | 81.7% | 65.2% | 1.93% | 0.14% |
| 1850* | 1856 | 725.4 | 13.36% | 81.5% | 13.1% | 81.7% | 65.2% | 2.00% | 0.61% |

\* 实测锚点；其余为同一模型外推。天花板 = `(1 − 占用率) × 该路径占墙钟`，即"同数学、
完美 kernel、softmax 免费"的绝对上界；按缺口只回收一半就是表值的一半。

![cost model](../../experiments/clef-attention-direction-20261112/cost_model.png)

*图 A：注册四档的 attention 组成（模型）；黑菱形是第 45 轮实测总时长，用来显示锚点贴合。
图 B：两条路径的理想/半理想天花板，横线是 #309 各 stratum 的 A/A 地板。*

**读法**：
- **投影路径的 ~2% 天花板在所有 T 上几乎持平**——它不随 T 增长，因为注意力份额和占用率
  两个因子互相抵消；
- **SDPA 的天花板随 T² 长**，但到注册最长的 3514 才 1.18%，在 2048-4096 stratum 的
  0.81% A/A 地板之上只有 ~0.4 pp 余量；
- 若按"缺口回收一半"计，投影 0.9–1.0%、SDPA 0.07–0.6%，**都低于 0–511/512–1023 的
  1.87%/1.64% 地板**，只在 2048-4096 档勉强可分辨。

### 2.4 这个模型最脆弱的地方

1. **常数占用率假设**：把 480 解出的 81.7%/65.2% 应用到所有 T。实际 M=448→3520 时
   GEMM 占用率会变（小 M 更差），第 3 个 T 点的探针就是为拆掉这个假设。
2. **O=10 ms 是选择，不是测量**；但它只移动投影占用率（79–87%），不动"SDPA≈65%"的结论。
3. **3.609 TFLOP/s 是别的目标/别的日期测的**；按 recipe 的规矩，探针必须在同一时段重测
   matched-M 的峰，否则分母会漂 9.5%（recipe 里有过先例）。
4. **4.04× 来自单条 lane 的单次窗口**（480/1850 各一次，没有 A/A 重复）；不过它是
   fenced 可相加分解的和，不是"收益÷收益"的反推，比 R6 那次的除法稳健。
5. **长端 n=1 且全是 inventory domain**（#309）：1873 和 3514 各只有 1 例。天花板数字
   对"长端是否代表生产"没有发言权。

## 3. 方向选择：为什么是投影路径，为什么不是另外三个

### 3.1 选定：attention 投影路径（q/k/v/o 的 decode + GEMM + pad/copy）

**机制**：投影路径占 attention 段的 73–91%，模型占用率只有 79–87%（O 括号），
说明每请求有 13–21% 的投影时间没有花在可达 MMA 峰上。可能的去向有三层，探针要分开：

1. **每次调用的 4-bit→FP16 decode**：q/o 各分两半、k/v 各一次，8 层合计
   **~0.94 GB FP16 写入 + ~0.235 GB packed 读 ≈ 1.17 GB/请求**，按本机 87–94 GB/s
   流式带宽约 **12.5–13.5 ms/请求**；当前它们在 GEMM 之前串行，q/o 只做了半宽重叠；
2. **pad/copy/launch**：4 次 pad + 6 次 decode + 6 次 GEMM + 2 次 lo→out copy / 层；
   pad 字节在 480 为 134 MB、3514 为 923 MB（8 层），launch ~16 次/层 = ~128 次/请求；
3. **MPP tile（BM=BN=BK=64）在小 M 的形状占用**：若 1、2 只占缺口的一小半，剩余就是
   GEMM 本身。

**候选菜单（探针按结果只选一个，单方向 A/B）**：
- **C1（decode 关键路径）**：把下一层 attention 投影的权重 decode 提前到本层 MLP 的
  ANE 等待窗口（权重不依赖激活，合法且 bit-exact），双层 buffer ≈234 MB；预期回收
  0.1–0.9% 墙钟（随 T 递减）。
- **C2（pad/launch/融合）**：q/k/v 合成一个 `[10240, 4096]` 宽 GEMM，一次 pad、一次
  decode、一次 launch；只省 1/2 的固定开销，预期 ≤0.3% 墙钟——**仅当探针显示 1 是主项
  时才有意义**。
- **C3（GEMM 形状）**：MPP 的 BM/BN/BK 模板扫描 + ragged-M，攻击 2.95→3.6 的 MMA 缺口；
  预期 0.5–1.1% 墙钟，但这是 kernel 工作，必须先过 op-level 2× 地板门才会开 e2e。

**falsifier（预先登记）**：
- F1：若探针的 **GEMM-only（权重预 decode）占用率 ≥90%**，且 decode+pad 只占投影路径
  <10%，则 C1/C2 全部出局、C3 也没有 >0.3% 的空间 → **attention 整条线关闭**。
- F2：若投影 full-path 占用率 ≥85%（即 O≈20 ms 那一端），理想天花板降到 ~1.4%，
  半理想 0.7% → 低于 0–511/512–1023 地板，只在 2048-4096 档可测 → 只在 owner
  明确只要长端收益时继续。
- F3：任一候选的 op-level 配对增益 < 该 stratum A/A 地板的 2× → 不花 e2e。

**预期收益（诚实的区间）**：理想 1.8–2.0% 墙钟，半理想 0.9–1.0%，C1 单独 0.1–0.9%，
C3 0.5–1.1%。**没有一个选项能在短端稳定越过 1.87% 地板**；这就是为什么本轮先交探针
而不是硬开 A/B。

### 3.2 SDPA 形状/K-V 布局：拆开看，一个被定价、一个被 API 直接关闭

- **K/V 布局**：MLX 0.32.3 的 `mx.fast.scaled_dot_product_attention` 原生支持 GQA，
  文档明写 *"For Grouped Query Attention and Multi-Query Attention, the k and v inputs
  should not be pre-tiled to match q"*。模型传的就是 `[B,4,T,256]` 未展开的 K/V，
  没有 4× 复制税。**k/v 布局方向关闭**（不是"没试"，是 API 契约已经保证）。
- **SDPA 形状**：模型用 `mask="causal"` 字符串进 fused kernel，q/k/v 都是
  `[B,H,T,256]` 的 transpose view（D 连续），没有 mask 物化，也没有 fallback 迹象。
  剩下的形状旋钮只有 query-block/head-group 拆分、`force_fused`、contiguity；这些是
  invocation 层同数学变体，天花板见上表：**0.13–1.18% 墙钟**。只有当 3514 的 SDPA
  实测占用率 ≤72%（本模型 65%）且 SDPA 占墙 ≥3% 时，才值得花一个 op-level 矩阵；
  即使完美也只回收 1.18%。**不选它作为本轮方向**——它正确回答了"为什么 4.04×"，
  但没有足够绝对值。

### 3.3 ANE 分担：被两条独立证据关闭

- **数值**：qwen-image round 25b 的 `to_v` ANE 切分在同一台 M4 上 PSNR **36.76 dB < 40**
  门，速度 −0.3%；机制是 FP16 conv 部分积 + BF16 求和直接进 SDPA，没有 norm/残差稀释。
  Clef 的 q_proj 输出同样直接进 q_norm/RoPE/SDPA，误差路径同形。
- **调度**：Clef 的 ANE 是 MLP 的**隐藏 lane**（每层 13.6–42.7 ms，GPU share 更长），
  给 attention 再加一个阻塞 predict 会在 16 GiB 主机上增加程序驻留（现 3.2 GB）和
  host 串行段；round 25b 实测每个额外 predict 的 host 开销 17–18 ms/call。
- **不 bounded**：要新建 Core ML 程序 + manifest + 质量门，不是单方向小改。

### 3.4 为什么不直接把方向转到 GDN

GDN 24 层占 36–38% 墙钟，是 attention 的 2.5–3 倍；`gdn.total` 的构成里
`in_proj_qkv`+`in_proj_z`+`out_proj` ≈ 663/676 ms（T=480，sibling lane 的 W 模式口径；
该口径对 `out_proj` 的 lazy 归属有歧义，见 round-45 §2），
同样是投影主导。若 owner 的目标是墙钟，GDN 的期望收益是 attention 的 2–3 倍。
本 issue 指定 attention，所以本轮仍交 attention 的方向与探针；GDN 只作为
"探针 F1 触发后"的下一站写进结论，不扩成本轮任务。

## 4. 探针设计（下一次有设备时照此执行，不改运行时源码）

### 4.1 目标与产物

用只读 twin 把 attention 段拆成互不相交的站点，四个注册长度各一个 fresh process，
产出 `attention_sites.json`（每站点中位/min/max/n、每 pass swapout、peak memory）+
一张 op-level 对照表。**探针不是验收**；它只决定 C1/C2/C3 选哪个或关闭。

### 4.2 站点与埋点（不改 `enginetailor/`、`targets/`）

在 `m4a012.create()` 之前 monkeypatch 三个入口，之后正常建 frontier：

1. `mx.fast.metal_kernel`：包返回的 callable，按 kernel name 记录耗时。可命中的名字：
   `m4_mpp_projection_lo`、`m4_mpp_projection_hi`、`m4_mpp_projection_single`、
   `g18_decode_bf16_values_half_transpose_rows`、`g07_pad_input_half`、
   `a14_mlp_handoff`、`a14_merge_mlp_tiles`。
2. `mx.fast.scaled_dot_product_attention`：记录 SDPA 调用（shape/heads/dtype/mask/
   force_fused），单独成站。
3. 模块包装：`layer.self_attn` 的 `q_norm`/`k_norm`/`rotary_emb`/`__call__` 包一层，
   分别记 `attn.q_norm`、`attn.k_norm`、`attn.rope`、`attn.gate_mul`、`attn.window`。

站点（8 个 attention 层累加，同时保留每层值）：
`pad`、`decode_q_lo/hi`、`gemm_q_lo/hi`、`q_norm`、`rope`、`decode_k`、`gemm_k`、
`k_norm`、`decode_v`、`gemm_v`、`sdpa`、`gate_mul`、`decode_o_lo/hi`、`gemm_o_lo/hi`、
`post_norm_residual`。

### 4.3 模式与顺序

沿用第 45 轮的四模式对称序 `P W A S S A W P`：

- **P 生产**：不挂钩子，取真实墙钟；
- **W 钩子对照**：挂钩子但不 eval，给钩子本身定价；
- **A 仅 ANE**：只包 `ane.Async`（本探针可省略，因为 attention 不碰 ANE）；
- **S 串行化**：每个站点 `mx.eval`，站点时长可相加；用 `S−P` 作为重叠的独立行，
  不摊进任何桶。

每 T 一个 fresh process；T ∈ {448, 853, 1873, 3514}（注册 8 例的四个长度代表），
可选加 480 做第 45 轮连续性锚。每站点 5 pass，取中位；pass 内 swapout 增长
>1024 页则丢弃重跑一次（第 45 轮规则）。

### 4.4 三个必须同时拿到的分母

1. **可达 GEMM 峰**：`x @ w.T`，BF16，M ∈ {448, 896, 1920, 3520}，K=N=4096，
   同一时段、同一锁内，5 次取 max；与 3.609 的差异 >5% 时以本轮为准。
2. **GEMM-only（预 decode）**：每层先把 q/k/v/o 的 FP16 权重 decode 并 `mx.eval` 一次，
   再单独计 GEMM；一层一释放（峰值不超 +150 MB），得到"decode 不在关键路径"的占用率。
   与 full-path 的差 = decode+pad+copy 的可回收量。
3. **SDPA-only 微基准**：真实 shape 的 q/k/v（沿用运行时激活或同 shape 随机 BF16），
   同数学变体：contiguous/transposed K/V、`force_fused=True/False`、query-block 2/4、
   head-group 4。每变体与 stock 比 max|Δ|（期望 0 或 ~1e-3）并记录耗时。

### 4.5 预先登记的判定规则

| 条件（在 1873 与 3514 上同时看） | 结论 | 下一步 |
|---|---|---|
| GEMM-only 占用 ≥90% 峰，且 decode+pad <10% 投影路径 | attention 关闭 | 写进 EXPERIENCE，转 GDN |
| GEMM-only ≥90%，但 full-path ≤83% | decode/串行是缺口 | C1 单方向 A/B（预期 0.1–0.9%） |
| GEMM-only ≤85%，M=448/896 明显低于 M=1920/3520 | 小 M tile 是缺口 | C3 op-level tile 扫描，过 2× 地板再 e2e |
| SDPA 占用 ≤72% 且 SDPA 占墙 ≥3%（仅 3514） | SDPA 可作为第二方向 | 先 op-level 形状矩阵，不直接写 kernel |
| 任一候选 op-level 增益 <2× stratum A/A 地板 | 不花 e2e | 记录为 ANTI |

### 4.6 资源与纪律

- 开测门：磁盘 ≥20 GiB、swap used ≤3.5 GiB、无锁持有者；任一不满足就等或放弃，
  不删别人的缓存。
- 双锁 `orchestrate.lock_run`，canonical sorted blocking acquisition，
  `--acquire-timeout=3600`；不持第二把等第一把。
- 每 pass 记录 `swapout delta`、`mx.get_peak_memory()`、start/end swap ledger；
  红线 swap>8 GB 立即停。
- 不开 xctrace/Instruments（磁盘与时间预算不允许写大 trace）；用站点计时即可。
- 探针源码进 `experiments/<probe-slug>/`，receipt 进 `runs/<probe-slug>/`；
  运行时零 diff（`git diff -- enginetailor targets` 为空）。

## 5. 若探针通过：单方向 A/B 的设计（本轮不执行）

- **候选**：探针选中的 C1/C2/C3 之一，env 开关默认 0（回滚 = 当前已安装路径，
  不是手写 baseline）；只改 `enginetailor/models/clef_flash/m4a012.py` 一个模块。
- **臂**：8 例注册 suite × 2 臂 × fresh process，ABBA 反序；主判据为 1873/3514
  两例的配对中位，0–511 的 4 例作护栏；5 repeat/臂。
- **parity**：注册 gate（当前因 DATA_ROOT 缺失不可跑，需 owner 恢复）+ 语义复核；
  另加 op-level max|Δ| 与负对照（corrupt 输出必须被拒）。
- **swap**：每臂前后 swap ledger，臂内增长 >8 GB 停；A/A 同窗口先跑，报告地板。
- **before/after 双轴 timeline**：两行（stock / candidate），x = 请求相位或层索引，
  y = ms；每行再分 GPU 关键路径与 ANE lane；attention 子段（proj/SDPA/norm）着色；
  同窗口、同 T、同顺序、5 repeat 中位。若任一项缺失，不画。

## 6. 本轮没有做什么（边界）

- 没有加载模型、没有跑 gate、没有开 Metal 锁、没有动 sibling lane 的进程/锁；
- 没有 before/after timeline（无 after 臂；伪造一个会给 owner 假信号）；
- 没有重测 3.609 TFLOP/s 峰、没有重测 SDPA 单独耗时——它们是探针的首要动作；
- 没有改 `enginetailor/`、`targets/`、judge、oracle 或 suite；成本模型只在 CPU 上跑；
- 长端 n=1/单 domain 的结论边界沿用 #309，不把它读成"生产长上下文"。

## 7. 复现

```bash
# CPU only, no device, no model load
python3 experiments/clef-attention-direction-20261112/cost_model.py
python3 experiments/clef-attention-direction-20261112/render_cost_model.py
# -> cost_model.json / cost_model.png in the same directory
```

## 8. 引用的技能、recipe 与证据

- skills: `enginetailor-measurement-design`（cells/timed unit/admission power）、
  `enginetailor-profiling`（先命名瓶颈再改 kernel；峰必须实测）、
  `enginetailor-hillclimb`（先冻结预测，再花候选）。
- recipes: `attention-effective-tflops-prices-the-kernel-route`（用实测峰给 SDPA 路线定价）、
  `measure-component-ceiling-before-optimizing`（先算天花板；第 45 轮已记录其反推失败、
  实测纠正的实例）、`ane-offload-marginal-trade-and-engine-contention`（ANE 卸载的 host/
  争用税）。
- 证据：PR #317 / `runs/clef-short-context-breakdown-20261112/RESULT.md`（第 45 轮锚点）、
  #309 / `runs/clef-length-domain-suite-20261111/RESULT.md`（8 例 token 数与 A/A 地板）、
  #299（attention 层未进逐层探针的原因）、qwen-image round 8（3.609 TFLOP/s 峰与
  SDPA 定价）、qwen-image round 25b（ANE attention 的 parity/速度双失败）。
