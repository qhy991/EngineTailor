---
slug: qwen-image21-round25-ane-attn-20261109
title: Round 25（#242）— attention/token 切分上 ANE 三条路全部证伪，机制查明（ANE 速率随程序权重体积下降），shipped 6656 已最优
verdict: STOP（Phase A / token 切 / Phase C 三路全负；megakernel ≤1.76% 与 task-scheduling 0% 不实现；ane-install 按进程摊销 −14.7% 保留为工作流级收益）
summary: 实现线（owner 指定的本地 Claude 会话）实测：ANE 有效速率随 Core ML 程序权重体积下降（6.13→5.36→3.85 TMAC/s）、不随 token 摊薄（4× token 仅 +6.3%）、activation×activation 掉到 0.89、带宽税几乎全由 ANE 承担。Phase A（to_out 头组切分）实现正确但 +8.6% FAIL；token 切分 +50.8% 慢于列切（e2e +4.0%）STOP；Phase C 整头 attention 探针一度指向 −9%，实现后三个头数全部回归（最好 +11.1%）STOP——块内第二程序争用（0.55×）与阻塞式 host predict 是探针看不到的组合性质。shipped INT8 6656 列切已是最优点。归档：apxinf-metal#65 只含探针与文档（无运行时改动）；Phase A/C 两份实现作为 routine reject 以 diff 形式存本归档的 `experiments/`，五臂 receipt 与每步耗时序列同在那里。
issue: https://github.com/qhy991/EngineTailor/issues/242
---

# Round 25 — attention → ANE：Phase A（`to_out` 头组切分）实现正确但 e2e +8.6%；Phase C（整头）实现后全头数回归；token 切分证伪；机制查明 → 三路全 STOP，shipped 6656 已最优

Issue: https://github.com/qhy991/EngineTailor/issues/242（owner 定稿结论见 [apxinf-metal#65](https://github.com/qhy991/apxinf-metal/pull/65) / [issue 评论 2026-11-09T06:53Z](https://github.com/qhy991/EngineTailor/issues/242#issuecomment-6734148966)）
Target：`qwen-image21-m4-mlx-affine-q4-mixed-bf16-t2i-dual-v1`（Qwen-Image 2.1 / MLX affine q4 / BF16 mixed / Mac mini M4 16 GB）
Engine tip：`a6f2312b`（apxinf-metal，round-23 ANE MLP 列切分 #56 合并 + 默认开翻转 #57 + 两条 H2 归因实验提交之上）；round 实现分支随后合入 apxinf-metal#65

**本轮分工（owner 指定，2026-11-09T00:53Z）**：实现线唯一 = 本地 Claude（claude-opus-5.5/sorux）会话（tmux `ane-opus`），按 Owner 批准的 **Phase A（to_out 头组切分）→ Phase C（整头含 softmax·AV）** 推进、跳过 B；Open-Cake（本线）**只做归档/文档**——不启动测量、不抢 Metal 锁（双线会互相污染，先前多轮已确认）。本目录即该分工下本线的归档交付；全部测量数字转引实现线在 issue #242 发布的结果（逐条链接见 §14）。

**状态：round 完成。** 三个方向全部收档，机制查明，shipped 配置确认已是本机最优点且现在知道为什么。

---

## 0. 总结论（owner 定稿）

| 方向 | 最好点 | 判据 | 结论 |
|---|---:|---|---|
| Phase A：`to_out` 头组列切 | +8.6% | ≥2% 改善 | **STOP** |
| token 切（整 token 搬 12288 行） | +4.0% | ≥5% 改善 | **STOP** |
| Phase C：整头 attention | **+11.1%** | ≥5% 改善 | **STOP** |
| megakernel（持久 kernel + 设备端队列） | 上限 **1.76%** | ≥5% | **不实现** |
| task scheduling（4 图交叠） | **0%** | — | **不实现** |
| `ane-install` 按进程摊销 | **−14.7%** | — | **保留（工作流级，非引擎优化）** |

一句话机制（本轮核心，全部实测）：**ANE 的有效速率不是常数——它随 Core ML 程序的权重体积下降，且不随 token 数摊薄。** 这一条解释了 token 切分的证伪、第 25 轮份额扫描的反常、以及 shipped 6656 为何恰好是最优点。同一组探针还推翻过实现线自己对 Phase C 的否定预测（探针 2.94 TMAC/s 指向 −9%），而最终集成实测仍以 +11.1% 收档——「探针量的是程序，组合的性质它原则上观测不到」是本轮最贵的一条教训（§8.3、§15）。

512²、30 步（step cache 跳过 10/40）、32 block ⇒ 每次渲染 **960 次 block call**；下表每条腿 = 记录总量 ÷ 960。

---

## 1. 设计更正（owner，2026-11-08T23:15Z，全文在 issue #242）

### 1a. 更正后的维度

| | value | source |
|---|---:|---|
| DIM | **4096** | `weights.rs:11` |
| HEADS | 32 | `weights.rs:12` |
| HEAD_DIM | 128 | `weights.rs:13` |
| BLOCKS | 32 | `weights.rs:14` |
| MLP | 12288 | `weights.rs:15` |
| TILE | 1152 | `ane.rs` |

`Block` 是四个独立 `Q4` 投影 `to_q/to_k/to_v/to_out`，各 **4096×4096**，无 fused qkv。512² 时 token 数恰为一个 TILE：T=1152（1024 图像 + 128 文本）。

### 1b. 权重量与驻留（Core ML 程序持 FP16）

一个投影在 ANE 份额 s 下每块花 `s × 4096 × 4096 × 2 B` = `s × 33.55 MB`，32 块：单投影 25%/50%/100% = 0.27/0.54/1.07 GB；四份全搬 = 1.07/2.15/4.29 GB。叠在 shipped INT8 MLP base（2.94 GB）上：+25% attn = 4.01 GB、+50% = 5.09 GB、+100% = 7.24 GB。16 GB 机器的悬崖是**实测的**：6.38 GB clean、7.12 GB clean @5.7% spread、7.88 GB thrashed（median step 3353→12684 ms，1.87 M swapouts）——悬崖在 **7.12–7.88 GB**。结论：建在 INT8 base 上，FP16 全 MLP（≈9.7 GB）放不下。

### 1c. 前提更正——「ANE 富余 18 s」是读数标签错误

round-25 表里的 `wait=51.45 s` 被标成「GPU 腿」是错的。`dit.rs` 在 predict 循环**之前**、阻塞于 `feed` 之后记录 `wait`，而 `feed` 在流上先于 GPU 的 MLP 份额提交——单条顺序流上 `feed` 先退。所以 `wait` 里**完全没有 MLP**：phase A（≈51–61 ms/call）= attention + 两个 norm + feed transform，**ANE 全程空闲**；phase B（≈28–34 ms/call）= ANE 的 MLP 份额 ‖ GPU 自己的 MLP 份额（隐藏）。富余的是 phase A 墙钟里的 ANE **占用**，不是 ANE 速率；而 phase A 是 denoise 的 ~60%，是硬下限——只有搬 attention 数学可以碰它。

### 1d. 可表达的切分——brief 第二步（列切分+相加）数学上不成立

MLP 列切能相加，是因为切分轴被 `out` **收缩掉**、SwiGLU 逐行 elementwise。attention 的 q/k/v/o 输出列若切，disjoint 输出必须**拼接**不是相加（`k_chunks` 存在正是因为输出轴切分要拼接）。三个能相加的选项：

| option | ANE 拥有 | 相加？ | 需 ANE sdpa？ | attention MAC 覆盖 |
|---|---|---|---|---:|
| **A. `to_out` 头组切分** | `o[:, g] × W_out[g, :]` → 部分 `attention` | 是，进残差 | 否 | 19.3 G（22%） |
| **B. q/k/v 收缩轴切分** | `x[:, k:] × W[k:, :]`（q,k,v 各一） | 是，但在 sdpa **之前** | 否 | 58.0 G（66%） |
| **C. 整头切分** | q,k,v,norm,rope,sdpa,`W_out` 行 [h,32) | 是，进残差 | **是** | 88.2 G（100%） |

B 被跳过（同步落 attention 中间、回传 3×T×DIM = 28.3 MB/call）；owner 指定 **A → C**。

### 1e. brief 的一条约束达不到

「同一程序，同一 predict，不增加调用次数」A/B/C 都做不到：MLP 程序的输入由 `residual_norm(x, attention, …)` 产出，依赖 attention 份额的结果，所以 attention 需要**自己的 predict**（每块 2 次）。这是真实成本，是可能吃掉小份额投影的主因。

### 1f. 门控与回滚（owner 要求，实现均已落实）

- `APXINF_QWEN_IMAGE_ANE=0` 仍整体关闭；新增 `APXINF_QWEN_IMAGE_ANE_ATTN_HEADS`（0=关=回滚）；内存门把新程序算进去；**manifest 键含 attention 份额**（A47 教训：命中缓存的档必须是被问的那个档，新份额首建打 `source=compile hits=0`）。

### 1g. 测量计划（owner 预注册）

基线 = **shipped INT8 ANE build**（非 GPU-only）。① 512²：e2e、`wait`/`convert`/`predict`、峰值 RSS、swap、per-step spread（不可省）。② 质量：A007 四例（含中文海报）对当前 ANE 版、同二进制同 seed 配对——「不再更差」测试（当前 ANE 版两张海报 artifacts 已 FAIL）。③ 先做单块正确性检查（ANE 全拿时求和须与 GPU-only 在 FP16 容差内一致——抓「拼接 vs 求和」错误的那道测试）。

---

## 2. Phase A 实现（实现线，随 apxinf-metal#65 合入；本目录 `attn_phase_a.diff` 为判定时刻的未提交 capture）

实现线 worktree：`/Users/haiyan-mini/Agent4Kernel/apxinf-wt/ane-opus-5-5`，base `a6f2312b`（判定时刻 diff：3 文件 +314/−21）：

- `ane.rs`：`APXINF_QWEN_IMAGE_ANE_ATTN_HEADS` 解析校验（`valid_attn_split`：整头、GPU 至少留 1 头——其 gemm 还要为 SwiGLU 解 packed gate/up）；`attn_program` = 每块一个 FP16 1×1 conv，只吃 ANE 尾部收缩列，**无 r/s 缩放**（复刻 GPU 算术）；独立 manifest `ATTN_RECIPE="qwen-image21/attn-out-heads/v1"` 含 `attn_heads`/`attn_cols`；`Programs` 加第二模型向量 + `predict_attn`；install 日志打 `attn_programs=`；分区单测 `the_attention_shares_partition_to_outs_contraction`（列 pin 而非像素推断）。
- `dit.rs`：attention 末尾——`o` 切片 → pad → transpose → FP16 → `async_eval`（先于 GPU 份额提交）；GPU 算前导列；ANE 份额回来后 cast 回 BF16 与 GPU 结果**相加**；新增 `attn_wait`/`attn_predict` 计时。
- `mod.rs`：`attn_split_refusal` 接进准入路径；声明行；timing 行扩展。

回滚（份额=0）= GPU 全量、无第二程序、无第二 predict，已证 byte-identical。

## 3. Phase A 测量（实现线，512² composition-en seed 42；本线未测）

| 臂 | generate | denoise | attn_wait | attn_predict | MLP wait | MLP predict | 峰值 RSS |
|---|---:|---:|---:|---:|---:|---:|---:|
| 关份额（对照） | **91.80 s** | 86.42 | – | – | 62.25 | 24.25 | 2.65 GB |
| 8/32 头 | **99.66 s** | 92.30 | 49.31 | **3.57** | 12.45 | 24.91 | 2.87 GB |

程序增量 +0.25 GB（预估 0.27 GB），内存不是瓶颈。

## 4. 为什么 Phase A 变慢：ANE 那 3.57 s **没有东西可以藏**

两臂等待段相加 `49.31 + 12.45 = 61.76 s` vs 对照 `62.25 s`——**GPU 侧时间一点没少**；`attn_predict` 3.57 s 净增，外加 ~4.3 s 同步搬运（~4.5 ms/call）。结构性原因：MLP 路赚是因为 ANE 预测的同时 GPU 在算自己的 MLP 份额（真重叠）；attention 路上与 ANE 预测同时排队的只有 `to_out` 小块 gemm，GPU 算完**干等**，且 `residual_norm` 必须等两份相加。放大因素：**回传 `[DIM, TILE]` = 9.4 MB 与份额无关**（8 头也只承担 22% 的 attention 乘加）——0.41 GMAC/MB，传输受限（8 头实测 1.3 TMAC/s = MLP 程序一半）。质量四例中 composition-en 对照 PSNR **51.09 dB**、hottest **3.17**、Δ≥32 **0.0000%**——求和而非拼接的直接证据（取错列或拼接也会出图，但不会只停在 FP16 conv 与 BF16 gemm 的舍入距离上）；spread 对照 0.99% / 8 头 3.28%，无 stall。**判定：FAIL（质量无问题，e2e +8.6% 反向）；不调参，代码留开关后默认 0。**

---

## 5. sdpa 探针与 Phase C 上界（实现线，2026-11-09T02:03Z）

动手整合前强制探针（`sdpa_probe`，程序只含 `matmul → mul → softmax → matmul`，q/k/v 主机喂入 `[head, token, channel]`，T=1152、HEAD_DIM=128、`ComputeUnits::All`、3 warmup + 中位 20）：

| 程序 | MACs | 中位 | TMAC/s | 落点 |
|---|---:|---:|---:|---|
| sdpa h=8 | 2.72 G | 3.053 ms | **0.89** | matmul/mul/softmax/matmul **全 ANE** |
| sdpa h=16 | 5.44 G | 6.078 ms | **0.89** | 同上 |
| FP16 投影 cols=1024 | 4.83 G | 1.674 ms | **2.89** | conv ANE |
| FP16 投影 cols=2048 | 9.66 G | 3.059 ms | **3.16** | conv ANE |

- **无静默 CPU 回落**（placement API 逐算子确认 ANE；`warm_cpu` 28–31% ≪ 50% 告警线）。
- sdpa 边际速率 (6.078−3.053)/2.72 = **0.90 TMAC/s**——真实吞吐不是固定开销。投影边际 **3.49 TMAC/s**、固定 0.29 ms——同时证明 Phase A 的 1.3 TMAC/s 是**搬运/开销受限**，不是 ANE conv 能力上限。
- **机制**：ANE 吞吐来自常量权重预排布进 MAC 阵列；两操作数都是 activation 时前提不成立，掉到 conv 的 1/4。不是算子不支持。
- 数值 gotcha：第一版 `v=0.01` 全 0——softmax 权重 8.68e-4 × 0.01 = 8.68e-6 落进 **FP16 次正规数**被 flush；`v=1.0` 后逐级自检全对（上表为改正后重测）。

**Phase C 按字面判据（探针 <2 TMAC/s ⇒ STOP）FAIL**，但前提站不住：sdpa 只占整头 attention 12.3%，混合 2.57 TMAC/s > 2，纸面 −8%（h=13）——区间由未验证量张开。剩最后一个未知数：conv 输出 `[1, h·128, 1, T]` ↔ matmul 要 `[h, T, 128]`，每 call 四次布局变换、ProgramBuilder 无 reshape/transpose。owner 裁决：不停也不直接实现，先把这两个算子加进 builder 在探针里量。

## 6. 机制表（本轮核心，全部实测；owner 定稿 §1）

### 6a. 速率随权重体积下降

固定 tokens=1152、shipped INT8 配方形状，只改行数：

| rows | 权重 | MACs | 中位 | **TMAC/s** |
|---:|---:|---:|---:|---:|
| 2816 | 35 MB | 39.86 G | 6.498 ms | **6.13** |
| 6656（shipped） | 82 MB | 94.22 G | 17.579 ms | **5.36** |
| 8192 | — | 115.96 G | 43.246 ms† | 2.68† |
| 12288 | 151 MB | 173.95 G | 45.225 ms | **3.85** |

† FP16 配方，仅示曲线同向。权重 ×4.3 ⇒ 速率 −37%。

### 6b. 速率**不**随 token 摊薄（证伪「batch 会更快」）

shipped 同构形状（rows=6656）：1152/2304/4608 tokens = 19.230/37.032/72.345 ms = **4.90/5.09/5.21 TMAC/s**——4× token 仅 +6.3%；拟合**边际 5.32 TMAC/s、固定仅 1.53 ms/call**（三点吻合 0.3% 内）。两条合起来给出机制：ANE 局部内存装不下 82 MB 程序，内部按 token 分块、**每块重流一遍权重**——权重流量随 token 同比涨。

### 6c. activation×activation 再掉数倍

sdpa 0.89 TMAC/s vs 同体积 conv 5.36（§5 表）——前提不成立，不是不支持。

### 6d. 带宽税不对称

GPU 打满 ⇒ ANE −21%（19.42→23.45 ms）；反向 ANE 满载 ⇒ GPU 仅 +0.5%（负载臂 137.93 s vs 不受扰对照 137.2 s）。**争用几乎全由 ANE 承担。**

### 6e.【Phase C 实测后新增】同一 block 内两个 Core ML 程序互相争用

Phase C 把第二个程序放进同一 block 依赖链后：头程序速率 空载探针 1.88 → 实跑 **1.04 TMAC/s（×0.55）**。直接证据：`predict`（MLP 程序，Phase C 没碰它）28.19 → 28.45 → 31.37 ms，**h=8 时慢 11.3%**。单程序探针原则上观测不到。

### 6f.【Phase C 实测后新增】host 串行的 Engine 时间会夺走关键路径

每次 `predict` 都是**阻塞式 host 调用**：h=4 时 host 每 block 在 Engine 上花 25.97 ms、h=8 时 34.61 ms——一旦超过 GPU 队列剩余量，**关键路径从 GPU 变成 host**，从 GPU 摘活等于摘空转时间。

## 7. token 切分：上界 −46% → 实测 +50.8% → e2e +4.0% → STOP

中途 pivot（2026-11-09T02:17Z）：MLP 是 token-local，按 token 切**不需要交换 K/V、不加屏障**，且传输随份额**缩小**（feed/回传按份额缩，不再恒 9.4 MB）。按当时两腿速率（ANE 2.83 / GPU 2.97 TMAC/s）解平衡 f=0.735，纸面 denoise −50% / generate **−46%**。

实测（同一探针、同一配方、**同样 94.22 G MACs**，只改程序形状）：

| 切法 | 形状 | 中位 | TMAC/s |
|---|---|---:|---:|
| **按列切（现状）** | rows=6656 × tokens=1152 | **17.579 ms** | **5.36** |
| **按 token 切** | rows=12288 × tokens=624 | **26.514 ms** | **3.55** |

**+50.8%**（FP16 对照 +50.3%，两配方一致）。原因：token 切逼 ANE 常驻**全部** 12288 行、只算部分 token——权重流量不随 token 降、算力降，掉到曲线最差档（6a）；6b 证明多给 token 也救不回；6d 是第二个独立理由。e2e（实测拟合）+4.0%（原按对调行数误报 +6.9%，已更正），判据 ≥5% 改善，**符号都不对。STOP，不实现**。（−46% 上界所依赖的「ANE 速率与形状无关」假设被 6a/6b 证伪，作废。）

**行数归属更正**（owner，2026-11-09T03:15Z）：`ANE_ROWS()=6656`（94.22 G @ 3.34 TMAC/s）、`GPU_ROWS()=5632`（79.73 G ≥2.83）——早前汇报两者对调；探针按 rows=6656 实测故机制表不受影响，结论全部不变。

## 8. Phase C（整头 attention）：探针反转 → 实现 → 全头数回归 STOP

### 8.1 探针阶段（2026-11-09T02:30–03:33Z）

builder 加上 `reshape`/`transpose` 后整头探针（4 conv + 2 matmul + softmax + 3 reshape + 3 transpose）：

| heads | MACs | 中位 | TMAC/s | 落点 | warm_cpu |
|---:|---:|---:|---:|---|---:|
| 8 | 22.05 G | 7.678 ms | **2.87** | 16 算子全 ANE | 19% |
| 12 | 33.07 G | 11.451 ms | **2.89** | 全 ANE | 15% |
| 16 | 44.09 G | 14.999 ms | **2.94** | 全 ANE | 12% |

两个意外：**reshape/transpose 不花钱**（整头 14.999 ms < 分开量 16.03 ms——编译器折叠布局变换，上轮担心的 >7 ms/call 实为负成本）；**无权重体积降速**（2.87→2.94 微升）。按此投影 **h=13 → −9.0%**（含 Phase A 实测 4.5 ms/call 编组），驻留 +1.74 GB ≈ 4.4 GB，悬崖之下。v2 草稿据此**建议实现**。

### 8.2 实现阶段（2026-11-09T05:06–05:42Z）

动手前强制探针 `phase_c`（57 算子，逐算子复刻真实形状：3 投影 conv → RMSNorm(`reduce_mean`+`rsqrt`) → RoPE（偶/奇置换 + cos/sin 广播乘加 + concat）→ 文本 K/V concat → masked softmax → AV → `to_out` conv）——真实程序比 `whole_head` 慢 36%，但仍指向值得实现（feed 是 modulated norm，在任何 attention 工作之前存在，与 Phase A 不同，真重叠）。实现跑通、数值对（§8.4），然后：

| ms/call | h=0 | h=4 | h=8 | h=16 |
|---|---:|---:|---:|---:|
| `wait`（GPU，阻塞等 MLP feed） | 61.44 | 45.48 | 42.51 | 149.07 |
| `attn_wait`（阻塞等头 feed） | 0 | 12.37 | 10.13 | 12.01 |
| `predict`（MLP 程序） | 28.19 | 28.45 | 31.37 | 125.10 |
| `attn_predict`（头程序） | 0 | 13.60 | 24.48 | 149.58 |
| `convert` | 0.67 | 0.66 | 0.62 | 0.43 |
| **合计/call** | **90.29** | **100.56** | **109.11** | **436.18** |
| 每步中位 (ms) | 3031.9 | 3368.5 | 3662.6 | 14351.2 |
| **vs 对照（每步中位）** | — | **+11.1%** | **+20.8%** | **+373%** |
| step spread | 1.00% | 12.19% | 6.03% | 21.10% |
| 驻留 (GiB) | 2.94 | 3.44 | 3.94 | 4.94 |
| swapouts | 50 740 | 80 224 | 295 454 | **3 179 813** |

按腿分组读边际交易：

| | h=0 | h=4 | h=8 | 每头边际 |
|---|---:|---:|---:|---:|
| GPU 阻塞（`wait`+`attn_wait`） | 61.44 | 57.85 | 52.64 | **−0.90 → −1.30 ms** |
| Engine（`predict`+`attn_predict`） | 28.19 | 42.05 | 55.85 | **+3.47 → +3.45 ms** |

**搬一个头：Engine 掏 3.46 ms，GPU 还 1.1 ms，3:1 为负且全扫描平坦**——没有能翻号的 h（h=13/15 不必再跑）。回收端本身有损：一头 2.831 GMAC 按 GPU 实测应值 1.5–1.8 ms，实际只还 1.1 ms——**摘掉的算力约三分之一本来就在重叠别的东西**。硬墙：每头 4 个 FP16 投影 = 128 MiB/头，h=16 驻留 4.94 GiB + 3.18 M swapouts，**在 16 GB 机器上与速率结论无关地不可用**。按 owner 判据（≥5% 且质量不劣 ⇒ 合并候选；否则 STOP）速度支已判死，**质量四例未跑**（判据合取）。

### 8.3 为什么探针指错方向（进 recipe 的一条）

探针把真实程序测到 1.88 TMAC/s、预测 −9%——它量的是**空载 Engine、block 里只有一个程序**。6e（块内第二程序争用，×0.55）与 6f（阻塞式 host predict 夺走关键路径）都是**组合的性质，不是程序的性质**，在那个设置里原则上观测不到。**探针没测错程序，它回答的是另一个问题。**

### 8.4 实现是正确的（给时间定罪，不给实现定罪）

h=4/h=8 出图对照：mean|d| = 0.232/0.205（满 255）、max 22/29，FP16 舍入量级；**开关归 0 时构建的图与它之前的对照 byte-identical**（92.79 s vs 93.67 s）；块内记账与每步中位在 h=4/h=8 吻合 0.3 个百分点内（+11.37% vs +11.1%、+20.84% vs +20.8%）——回归发生在 DiT block 内部而非其周围。shipped 路径一点没动。

## 9. megakernel：上限 1.76%，不实现（实现线探针 `qimage_gpu_roles.rs`）

**可及峰值更正**：4096³ 方阵 matmul BF16/F16 均 ≈38.9 ms = **1.77 TMAC/s**（两 dtype 持平，无 dtype 余量）——这是本机 dense GEMM 天花板。每 dispatch 下限 2.1 µs × 每 step ≈1664 次 = 3.49 ms = **0.12%**。块内逐段按实测速率折算：孤立算子合计 **102.76 ms 比真实 block（90.29 ms）还慢 12%**——`struct Fused` 那 7 个融合 kernel 已把 norm/SiLU/add/rope 吃进 GEMM 内部，「compute-bound vs memory-bound」在当前实现里**没有可拆余量**。

| 可省项 | 量 | 占比 |
|---|---:|---:|
| dispatch 间隙 | 3.49 ms/step | **0.12%** |
| `dense()`→quantized_matmul | 0.39 ms/block | **0.43%** |
| 6 处未融合 cast（ANE 交界） | 1.09 ms/block | **1.21%** |
| **合计上限** | | **≤1.76%** |

三条 STOP 理由：launch 开销本来就接近零；寄存器/threadgroup 级融合已经做完（孤立慢 12% 是直接证据）；GEMM 段已在峰值的 88–94%，没有 ALU 空隙可藏访存——要拿剩下的得写出比 MLX 更快的 Q4 GEMM，而 MLX 已贴方阵峰值。实现成本（手写持久 kernel + 设备端队列 + Q4 GEMM/sdpa/rope 全自己实现）对 ≤1.76% 收益、判据 5%——**不做**。另更正：早前「182.4 G/61.44 ms = 2.97 TMAC/s」系错数（MAC 实为 167.97 G、窗口是整个 call 的 90.29 ms），更正后块速率 1.86 TMAC/s 与峰值自洽。

## 10. task scheduling（4 图交叠）：0%，不实现

GPU 671.9 G @ 1.86 = 361.2 ms / 4 call；ANE 376.9 G @ 3.34 = 112.8 ms。makespan = max = 361.2 ms = 90.3 ms/call，**与今天一模一样**——GPU 是瓶颈，4 张图就是 4× GPU 工作量，跨请求交叠不减少它。ANE 那 68.8% 的 wall 空闲也填不进去：挪行数到 ANE（12288 行 @≈1.90 TMAC/s 含争用税）独吞全部 MLP 需 91.6 ms > 90.29；且 6f 给了第二个独立理由——那 68.8% 是 wall 口径的空闲，不是阻塞式 host 循环能填的空闲。**跨请求唯一已实测的收益是 §12 的装载摊销。**

## 11. 编组优化：0.7%，不做实现

shipped 路径对账：`wait` 58.978 + `convert` 0.639 + `predict` 27.066 = 86.683 s vs `denoise_loop` 86.707 s——**没有未计量的编组时间**，`copies=0`；主机侧编组就是 convert 的 0.639 s = 0.7%，归零也达不到 ≥1% 判据。孤立 19.42 vs 实跑 28.19 ms 的 8.77 ms 缺口：批量提交（持平）与程序轮换（持平）已排除，带宽争用解释 +4.03 ms（46%，拿不掉），剩余 ~4.7 ms 未归因、上限 ≈4.8%，收档。两处数字更正：960 = 32 blocks × 30 steps（非 28×40）；「4.5 ms/call ≈ 5 s」系 Phase A attention 往返增量被错按 generate 去除（真值 2.31 s / 2.4 ms per call，且从不描述 MLP 路径）。

## 12. 保留：ane-install 按进程摊销 −14.7%（工作流级，非引擎优化）

`ane-install = 23.47 s` 是**每进程一次**的程序加载，不随出图数增长。对照臂 wall 120.03 s / generate 93.67 s，差额 26.36 s 里 23.47 s 是它。一进程一张 = 120.03 s/张；**一进程连续四张 ≈ 102.4 s/张（−14.7%）**。不需要 batch 路径、不改程序形状、不碰份额、无数值变化；比「为 ANE 速率做 batch」（6b 算得 ≤2.1%）大 7 倍。**实操：批量出图用一个进程连续跑多个 prompt。** EXPERIENCE/recipe 条目：「ANE 冷装按进程摊销」——Core ML 程序加载是进程级一次性成本；ANE 计算速率不随 batch 提升（6b），batch 收益全部来自冷装摊销。

## 13. 对先前汇报的更正汇总

| | 先前（错） | 更正 |
|---|---|---|
| ANE/GPU 行数 | ANE 5632 / GPU 6656 | **ANE 6656（94.22 G @ 3.34）/ GPU 5632（79.73 G）**（`ane.rs`） |
| token 切 e2e | +6.9% | **+4.0%**（符号不变，仍 STOP） |
| 「批量让 ANE 更快」 | 假设 | **证伪**（6b：4× token 仅 +6.3%） |
| 每步中位的取值 | 含 step 0 的 1.6 ms 引导步（`step_spread.py` 的 `ms > 1.0` 过滤没拦住它，中位数在 30 个值里低半个秩） | 排除后重算：h=8 **+20.3% → +20.8%**、h=16 **+367% → +373%**，h=4 不变；每条臂同向，序列见 `../../experiments/qwen-image21-round25-ane-attn-20261109/arms/step-times.md` |
| Phase C 头条 | e2e +16.1%/+33.6% | **每步中位 +11.1%/+20.8%**（h=8 的 e2e 被 text_cache 8.60 s 与 vae_decode 5.68 s 污染，两者都在 split 之外） |
| h=8 的 GPU 回收 | 18.9 ms（只看 `wait`） | **8.8 ms**——10.1 ms 只是挪进了 `attn_wait`；「回报迅速归零」是拆腿假象，真实是平坦 3:1 |
| 「按头权重体积小→高速率档」 | 可能是 Phase C 成立的关键 | **体积不是限制**；限制是 Engine 占用权（6e）与 host 关键路径（6f） |
| 「整头会被权重体积吃掉」 | 实现线预测 | **探针推翻**（8.1），**集成实测翻回**（8.2）——见 §8.3 |

## 14. 证据与复现

- 五臂 receipt 与每步耗时序列：`../../experiments/qwen-image21-round25-ane-attn-20261109/arms/`（仓库不跟踪 `experiments/` 下的 `*.log`，故每步耗时改以 `step-times.md` 归档）。recipe `ane-offload-marginal-trade-and-engine-contention` 在本仓 `recipes/`，机制说明在 apxinf-metal `doc/qwen-image-ane-offload/`。
- issue #242 逐条评论（本归档数字的原文）：[设计更正 11-08 23:15Z](https://github.com/qhy991/EngineTailor/issues/242#issuecomment-6728534654) · [Phase A 结果 11-09 01:14Z](https://github.com/qhy991/EngineTailor/issues/242#issuecomment-6729898487) · [Phase C 上界 01:49Z](https://github.com/qhy991/EngineTailor/issues/242#issuecomment-6730318694) · [sdpa 探针 02:03Z](https://github.com/qhy991/EngineTailor/issues/242#issuecomment-6730480847) · [pivot 02:17Z](https://github.com/qhy991/EngineTailor/issues/242#issuecomment-6730650753) · [token 切 STOP 02:30Z](https://github.com/qhy991/EngineTailor/issues/242#issuecomment-6730813210) · [RESULT v1 03:02Z（已被 v2 取代）](https://github.com/qhy991/EngineTailor/issues/242#issuecomment-6731206429) · [tokens 探针 03:15Z](https://github.com/qhy991/EngineTailor/issues/242#issuecomment-6731360515) · [RESULT v2 草稿 03:33Z](https://github.com/qhy991/EngineTailor/issues/242#issuecomment-6731584723) · [megakernel 诊断](https://github.com/qhy991/EngineTailor/issues/242#issuecomment-6731707918) · [Phase C 强制探针 05:06Z](https://github.com/qhy991/EngineTailor/issues/242#issuecomment-6732711141) · [Phase C STOP 05:42Z](https://github.com/qhy991/EngineTailor/issues/242#issuecomment-6733185252) · [RESULT v2 定稿 06:53Z](https://github.com/qhy991/EngineTailor/issues/242#issuecomment-6734148966)。
- 实现 diff（判定时刻未提交 capture，base `a6f2312b`）：`../../experiments/qwen-image21-round25-ane-attn-20261109/attn_phase_a.diff`；Phase C 实现（`ane.rs` 整头切 +798/−31、`dit.rs` 接线 +236、开关 `APXINF_QWEN_IMAGE_ANE_HEAD_SPLIT`）：`../../experiments/qwen-image21-round25-ane-attn-20261109/attn_phase_c.diff`，`fp16_recipe.diff` 是两条 H2 归因实验提交。**两份实现都正确但净亏**，按仓库策展规则（routine reject 不因为试过就入运行时）均未合并，**保留 diff 以便条件变化时重测**。
- 复用件（apxinf-metal#65，**只含探针 + 文档，无运行时改动**）：`program.rs` 新增 MIL `matmul`（含 `transpose_y`）/`softmax`/`reshape`/`transpose`/`reduce_mean`/`reduce_max`/`rsqrt`/`concat`（`constant_fp16` 随运行时回退后无调用者，已剔除）；`sdpa_probe.rs`（八组探针）；`qimage_gpu_roles.rs`（GPU 角色/dispatch 底噪/可及峰）。测试：`apxinf-model --lib` **291 passed / 0 failed**；`apxinf-coreml --features native` **28 passed / 0 failed**。
- 环境：构建 `DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer MLX_ROOT=$HOME/mlx-sdk cargo build --release --features mlx --bin apxinf`；运行 `DYLD_LIBRARY_PATH=$HOME/mlx-sdk/lib`；缓存 `~/.cache/apxinf/ane`。

## 15. 过程与诚实边界

1. **双线分工**（owner 指定）：实现线 = 本地 Claude 会话；本线只做归档/文档，未做任何测量、未持 Metal 锁。本归档全部测量数字转引实现线在 issue 发布的结果。
2. Phase A 失败的是**速度**不是正确性/质量（PSNR 51.09 dB、hottest 3.17、Δ≥32 全零）；Phase C 失败的是**速度**不是实现（实现 byte-identical 回滚、FP16 舍入量级误差）；两者按预注册判据都是 STOP。
3. Phase C 质量四例（含中文海报）**未跑**——判据合取，速度支已判死；owner 定稿明确记录此事。
4. +8.6% 的分解与 3:1 边际交易是计时行对账，非独立重复测量。
5. **本轮最贵教训**（已进 recipe `ane-offload-marginal-trade-and-engine-contention`，本仓 `recipes/`）：单程序、空载 ANE 探针回答「这个程序能跑多快」，回答不了「把它放进真实依赖链后系统有多快」——块内第二程序争用（×0.55）与阻塞式 host predict（关键路径易主）只有集成实测能见到。整头探针曾把实现线指向 −9%，最终 +11.1%。
6. 预存问题（与本轮无关）：`encode_cache::tests::lru_evicts_least_recently_hit` 干净 HEAD 8/8 挂；owner 已知，另开 issue 处理。
