---
slug: ane-weave-next-target-plan-20261110
verdict: PLAN
gate: NOT_RUN
paper_only: true
device_runs: none
metric_name: none
metric_direction: none
metric_level: L0
cell: aneweave-migration-planning
recipe_outcomes: ane-offload-marginal-trade-and-engine-contention=APPLIED,ane-program-can-execute-wrongly-under-identical-bytes=APPLIED,ane-resident-mlp-gain-needs-unified-memory-headroom=APPLIED,m4-blocking-ane-predict-yields-no-gpu-concurrency=APPLIED,ane-program-paced-load-avoids-swapout=APPLIED,error-ranked-neuron-split-across-ane-and-gpu=APPLIED,fused-gpu-ane-handoff-and-merge=APPLIED
recommendation: clef-first (cheap per-layer timing probe on the shipped m4a012 frontier, then decide a bounded W1-extension + W2 trial); qwen3-06b-m4-bf16-realqa-v1 STOP on paper (e2e ceiling ~1-2%, structural)
summary: 第 37 轮纯纸面。Clef 的注册负载是单次前向的 SystemOne 判定（无 decode，W4 结构性不适用），且 W1 列切已随 m4a012 交付（6880/12288 神经元上 ANE、3.2 GB 驻留、净 −7.2%）；剩余空间 = W1 扩展 + W2 层间波前，纸面上限 −12..−17%（T≥1024）/ −3..−9%（生产加权口径），R2 取决于未被归档的逐层 GPU 窗口 → 第一个实验是只读逐层计时分解探针。qwen3-0.6B realqa：16 例提示 24–350 字符（~10–150 token），prefill 占 e2e 仅 ~2–6%，decode 实测 16.1 ms/token 已是 DRAM 流式墙的 ~88%（ANE 流式 41–60 GB/s 更慢），纸面 e2e 上限 ≈ −1..−2% → 纸面 STOP，不建探针。
---

# 第 37 轮 — ANEWeave 迁移规划（下一个模型，纯纸面）

**本轮零设备占用**：未跑任何模型、未编译任何程序、未改任何运行时代码。全部数字
来自仓库归档收据（`runs/`、`recipes/`、apple-ane lessons）与目标定义的算术组合；
凡属纸面假设处均显式标注。

任务书 anchors 说明：`docs/ANEWeave`（本地 `outputs/ANEWeave.md`）**尚未入库**
（main `fe8627fe` 上不存在）；`recipes/ane-byte-guard-misses-neural-engine-misexecution.md`
同样不在 main，其机制由 `recipes/ane-program-can-execute-wrongly-under-identical-bytes.md`
承载（23/42 同字节 int8 程序在 ANE 上算错）。判据据此及 delivered 轮的归档重建，
两者是同一批一手收据。

## 0. ANEWeave 判据的实测基线（全部来自归档）

**R1 速率曲线**（M4，Core ML conv 程序，prefill 形状 T=1152，
`runs/qwen-image21-round25-ane-attn-20261109/RESULT.md` §6a）：

| 程序权重体积 | 有效速率 |
|---:|---:|
| 35 MB（2816 行） | 6.13 TMAC/s |
| 82 MB（6656 行，shipped） | 5.36 TMAC/s |
| 151 MB（12288 行） | 3.85 TMAC/s |

对数线性 r(V) ≈ 6.13 − 1.56·ln(V/35 MB)。机制：ANE 局部内存装不下程序时按 token
分块重流权重，速率随体积塌、不随 token 摊薄。**decode 形状（M≤8）是另一条曲线**：
权重每 call 单遍流式 41–60 GB/s（L51，`runs/minicpm5-275-ane-drafter-probes-20261110`），
与 GPU 实测 57–94 GB/s 共享同一堵统一内存 DRAM 墙——**decode 上 ANE 无带宽红利**。

**驻留（K 预算法）**：wired/程序 ≈ 0.994 × 权重 MB + **44.7 MB 截距**（probe-3/4
拟合，复算 MiniCPM5 42 程序 = 4.91 GiB 与实测 4.9 GB 一致）。截距是承重项：42 个
程序在零权重下也 wire 1.83 GiB，**小模型的程序账单主要是截距不是权重**。M4/16 GiB
上 MiniCPM5 fp16 波前 K=34 可计时、K=37 换页作废（`runs/minicpm5-wf-aney-kbudget-20261110`
§4）；Clef m4a012 的 3.2 GB（32 程序）已在 owner 证据中合格，且 M4 观察到 4 GB 以内
无驻留限制（`enginetailor/models/clef_flash/m4a012.py` docstring）。装载须 0.2 s/程序
配速 + swapout 守卫（`recipes/ane-program-paced-load-avoids-swapout.md`）。

**R2 边际交易**（`recipes/ane-offload-marginal-trade-and-engine-contention.md`）：
GPU 回收 > 搬走的算力 ÷（Engine 速率 × 争用因子）才值得做；同依赖链第二个程序争用
因子 **0.55**，GPU 回收**有损**（~2/3 的算力减少才回到墙钟）；**host 串行门**——阻塞
式 predict 的每层合计必须小于该阶段排队的 GPU 工作，否则关键路径是 host。L45：GPU
matmul 流量使 ANE 慢 +10–20%，重 attention 下 ~1.5×。

**R3 重叠前提**：`mx.async_eval` 先提交 GPU 图再阻塞 predict，重叠在 M4 上成立
（`recipes/m4-blocking-ane-predict-yields-no-gpu-concurrency.md` 的更正）；尾随
`mx.eval` 近零等待是真假重叠的分辨器。prefill 有对等并行工作（attention/mixer），
decode 通常没有（tap-conditioned drafter 重叠窗口=0，#251 结构结论）。

**质量门（不可省）**：真实激活 + 部署用 compute unit 上的逐层普查，**先判 isfinite
再判 corr ≥ 0.99**；字节守卫按构造不能发现 ANE 误执行（42/42 字节全对、23 个仍错）。
MiniCPM5 int8 因 19/42 ANE-only 误执行整档撤回；fp16 干净层 K=20–37 平贴 fp32 噪声
地板（1.03–1.09×）。Clef 的 int8 列切是**另一种结构**（归一化 SwiGLU 因子、FP32 尺度
在 GPU 恢复、判定余量门），已合格交付——两种 int8 结局不可互推。

**MiniCPM5 已交付基线**（校准用）：prefill −19.67%/−22.74%（engine-native K=34）、
harness −24.4%/−27.2%（K=32 五次干净）；request 合成 −11.1%/−14.5%；DSpark 3 提案
request −16.30%（位级一致）；markov q8 −1.42%。

## 1. 候选 A：`clef-flash9b-4bit-m4-text-b1-4k-v1`

### 1.0 两个事实先校正任务前提

1. **该目标没有 decode**。注册负载是 SystemOne 判定：单次前向（≤4096 token）产出
   完整 logits/概率，由联合头出判定（`prediction.py` 一次 `model.logits(...)`），
   没有自回归生成循环。**W4（投机）结构性不适用**；任务书「decode 带宽压力更大 →
   W4/W2 空间更大」的前提不成立——但结论方向反而更好：整个请求都是 prefill 形状，
   正是 W1/W2 的定义域。
2. **W1 已经交付在跑**。当前 M4 frontier `m4a012`：每层 12288 中间神经元按 int8
   误差排名，5632 最低上 ANE（per-channel int8）+ 1248 上 ANE（fp16）= **6880/12288
   （56%）**，GPU 留 5408；融合 handoff/merge kernel、`mx.async_eval` 排队后单批次
   predict（层内重叠已成立）；~100 MB/程序 × 32 层 = **3.2 GB Core ML 驻留**；owner
   证据 2225.9 ms 加权 vs GPU-only frontier 2398.7（**−7.2%**），stock 3689 ms。
   因此对 Clef，「迁移」不是从零做 W1，而是问 **W1 扩展 + W2 层间波前**还剩多少。

模型事实：32 层混合架构（24 Gated DeltaNet mixer + 8 全注意力层），hidden 4096、
intermediate 12288，主干 affine Q4 group-64（~5 GB 驻留），M4/16 GiB。
（BACKLOG 2026-11-03 筛选表写的「48 层」与已交付代码的 32 层不一致，以 shipped
frontier 源码为准；该表对 Clef 的「out」判定针对的是整模型 fp16/int8 全驻留形态
16.17/9.13 GiB，m4a012 的列切混合精度形态 3.2 GB 已用另一种方式过了驻留门。）

### 1.1 R1 速率曲线（纸面）

每层每 token MLP 算力：每神经元 12,288 MAC（gate 4096 + up 4096 + down 4096）。

| 切分 | ANE 神经元 | 程序体积 | 曲线上速率 | ANE 时间/层 @T=1024 | @T=2048 |
|---|---:|---:|---:|---:|---:|
| 现状 m4a012 | 6880（56%） | ~100 MB | ~4.5 TMAC/s | ~19 ms | ~38 ms |
| 扩展 A（+2720） | 9600（78%） | ~133 MB | ~4.0 TMAC/s | ~30 ms | ~60 ms |

GPU 侧份额（Q4 内联解码 GEMM）：round-25 实测 M4 GPU 块速率 1.77–1.86 TMAC/s
（4096³ BF16），叠 Q4 内联解码开销取纸面区间 1.8–2.5 TMAC/s（**未归档实测，
探针待测**）：现状 5408 神经元 = 66.4M MAC/token → **27–38 ms/层 @T=1024、
54–76 ms/层 @T=2048**；扩展后 2688 神经元减半。

### 1.2 R2 边际交易（纸面，关键未知量标注）

- **现状**：ANE ~19–38 ms/层 对 GPU MLP 份额 ~27–76 ms/层 → 纸面上 ANE 已藏在
  层内重叠下（与 m4a012 的 async 结构一致）。**用已交付净 −7.2% 反标定**：56%
  份额 × 2/3 回收在 T=1024 形状下预期 −31..−43%、T=512 下 −15..−21%，实测只有
  −7.2%。与之相容的**等效生产加权 T 只有几百 token**——或者 handoff/merge 固定
  成本与更低的回收率吃掉了差额；两者都只能靠探针分辨，但任一解释都意味着套件
  的请求混合比「4K 上限」暗示的短得多，这直接压低一切扩展的现实预期。
- **扩展 A**：GPU 侧卸下 ~34 GMAC/层 ≈ 14–19 ms/层 @T=1024（27–38 ms @T=2048），
  ×32 层 ×2/3 回收规则 ≈ **请求 −12..−17%（T≥1024）的纸面上限**；按生产加权
  口径（等效 T 数百 token）则只有 **−3..−9%**。代价：ANE predict 涨到
  ~30–60 ms/层，超出缩小后的 GPU MLP 份额（14–38 ms），**超出部分必须靠 W2 藏到
  下一层的 GDN/attention 窗口里**；该窗口的墙钟没有任何归档收据 → R2 在纸面上
  不可定案，这是探针要回答的第一问题。
- L45 争用税（ANE 在 GPU 流量下 +10–20%）与 host 串行门（~30–60 ms 阻塞 predict
  必须小于排队 GPU 工作）同样依赖同一组实测窗口。

### 1.3 R3 重叠前提

成立且已部分兑现：每层 MLP 之外有 GDN mixer（24 层）与注意力投影（8 层）作为
对等 GPU 工作；m4a012 的层内 async 重叠已 shipped。W2 增量 = 把 merge 推迟一层、
让 L+1 的 mixer 提交在 L 的 ANE predict 之下（MiniCPM5 波前的层间形态）。结构性
障碍无；实现细节见 §3 重写清单第 6 条（GDN 扫描态跨 chunk 传递与 MiniCPM5 的
KV pin 不同，需重推导，数学上线性注意力分块扫描是精确的）。

### 1.4 驻留（K 预算法）

- 现状 3.2 GB 已合格（owner 证据 + 判定观察通过）。
- 扩展 A（+2720 int8 神经元）：程序 ~133 MB → wired ≈ 0.994×133+44.7 ≈ 177 MB
  ×32 ≈ **5.7 GB**，超出「4 GB 以内无限制」的观察区间，叠在 Q4 模型 ~5 GB + MLX
  工作集上的 16 GiB 主机 → **高风险**；减半形式（+1360 神经元 ≈ 4.2 GB）贴着观察
  边缘 → 需要 swapout 守卫计时 + 重新 qualify。Clef 每请求跑全部 32 层，没有
  「K 层子集」这种减驻留形态（减少层数 = 直接损失覆盖），预算只能调**每层神经元数**。
- 质量余量：误差排名已把最好的 5632 个神经元给了 int8；再扩 int8 就是吃更高误差
  的神经元，判定余量门（margin ≥2% 不变 + ACCEPTED_FLIPS + 套件正确数损失上限）
  必须重新过——扩展 A 不是免费的空间。

### 1.5 初判

**GO（探针优先）**。Clef 是唯一有真实 prefill 负载、R3 成立、W1 与质量文化已交付
的候选；剩余空间（W1 扩展 + W2）的符号为正但量级未定，且驻留/质量代价已知在哪。
第一个实验便宜、只读、零质量风险（§4）。

## 2. 候选 B：`qwen3-06b-m4-bf16-realqa-v1`

### 2.0 事实

28 层，hidden 1024 / intermediate 3072，16 头（head_dim 128）、8 KV 头，词表
151936 绑定；bf16 权重 ≈ **1.19 GB**。realqa 负载（`targets/qwen3-06b-m4-bf16/
optimization-qa.json`）：16 例、**提示 24–350 字符（≈10–150 token）**、ctx ≤2048、
≤160 新 token，度量 = 四类等权 e2e 完整答案几何均值。**工作负载按构造就是 decode
主导**：decode 上限 160 × 16.1 ms ≈ 2.6 s，prefill 在提示尺度下 ≈ 30–100 ms
（由 ctx 套件 TTFT(1024)=318 ms 线性内插）→ **prefill 占 e2e 约 2–6%**。

### 2.1 R1 速率曲线（纸面）

- MLP 程序/层 fp16 = 3×1024×3072×2 B = **18.9 MB** → 曲线小端外推 ~6–7 TMAC/s
  （35 MB 以下未实测，方向有利、量级纸面）。
- decode 形状：41–60 GB/s 单遍流式（L51）vs GPU 57–87 GB/s——**严格更慢**。

### 2.2 R2 边际交易（纸面定案）

- **prefill 侧（W1/W2）**：波前级收益 −30% prefill × 2–6% 份额 ≈ **e2e −0.6..−1.8%**。
  MiniCPM5 的 T≥1025 介入阈值在 realqa 永远达不到（提示 ≤150 token）；在 T≈128 介入
  则每层 GPU MLP 仅 ~1–2 ms，28 次 predict 的固定成本（≥0.15 ms/call，#275 实测
  host glue）吃掉全部份额。**纸面 FAIL。**
- **decode 侧**：字节/token ≈ 1.19 GB + 小 KV → DRAM 下限 ≈ 13.7–14 ms（87 GB/s
  实测流式）；实测 16.1 ms/token ≈ **墙的 85–88%**。换引擎到 ANE（41–60 GB/s）严格
  更慢；列切 decode 形态每层 ~0.5 ms predict × 28 ≈ 14 ms host 串行，对 0.5 ms/层
  的 GPU 排队深度无处可藏（host 串行门 FAIL）。**纸面 FAIL。**
- **W4**：decode 在墙上时唯一杠杆是每发布 token 的字节数（投机），但 Qwen3-0.6B
  **没有 drafter**；ANE 托管 drafter 已被 #251（重叠窗口=0）与 #275（同一堵 DRAM
  墙 + 固定成本）实测 STOP；自条件提案器是新研究，不是迁移。
- **天花板（回答任务书的「先算天花板」）**：decode 换引擎上限 = 0；prefill 上限
  ≈ e2e −1..−2%（乐观角）；**整个 ANEWeave 在该注册负载上的纸面天花板 ≈ −2%
  e2e，低于任何准入线**。

### 2.3 R3 重叠前提

prefill 理论上存在（attention+投影），但 T≤150 时窗口 ~1–2 ms/层、不敌固定成本；
decode 无（结构上，#251）。**形式上成立、量级上无用。**

### 2.4 驻留（K 预算法）

28 个 fp16 程序：权重 0.53 GB，wired ≈ 28×(0.994×18.9+44.7) ≈ **1.78 GB**——
44.7 MB 截距占账单的 70%。在 1.2 GB 模型旁的 16 GiB 主机上轻松成立（BACKLOG
2026-11-03 筛选表因此把它列为「best fp16 candidate」）：**驻留不是约束，且因此
永远不需要 int8**——probe-7/字节守卫那一条失败分支整个不会出现。但 R2 已判死，
驻留救不了交易。另注：realqa bench 是 40 个 fresh-process 臂，任何按进程激活的
ANE 路径（配速装载+普查，MiniCPM5 口径 ~39 s/进程）× 40 臂 ≈ +26 分钟纯开销，
压在一个支付不了的杠杆上。

### 2.5 初判

**STOP（纸面）**。任务书直觉「小模型可能已接近峰值」被数字证实：decode 已在 DRAM
墙的 ~88%，prefill 只占 e2e 的 2–6%。BACKLOG 筛选表从驻留角度推荐它是对的，但
筛选表没有给工作负载形状定价——本轮补上 R2/R3 后即翻案。**不建议任何探针**：决定性
事实（提示长度分布、16.1 vs 13.7 ms/token、ANE 41–60 GB/s）全部已在归档中，探针
只会重新量一遍墙。

**同一模型唯一有波前算术的形状是姊妹 cell `qwen3-06b-m4-bf16-ctx`**（T≤16384，
TTFT(16384)=14.47 s）：MLP 合计 4.33 TMAC（28 层 × 9.44M MAC/token），按实测
GPU 块速率 1.77–1.86 TMAC/s → ~2.3 s，ANE 侧（18.9 MB 程序，~6–7 TMAC/s）→
~0.7 s，可藏在非 MLP 窗口（attention 7.7–15.4 + 投影 2.9 TMAC，~4–9 s）之下；
×2/3 回收 → 纸面 TTFT 上限 **−8..−11%**。但该 cell 的注册度量是 suite **TPOT**
（66.5 ms），prefill 杠杆不移动注册度量——要在那条线立项需要带 TTFT 准入规则
的任务修正，属 owner 决定，且是另一个 cell 的 campaign 状态，不在本轮范围。

## 3. 复用 vs 重写

**可直接复用（代码/脚本/守卫）**：

| 组件 | 位置 | 复用形式 |
|---|---|---|
| 配速装载 + swapout 守卫（0.2 s/程序、换页即中止回退） | `enginetailor/models/minicpm/wavefront.py`（`ensure_programs`、`Wavefront.activate`） | 机制直接搬；阈值按目标内存台账重定 |
| 普查 harness（真实激活、isfinite 先判、corr≥0.99、逐层表、CPU_ONLY 对照） | 同上 `_census`；机制见 `recipes/ane-program-can-execute-wrongly-under-identical-bytes.md` | 形状直接搬；参考激活与阈值按模型重定 |
| 字节指纹作为前提（非守卫） | 同上（75,517,159 ±2% 模式） | 直接搬 |
| K 预算公式 wired ≈ 0.994×MB + 44.7 MB | BACKLOG 2026-11-03 / probe-3/4 | 直接搬 |
| 异步提交重叠（async_eval → predict → 尾随 eval 近零等待判据） | `recipes/m4-blocking-ane-predict-yields-no-gpu-concurrency.md`；`clef_flash/ane.py` 的 Async 批次 predict | 直接搬 |
| W1 全套装置（误差排名 `_split_neurons`、`_ane_mlp_program`、融合 handoff/merge kernel） | `enginetailor/models/clef_flash/m4a012.py` | Clef 线**已在跑**；扩展 A 只调分区常量并重跑排名 |
| 计时协议（锁+load 上限+compressor 残渣预检、ABBA/交错、同序 GPU-only 对照臂、swapout 台账） | `runs/minicpm5-wf-aney-kbudget-20261110/RESULT.md` §10；`runs/minicpm5-275-ane-drafter-probes-20261110` | 协议照抄；脚本实体在 devlocal 未入库，需按协议重写（小规模） |
| 探针工具 | `.agents/skills/apple-ane/scripts/ane_probe.py`、`gpu_ane_overlap.py`；lessons L43–L53 | 直接搬 |

**必须重写/重推导（每模型一次）**：

1. **Core ML 程序本体**——权重按 checkpoint 绑定，跨模型零复用；44.7 MB/程序截距
   使「一次编译处处用」在驻留账上也不存在。
2. **神经元分区排名 / s_down 重拟合**——checkpoint 绑定（`error-ranked-neuron-split`
   明示 re-derive per model）。
3. **标定激活与普查参考**——按工作负载分布绑定，MiniCPM5 的捕获不可借用。
4. **K/驻留预算数值**——按主机+模型内存台账重算（Clef 已知 3.2 GB 可行、扩展未测；
   qwen3-0.6B 1.78 GB 纸面可行）。
5. **质量门接线**——Clef = 判定余量 qualify（164/542 at-risk、margin ≥2%、
   ACCEPTED_FLIPS、套件损失上限）；qwen3 = 16 例 gate + 语义评审 + 40 臂 bench。
   普查作为激活门的形状可搬，参考与阈值必须按模型重定。
6. **波前调度**——MiniCPM5 的 K=2 chunk + k/v pin 是全注意力 KV 语义；Clef 的 24
   个 GDN 层携带线性递推扫描态，分块 prefill 必须精确穿态（线性注意力分块扫描数学
   上精确，但实现要推导；stock mixer 已支持 cache）。8 个全注意力层可沿用
   MiniCPM5 形态。qwen3-0.6B 若有一天做 ctx 线，则与 MiniCPM5 同构。
7. **引擎接线**（load/activate/fallback/env 回滚）按目标的 engine.py 重写。

## 4. 推荐顺序与第一个实验

**顺序：Clef 先行；qwen3-0.6B realqa 纸面 STOP，不建探针。**

**Clef 第一个实验（便宜探针，半天量级，零质量风险）**：
*当前 m4a012 前向的只读逐层计时分解*——不改切分、不建新程序，仅在双 Metal 锁、
fresh process、swapout 台账下，于 T ∈ {512, 1024, 2048, 4096}（含套件生产加权
代表点）记录每层四个量：GPU MLP 份额墙钟、ANE predict 墙钟、merge 等待（暴露尾）、
GDN/attention 窗口。判定规则：
- 若今日暴露尾 ≈ 0 **且** 每层非 MLP GPU 窗口 ≥ 扩展后 ANE predict（~30 ms
  @T=1024 / ~60 ms @T=2048）→ W1 扩展 A + W2 值得一个有界源码试验（配 swapout
  守卫 + qualify），纸面预算 −3..−9%（生产加权口径）至 −12..−17%（T≥1024）
  请求，**判定用生产加权档**；
- 若暴露尾 > 0 → 先做 W2（merge 推迟一层）这一个更便宜的杠杆，扩展 A 缓议；
- 若非 MLP 窗口在代表 T 上 < ~15 ms/层 → 扩展 A 纸面死刑，Clef 线以现状 −7.2%
  收档，不再投入。

**qwen3-0.6B realqa 第一个实验：无**（结构性天花板，纸面已闭环）。若 owner 想在
小模型上保留一条 ANE 线，唯一有算术的形状是 `qwen3-06b-m4-bf16-ctx` 的 16K TTFT
（纸面 −8..−11%），前提是任务修正把 TTFT 纳入准入规则——这是 owner 决定，
且属于另一个 cell。

## 5. 未声明 / 纸面局限

- GPU 侧 Q4 内联解码 GEMM 的有效速率（1.8–2.5 TMAC/s，锚 round-25 实测块速率
  1.77–1.86）是**纸面假设**，没有任何归档收据；它同时出现在 §1.1 的现状一致性
  论证与扩展 A 的预算里，探针的首要产出就是把它换实测。
- 「套件生产加权 T 分布」未归档（M4 实验数据根在仓外）；§1.2 的「等效生产
  加权 T 只有几百 token」是从 −7.2% 实测净额反标定的推断（另一相容解释是固定
  成本/回收率更低），上限随该口径同步移动。
- qwen3-0.6B 的 ANE 小程序速率（18.9 MB → ~6–7 TMAC/s）是曲线小端外推，未实测；
  该候选已被 R2 判死，此未知数不影响结论。
- realqa 的 16.1 ms/token 来自 ctx 线的 adapter 中位数口径（非注册 suite_tpot_ms）；
  DRAM 下限按 MiniCPM5 OFF 臂实测 87.1 GB/s 流式估计。两者都只用于天花板论证，
  结论对该口径的合理扰动稳健（即使 decode 全按理论墙算，prefill 份额也只有 2–6%）。
- 本轮不建 campaign、不改源码、不占设备；所有「GO/STOP」均为纸面建议，准入与否
  以 owner 裁定与注册 gate 为准。

## 6. 证据索引

- 速率曲线：`runs/qwen-image21-round25-ane-attn-20261109/RESULT.md` §6a；
  decode 流式 `runs/minicpm5-275-ane-drafter-probes-20261110/RESULT.md` §2（L51）。
- 驻留/K 预算：`runs/minicpm5-wf-aney-kbudget-20261110/RESULT.md` §4、§10；
  BACKLOG.md 2026-11-03「GPU/ANE wavefront: which models this strategy can reach」。
- 边际交易/争用：`recipes/ane-offload-marginal-trade-and-engine-contention.md`；
  `runs/qwen-image21-round25-ane-attn-20261109/RESULT.md` §6e/6f/8.2。
- 普查/字节守卫：`recipes/ane-program-can-execute-wrongly-under-identical-bytes.md`；
  `runs/minicpm5-wf-aney-kbudget-20261110/RESULT.md` §5–6。
- 重叠：`recipes/m4-blocking-ane-predict-yields-no-gpu-concurrency.md`；
  `runs/minicpm5-wf-probe-2`（经 recipe 引用）。
- W4/投机：`runs/minicpm5-251-ane-drafter-20261109/RESULT.md`（结构 STOP）；
  `runs/minicpm5-244-dspark-width-20261109` 与 `runs/minicpm5-244-dspark-default3-20261110`
  （交付基线 −16.30%）。
- Clef 目标：`enginetailor/models/clef_flash/README.md`、`m4a012.py`、`ane.py`、
  `qualify.py`；`targets/clef-flash9b-4bit-m4-text-b1-4k-v1/ecosystem/REVIEW.md`。
- Qwen3 目标：`targets/qwen3-06b-m4-bf16-realqa-v1/DELIVERY.md`；
  `targets/qwen3-06b-m4-bf16/optimization-qa.json`（16 例提示长度）；
  `runs/m4ctx-final-tip/RESULT.md`（TTFT 1024/4096/16384、TPOT、16.1 ms/token）。
