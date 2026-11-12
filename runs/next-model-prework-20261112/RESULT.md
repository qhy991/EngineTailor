---
slug: next-model-prework-20261112
verdict: PLAN
gate: NOT_RUN
paper_only: true
device_runs: none
metric_name: none
metric_direction: none
metric_level: L0
cell: next-model-prework
recommendation: qwen35-dlite-m4 GO（主候选：prefill/ANE-share 第二期）；minicpm5-2b 纸面 STOP；qwen38-27b-256k 硬件门控、不在本周期
summary: 第 47 轮纯纸面。当前第 46/47 轮战场是 Clef（attention 剩余 1.79-2.04% 墙钟、GDN 已 STOP），qwen-image 线在 round 35-37 后已收敛；下一个目标推荐 Qwen3.5-4B + DLite（32 层 24 GDN + 8 FA，BF16，M4/16 GiB，已备注册 gate/bench/26 例），decode 已 −20.48%，投影在 88-115 GB/s（full-run 88 GB/s ≈ 94.2 的 93%），唯一未做的维度是 prefill（占加权 suite 约 28-31%），纸面 ANE 份额天花板 25% 份额 ≈2.2-2.9%、50% 份额 ≈4.4-5.9% 加权 request，后者在 32K 需 32 GB 主机才能干净 A/B；MiniCPM5-2B 的 decode 已在 DRAM 墙 92.5%、prefill 在 dense 峰 92.5-92.6%、prefix 复用 oracle ≤7.19%、ANE int8 语义失败 → 纸面 <5% STOP；ANEWeave 最新落点 Jev 已在 wavefront +12.43%、int8 +1.30%、vision ANE 被精度挡死 → 不再开新 campaign；Qwen3.8-27B 256K（51.75 GiB 权重 + 16 GiB KV）必须 ≥96-128 GiB 统一内存或 B300/B200，本周期不可测。
---

# 第 47 轮 — 下一个模型预研（画像 + 天花板 + campaign 计划）

**本轮零设备占用**：没有加载模型、没有碰 Metal 锁、没有跑 benchmark、没有改运行时
源码。全部数字来自仓库归档收据与目标定义算术；`cost_model.py` 只做 CPU 算术，可逐项
复算。

## 0. 一句话结论

1. **不要重开 qwen-image，也不要再给 MiniCPM5/Jev 加 ANE campaign**：qwen-image 在
   round 35-37 后已收敛；MiniCPM5 的 decode/prefill 都在 92.5% 墙上、ANE int8 语义失败；
   Jev 的 text wavefront 已 +12.43%、vision tower 的 ANE 被 fp16/int8 精度挡死。
2. **下一个目标选 `qwen35-4b-dlite-m4-bf16-v1`**（Qwen3.5-4B + DLite，M4/16 GiB）。
   它是 Clef 同构的 32 层（24 GDN + 8 FA）hybrid，但多了一个 **speculative decode** 和
   **1K-32K 长上下文**；第一轮 campaign（rollback + head quant）已交付 −20.48%，而
   **prefill 维度还完全没有 profile**。
3. **天花板审计的关键新数**：prefill 在 8K 约 67.3 TFLOP，按本机 3.573 TFLOP/s 同形状
   GEMM 峰算是 18.8 s，而 agent-8192 的 24.4 s 总时间减去 decode 后约 19.3 s →
   **agent cell 的 prefill 已经在 ~96-102% 的 GEMM 峰上**（documents cell 反推 84%，
   P0 分辨）。所以 decode 侧没有同数学空间；prefill 侧若有空间也只剩 **ANE 份额**
   （W1 扩展的 prefill 形态），不是 kernel 效率。
4. **纸面 ANE 份额天花板**：25% 份额约 **−13.8% prefill / −2.5~−2.9% 加权 request**；
   50% 份额约 **−27.6% prefill / −5.1~−5.9% 加权 request**；100% 份额约 −55% prefill
   但 16 GiB 装不下。50% 份额在 8K 还能贴 16 GiB 边缘，**32K 必须 32 GB 主机**才能干净
   A/B；这就是“必须在更大内存机器上才能测”的第一项。
5. **下一 campaign 的第一件事不是写代码**：先在 16 GiB 上做只读 prefill 分解
   （TTFT、GEMM 达成率、非 MLP GPU 窗口、peak/swap），4-6 小时；判据写死。如果
   prefill 占加权 <25% 或非 MLP 窗口 <1.0 s，就 STOP 并写收据，不建 ANE 程序；
   如果 GEMM 已 ≥92% 峰，那只剩 ANE 份额一条路。

## 1. 口径校正：第 46/47 轮是 Clef，不是 qwen-image

issue 里“第 46 轮 attention 剩余空间 <2%”指的是 **Clef #318** 的收据
（`runs/clef-attention-direction-20261112/RESULT.md`）：attention projection path 的
同数学天花板是墙钟的 **1.79-2.04%**，SDPA 是 **0.13-1.18%**；第 47 轮 **#322** 又把
GDN 拆开，得到投影 **90.8%** 同形状 GEMM 峰、递归 5.5%、准备 5.1%、调度 ≤1.9% →
**GDN STOP**。这两条都是 Clef-Flash9B / M4 的收据。

qwen-image 线最后的新方向在 **round 35-37（#282/#292）**，之后战场转到 Clef；
CAMPAIGNS 在 2026-11-08 已提出 `qwen-image21` 的 frontier-converged closeout（owner
未翻状态）。所以本轮的“下一个模型”应接着 **Clef 之后的 hybrid-GDN 线**，而不是
重新开 qwen-image。

这个校正不改变任务，只改变证据引用：本报告用 Clef #316/#318/#322 的桶份额，用
qwen-image round 23/25/30 的 ANE 与 text-K/V 经验，用 MiniCPM5 #244/#251/#275 的
DRAM/ANE 判据，用 Jev 的 wavefront/int8 收据。

## 2. 候选扫描

| 候选 | 结构 / 负载 | 机器 | 已有证据 | 纸面判定 | 结论 |
|---|---|---|---|---|---|
| **`qwen35-4b-dlite-m4-bf16-v1`** | Qwen3.5-4B 4.205B，32L（24 GDN + 8 FA），hidden 2560，inter 9216，BF16；26 例 1K-32K，out≤256，DLite 8 行投机 | M4 16 GiB | gate PASS；compose −20.48%；decode 剖面完整；prefill 未 profile | decode 带宽墙；prefill ~96% 峰；ANE 份额 2.2-5.9% | **GO（主候选）** |
| `minicpm5-2b-m4-bf16-agent-v1` | MiniCPM5-2B 4.0 GB BF16，42L，hidden 2048，inter 6144；16 例 agent ≤4K | M4 16 GiB | prefill 92.5% dense；decode 92.5% DRAM；DSpark −16.30%；markov q8 −1.42%；ANE int8 语义失败 | prefix oracle ≤7.19%；剩余 <5% | **纸面 STOP** |
| `minicpm-ocr-jev-m1pro-bf16-v1`（ANEWeave 最新落点） | 24 text L（h2048/MLP6144）+ 24 vision block（w1024/MLP4096），单次前向 OCR 判定 | M1 Pro 16 GiB | suite 18.07 s；wavefront +12.43%；int8 +1.30% | vision ANE 被精度挡死；host feed ~8% 车道（暴露未测） | **纸面 STOP，不开新 campaign** |
| `qwen38-27b-m4-16gb-local-bf16-256k` | Qwen3.8-27B 64L（16 FA），BF16 51.75 GiB 权重 + 16 GiB KV，256K | 需 ≥96-128 GiB | 无 gate/无 corpus；下载/owner 依赖未闭 | 16 GiB 装不下权重 | **硬件门控，不在本周期** |
| `qwen3-4b-b300m3-b1-bf16-pp4k8k-tg128` | Qwen3-4B BF16，B300 287 GB，PP4K/8K + TG128 | B300 | 目标 spec/objective 已备，未 campaign | 与 ANE/W1/text-K/V 无交集 | 另线，不在本轮 ANE 预研 |

**为什么是 dlite**：它是 Clef 的同构 hybrid（32 层、24 GDN + 8 FA、同一 GDN 递归形态），
但把 hidden 从 4096 降到 2560、Q4 换成 BF16，并加了 DLite 8 行投机；注册 gate、
26 例 workload、10 例 timing、reference/oracle/control 都已存在。Clef 的 GDN/ANE/份额
经验可以**逐机制映射**，而它的第一轮 campaign 只打了 decode（rollback、head quant），
**长上下文的 prefill 一次都没 profile**——这是全仓库里少有的“有 gate、有负载、有明确
未测维度”的下一目标。

## 3. 候选 A 画像：Qwen3.5-4B + DLite

### 3.1 结构（pinned config `851bf6e...`）

- 32 层：**24 层 linear attention（Gated DeltaNet，Hk16 / Hv32 / Dk=Dv128）+
  8 层 full attention**（`full_attention_interval=4`，索引 3,7,…,31）。
- hidden 2560，intermediate 9216，16 Q / 4 KV heads，head_dim 256，vocab 248320，
  tied embedding，RoPE θ=1e7、partial rotary 0.25，原生 262144 位置。
- 参数（config 算术，非权重文件核对）：MLP 70.8M/层，GDN 42.1M/层，FA 36.7M/层，
  embedding 635.7M → **4.205B**，BF16 **7.83 GiB**。
- DLite：5 层 draft + RNN sequential head，block_size 8，0.6B；w4g32 量化 draft head
  （已交付 +1.288%）。

### 3.2 每请求 FLOPs / 内存（`experiments/next-model-prework-20261112/cost_model.json`）

| 量 | 值 | 口径 |
|---|---:|---|
| prefill 2K | 2·(P−embed)·2048 + attn | 15.18 TFLOP |
| prefill 4K | 同上 | 31.45 TFLOP |
| **prefill 8K** | 58.48 + 8.80 | **67.27 TFLOP** |
| prefill 32K | 233.91 + 140.74 | **374.64 TFLOP** |
| decode 每轮（8 行） | 8·2·P | 67.3 GFLOP；读 8.12 GB 权重 |
| decode 每 token | 8.12 GB / kept（2.05-4.63） | 1.75-3.96 GB |
| 权重 | 4.205B×2 | **7.83 GiB** |
| draft | 0.6B×2（含 head） | 1.12-1.27 GiB |
| KV @8K | 32 KB/token | **0.25 GiB** |
| KV @32K | 32 KB/token | **1.00 GiB** |
| KV @262K | 32 KB/token | 8.00 GiB |

prefill 重量 GEMM 只给最后一行算 lm_head（`Target.prefill(last_only=True)`），所以
8K 的 58.48 TFLOP 不含 248320 词表的全 token 投影；这一点把 2·P·T 的朴素估计从
77.7 TFLOP 拉回 67.3 TFLOP，正好和观测对上（见 3.3）。

### 3.3 实测构成：decode 有完整剖面，prefill 只有反推

decode（`runs/dlite-verify-split`，tip 24addb7a，tip 后 compose 到 1ae648b8）：

| 段 | documents-2K | agent-8K | 占整轮 |
|---|---:|---:|---:|
| draft block（5 层） | 11.7 ms | 11.5 ms | 6.3-7.4% |
| sequential head（7 步） | 12.8 ms | 12.6 ms | 6.9-8.1% |
| **8 行 verify** | **132.8 ms** | **158.8 ms** | **84.2-86.7%** |
| state select | 0.38 ms | 0.28 ms | 0.2% |
| 整轮中位 | 157.7 ms | 183.1 ms | — |

verify 内部（中位份额）：projection GEMM **56.3-58.8%**、GDN 递归 **20.9-21.8%**、
attention proper **7.9-12.1%**、lm_head **10.7-11.5%**。换成整轮：projection
**47-50%**、GDN 递归 **18.1-18.4%**、attention **6.7-10.5%**、lm_head **9.3-9.6%**。

prefill 没有 TTFT 收据。用“实测整轮墙钟 − decode 轮数×轮墙”反推（stock 输出长度 +
candidate kept，见 `experiments/next-model-prework-20261112/cost_model.py`）：

| case | prompt | 整请求 | 反推 decode | 反推 prefill | prefill 份额 |
|---|---:|---:|---:|---:|---:|
| agent-4096 | 4096 | 13.40 s | 4.65 s | 8.75 s | 65% |
| agent-8192 | 8192 | 24.39 s | 5.13 s | 19.27 s | 79% |
| documents-2048 | 2048 | 16.38 s | 14.82 s | 1.56 s | 10% |
| documents-8192 | 8192 | 33.54 s | 17.76 s | 15.78 s | 47% |
| 6 个短 case | 78-407 | 0.95-3.53 s | 大部分 | ≤5% | ≤5% |

加权 10 例（owner 权重）→ **prefill 占加权 suite 约 28.3%**；短 case 若按 5% 补，约
**30-31%**。这不是 TTFT 测量，是算术反推，误差主要来自“stock 输出长度 vs candidate
输出”和轮墙模型；**P0 必须用真实 TTFT 替换它**。

一个一致性检查：8K prefill 67.27 TFLOP ÷ 3.573 TFLOP/s = **18.83 s**，而 agent-8192
反推 19.27 s、documents-8192 反推 15.78 s（后者可能 prompt 的文档 token 占比不同/输出
更长）。8K 的 agent cell 反推 19.27 s ≈ **102%** 的 18.83 s，documents cell 15.78 s ≈ 84%；
两者的差异来自 prompt/输出构成与 decode 轮墙模型。**至少 agent cell 已经贴在实测同形状
GEMM 峰上；P0 用真实 TTFT 替换这个反推，再决定 prefill 侧是否还有 kernel 空间。**

### 3.4 最可能的 3 个瓶颈段

1. **prefill 的重量 GEMM（67.3 TFLOP @8K，5 个组成：MLP 55%、GDN 投影 25%、
   FA 投影 7%、attention 13%）**。GPU 已达 ~96% 同形状峰；decode 侧的 projection
   也是 88-115 GB/s（两个锚；full-run 88 GB/s = 94.2 GB/s 实测流式的 93%，
   round-start 115 是锚口径差异、不外推），padded-batch 还被
   `runs/dlite-batch-verify` 证伪（M=8 已折叠、2.3× 更慢）。**同数学 + 同精度下，
   GPU 侧没有可回收的 GEMM 效率。**
2. **decode 的 GDN 递归（18%）**：Clef 的 chunked scan 在真实 q/k/v/g/beta 上慢
   1.28-1.85×，fused_prep 的调度上界只有 1.9% 墙钟；DLite 的 24 层 GDN 形态相同，
   不应重复。递归的串行轴是时间，不是通道。
3. **attention 随 T 增长（8K 时 6.7-10.5% 整轮；32K 的 prefill attention 140.7
   TFLOP，占 37.6%）**：8K 还不是主项，**32K 是**；但 32K 在 16 GiB 上只有 guard
   证据，clean A/B 需要更大内存。

### 3.5 可复用 qwen-image / Clef 的哪些经验

| 经验 | 一手收据 | 能不能搬到 dlite | 怎么搬 |
|---|---|---|---|
| **W1 列切 / ANE 份额** | Clef m4a012 56% 份额（5632 int8 + 1248 fp16）交付净 **−7.2%**；78.125%（9600）探针 median **+3.87%** 但 `stable_gain_passed=false`，2048-4096 段 16 GiB 三连 VOID；代码仍在 draft PR #301 | **能，但只搬 prefill 形态** | dlite 的 MLP 是 prefill 的 55%；把 gate/up/down 的神经元列切到 ANE，GPU 做剩余 MLP + GDN/attention。先 FP16、后 int8 误差排名；份额由驻留决定，不照抄 56%/78% |
| **text-K/V 缓存** | qwen-image round 30/32：512² 每命中 **−6.35%/−8.21%**（round 30），returning-user 4 请求会话 −3.87%（round 32）；1024² 值门未达；机制是跨请求复用 text encoder K/V | **不能直接搬** | dlite 没有 text encoder；最接近的是 agent 多轮 prefix KV 复用，但 MiniCPM5 的 oracle 只有 **7.19%**（多轮 3.71%、系统提示 2.27%），且目标合同要求 fresh KV。**纸面 STOP，不要为它改合同** |
| **ANE 份额调度（T-keyed）** | Clef #310 的 T-keyed dispatch 前提被 #309 网格推翻：5632 短段没有回退，保留 dispatch 反而在短段付 ~3.2%；78.125% 在 1024-2047 段 +13.06% 但 2048-4096 未测 | **能搬“固定份额 + 按窗口定份额”，不能搬 T-keyed** | dlite 的 prefill 是长 T（4K/8K），份额应按 **驻留预算** 分档（25% / 50% / 100%），不按 token 段 dispatch；用“ANE predict 是否被非 MLP GPU 窗口完全盖住”作为判据 |
| **ANE 速度/质量教训** | qwen-image round 23 image MLP 列切 **−30.9% @512²** 但 `semantic-five-dim-v1` 在密集文字上 FAIL artifacts（PSNR 38.02/hottest 18.77）；round 25b ANE attention PSNR 36.76 dB <40 | **速度机制可搬，质量结论不可搬** | dlite 的质量门是 98% teacher-forced + 完整答案语义评审；先 FP16（rel-RMSE 1e-3 量级），int8 只走误差排名并重过 gate |
| **L13 “ANE 早返回、GPU 更长的腿”** | Clef 56% 份额下 ANE 完全隐藏；qwen-image round 23 的收益 39% 被 `wait` 吸收 | **能搬** | prefill 的 wall = max(GPU 非 MLP + GPU 剩余 MLP, ANE)；份额要选到两条腿接近，不能只看 ANE 单侧加速 |

### 3.6 天花板审计（同数学 / roofline）

**decode（占加权 suite 约 70-72%）**

| 项 | 实测 | 同数学可回收 | 结论 |
|---|---:|---:|---|
| verify projection GEMM | 整轮 47-50%；88-115 GB/s | ~0 | full-run 88 GB/s = 94.2 GB/s 流式墙的 93%；round-start 115 是锚口径差异；`dlite-batch-verify` 证伪 padded-batch（2.3× 慢） |
| GDN 递归 | 整轮 18.1-18.4% | ~0 | chunked scan 慢 1.28-1.85×；fused_prep 上界 1.9% |
| attention proper @8K | 整轮 6.7-10.5% | 小 | 8K 只有 10.5-19.2 ms/轮；32K 才是主项 |
| lm_head | 整轮 9.3-9.6%（1.27 GB/轮） | ~3% suite（int8） | **精度变更**，不是同数学；要单独 gate |
| draft block + head | 整轮 13.2-15.5% | head 已 w4g32 +1.288% | 剩余是 5 层 draft 的权重流式；空间小 |

**prefill（占加权 suite 约 28-31%）**

8K 的 67.27 TFLOP 里 MLP 37.06（55.1%）、GDN 投影 16.57（24.6%）、FA 投影 4.81
（7.2%）、attention 8.80（13.1%）。GPU-only 下界 = 67.27/3.573 = **18.83 s**；实测
反推 18-19 s → **GPU 侧已经到顶**。ANE 份额的纸面模型（理想重叠，官方速率曲线
35 MB→6.13 / 82 MB→5.36 / 151 MB→3.85 TMAC/s）：

| ANE 份额 | 程序/层 | 32 层 wired | ANE 时间 @8K | GPU 墙 | prefill 增益（理想） | 加权 suite（×0.65-0.75 重叠/争用） |
|---:|---:|---:|---:|---:|---:|---:|
| 25% | 35.4 MB | 2.50 GiB | 0.76 s | 16.23 s | **−13.8%** | **−2.5..−2.9%** |
| 50% | 70.8 MB | 3.60 GiB | 1.73 s | 13.64 s | **−27.6%** | **−5.1..−5.9%** |
| 100% | 141.6 MB | 5.79 GiB | 4.82 s | 8.44 s | −55.2% | −10.2..−11.7%（16 GiB 装不下） |

口径：ANE 速率取 Clef/ qwen-image 的 Core ML conv 曲线，dlite 的 gate/up/down 程序形状
不同，**P1 必须重测**；×0.65-0.75 是对 handoff、ANE 在 GPU 流量下 +10-20% 争用税、
以及两条腿不完美平衡的保守折扣。**50% 份额是唯一有机会摸到 5% major bar 的档，
25% 是 ENABLE 档；100% 只存在于 32 GB 主机。**

**驻留（K 预算法 wired ≈ 0.994×MB + 44.7 MB，`runs/minicpm5-wf-aney-kbudget-20261110`）**

| 形态 | 程序 wired | + 7.83 GiB 权重 + 1.12-1.27 GiB draft | 8K +0.25 | 32K +1.00 | 16 GiB 可行？ |
|---|---:|---:|---:|---:|---|
| FP16 25% | 2.50 | 11.45-11.60 | 11.70-11.85 | 12.45-12.60 | 是（+activations 仍紧） |
| FP16 50% | 3.60 | 12.55-12.70 | 12.80-12.95 | 13.55-13.70 | 8K 贴边；**32K + trace/ABBA 需 32 GB** |
| FP16 100% | 5.79 | 14.74-14.89 | 14.99-15.14 | 15.74-15.89 | 否（加 activations 越 16） |
| int8 50% | 2.50 | 11.45-11.60 | 11.70-11.85 | 12.45-12.60 | 是，但 int8 语义风险 |

实测锚：bench candidate peak **10.80 GB**（8K 档）、gate all-26 peak **12.64 GB**
（32K 档）。上面的表是“权重 + draft + KV + 程序 wired”的算术台账，**不是**在这两个含
activations 的实测峰上直接相加；两套台账不能相加（`runs/minicpm5-wf-probe-3` 的教训）。

**prefix 复用**：MiniCPM5 的 oracle 上限 7.19%（多轮 3.71%、系统 2.27%），低于 5%
判据；dlite 合同要求 fresh KV。**纸面 STOP，不要做 text-K/V 的类比。**

### 3.7 哪些必须在更大内存机器上才能测

| 实验 | 为什么 16 GiB 不够 | 最小机器 |
|---|---|---|
| dlite 50% FP16 ANE × 32K 干净 A/B | 32K gate 峰 11.77 GiB + 3.6 GiB 程序 = 15.37 GiB，再加 trace/ABBA/OS slack 越 16 GiB | **32 GB 统一内存** |
| dlite 50% FP16 × 8K + 双 worktree ABBA | 8K 峰 10.06 GiB + 3.6 GiB = 13.66 GiB；单臂能跑，双臂/编译缓存/trace 不够 | 32 GB（或 8K 单臂 + 32K 放弃） |
| dlite 100% 份额 | 5.79 GiB 程序 + 9.1 GiB 模型 + KV > 16 GiB | 32 GB |
| Clef 78.125% / 2048-4096 段 | 已三连 VOID（host limit），不是结论 | 32 GB |
| MiniCPM5 int8 42 程序无压缩驻留 | 实测 wired 4.9 GB、free 压到 78.6 MB（probe-3）；**不得把 4.9GB 与 10.13GiB engine 相加**，但 clean A/B 已超出 16 GiB 的舒适区 | 32 GB |
| qwen-image 1328² 干净 A/B | 16 GiB 换页污染，臂内 VOID | 32 GB |
| Qwen3.8-27B 256K | 51.75 GiB 权重 + 16 GiB KV，16 GiB 连权重都装不下 | **96-128 GiB 统一内存**，或 B300/B200 |

### 3.8 可执行的下一 campaign（`dlite-prefill-ane`）

**前置（owner 决定，不是 worker 能绕的）**：

1. `targets/qwen35-4b-dlite-m4-bf16-v1/README.md` 的 Scope 明确写 **“the ANE” 不在
   本 target 范围内**；P2 之前需要 owner 一次 scope amendment（只扩 ANE share，
   不改 gate/bench/workload）。
2. 本 checkout 没有 dlite 的 active campaign 目录（只有 `campaigns/qwen35-dlite-m4-20261030/
   OBJECTIVE.md`）；P2 需要 `campaign init` 一个新 campaign，target 仍用
   `qwen35-4b-dlite-m4-bf16-v1`。
3. 32 GB 主机：P2b 需要；若没有，P2a（25%）可以先做，50% 的 WIN 档留作不完整。

**阶段与判据（写死，不事后调）**：

| 阶段 | 机器 | 工作 | 判据（全过才进下一阶段） | 预计 |
|---|---|---|---|---:|
| **P0 prefill 分解**（只读） | M4 16 GiB | T=2K/4K/8K/16K/32K 的 TTFT、prefill 墙、GEMM 达成率、非 MLP GPU 窗口、peak/swap；不改源码 | ① prefill 占加权 suite ≥25%；② 8K 非 MLP GPU 窗口 ≥1.0 s（藏 25% ANE 的 0.76 s；若有 2.0 s 以上则 50% 也有机会）；③ 模型口径自洽：agent-8192 的 prefill 反推与 18.8 s 的 GPU-only 模型差 ≤15%（documents 的偏差记录在案）。① 或 ② 不满足 → **STOP** 写收据；③ 不满足 → 先解释口径再定 | 4-6 h |
| **P1 ANE fit**（只读） | M4 16 GiB | 每层 MLP 的 25% FP16、50% int8 程序：placement、rate、isfinite→corr、真实激活、与模型同驻留、T=4K/8K 的 async 重叠 | ① rate ≥4.5 TMAC/s；② isfinite 且 corr≥0.99；③ 25% 程序 + 模型 peak ≤15 GiB；④ 预测 prefill ≥10% | 6-8 h |
| **P2a 25% 份额**（源码） | M4 16 GiB | 固定 25% FP16，prefill 重叠；gate + bench + 26 例语义评审 | ① GATE PASS；② 无 case 回退 >3%；③ 5 个 paired block、稳定正增益 → **ENABLE**（25% 份额纸面上限 2.5-2.9%）；≥5% → **WIN** | 12 h |
| **P2b 50% 份额**（源码） | 32 GB | 固定 50% FP16，8K/32K；同 gate/bench/语义 | ① GATE PASS；② 无 case 回退 >3%；③ 加权 ≥5% → **WIN**；否则按 ENABLE/STOP 处置 | 12-18 h |
| **P3 int8/32K attention**（可选） | 32 GB | 误差排名 int8 50%，或 32K attention；单独 gate | 同 P2；int8 必须先过语义 | 12 h |

**预算**：48 h wall、12 tasks、1 worker；双 Metal 锁；swap >8 GB 或磁盘 <8 GB 停；
峰值 guard 按阶段 12 GB（P0/P1）、14 GB（P2a）、24 GB（P2b）。

**验收**：注册 `enginetailor.models.qwen35_dlite.gate_final` + `bench` + 完整答案语义
评审；任何 ANE 候选都必须先过“isfinite → corr → gate → 语义”的顺序，不能先看速度。

**如果 P0 判 STOP 且 GEMM 已 ≥92% 峰**：dlite 线的纸面天花板就只剩 decode 的 <3%
（lm_head 精度变更），低于材料门；下一目标转到 **Qwen3.8-27B 256K**（需要 96-128 GiB 主机）或 B300 线，
不再在 16 GiB 上磨 ANE。

## 4. 候选 B：MiniCPM5-2B（纸面 STOP，不建探针）

### 4.1 结构与负载

- 42 层，hidden 2048，intermediate 6144，16 Q / 2 KV，BF16 **4.0 GB**；
  agent-v1 16 例，ctx4096/out256；只有 2 个长 case（2029/2032 token），其余 76-342。
- 已交付：prefill −19.67%/−22.74%（engine-native K=34）、DSpark −16.30%、markov q8
  −1.42%；ane wavefront int8 在 probe-7 上自由生成非语言输出（0/2 事实保留）。

### 4.2 天花板

| 维度 | 实测 | 上限 | 结论 |
|---|---:|---:|---|
| decode | 46.33 ms/token（L1） | 4.5 GB / 94.2 GB/s = 47.7 ms | **92.5% DRAM 墙**；ANE decode 41-60 GB/s 更慢 |
| prefill | 92.5/92.6% dense peak（两长例） | 100% | kernel 无空间 |
| prefix 复用 | oracle 7.19%、多轮 3.71%、系统 2.27% | <5% 判据 | STOP |
| ANE wavefront | fp16 慢/驻留；int8 语义失败 | — | 已闭 |
| DSpark/markov | −16.30% / −1.42% | — | 已交付 |

**结论：paper ceiling <5%，不建探针、不重开 campaign。** 它的 7 个 unresolved direction
是“没做完”，不是“有空间”；在 decode/prefill 两个 92.5% 的墙下，值得做的只剩
“减少每 token 字节”（投机已做）与“换更大内存机器”（不是这个 cell 的题）。

## 5. ANEWeave 现状：Jev 已到线，不另开 campaign

- 24 text 层（h2048/MLP6144）+ 24 vision block（w1024/MLP4096），M1 Pro 16 GiB，
  单次前向、8 个 timing row（266-2786 token）。
- `jev-ane-wavefront`：K=2/PAD=1408 的 GPU/ANE 对角波前，suite 20,267.8 → 18,072.1 ms
  （**+12.43%**，长行 +10.0-19.4%），gate PASS/control PASS，默认开。
- `jev-int8-integration`：int8 text MLP 同 worktree ABBA **+1.30%** suite（长行
  +1.2-2.2%），注册 bench 的 +21% 被归因为 residency 不是 compute；默认开。
- vision tower：fp16 和 int8 都翻转两类判定，fp32 落 CPU 且比 GPU 慢 2.4× →
  **ANE 不可行**；host feed chain 0.516 ms/predict × 48 ≈ 24 ms/request（约 int8 车道
  的 8%），需要 engine 侧 `build_feed` 改动，不是新模型 campaign。
- **结论：ANEWeave 的“下一个模型”不是 Jev 的第二期。** Jev 的最大已定位剩余是 host
  feed chain（24 ms/request，约 int8 车道的 8%），但暴露份额未测；要定量需要单独
  probe，且它低于 5% 材料门的可能性高。

## 6. 大内存前沿：Qwen3.8-27B 256K（硬件门控）

- 64 层、16 层 full attention、4 KV heads、head_dim 256、原生 262144；
  BF16 权重 **51.75 GiB**、KV **16 GiB**、单层 KV 1 GiB；16 GiB 主机连权重都装不下。
- 最小可行主机：**96-128 GiB 统一内存**（权重 + KV + workspace + OS），或
  B300/B200（287 GB / 180 GB）。在 M4/16 GiB 上做 SSD streaming 的算术：
  51.75 GiB / 假设 3-6 GB/s ≈ 9-17 s/token，256K prefill 14.16 PFLOP 在本机
  3.573 TFLOP/s 要 66 分钟——**不是可测形态**。
- 现状：无注册 gate/corpus/reference；owner 依赖（policy-1 per_case_only、ordered
  lock、Qwen3.8 judge、corpus 序列化）尚未全闭；ModelScope 8-9 MB/s 下载约 2 h，
  但 gate/corpus 仍是 manager 的准备义务。
- **campaign 计划（下一周期，非本轮）**：P0 在 CPU/大内存主机上冻 corpus + gate +
  control + semantic adapter；P1 在 ≥96 GiB 主机上跑 stock 基线（短上下文 → 8K →
  32K → 256K 递进）；P2 优化（prefill KV/attention、graph、cache）；P3 qualify。
  在 P1 之前不 dispatch 任何 source 任务。

## 7. 建议的下一步（按优先级）

1. **本周**：开 `dlite-prefill-ane` 的 P0 只读 prefill 分解（4-6 h，16 GiB，不改源码）。
   这是唯一能“用最小成本把 GO/STOP 定下来”的实验。
2. **P0 通过后**：P1 ANE fit（6-8 h），同时申请 owner 的 dlite ANE scope amendment
   和 32 GB 主机；没有 32 GB 就只做 P2a（25%，ENABLE 档）。
3. **P0 不通过**：dlite 线收档，转 Qwen3.8-27B 256K 的 P0（gate/corpus/大内存主机）。
4. **不做**：qwen-image 重开、MiniCPM5 ANE、Jev vision ANE、Clef 78.125% 默认化
   （后者是 merge/qualification 问题，不是新模型）。

## 8. 证据索引

- Clef 分解/attention/GDN：`runs/clef-short-context-breakdown-20261112/RESULT.md`、
  `runs/clef-attention-direction-20261112/RESULT.md`、
  `runs/clef-gdn-inspection-20261112/RESULT.md`。
- Clef W1/份额：EXPERIENCE 2026-11-10 第 37 轮条目；`runs/clef-tkeyed-dispatch-20261112/
  RESULT.md`；PR #301（draft，未合）。
- dlite：`targets/qwen35-4b-dlite-m4-bf16-v1/{README,CALIBRATION,workload}.md|json`；
  `runs/dlite-profile`、`runs/dlite-verify-split`、`runs/dlite-batch-verify`、
  `runs/dlite-rollback-apply`、`runs/dlite-head-quant`、`runs/dlite-compose`。
- MiniCPM5：`runs/minicpm5-251-ane-drafter-20261109`、`runs/minicpm5-275-ane-drafter-probes-20261110`、
  `runs/minicpm5-wf-probe-7`、`runs/minicpm5-wf-aney-kbudget-20261110`；#244 的
  DSpark/prefix 收据。
- Jev：`runs/jev-ane-wavefront/RESULT.md`、`runs/jev-int8-integration/RESULT.md`、
  `runs/jev-m4-lane-probe/RESULT.md`、`runs/jev-vision-wavefront`。
- qwen-image：round 23 ANE MLP split（EXPERIENCE 2026-11-08）、round 25 ANE 速率曲线/
  round 25b attention parity、round 30 text-K/V（`runs/qwen-image21-round30-text-kv-cache-20261110`）。
- 27B：`targets/qwen38-27b-m4-16gb-local-bf16-256k/{PREPARATION,OWNER-ESCALATION}.md`。
- 算术：`experiments/next-model-prework-20261112/cost_model.py`、`cost_model.json`。

## 9. 局限与未声明

- prefill 份额是“整请求 − decode 轮数×轮墙”的反推，不是 TTFT；P0 之前不能当测量。
- 4.205B 参数是 config 算术，不是本地权重文件逐张量核对；BF16 7.83 GiB 同理。
- ANE 速率 5.36/6.13 TMAC/s 来自 Clef/ qwen-image 的 Core ML conv 程序，dlite 的
  `gate/up/down` 程序形状未测；P1 重测。
- 50% 份额的 ×0.65-0.75 重叠折扣是纸面假设；实际争用税（ANE 在 GPU 流量下 +10-20%）
  可能更差，P1/P2 用真实 schedule 替换。
- 16 GiB 的 8K 50% 份额“贴边”判断基于 10.80 GB bench peak + 3.6 GiB wired，未包
  编译缓存、trace、双 worktree；32K 直接判 32 GB。
- 27B 的 51.75 GiB/16 GiB 是上游元数据算术，不是本地快照；无 gate/corpus。
- 本轮不建 campaign、不改源码、不占设备；所有 GO/STOP 都是纸面建议，准入以 owner
  裁定与注册 gate 为准。
