---
slug: minicpm5-275-ane-drafter-probes
verdict: MEASURED_STOP
gate: NOT_RUN
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: ane_draft_round_ms_vs_gpu_26.60
metric_before: 26.60 (GPU draft per round, #244 registered artifact)
metric_after: 30.13 (ANE round-sim wall, this run)
metric_direction: lower
metric_level: L0
cell: minicpm5-m4-agent-v1
gate_module: none (probe-only round; no runtime source touched)
precision: fp16 (int8 secondary arm)
recipe_outcomes: speculative-acceptance-beats-the-bandwidth-wall=HELD,ane-offload-marginal-trade-and-engine-contention=HELD,tap-conditioned-draft-verify-is-a-dependency-chain=HELD
direction_id: minicpm5-251-ane-drafter
direction_outcome: TESTED_STOP_MEASURED
direction_reason_code: MEASURED_STOP
direction_reason: '#251 stopped on an extrapolated ANE rate curve (7-21 GB/s at 514-1182 MB programs). Measured directly at the real decode shapes (M=1..8), the ANE streams program weights ONCE per call at 41-60 GB/s - no rate collapse at these shapes - so the round lands at 30.13 ms wall vs GPU 26.60 ms. Same DRAM wall as the GPU, plus 19 per-call fixed costs and host argmax glue. STOP confirmed by measurement, for a different reason than estimated.'
direction_evidence: RESULT.md
direction_reopen_trigger: 'Batch the 7 markov GEMVs and lm_head into GPU-fused kernels while the ANE takes the 5 transformer layers (true overlap, which #251 proved impossible for draft-vs-verify but which a serial split could approximate only if the ANE body <= 20 ms); or an ANE program rate >=94 GB/s at >=0.5 GB program volume; or a self-conditioned drafter (real overlap window).'
summary: 探针实测把 #251 的外推换成实测：M4 ANE 在 draft 形状（M=1..8）上以 41-60 GB/s 单遍流式读权重（无外推的速率塌陷），每轮 ANE draft 实测 30.13 ms（round-sim，全程序常驻、真 host glue） vs GPU 26.60 ms → 实测 STOP。int8 只救 lm_head（-4.2 ms core），markov int8 在 M=1 反而更慢；unrolled markov7 因 reduce_argmax 落 CPU 不可用。流水窗口不存在的结构结论（#251）不变。
---

# #275 第 34 轮 — ANE 承担 DSpark drafter：探针实测 → MEASURED STOP

**本轮只做探针**：不转换整模型、不改运行时、不动默认。每个最小 Core ML 程序在
独立 fresh process 里编译、实测，全程双 Metal 锁（`/tmp/enginetailor-metal.lock`
+ `~/.cache/enginetailor/metal-measure.lock`）、vm_stat + stored_compressed
预检（同 #273/#274 口径）、predict 背靠背（L44）。host：Apple M4 / 16 GiB /
macOS 27.0.1 / coremltools 9.0 / numpy 2.4.6（`ane-explore-m4-20261016` venv）。

## 1. 任务与判定线

把 #251 的三个外推量换成实测（`markov_w2` GEMV ×7、5 层 transformer、共享
lm_head 7 行），每程序报中位延迟 / TMAC/s / warm_cpu / 程序体积，全部过 G1
（同程序 CPU_ONLY vs CPU_AND_NE，**先判 isfinite** 再 rel-RMSE/相关系数，
#262 教训），合成每轮 ANE draft 总时间 vs GPU 实测 **26.60 ms/轮**：

- ≤22 ms（≥+2 pts 保守）→ 立项做转换；
- 22–26.6 ms → 记边缘；
- **≥26.6 ms → 实测 STOP**。

## 2. 实测收据（FP16，conv 布局，全部 G1 通过、全部在 ANE 上）

| 程序 | 权重 | 中位 Core ML | 中位 wall | TMAC/s | 有效流式 | warm_cpu | G1 corr≥ | G1 rmse≤ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| fc (ctx T=8) | 41.9 MB | 0.822 ms | 0.837 | 0.204 | 51.0 GB/s | 0.137 | 0.99985 | 1.7e-2 |
| attn L0–L4 (各) | 27.3 MB | 0.586–0.653 | 0.62–0.70 | 0.114–0.127 | 42–46 GB/s | 0.21–0.26 | 0.99995 | 9.5e-3 |
| mlp L0–L4 (各) | 75.5 MB | 1.252–1.348 | 1.27–1.38 | 0.196–0.211 | 56–60 GB/s | 0.07–0.11 | 0.99989 | 1.5e-2 |
| lm_head (T=7) | 535.0 MB | 8.953 ms | 10.446 | 0.209 | 59.8 GB/s | 0.181 | 0.99996 | 9.2e-3 |
| markov_w2 (T=1) | 67.1 MB | 1.253 ms | 1.600 | 0.027 | 53.6 GB/s | 0.316 | 0.99999 | 9.6e-4 |

- 程序体积 = `.mlpackage` 磁盘字节（compiled 相同）。所有程序的 placement
  检查：每个非 const 算子都在 `MLNeuralEngineComputeDevice` 上；warm_cpu
  （getrusage CPU/wall）全部 <0.32，无静默 CPU 回落（L31）。
- G1 口径：CPU_ONLY 与 CPU_AND_NE 两次加载各 predict 一次，`isfinite`
  先判（本批全部 finite），再 Pearson 相关 ≥0.999 判 gate。FP64 oracle
  相对 RMSE 同列给出（probe 的合成激活 RMS 0.05、prescale 2^4，L3）。
- round-25 曲线（35/82/151 MB → 6.13/5.36/3.85 TMAC/s，T=1152）**不适用
  于 decode 形状**：那条曲线随 token 数不摊薄（4× token 仅 +6.3%）的机制
  是 ANE 内部按 token 分块、每块重流权重；M=1..8 只有一个块，权重每 call
  **单遍**流过 DRAM，有效速率就是统一内存流式速率的一半量级（41–60 GB/s，
  GPU draft 实测有效 1,516.6 MB/26.60 ms = 57.0 GB/s——同一堵墙）。
  → #251「ANE 30–48 GB/s 且随体积下滑」的外推在 decode 形状上不成立，
  但结论方向碰巧相同：ANE 没有速率红利可吃。

## 3. 每轮合成

**Sum-of-parts**（孤立中位，L0 率 ×5，markov ×7）：

- Core ML 内部时间合计 **28.26 ms**；Python wall 合计 **32.53 ms**。

**Round-sim**（12 个程序全部常驻一个进程，按真实轮序循环 30 轮：fc →
attn0..mlp4 → lm_head → 7×{host w1 行收集 → markov GEMV → host add+argmax}）：

| 量 | 实测 |
|---|---:|
| **每轮 wall 中位** | **30.13 ms**（min 29.41 / max 37.75） |
| host glue（7 步 argmax/收集） | 0.73 ms |
| 每程序墙钟中位 | 与孤立收据一致（无驻留退化，L22 成立） |
| 12 个程序 load 检查 | 全部 `ane`，无重 roll |

对照 **GPU 26.60 ms/轮** → **ANE 慢 13.3%（+3.5 ms/轮）**。

## 4. 判定：**实测 STOP（≥26.6 ms）**

- 最保守口径（sum-of-parts Core ML 时间 28.26 ms，未计 attn 外的任何 host
  开销）也已越过 26.60；诚实的 wall 口径 30.13 ms。
- **int8 二级臂**（任务边缘档追问「还需哪些优化」）：
  - lm_head int8（268 MB）：4.71 ms core / 6.86 wall，省 4.2 ms core——
    但 oracle RMSE 6.98e-3 → 1.13e-2，接受率货币被稀释（#251 §4c 量级
    正好吃掉全部余量）；
  - markov_w2 int8（34 MB）：1.66 ms core，**比 FP16 更慢**（M=1 反量化
    不摊薄）；
  - 合成 wall ≈ 28.4 ms，**仍 ≥26.6**，且换来接受率风险 → int8 不构成
    翻案杠杆。
- **unrolled markov7**（7 步一个程序）两条路都试过：w1 表内嵌 gather 按
  计算索引落 CPU；host 喂行版 `reduce_argmax`(130560) 也落 CPU（7 次
  CPU 往返 → 21.8 ms）→ **markov 链只能以 7× GEMV + host argmax 存在**，
  每 call 固定成本省不掉。
- #251 的三条机制全部保持：流水窗口=0（结构，探针不改变）、同一 DRAM 墙
  （实测：ANE 41–60 vs GPU 57 GB/s，无引擎间带宽红利）、悲观档兑现
  （30.1 ms 落在 #251 悲观档 28–121 ms 的下沿）。

## 5. 与 #251 的差异（本轮的增量）

| 量 | #251 外推 | 本轮实测 |
|---|---:|---:|
| ANE 权重流式（draft 形状） | 7–21 GB/s（外推 1.5–2 e-fold） | **41–60 GB/s** |
| ANE draft/轮 | 乐观 18–24 / 中性 23–25 ms | **30.13 ms wall**（28.26 core 下界） |
| 判定依据 | 三点对数外推 | 14 张收据 + 30 轮 round-sim，全 G1 通过 |

结论符号相同（STOP），但机制更正：**不是「ANE 在 0.5–1.2 GB 程序上速率塌陷」，
而是「两个引擎共享同一条统一内存 DRAM，draft 是 99% 权重流式工作负载，
谁都没有带宽魔法」**。重开触发器因此改写（见 front matter）：
除非出现真重叠（自条件 drafter）、或 ANE 流式 ≥94 GB/s、或把占大头的
lm_head+markov 批回 GPU 融合 kernel 而 ANE 只带 body——最后这条的预算
是 body(5×(attn+mlp)+fc ≈ 11.3 ms 实测) < 26.6−lm_head/markov GPU 时间，
纸面成立但收益上限只剩 ~2–4 ms/轮（+1–2 pts），仍过不了 5% 立项线，
与 #251 §7 的相邻发现一致。

## 6. 口径与复现

- 权重：官方 openbmb/MiniCPM5-2B-DSpark @114a20f（647,558,522 B，SHA256
  ae9ff4a8…）与 MiniCPM5-2B @f974000（lm_head）；FP16 平移，prescale 2^4
  （L3/L18），mlp 的 SiLU 前线性化撤销 prescale（L33 exp 形式）。
- 程序：conv `[1,K,1,T]` 布局（L7）；sdpa/rope/norm/embed/confidence 不在
  ANE 程序内（探针只量主导流；GPU 现状 26.60 ms 已含全部）。
- 收据：`receipts/*.json`（14 FP16 + 2 int8 + round_sim）；脚本：`scripts/`
  （probe_one.py / round_sim.py / synthesize.py）；原始日志与 .mlpackage
  缓存在 worktree devlocal（不入 git）。
- 并行工作声明：实测期间发现另一会话（minicpm-244 worktree 的
  `minicpm5-275-ane-drafter`，同 #275 任务）在队列中一度持有双锁；其
  markov.log 至本归档时仍为空。本归档的全部数字来自本 worktree 的
  独立收据。
- 引用的 lessons：L3/L4/L7/L14→L22/L26/L27/L31/L33/L35/L44/L48/L50。
  新增 lessons 见 `.agents/skills/apple-ane/references/lessons.md` L51–L53。
