# Qwen-Image 2.1 / M4 优化线收尾总结（round 20）

Issue: https://github.com/qhy991/EngineTailor/issues/225
Target：`qwen-image21-m4-mlx-affine-q4-mixed-bf16-t2i-dual-v1`（Qwen-Image 2.1 / MLX affine q4 / BF16 mixed / Mac mini M4 16 GB）
快照：`c78c0880dfa969d42a406e6abfadc2375bfa118d`（JoyFusionAI/Qwen-Image-2.1-MLX-4bit）
日期：2026-11-08。**本轮不做新测量**；所有数字追溯到已合并的 RESULT / PR，逐条给来源。证据分级：**[配对]** = 同协议配对（AB/BA 或 ABBA）实测证实；**[锚定]** = fresh-process 单臂 + 位级锚命中历史冻结参照（round-18 口径）；**[未配对]** = 未配对推断 / 单样本 / 环境归因未完全分离，不作结论依据。

## 0. 基线与口径（round 18 冻结，本总结的唯一起点）

**baseline_pin**（`targets/qwen-image21-m4-mlx-affine-q4-mixed-bf16-t2i-dual-v1/fc25/protocol.json`）：mflux `0.22.0`（参考语义 `f0bf9cf0`）、MLX `0.32.3`（venv `/tmp/qwenane313`）、apxinf-metal `6c6407ed99b8fee227a6f0901ffe56da1d60fef4`、权重 `c78c0880`。

**臂定义**（round-18 §0）：

- **L0** = 上游可选特性全关（mflux：`QWENIMG_QMM_BM64=0` 且无 `--step-cache-ratio`；ApxInf：`--model-variant reference` + `--step-cache-ratio 0` + `APXINF_QWEN_IMAGE_TEXT_PREFETCH=0`）。mflux-L0 经位级锚证明 ≡ stock 语义。
- **L1** = 上游默认推荐全开 = **公平基线**（mflux：BM64(+ragged) 默认开 + `--step-cache-ratio 0.25`；ApxInf：`--model-variant auto` + sc0.25 + prefetch 门控默认）。

**当前默认路径 ≡ L1**：我们全部 KEEP 项（BM64、ragged-M、step-cache 默认档、prefetch、causal SDPA）都已进入两线的默认路径。故「最终数字」= L0→L1 的差，归因各项 δ 均相对 L1 表达（round-18 §3 预注册分解约定）。

**跨轮对照作废声明（round-18 §4，必须随任何引用保留）**：round-14（`0b4fd318`）→ round-17（`abb623c4`）间 382 个上游提交的基线漂移，使旧 RESULT 的跨轮 stock→ours 对照**不可相加**；一切以 baseline_pin 的 L1 为基线。本文引用 round-14/17 数字时只用于该杠杆自身的配对 δ，不做跨轮相加。

**测量口径**：一律进程内秒数（mflux `generate_seconds` / ApxInf `Generated in …s`），fresh process、双 Metal 锁、trace OFF、同 recorder；wall（含锁排队）不作数。工作负载：composition-en / seed 42 / 40 步 / guidance 1 / linear / low_ram。

## 1. 最终数字表（相对 L1，generate 口径）[锚定]

来源：round-18 §2（12/12 有效臂 + 3/3 重测臂，swapouts 全 +0、pageouts Δ ≤ +327；7 组位级锚命中历史冻结参照）。

### mflux 线（measure.py；process 含模型加载，generate 为去噪+收尾）

| 档 | L0 generate s | L1 generate s | 总 δ（相对 L1） | L0 process s | L1 process s |
|---|---:|---:|---|---:|---:|
| 512×512 | 201.26 | **147.07** | **−54.18 s（−36.8%）** | 204.78 | 149.64 |
| 1024×576 | 476.52 | **343.02** | **−133.50 s（−38.9%）** | 479.16 | 345.80 |
| 1024×1024 | 870.64 | **638.56** | **−232.08 s（−36.3%）** | 873.87 | 641.24 |

### ApxInf 线（apxinf generate-image，同 prompt/seed/步数）

| 档 | L0 Generated s | L1 Generated s | 总 δ（相对 L1） |
|---|---:|---:|---|
| 512×512 | 208.10 | **142.20** | **−65.90 s（−46.3%）** |
| 1024×576 | 478.46 | **329.99** | **−148.47 s（−45.0%）** |
| 1024×1024 | 894.32 | **623.24** | **−271.08 s（−43.5%）** |

**1328×1328（补充档，口径不同，未入 round-18）**：mflux stock→tip（BM64+sc0.25，ragged 之前）1610.17 → 1214.46 s（−24.6%，round-15 [锚定]，该档当时纯 step-cache：BM64 全回退 tiled 0/461）；叠加 ragged-M 后 1221.26 → 1179.66/1185.64 s（**−3.2%**，round-16/PR #216 [配对]）。ApxInf 1328²：prefetch off 1247.96 s vs on 1272.55 s（round-19，**热排序伪影，未配对**，见 §3 第 12 行）；无 L0 臂。

## 2. 归因：上游 vs 我们（δ 全部相对 L1）

来源：round-18 §3（分解约定预注册：denoise 加速 = 40×Δper-step 中位数；步数收益 = r×m_L1；encode 收益 = encode_L0−encode_L1；residual 如实入账）。

| 线 | 档 | 总 δ | 上游 step-cache | 上游 MPP+fused DiT | 我们 BM64 | 我们 prefetch | residual |
|---|---|---|---|---|---|---|---|
| mflux | 512² | −36.8% | −46.59 s（31.7%） | — | **−10.25 s（7.0%）** | — | −2.67 s |
| mflux | 1024×576 | −38.9% | −110.44 s（32.2%） | — | **−21.62 s（6.3%）** | — | +1.43 s |
| mflux | 1024² | −36.3% | −208.06 s（32.6%） | — | **−16.31 s（2.6%）** | — | +7.71 s |
| apxinf | 512² | −46.3% | −44.04 s（31.0%） | −20.66 s（14.5%） | — | **−0.39 s（0.3%）** | +0.81 s |
| apxinf | 1024×576 | −45.0% | −103.89 s（31.5%） | −36.84 s（11.2%） | — | **−0.38 s（0.1%）** | +7.35 s* |
| apxinf | 1024² | −43.5% | −196.66 s（31.6%） | −65.86 s（10.6%） | — | **−0.06 s（0.0%，门控关）** | +8.50 s* |

\* ApxInf 两档 residual +7.4/+8.5 s（Δ 的 5–6%）：ApxInf t=0 对 image forward 双求值（prepare 语义），朴素分解模型不含该项，方向与量级吻合；分解为近似约定，residual 如实入账 [未配对：机制解释为推断]。

### 2.1 上游贡献（L0→L1 内）

- **step-cache（TeaCache 语义，mflux 社区 PR #778/#779）**：两线三档一致 **−31.0% ~ −32.6%（相对 L1）**，是总增益的主项。我们的工作仅为：选比例 r=0.25、四例五维质量门控、owner override 后默认开启（round-10；`r=0.5` 质量 0/4 从不作默认，见 §3）。
- **MPP GEMM + fused DiT blocks（apxinf-metal 上游 PR #140/#152，`--model-variant` 单开关不可再分）**：ApxInf 线另 **−10.6% ~ −14.5%**。MPP-only 在三档均不被选中（fused 覆盖 1024..=4096 tokens）。

**结论（round-18 §4，owner 的怀疑成立）**：此前「stock→ours −26%」类表述中**约 4/5 来自上游 step-cache**；我们的引擎改动是相对 L1 的 −2.6% ~ −7.0%（BM64，随档缩小）量级。

### 2.2 我们的引擎改动（相对 L1；全部 bit-exact 类）

| 杠杆 | δ | 证据级别 | 来源 |
|---|---|---|---|
| mflux qmm **BM64 retile**（round 6/7，默认开，`QWENIMG_QMM_BM64=0` 回滚） | 相对 L1：512² **−7.0%**、1024×576 **−6.3%**、1024² **−2.6%**（round-18 分解）；原始配对：512² process geomean −5.93%/−5.37%（r6/r7 两对 AB/BA）、1024×576 −4.62%/−4.97% | **[配对]** | runs/qwen-image21-round6-qmm-tiles-20261106、round7-qmm-runtime-20261106；round-18 §3 |
| mflux BM64 **ragged-M**（round 16 / PR #216，tail masking + min-tail ≥32 行，`QWENIMG_QMM_BM64_RAGGED=0` 回滚） | 1328² **−3.2%**（1221.26→1179.66/1185.64 s）；512² −1.2%（150.38→148.53 s）；1024×576 ~0（M%64==0 门空转，两对配对证明 ±1.3% 为噪声） | **[配对]**（#216 口径：ragged off→on、其余默认开） | PR #216；runs/qwen-image21-round16-qmm-ragged-20261107（本线 op 级 −5.2%~−8.7% bit-exact；e2e 以另线为准）。注：round-18 分解未单列 ragged（其注记「三档 M%64==0 恒 no-op」指分解口径下无可分效应；与 #216 的 512² −1.2% 为不同口径，并列如实入账） |
| ApxInf text-encoder **prefetch**（round 17 ENABLE + round 19 小窗口+内存门改造） | long@512² ABBA：encode 14.149→10.938 s（**−3.21 s，−22.7%**）、Generated **−2.61 s（−1.49% e2e）**（round-19）；round-17 同档 −3.10 s/−2.0%（base 漂移，不相加）；短 prompt 档 encode −0.18~−0.50 s；round-18 分解 @comp 短 prompt −0.0~−0.3% | **[配对]**（ABBA）；1328² e2e δ **[未配对]**（§4） | runs/qwen-image21-round17-text-prefetch-20261107、round19-prefetch-small-window-20261108；apxinf-metal PR #44/#47 |
| ApxInf text-encoder **causal SDPA**（round 14，无 env 开关，L0/L1 两臂内均开 → 不入 L0→L1 分解） | text_encode −0.84 s（long@512² 配对 AB/BA，−5.6% of encode；e2e −0.38%）；微基准 35.5→15.7 ms/layer（T=2048） | **[配对]**（base `0b4fd318`，早于 baseline_pin，不相加） | runs/qwen-image21-round14-apxinf-longprompt-attn-20261107；apxinf-metal PR #36 |
| step-cache 集成工作（round 10：选档 + 质量门 + 默认开/回滚开关） | 上游杠杆本身的工程化；r=0.25 配对 −24.39%/−24.36% process（512²/1024×576） | **[配对]** | runs/qwen-image21-round10-step-cache-teacache-20261106 |

全部 KEEP 项的资源账：peak/RSS 不胀（各轮 falsifier F3 过）、swap 干净（round-18/19 全臂 swapouts +0）、RGB/PPM 位级命中冻结锚。

## 3. 已 STOP 方向清单（含证据）

| # | 方向 | 处置 | 关键证据 | 来源 |
|---|---|---|---|---|
| 1 | text-cache `mx.compile` 整段编译（#178/#181） | STOP | 窗口 +0.02%、process +0.31%、peak 5.81→9.96 GB；rusage 分解：utime −5 ms 但 stime 2.74→2.22 s、首 eval 一次性缺页 232,343（3.81 GB）——瓶颈是 eval 物化 ~6 GB 页的内核态缺页，不是 host 构图 | runs/qwen-image21-text-cache-m4-512-20261105；recipe `mlx-first-eval-window-rusage-before-compile`(ANTI) |
| 2 | step pacing / DVFS（#183/#185） | DIAGNOSED + STOP | #183 step drift 诊断 = DVFS Maximum→Medium（热漂移，非杠杆）；#185 pacing 净 **+1.98 s** → STOP | round-6 RESULT §1 引用（#183/#185/#187 原始记录在各 issue） |
| 3 | first-eval pre-touch（#187） | STOP | faults 搬家未回收，geomean +0.9543%（更慢） | round-6 RESULT §1 引用 |
| 4 | SDPA/attention 内核（round 8，8 个位级变体） | STOP | 控制带 −1.5~+0.8% 内无正效应（force-fused −0.75% 被 no-op 控制 −0.74% 互消）；stock 有效 **3.144/3.248 TFLOP/s = 87.1%/90.0%** 实测可达 BF16 GEMM 峰（3.609）；完美同数学内核上界 **0.47%/0.74% e2e**（假设 softmax 免费）< 配对协议重复性 1.6–2.7 pp 达 3–5× → 写码前定价关闭 | runs/qwen-image21-round8-sdpa-m4-20261106；recipe `attention-effective-tflops-prices-the-kernel-route`(ANTI)；重开条件见其 §15 |
| 5 | elementwise fusion / modulate hoist（round 9） | STOP | 512² 配对 ABBA process geomean **+0.378%（更慢）**（两对 +0.755%/+0.003%）；位级等价；机制结论（推断）：整步 `mx.compile` 已消解共享项 | runs/qwen-image21-round9-modulate-hoist-20261106；recipe `residual-add-norm-fusion` transfer |
| 6 | step-cache **r=0.5**（round 10） | STOP（质量） | 上界 −47.11%/−48.28% 但 A007 四例五维 **0/4 PASS**（伪影 hottest 24.75–116.55）→ 从不作默认；r=0.25 经 owner override 默认开（poster-zh-1024×576 局域伪影 hottest 12.74>8 记为**已知限制**，投诉先 `QWENIMG_STEP_CACHE_RATIO=0`） | runs/qwen-image21-round10-step-cache-teacache-20261106（#195 comment 6681781739）；recipe `step-reuse-ratio-needs-per-tier-semantic-review`(CONDITIONAL) |
| 7 | VAE untiled（round 11） | STOP | VAE 段 −43.7% 但 e2e 仅 −0.98%（VAE 占 1024² generate 1.77%）；peak **5.99→16.44 GB** > 16 GB + swap +227 MB + 非 bit-exact（PSNR 53.81 dB）——双 falsifier 命中 | runs/qwen-image21-round11-highres-path-baseline-20261106；recipe `vae-tile-removal-saves-little-at-image-scale-while-tripling-peak`(ANTI) |
| 8 | token-cap 512 文本截断（round 12） | STOP（语义） | 性能有效（per-step −5.2%、generate −10.1%）但 long-zh Vision 五维 **FAIL 5/5**（PSNR 11.685 dB，OCR 行级不等，正文/版式改变）；A007 四例 PASS 是「未截断无回归对照」非语义证据 | runs/qwen-image21-round12-long-prompt-per-step-20261106；recipe `token-truncation-speeds-attention-but-fails-long-infographic-semantic-review`(ANTI) |
| 9 | 长 prompt per-step attention（round 12/14 机制） | 无头可挖 | 落点 = attention（attn 占 per-step 差 92–98%，MLP 恒定）；ApxInf kv=1079→3058 边际 **~3.1 TFLOP/s ≈ 全引擎 ~3.5**（已在吞吐）；kv-concat 拷贝 ~40 ms/step 小项；text K/V 每请求只算一次（calls=1，无免费收益） | runs/qwen-image21-round12-long-prompt-per-step-20261106、round14 |
| 10 | 高分辨率 + 长 prompt 方向整体（round 15） | **NOT-WORTH（方向收敛）** | 方向内候选全部终局处置（§1 表）；1328² 首测无新触发条件（VAE 1.3% <5%、peak 持平 5.58 GB、swap +0、BM64 全回退为适用边界非新杠杆） | runs/qwen-image21-round15-hires-3tier-validate-20261107 §5 |
| 11 | 1328² 全窗口 prefetch（round 17 初版） | STOP→round 19 修复 | 初版 15.1 GB 全量预热在 16 GB 机换页（A 臂 +12.26M 页，窗口含合租 bench 存活期；环境归因未完全分离，owner 保守判 STOP）→ 门控 2304 关。round-19 小窗口+异步 purge+内存门后：默认路径 swapouts +0 / pageouts +43，门控放开 2304→6889 | runs/qwen-image21-round17-text-prefetch-20261107 §4、round19 §3 |
| 12 | 1328² prefetch e2e 收益（round 19） | **[未配对]** | tier B→A 单序 +24.59 s 为热排序伪影（A 起步已被 B 臂 21 min 加热，首步 40.2 vs 39.1–39.7 s/步，29 计算步累计 ≈+25 s）；encode −0.18 s 为正；**无偏锚 = 512² ABBA −1.49%**；1328² e2e δ 无配对证实 | runs/qwen-image21-round19-prefetch-small-window-20261108 §3 |

早期候选池（2026-10-11 campaign exp01–exp06：projection packing / modulation prep / sibling batching / decoded output projection / residency / block compilation）均 STOP/no-lead，单样本未配对，记录在 EXPERIENCE.md 与 `campaigns/qwen-image21-m4-12h-20261011-s01/`。

## 4. 剩余空间估计（值得/不值得再投入）

| 方向 | 剩余上界（已标价） | 判断 | 理由与重开条件 |
|---|---|---|---|
| **attention 内核**（per-step 主战场） | 完美同数学内核 ≤0.47%（512²）/0.74%（1024×576）e2e，且假设 softmax 免费 | **不值得** | stock 已在可达峰 87–90%；上界低于配对重复性 3–5×，写出来也无法被门禁区分于噪声。重开：GPU counters 发现非 softmax/matmul 缺口、MLX 升级改 steel/NAX 可用性（g17+）、shape/精度变更、协议分辨率 <0.4%（round-8 §15） |
| **VAE decode** | 占 generate 1.77%（1024²）/ 1.3%（1328²） | **不值得** | untiled 已 STOP（peak×2.7 + 非位级）。重开：更大档 VAE >5% 且不增 peak 的实现（round-11 §10） |
| **text-encoder 量化**（bf16+causal SDPA 等，未试） | 微基准 15.7→11.2 ms/layer ×36 ≈ **~0.16 s/请求** | **不值得** | 改数值 → 需 reviewed-tolerance 质量门（成本），绝对收益 ≪ ±1% 配对噪声带（round-14 §1 微基准） |
| **text_cache Q4 GEMM → MPP**（未试） | 微基准 ~1.09× ≈ ~0.8 s 一次性（512² 口径 ≈0.5% e2e） | **可选、低优先** | bit-exact 类候选，但需 padded-M 复核；与 BM64 padded-M 同源问题已由 round-16 ragged-M 解决大半（round-15 §5.4）。若做：单独一轮、按 padded-M 复核后再配对 |
| **prefetch 余项** | 理想重叠上界 4.40 s 已捕获 73%；余项 = embed 0.53–0.66 s + 每层固定开销 | **不值得** | embed 与固定开销不可重叠（round-19 §3 上界分析） |
| **step-cache r>0.25** | r=0.5 再 −47~−48%（相对 L0 口径，round-10） | **关闭**（非技术空间） | 质量 0/4；重开 = owner 新质量口径/新档位预注册矩阵（round-10 §10） |
| **>1328² 档（1664² 等）** | 未测；prefetch 档级门控仍关 | **不开** | 非实际需求（Lead 早已把 1328² 降为可选）；需求出现时先解冻门控再测 |
| **1328² prefetch e2e 配对** | ABBA 一轮即可闭合（~20 min/臂 ×4 ≈ 1.5–2 h） | **可选** | 当前仅有热伪影单序值 [未配对]；若 owner 要该档 e2e 结论，值得一次安静机窗 ABBA |

**总体判断**：该 target 的优化前沿已收敛（round-15 NOT-WORTH）。剩余可挖项全部是「低于协议可分辨阈值的理论空间」或「需 owner 质量/需求裁定的新档」。建议 owner 据此收尾此 cell（§6 提议）。

## 5. 复现入口

统一前提：Mac mini M4 16 GB 设备独占、双 Metal 锁（`/tmp/enginetailor-metal.lock` + `~/.cache/enginetailor/metal-measure.lock`，`orchestrate.lock_run`）、fresh process、trace OFF 出数、venv `/tmp/qwenane313`（CPython 3.13 / MLX 0.32.3 / mflux 0.22.0）；ApxInf 侧 `cargo build --release --features mlx --bin apxinf` + `DYLD_LIBRARY_PATH=<venv mlx/lib>` + `APXINF_QWEN_IMAGE_TIMING=1`。

| 杠杆 / 轮次 | 运行时开关（默认 → 回滚） | 复现命令 / 装置 | run 档案 |
|---|---|---|---|
| BM64 retile（r6/r7） | 默认开；`QWENIMG_QMM_BM64=0` 回滚（`enginetailor/backends/mlx_affine_qmm.py`） | op probe：`experiments/qwen-image21-qmm-tiles-20261106/probe_tiles.py`；e2e：`experiments/qwen-image21-timeline-m4-20261105/measure.py --candidate qmm-bm64-bk32-bn32` | runs/qwen-image21-round6-qmm-tiles-20261106、round7-qmm-runtime-20261106 |
| BM64 ragged-M（r16） | 默认开；`QWENIMG_QMM_BM64_RAGGED=0` 回退到 M%64 回退语义 | op probe：`experiments/qwen-image21-qmm-ragged-20261107/probe_ragged.py`；e2e runner：`run_round16.sh` + `analyze_round16.py` | runs/qwen-image21-round16-qmm-ragged-20261107；PR #216 |
| step-cache（r10） | 运行时默认 `--step-cache-ratio 0.25`；`QWENIMG_STEP_CACHE_RATIO=0`（或 `--step-cache-ratio 0`）回滚 stock | 装置 `experiments/qwen-image21-step-cache-20261106/`（README 入口）；质量驱动 `analyze_quality.py`；harness `measure.py --step-cache-ratio` | runs/qwen-image21-round10-step-cache-teacache-20261106 |
| text prefetch（r17/r19，ApxInf） | 默认门控开（`APXINF_QWEN_IMAGE_PREFETCH_MAX_IMAGE_TOKENS`=6889）；`APXINF_QWEN_IMAGE_TEXT_PREFETCH=1\|0` 双向强制（=0 精确 legacy）；`APXINF_QWEN_IMAGE_PREFETCH_WINDOW`（默认 1）、`_MAX_SWAP_MB`=3072、`_MIN_AVAIL_MB`=4096、`_PURGE`（默认开） | `experiments/qwen-image21-prefetch-small-window-20261108/`：`run_round19.py`、`analyze_round19.py`、`probe_window.py`、`summarize_probe.py`、`madvise_microbench.py` | runs/qwen-image21-round17-text-prefetch-20261107、round19-prefetch-small-window-20261108；apxinf-metal PR #44/#47 |
| causal SDPA（r14，ApxInf） | 无开关（常开） | round-14 装置 + `APXINF_QWEN_IMAGE_TIMING=1` 逐层分解 | runs/qwen-image21-round14-apxinf-longprompt-attn-20261107；apxinf-metal PR #36 |
| 三档组合验证（r15） | before：`QWENIMG_QMM_BM64=0` 且无 `--step-cache-ratio`；after：默认 + `--step-cache-ratio 0.25` | `experiments/qwen-image21-timeline-m4-20261105/scripts/run_round15_3tier.sh` + `analyze_round15.py` | runs/qwen-image21-round15-hires-3tier-validate-20261107 |
| **L0/L1 归因（r18，本总结基线）** | 见 §0 臂定义 | `experiments/qwen-image21-baseline-attribution-20261107/run_round18.py all`（12 臂，可断点续跑）+ `analyze_round18.py /tmp/r18` | runs/qwen-image21-round18-baseline-attribution-20261107 |
| SDPA STOP 证据（r8） | — | `experiments/qwen-image21-sdpa-20261106/probe_sdpa.py`（+ `run_probe.sh`） | runs/qwen-image21-round8-sdpa-m4-20261106 |
| elementwise fusion STOP（r9） | — | `experiments/qwen-image21-modulate-hoist-20261106/run_perf.sh` / `run_structure.sh` | runs/qwen-image21-round9-modulate-hoist-20261106 |
| VAE / 长 prompt / token-cap（r11/r12） | — | `measure.py --candidate vae-untiled` / `candidate_token_cap.py`（见各 RESULT §复现） | runs/qwen-image21-round11-highres-path-baseline-20261106、round12-long-prompt-per-step-20261106 |
| text-cache compile STOP（#181） | — | `experiments/qwen-image21-timeline-m4-20261105/candidate_text_cache.py`（`--candidate compile-whole`） | runs/qwen-image21-text-cache-m4-512-20261105 |
| 起始 timeline 与排序（#175） | — | `experiments/qwen-image21-timeline-m4-20261105/`（measure.py + crosscheck.py） | runs/qwen-image21-timeline-m4-512-20261105 |

原始 receipts / PPM / 探针 CSV 为本地 gitignored 证据（各 RESULT 的 raw_evidence 注记）；冻结参照 RGB/PPM 哈希在各轮 RESULT 锚表。

## 6. 状态更新提议（不擅自翻状态）

随本总结在同一 PR 中提出（owner 确认后才算数）：

- **CAMPAIGNS.md**：新增一条 dated「owner decision pending」——本 target 此前未在 CAMPAIGNS.md 登记 cell；提议以 round-15 NOT-WORTH 方向收敛 + round-18 归因 + 本总结为据，把 qwen-image21 M4 优化线记为**已收尾（frontier converged）**，不主张绝对 roofline 或外部引擎 parity。
- **BACKLOG.md**：新增 dated 条目，把 §4 各剩余方向登记为 TESTED_STOP / PARKED（含重开条件），无 ELIGIBLE 项；1328² prefetch ABBA 与 text_cache Q4→MPP 为仅有的两个「可选、低优先」项，需 owner 显式点单才开。

## 7. 限制与诚实边界

1. round-18 各臂为 fresh-process 单样本（非 ABBA 重复）；可信度由 7 组位级锚命中历史冻结参照 + 跨日复测一致（≤0.6%，§2 锚表/对照）支撑。BM64/step-cache/prefetch/causal-SDPA/ragged-M 各杠杆自身均有真配对（§2.2）。
2. ApxInf residual +7.4/+8.5 s 的 t=0 双求值解释为**推断**（分解为预注册近似约定）。
3. 1328²：mflux 侧 stock→tip −24.6% 与 ragged −3.2% 口径衔接为「round-15 之后、round-16 叠加」，未在同一轮重测整条链；ApxInf 侧无 L0 臂、prefetch e2e 未配对（热伪影）。
4. 质量复核的 reviewer 限制：round-10/12 的 Vision 五维判定基于 macOS Vision 客观证据 + 校准 diff 结构（worker 模型无图像输入），非人审/VLM；round-10 poster-zh-1024×576 伪影为已记录已知限制。
5. round-17 的 −2.0% e2e 与 round-14 的 −0.84 s encode 分别在 `abb623c4` / `0b4fd318` base 上测得，早于 baseline_pin，只作该杠杆自身配对 δ，不与 round-18 数字相加。
6. 本总结无新测量；如需复核仅用已有 receipt/日志（各轮 swap/peak 已入账）。
