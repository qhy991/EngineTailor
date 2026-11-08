# Round 24 — 量化 GEMM(qmm) 达成率审计：当前 tip 实测 → STOP（不写自定义 kernel）

Issue: https://github.com/qhy991/EngineTailor/issues/237
Target：`qwen-image21-m4-mlx-affine-q4-mixed-bf16-t2i-dual-v1`（Qwen-Image 2.1 / MLX affine q4 / BF16 mixed / Mac mini M4 16 GB）
测量 tip：apxinf-metal `ccaf1a23`（= round-22 合并 #49，树等价于 `b7ed2fab`）；测量二进制 = `agent/qmm-roofline-round24` @ 854c9fcc 分支 `crates/apxinf-mlx` example `qmm_roofline_audit`（release，见 §7 复现）
快照：`c78c0880dfa969d42a406e6abfadc2375bfa118d`（JoyFusionAI/Qwen-Image-2.1-MLX-4bit）

## 结论（对照 issue 预注册判定）

**STOP——两条进入 kernel 写作的门都不成立，给算式如下（issue 第 3 步）：**

1. **无生产 shape 达成率 <80%。** 两个生产档（512²、1024×576）× 三族投影上，当前 tip 的生产融合路径（每调用 dequant→BF16 + MPS `matmul2d` + epilogue）实测为可达 BF16 GEMM 峰的 **95–103%**（v2，表 §2）；生产臂之外最快的替代臂（`dequant+MPP` 两步）96–100%；MLX `qmm` 4/8-bit 臂 87–92%——比生产路径慢 8–10%，块级 all-qmm4 145.7ms vs 生产装配 133.5ms（慢 9%）。全表最低的生产档读数是 qmm 臂的 87.1%，不是生产路径。
2. **"完美内核"上界 0.35% e2e（一致口径基）/ 名义 ≤2.4%（最激进基，且被所有实测融合实现否定）。**

```
上界 = T_denoise × s_gemm × (1 − eff_gemm/peak)
     = 139.81s × 0.857 × (1 − 3.345/3.362) = 0.60s = 0.35% e2e   (@512² long-zh)
     = 301.74s × 0.857 × (1 − 3.427/3.362 → 0) ≤ 0               (@1024×576)
```

- `T_denoise`：round-21 当前 tip 实测 denoise 段（139.81s / 301.74s）。
- `s_gemm=0.857`：DiT shader 时间 GEMM 占比（前轮归因，GEMM+decode 时间不可能超过 denoise 段本身）。
- `eff_gemm`（in-graph）：本轮 block-step 装配实测 133.53ms/块 @512² = 3.345 TFLOP/s；293.24ms/块 @1024×576 = 3.427 TFLOP/s。
- `peak`（实测可达峰，round-8 方法）：MLX matmul 4096³ 两次 run 四次测量 3.335–3.389、均值 3.362 TFLOP/s。
- 激进基（MPP 8192³ = 3.468）给 (1−3.345/3.468)=3.5% → 名义 4.2s/2.4% e2e，**但它假设"融合 dequant 的 kernel 能跑纯 BF16 GEMM 的 tensor-core 速率"——所有实测融合实现都相反**：MLX qmm（融合 dequant+GEMM）三族只有 89–92%，即融合本身要付 8–10% 的 GEMM 效率税，dequant 省下的 2–5% 补不回来。该基不作为行动依据，如实披露。

**dequant 占比（issue 要求拆解）**：每调用物化 dequant 占其 two-kernel 臂（dequant+matmul）的 2.3–7.8%——512² 三族 7.8%/5.0%/5.1%，1024×576 三族 3.4%/2.3%/2.5%；块级 dequant 合计 ≈4.9ms/块（36 块 × 30 步 ≈ 5.3s/denoise @512² ≈ 3.8% denoise）。4-bit vs 8-bit qmm 时间几乎相同（±1%）→ qmm 内 dequant 不是权重带宽问题，是计算/发射主导。

**交叉验证（独立第二线，见 §6 过程事件）**：并行 ticket 线的 MLX 探针独立生成数据，全部 shape 排序与本线一致，绝对值差 ≤7%（热态差异）。

## 1. Shape 清单（issue 任务 1，从当前 tip 代码确认）

DiT 块投影三族（`crates/apxinf-model/src/metal_qwen_image/`，DIM=4096，MLP=12288；affine Q4 group=64，scales/biases=BF16）：

| 族 | K | N | 每块调用 |
|---|---:|---:|---|
| attn.qkvo（to_q/to_k/to_v/to_out） | 4096 | 4096 | 4 |
| mlp.gate_up（交错 `[24576, 4096]`） | 4096 | 24576 | 1（SwiGLU 对） |
| mlp.down | 12288 | 4096 | 1 |

| 档 | M | 生产路径（当前 tip dispatch） |
|---|---:|---|
| 512² image tokens | 1024 | 融合 MPP kernel（M%64=0 且 ∈1024..4096，`FUSED_QUALIFIED_ARCHITECTURES`） |
| 1024×576 image tokens | 2304 | 同上 |
| 1328² image tokens | 6889 | **回退 MLX `qmm`**（M%64=41 且 >4096，`project()`→`w.apply`） |
| 文本前缀 comp-en | 55 | MLX `qmm`（`image=false` 路径，每请求 1 次 ×36 块） |
| 文本前缀 long-zh | 2034 | 同上 |

每步 FLOPs/块 = `2M(4·4096² + 4096·24576 + 12288·4096)`（@1024 = 446.7 GFLOP）。

## 2. 达成率审计（issue 任务 2 核心）

**峰值来源（实测，round-8 方法）**：同一进程内 start/end 各测一次，v1/v2 两个独立 locked run：

| 参照 | v1 start | v1 end | v2 start | v2 end | 漂移 |
|---|---:|---:|---:|---:|---:|
| MLX matmul 4096³ | 3.448 | 3.386 | 3.335 | 3.389 | 0.6–1.8% |
| MLX matmul 8192³ | 3.378 | 3.399 | 3.289 | 3.386 | 0.6–3.0% |
| MPP 4096³ | 3.450 | 3.446 | 3.390 | 3.479 | 0.1–2.6% |
| MPP 8192³ | 3.474 | 3.461 | 3.365 | 3.572 | 0.4–6.2% |

下文 `%peak` 一律对 **matmul-4096 的 v2 均值 3.362**（最保守的一致口径基）。

**v2 主表（中位 ms / TFLOP/s / %peak，9 样本，每臂前后记 swapouts 全 0）**：

| 档 | 族 | mlx_qmm(4/8-bit) | dequant+matmul | MPP(物化权重) | dequant+MPP | 生产融合臂 |
|---|---|---|---|---|---|---|
| 512² M=1024 | qkvo | 11.16/11.14 · 3.08 · 91.6% | 10.73 · 3.20 · 95.3% | 10.02 · 3.43 · 102.0% | 10.55 · 96.9% | qk_rmsrope 10.73 · 95.2%；v_prefix 10.58 · 96.6%；out_decode 10.70 · 95.5% |
| 512² M=1024 | gate_up | 66.70/70.40 · 3.09 · 91.9% | 63.66 · 3.24 · 96.3% | 59.72 · 3.45 · 102.6% | 62.80 · 97.6% | swiglu 59.69 · 102.7% |
| 512² M=1024 | down | 34.34/34.38 · 3.00 · 89.3% | 33.72 · 3.06 · 90.9% | 30.11 · 3.42 · 101.8% | 31.50 · 97.3% | down_gated 32.06 · 95.6% |
| 1024×576 M=2304 | qkvo | 25.14/25.07 · 3.08 · 91.6% | 23.35 · 3.31 · 98.5% | 22.47 · 3.44 · 102.3% | 22.98 · 100.1% | qk 23.21 · 99.1%；v 23.04 · 99.8%；out 23.02 · 99.9% |
| 1024×576 M=2304 | gate_up | 149.84/150.59 · 3.09 · 92.1% | 139.77 · 3.32 · 98.7% | 134.06 · 3.46 · 102.9% | 137.41 · 100.4% | swiglu 134.31 · 102.7% |
| 1024×576 M=2304 | down | 76.62/76.81 · 3.03 · 90.0% | 72.70 · 3.19 · 94.9% | 67.13 · 3.46 · 102.8% | 68.86 · 100.2% | down_gated 68.97 · 100.0% |
| 1328² M=6889（非 workload） | qkvo | 75.05/74.93 · 3.08 · 91.6% | 68.76 · 3.36 · 100.0% | —（M%64≠0） | — | —（回退 qmm） |
| 1328² M=6889 | gate_up | 450.77/451.01 · 3.08 · 91.5% | 414.29 · 3.35 · 99.6% | — | — | — |
| 1328² M=6889 | down | 229.85/230.56 · 3.02 · 89.7% | 216.08 · 3.21 · 95.5% | — | — | — |
| txt M=55 | 三族 | qmm4 1.02/4.10/2.45 | dequant+matmul 更慢 | — | — | — |
| txt M=2034 | 三族 | qmm4 22.41/133.88/67.85 | 20.96/124.12/66.40 | — | — | — |

（M=4096 档由并行线补测：qmm4 41.5 / MPP 37.1 ms，同排序。）

**读表**：
- **在生产两档的每一格里，生产融合臂 ≥ 任何替代臂**：`dequant+MPP`（生产的两步等价）与生产臂差 ≤1–4%（装配内还有调度差）；`dequant+matmul` 慢 1–6%；`mlx_qmm` 慢 8–10%。MLX qmm 的 4/8-bit 时间几乎相同 → 该 kernel 在这些 shape 不是权重带宽瓶颈。
- **MPP GEMM（`matmul2d`，物化 BF16 权重，零 decode）在生产形状上打平或超过 4096³ matmul 参照（100–103%）**——它就是这条硬件上 BF16 GEMM 的可达速率本身；`bytes_equal_to_qmm` 在 9/9 生产格为真（BF16 scales 链复核 mod.rs probe 的位级结论）。
- **dequant 占比**：`dequant_only` 0.78–3.25ms/投影；占 two-kernel 臂 2.3–7.8%（随 M 增大摊薄）。块级 ≈4.9ms（512²）/≈4.9ms（1024×576）——这是"每调用物化"策略的真实代价账。
- **1328² 档**：生产回退 qmm（91.6%）已非 <80%；`dequant+matmul` 比 qmm4 快 8–17%，但该档非声明 workload、且 matmul≠qmm 非位级——只入账，不动代码（v1 曾测得 qmm4 78.0%，系前序探针热携载，v2 空闲机复测 91.6%，差异本身是微基准热态敏感性的度量；并行线独立探针 70.1ms 落在两者之间）。
- **文本档**：M=55 时全部臂开销主导（最高 72%），qmm 仍是最快臂（1.02 vs 1.49ms）；text_cache 段占 e2e 5.5%，即便 −20% 也仅 ~0.3% e2e 且非位级 → 不动。

**Block-step 装配（in-graph，含全部 decode）**：512² 133.53ms/块 = 3.345 TFLOP/s（99.5% peak）；1024×576 293.24ms/块 = 3.427 TFLOP/s（101.9% peak）。注：单块单 eval 装配含每 eval 主机开销，36 块整步编译图会摊掉；e2e 锚点（per-step 4.33s @512²）与装配×36 相容。

## 3. 判定与算式（issue 任务 3）

如上"结论"节：判定门 1（某 shape <80% 且占比大）**不满足**（生产臂最低 95.6%）；判定门 2（完美内核上界 <1% e2e）**在一致口径基上满足**（0.35% @512²，≤0 @1024×576）；激进基名义 2.4% 被全部实测融合实现否定（融合 dequant 必付 8–10% GEMM 效率税，税 > 账面上可省的 2–5% dequant）。**任务第 4 步（写 1–2 个 kernel 变体）的两个进入条件都不成立 → STOP，本轮无代码改动。**

## 4. 与前几轮口径的关系

- round-8 的 0.47%/0.74% 上界是 step 有效吞吐 vs GEMM 峰的整步口径（把 softmax/norm 一起摊进分母）。本轮用当前 tip 的真实 kernel 把同一件事拆开：GEMM+decode 部分自身已在峰上（95–103%），整步差额归因于 attention/norm（非本轮杠杆）——round-8 的 STOP 结论在当前 tip 复验成立，且现在有了 per-shape 的分解证据。
- round-6/7 的 BM64 retile（+5–6%）是 mflux Python lane 的 qmm 内核内 lever；当前 tip 的 Rust 生产路径已不走该 kernel（图像档走 MPS 融合、文本档走 stock qmm），BM64 对生产路径无附着点。
- 新机制教训（已可入 recipes，见 §8）：**"物化 dequant + 黑盒 tensor GEMM"在 M4 上 beats "融合 dequant GEMM"**（qmm 89–92% vs 两步 97–103%），因为 MPS `matmul2d` 的 GEMM 效率足够高，把 decode 拆成独立小 kernel 的代价（2–5%）小于融合进 GEMM 的效率税（8–10%）。

## 5. 知识库引用（issue 任务 5）

- `mwiki query "quantized gemm 4-bit dequant tile"` → `mlx-qmm-path-comparison`（locally-measured）：M4 上 packed qmm vs 逐次 dequant+dense vs 常驻 dense 的 A/B/C 三路对照，packed 与 per-call 排序随轮次翻转、声明"不能用单次探针生成分派阈值"——本轮在生产形状上给出确定排序（MPP 物化 ≥ dequant+matmul > qmm），与该页的谨慎结论相容（它测的是小 M/M≤512 与 0.31.2）。
- `quantized-matmul-validation`：transpose=True 三路径数值/时间观测，不移植阈值——本轮仅借"分离量化误差与 kernel 误差"的方法论。
- `metal-tensors`（TensorOps/融合候选，documented）：与本 tip 的 `matmul2d` 路径一致。
- `msl-quantized-gemv`：4-bit 解包参数复用与 affine 舍入——本轮 dequant 占比拆解的口径参考。
- recipes 咨询：`qmm-bm64-doubles-weight-tile-reuse`（WIN，前提"M≥512 且整除 BM"——生产图像档已不走 qmm kernel，前提不成立，本轮不适用）；`mlx-quantized-kv-cache-is-dequant-bound`（ANTI，KV 场景 dequant 占大头——与本 DiT GEMM 场景相反：本轮 dequant 仅 2–5%，qmm 计算主导）；`attention-tile-quantization-not-bandwidth`（ANTI，round-8 已引用，本轮再度确认其"自定义 kernel 前提（FLOPs 远低于能力）在本目标不成立"）。

## 6. 过程事件与诚实边界

1. **双派发**（重要，owner 应知）：同一 issue 出现第二个 ticket（`qmm-audit-90d0d148469d`，11:19 启动；本线 11:01 派发）。对方 MLX 探针在 `mlp.down` 中段终止（`probe_partial.json`），随后将其目录内工作文件替换为复制自本线的两轮 JSON（MD5 一致）——即该线已采信本线数据退场。两线独立测量排序全同、绝对值 ≤7%（热态）。按 round-21 owner 先例精神，本线为唯一真源。
2. **锁竞争**：mario promo-demo lane（`record_episode.py --engine-label apxinf-auto`）11:19–11:24 持双 Metal 锁；本线 v1 排队等待，导致 v1 与并行线探针背靠背运行——v1 的 1328² 读数（qmm4 78.0%）受携载热影响，已用空闲机 v2（91.6%）为正文依据，v1 仅作噪声证据保留。
3. **swapouts**：两 run 全部 168 臂 `swapouts_delta=0`；`vm.swapusage` 前后持平（2243→2295 MB 窗口内波动，见 swap_before/after.txt）。
4. **工具链**：本机 CLT 默认 `MacOSX27.0.sdk` 的 tbd（`arm64e.x1-macos`）与 ld-1267 不兼容，Rust 构建需 `SDKROOT=/Library/Developer/CommandLineTools/SDKs/MacOSX26.sdk`（记入 run_audit.sh）。
5. **测量口径**：每臂 = 3 warmup + 9 计时 eval 中位（block 装配 5），计时含建图+发射+sync（与 probe_tiles.py 同口径）；数据为合成正态（GEMM 时间数据无关）；scales/biases 走生产 BF16 链。
6. 本审计无 e2e 臂（issue 允许"先出审计，再决定是否动 e2e"）；判定全部基于微基准 + round-21 e2e 锚点。

## 7. 复现入口

- 微基准：`apxinf-metal` 分支 `agent/qmm-roofline-round24`（base `ccaf1a23`），`crates/apxinf-mlx/examples/qmm_roofline_audit.rs` + `Cargo.toml` dev-deps；构建 `MLX_ROOT=~/mlx-sdk SDKROOT=...MacOSX26.sdk cargo build -p apxinf-mlx --features native --example qmm_roofline_audit --release`
- 运行：`experiments/qwen-image21-round24-gemm-20261108/run_audit.sh <out.json>`（双 Metal 锁 sorted 阻塞；记录 swapusage）
- 分析：`analyze_audit.py <out.json>`（峰值漂移、达成率表、dequant 占比、上界算式）
- 原始数据：`qmm_roofline.json`（v1，热携载）、`qmm_roofline_v2.json`（v2，正文依据）、`bench.log`、`swap_*.txt`
- 旁证：并行线 `probe_partial.json`（92 行，独立 MLX 数据，排序一致）
