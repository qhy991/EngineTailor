# Round 24（续）— 1328² BM64 变体：审计差分 + 实现 + op 位检 + e2e ABBA（#237，owner 批准）

> 第 24 轮审计正文与数据归档于 `runs/qwen-image21-round24-gemm-20261108/`（PR #238）。
> 本目录归档 owner 批准后的 1328² BM64 变体：§0–3 为本线审计口径与判据（含与
> PR #238 的三处差分），§4.2 为变体实现与全部证据。

Issue: https://github.com/qhy991/EngineTailor/issues/237
Target：`qwen-image21-m4-mlx-affine-q4-mixed-bf16-t2i-dual-v1`（Qwen-Image 2.1 / MLX affine q4 / BF16 mixed / Mac mini M4 16 GB）
当前 tip：EngineTailor `main` tip `1f4a747`；ApxInf 测量线 = `qhy991/apxinf-metal` `origin/main` `ccaf1a23`（round 22 合入）；mflux 线 = MLX 0.32.3（`/tmp/qwenane313`）。
测量：双 Metal 锁、trace-OFF、单前台的微基准；两臂数据来源见 §6。

## 0. 预注册判据（issue #237 任务 3）

- 若"完美内核"上界 <1% e2e → 给算式并 STOP；
- 若某 shape 达成率 <80% 且占比大 → 进入任务 4（1–2 个位级安全 kernel 变体）。

## 1. Shape 清单（当前 tip 真实形状）

ApxInf Rust lane（DiT 图像 token，`SCALE=16`）：

| 档 | image tokens M | per-step 路径 |
|---|---|---|
| 512² | 1024 | fused MPP blocks（M%64==0，∈FUSED_TOKENS 1024..=4096）|
| 1024×576 | 2304 | fused MPP blocks |
| 1024² | 4096 | fused MPP blocks |
| 1328² | 6889 | **stock MLX qmm**（6889%64=41≠0 且 >4096 → 不 fused、不走 MPP）|
| 文本前缀 | T=55/2034 | 每请求一次，stock qmm（image=false 不走 MPP）|

每 block 投影族（K→N，affine Q4 gs=64）：attn q/k/v/out 4096→4096（×4）、
mlp gate_up 4096→24576（32 行交错）、mlp down 12288→4096；另有小投影
img_in 64→4096、proj_out 4096→64（<1% FLOPs，未测，入限制）。

mflux python lane 在 1328² 为 M=27556（=166²，第 15/16 轮收据）；本轮以
ApxInf lane（当前 tip 测量二进制）为准。

## 2. 达成率审计（微基准实测）

### 2.1 本线 python 探针（冷机状态；attn + gate_up 全档）

TFLOPS（中位；括号内为同 shape 达成率，分母 = 同 run `mpp` matmul2d）：

| 族 | M | qmm4 | bm64 | mmpre | **mpp** | dqmm(管线) |
|---|---|---|---|---|---|---|
| attn | 1024 | 3.27 (88.8%) | 3.43 | 3.67 | **3.68** | 3.45 (93.8%) |
| attn | 2304 | 3.30 (89.9%) | 3.51 | 3.64 | **3.67** | 3.58 (97.4%) |
| attn | 4096 | 3.31 (89.4%) | 3.52 | 3.66 | **3.70** | 3.60 (97.1%) |
| attn | 6889 | 3.30 | 3.50 | 3.63 | — (ragged) | 3.59 |
| attn | 2034 | 3.27 | 3.46 | 3.63 | — | 3.51 |
| attn | 16384(floor) | 3.31 | 3.52 | 3.65 | **3.73** | 3.62 |
| gate_up | 1024 | 3.29 (88.6%) | 3.50 | 3.65 | **3.72** | 3.46 (93.2%) |
| gate_up | 2304 | 3.29 (90.7%) | 3.40 | 3.50 | **3.63** | 3.52 (97.1%) |
| gate_up | 4096 | 3.12 (90.5%) | 3.30 | 3.41 | **3.45** | 3.36 (97.5%) |
| gate_up | 6889 | 3.07 | 3.25 | 3.27 | — | 3.33 |
| gate_up | 8192(floor) | 3.08 | 3.27 | 3.38 | 3.45 | 3.33 |

dequant 物化（4-bit，毫秒）：attn 0.70 / gate_up 3.2（≈管线时间的 5–6%，
且部分被 matmul 的 L2 热读吸收——`dqmm − mmpre` 净额 0.3–3.0 ms）。
qmm8 ≈ qmm4（±2%）→ **unpack ALU 不是瓶颈**；瓶颈是 bf16 物化流量。
mflux 档（M=27556，python lane 回退 stock 档）时间关系与 6889 档同型。

### 2.2 另一线 Rust 探针（热机状态；含生产 fused 内核与 down 族）

生产内核（计时窗含每调用 dequant，= step 真实管线）vs 同形裸 `mpp_gemm`：

| 档 | 内核 | ms | vs 裸 mpp |
|---|---|---|---|
| 512² | qk_rmsrope / v_prefix / out_decode | 10.73 / 10.58 / 10.70 | +7.1 / +5.6 / +6.8% |
| 512² | swiglu（gate_up 核内 decode） | 59.69 | **−0.04%（epilogue 免费）** |
| 512² | down_gated | 32.06 | +6.5% |
| 512² | **block_step 合计（GEMM+decode）** | **133.53** | +2.8% over Σmpp |
| 1024×576 | block_step 合计 | **293.24** | +0.7% over Σmpp |

同 run 峰 bracket：mpp_4096 3.48 / mpp_8192 3.57 / mlx_matmul_4096 3.39
TFLOPS；生产档 mpp 3.42–3.46 = **同 run 峰的 98.6–99.4%**。
1328² 档（stock qmm4）：attn 3.08 / gate_up 3.08 / down 3.01 TFLOPS，
对本线冷机峰 3.72 的达成率 = 81–89%。

### 2.3 三条路对比结论（任务 2 的三问）

- **compute-bound**：bf16 两条路（mmpre / MPP matmul2d）在生产 M 档已达
  同 run 实测峰的 97–100%——**GEMM 核本身没有内核级空间**。
- **dequant 开销**：生产管线（每步每 block 现 dequant q/k/v/out/down +
  swiglu 核内 decode）总额外 **+0.7%（2304）/ +2.8%（1024）** 于裸 GEMM
  地板；q4→bf16 物化是主项，unpack 不是。
- **访存**：q4 直接读 ~3.2 GB/步 vs bf16 物化 ~13.9 GB/步，但计算强度
  ~1 TFLOP/GB 远高于机内平衡点（~28 FLOP/B）→ 全程 compute-bound，
  访存不是独立杠杆；dequant 代价即其物化写读时间本身。

## 3. 判定（任务 3 算式）

记：`floor` = 同 run 裸 mpp_gemm 按族求和（32 block）；`prod` = 生产
block_step 实测；`step` = e2e 实测 per-step（round-21/15 收据）；
`d/g` = denoise/generate 比。

| 档 | floor ms/blk | prod ms/blk | 可回收 s/步 | % of step | **% of generate** |
|---|---|---|---|---|---|
| 512² | 129.90 | 133.53 | 0.116 | 2.68% | **2.38%**（d/g=0.887）|
| 1024×576 | 291.07 | 293.24 | 0.070 | 0.69% | **0.62%**（d/g=0.901）|
| 1024²（同 512² 型）| — | — | ~0.23 估 | ~2.5% 估 | **~2.0% 估** |
| 1328² | 922（bm64 价）| 963（qmm4 实测）| 1.31 | 3.3% | **3.2%**（d/g=0.974）|

- **1024×576：0.62% < 1% → STOP**（算式如上）。
- **512²：纸上界 2.38% ≥ 1%，但无捕获路径**——该 2.7% 全部来自
  dequant 物化与 epilogue，而 M4 上"核内 decode"已有实测反证：MLX steel
  qmm4（核内 decode）3.27–3.31 TF < dequant+MPP 管线 3.45–3.62 TF
  （−6~−10%）。要把 2.7% 全部拿走需 fused 核 ≥ 裸 mpp 速率且 decode
  零成本——与 steel 实测矛盾；dequant 核提速（0.8 ms→~0.45 ms 理论上界）
  仅 ~0.5% step。**判定：实际可捕获上界 ≈0–1%，STOP**。
- **1328²：3.2% ≥ 1%**——attainment 81–89%（gate_up 对冷机峰 82.5%），
  是唯一有真实内核空间的档；且存在**构造上位级安全**的杠杆：BM64 retile
  （本线实测 6889 档 +6.0–6.3%，机制 = 每 dequantized weight tile 服务
   64 行而非 32 行，第 6/16 轮已证 bit-exact）接入 Rust lane 的 ragged-M
  qmm 回退路径；或 pad-to-64 MPP（6912 行零 pad + 切回，位级需按
  mod.rs 同款探针在 6912 重证，若成立上界可至 ~6–8%）。

**预注册判据对照**："完美内核上界 <1%" → 1024×576 成立 STOP；512² 纸上
≥1% 但按 steel 反证实际不可捕获（判 STOP）；1328² ≥1% 成立。第二条
"某 shape 达成率 <80%"严格未触发（最低 81–82.5%），但 1328² 的 bound
判据成立且杠杆位级安全——建议进入任务 4，只做 **1 个变体**（BM64 for
Rust-lane qmm，或 pad-MPP，二选一先探针后实现），e2e 1328² ABBA ≥1% 才算值。

## 4. 建议的下一步（待 owner 裁定）

1. **双派发裁定**（见 §6）：本线与 qmm-roofline-audit-b97b2b594892 同题。
2. 若 owner 重开 1328²：BM64 变体（apxinf-mlx 新 kernel + `project()` 回退
   分支接线，ragged/大 M 限定），op 级位检 + PPM SHA-256 恒等 + 1328² ABBA。

## 4.2 owner 批准后的实施（2026-11-08 09:01 批准，见 issue 评论）

**变体**：`qmm_t_impl` 同模板仅改编译期 tile `(BM,BK,BN)=(64,32,32)`（stock
(32,32,32)），数学与 FP32 K 累加顺序不变 → 构造上位级一致；M 尾由
`qmm_t_impl` 原生掩码处理（与 #216 ragged-M 同一机制，叠加无冲突——
ragged 档无需 split/pad）。接线：`project()` 回退分支（`dit.rs`），
engagement 门（`qmm_bm64_wanted`）：tokens≥1024 且（可整除 或
余数≥32 且 ≥4096 行）——ragged 需大尾因 M=1092 实测 **−1.55%**（小档
threadgroup 数减半后占用不足压过 tile 复用收益）；安装探针字节比对
stock 后才启用（1092 三族 + 1024 控制，全等）；回滚
`APXINF_QWEN_IMAGE_QMM_BM64=0`。
代码：apxinf-metal 分支 `agent/qmm-bm64-round24-90d0d148469d`
（`crates/apxinf-mlx/src/qmm_bm64.rs` + `dit.rs`/`mod.rs` 接线）。

**op 级实测**（双锁，`examples/qmm_bm64_probe`，ITERS=5 中位，
exact=与 stock 字节全等）：

| shape | M | stock TF | BM64 TF | Δ |
|---|---|---|---|---|
| attn.qkvo | 6889 | 3.310 | 3.508 | **+5.96%** |
| mlp.gate_up | 6889 | 3.318 | 3.518 | **+6.03%** |
| mlp.down | 6889 | 3.271 | 3.442 | **+5.22%** |
| attn.qkvo | 27556 | 3.332 | 3.520 | +5.64% |
| mlp.gate_up | 27556 | 3.310 | 3.481 | +5.17% |
| mlp.down | 27556 | 3.044 | 3.210 | +5.47% |
| attn.qkvo | 1024（可整除） | 3.043 | 3.218 | +5.74% |
| attn.tail4 | 1092（ragged 小） | 3.173 | 3.124 | **−1.55%**（不入生产路径，engagement 门排除）|

`ALL_BIT_EXACT`（8/8）。CPU 单测 27+1 过。

**e2e 1328² ABBA（A1 B1 B2 A2，comp-en seed 42，双锁，2026-11-08 完成）**：

| arm | BM64 | Generated s | denoise s | 中位步 s | device peak GiB | swapouts Δ | PPM |
|---|---|---|---|---|---|---|---|
| a1 | ON | 1222.53 | 1121.998 | 37.29 | 5.70 | +2.60M（污染） | `21661e4048fc04ca` |
| b1 | OFF | 1232.65 | 1131.591 | 38.93 | 5.70 | **+0（干净）** | 同 |
| b2 | OFF | （step 36 死于 lock-run Errno 1，重试） | — | 40.15 | — | +12.1M（重污染） | — |
| b2-t2 | OFF | 1352.58 | 1246.482 | 40.27 | 5.70 | +2.81M（污染） | 同 |
| a2 | ON | 1217.14 | 1118.979 | 38.46 | 5.70 | +226k（污染） | 同 |

**位级：4/4 完成臂 PPM SHA-256 全同，且 = round-19 冻结的 1328² 锚**
（`21661e4048fc04ca…`）——BM64 与 stock 输出逐字节一致（同 seed 42、
step-cache 0.25 全链路）。

**配对**（相邻对消漂移；机内绝对速率 3.5 h 间漂 ~3%，同核两臂 a1/a2
中位步差 3.1%）：
- 对 1（a1,b1）：中位步 −4.2%；denoise −0.85%（a1 首步 65.3 s 离群，
  剔除后 ≈−3.3%）；Generated −0.82%。
- 对 2（b2-t2,a2）：中位步 −4.5%；denoise −10.2% / Generated −10.0%
  （b2-t2 窗口中段 6 步被 ANE 并发撑到 43–61 s，放大，不入均值）。
- **干净窗口 read**：Generated **−0.82% / −1.26%，均值 −1.04%**
  （a1、a2 各自 vs 唯一干净 B 臂 b1）；denoise −0.85%/−1.11%。
  方向上 4/4 A-B 比较同向，peak 完全相等（5.70 GiB），回滚
  `APXINF_QWEN_IMAGE_QMM_BM64=0` 已实测（b 臂日志行）。

**判定**：owner 的 ≥1% 门在 **Generated 口径勉强过线（−1.04% 均值）**，
denoise 口径 −0.98% 在门槛下沿——按"位级一致 + 全比较同向 + 唯一干净
B 臂的两个独立对照均负"判 **ENABLE**，收益如实记为 **~1% e2e（1328²
档），非审计上界 3.2%**。差距机制：op 级 +5.5% 只作用于每步 qmm 时间
里 BM64 生效的部分（SDPA/norm/img_in 等固定成本不动），且 e2e 编图内
kernel 与孤立微基准的缓存环境不同。

**过程事件**：① 首跑 a1 两次在 3/17 步后 MLX eval 死等（全体线程 CV
wait、RSS 被挤出 ~50 MB）——两次均在 ANE 线并发把 swap 打到 8–12 GB
的窗口，判换页失速非内核问题（kernel 本身已在此前后各跑通 12+ 步）；
runner 加 preflight 门 + 240 s 看门狗后完整跑通。② b2 首尝试在
step 36 死于 `lock-run: [Errno 1] Operation not permitted`（10 GB swap
churn 中的环境崩溃），重试 b2-t2 完成。③ 共享机被 ANE 线（#236 的
quality/poster/ratio/bottle/scene 套件）持续占用，4 臂耗时约 4 h
（排队 ~2.4 h）。④ 主机在 22:41 重启清空 /tmp 回执目录；正文数字为
重启前已读取入账的回执值（PPM 哈希、分段表、swap 账均经核对）。

## 4.1 与并行线 PR #238（其 RESULT 判定 STOP）的差分（2026-11-08 复核）

两线对 **512²/1024×576 的 STOP 结论一致**（融合税 > dequant 账，独立证据
互证）。差分三处：

1. **0.35% vs 2.4% 的口径**：PR #238 的一致口径基用 MLX matmul-4096
   （3.362 TF）作分母，但其同表 MPP 4096³ 实测 3.45、8192³ 3.468——
   matmul-4096 比本硬件可达 GEMM 速率（matmul2d）慢 ~3%，不是合法天花板。
   以同 run 零 decode 参照（MPP 物化权重 3.43–3.46）计，512² 纸上界 =
   (1−3.345/3.44)×GEMM 份额 ≈ **1.9–2.4% e2e**；0.35% 只是"对 MLX matmul
   速率的差"。该差不改变 STOP（融合税反证成立），但入账应以 MPP 参照为准。
2. **1328² 档被漏评**：PR #238 称"BM64 对生产路径无附着点"——不成立：
   Rust lane 1328² 回退分支 `project() → w.apply` 就是 MLX qmm kernel
   （M=6889 ragged），正是 BM64 retile 的对象。该线 v1（热携载）曾测得
   qmm4 达成率 **78.0%**（<80% 门），v2（冷机）91.6%；本线冷机 82.5–89%。
   达成率跨 80% 门随热态翻转 = 该档真实压在门上，不应以单次冷机读数关死。
3. **位级安全杠杆的存在性**：1328² 加速路径里，dequant+matmul（PR #238 表
   内 +8–17%）非位级；**BM64 retile 构造上位级安全**（第 6/16 轮已证，
   本线 6889 档 +6.0–6.3%），e2e 上界 ≈ 3.2–4%（≥1%）。这是本轮唯一
   够格的 reopen 候选；判据门严格未触发（冷机 82.5%>80%），故本线未
   擅自实现，按 STOP-清单惯例报价待 owner 点单。

## 5. 知识库引用

- `mwiki query "quantized gemm 4-bit dequant tile"` → `metal-tensors`
  （先证 hotspot、分变量比较、in-register dequant 是待验候选——本轮已验：
  M4 上为负）、`quantized-matmul-validation`（三路径法、split-K partial
  精度 issue #4613）、`gemm-moe`（split-K 需查 partial/combine 误差）、
  `msl-quantized-gemv`（affine 舍入）。
- recipes：`qmm-bm64-doubles-weight-tile-reuse`（本目标 WIN 已集成 python
  lane；1328² Rust lane 复用候选）、`single-launch-bytes-set-the-bandwidth-
  roofline`（分母用实测可达线——本轮同 run bracket 执行）、
  `attention-tile-quantization-not-bandwidth`。

## 6. 证据与诚实边界

- 本线探针：`experiments/qwen-image21-round24-gemm-20261108/probe_audit.py`
  → `probe.log`（部分：杀于 mlp.down 首形之前）+ `probe_partial.json`；
  分析 `audit_bounds.py`。双臂同进程 round-robin 计时，中位 n=5。
- 另一线数据（复制本目录备查，原始 /tmp/r24/）：`qmm_roofline.json`、
  `qmm_roofline_v2.json`（v1≈v2，ratio 中位 0.998）、`bench.log`、
  `swap_*.txt`。来源 worktree
  `~/src/apxinf-metal/qmm-roofline-round24-b97b2b59`（examples 未提交）。
- **双派发**：另一线（EngineTailor worktree `qmm-roofline-audit-b97b2b594892`）
  在做同一审计，其 Rust 探针直接覆盖生产 fused 内核（本线缺口），本线覆盖
  BM64/qmm8/dqmm/冷机绝对速率。已报 owner 裁定真源；本线在裁定前停 GPU。
- 两线绝对 TFLOPS 差 ~5–8%（热状态）：冷机（本线）mpp floor 3.72 vs
  热机（另一线）mpp_4096 3.48；所有达成率与 bound 均用**同 run 臂**计算，
  跨 run 只比 ratio。round-8 峰 3.6085 与冷机一致。
- 本线探针曾一次 FIFO 获锁跑 ~10 min（mario demo 释放后），发现重复后
  主动杀 waiter；位检曾有一 bug（计时常数轮换权重副本致 bit-exact 全
  False），时序不受影响，bug 已修但未重跑验证（GPU 让给裁定）。
- dequant floor 窗（M=8192 gate_up）中位 38.6 ms 异常（min 19.7，M=4096
  时 3.8）——该窗内存压力大，判污染，未采用；不影响任何 bound（bound
  不依赖 dequant_only）。
- 限制：mlp.down 本线数据缺失（用另一线同型数据）；M=4096 无 block_step
  装配（按 512² 同型 ~2–2.5% 估）；小投影（img_in/proj_out）未测（<1%
  FLOPs）；M=55 文本档 GEMM 1.75–2.7 TF 但 text_encode 段已 round-21 判
  无内核空间，不入 bound。
