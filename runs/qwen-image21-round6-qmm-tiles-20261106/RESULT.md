---
title: Qwen-Image 2.1 M4 qmm tile BM64 — KEEP/ENABLE + major-WIN：位级一致的投影 GEMM 提速 5.9%
verdict: KEEP (ENABLE + major-WIN) — affine-q4 group-64 transpose qmm, tile BM 32->64: 12/12 legal tiles bit-exact on 6 real projection shapes and batched (1,M,K) inputs; two independent locked probes time-weighted -5.646%/-5.446% (6/6 faster, worst -4.52%/-4.25%, control +0.248%/+0.040%); fresh-process trace-OFF paired AB/BA 512x512 generate -5.1515%/-6.8146% geomean -5.9868% and process -5.1219%/-6.7380% geomean -5.9334%, both pairs positive, all arms RGB frozen-exact, peak RSS/device peak/swap no inflation; 1024x576 process -4.6185% and generate -4.7102% with RGB bit-exact against the frozen 1024 reference; per-process Metal JIT 6.3 ms (header 3.093 + newLibrary 3.224 on 512 arms; 7.612/7.741 ms on the 1024 candidate) against ~10.4 s saved; same-recorder 8-step structure pair integrity PASS both (eval GPU busy 38,394->36,597 ms, -1,798 ms), foreign signpost rows skipped 28,638/28,309. archive_only: candidate lives in the measurement harness, no runtime source promoted; reusable mechanism captured in recipe qmm-bm64-doubles-weight-tile-reuse.
summary: Probe (op-level, baseline = stock raw mx.quantized_matmul = rollback path) on 6 real M4 projection shapes x 12 legal tiles: every tile bit-exact (max_abs_diff=0.0) on 2-D and batched inputs; winner qmm-bm64-bk32-bn32 -5.646%/-5.446% time-weighted, 6/6 shapes faster (worst -4.52%/-4.25%); control(32,32,32) +0.248%/+0.040% (noise). Mechanism: BM 64 halves threadgroup count, each dequantized weight tile serves 64 M rows instead of 32 -> weight traffic halves; activation traffic and K-ordered FP32 accumulate unchanged. Fresh-process trace-OFF 512x512 40-step paired AB/BA: pair A generate 202.5173->192.0846 s (-5.1515%), process 205.1686->194.6600 s (-5.1219%); pair B 204.9923->191.0228 (-6.8146%), process 207.5198->193.5372 (-6.7380%); geomean generate -5.9868%, process -5.9334% (both pairs positive => F2 not fired). 1024x576 trace-OFF: generate 470.2235->448.0750 (-4.7102%), process 472.8112->450.9746 (-4.6185%), RGB bit-exact (eeefde9f...a8b79) => per-case no-regression. All 512 arms RGB = frozen dc5154...28487; peak RSS 5.03-5.11 GiB (512) / 4.79-5.08 GiB (1024), device peak 5.41/5.58 GiB, swap delta all negative => F3 not fired. Same-recorder 8-step structure pair (both integrity PASS): eval GPU busy 38,394.351->36,596.552 ms (-1,797.799), window -1,612.641 ms, true bubble 12.573%->13.558% (host fixed gaps relatively larger); two-engine overlap N/A (ane_spans=0). Per-process Metal JIT 6.3 ms (512) / 15.35 ms (1024 header+build) => F4 not fired. Limitations: no block-calibrated admission_power.py; probe reports no per-tile peak memory (e2e receipts do); 8-step structure arms are structure-only; host paging heavier during candidate structure arm (Swapouts 21,600 vs 460); smoke and one unittest fail pre-existing on base (mlx_lm dead import; 10 campaign records tracked); GitHub Project checkpoint unavailable (token lacks read:project).
---

# #188 Round 6 — qmm tile/group micro-tune（BM=64 / BK=32 / BN=32）

- **Target**：`qwen-image21-m4-mlx-affine-q4-mixed-bf16-t2i-dual-v1`
  （Qwen-Image 2.1 / MLX affine q4 / BF16 mixed / Mac mini M4 16 GB）
- **Workload SLA**：512×512 与 1024×576、40 steps、guidance 1、linear、low_ram、
  seed 42、prompt `composition-en`、fresh process
- **Issue / PR**：[#188](https://github.com/qhy991/EngineTailor/issues/188) / PR [#189](https://github.com/qhy991/EngineTailor/pull/189)
- **分支 / 基线 commit**：`agent/qmm-tile-tuning-35cc5c000dd1` / `3adc720`（#175 合并基线）
- **结论（一句话）**：**KEEP** — 同一 `mx.quantized_matmul` rollback 路径上只改
  qmm 的 BM tile（32→64），6/6 真实投影 shape op 级位级 A/A 且 time-weighted
  −5.45%（两独立 probe run −5.65% / −5.45%），fresh-process 配对 AB/BA
  512×512 两对配对稳定为正（process geomean **−5.9334%**，generate
  **−5.9868%**），1024×576 每用例无回退 `−4.6185%（process，RGB 位级一致）`，
  memory / swap / RGB 全过 → **ENABLE + major-WIN 标注**（e2e process
  geomean −5.9334% ≥ optional 5% 标注线）。

---

## 1. 背景与上一轮终态

#181 文本缓存 `mx.compile`：STOP（数值漂移）。#183 step drift：DIAGNOSED
（DVFS Maximum→Medium）。#185 step pacing：STOP（净 +1.98 s）。#187
first-eval pre-touch：STOP（faults 搬家未回收；geomean +0.9543%）。
候选池见 #188 首条选择评论。本 PR 源码标注 `archive_only`：STOP 源码不进
`main` 的 runtime surface，结论与 recipe 按 `docs/ARCHIVE.md` 归档。

## 2. 候选池与本方向选择（测量前冻结）

**选择：qmm tile / group micro-tune**（候选池 #1）。冻结证据：
[选择+机制+falsifier 评论](https://github.com/qhy991/EngineTailor/issues/188#issuecomment-6671854067)。

- **机制（冻结）**：#175 显示 `affine_qmm` 占 shader 行 ≈90.9%、阶段口径
  qmm ≈92.3%（3.06 TFLOP/s ≈ BF16 GEMM 天花板 92.85%）；MLX 0.32.3 的
  `quantized_nax.h` 把 tile 固定为 `bm=bn=32, bk=32, wm=wn=2`。
  对 `transpose`、`gs=64` 的合法静态约束下（`BK∈{32,64}`、`BN≤gs/2=32`、
  `BM∈{32,64,128}` 且整除 M、threadgroup mem ≤ ~30 KB）枚举 12 个 tile，
  只改 tile 不改数学（FP32 累加的 K 顺序由 16-lane MMA 固定，与 BM/BN/BK 无关）。
- **Falsifier F1**：任一真实 shape 的 op 级测量**不 bit-exact** 或 winner
  **不比 stock 快** → F1 触发，STOP，落 probe 回执。
- **Falsifier F2**：trace-OFF 配对 AB/BA 两对 `process_seconds` 任一非正 → STOP。
- **Falsifier F3**：任一用例回退 / peak memory 或 swap 恶化 / RGB 不一致 → STOP。
- **Falsifier F4**：JIT 编译吃掉收益 → STOP（probe 里 `first_eval − steady`
  已含首编译；e2e 另测 per-process 固定开销）。

## 3. Hypothesis 与预期经济

**Hypothesis**：BM=64 使每个 dequantized weight tile 载荷服务两倍 M 行，
weight 流量减半；activation 流量与 FP32 K 顺序不变 → bit-exact 且更快。

预期经济（测量前冻结）：op 级 −5.45% × qmm 92.3% stage 份额 → e2e
≈ −5.0% generate；再加每进程一次 Metal JIT 编译（header 内联 + `newLibrary`）
约 10 ms。**点估计不作为结论**，只作是否值得配对测量的筛选。

## 4. 实验装置（Apparatus）

- **Workload / 锁**：`experiments/qwen-image21-timeline-m4-20261105/`
  （`measure.py` + 双 `os_signpost`/Chrome trace + `xctrace` Metal System
  Trace）。双 Metal 锁（`/tmp/enginetailor-metal.lock` +
  `~/.cache/enginetailor/metal-measure.lock`）；一次一个测量、前台；
  trace-ON 请求永不计入性能数字。
- **Candidate hook**：`measure.py --candidate`（`none` = baseline rollback；
  `qmm-bm<BM>-bk<BK>-bn<BN>` = 安装 `qmm_tile_kernel` monkeypatch）。
  patch 安装在 `install_patches(mx)` 之后、model load 之前，两臂其余仪器
  完全相同。
- **Hygiene gate**：candidate 臂 generate 结束后检查
  `installed && tiled_calls≥1`，否则 receipt `status=failed`，不把"装了没跑"
  当成测量。
- **Probe**：`experiments/qwen-image21-qmm-tiles-20261106/probe_tiles.py`
  6 个真实投影 shape（M∈{1024,2304} × `attn.qkv_out`/`mlp.gate_up`/
  `mlp.down`），12 个合法 tile，A/A：`mx.quantize(dense,64,4)` 量化权重
  上 stock vs tile，逐元素 `mx.array_equal`；时间取 `mx.eval(fn())` 的
  中位数，stock 参考用 stock-before/after 双向 bracket。
- **Rollback 诚实**：probe 的 stock 臂直接调用 **raw
  `mx.quantized_matmul`**；measure.py 的 `none` 臂也是同一 raw op（`install`
  前保存为 `_ORIGINAL`，fallback 路径原样转发）。两臂唯一差异是被测 lever。

## 5. 测量协议（Protocol）

| 阶段 | 步数 | 进程 | 顺序 | 判据 |
| --- | --- | --- | --- | --- |
| op probe ×2 | — | fresh ×2 | 两独立 locked foreground run | F1 |
| trace-OFF perf 512 | 40 | fresh ×4 | `baseline_a → candidate_a → candidate_b → baseline_b` | F2/F3 |
| trace-ON structure 512 | 8 | fresh ×2 | baseline → candidate（同 recorder） | timeline 交付 + A/A RGB |
| trace-OFF perf 1024 | 40 | fresh ×2 | baseline → candidate（仅 512 两对为正时） | 每用例无回退 |

- **perf 臂**：`run_perf.sh`（contention snapshot + `orchestrate.lock_run` 双锁 +
  `measure.py --candidate`）。fresh process、固定 shape/steps/guidance/seed。
- **structure 臂**：`run_hardware.sh`（self-locking `lock_measure.py` + xctrace
  `--instrument "Points of Interest"`）。**8 steps**：structure 仅供结构
  对照、永不作为性能数字；40-step Metal System Trace 在本机实测
  `trace-data.atrc` 3.42 GB、xctrace save 15+ min、且 `xctrace export` 在
  `~/Library/Caches/com.apple.dt.InstrumentsCLI` 建出 36 GB 索引（Data 卷
  一度只剩 34 GiB），故沿用 round 3–5 的 8-step 约定（bundle 564/526 MB、
  save ~2 min）。
  A/A RGB 门用 baseline 结构臂自身 `rgb_sha256`
  （`crosscheck.py --expected-rgb`，端口自 round 5）。
- **1024 cell**：`WIDTH=1024 HEIGHT=576 run_perf.sh ...`（env 传给
  `measure.py --width/--height`；512 cell 保持默认不变）。
- **Contention / twin**：每臂开始前 `contention_snapshot.sh`；gate 看
  `twin_processes` / `metal_locks` 是否有其他 measurement。

## 6. Probe 结果（冻结于测量前）

**F1 未触发。** 两次独立 locked probe run 结论一致：

| run | winner | time-weighted Δ vs stock | worst shape | bit-exact | faster_all |
| --- | --- | --- | --- | --- | --- |
| run 1 | `qmm-bm64-bk32-bn32` | **−5.646%** | −4.52% | 6/6 ✓ | 6/6 ✓ |
| run 2 | `qmm-bm64-bk32-bn32` | **−5.446%** | −4.25% | 6/6 ✓ | 6/6 ✓ |

- **全 12 tile 在全部 6 shape 上 bit-exact**（`max_abs_diff = 0.0`）。
- **Control（32,32,32）vs stock**：run1 +0.248% / run2 +0.040% — 噪声水平，
  证明"改 tile"本身不产生系统性偏差，测得的 −5.45% 是 BM=64 的真实效应。
- **Batched input A/A**：`(1, M, K)`（真实 mflux 形态，3-D）上 control 与
  winner 共 12/12 位级一致 — 命中 MLX `non_batched=false` 的真实 dispatch 路径。
- Winner 在 run 2 的逐 shape（`stock_ref_ms → steady_ms`）：

| shape | M | K | N | stock | BM64 | Δ |
| --- | --- | --- | --- | --- | --- | --- |
| `attn.qkv_out` | 1024 | 4096 | 4096 | 10.373 | 9.761 | −5.89% |
| `mlp.gate_up` | 1024 | 4096 | 12288 | 31.081 | 29.135 | −6.26% |
| `mlp.down` | 1024 | 12288 | 4096 | 31.686 | 29.876 | −5.71% |
| `attn.qkv_out` | 2304 | 4096 | 4096 | 23.233 | 21.992 | −5.35% |
| `mlp.gate_up` | 2304 | 4096 | 12288 | 70.014 | 65.710 | −6.15% |
| `mlp.down` | 2304 | 12288 | 4096 | 71.140 | 68.119 | −4.25% |

证据（local，gitignored）：`experiments/qwen-image21-qmm-tiles-20261106/runs/`
`probe-run1.log` (`25960c28…2a775`)、`probe-run2.json` (`d085597e…cec537`)、
`probe-run2.log` (`51ced90a…65fef`)。

## 7. 机制与 tile 空间结果

**一句话机制**：BM=64 把 qmm threadgroup 数减半，每个 dequantized weight tile
载荷服务 64 行而非 32 行 → weight 流量减半；activation 流量与每输出的 FP32
K 累加顺序不变 → bit-exact。

- Tile 空间（`gs=64, bits=4` 静态约束过滤后 12 个；下表为 run 2
  `vs_stock_pct` 在 6 shape 上的均值 / 最坏单 shape）：

  | tile (BM,BK,BN) | mean Δ | worst Δ | faster_all |
  | --- | --- | --- | --- |
  | (32,32,16) | +10.04% | +10.69% | ✗ |
  | (32,32,32) control | +0.08% | +0.90% | ✗（噪声） |
  | (32,64,16) | +5.64% | +6.22% | ✗ |
  | (32,64,32) | −0.90% | **+0.02%** | ✗ |
  | (64,32,16) | +3.37% | +5.87% | ✗ |
  | **(64,32,32) winner** | **−5.60%** | **−4.25%** | **✓** |
  | (64,64,16) | +8.48% | +10.78% | ✗ |
  | (64,64,32) | −0.76% | +0.84% | ✗ |
  | (128,32,16) | +12.60% | +22.92% | ✗ |
  | (128,32,32) | −0.91% | **+2.27%** | ✗ |
  | (128,64,16) | +41.28% | +48.10% | ✗ |
  | (128,64,32) | +11.16% | +13.98% | ✗ |

  - **BN=16 全部显著变慢**（均值 +3.4% ~ +41.3%，最坏单 shape +48.1%）—
    BN 是输出列 tile，减半使 weight tile 载荷的服务列数减半、launch 数翻倍。
  - **BK=64 与 BN=32 组合**多为小幅改善或持平（−0.90% / −0.76% /
    +11.16%），但均非全 shape 为正。
  - 唯一在全部 6 shape 同时更快的稳定 winner 是 **(64,32,32)**；次优
    (32,64,32) 时间加权 −1.169%（run1，`faster_all=True`）/ −1.001%
    （run2，`faster_all=False`，最坏 +0.02%）— 两 run 间该 tile 的
    faster_all 不稳定，效应也仅为 winner 的 ~1/5。
  - `BM=128` 并非单调变慢：(128,32,32) 均值 −0.91% 但最坏单 shape
    **+2.27%**（不满足 faster_all）；而 (128,64,32) / (128,*,16) 明确回退
    （+11.2% / +12.6% / +41.3%）— 与 threadgroup memory 升至
    16–23 KB 及 weight tile 载荷变大一致。

## 8. End-to-End 结果（trace-OFF，fresh process）

### 8.1 512×512 配对 AB/BA（主 metric：`process_seconds`）

顺序：`baseline_a → candidate_a → candidate_b → baseline_b`。

| pair | baseline (s) | candidate (s) | Δ (s) | Δ gen (%) | Δ process (%) |
| --- | --- | --- | --- | --- | --- |
| A（AB） | 202.5173 | 192.0846 | **−10.4327** | **−5.1515%** | **−5.1219%** |
| B（BA） | 204.9923 | 191.0228 | **−13.9695** | **−6.8146%** | **−6.7380%** |
| **geomean（2 对）** | | | | **−5.9868%** | **−5.9334%** |

四臂 receipt 回执（trace-OFF，fresh process，both locks）：

| arm | generate (s) | process (s) | max RSS | device peak | swap Δ | RGB |
| --- | --- | --- | --- | --- | --- | --- |
| `perf-baseline-40-a` | 202.5173 | 205.1686 | 5.08 GiB | 5.41 GiB | −40 MB | `dc5154…` ✓ |
| `perf-candidate-40-a` | 192.0846 | 194.6600 | 5.11 GiB | 5.41 GiB | −56 MB | `dc5154…` ✓ |
| `perf-candidate-40-b` | 191.0228 | 193.5372 | 5.03 GiB | 5.41 GiB | −24 MB | `dc5154…` ✓ |
| `perf-baseline-40-b` | 204.9923 | 207.5198 | 5.07 GiB | 5.44 GiB | −8 MB | `dc5154…` ✓ |

- Pair A（`perf-baseline-40-a` → `perf-candidate-40-a`）：eval
  `200.2643 → 189.9044 s`（−5.17%），与 probe 预测 −5.45% 同量级 ✓；
  `proc − gen` 差额 `2.6513 → 2.5754 s`（−76 ms，无 per-process 开销膨胀
  — 见 §8.3 F4）。
- Pair B（`perf-candidate-40-b` vs `perf-baseline-40-b`，两臂 page cache
  均为 warm，顺序 BA）：process −6.7380%。
- Drift note：baseline A → B 之间 host 有 +1.2% 漂移（且 baseline A 为
  本轮首个 40-step 臂，`ru_majflt=3,639` 冷 page cache，其余三臂
  13–17）；配对口径（同对内比较）不受跨对漂移影响，两对同向为正即满足
  稳定性判据。

- 两对 `process_seconds` 均为正（gain）：pair A **−5.1219%**、pair B
  **−6.7380%**，geomean **−5.9334%** → **F2 未触发**。
- RGB：4 臂全部 `dc515400…d28487`（冻结 40-step 参考，逐像素一致）→ F3 RGB 项过。
- Peak memory / swap（每臂 receipt 上报）：max RSS `5.08 / 5.11 / 5.03 /
  5.07 GiB`、device peak `5.41 / 5.41 / 5.41 / 5.44 GiB`（baseline /
  candidate 完全同量级）、swap Δ 全为负（−40 / −56 / −24 / −8 MB）、
  `ru_minflt` 518–526k、`ru_majflt` 13–17（baseline A 冷 cache 3,639 为
  host 侧例外，非 candidate 膨胀）→ **无恶化 → F3 memory 项过**。

### 8.2 1024×576 每用例无回退（仅 512 两对为正时执行）

顺序：`perf-baseline-1024 → perf-candidate-1024`（同 harness、同
`WIDTH=1024 HEIGHT=576`）。1024 case 的 RGB 冻结参考 = baseline 1024 臂
自身 `eeefde9f…a8b79`（512 冻结参考 `dc5154…` 不适用于不同分辨率）。

| arm | generate (s) | process (s) | peak RSS | device peak | swap Δ | RGB |
| --- | --- | --- | --- | --- | --- | --- |
| baseline (`perf-baseline-1024`) | 470.2235 | 472.8112 | 5.08 GiB | 5.58 GiB | −580 MB | `eeefde9f…` ✓ |
| candidate (`perf-candidate-1024`) | 448.0750 | 450.9746 | 4.79 GiB | 5.58 GiB | −16 MB | `eeefde9f…` ✓ |
| Δ | **−22.1485 s / −4.7102%** | **−21.8366 s / −4.6185%** | −0.29 GiB | 0 | — | bit-exact ✓ |

- **1024 RGB 位级一致**：candidate `rgb_sha256 = eeefde9f…a8b79` 与本轮
  1024 baseline（= 冻结参考）完全一致 → **A/A ✓**。（`image_sha256` 有
  差异：PNG 文件元数据不同，像素数组一致 — RGB 门以 `rgb.npy` 数组哈希
  为准。）
- Baseline 1024 per-step eval：min/med/max `10,843 / 11,471 / 16,912 ms`、
  mean `11,588 ms`（40 步，首步 16.9 s 含 JIT/缓存，与 #175 probe 阶梯
  注记一致）；candidate mean `11,033 ms`（−4.79%）。
- Candidate hygiene：`tiled_calls=224`（7 投影 × 32 step）、
  `fallback_calls=235`（全部 `shape_below_image_projection_floor`，与
  512 臂一致）、`compiled_sources=1`。
- Apparatus consistency note：本轮 1024 baseline generate 470.2 s 与
  512 baseline per-step 按 token 数外推一致（4.75 s × 2.25 ≈ 10.7 s/步）；
  round-1 参考值 1,139.4 s 系在更强 paging regime 下测得，不作为本 PR 的
  基线（本 PR 基线 = 本轮同 harness 的 `perf-baseline-1024` receipt）。
- **每用例无回退 ✓（F3 余项关闭）**：1024 process −4.6185%、RGB 位级
  一致、peak RSS/device peak 无膨胀、swap 无增长。

### 8.3 JIT 固定开销（F4）

Candidate receipt `candidate.stats`（两 candidate 臂）：

| 臂 | `header_inline_ms` | `first_call_build_ms` | `header_chars` | `compiled_sources` | `kernel_objects` | `tiled_calls` |
| --- | --- | --- | --- | --- | --- | --- |
| `perf-candidate-40-a` | 3.089 | 3.219 | 141,794 | 1 | 1 | 224 |
| `perf-candidate-40-b` | 3.097 | 3.228 | 141,794 | 1 | 1 | 224 |
| 均值 | **3.093** | **3.224** | | | | |

- **每进程固定开销 ≈ 6.3 ms**（一次 header inline C 字符串拼接 + 一次
  `newLibraryWithSource`；MLX `library_map_` 仅内存缓存，无磁盘 cache）。
- 交叉验证：两 candidate 臂 `import_seconds` 0.8582 / 0.8506 s 与 baseline
  0.8699 s 持平（`qmm_tile_kernel` 的 import 落在 `stage("imports")` 之后，
  不污染该 stage）；pair A 两臂 `process − generate` 差额
  `2.6513 → 2.5754 s`（**−76 ms**，无膨胀）。
- 对比 e2e 收益 ~10.4 s → 固定开销占比 **0.06%** → **F4 未触发**。

## 9. Timeline 交付（trace-ON，同 recorder）

Same-recorder before/after：`structure-baseline-8` vs `structure-candidate-8`
（均 `QWENIMG_SIGNPOST=1` + xctrace `Metal System Trace` +
`Points of Interest`）。数据源 `crosscheck.json` + `sw.json`：

| 指标 | baseline | candidate | Δ |
| --- | --- | --- | --- |
| generate window (ms) | 46,002.453 | 44,389.812 | **−1,612.641（−3.51%）** |
| GPU busy (ms / %) | 40,218.794 / **87.427%** | 38,371.603 / **86.442%** | **−1,847.191 / −0.985 pp** |
| GPU idle (ms) | 5,783.659 | 6,018.209 | +234.550 |
| true bubble（10 ms 桶 %） | **12.573%** | **13.558%** | +0.985 pp |
| dominant buckets (gpu_only / partial / none) | 3,995 / 480 / 126（共 4,601） | 3,805 / 493 / 141（共 4,439） | |
| exact_time: gpu_only / engine_only / both / none (ms) | 40,218.794 / 0 / 0 / 5,783.659 | 38,371.603 / 0 / 0 / 6,018.209 | |
| 阶段 window / GPU busy：text_cache | 6,739.033 / 1,609.553 ms (23.884%) | 7,129.024 / 1,724.556 ms (24.191%) | |
| 阶段 window / GPU busy：eval（9 段） | 43,654.373 / 38,394.351 ms (**87.951%**) | 42,103.156 / 36,596.552 ms (**86.921%**) | **−1,551.217 / −1,797.799 ms** |
| 阶段 window / GPU busy：to_image | 1,882.838 / 1,801.198 ms (95.664%) | 1,856.597 / 1,753.905 ms (94.469%) | |
| 两引擎 overlap（ane_spans / overlap_pct） | 0 / N/A（gpu_only 87.427%） | 0 / N/A（gpu_only 86.442%） | 纯 GPU 路径，overlap 不适用 |
| gaps >1ms：count / sum / max | 585 / 5,526.845 / 15.9808 ms | （candidate 同口径，见 crosscheck） | |
| PNG | `timeline.png` 1800×834（gpu_depth0 18,202 行） | `timeline.png` 1800×834 | |

- **一句话机制（写在 SVG 与 PR 里）**：BM 32→64 使 qmm threadgroup 数减半，
  每个 dequantized weight tile 载荷服务 64 行而非 32 → weight 流量减半；
  activation 流量与 K 顺序 FP32 累加不变 → bit-exact。eval GPU busy
  −1,798 ms（与 probe 预测 −1,925 ms 同量级）；bubble 占比 +0.985 pp
  （host 侧步间固定开销在更短窗口中的相对份额上升，Amdahl）。
- Integrity：两臂 `crosscheck.integrity.verdict = PASS`（`failures=[]`，
  `rgb_matches_expected=true`，两臂 RGB = `7230c151…f36ca` 逐像素一致；
  `signpost_subsystem_rows_skipped` = 28,638 / 28,309 仅作审计，不作为
  gate failure — 端口自 round 5 的 foreign-row 修复；导出总行数 29,514 /
  29,185，自有行 876 = 438 对 begin/end）。
- Host-state caveat：candidate 结构臂运行时 host paging 较重（该臂
  `vm_stat` Swapins/Swapouts = 4,710 / 21,600 vs baseline 568 / 460；
  该臂前 host swap 已从 1,842.5 MB 升至 2,693.6 MB），text_cache window
  因此 +390 ms、idle +235 ms。GPU busy（内核时长之和）与阶段 busy 不受
  host paging 影响，故结构结论以 GPU busy 为准；host 侧 wall 数字
  （generate/process）以 trace-OFF perf 臂为准（§8）。
- SVG Before/After（两张真实 PNG base64-identical 内嵌，157,235 B，
  SHA-256 `8b8b699c…0484`）：[gist](https://gist.github.com/Open-Cake/2eae4b1ae9387764106d6100947ce4a5)
  raw `https://gist.githubusercontent.com/Open-Cake/2eae4b1ae9387764106d6100947ce4a5/raw/2241cf4e711e5c18613016795fa1d4577de505e4/round6_structure_pair.svg`。

> trace-ON 请求只描述结构，**不作为性能声明**；性能数字一律来自 §8/§10。

## 10. 结论判定（KEEP gate）

| Gate | 要求 | 结果 |
| --- | --- | --- |
| falsifier F1 | op 级 bit-exact 且更快 | **PASS**（两次 probe，12/12 tile 6/6 shape） |
| falsifier F2 | 配对两对 process 均正 | **PASS**（512 两对 −5.1219% / −6.7380%，geomean **−5.9334%**；1024 pair process **−4.6185%**） |
| falsifier F3 | 每用例无回退 + memory/swap/RGB | **PASS**（见 §8；RGB 全臂冻结一致，peak RSS/swap 无膨胀） |
| falsifier F4 | JIT 不吃掉收益 | **PASS**（`6.3 ms` ≪ `10.4 s` 收益，占比 0.06%，§8.3） |
| gate（rollback 路径） | baseline 臂 = installed rollback | **PASS**（raw `mx.quantized_matmul`） |
| control（数值） | 位级 A/A | **PASS**（bit-exact，RGB 全臂一致） |
| 配对 AB/BA | 稳定为正，非点估计 | **PASS**（512 两对 −5.1219% / −6.7380%；1024 process **−4.6185%**） |
| twin/contention | 无孪生、锁空闲、臂间无争用 | **PASS**（contention snapshots，见 §11） |
| 每用例无回退 | 512 + 1024 都不退 | **PASS**（512 geomean −5.9334% / 1024 process **−4.6185%**） |

**VERDICT：KEEP（ENABLE + major-WIN 标注）。**
效果（512 geomean）generate **−5.9868%**、process **−5.9334%**，达到
optional ≥5% major-WIN 标注线 → 标注 major-WIN；两对独立配对同向为正
→ 稳定配对正增益成立 → ENABLE。1024×576 每用例判定见 §8.2
（process **−4.6185%**，RGB 位级一致）。

## 11. Gate / control / contention / 失败臂回执

- **Probe 回执**：`runs/probe-run1.log`、`runs/probe-run2.json`（§6 SHA-256）。
- **Sanity 回执**：`runs/sanity-1step/receipt.json` — status=complete、
  `tiled_calls=224`、`fallback_calls=235`（全部 `shape_below_image_projection_floor`
  = text/modulation/img_in/proj_out，合法 fallback）、`rgb_sha256`
  与 1-step reference 一致。
- **Hygiene gate（真实抓到的 bug）**：首次 1-step sanity 因 mflux 真实输入是
  3-D `(1,tokens,hidden)` 而 `_eligible` 要求 `x.ndim==2` → `tiled_calls=0`，
  receipt `status=failed`（"installed but executed 0 retiled calls"）。
  修复：接受 `x.ndim≥2`，`mx.contiguous(x)` + `m=x.size//x.shape[-1]`，
  `output_shapes=tuple(x.shape[:-1])+(n,)` — 与 MLX `non_batched=false`
  dispatch 完全一致。**此修复后 224 tiled calls = 7×32×1 ✓。**
- **Contention snapshots**：见各 perf 臂 `contention-before.json`；
  `metal_locks` 均 FREE（臂间），`twin_processes` 无其他 measurement。
- **失败臂 / 装置教训**：本轮无 failed perf 臂。`structure-baseline-40`
  （40-step 结构臂首次尝试）因 signpost dylib 未编译导致
  `signposts.enabled=false` → 该 capture 无 signpost 数据、作废、bundle
  删除；且该 40-step bundle 实测 2.3 GB、xctrace save 15+ min、导出时
  Instruments 在 `~/Library/Caches/com.apple.dt.InstrumentsCLI` 建出
  **36 GB** 索引（Data 卷一度只剩 34 GiB）→ 两个原因叠加，结构臂改为
  本仓库既定的 **8-step** 约定（bundle 564/526 MB，save ~2 min，导出
  index 正常）。已把两条都固化：`run_hardware.sh` 缺 dylib 立即退出 2
  （fail-fast），默认 `steps=8 / TIME_LIMIT=75s / HOLD=10s`；README §0
  写明必须用 Xcode SDK 编译 dylib。

## 12. 正确性与真实性检查

- **Real-input 协议**：沿用本实验冻结语料（#175 `composition-en` prompt、
  seed 42、40 steps），冻结参考 RGB `dc515400…d28487`；本轮全部 perf 臂
  逐像素一致。Bit-exact 数学 → 无语义回归空间；agent 语义 review 不适用
  于图像 A/A 协议（与 round 5 同口径）。
- **Peak memory / swap（每用例上报）**：见 §8 表；`vm_stat`/rusage 计数在
  receipt（`ru_minflt`/`ru_majflt`/`ru_nswap`）。
- **`python -m enginetailor.smoke`**：**FAIL**（pre-existing）— 唯一 live
  failure 为 `enginetailor.models.qwen35_dlite.engine: ModuleNotFoundError:
  No module named 'mlx_lm'`，与本图像实验无关，未修复、不声称 PASS。
- **recipe INDEX structural check**：新 recipe 与 `recipes/INDEX` OK。
- **`validate_trace.py`**：两 structure 臂 lane / request window 检查通过。
- **GitHub Project checkpoint**：**unavailable** — `read:project` scope 缺失
  （token scopes `gist, read:org, repo`；本环境审批提示禁用）→ 未做 Project
  checkpoint 更新，不声称已更新。
- **源码 / 证据绑定**：RESULT 数字全部来自本分支 commit `0071f6e`（含被测
  apparatus；后续提交仅文档修订）的 receipt；
  raw 对象 SHA-256 见 §6/§11/§14。

## 13. Recipes 与技能

**Consulted**：

- `recipes/INDEX.md` 中 op=`gemm.projection` / bottleneck=`compute-bound`、
  `memory-bandwidth`、`launch-bound` 的既有条目（reuse-first，grep 检索后
  逐条对照）：
  - **Held（机制同向）**：`moe-masked-grouped-gemm-block-m-by-expected-m`
    （WIN）"never default BM16 because it rereads weights；BM64 for proven
    skew" — 与本轮 "BM64 让 weight tile 载荷服务行数翻倍" 完全同机制；
    `vendor-gemm-reshape-problem-not-substitute-kernel`（WIN）"operative
    variable is BYTES PER LAUNCH, not CTA count" — 支撑 "减的是 weight
    字节/launch 而非 threadgroup 数本身" 的解读；
    `geglu-frontend-fusion-sm87-compute-floor`（ANTI）"measure the ceiling
    before writing the kernel；GEMMs already ~95% peak" — 支撑本方向只做
    tile micro-tune、不做 math change（qmm 已 92.85% BF16 上限）。
  - **Scope-checked / not applicable**：`single-launch-bytes-set-the-
    bandwidth-roofline`（ANTI）的固定小 launch 开销在本 target 不适用
    （weight tile 单 launch ~2–6 MB，且 qmm 占 92% stage）；
    `small-m-cta-downshape-can-remove-latency-hiding`（ANTI）针对 M≤64
    小 M，本 target M=1024/2304，不适用；
    `mlx-row-pruning-shape-fidelity`（CONDITIONAL）警示 shape 变更破坏
    exact RGB — 本轮输出 shape 逐元素保持 `x.shape()[:-1]+(N,)`，未触发；
    `mma-fragment-writeback-mapping-is-a-port-contract`（CONDITIONAL）的
    lane-to-output 契约通过直接复用 MLX `qmm_t_impl` 继承，无需重推导；
    `mlx-foreign-provider-ordering-and-array-lifetime`（CONDITIONAL）通过
    参与 MLX lazy graph 满足（custom op 返回 `mx.array`，无显式 sync）。
- Skills：`enginetailor-measurement-design`（probe baseline = rollback 路径、
  peak memory 每臂上报、A/A 与 admission 规则）、`metal-profile-report`
  （xctrace schema / Points of Interest / 同 recorder 约束）、
  `enginetailor-profiling`（先命名瓶颈再改）、`enginetailor-engine-design`
  （monkeypatch 仅在 candidate 臂、rollback 即 `none`）、
  `enginetailor-acceptance`（bit-exact A/A 协议与 KEEP/STOP 记录）、
  `enginetailor-hillclimb`（从候选池选下一杠杆）。
  Metal 细节按 `skills/enginetailor-measurement-design/references/metal.md`。

**Written**：`recipes/qmm-bm64-doubles-weight-tile-reuse.md`（WIN，同 commit
更新 `recipes/INDEX.md`）。机制：在 affine quantized GEMM 的合法 tile 空间里，
增大 BM 使每个 dequantized weight tile 载荷服务更多 M 行、降低 weight
流量；前提是 FP32 累加顺序与 tile 无关（bit-exact）且 threadgroup memory
未成为新瓶颈（BM=128 在本机越界）。

## 14. 证据路径与 SHA-256（local；`docs/ARCHIVE.md` §5）

| object | path | sha256 |
| --- | --- | --- |
| probe run1 log | `experiments/qwen-image21-qmm-tiles-20261106/runs/probe-run1.log` | `25960c28…2a775` |
| probe run2 json | `…/runs/probe-run2.json`（=`probe.json`） | `d085597e…cec537` |
| probe run2 log | `…/runs/probe-run2.log` | `51ced90a…65fef` |
| sanity receipt | `…/runs/sanity-1step/receipt.json` | `8002001c…2ea13` |
| perf receipt baseline A | `…/runs/perf-baseline-40-a/receipt.json` | `b8ce27fc…adc537` |
| perf receipt candidate A | `…/runs/perf-candidate-40-a/receipt.json` | `afbf724d…f0e3b` |
| perf receipt candidate B | `…/runs/perf-candidate-40-b/receipt.json` | `db127da6…d99cf` |
| perf receipt baseline B | `…/runs/perf-baseline-40-b/receipt.json` | `bbc664d8…77e7` |
| perf receipt 1024 baseline | `…/runs/perf-baseline-1024/receipt.json` | `a3532e5f…a9a9d` |
| perf receipt 1024 candidate | `…/runs/perf-candidate-1024/receipt.json` | `2d6e1224…c4c0fd` |
| structure crosscheck baseline | `…/runs/structure-baseline-8/crosscheck.json` | `2a45853f…3b99b6` |
| structure crosscheck candidate | `…/runs/structure-candidate-8/crosscheck.json` | `b00eeef6…7a5357` |
| structure PNG baseline | `…/runs/structure-baseline-8/timeline.png` | `8fe72932…ae2e012` |
| structure PNG candidate | `…/runs/structure-candidate-8/timeline.png` | `23ad9e15…3eb80e` |
| SVG Before/After pair | gist `2eae4b1ae9387764106d6100947ce4a5`（local `/tmp/round6_structure_pair.svg`，157,235 B） | `8b8b699c…0484` |

## 15. 未测项与风险（诚实边界）

- **未测**：`guidance≠1`（本 target 声明 guidance=1）、其他 resolution
  （如 1024×1024 / 768×768，不在声明 workload）、`mx.compile`/graph-capture
  与 custom op 的交互（本实验全程 eager，无 compile）。本轮目标 workload
  只声明 512×512 + 1024×576；其他 shape 明确不在声明范围。
- **A/A admission power**：本机未做 block 化 `admission_power.py` 校准
  （round 约定为 2×2 fresh-process 配对，非 block 判据）；报告的 A/A 噪声
  上界为 probe control vs stock ≤0.25%（两次 run），winner 效应 −5.45% 约为其
  20 倍；结构臂为 analysis-only，无统计判据。**这是已知的方法学边界。**
- **CI 状态（交付环境）**：PR #189 的 `smoke` 与 `issue-contract` workflow
  在 **0 steps** 即失败（runner infra，job 未执行任何 step；本机/venv 的
  smoke 与 recipe 检查见 §11 与 front matter）。该模式在本轮及 #187/#185/
  #183 分支的所有近期 run 上一致出现（`issue-contract` 亦为 0 steps）；
  PR `mergeStateStatus=UNSTABLE`、`mergeable=MERGEABLE`（无 required-check
  阻断；#175 在同模式下已合并）。非本 PR 引入，如实记录。
- **Risk**：依赖 MLX 内部 `qmm_t_impl` 的 threadgroup 布局约定（BM/BK/BN、
  simdgroup index、output tile map），升级 MLX 版本需重验本 kernel 的
  header 签名与 dispatch；`library_map_` 仅内存缓存，每进程一次
  `newLibraryWithSource` 编译（实测 ~3–6 ms，无磁盘缓存）。
- **Rollback**：删除 `--candidate` 或置 `none` 即回到 raw
  `mx.quantized_matmul`；无持久源码面。

---

**Conclusion**：e2e — 512×512 paired AB/BA generate geomean **−5.9868%** /
process geomean **−5.9334%**（两对 −5.1219% / −6.7380%，均正）；1024×576
process **−4.6185%**（RGB 位级一致）；op probe time-weighted −5.646% /
−5.446%（bit-exact 12/12）；per-process Metal JIT 6.3 ms。F1–F4 全未触发，
gate/control/paired/twin/contention 全过 → **KEEP（ENABLE + major-WIN 标注）**。
源码标注 `archive_only`；结论、recipe 与 index 随 PR 归档到 `main`，原始
trace / receipts / PNG 留在本地 run archive（`docs/ARCHIVE.md`）。
