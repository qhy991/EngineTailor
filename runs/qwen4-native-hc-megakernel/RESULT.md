---
slug: qwen4-native-hc-megakernel
verdict: WIN
gate: PASS
default_on: true
win_bar_met: true
strategic_merge: true
regressions: none
metric_name: suite_tpot_ms
metric_before: 10.717
metric_after: 9.433
metric_direction: lower
sla_target: "<= 10.17 (-5% WIN vs 10.71 tip)"
metric_level: L2
cell: null
gate_module: enginetailor.models.qwen4.gate_native
precision: fp8
fp8_baseline_attr: omlx_qwen4_checkpoint_native_blockwise_fp8
recipe_outcomes: exact-fusion-copies-the-stock-reduction-order=HELD;exact-row-local-producer-consumer-fusion=HELD;cross-backend-norm-rope-cast-parity=HELD;exact-simd-sum-transpose-reduce=NOT_APPLICABLE;mlx-int-index-is-gather-use-views=NOT_APPLICABLE;mlx-compiled-decode-exact-primitive-cuts=HELD;dispatch-removal-pays-only-on-the-critical-path=HELD;teacher-forced-tokens-do-not-freeze-stage-conditioning=HELD;semantic-review-catches-what-numeric-gate-passes=HELD;measure-component-ceiling-before-optimizing=HELD
direction_id: qwen4-native-hc-megakernel
direction_outcome: TESTED_WIN
direction_reason_code: MEASURED_WIN
direction_reason: "Transcribing MLX v0.32.4 rms_single_row<float, 4> (NT=512, 4 consecutive reads, two-stage simd_sum, precise::rsqrt) and BF16 GEMVKernel (down_inject bn=8 sn=32 tn=4; up bn=1 sn=32 tn=4) with exact BF16 Sigmoid/SiLU/stream-mean epilogues collapses each of the 81 Hyper-Connection sites from ~8-9 dispatches to 3 bit-exact Metal launches. 5-block interleaved paired AB/BA toggling ONLY QWEN4_OPT_HC_MEGAKERNEL against accepted tip 8d613532 measures 10.717 -> 9.433 ms (-1.278 ms, -11.95%), 5/5 blocks won, every case strictly faster (-11.18% to -13.00%), 384/384 = 100.000% top-1, Layer-A/B free-running parity 100% identical, 64.36 GB peak unchanged, +0 GB swap."
direction_evidence: RESULT.md,runs/qwen4-native-hc-megakernel/paired-ab-5blocks.json,runs/qwen4-native-hc-megakernel/semantic-parity.json,runs/qwen4-native-hc-megakernel/gate-faithful.log,runs/qwen4-native-hc-megakernel/gate-control.log,runs/qwen4-native-hc-megakernel/native-smoke.log,runs/qwen4-native-hc-megakernel/screen-3launch-bm8-tm2.json,runs/qwen4-native-hc-megakernel/screen-3launch-bm4-tm4.json,runs/qwen4-native-hc-megakernel/screen-norm1-mlxtail.json
direction_reopen_trigger:
summary: "Bit-exact 3-launch HC megakernel (QWEN4_OPT_HC_MEGAKERNEL, default ON, commit 362ac320) cuts suite_tpot_ms from 10.717 -> 9.433 ms (-1.278 ms / -11.95% vs tip 8d613532; -30.35% vs oMLX 13.543 ms) on 5-block interleaved paired AB/BA (5/5 blocks won), clearing the 5% WIN bar at 384/384 (100.000%) top-1, identical Layer-A/B free-running outputs, flat 64.36 GB peak memory, and zero swap growth."
---

# RESULT — `qwen4-native-hc-megakernel`

**Verdict: WIN** (`win_bar_met: true`, `strategic_merge: true`, `default_on: true`, candidate commit `362ac320b7530d96013adfc2bab8e0a12078449f`).

## 1. Headline Paired AB/BA Confirmation (5 interleaved blocks, `BO/OB/BO/OB/BO`)

Canonical command (toggling **only** `fast_decode.HC_MEGAKERNEL_ENABLED` against accepted tip `8d613532` inside one weight-resident process under `/tmp/enginetailor-metal.lock`):

```sh
python -m enginetailor.models.qwen4.native_bench --paired-ab --blocks 5 \
  --arm-mode hc_megakernel --out runs/qwen4-native-hc-megakernel/paired-ab-5blocks.json
```

| Metric | Tip `8d613532` (Rung 6 ON, Mega OFF) | Candidate `362ac320` (`QWEN4_OPT_HC_MEGAKERNEL=1`) | Delta |
|---|---:|---:|---:|
| **`suite_tpot_ms` (5-block median)** | **10.717 ms** | **9.433 ms** | **-1.278 ms (-11.95%)** |
| `e1k` (1024 ctx, median) | 10.256 ms | **8.923 ms** | **-1.333 ms (-13.00%)** |
| `e4k` (4096 ctx, median) | 10.816 ms | **9.607 ms** | **-1.209 ms (-11.18%)** |
| `e16k` (16384 ctx, median) | 11.070 ms | **9.770 ms** | **-1.300 ms (-11.74%)** |
| Paired blocks won | — | **5 / 5** | all blocks >= +11.02% |
| Half-to-half drift (baseline / candidate) | 0.140% | 0.254% | <= 0.50% (PASS) |
| Min top-1 across all 5 blocks & 3 cases | 100.0% | **100.0% (384/384)** | bit-exact |
| Max peak device memory | 64.36 GB | **64.36 GB** | **+0.00 GB** (<= 72 GB) |
| Swap usage (`vm.swapusage`) | 6382.44 MB before | **6277.06 MB after** | **-105.38 MB (+0 GB swap growth)** |
| Thermal pressure (`thermalpressurelevel`) | 0 before | **0 after** | nominal throughout |
| vs oMLX 0.8.2 (`13.543 ms`) | -20.87% | **-30.35% (1.436x)** | — |

Per-block `suite_tpot_ms` (`runs/qwen4-native-hc-megakernel/paired-ab-5blocks.json`):
- Block 1 (`BO`): `10.712` -> `9.431 ms` (`-1.281 ms`, `+11.96%`)
- Block 2 (`OB`): `10.752` -> `9.433 ms` (`-1.319 ms`, `+12.27%`)
- Block 3 (`BO`): `10.696` -> `9.419 ms` (`-1.278 ms`, `+11.95%`)
- Block 4 (`OB`): `10.732` -> `9.456 ms` (`-1.277 ms`, `+11.90%`)
- Block 5 (`BO`): `10.717` -> `9.536 ms` (`-1.180 ms`, `+11.02%`)

All 311,040 HC calls (`81 sites × 128 tokens × 3 cases × 2 arms × 5 blocks`) executed on the fast path (`fast_decode_stats.hc_calls = 311040`).

## 2. Decision Protocol: Memory -> Evidence -> Hypothesis -> Try -> Judge

### (1) Memory
Skimmed `recipes/INDEX.md` and read the declared recipes:
- `exact-fusion-copies-the-stock-reduction-order`: exact MLX glue fusion requires matching thread mapping, fold order, `metal::precise::rsqrt`, and keeping default FP contraction on copied reductions while applying `#pragma clang fp contract(off)` only on fused eager elementwise epilogues.
- `exact-row-local-producer-consumer-fusion`: fold row-local epilogues onto the producer's grid; never shrink the producer's grid into a smaller prologue reducer.
- `g17d-cross-die-handoff-needs-coherent-device`: cross-threadgroup exchange inside one dispatch on dual-die `applegpu_g17d` needs `coherent(device)` and costs ~1 dependent dispatch, so cross-TG stages belong in separate dispatches rather than a coherent grid barrier.
- `dispatch-removal-pays-only-on-the-critical-path`, `mlx-compiled-decode-exact-primitive-cuts`, `semantic-review-catches-what-numeric-gate-passes`, `teacher-forced-tokens-do-not-freeze-stage-conditioning`, `measure-component-ceiling-before-optimizing`.

### (2) Evidence
Read `skills/enginetailor-profiling/SKILL.md`, `skills/metal-profile-report/SKILL.md`, `skills/enginetailor-measurement-design/SKILL.md` + `references/metal.md`, and ran CPU-only `skills/enginetailor-measurement-design/scripts/host_check.py` (Apple M5 Ultra, 80 GPU cores, macOS 27.2.1, thermal 0).
Queried Metal KernelWiki (CPU-only):
- `/Users/infini-studio/src/metal-kernelwiki/mwiki query "rms_norm reduction simd_sum exact" --limit 5` -> read `mlx-custom-rms`, `msl-optimization` (cited `msl-gemv` / `mlx-residual-rms` on reduction order & `has_w` constant).
- `/Users/infini-studio/src/metal-kernelwiki/mwiki query "dual die coherent device threadgroup fusion" --limit 5` -> `fusion`, `metal-memory-threadgroups`.

From `runs/qwen4-native-kernel-frontier/RESULT.md` §3.2–3.3 and `runs/qwen4-native-hc-msl-confirm/RESULT.md`:
- Top kernels / wall shares on the 10.71 ms decode step: GPU command-buffer occupancy 89.4% at ~320 command buffers/token (22.1 us median span, 10.6% idle ~1.10 ms/token, 2017 drains with 276 us median restart). Named HC kernels in the shader timeline: `rmsfloat32` (0.116 ms), `col_reduce_small_1_reduce_sum` (0.113 ms), `v_Sigmoidbfloat16bfloat16` (0.064 ms), pointwise HC/MoE epilogues (~0.27 ms), plus Rung 6's `omlx_qwen4_hc_norm` launch and the `down_inject` / `up` BF16 GEMVs (`w_in` 4.26 MB + `w_up` 4.19 MB = 8.45 MB/site -> 0.63 ms DRAM floor across 81 sites).
- From `campaigns/qwen4-native-m5ultra-stage2/evidence/mlx-source-provenance.md`, `rms_norm.metal`, `normalization.cpp`, `defines.h`, and installed MLX 0.32.4 headers (`gemv.h`, `unary_ops.h`) + `strings mlx/lib/mlx.metallib`:
  - `mx.fast.rms_norm(y, None, eps)` for `axis_size=2048 <= 4096` selects `rms_single_row<float, 4>` with `NT=512` (16 simdgroups), 4 **consecutive** elements per thread (`k = lid*4 + i`), default FP contraction on `acc += x*x`, `simd_sum` -> zeroed `local_sums[32]` -> `simd_sum`, `metal::precise::rsqrt(acc / uint(2048) + eps)`, and `1.0f * (x * inv)`. (Prior stage-1 failures used strided `k = t + i*NT`, wrong `NT=256`, serial loop sum over partials, and/or fast `rsqrt`.)
  - `normed @ w_in.T` (`[260, 8192]` and `[256, 8192]` BF16) selects `GEMVKernel<bfloat16_t, 1, 8, 1, 32, 4, 4>` (`BN=8, SN=32, TN=4, blockN=1024`).
  - `mix_act @ w_up.T` (`[8192, 256]` BF16) selects `GEMVKernel<bfloat16_t, BM, 1, 1, 32, TM, 4>` (`BN=1, SN=32, TN=4, blockN=128`).
  - MLX BF16 `Sigmoid` (`unary_ops.h:308-314`) executes in `bfloat16_t` (`bfloat16_t(1)/(bfloat16_t(1)+precise::exp(abs(x)))`), and `mx.mean(mix * streams, axis=-2)` executes sequential BF16 addition `(((p0+p1)+p2)+p3) * bfloat16_t(0.25f)`.

### (3) Hypothesis
> **Falsifiable claim:** Transcribing MLX v0.32.4's exact `rms_single_row<float, 4>` (`NT=512`, consecutive reads, two-stage `simd_sum`, `precise::rsqrt`) and exact BF16 `GEMVKernel` reduction orders with `#pragma clang fp contract(off)` BF16 epilogues collapses the 81 HC sites from ~8–9 dispatches/site to 3 bit-exact Metal launches/site (~405–486 dispatches removed/token) with zero ULP divergence across random and hard-magnitude trials, achieving 384/384 (100.000%) top-1, identical free-running Layer-A/B parity, flat 64.36 GB peak memory, and > 0.5 ms (> 5%) `suite_tpot_ms` reduction against accepted tip `8d613532`.

Falsified if any trial diverges by >= 1 ULP, top-1 drops below 100.000%, free-running parity differs, peak memory or swap grows, or 5/5 paired AB/BA blocks fail to win cleanly. None occurred.

### (4) Try — Exactness Validation First (Random + Hard-Magnitude Trials)

Before running in the engine, every transcribed primitive and the full HC site were verified with `mx.array_equal` on raw `uint16` BF16 bit patterns:

| Probe | Random-unit trials | Hard-magnitude trials (`1e2, 1e3, 1e-2, 1e-3, 1e-4, 50, 0.05`) | Max ULP |
|---|---:|---:|---:|
| `rms_single_row<float, 4>` transcription (`NT=512`, `N_READS=4`) | **50 / 50 exact** | **280 / 280 exact** | **0** |
| `rms_single_row<float, 4>` virtual-512 mapping (`NT=256`, 2 passes) | **50 / 50 exact** | **280 / 280 exact** | **0** |
| `GEMVKernel` `down_inj (260,8192)` `bn=8, sn=32, tn=4` | **20 / 20 exact** (mixed scales) | (vs `bn=1`: 19/20, `sn=4`: 19/20) | **0** |
| `GEMVKernel` `down_mix (256,8192)` `bn=8, sn=32, tn=4` | **20 / 20 exact** (mixed scales) | (vs `bn=1`: 19/20) | **0** |
| `GEMVKernel` `up (8192,256)` `bn=1, sn=32, tn=4` | **20 / 20 exact** (mixed scales) | (vs `bn=8`: 0/20, `sn=4`: 11/20) | **0** |
| BF16 `Sigmoid` / `silu(x/4)` / `2*sigmoid(x/4)` / sequential BF16 stream mean | **4096/4096, 2048/2048 exact** | (FP32 sigmoid: 824/4096 mismatch; FP32 mean: 653/2048 mismatch) | **0** |
| Full HC site (`written`, `inj`, `mixed`) — Variant A (2-launch) & Variant B (3-launch) | **50 / 50 exact** | **210 / 210 exact** | **0** |

### Variant Screening Log (all variants keep a VERDICT docstring in `fast_decode.py`)

| Variant | Launches / HC site | Geometry | Exactness (probe / 1-block screen) | Standalone 81-site chain (sort key) | 1-block paired AB/BA vs tip `8d613532` | VERDICT |
|---|---|---|---|---:|---:|---|
| Baseline (`8d613532`, Rung 6) | ~8–9 | `_HC_NORM_THREADS=1024` + MLX tail | 100.0% | 0.961–1.087 ms | 10.698–10.759 ms | baseline |
| **V0: 2-launch fold** (`write+norm+down` -> `up+mix`) | 2 | virtual-512 norm in all 65 down TGs (`16 KiB` `xn_tg`) + `up` `BM=4, TM=4` | 260/260 exact | 1.696–1.779 ms (**2.27x slower**) | not run in-engine | **REJECTED** (65x redundant 4-stream norm + 16 barriers/TG + 16 KiB TG occupancy hit) |
| **V1: `3launch_bm8_tm2`** (DEFAULT) | 3 | norm `NT=512` -> down+act `TM=4` (65×256) -> up+mix `BM=8, TM=2` (128×256) | 260/260 exact; **100.0% all 3 windows** | **0.803 ms** | `10.759 -> 9.454 ms` (**-1.305 ms, -12.13%**) | **KEPT (DEFAULT ON, WIN)** |
| **V2: `3launch_bm4_tm4`** | 3 | norm `NT=512` -> down+act `TM=4` (65×256) -> up+mix `BM=4, TM=4` (128×128) | 260/260 exact; **100.0% all 3 windows** | 0.784–0.840 ms | `10.701 -> 9.450 ms` (**-1.251 ms, -11.69%**) | **KEPT (non-default alt)** |
| **V3: `norm1_mlxtail`** | ~7 | 1-launch `write+norm NT=512` + MLX compiled tail (exact CH2 alone) | 330/330 exact; **100.0% all 3 windows** | (p-state spike) | `10.698 -> 10.293 ms` (**-0.406 ms, -3.79%**) | **KEPT (non-default ablation)** |

**Ablation attribution:** Solving the exact `rms_single_row` transcription alone (`norm1_mlxtail`) recovered **-0.406 ms (-3.79%)**, confirming kernel-frontier's ~-0.4 ms prediction. Fusing `down_inject + silu/2*sigmoid` and `up + sigmoid*streams mean` on top of exact `GEMVKernel` orders added a further **-0.87 ms**, delivering **-1.278 ms (-11.95%)** end-to-end across 5 paired blocks.

### (5) Judge
`V1 (3launch_bm8_tm2)` passes every correctness gate at 384/384 (100.000%), passes Layer-A/B free-running semantic parity with 100% identical outputs, wins 5/5 paired AB/BA blocks at **-11.95% (-1.278 ms)** with 0.254% drift, flat 64.36 GB peak memory, and zero swap growth. **WIN** bar (>= 5% below tip) is exceeded by 2.4x.

## 3. Acceptance Gates

```
python -m enginetailor.models.qwen4.native_smoke
  SMOKE PASS: qwen4 native lane windows=e1k,e4k,e16k tokens=1024,4096,16384 precision=fp8
  capture=pinned revision=7e689cc8aa16 vendor=<repo>/vendor/.../qwen4_exp/__init__.py

ENGINETAILOR_PREFILL_GEMM=fp8 python -m enginetailor.models.qwen4.gate_native \
  --fp8-baseline-attr=omlx_qwen4_checkpoint_native_blockwise_fp8
  GATE PASS: top1=100.000% over 384 positions, floor 98.0%, capture=VERIFIED checkpoint=VERIFIED
  (e1k 128/128, e4k 128/128, e16k 128/128)

ENGINETAILOR_PREFILL_GEMM=fp8 python -m enginetailor.models.qwen4.gate_native \
  --fp8-baseline-attr=omlx_qwen4_checkpoint_native_blockwise_fp8 --negative-control
  CONTROL PASS: corrupted outputs convicted at 50.000% top-1 (ceiling 50.0%), faithful run at 100.000%
```

Raw logs: `runs/qwen4-native-hc-megakernel/native-smoke.log`, `gate-faithful.log`, `gate-control.log`.

Note on host contention during first gate attempt: an external GPU process (`apxinf-inkling2-demo`, 18.2 GB RSS, running outside `/tmp/enginetailor-metal.lock`) ran concurrently during the initial gate invocation and caused a Metal watchdog timeout inside `native.load()` (`mx.eval(lm.parameters())`). Once that external process exited (system memory free returned to 94%), all gates, semantic parity, and the 5-block paired AB/BA completed cleanly with zero errors.

Pre-existing environment note (TASK §8): `python -m enginetailor.smoke` fails at `[2/3]` with `ModuleNotFoundError: No module named 'torch'` because `enginetailor/harness.py` eagerly imports `torch` and the frozen shared venv has none. The venv was not mutated; lane authorities (`native_smoke`, `gate_native`) pass.

## 4. Layer-A / Layer-B Free-Running Semantic Parity

Executed *before* the 5-block benchmark (`runs/qwen4-native-hc-megakernel/semantic-parity.json`, `arm_mode=hc_megakernel`, `arm_switch=fast_decode.HC_MEGAKERNEL_ENABLED`, 192 free-running greedy tokens per case):

- **Layer A (`e1k`, `e4k`, `e16k`)**: `identical: true`, `agreement_percent: 100.0%` across all 3 windows (complete original and candidate texts inspected in `semantic-parity.json`; byte-for-byte identical, zero meaning/wording/truncation changes).
- **Layer B (16k needle `BLUE-FALCON-7391` at 50% depth)**: `needle_in_prompt: true`, `baseline_answered: true`, `optimized_answered: true`, `identical: true` (both arms immediately output `BLUE-FALCON-7391`).
- **Layer B local-tail control (last 2048 tokens)**: `local_tail_is_needle_free: true`, `baseline_answered: false`, `optimized_answered: false`, `identical: true` (both arms explicitly state the document contains no security vault access code).
- **Reviewer verdict:** PASS (5/5 free-running pairs identical, zero regressions or uncertainties).

## 5. Recipe Outcomes

| Recipe | Outcome | How applied / observed |
|---|---|---|
| `exact-fusion-copies-the-stock-reduction-order` | HELD | Transcribing MLX v0.32.4 `rms_single_row<float, 4>` (`NT=512`, consecutive reads, two-stage `simd_sum`, `precise::rsqrt`, default FP contraction) and `GEMVKernel` (`bn=8/sn=32/tn=4` and `bn=1/sn=32/tn=4`) gave 330/330 RMS and 260/260 full-site bit-exact matches and 384/384 top-1. |
| `exact-row-local-producer-consumer-fusion` | HELD | Fusing `silu(v/4)` & `2*sigmoid(v/4)` onto `down_inject`'s grid and `sigmoid*streams` + BF16 stream mean onto `up`'s grid (with `#pragma clang fp contract(off)` in epilogues only) preserved 100% bit-exactness and delivered -0.87 ms beyond `write+norm` alone; folding `write+norm` into `down` (V0) lost standalone, confirming prologue-fold caution. |
| `cross-backend-norm-rope-cast-parity` | HELD | Keeping exact BF16 cast boundaries (`bfloat16_t` `Sigmoid`, sequential BF16 stream mean, FP32 scale before BF16 cast) prevented the 1-ULP drift that broke CH2. |
| `exact-simd-sum-transpose-reduce` | NOT_APPLICABLE | Stock `simd_sum` / `simd_shuffle_down` reductions were copied directly; no multi-key transpose reduce was needed. |
| `mlx-int-index-is-gather-use-views` | NOT_APPLICABLE | HC path uses direct Metal kernel buffers and contiguous slices; no integer-index gathers existed or were added. |
| `mlx-compiled-decode-exact-primitive-cuts` | HELD | Cutting ~5–6 dependent dispatches per HC site (~405–486 dispatches/token) cut decode latency by -1.278 ms (-11.95%). |
| `dispatch-removal-pays-only-on-the-critical-path` | HELD | All 81 HC sites sit directly on the serial residual critical path; removing ~5–6 dependent launches/site paid ~2.6–3.1 us/launch including eliminated command-buffer drains. |
| `teacher-forced-tokens-do-not-freeze-stage-conditioning` | HELD | Gate and Layer-A/B semantic parity ran free-running greedy (not teacher-forced) and matched 100% token-for-token. |
| `semantic-review-catches-what-numeric-gate-passes` | HELD | Full free-running Layer-A and Layer-B needle/control review ran before the 5-block benchmark and confirmed 100% semantic and token parity. |
| `measure-component-ceiling-before-optimizing` | HELD | Used the 0.63 ms HC DRAM floor and standalone 81-site chain timing strictly as sort keys; all decisions and conclusions come from in-engine paired AB/BA `suite_tpot_ms`. |

## 6. Evidence-Size Discipline & Changed Files

- Worker-owned commit: `362ac320b7530d96013adfc2bab8e0a12078449f`
  - `enginetailor/models/qwen4/vendor/mlx_vlm/models/qwen4_exp/fast_decode.py` (Rung 2c `QWEN4_OPT_HC_MEGAKERNEL`, default ON, preserving `fast_decode.ENABLED=False` and `QWEN4_OPT_HC_MSL` fallback)
  - `enginetailor/models/qwen4/native_bench.py` (added `--arm-mode hc_megakernel` to `ARM_MODES` / `_apply_arm_switch` / `run_semantic_parity`)
- No `xctrace` or `headroom capture` dumps taken. Total size of `runs/qwen4-native-hc-megakernel/`: **52 KB** (compact JSON/LOG only, well inside the 50 MiB per-file archive cap).

TASK-DONE qwen4-native-hc-megakernel
