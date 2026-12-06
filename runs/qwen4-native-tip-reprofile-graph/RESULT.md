---
slug: qwen4-native-tip-reprofile-graph
verdict: ENABLE
gate: PASS
default_on: true
strategic_merge: true
win_bar_met: false
metric_name: suite_tpot_ms
metric_before: 8.773
metric_after: 8.460
metric_direction: lower
metric_level: L2
regressions: none
direction_id: qwen4-native-tip-reprofile-graph
direction_outcome: TESTED_WIN
direction_reason_code: MEASURED_WIN
direction_reason: "OUTCOME 1 fresh Metal System Trace (--launch with 245,868 named shader rows) at accepted tip f9630789 proved the expired Stage-1 GPU-drain idle bubble is GONE (GPU occupancy 99.19-99.25%, CBs/token ~320 -> 45.8-47.4, median CB span 22.1 -> ~200 us, host_late 1.6-3.5 us, submit->start 0.0-8.5 us, drains 0.008-0.033/tok) while exposing the un-fused 10L QSA indexer (M=4 FP32 steel_gemm_nax 0.110-0.115 ms + SEAM C1 BF16->FP32 cast 0.017-0.033 ms + 1-TG radix select PER=2/8 0.070-0.142 ms + q_layernorm/mrope/no-op pad+concat) and QSA output-gate path as the remaining bit-exact frontier. OUTCOME 2 bit-exact fused QSA indexer (q_layernorm + MRoPE + direct BF16->FP32 block score + 4-banked simd-coalesced tight-PER radix select) + exact BF16 sigmoid(gate)*output fused into masked_decode_sdpa Pass 2 (e4k/e16k) and dense_decode_sdpa_gate Pass 2 (e1k) won 5/5 interleaved AB/BA blocks toggling ONLY fast_decode.TIP_REPROFILE_ENABLED (8.773 -> 8.460 ms, paired median -0.311 ms / -3.56%, -37.53% vs oMLX 13.543 ms; e1k -0.56%, e4k -4.89%, e16k -4.75%), 384/384 = 100.000% GATE PASS, 50.000% CONTROL PASS, SMOKE PASS, 100.0% Layer-A/Layer-B byte-identical semantic parity, +0.00 GB peak memory (64.36 GB both arms), -32.0 MB swap growth, drifts 0.250%/0.264% <= 0.5%."
direction_evidence: "RESULT.md, runs/qwen4-native-tip-reprofile-graph/evidence/tip-attribution.json, runs/qwen4-native-tip-reprofile-graph/evidence/EXTERNAL-MANIFEST.json, runs/qwen4-native-tip-reprofile-graph/paired-ab-5blocks.json, runs/qwen4-native-tip-reprofile-graph/semantic-parity.json, runs/qwen4-native-tip-reprofile-graph/native-smoke.log, runs/qwen4-native-tip-reprofile-graph/gate-faithful.log, runs/qwen4-native-tip-reprofile-graph/gate-control.log, runs/qwen4-native-tip-reprofile-graph/host-check.json"
recipe_outcomes: "ceiling-estimates-expire-when-the-tip-moves=HELD; metal-shader-table-drops-dispatches=HELD; metal-profiler-enablement-needs-recorded-device-evidence=HELD; mlx-lazy-node-construction-is-not-submission=HELD; attention-effective-tflops-prices-the-kernel-route=NOT_APPLICABLE; compile-fusion-of-parity-mandated-seams=HELD; mlx-explicit-state-compile-boundaries=HELD; measure-component-ceiling-before-optimizing=HELD"
summary: "Fresh M5 Ultra Metal System Trace at tip f9630789 closes the expired GPU-drain ceiling (99.19-99.25% GPU busy, ~46 CBs/tok, <=8.5 us drain/host-late) and prices the 10L QSA indexer+gate frontier; bit-exact QSA fused indexer + exact SDPA-gate epilogue (`QWEN4_OPT_TIP_REPROFILE`, default ON) wins 5/5 paired AB/BA blocks (8.773 -> 8.460 ms, -0.311 ms / -3.56%, -37.53% vs oMLX), 384/384 GATE PASS, 50.0% CONTROL PASS, 100% semantic parity, +0.00 GB peak -- ENABLE (strategic_merge=true)."
---

# RESULT: `qwen4-native-tip-reprofile-graph` — **ENABLE** (`8.773 -> 8.460 ms`, paired median `-0.311 ms` / `-3.56%` vs tip `f9630789`, `-37.53%` vs oMLX `13.543 ms`)

- **Candidate commit:** `37b80cc56878f4a7b5d6b8440b0d1dbf255d3220` (branch `task/qwen4-native-tip-reprofile-graph`, base `f9630789c760cb0a2df848e66c40070561a9e928`).
- **Strategic merge rationale (`strategic_merge: true`):** Both required outcomes succeeded cleanly. OUTCOME 1 delivered the fresh Metal System Trace attribution (`evidence/tip-attribution.json`) closing the expired Stage-1 `gpu-drain` ceiling with measured device evidence, and OUTCOME 2 landed a verified bit-exact `-3.56%` (`-0.311 ms`) paired median reduction (5/5 blocks won, `~25.4x` the calibrated `0.14%` twin spread, clearing the `1.5%` campaign floor across every window: `e1k -0.56%`, `e4k -4.89%`, `e16k -4.75%`) with `384/384 = 100.000%` `gate_native` PASS, `50.000%` CONTROL PASS, `100.0%` Layer-A/Layer-B byte-identical semantic parity, `+0.00 GB` peak memory, and zero regressions (`win_bar_met: false` because optional WIN bar is `>= 5%`).
- **Files modified (all strictly inside `source_change_paths`; `guard.py` PASS):**
  - `enginetailor/models/qwen4/vendor/mlx_vlm/models/qwen4_exp/qsa_fast.py`
  - `enginetailor/models/qwen4/vendor/mlx_vlm/models/qwen4_exp/fast_decode.py`
  - `enginetailor/models/qwen4/native_bench.py`
- **Evidence hygiene:** Total `runs/qwen4-native-tip-reprofile-graph/` is **380 KB** (limit `< 8 MiB`); largest file is `evidence/EXTERNAL-MANIFEST.json` at **278 KB** (limit `< 1 MiB`), byte-verifying 676 externalized trace artifacts (`816.48 MB`) in `~/Research/qwen4-native-external-evidence/qwen4-native-tip-reprofile-graph/`.

---

## 1. MEMORY — Recipes, Prior Experience & Predecessor Seam Audit

Consulted `recipes/INDEX.md`, `EXPERIENCE.md`, `runs/qwen4-native-kernel-frontier/RESULT.md`, `runs/qwen4-native-down-combine-confirm/RESULT.md`, and predecessor `runs/qwen4-native-gdn-qsa-fusion/evidence/evidence/e16k-attribution.json`:

- `ceiling-estimates-expire-when-the-tip-moves` (**HELD**): Stage 1's 10.71 ms `gpu-drain` trace (89.4% busy, 1.10 ms idle, ~320 CBs/tok) was completely obsolete at tip `f9630789` (8.754 ms); fresh trace measured 99.19-99.25% busy and ~46 CBs/tok.
- `metal-shader-table-drops-dispatches` (**HELD**): Shader table sampled ~45% of `mxfp8_gather_gate_up_swiglu` and ~8% of `gdn_decode_step`, while capturing 100% (~10/tok) of QSA indexer/SDPA kernels; idle was taken strictly from `metal-gpu-intervals` + submissions join.
- `metal-profiler-enablement-needs-recorded-device-evidence` (**HELD**): Used `headroom capture --launch` (never `--attach`) with bound shader-timeline template; verified 75,242 GPU intervals, 69,205 submissions, and 245,886 named shader rows.
- `mlx-lazy-node-construction-is-not-submission` (**HELD**): Pipelined `build` span (~8.0-9.0 ms) carries 99.2% GPU utilization because `_EAGER_DISPATCH` submits async command buffers during graph build.
- `compile-fusion-of-parity-mandated-seams` & `mlx-explicit-state-compile-boundaries` (**HELD**): Explicit-state `mx.compile` over 29 pure GDN decoder blocks ran 100% bit-exact (`11,136` calls) and won standalone (`0.155 -> 0.110 ms/layer`), but slightly regressed pipelined e2e `e1k` (`8.300 -> 8.323 ms`, `+0.28%`) because the GPU is already 99.24% busy and every GDN+HC+MoE op is already a custom Metal kernel or GEMV. Kept behind `QWEN4_OPT_TIP_REPROFILE_COMPILE_BLOCK=0` (default OFF) as a recorded ablation.
- `measure-component-ceiling-before-optimizing` (**HELD**): Direct live pricing eliminated SEAM A (BF16 projection concat: QSA `+0.015 ms`, GDN `-0.037 ms` slower and non-exact) and SEAM C1 cast-only (`0.009-0.013 ms`), pointing directly to the full QSA indexer + SDPA-gate fusion.
- `attention-effective-tflops-prices-the-kernel-route` (**NOT_APPLICABLE**): Decode QSA at `M=1` is dispatch/bandwidth/tiling-bound, not long-sequence prefill compute-bound.
- `tested_rejected` items respected: did NOT re-run `MLX_MAX_OPS_PER_BUFFER`, `MB_PER_BUFFER`, `QWEN4_EAGER_EVERY`, or disabling `_EAGER_DISPATCH`.

---

## 2. EVIDENCE — OUTCOME 1 Fresh Tip Attribution (`evidence/tip-attribution.json`)

- **Skills read & applied:** `enginetailor-profiling`, `metal-profile-report` (+ `references/headroom-report.md`), `enginetailor-attainable-roofline`, `enginetailor-launch-graph`, `enginetailor-measurement-design` (+ `references/metal.md`), `enginetailor-hillclimb`, `enginetailor-engine-design`, `enginetailor-campaign-advisory`, `enginetailor-acceptance`.
- **Metal KernelWiki queried (CPU-only):** `mwiki query 'mlx compile graph command buffer drain idle decode' --limit 5` and `'qsa sparse attention pooled keys cast bf16 fp32' --limit 5` -> read `fusion` (`wiki/fusion.md`), `metal-profiling` (`wiki/metal-profiling.md`), `mlx-async-evaluation` (`wiki/mlx-async-evaluation.md`).
- **Host preflight (`host-check.json`):** `Mac17,15` Apple M5 Ultra (80 GPU cores, `AGXAcceleratorG17X`), macOS 27.2.1, `xctrace 27.2 (27B52)`, thermal `0`, 94% memory free. Calibrated boot rates: `copy_neg` 729.2 GB/s, `sum` 679.3 GB/s, `matmul_bf16` 114.4 TFLOP/s, dependent dispatch floor `t0 = 1.82 us`.

### 2a. Fresh GPU Timeline Attribution vs Expired Stage-1 Trace (`f9630789`)

Command: `python -m enginetailor headroom capture --out ~/Research/qwen4-native-external-evidence/qwen4-native-tip-reprofile-graph/trace-launch --time-limit 90 --launch -- ...` (`tool_starts=true`, `capture_valid=true`, `export_parsed=true`, `bottleneck_attributed=true`).

| Metric | Expired Stage-1 (`10.71 ms`) | Fresh `e1k` (`8.269 ms`) | Fresh `e4k` (`8.923 ms`) | Fresh `e16k` (`9.132 ms`) |
|---|---:|---:|---:|---:|
| GPU Busy share (%) | 89.4% | **99.24%** (`8.209 ms`) | **99.19%** (`8.853 ms`) | **99.25%** (`9.146 ms`) |
| GPU Idle share (%) | 10.6% (`~1.10 ms`) | **0.76%** (`0.0630 ms`) | **0.81%** (`0.0721 ms`) | **0.75%** (`0.0687 ms`) |
| — `submit->start` after drain | 48.7% (`0.536 ms`) | **0.00 us** (0.0%) | **8.53 us** (11.8%) | **3.00 us** (4.4%) |
| — `host_late` | 38.2% (`0.420 ms`) | **1.61 us** (2.6%) | **3.44 us** (4.8%) | **3.50 us** (5.1%) |
| — `queued_stall` | 13.1% (`0.144 ms`) | **61.40 us** (97.4%) | **60.10 us** (83.4%) | **62.25 us** (90.6%) |
| Command buffers / token | ~320 | **45.75** | **45.99** | **47.44** |
| Median CB span (us) | 22.1 us | **196.58 us** | **201.50 us** | **201.42 us** |
| Drains / token (cold restart med) | ~2.0 (`276 us`) | **0.0081** (1 drain, `861 us`) | **0.0325** (4 drains, `362 us`) | **0.0164** (2 drains, `183 us`) |
| Trace observer overhead | — | `+0.03%` | `+0.03%` | `+0.91%` |

### 2b. Named-Shader Bottleneck Attribution & Seam Prices (`e1k` / `e4k` / `e16k`)

- **Closed below 0.14% (`0.012 ms`) twin spread:** GPU drain `submit->start` (`0.00-8.53 us`), `host_late` (`1.61-3.50 us`), and standalone SEAM C1 `pooled_keys` cast without fusing the scorer (`0.009 ms` e4k / `0.013 ms` e16k microbench; `0.017/0.033 ms` shader).
- **Priced far above 0.14% twin spread (100% captured, ~10 calls/tok):**
  1. **QSA Indexer chain on `e4k`/`e16k`:** `steel_gemm_fused_nax_nt_float32_float32_bm128_bn64_bk512` (M=4 skinny query on 128x64 NAX tile: **`0.110 ms` e4k / `0.115 ms` e16k**) + SEAM C1 BF16->FP32 casts (`0.017/0.033 ms`) + `qsa_decode_select_mask` (1-TG radix select, `PER=2` e4k / `PER=8` e16k: **`0.070 ms` e4k / `0.142 ms` e16k**) + `q_layernorm` `rmsfloat32` (`0.025 ms`) + duplicate-operand `mrope` (`0.018 ms`) + no-op `mx.pad`/`mx.concatenate` `gg1_copybool` (`0.007-0.014 ms`) = **`0.25-0.35 ms/tok` pure shader time** plus ~80 dependent dispatches.
  2. **QSA SDPA + output gate across ALL 3 windows (`e1k`/`e4k`/`e16k`):** `masked_decode_sdpa_1` (`0.221/0.256 ms`) + `masked_decode_sdpa_2` (`0.084/0.132 ms`) on `e4k`/`e16k`, dense `sdpa_vector_2pass_2` (`0.102 ms`) on `e1k`, plus `v_Sigmoid` + `vv_Multiply` + `gg2_copy` (~`0.045 ms` critical-path dispatches before `o_proj`).

---

## 3. HYPOTHESIS & CANDIDATE LOG (Every Variant Keeps a VERDICT)

**Falsifiable claim:** Replacing the 8-op QSA indexer chain with two bit-exact Metal kernels (`omlx_qwen4_qsa_index_score_bf16` fusing `q_layernorm` + single-operand `mrope` + direct BF16->FP32 block scoring -> `omlx_qwen4_qsa_select_mask_keys` with 4-banked simd-coalesced histogram and tight `PER = ceil(blocks/1024)` returning `[1,1,1,key_len]` directly) AND fusing exact `#pragma clang fp contract(off)` BF16 `sigmoid(gate) * out` directly into `masked_decode_sdpa` Pass 2 (`e4k`/`e16k`) and `dense_decode_sdpa_gate` Pass 2 (`e1k`) reading gate directly from `q_proj` will cut `e4k`/`e16k` by `~0.3-0.5 ms` and `e1k` by `~0.04-0.08 ms` (`-0.23 to -0.38 ms` `suite_tpot_ms`) while remaining `384/384 = 100.000%` exact.

| Variant | Scope | Exactness (hard-mag + e2e) | Measured | Verdict |
|---|---|---|---|---|
| **V1: `TIP_REPROFILE_QSA_ENABLED` (default ON)** | Fused QSA indexer + Pass-2 exact-sigmoid gate (`e1k`/`e4k`/`e16k`) + prewarm | Pass2+gate `120/120` `uint16` exact (`1e-3..1e3`); Indexer `30/30` mask exact (`1e-2..1e2`); e2e `384/384 = 100.000%` | **5/5 blocks won: `8.773 -> 8.460 ms` (`-0.311 ms`, `-3.56%`)** | **KEPT (default ON)** |
| V2: `TIP_REPROFILE_COMPILE_BLOCK_ENABLED` (default OFF) | Explicit-state `mx.compile` on 29 pure GDN decoder blocks (graph-scope row) | `100.0%` exact (`11,136` calls) | Standalone `0.155 -> 0.110 ms/L`; e2e `e1k 8.300 -> 8.323 ms` (`+0.28%` slower) | **REJECTED (default OFF, kept as ablation)** |
| V3: SEAM A BF16 projection concat | 10L QSA & 30L GDN 4-proj concat | QSA exact, GDN **NOT exact** | QSA `+0.015 ms` isolated, GDN `-0.037 ms` slower | **REJECTED (not wired)** |

---

## 4. TRY & JUDGE — Verification, 5-Block Paired AB & Semantic Parity

### 4a. Acceptance Gates (all green on commit `37b80cc5`)

- `native_smoke` (`runs/qwen4-native-tip-reprofile-graph/native-smoke.log`): `SMOKE PASS: qwen4 native lane windows=e1k,e4k,e16k tokens=1024,4096,16384 precision=fp8 capture=pinned revision=7e689cc8aa16`
- `gate_native` faithful (`runs/qwen4-native-tip-reprofile-graph/gate-faithful.log`): **`GATE PASS: top1=100.000% over 384 positions, floor 98.0%, capture=VERIFIED checkpoint=VERIFIED`** (`e1k=128/128`, `e4k=128/128`, `e16k=128/128`, `42.191 s`).
- `gate_native --negative-control` (`runs/qwen4-native-tip-reprofile-graph/gate-control.log`): **`CONTROL PASS: corrupted outputs convicted at 50.000% top-1 (ceiling 50.0%), faithful run at 100.000%`**.
- `orchestrate/guard.py`: `guard: PASS — judges and oracle untouched by this branch.`
- Known pre-existing environment item (`TASK.md §8`): `python -m enginetailor.smoke` fails at `[2/3]` with `ModuleNotFoundError: No module named 'torch'` in this immutable shared venv; lane authorities (`native_smoke`, `gate_native`) all PASS.
- Host-contention note (`TASK.md §9`): External `inkling2_prod_bench` (outside `/tmp/enginetailor-metal.lock`) caused brief load timeouts and contaminated Pair 4 of an earlier 5-block run (preserved in `evidence/paired-ab-5blocks-contended.json`); all final confirmation and gate runs executed cleanly on an idle GPU holding both `~/.cache/enginetailor/metal-measure.lock` and `/tmp/enginetailor-metal.lock`.

### 4b. 5-Block Interleaved Paired AB/BA (`runs/qwen4-native-tip-reprofile-graph/paired-ab-5blocks.json`)

Command: `python -m enginetailor.models.qwen4.native_bench --paired-ab --blocks 5 --arm-mode tip_reprofile --out runs/qwen4-native-tip-reprofile-graph/paired-ab-5blocks.json`
Arm switch toggled: **ONLY** `fast_decode.TIP_REPROFILE_ENABLED` (all prior rungs ON, `DENSE_QUANT_MODE="off"` in both arms).

| Block | Order | Baseline (`f9630789`) | Candidate (`37b80cc5`) | Delta | Gain | Opt `e1k` / `e4k` / `e16k` (ms) | Peak GB (B/O) | Min Top-1 |
|---:|---|---:|---:|---:|---:|---|---|---:|
| 1 | BO | 8.7835 ms | 8.4871 ms | -0.2964 ms | +3.37% | 8.2257 / 8.4946 / 8.7411 | 64.36 / 64.36 | 100.0% |
| 2 | OB | 8.7908 ms | 8.4603 ms | -0.3305 ms | +3.76% | 8.2353 / 8.4851 / 8.6606 | 64.36 / 64.36 | 100.0% |
| 3 | BO | 8.7622 ms | 8.4507 ms | -0.3115 ms | +3.56% | 8.2039 / 8.4915 / 8.6566 | 64.36 / 64.36 | 100.0% |
| 4 | OB | 8.7652 ms | 8.4653 ms | -0.2999 ms | +3.42% | 8.2210 / 8.4837 / 8.6912 | 64.36 / 64.36 | 100.0% |
| 5 | BO | 8.7728 ms | 8.4514 ms | -0.3214 ms | +3.66% | 8.2534 / 8.4939 / 8.6068 | 64.36 / 64.36 | 100.0% |
| **Median** | **5/5 won** | **8.773 ms** | **8.460 ms** | **-0.311 ms (paired)** | **+3.56%** | **8.226 / 8.492 / 8.661** | **64.36 / 64.36** | **100.0%** |

- **Per-case breakdown (policy-1 `per_case_only` reporting; every case improved, zero regressions):**
  - `e1k` (1024 in / 128 out): `8.272 -> 8.226 ms` (`-0.046 ms`, **`-0.56%`**), peak `57.29 GB` (B: `57.28-57.29`, O: `57.29`), top-1 `100.0%`
  - `e4k` (4096 in / 128 out): `8.929 -> 8.492 ms` (`-0.437 ms`, **`-4.89%`**), peak `60.44 GB` (both arms), top-1 `100.0%`
  - `e16k` (16384 in / 128 out): `9.093 -> 8.661 ms` (`-0.432 ms`, **`-4.75%`**), peak `64.36 GB` (both arms), top-1 `100.0%`
- **Stability & resource guards:** half-to-half drift `0.250%` (baseline) / `0.264%` (optimized) (`<= 0.5%`), peak `64.36 GB` both arms (`+0.00 GB`, `<= 72 GB`), swap growth `-32.0 MB` (`5907.56 -> 5875.56 MB`), thermal `0`, reachability `tip_reprofile_qsa_calls = 19200` (`100.0%` of optimized-arm QSA calls).

### 4c. Complete Free-Running Semantic Output Review (`runs/qwen4-native-tip-reprofile-graph/semantic-parity.json`)

Command: `python -m enginetailor.models.qwen4.native_bench --semantic-parity --arm-mode tip_reprofile --out runs/qwen4-native-tip-reprofile-graph/semantic-parity.json`

- **Layer-A free-running greedy parity (192 tokens/window):** `e1k` `100.0%` (`identical=true`), `e4k` `100.0%` (`identical=true`), `e16k` `100.0%` (`identical=true`).
- **Layer-B long-context needle retrieval:** 16,438-token full window `100.0%` (`identical=true`, both arms extracted `BLUE-FALCON-7391` `[true, true]`); 2,048-token needle-free local tail control `100.0%` (`identical=true`, both arms refused fabrication `[false, false]`).
- **Agent semantic review verdict (worker `qwen4-native-tip-reprofile-graph`):** **PASS** — all 5 full output pairs inspected verbatim; 100.0% byte-identical with zero omissions, contradictions, refusals, or truncations.

---

## 5. Final Verdict & Next-Frontier Notes

- **Verdict: `ENABLE` (`strategic_merge: true`, `default_on: true`, `gate: PASS`, `win_bar_met: false`)** on candidate commit `37b80cc56878f4a7b5d6b8440b0d1dbf255d3220`.
- **Remaining bit-exact frontier:** GPU is 99.2% occupied with ~46 CBs/tok; `e16k - e1k` has been nearly halved (`0.821 -> 0.435 ms`). Further bit-exact QSA reduction requires a faithful/exact sparse-SDPA partition reduction (SEAM C2 `BLOCKS=512` partials traffic, ~0.08 ms on e16k) or `argmax_bfloat16` parallelization (`0.072 ms` across all 3 windows, outside this task's `source_change_paths`); larger gains (`< 6 ms`) belong to Track A opt-in dense quantization (`lm_head`, shared experts, mixed Q4).

TASK-DONE qwen4-native-tip-reprofile-graph
