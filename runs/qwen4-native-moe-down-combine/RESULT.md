---
slug: qwen4-native-moe-down-combine
verdict: ENABLE
candidate_commit: 33a5c40ecc5de77745d4f1333137152597a5b9c4
baseline_commit: 41f75e14cf2335332e3eb8de160d1e4891f74490
primary_metric: suite_tpot_ms
baseline_value: 8.985
candidate_value: 8.750
delta: -0.235
gain_percent: 2.62
direction_id: qwen4-native-moe-down-combine
direction_outcome: TESTED_WIN
direction_reason_code: MEASURED_WIN
direction_reason: "Fused MXFP8 down_proj gather (offset-0 view) + shared SwiGLU + shared down_proj + fused_moe_combine into one bit-exact Metal launch per MoE layer (-120 launches/token, -40 forced 50-MB command-buffer flushes/token): 5/5 paired AB/BA blocks won vs tip 41f75e14 (8.985 -> 8.750 ms, -0.235 ms / -2.62%, -35.39% vs oMLX 13.543 ms), 330/330 standalone uint16 exact, 100.0% free-running Layer-A/Layer-B semantic parity, 384/384 (100.000%) GATE PASS, 50.000% CONTROL PASS, +0.00 GB peak, +0.00 MB swap."
direction_evidence: "RESULT.md, runs/qwen4-native-moe-down-combine/exactness.json, runs/qwen4-native-moe-down-combine/screen-1block-down_combine_rps2.json, runs/qwen4-native-moe-down-combine/screen-1block-down_shared_combine_rps2.json, runs/qwen4-native-moe-down-combine/screen-1block-down_shared_combine_rps4.json, runs/qwen4-native-moe-down-combine/semantic-parity.json, runs/qwen4-native-moe-down-combine/paired-ab-5blocks.json, runs/qwen4-native-moe-down-combine/native-smoke.log, runs/qwen4-native-moe-down-combine/gate-faithful.log, runs/qwen4-native-moe-down-combine/gate-control.log"
recipe_outcomes: "moe-sorted-combine-one-kernel-bit-exact=HELD; exact-row-local-producer-consumer-fusion=HELD; dependent-dispatch-boundary-grows-with-grid=HELD; g17d-cross-die-handoff-needs-coherent-device=NOT_APPLICABLE; decode-m1-gemv-vs-e2e-hbm=HELD; measure-component-ceiling-before-optimizing=HELD"
---

# RESULT: `qwen4-native-moe-down-combine` — **ENABLE** (`8.985 -> 8.750 ms`, `-0.235 ms` / `-2.62%` vs tip `41f75e14`, `-35.39%` vs oMLX `13.543 ms`)

- **Candidate commit:** `33a5c40ecc5de77745d4f1333137152597a5b9c4` (branch `task/qwen4-native-moe-down-combine`, base `41f75e14cf2335332e3eb8de160d1e4891f74490`)
- **Target:** `Qwen/Qwen4-35B-A3B-FP8` rev `7e689cc8aa1658cac9c3186dacd502852f312385` on 1× Apple M5 Ultra (`Mac17,15`, 80 GPU cores, 96 GB unified memory, macOS 27.2.1, Metal 4, `applegpu_g17d`, MLX 0.32.4 / oMLX 0.8.2)
- **Workload:** Text-only decode, batch 1, concurrency 1, 128 output tokens, EOS ignored, greedy, fresh request cache per visit, weights resident and warm, frozen `EXPERIENCE.md` windows `e1k` (1024) / `e4k` (4096) / `e16k` (16384).
- **Files modified (all inside `source_change_paths`):**
  - `enginetailor/models/qwen4/vendor/mlx_vlm/models/qwen4_exp/moe_fused.py`
  - `enginetailor/models/qwen4/vendor/mlx_vlm/models/qwen4_exp/fast_decode.py`
  - `enginetailor/models/qwen4/native_bench.py`
- **Evidence bundle size:** `56 KB` in `runs/qwen4-native-moe-down-combine/` (compact JSON + gate logs only; zero `xctrace` dumps).

---

## 1. MEMORY — Recipes & Prior Experience Consulted

Reviewed `recipes/INDEX.md`, `EXPERIENCE.md`, and the six task-declared recipes:

- `exact-row-local-producer-consumer-fusion` (**HELD**): Fold the row-local epilogue onto the producer's own grid, preserving exact reduction order and placing `#pragma clang fp contract(off)` in the epilogue only. Avoiding grid shrinkage preserved occupancy and yielded `+2.62%` paired e2e gain.
- `moe-sorted-combine-one-kernel-bit-exact` (**HELD**): Exact one-kernel combine using MLX's `col_reduce_small` fold order and `contract(off)` matched `uint16` `array_equal` on 330/330 trials and 384/384 full-model tokens.
- `dependent-dispatch-boundary-grows-with-grid` (**HELD**): Removing the dependent dispatch boundary after the large-grid MXFP8 `down_proj` (and eliminating 80 additional dependent launches for shared SwiGLU + shared `down_proj` plus 40 forced 50-MB command-buffer flushes) delivered `-0.235 ms/token` (`-5.88 us/layer`).
- `g17d-cross-die-handoff-needs-coherent-device` (**NOT_APPLICABLE**): All 8 routed experts plus the shared expert for each output row block execute as 9 simdgroups within the **same** threadgroup (`threadgroup=(32, 9, 1)`), handing off via `threadgroup bfloat16_t part[9 * RPS]` behind one `threadgroup_barrier(mem_flags::mem_threadgroup)`, completely avoiding cross-die device memory handoffs.
- `decode-m1-gemv-vs-e2e-hbm` (**HELD**): All candidate decisions were made via in-engine paired AB/BA `suite_tpot_ms` toggling only `fast_decode.MOE_DOWN_COMBINE_ENABLED`, never standalone microbench GB/s.
- `measure-component-ceiling-before-optimizing` (**HELD**): Honored the task's ceiling caveat (live whole-routed-section ablation 0.74 ms/token) and screened two bounded seams (3 variants total) with 1-block screens before the 5-block confirm.

---

## 2. EVIDENCE — Skills, KernelWiki, Vendor Source Inspection & Host Preflight

- **Skills loaded:**
  - `skills/enginetailor-profiling/SKILL.md`
  - `skills/metal-profile-report/SKILL.md`
  - `skills/enginetailor-measurement-design/SKILL.md` and `references/metal.md`
- **Metal KernelWiki queried (CPU-only):**
  - `/Users/infini-studio/src/metal-kernelwiki/mwiki query "fp_gather_qmm moe down combine epilogue mxfp8" --limit 5` -> read `gemm-moe` (`wiki/gemm-moe.md`)
  - `/Users/infini-studio/src/metal-kernelwiki/mwiki query "dependent dispatch threadgroup grid fusion metal" --limit 5` -> read `fusion` (`wiki/fusion.md`)
- **Vendor kernel sources transcribed verbatim (MLX 0.32.4 / oMLX 0.8.2):**
  - `mlx/include/mlx/backend/metal/kernels/fp_quantized.h:333-420, 1714`: `fp_gather_qmv_fast` -> `fp_qmv_fast_impl<bfloat16_t, 32, 8, false, false, 4>` for Qwen4's MXFP8 `down_proj` (`E=256, N=2048, K=512`, `K % 256 == 0`, 2 block iterations of `BLOCK_SIZE=256`, `mxfp8_qdot8`, `simd_sum`, `static_cast<bfloat16_t>`).
  - `mlx/include/mlx/backend/metal/kernels/gemv.h:39-247`: `GEMVKernel<bfloat16_t, BM, BN=1, SM=1, SN=32, TM, TN=4>` for Qwen4's BF16 `shared_down` (`N=2048, K=512`, `64 < K < 16*N`, `K % 128 == 0`, 4 iterations of 128, `simd_shuffle_down` 16..1 reduction).
  - `omlx/patches/qwen35_moe_router.py:617-646` (`_COMBINE_SOURCE`) and `omlx/patches/qwen35_moe_routed_decode.py:292-357`: exact `col_reduce_small` 8-lane combine order, exact BF16 `Sigmoid` (`precise::exp`, `precise::divide`), and one-expert offset-0 view pattern eliminating MLX's 50-MB command-buffer commit cap on `[256, 2048, 128]` (`268 MB`) `down_proj` weights.
- **Host preflight (`host_check.py`):** Mac Studio `Mac17,15`, M5 Ultra 80 GPU cores, macOS 27.2.1, thermal pressure `0` (nominal), 93% memory free, zero competing GPU processes, locks free.
- **Bottleneck attacked (at tip `41f75e14`, `suite_tpot_ms = 8.982 ms`):**
  In `fast_decode.py:_fast_moe_call`, after `mxfp8_gather_gate_up_swiglu`, every MoE layer (40 layers/token) still ran 4 separate dependent launches plus a forced command-buffer flush:
  1. `mx.gather_qmm(x_act, dw, ds, ...)` — binds full 268 MB `dw` (triggering MLX's 50-MB command-buffer cap -> 40 forced CB flushes/token) and materializes `[1, 1, 8, 2048]` BF16 `routed`.
  2. `_moe_shared_swiglu(sg, su)` — 40 compiled SwiGLU launches/token on `[1, 1, 512]`.
  3. `shared_h @ w_sdown_.T` — 40 BF16 GEMV launches/token (`[1, 1, 512] -> [1, 1, 2048]`).
  4. `fused_moe_combine(routed, scores, shared_down, s_scale_logit)` — 40 combine launches/token behind the large-grid `down_proj` boundary.

---

## 3. HYPOTHESIS

- **Seam 1 (`down_combine_rps2`, 1024 TGs, 8 SGs/TG = 256 threads):** Transcribe `fp_qmv_fast_impl` for `down_proj` with verified offset-0 one-expert views (`_expert_view(dw/ds)`) and assign one simdgroup per selected expert (`slot = 0..7`) in each threadgroup owning `RPS=2` output rows; write `part[8 * RPS]` to threadgroup memory, sync once, and run exact `fused_moe_combine` in `simd_gid == 0`. **Falsifiable claim:** Bit-exact 330/330 and > 0.15 ms reduction by removing 40 forced CB flushes + 40 `fused_moe_combine` launches + `[8, 2048]` intermediate traffic.
- **Seam 2 (`down_shared_combine_rps2` / `down_shared_combine_rps4`, 9 SGs/TG = 288 threads):** Add a 9th simdgroup (`slot == 8`) to the exact same threadgroup to compute exact BF16 `shared_swiglu(proj[S1:S2], proj[S2:S3])` on the fly inside exact `GEMVKernel<..., BN=1, SN=32, TN=4>` (`w_sdown`), feeding `part[8 * RPS + r]` and `proj[S3]` directly into the same combine epilogue. Collapses 4 launches + 1 CB flush -> **1 launch per MoE layer (-120 launches/token, -40 CB flushes/token)**. **Falsifiable claim:** Bit-exact 330/330, strictly faster than Seam 1 alone, and `RPS=2` (1024 TGs) vs `RPS=4` (512 TGs) tests dual-die occupancy vs `x_thread`/SwiGLU reuse.

---

## 4. TRY — Standalone Exactness & 1-Block Paired Screens

### 4a. Standalone Bit-Exactness (`runs/qwen4-native-moe-down-combine/exactness.json`)

Every variant was tested against tip `41f75e14` (`mx.gather_qmm` + `_moe_shared_swiglu` + `shared_h @ w_sdown.T` + `fused_moe_combine`) using `mx.array_equal(ref.view(mx.uint16), cand.view(mx.uint16))` (`0 ULP`) with full `E=256` weights, including boundary experts `[0, 1, 2, 127, 128, 253, 254, 255]` and duplicate experts `[255, 255, 0, 0, 128, 128, 254, 1]`:

| Variant | Random (`N=50`) | Hard-magnitude total (`N=280`) | `1e-4` | `1e-3` | `1e-2` | `0.05` | `50` | `100` | `1000` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `down_combine_rps2` (Seam 1, RPS=2) | **50/50** | **280/280** | 40/40 | 40/40 | 40/40 | 40/40 | 40/40 | 40/40 | 40/40 |
| `down_shared_combine_rps2` (Seam 2, RPS=2) | **50/50** | **280/280** | 40/40 | 40/40 | 40/40 | 40/40 | 40/40 | 40/40 | 40/40 |
| `down_shared_combine_rps4` (Seam 2, RPS=4) | **50/50** | **280/280** | 40/40 | 40/40 | 40/40 | 40/40 | 40/40 | 40/40 | 40/40 |

*(Note: `seam2_down_shared_combine_rps1` was also checked in standalone exactness and scored 50/50 + 280/280 = 330/330; only the 3 budgeted geometry variants above were wired and screened in-engine.)*

### 4b. 1-Block Paired A/B Screens (`--blocks 1 --arm-mode moe_down_combine`, tip `41f75e14` held constant)

| Variant | Seam / Grid | Base `suite_tpot_ms` | Opt `suite_tpot_ms` | Delta | Gain | `e1k` / `e4k` / `e16k` (ms) | Top-1 | Peak GB (B/O) | Swap Δ | Verdict |
|---|---|---:|---:|---:|---:|---|---:|---|---:|---|
| `down_combine_rps2` | Seam 1, RPS=2, 1024 TGs, 8 SGs/TG | 8.984 | 8.810 | -0.174 ms | +1.94% | 8.321 / 8.977 / 9.132 | 100.0% | 64.36 / 64.36 | 0 MB | KEPT (non-default ablation) |
| **`down_shared_combine_rps2`** | **Seam 2, RPS=2, 1024 TGs, 9 SGs/TG** | **8.981** | **8.770** | **-0.211 ms** | **+2.35%** | **8.255 / 8.921 / 9.135** | **100.0%** | **64.36 / 64.36** | **-8 MB** | **DEFAULT KEPT (best)** |
| `down_shared_combine_rps4` | Seam 2, RPS=4, 512 TGs, 9 SGs/TG | 8.985 | 8.883 | -0.102 ms | +1.14% | 8.366 / 9.117 / 9.165 | 100.0% | 64.36 / 64.36 | -8 MB | KEPT (non-default; superseded) |

Seam 1 alone captured `-0.174 ms` (`+1.94%`); extending to Seam 2 (`down_shared_combine_rps2`) added another `-0.037 ms` (`-0.211 ms` / `+2.35%` total, clearing the `> 0.15 ms` screen bar). Coarsening the grid to `RPS=4` (512 TGs) lost `0.11 ms` vs `RPS=2` due to doubled per-thread register state and coarser dual-die balance on `applegpu_g17d`.

---

## 5. JUDGE — Semantic Parity, 5-Block Paired Confirm & Acceptance Gates

### 5a. Layer-A / Layer-B Free-Running Semantic Parity (`runs/qwen4-native-moe-down-combine/semantic-parity.json`)

Command: `python -m enginetailor.models.qwen4.native_bench --semantic-parity --arm-mode moe_down_combine --out runs/qwen4-native-moe-down-combine/semantic-parity.json`

- **Layer-A free-running greedy parity (192 tokens/window, `MOE_DOWN_COMBINE_ENABLED` OFF vs ON):**
  - `e1k` (1024 prompt tokens): `192/192` tokens **identical** (`100.0%`)
  - `e4k` (4096 prompt tokens): `192/192` tokens **identical** (`100.0%`)
  - `e16k` (16384 prompt tokens): `192/192` tokens **identical** (`100.0%`)
- **Layer-B long-context needle retrieval (16438-token window + 2048-token needle-free local tail control):**
  - Full window (`needle_in_prompt=true`): `192/192` tokens **identical** (`100.0%`); both baseline and candidate answered `BLUE-FALCON-7391` (`[true, true]`).
  - Local tail control (`local_tail_is_needle_free=true`): `192/192` tokens **identical** (`100.0%`); neither arm fabricated the code (`[false, false]`).
- **Agent semantic review verdict:** **PASS** — zero wording, factual, refusal, or truncation differences across all 5 full-output pairs (reviewed verbatim from `semantic-parity.json`; byte-identical decoded strings in every pair).

### 5b. 5-Block Interleaved Paired AB/BA Confirmation (`runs/qwen4-native-moe-down-combine/paired-ab-5blocks.json`)

Command: `python -m enginetailor.models.qwen4.native_bench --paired-ab --blocks 5 --arm-mode moe_down_combine --out runs/qwen4-native-moe-down-combine/paired-ab-5blocks.json`
Arm switch toggled: **ONLY** `fast_decode.MOE_DOWN_COMBINE_ENABLED` (with `ENABLED=True, HC_MSL_ENABLED=True, HC_MEGAKERNEL_ENABLED=True, MXFP8_SWIGLU_ENABLED=True` held constant across both arms).

| Block | Order | Baseline (`41f75e14`) | Candidate (`33a5c40e`) | Delta | Gain | Opt `e1k` / `e4k` / `e16k` (ms) | Min Top-1 |
|---:|---|---:|---:|---:|---:|---|---:|
| 1 | BO | 8.998 ms | 8.750 ms | -0.248 ms | +2.76% | 8.242 / 8.917 / 9.091 | 100.0% |
| 2 | OB | 8.981 ms | 8.740 ms | -0.241 ms | +2.68% | 8.250 / 8.903 / 9.067 | 100.0% |
| 3 | BO | 8.997 ms | 8.773 ms | -0.223 ms | +2.48% | 8.327 / 8.924 / 9.069 | 100.0% |
| 4 | OB | 8.985 ms | 8.749 ms | -0.235 ms | +2.62% | 8.249 / 8.913 / 9.086 | 100.0% |
| 5 | BO | 8.980 ms | 8.754 ms | -0.226 ms | +2.52% | 8.252 / 8.924 / 9.085 | 100.0% |
| **Median** | **5/5 won** | **8.985 ms** | **8.750 ms** | **-0.235 ms** | **+2.62%** | **8.250 / 8.917 / 9.085** | **100.0%** |

- **Per-case medians (all 3 cases improved, zero regressions):**
  - `e1k`: `8.468 -> 8.250 ms` (`-0.218 ms`, `-2.57%`), peak `64.36 GB` (both arms)
  - `e4k`: `9.146 -> 8.917 ms` (`-0.229 ms`, `-2.50%`), peak `64.36 GB` (both arms)
  - `e16k`: `9.347 -> 9.085 ms` (`-0.262 ms`, `-2.80%`), peak `64.36 GB` (both arms)
- **Vs pinned oMLX 0.8.2 baseline (`13.543 ms`):** `-35.39%` cumulative reduction.
- **Stability & resources:**
  - Half-to-half drift: baseline `0.050%`, optimized `0.103%` (limit `<= 0.5%`).
  - Peak device memory: `64.36 GB` baseline vs `64.36 GB` optimized (`+0.00 GB`, limit `<= 72 GB`).
  - Swap usage: `5792.44 MB` before -> `5792.44 MB` after (`+0.00 MB`, zero swap growth).
  - Thermal pressure: `0` (nominal) before and after.
  - Execution verification: `fast_decode_stats.moe_down_combine_calls = 76800` (= 5 blocks × 3 windows × 128 tokens × 40 layers = 100.0% of optimized-arm MoE calls).

### 5c. Acceptance Gates (all 3 logs saved under `runs/qwen4-native-moe-down-combine/`)

1. **`native_smoke`** (`runs/qwen4-native-moe-down-combine/native-smoke.log`):
   `SMOKE PASS: qwen4 native lane windows=e1k,e4k,e16k tokens=1024,4096,16384 precision=fp8 capture=pinned revision=7e689cc8aa16`
2. **`gate_native` faithful** (`runs/qwen4-native-moe-down-combine/gate-faithful.log`):
   `GATE PASS: top1=100.000% over 384 positions, floor 98.0%, capture=VERIFIED checkpoint=VERIFIED` (`e1k=128/128`, `e4k=128/128`, `e16k=128/128`, capture sha256 `354ee9bb...`, 33-shard checkpoint content verified)
3. **`gate_native --negative-control`** (`runs/qwen4-native-moe-down-combine/gate-control.log`):
   `CONTROL PASS: corrupted outputs convicted at 50.000% top-1 (ceiling 50.0%), faithful run at 100.000%`
4. **Known pre-existing environment item (`TASK.md §8`):** `python -m enginetailor.smoke` fails at `[2/3]` with `ModuleNotFoundError: No module named 'torch'` in `enginetailor/harness.py:34` because the pinned portable venv has no torch. Untouched per immutable-venv policy; lane authorities (`native_smoke`, `gate_native`) all PASS.

---

## 6. Verdict & Reopen Trigger

- **Verdict: `ENABLE`** — clears every `ENABLE` criterion cleanly (`native_smoke SMOKE PASS`, `gate_native GATE PASS` at `384/384 = 100.000%`, `CONTROL PASS` at `50.000%`, `100.0%` Layer-A/Layer-B free-running semantic parity, `5/5` paired AB/BA blocks won against tip `41f75e14`, `-0.235 ms` / `-2.62%` > campaign `1.5%` / `0.135 ms` floor and ~19× the `0.14%` twin spread, drift `0.103% <= 0.5%`, `+0.00 GB` peak, `+0.00 MB` swap). Does not reach the `5%` (`<= 8.533 ms`) `WIN` bar on its own, so classified as `ENABLE`.
- **Reopen / next-seam trigger:** Each MoE layer now executes in 4 launches (`proj = x @ w_all_.T` -> `softmax_topk_row` -> `mxfp8_gather_gate_up_swiglu` -> `mxfp8_down_shared_combine`) with zero 50-MB command-buffer flushes and zero intermediate `routed` / `shared_h` / `shared_down` materializations. The remaining untouched MoE launch boundary is folding `softmax_topk_row` into `mxfp8_gather_gate_up_swiglu` (like `oMLX`'s `_GATE_UP_TOPK_HEAD`, removing 40 tiny 1-TG launches/token) or attacking non-MoE decode seams (30 GDN layers, 10 QSA sparse attention layers, lm_head).

TASK-DONE qwen4-native-moe-down-combine
