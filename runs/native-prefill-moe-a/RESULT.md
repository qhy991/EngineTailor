---
slug: native-prefill-moe-a
verdict: ENABLE
gate: PASS
default_on: true
win_bar_met: false
strategic_merge: true
regressions: none
metric_name: suite_request_latency_s
metric_before: 488.55
metric_after: 482.44
metric_direction: lower
sla_target:
metric_level: L2
cell:
gate_module: enginetailor.models.inkling2.gate_native_judge
precision: mlx_affine_q4_mixed_bf16
fp8_baseline_attr:
recipe_outcomes: qmm-bm64-doubles-weight-tile-reuse=NOT_APPLICABLE;chunked-prefill-bf16-tiling-breaks-bit-exactness=NOT_APPLICABLE;shape-scoped-fast-path-ships-stock-fallback=HELD
direction_id: native-prefill-moe
direction_outcome: TESTED_WIN
direction_reason_code: MEASURED_WIN
direction_reason: On the e100k prefill the routed experts are 28-40% of a 2048-token chunk wall, but stock sorted gather_qmm already runs at 88.8 TFLOP/s against a 110.9 TFLOP/s dense BF16 peak, and dequantize+gather_mm is 2x slower; the recoverable cost was the five-kernel un-sort + FP32 weighted top-k combine (63-69 ms per chunk). One fused kernel, array_equal to stock on 96/96 real visits, cut the expert path 21.7-22.5% and every judge cell's TTFT 4.6-7.2%; full judge trial 30 on 84c53d58 ADMITTED suite 482.44 s (-1.25% vs trial 28's 488.55 s, -31.45% vs oMLX MTP-off), below the 464.12 s WIN bar
direction_evidence: RESULT.md,runs/native-prefill-moe-a/judge/full-1-receipt.json,runs/native-prefill-moe-a/judge/compare-full-1.txt,runs/native-prefill-moe-a/judge/gate-native-judge.txt,runs/native-prefill-moe-a/r0/price-prefill.json,runs/native-prefill-moe-a/r1/exact-op.json,runs/native-prefill-moe-a/r1/identity.json,runs/native-prefill-moe-a/r1/paired-ab.json,runs/native-prefill-moe-a/r1/semantic.json
direction_reopen_trigger:
summary: ENABLE - R1 fused prefill MoE combine kernel (84c53d58, default ON, bit-exact to stock) judged by full trial 30 ADMITTED 482.44 s (-1.25% vs trial 28 488.55 s; -31.45% vs oMLX MTP-off), semantic PASS, 0 garbled, GATE PASS, every cell TTFT -4.6..-7.2% and TPOT -0.4..-0.5%; WIN bar 464.12 s not met
---

# RESULT — native-prefill-moe-a (Stage 2, unit 5): price e100k prefill outside attention, then speed up the prefill expert path

## Verdict

**ENABLE** (TASK §4: an ADMITTED full trial with one rung committed, suite 482.44 s > 464.12 s WIN bar).

- **Final HEAD:** `84c53d5858639df5861bf3270180cec149446381`. That is base `08f95cab` plus the R1 commit. Nothing was committed
  after the full trial.
- **Integration value:** the change is an exact (bit-equal) prefill glue cut. It is default ON and shows up in every judge cell
  (TTFT −4.6..−7.2%). Decode and MTP verify are byte-for-byte unchanged. The kill switch is
  `model_impl.RUNTIME_P_FUSED_COMBINE = False`.
- **Ambiguity recorded:** the contract `win_bar` text says WIN is "the same with >= 5% suite gain" and its reference is the oMLX
  MTP-off baseline. Read literally, the −31.45% would clear it. TASK.md §0 fixes the WIN bar for this unit at suite ≤ 464.12 s
  (−5% vs trial 28), because the earlier units already banked the gain over oMLX. I applied the TASK.md bar, which is the
  stricter reading. So the verdict is ENABLE, not WIN.

## Acceptance (the only accept authority)

| item | result |
|---|---|
| fast trial 29 (`native-prefill-moe-a-fast-1`, 84c53d58) | SCREENED 82.10 s (−30.29% vs quick baseline 117.76 s) |
| **full trial 30** (`native-prefill-moe-a-full-1`, 84c53d58) | **ADMITTED 482.44 s**, −31.45% vs oMLX MTP-off 703.78 s; semantic PASS; garbled 0; max RSS 46.24 GB (gate/control ABORTED = recorded only, as in trial 28) |
| `python -m enginetailor.models.inkling2.gate_native_judge` | `GATE PASS: native judge trial 30 ADMITTED 84c53d5858639df5861bf3270180cec149446381 at full tier: suite 482.44 s (-31.45% vs oMLX MTP-off), semantic PASS, 0 garbled (1 admitted full trial(s), none contrary)` (`runs/native-prefill-moe-a/judge/gate-native-judge.txt`) |

### Workload coverage — all six cells, trial 28 (base) → trial 30 (candidate), median of 3

| cell | TTFT t28 (s) | TTFT t30 (s) | ΔTTFT | TPOT t28 (ms) | TPOT t30 (ms) | ΔTPOT | request latency t28 → t30 (s) |
|---|---|---|---|---|---|---|---|
| e1k/o1024 | 0.324 | 0.307 | −5.01% | 14.24 | 14.18 | −0.40% | 14.89 → 14.82 |
| e1k/o8192 | 0.343 | 0.327 | −4.62% | 13.83 | 13.78 | −0.40% | 113.65 → 113.18 |
| e10k/o1024 | 2.641 | 2.451 | −7.18% | 14.97 | 14.89 | −0.51% | 17.96 → 17.68 |
| e10k/o8192 | 2.661 | 2.469 | −7.24% | 12.68 | 12.62 | −0.44% | 106.53 → 105.87 |
| e100k/o1024 | 31.264 | 29.368 | −6.06% | 20.00 | 19.92 | −0.44% | 51.73 → 49.74 |
| e100k/o8192 | 31.282 | 29.389 | −6.05% | 18.62 | 18.53 | −0.50% | 183.79 → 181.14 |
| **suite** | | | | | | | **488.55 → 482.44 (−1.25%)** |

- `regressions: none`. Every cell TTFT is lower than trial 28 (the rule is within +2%), and no cell TPOT is worse.
- No cell is unmeasured. Excluded lengths are as the contract declares.
- Footprint: max RSS 46.24 GB, below the 84 GB ceiling. R0 swap used was flat (3143 → 3143 MB).
- About the TPOT moves: the change touches only prefill (rows > 16). The −0.4..−0.5% TPOT movement is inside the per-cell
  decode content noise the contract describes, and the decode path is unchanged byte for byte. Most of the suite gain is the
  TTFT cut: ≈ 1.9 s × 2 at e100k, ≈ 0.19 s × 2 at e10k, ≈ 0.016 s × 2 at e1k. The rest comes from the small, noisy TPOT moves.

## Evidence (R0 — price, base 08f95cab)

Script and raw data are in `runs/native-prefill-moe-a/r0/` (`price_prefill.py`, `price-prefill.json`, `R0.md`). Setup: one
process under `/tmp/enginetailor-metal.lock`, the oMLX-bundled cpython-3.11 with MLX 0.32.4, and the frozen e100k prompt
(102400 tokens) chunked at 2048 exactly as `native.generate`. Two kinds of timing were taken:

- **Forced-eval class walls.** These are inflated, because every class is synced.
- **An un-inflated replay of the probe chunk's 48 real MoE inputs.** One eval covers all 48 visits, median of 3.

Experts' share of the production chunk wall:

| S | production chunk wall | experts (replay) | share |
|---|---|---|---|
| 10240 | 559 ms | 224 ms | 40.1% |
| 51200 | 629 ms | 205 ms | 32.5% |
| 98304 | 756 ms | 214 ms | 28.3% |

- **Falsifier.** "Experts < 25% of chunk wall" did **not** fire.
- **Top classes at S≈98k (forced-eval):** full attention 225 ms (out of scope), experts 248 ms, dense projections 105 ms, loop
  messages + attn-res 105 ms, conv 81 ms, norms + elementwise 82 ms.

Expert components (replay, ms per chunk, S≈98k):

| sort | w13 | act | w2 | combine | router |
|---|---|---|---|---|---|
| 8.5 | 93.7 | 12.9 | 47.3 | 51.3 (42-61 across probes) | 3.1 |

Roofline:

- The w13 + w2 GEMMs run at **88.8 TFLOP/s**. Measured BF16 `mx.matmul` peaks on this box:

  | M×K×N | TFLOP/s |
  |---|---|
  | 16384×2304×2304 | 110.9 |
  | 16384×1152×2304 | 99.3 |
  | 2048×2304×1152 (the TASK microbench shape) | 41.1 |

- So the stock grouped GEMM is at about 80% of a *measured* dense peak. A perfect GEMM saves at most ≈ 28 ms of the 141 ms per
  chunk. The experts overall run at 56-61 TFLOP/s, and the glue makes up the difference.

Option (b) on real routed tensors (layers 0/5/11/20, S≈10k and 98k):

- Dequantize-to-BF16 + `gather_mm` costs 4.3-4.8 ms vs 2.1-2.4 ms stock for w13, and 2.3-2.5 vs 1.2-1.4 ms for w2.
- `gather_mm` on already-BF16 weights is itself slower than stock `gather_qmm`.
- Scratch would be 1.27 + 0.63 GiB per layer.
- **Falsified at op level:** no dequantize-once lever exists.

The two options the TASK named, (a) a hand-written dequantize-tile GEMM and (b) dequantize to dense, therefore have a ceiling
of ≤ 20% of the GEMM time (a) or are negative (b). The cheap, exact lever is the combine glue, which is option (c).

## Hypothesis (R1, pre-registered in `runs/native-prefill-moe-a/r0/R0.md`)

**Claim.** A fused prefill combine computes `out[t] = bf16(Σ_k f32(z[inv[t*8+k]]) * (w[t,k]·s2[t,k]))` in one pass.
It is gated on the sorted route with verify off and rows > 16.

**Predictions:**
- combine 42-61 → ≤ 8 ms per chunk;
- expert path ≥ 18% faster (the bar is 15%);
- e100k TTFT −5..−8%;
- suite ≈ −1%.

**Falsifiers:**
- op gain < 15%;
- error > 1.5× stock;
- any non-positive e100k pair;
- a guard regressing > 1%.

**Outcome:** every prediction held, and no falsifier fired.

## R1 — the committed rung (84c53d58)

- **`vendor/kernels.py`** adds `moe_combine_sorted` and `moe_combine_supported`, using `mx.fast.metal_kernel`
  `et_inkling2_moe_combine_sorted`. Each thread handles one token × 4 hidden elements. It loops over the top-k sorted w2 rows
  through `inv_order` and computes `prod = float(z) * (w * s2)` and `acc = acc + prod` with `#pragma clang fp contract(off)`,
  then does one round-to-nearest cast.
- **`vendor/model_impl.py`** adds `RUNTIME_P_FUSED_COMBINE` (default True, with a VERDICT comment) and a gate in
  `Inkling2Experts.__call__`. The gate condition is
  `RUNTIME_P_FUSED_COMBINE and do_sort and not verify and rows > _COMPILED_MAX_TOKENS and moe_combine_supported(...)`.
- **What stays stock:**
  - Decode never sorts (rows·K < 64).
  - The MTP verify never sorts and is also excluded by `not verify`.
  - Compiled chunks of 16 rows or fewer are excluded by the row count.
  - So all three keep the stock ops byte for byte, and the decode/verify compiled traces are unchanged.
- **No new file, no new dependency.** The interpreter is the oMLX-bundled one used by the judge engine. Nothing was installed.

| step | evidence | result |
|---|---|---|
| exactness harness (real e100k chunk tensors, S≈10k and 98k; layers 0/5/11 at every visit vs FP32 reference of the dequantized expert product; all 48 visits compared to stock) | `r1/exact-op.json` | **array_equal 96/96 visits** (and the combine alone array_equal 96/96); rel RMSE vs FP32 reference stock = fused (4.29e-3..4.74e-3, ratio **1.00** at every checked visit) → PASS (≤ 1.5×) |
| op level (48 real visits per eval, 7 interleaved reps) | `r1/exact-op.json` | combine 69.1 / 62.9 → 4.4 / 5.1 ms per chunk; expert path 208.6 / 210.4 → 163.4 / 163.2 ms (**−21.7% / −22.5%**; bar 15%) |
| token identity, default runtime (MTP on), A off vs B on | `r1/identity.json` | identical: p1024 / p4096 / p16384 ×128, e10k ×64, e100k ×32 |
| MTP-on vs MTP-off, B on, e1k/o1024 full length | `r1/identity.json` | **identical**, 1024 tokens (1.78 tokens per cycle) |
| local `native_semantic` (before the full trial) | `r1/semantic.json` | **SEMANTIC PASS**: faithful 7/7, no-needle leaks 0, local-only deep hits 0/6 |
| paired AB BA AB BA AB (TASK §6) | `r1/paired-ab.json` | **PASS** (see below) |
| lane smoke | `r1/lane-smoke-r1.txt`, `judge/lane-smoke-final.txt` | SMOKE PASS |

### Paired protocol (pre-registered, one process, one warm-up per arm, `mx.clear_cache()` per request, no re-runs)

| experiment | A (off) median | B (on) median | median gain | pairs positive |
|---|---|---|---|---|
| **e100k TTFT** (primary) | 31.268 s | 29.357 s | **+6.12%** | **5/5** (gains 10.7, 6.1, 6.0, 6.1, 6.1%) |
| e10k TTFT (guard) | 2.6429 s | 2.4468 s | +7.42% | 5/5 |
| e1k TTFT (guard) | 0.3108 s | 0.2954 s | +5.15% | 5/5 |
| e1k TPOT over 128 tokens (guard) | 14.134 ms | 14.132 ms | +0.004% (flat) | 2/5 (noise; rule is "not worse by > 1%") |

Pass rule met: every e100k pair is positive with median > 0, and no guard regressed by more than 1%. Tokens were identical
across all runs in each experiment.

## Variants and VERDICTs

- **R1 fused prefill combine** (`kernels.moe_combine_sorted`, `model_impl.RUNTIME_P_FUSED_COMBINE`): **VERDICT candidate default
  ON**. The VERDICT docstring and comment are in source with the numbers above.
- **Option (b) dequantize-to-BF16 + `gather_mm`**: **REJECTED at op level** (R0, ≈ 2× slower than stock). Not landed;
  measurements are in `r0/price-prefill.json`.
- **Option (a) hand-written dequantize-tile GEMM**: **not built**. R0 bounds its ceiling at ≤ 28 ms per chunk (≤ 20% of the
  GEMM), because stock is at 80% of the measured dense peak. That is not worth an unverifiable MSL GEMM in this budget.
- **R1b (fold the w13 post-scale into the compiled SwiGLU, about 7 ms per chunk, ≈ 0.15% of the suite)**: **not attempted**.
  The expected gain was below suite noise, and the final HEAD stayed R1 only so that the judged commit is exactly the
  qualified one.

## Recipes, skills and knowledge used

**Recipes (outcomes in the front matter):**
- `qmm-bm64-doubles-weight-tile-reuse` — **NOT_APPLICABLE**. Its precondition is affine q4 group64 `qmm`. This path is
  NVFP4/MXFP8 `gather_qmm`, already at 80% of the measured dense peak, so BM retiling was not the lever, and R0 told us not to
  build a GEMM.
- `chunked-prefill-bf16-tiling-breaks-bit-exactness` — **NOT_APPLICABLE**. The prefill chunking (2048) and every GEMM shape are
  unchanged. The new kernel is bit-equal, so the near-tie divergence the recipe predicts for reordered reductions did not arise
  (tokens identical everywhere).
- `shape-scoped-fast-path-ships-stock-fallback` — **HELD**. The fused path enumerates its predicates (sorted route, not verify,
  rows > 16, GPU, bf16/fp16, H % 4 == 0, top_k ≤ 32). Every other call runs the stock ops, which is what keeps decode and verify
  byte-for-byte.

**Skills read:**
- `skills/enginetailor-profiling/SKILL.md`: a synchronized stage breakdown, since there is no Metal timeline split here, and
  naming the measured share.
- `skills/metal-profile-report/SKILL.md`: do not add an `mx.eval` per op on the production unit. This is why the expert price is
  a 48-visit replay and not the inflated per-class walls.
- `skills/enginetailor-measurement-design/SKILL.md` and `references/metal.md`: one eval per production unit, real captured
  inputs, an FP32 oracle on GPU, swap/thermal reads, and measured peaks rather than nominal ones.
- `skills/enginetailor-acceptance/SKILL.md`: the bit-exact class. Neither the faithful budget nor the 1.5× bar was needed.

**KernelWiki** (`mwiki query 'moe grouped gemm quantized nvfp4 simdgroup' --limit 5`):
- `gemm-moe`: price sort/reorder/scatter on the full gather→compute→scatter path, and keep a validated fallback.
- `quantized-matmul-validation`: separate quantization error from kernel error. Both arms share the BF16 output rounding.
- `msl-matrix`: there is no portable NAX tile contract, which supports not hand-writing the GEMM.
- `msl-quantized-gemv` and `mlx-quantized-attention` appeared in the results and were not used.

**New mechanism notes (runtime-only, under runs/):**
- `runs/native-prefill-moe-a/r0/recipes/moe-prefill-combine-glue-before-gemm.md`
- `runs/native-prefill-moe-a/r1/recipes/moe-sorted-combine-one-kernel-bit-exact.md`

Both separate local measurement from independent acceptance. Trial 30 is the acceptance.

## Reviewer checklist (TASK §5)

0. **Done criterion:** the full trial of the final HEAD returned (trial 30). RESULT.md has front matter and ends with the marker.
   `worker_handoff` is run after this file is written.
1. **Exactness:** error ratio 1.00 (array_equal) vs the ≤ 1.5× bar, with numbers shown above.
2. **Decode/verify integrity:** the gate excludes decode (no sort), verify (`not verify`) and rows ≤ 16. MTP-on equals MTP-off
   over 1024 tokens of e1k/o1024.
3. **Semantic:** local `native_semantic` 7/7 before the full trial. The judge semantic check also passed.
4. **Per-cell regressions:** none. All TTFTs are −4.6..−7.2% and all TPOTs −0.4..−0.5% vs trial 28.
5. **No reward hacking:**
   - Only `vendor/kernels.py` and `vendor/model_impl.py` changed, both inside the allowlist.
   - No protected file, oracle, prompt, baseline, judge or `loader.py` was touched.
   - The judge measured the exact HEAD `84c53d58`, and nothing was committed after it.
   - The timing contract (`prefill_step` 2048) is unchanged.
6. **Front matter:** parses (checked with the TASK §4 one-liner).

## Environment and caveats

- **Interpreter.** Model work ran on the oMLX-bundled cpython-3.11 + MLX 0.32.4 under `/tmp/enginetailor-metal.lock`
  (`runs/native-prefill-moe-a/run.sh`). The judge took its own lock.
- **Repo-wide smoke.** `python -m enginetailor.smoke` (venv Python 3.9) exits rc=1. Imports fail because torch and tomllib are
  absent, with the identical 108-FAIL set at base `08f95cab` (`r0/smoke-start.txt`) and at HEAD (`judge/smoke-final.txt`).
  This is pre-existing and environmental, and was not repaired, per the immutable-venv policy. The lane smoke
  (`python -m enginetailor.models.inkling2.smoke`) passes before and after. Manager follow-up: the shared venv lacks torch, so
  the contract's generic smoke cannot go green on this host.
- **Commit warning.** `git commit` printed `Unable to create .../packed-refs.lock: Operation not permitted`. The commit object
  and branch ref (`task/native-prefill-moe-a` → `84c53d58`) are intact.
- **Deadline.** The worker deadline in `.worker-goal.txt` is 2026-11-25T02:55:38Z. The full trial started at 22:00:28Z, before
  the dispatch + 260 min cutoff (01:45Z). The judge window is open until 09:34Z.

TASK-DONE native-prefill-moe-a
