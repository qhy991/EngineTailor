---
slug: native-prefill-sliding-attention-a
verdict: STOP
gate: n/a
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none in HEAD (== base 8b5661da, nothing committed); the withdrawn rung B failed the paired e1k TPOT/256 guard (+1.07% vs 0.5%), produced a garbled e1k/o8192 text and projects o8192 TPOT +4.3/+6.3/+10.8%
metric_name: suite_request_latency_s
metric_before: 310.83
metric_after: n/a
metric_direction: lower
metric_level: L2
gate_module: enginetailor.models.inkling2.gate_native_judge
precision: mlx_affine_q4_mixed_bf16
fp8_baseline_attr:
recipe_outcomes: none
direction_id: native-prefill-sliding-attention-nax
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: The faithful NAX sliding-window prefill kernel runs 2.39-2.54x flash_banded and cuts paired e100k TTFT 6.7%, but it changes all three greedy suite texts; their MTP acceptance is 4-10% lower and the e1k/o8192 text self-repeats into the garble flag, so it fails the paired TPOT guard and (projected) the suite; the exact re-tile peaks at 1.07x, below its 1.5x bar.
direction_evidence: RESULT.md,runs/native-prefill-sliding-attention-a/r0/price.json,runs/native-prefill-sliding-attention-a/r1/sweep.json,runs/native-prefill-sliding-attention-a/r2/sweep.json,runs/native-prefill-sliding-attention-a/r3/paired-ab-all.json,runs/native-prefill-sliding-attention-a/r3/control.json,runs/native-prefill-sliding-attention-a/r3/garble.json
direction_reopen_trigger: owner recalibration of the text-changing TPOT/garble allowance from a null distribution of faithful perturbations, a TTFT-weighted or MTP-off workload, or an exact route onto the tensor units
summary: STOP without a trial. Exact rung A peaked at 1.07x (bar 1.5x). Faithful rung B (2.4x op, e100k TTFT -6.7% paired) was withdrawn: it fails the paired e1k TPOT guard and garbles e1k/o8192, so HEAD == base.
---

# RESULT — native-prefill-sliding-attention-a

**Verdict: STOP, without a judge trial; HEAD == base `8b5661da`.**

- **Rung A (exact re-tile) is falsified.** I built 18 variants. All 18 are `array_equal` to production on every
  dumped chunk. The best runs 1.073× `flash_banded`, against the pre-registered 1.5× bar.
- **Rung B passed its standalone bar but was withdrawn.** The NAX kernel restricted to the window runs 2.39–2.54×
  `flash_banded`, and its FP32-reference error is ≤ 1.00× `flash_banded`'s. In the pre-registered paired protocol it cut
  e100k TTFT by 6.7% in every pair (24.62 → 22.97 s).
- **Why rung B was withdrawn.** It is not bit-exact, so it changes all three greedy suite texts within 7–18 tokens.
  - MTP acceptance on the new texts is lower on all three prompts (tokens/cycle −5.4% / −10.2% / −4.2%).
  - The paired e1k TPOT/256 guard fails: +1.07%, against a 0.5% limit.
  - The e1k/o8192 text loops after its answer ends (`ignore_eos`). The engine's own garble check flags it, and the judge
    admits only with 0 garbled.
  - Projected from these local measurements, the suite rises by about 12 s against R.
- **No judge trial was spent.** Per TASK §0 Time ("nothing committed → STOP without a trial"), I did not run a judge trial
  on a candidate that fails both its pre-registered guard and the judge's 0-garbled rule.

## 0. Environment and contract

- **Base:** `8b5661da7734727ee849b15e41ea3af41ca36002` (`.task-base`). **Final HEAD:** the same commit.
  - Rung B was committed as `e34881499a6805b5059490aad8298077a4355fdc` at dispatch + 25 min.
  - It was withdrawn after the paired protocol (§4) failed, using `git reset --hard` to the base.
  - The exact diff is preserved for archival in `runs/native-prefill-sliding-attention-a/rungB-e3488149.patch`.
  - No source change remains, and no protected file was touched.
- **Reference R:** judge ledger trial 64 (`6af2659d`, tree == base): ADMITTED 310.83 s.
- **Engine interpreter:** every model load, microbenchmark and timing ran this way:
  - oMLX-app CPython 3.11 + MLX 0.32.4 via `PYTHONHOME`/`PYTHONPATH`, using
    `runs/native-prefill-sliding-attention-a/run_engine.sh`;
  - under `orchestrate/lock_run.py --lock /tmp/enginetailor-metal.lock`;
  - one model process at a time, with ≥ 57 GB free before each load.
  - No `omlx` import, no server, no installs.
- **Footprint and swap:**
  - peak phys_footprint 43.22 GB, well under the 84 GB ceiling;
  - swap went 3.61 → 3.54 GB over the paired run.
- **Smoke:** `python -m enginetailor.smoke` (shared 3.9 venv) returned rc=2 at the base, after the rung-B edit and at the
  final HEAD.
  - The output was identical every time: the same 31 FAIL lines, all `No module named 'torch'`.
  - This is the host's known venv condition, not something this task caused (`smoke-base.log`, `smoke-rungB.log`).
- **Semantic review:** `ENGINETAILOR_SEMANTIC_REVIEW_REQUIRED=0` in this environment. No review artifact is required.
- **Contract ambiguity:** none. `.task-contract.json` carries no warnings. The task's `recipe_ids` is `none`.
- **Skills read:**
  - `skills/enginetailor-profiling`;
  - `skills/metal-profile-report`;
  - `skills/enginetailor-measurement-design` (+ `references/metal.md`): real captured inputs, one eval per unit, an FP32
    GPU oracle, warm shapes;
  - `skills/enginetailor-acceptance`: exact vs faithful, and broken vs miscalibrated bar (§3: recalibration is an owner
    action, so the worker records the STOP);
  - `skills/enginetailor-engine-design`: prefill specialization.
- **KernelWiki pages used** (`mwiki query 'flash attention metal simdgroup matrix threadgroup tile'` and
  `'sliding window attention banded kernel'`):
  - `msl-tiles`: a larger staging BK trades fewer barriers for more scratch and tail work. This held here: BK 64 is slower.
  - `llamacpp-metal-tuning`: tensor-unit paths are conditional and need measured dispatch.
  - `attention`: keep mask and GQA semantics; verify edges and tails.
  - `mlx-execution`: finish lazy evaluation before timing.
- **Profiler note:** attribution uses a one-command-buffer dependent-chain wall per kernel, with
  `MLX_MAX_OPS_PER_BUFFER`/`MLX_MAX_MB_PER_BUFFER` raised.
  - The task's headroom citation already names the top kernel (`flash_banded`, 2,141 calls × 1,292 µs ≈ 2.55 s per
    e100k request).
  - No new xctrace capture was needed for that decision.

## 1. R0: price of `flash_banded` on real chunks (`r0/price.json`, ≤ 45 min: done at dispatch + 8 min)

- **Dumps:** 11 real sliding-window visits, captured in-model through the production chunking (`r0/dump.py`).
  - The chunks are e1k c0, e10k c4 (last), and e100k c0 / c25 / c49 (last).
  - Sliding visits 0 and 21 were taken in each chunk, plus visit 39 in e100k c49. A chunk has 40 sliding visits.
  - K/V were sliced at a 16-aligned offset. For every dump, `flash_banded` on the slice is `array_equal` to the in-model
    production output.
- **Timing:** best of 7 dependent 10-call chains.
- **Error:** measured against a dense FP32 reference on 215 rows per chunk.

| dump | L | S | slice == prod | best µs | useful TFLOP/s | max-abs vs FP32 | mean-abs vs FP32 |
|---|---|---|---|---|---|---|---|
| e1k_c0_v0 | 1023 | 1023 | True | 517.4 | 12.44 | 0.0356 | 3.23e-04 |
| e1k_c0_v21 | 1023 | 1023 | True | 515.6 | 12.48 | 0.0331 | 5.24e-04 |
| e10k_c4_v0 | 2047 | 10239 | True | 1388.9 | 18.55 | 0.0368 | 3.30e-04 |
| e10k_c4_v21 | 2047 | 10239 | True | 1386.4 | 18.58 | 0.0343 | 5.14e-04 |
| e100k_c0_v0 | 2048 | 2048 | True | 1201.8 | 16.09 | 0.0360 | 3.28e-04 |
| e100k_c0_v21 | 2048 | 2048 | True | 1194.1 | 16.19 | 0.0350 | 5.16e-04 |
| e100k_c25_v0 | 2048 | 53248 | True | 1384.9 | 18.61 | 0.0358 | 3.23e-04 |
| e100k_c25_v21 | 2048 | 53248 | True | 1389.5 | 18.55 | 0.0342 | 4.98e-04 |
| e100k_c49_v0 | 2047 | 102399 | True | 1383.4 | 18.62 | 0.0370 | 3.23e-04 |
| e100k_c49_v21 | 2047 | 102399 | True | 1392.1 | 18.50 | 0.0346 | 4.93e-04 |
| e100k_c49_v39 | 2047 | 102399 | True | 1384.8 | 18.60 | 0.0175 | 4.12e-04 |

- The median at production shapes is 1384.9 µs, which is ≈ 2.77 s per e100k request (50 chunks × 40 visits).
- The max-abs error is bf16 output rounding of large-magnitude outputs (0.0625 = 1 ulp in [8, 16)).

## 2. R1: rung A, exact re-tile (`r1/sweep.json`; the code lives in `r1/retile_variant.py` with its VERDICT, not committed)

- **Mechanism.** Every simdgroup replays `flash_banded`'s per-row sequence over exactly the key blocks of its own
  32-row flash tile. Only these mappings change:
  - rows to threadgroups (BQ);
  - 16-key sub-steps to staging rounds (BKS);
  - the staging schedule (plain / register prefetch / double buffer).
- **Exactness first.** `array_equal` was checked against the production output on all 11 dumps before any timing.
  - **All 18 variants: 11/11 exact.** The ±0 caveat does not arise, because no sub-step outside a row's own flash tile
    range is executed.
- Base timings in the same process: 1388.8 µs (e100k c25) and 1387.5 µs (e100k c49).

| variant | exact | e100k c25 µs | e100k c49 µs | e1k µs | min speedup (L 2047/2048) |
|---|---|---|---|---|---|
| bq32_bks16_plain | 11/11 | 1351.5 | 1348.7 | 504.1 | 1.024 |
| bq32_bks16_pf | 11/11 | 1377.3 | 1375.6 | 512.4 | 1.008 |
| bq32_bks16_db | 11/11 | 1376.0 | 1376.5 | 509.2 | 0.985 |
| bq32_bks32_plain | 11/11 | 1313.4 | 1313.9 | 478.5 | 1.056 |
| bq32_bks32_pf | 11/11 | 1332.0 | 1332.5 | 484.9 | 1.040 |
| bq32_bks64_plain | 11/11 | 2177.9 | 2175.4 | 738.0 | 0.638 |
| bq64_bks16_plain | 11/11 | 1319.5 | 1330.7 | 508.0 | 1.043 |
| bq64_bks16_pf | 11/11 | 1300.2 | 1309.8 | 513.5 | 1.059 |
| bq64_bks16_db | 11/11 | 1338.7 | 1347.5 | 513.6 | 1.002 |
| **bq64_bks32_plain** | 11/11 | 1291.4 | 1291.5 | 499.5 | **1.073** |
| bq64_bks32_pf | 11/11 | 1318.8 | 1315.9 | 509.3 | 1.053 |
| bq64_bks64_plain | 11/11 | 1449.7 | 1454.7 | 555.5 | 0.908 |
| bq128_bks16_plain | 11/11 | 1433.4 | 1441.7 | 686.5 | 0.887 |
| bq128_bks16_pf | 11/11 | 1368.3 | 1363.6 | 626.3 | 0.940 |
| bq128_bks16_db | 11/11 | 1374.1 | 1380.4 | 629.5 | 0.934 |
| bq128_bks32_plain | 11/11 | 1409.4 | 1409.5 | 649.1 | 0.905 |
| bq128_bks32_pf | 11/11 | 1387.3 | 1382.7 | 640.4 | 0.918 |
| bq128_bks64_plain | 11/11 | 1450.6 | 1438.5 | 676.5 | 0.871 |

- **Falsifier fired:** standalone speedup < 1.5× → rung A is not committed.
- **Cause:** the kernel is bound by its 8×8 simdgroup MMAs (64 per simdgroup per 16-key block, ≈ 18.6 TFLOP/s useful),
  not by staging or barriers.
- **Notes on the variant space:**
  - double buffering exists only at BKS 16, because two BKS-32 buffers would need 37.9 KB of threadgroup memory, over the
    32 KB limit;
  - BKS 64 is unpadded at exactly 32 KB.
- **VERDICT:** REJECTED (docstring in `r1/retile_variant.py`).

## 3. R2: rung B, NAX sliding kernel (`r2/sweep.json`, `r2/route_check.json`)

- **Mechanism.** It uses MLX 0.32.4's `attention_nax` body (MIT, Apple; as in `nax_full_attention`), restricted to the
  key blocks that intersect each 64-query block's window.
  - One test per element: `0 ≤ d < W` adds `log2e·rel[i,h,d]`; everything else is removed.
  - The per-query sink starts each row's online softmax.
  - The route is shape-scoped: window > 0, rel extent == window, no left padding, BF16 q/rel/sink, D 128, ≥ 32 queries,
    GPU, NAX.
  - Kill switch: `ENGINETAILOR_INKLING2_SLIDING_NAX`.
- **Falsifiers** (pre-registered): standalone < 2×, or FP32 max/mean-abs error > 1.5× `flash_banded`'s, means the rung is
  not committed.
- Base timings in the same process: 1386.6 µs (c25) and 1388.5 µs (c49).

| variant (BQ, BK, PH) | e100k c25 µs | e100k c49 µs | e10k c4 µs | e1k µs | min speedup | worst max-abs ratio | worst mean-abs ratio | bar |
|---|---|---|---|---|---|---|---|---|
| **64, 32, 0 (fp32 P, stock NAX)** | 551.5 | 549.4 | 546.5 | 223.0 | **2.386** | 1.000 | 0.991 | pass |
| 64, 32, 1 (half P) | 656.5 | 660.0 | 662.0 | 260.9 | 2.072 | 1.000 | 1.000 | pass |
| 128, 32, 1 | 729.0 | 737.3 | 731.7 | 290.8 | 1.873 | 1.000 | 1.000 | fail |
| 64, 64, 1 | 1011.4 | 1030.5 | 1020.4 | 421.0 | 1.347 | 1.014 | 1.000 | fail |
| 128, 64, 1 | 1145.9 | 1167.6 | 1168.3 | 454.6 | 1.188 | 1.014 | 1.000 | fail |

- On every row of every dump, rung B (64, 32, 0) differs from `flash_banded` by at most 0.0625, which is 1 bf16 ulp at
  |o| ∈ [8, 16). There is no localized defect.
- **Route check** (`route_check.json`, PASS):
  - default-on == `nax_sliding_attention` on all 11 dumps;
  - the kill switch gives `array_equal` to the production `flash_banded` output on all 11 dumps;
  - the route is not taken for decode L 1, verify L 3/8, short L 31 or full-attention L 2048;
  - the only call site is `model_impl.attend`, and the DSpark draft calls MLX SDPA directly.

## 4. Paired protocol, rung B (TASK §2.4; `r3/paired-ab-all.json`, raw, in order)

- **Setup:** one process under the lock, with model + draft loaded once and MTP on. One untimed e1k warm-up per arm, and
  `mx.clear_cache()` after every request.
- **Arms:** A = `_SLIDING_NAX` off (`flash_banded`, the base route); B = on.

| slot | pair | arm | e100k TTFT s | e10k TTFT s | e1k TTFT s | e1k TPOT/256 ms | e100k footprint GB | swap GB |
|---|---|---|---|---|---|---|---|---|
| 0 | 0 | A | 24.5949 | 1.9612 | 0.2434 | 8.8373 | 41.92 | 3.54 |
| 1 | 0 | B | 22.9615 | 1.8096 | 0.2332 | 8.9619 | 41.79 | 3.54 |
| 2 | 1 | B | 22.9640 | 1.8018 | 0.2353 | 8.9304 | 41.77 | 3.54 |
| 3 | 1 | A | 24.6116 | 1.9617 | 0.2445 | 8.8340 | 41.92 | 3.54 |
| 4 | 2 | A | 24.6230 | 1.9608 | 0.2448 | 8.8676 | 41.92 | 3.54 |
| 5 | 2 | B | 22.9836 | 1.8067 | 0.2349 | 8.9323 | 41.79 | 3.54 |
| 6 | 3 | B | 22.9658 | 1.8046 | 0.2343 | 8.9340 | 41.77 | 3.54 |
| 7 | 3 | A | 24.6262 | 1.9619 | 0.2443 | 8.8446 | 41.92 | 3.54 |
| 8 | 4 | A | 24.6201 | 1.9645 | 0.2434 | 8.8269 | 41.92 | 3.54 |
| 9 | 4 | B | (see json) | | | 8.9323 med B | | |

(Slot 9's raw row is in `paired-ab-all.json`; all five pairs are used, with no drops and no re-runs.)

- **e100k:** pair gains +6.64 / +6.69 / +6.66 / +6.74 / +6.63%. All are positive; the median is **+6.66%** (arm medians
  24.620 → 22.966 s).
- **e10k:** +7.73 / +8.15 / +7.86 / +8.02 / +7.80% (1.962 → 1.807 s).
- **e1k TTFT:** +4.09% (0.2443 → 0.2343 s). The "within 2%" guard holds.
- **e1k TPOT/256: −1.07%** (8.837 → 8.932 ms). **Guard "not worse by > 0.5%" FAILS → pass = false.**
  - This is the decode-content effect described in §5. It is not kernel time, because decode and verify never take the
    new route.

## 5. Identity and fidelity, rung B (TASK §2.5; `r3/paired-ab-all.json`, `r3/texts.json`, `r3/garble.json`)

- **Six judge cells:** each prompt was generated for 8192 greedy tokens per arm. The o1024 cell is the 1024-token prefix
  of the o8192 output.
- **Gate prompts × 128, B vs A:**
  - p1024 identical;
  - **p4096 diverges at token 83**;
  - p16384 identical.

| prompt | first divergence | A TPOT/8192 ms | B TPOT/8192 ms | A tokens/cycle | B tokens/cycle | A garbled (o8192) | B garbled (o8192) |
|---|---|---|---|---|---|---|---|
| e1k | 18 | 8.731 | 9.279 (+6.3%) | 1.846 | 1.746 (−5.4%) | no (4-gram 0.662) | **yes (4-gram 0.341)** |
| e10k | 7 | 8.245 | 9.136 (+10.8%) | 2.055 | 1.845 (−10.2%) | no (0.694) | no (0.874) |
| e100k | 17 | 10.720 | 11.181 (+4.3%) | 1.954 | 1.873 (−4.2%) | no (0.829) | no (0.883) |

- **Where B's e1k text loops.** It answers fully in about 1200 tokens and emits `<|end_message|>`. Under `ignore_eos` it
  then restarts ("The user has repeated the same request twice…") and copies itself: tokens repeat from position 1232
  onward. Its o1024 prefix is clean.
- **Text quality.** The texts themselves read correctly. Their openings are near-paraphrases of A's (e.g. e100k: "Adam
  Smith's *The Wealth of Nations*" vs "*An Inquiry into the Nature and Causes of the Wealth of Nations*"). This is content
  drift, not nonsense.
- **Control** (`r3/control.json`): another faithful variant of the same kernel, C = (64, 32, PH 1, half P).
  - Its texts again differ from both A and B (first divergence vs A at 29 / 9 / 8).
  - Its tokens/cycle are 1.792 / 1.961 / 1.932, i.e. **−2.9% / −4.6% / −1.1% vs A**.
  - Variant D = (128, 32, 1) reproduced C's texts exactly, so it is a repeat, not an independent sample.
- **Reading the control.** Two independent text changes both sit below the base's acceptance on all three prompts (6/6).
  - This is consistent with a base text favoured by earlier selection, where text changes were admitted only if TPOT did
    not regress. Three prompts cannot separate that from chance.
  - Either way, the base texts' acceptance is not a fair centre for a 1% content allowance.
- **Teacher-forced gate score:** not measured. No judge trial was run. The TASK asks for it to be reported only next to a
  trial.

## 6. Integration-rule check (vs R = trial 64) and projected suite

- **Status:** projection only, from §4/§5 local measurements on the same engine path the judge runs (`native.generate`,
  default runtime). It is **not** a judge trial.
- **Method:**
  - TTFT deltas are the paired arm medians;
  - o8192 TPOT is R × (B/A TPOT ratio);
  - o1024 TPOT is R × (B/A cycles-to-1024 ratio).

| cell | R TTFT s | proj. TTFT Δ s | R TPOT ms | proj. B TPOT ms | 1.01 × R | TPOT rule | request Δ s |
|---|---|---|---|---|---|---|---|
| e1k/o1024 | 0.25369 | −0.010 | 9.0535 | 8.959 | 9.144 | holds | −0.11 |
| e1k/o8192 | 0.27690 | −0.010 | 8.7787 | 9.329 | 8.866 | **fails** (+ garbled) | +4.50 |
| e10k/o1024 | 1.96864 | −0.155 | 9.3937 | 9.523 | 9.488 | **fails** | −0.02 |
| e10k/o8192 | 1.97938 | −0.155 | 8.1538 | 9.035 | 8.235 | **fails** | +7.06 |
| e100k/o1024 | 24.61576 | −1.654 | 11.6010 | 11.825 | 11.717 | **fails** | −1.42 |
| e100k/o8192 | 24.62628 | −1.654 | 10.7039 | 11.164 | 10.811 | **fails** | +2.12 |

- **TTFT sums (faithful rung):** these hold.
  - e1k 0.511 ≤ 0.541;
  - e10k 3.638 ≤ 4.027;
  - e100k 45.93 s ≤ 0.97 × 49.242 = 47.77 s.
- **Projected suite:** ≈ **322.96 s (+12.1 s, +3.9% vs R)**. Neither WIN (≤ 295.29 s) nor ENABLE (< 310.83 s).
- **Admission:** the judge's 0-garbled rule would also reject the e1k/o8192 cell.
- **Conclusion:** the faithful rung fails its pre-registered integration rule on 5 of 6 TPOT cells, and the exact rung
  never reached its standalone bar.

## 7. Judgment

- **Mechanism status.** Rung A is **falsified**: the exact re-tile is MMA-bound at ≤ 1.07×. Rung B is **real at op and
  TTFT level** (2.4×, −1.65 s per e100k request) but **blocked by content** on this suite. Every non-bit-exact prefill
  change replaces the greedy texts, and the replacements cost more decode than the prefill saves.
- **Why STOP and not a trial.**
  - The rung failed the pre-registered paired guard.
  - Its e1k/o8192 output fails the judge's 0-garbled admission rule.
  - The faithful-rung TPOT rule is projected to fail on 5 cells.
  - A 50-minute full trial would only confirm a rejection.
- **Recalibration** of the content allowance is an owner action (`skills/enginetailor-acceptance` §3). I record the
  STOP. What a fair bar would need is listed under reopen.
- **What would reopen it:**
  1. an owner-calibrated allowance for text-changing changes. It should be built from a null distribution of ≥ 5
     independent faithful perturbations (per-cell TPOT and garble outcomes vs the base), plus a garble rule that does not
     convict a post-answer `ignore_eos` self-repeat;
  2. a workload where TTFT dominates or MTP is off;
  3. an exact (bit-identical) route onto the tensor units. None is known.
- If reopened, re-apply `runs/native-prefill-sliding-attention-a/rungB-e3488149.patch`. The patch is complete: kernel,
  route and kill switch.

## 8. Variants and VERDICTs

- Rung A, 18 re-tiles: `r1/retile_variant.py`. VERDICT REJECTED (≤ 1.073×, bar 1.5×). Not committed.
- Rung B (64, 32, 0): the patch's `kernels.py` comment block. VERDICT: op PASS (2.39×, error ≤ 1.00×). Withdrawn: paired
  guard FAIL (e1k TPOT/256 −1.07%), e1k/o8192 garbled, projected suite +12.1 s.
- Rung B (64, 32, 1) / (128, 32, 1) / (64, 64, 1) / (128, 64, 1): `r2/sweep.json`. Slower than (64, 32, 0); the BK 64 and
  BQ 128 variants miss the 2× bar.
- **Recipes** (worker-proposed, under `runs/native-prefill-sliding-attention-a/recipes/`; local measurements, not
  independent acceptance):
  - `faithful-prefill-change-shifts-mtp-content-on-fixed-greedy-suite` (ANTI);
  - `nax-banded-sliding-window-prefill-attention` (CONDITIONAL);
  - `simdgroup-flash-retile-is-mma-bound` (ANTI).
- **Reproduction:** `r0/dump.py` writes the dumps to `$TMPDIR/native-prefill-sliding-attention-a-dumps` (≈ 1.4 GB, outside
  `runs/` because of the 50 MiB cap). Then run `r0/price.py`, `r1/sweep.py`, and `r2/sweep.py` + `r2/route_check.py` +
  `r3/*.py` after applying the rung B patch.

TASK-DONE native-prefill-sliding-attention-a
