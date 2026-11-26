---
slug: native-verify-lmhead-screen-a
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: "integration rule fails at e1k: TTFT sum 0.53532 s = 1.0227 x R 0.52346 s (limit 1.02 x); e10k 1.0076 x and e100k 1.0037 x pass; every cell TPOT <= R (-0.16 .. -1.66 %)"
metric_name: suite_request_latency_s
metric_before: 320.42
metric_after: 318.12
metric_direction: lower
sla_target:
metric_level: L2
cell:
gate_module: enginetailor.models.inkling2.gate_native_judge
precision: mlx_affine_q4_mixed_bf16
fp8_baseline_attr:
candidate_commit: fa92518e28b677f422f8a633ee0b0e730d8fd5af
judge_trials: "fast 60 SCREENED 58.66 s; full 61 ADMITTED 318.12 s"
recipe_outcomes: none
direction_id: native-verify-lmhead-screen
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: "A certified q8 g64 screen decides the exact verify's lm_head argmax token-identically: 0 certificate failures and selected token array_equal on 45,290 real verify rows (R0 + identity) and 3,418 near-tie rows. It halves the head's dependent-chain cost (1092.5 -> 510.5 us) and lowers every judge cell's TPOT by 0.16-1.66 %. But full trial 61 (ADMITTED 318.12 s, -0.72 % vs R 320.42 s) has e1k TTFT sum 1.0227 x R, above the pre-registered 1.02 x, so the integration rule fails. The screen touches no prefill code, and an in-process A/B with the q8 copy freed vs resident did not reproduce the TTFT rise (e1k -0.64 %, e10k -0.25 %). The q4 rungs (a)/(b) were falsified at R0 (bound ~27 logits, 58-62 % certificate failure at K = 4096)."
direction_evidence: RESULT.md,runs/native-verify-lmhead-screen-a/r0/price.json,runs/native-verify-lmhead-screen-a/r2/paired-ab-rungc.json,runs/native-verify-lmhead-screen-a/r4/judge/integration-check.json,runs/native-verify-lmhead-screen-a/r4/ttft-residency.json
summary: "Rung c (certified q8 screen, RUNTIME_V_HEAD_SCREEN, commit fa92518e) is token-identical to base. Paired e1k TPOT +2.27 % (5/5) and full trial 61 ADMITTED at 318.12 s (-0.72 % vs R), every cell TPOT below R, GATE PASS. STOP under the pre-registered integration rule: the e1k TTFT sum is 1.0227 x R (limit 1.02). Rung 0 failed its every-pair rule; q4 rungs (a)/(b) were falsified at R0."
---

# native-verify-lmhead-screen-a: the verify lm_head as a certified screen (Stage 4, unit 3)

## Conclusions (numbers first)

- **Verdict: STOP** (pre-registered integration rule). The candidate is commit
  `fa92518e28b677f422f8a633ee0b0e730d8fd5af` (parent = base `3b7c0bc2`). The commit has `RUNTIME_V_HEAD_SCREEN` ON by
  default; because the verdict is STOP it must not be integrated, so the tip default is unchanged and the front matter
  says `default_on: false`. Nothing was committed after the full trial.
- **Judge.**
  - Full trial **61**: **ADMITTED, 318.12 s**. That is **-0.72 %** vs R (trial 59, 320.42 s) and -54.80 % vs the oMLX
    MTP-off baseline. Semantic PASS, 0 garbled, max RSS 43.35 GB.
  - Fast trial 60: SCREENED, 58.66 s.
  - `gate_native_judge`: **GATE PASS** (trial 61); negative control: CONTROL PASS.
- **Integration rule vs R (trial 59) fails at one prompt length.**

  | prompt | TTFT-sum ratio vs R | limit | result |
  |---|---:|---:|---|
  | e1k | **1.0227** | 1.02 | **fails** |
  | e10k | 1.0076 | 1.02 | passes |
  | e100k | 1.0037 | 1.02 | passes |

  - Every cell's TPOT is ≤ R: -1.01, -1.66, -0.98, -1.36, -0.22 and -0.16 %.
  - Under §4 this is **STOP**, with the failing length in `regressions`. The suite also misses the WIN bar
    (≤ 304.40 s).
- **Mechanism, measured.**
  - Dependent-chain price of the verify head (BF16 gemv + epilogue + argmax): **1092.5 → 510.5 µs**, saving
    0.58 ms per cycle.
  - Paired e1k TPOT/256: **+2.27 % median, 5/5 pairs positive**. Guard e100k TPOT/128: +1.64 %. Guard e1k TTFT/64:
    -0.82 %, i.e. B faster.
  - Judge TPOT: -0.16 to -1.66 % per cell.
- **Exactness.** The selected token is `array_equal` to the BF16 argmax on every verify row checked:
  - R0 real rows: 1,709;
  - identity runs: 43,581 (six full-length cells + gate);
  - near-tie rows: 3,418 (3,022 with the top-2 compared values BF16-equal, 388 one ulp apart).
  - **0 certificate failures** anywhere. The six judge cells, the gate prompts and the 18 judge texts of trial 61 are
    all identical to base / trial 59.
- **Is the TTFT rise caused by this change? Not shown.**
  - The change touches no prefill code (`git diff` below).
  - The in-process paired TTFT is -0.82 %, i.e. B faster.
  - A post-trial A/B with the q8 copy **freed** (A) vs resident (B) gives TTFT B-A of **-0.64 %** at e1k/o1024 (B
    slower in 2/5 pairs) and **-0.25 %** at e10k (1/5). It also gives e1k TPOT -2.70 % (5/5).
  - Yet every one of trial 61's 18 TTFT repeats sits above trial 59's: e1k by ~+1..+4 %, e10k/e100k by ~+0.1..+1.6 %.
    Fast trial 60 likewise had e10k/e100k TTFT at +0.95 / +0.79 %.
  - The cause is unresolved (see Reopen).

## Protocol interpretation recorded for root review (ambiguity)

1. **`default_on` on a STOP.** The candidate commit has the screen ON by default, but a STOP is not integrated, so I
   wrote `default_on: false`, following earlier STOP results. The kill switch is `RUNTIME_V_HEAD_SCREEN = False`.
2. **Rung 0 vs. the R1 ladder order.** TASK §2 lists rung 0 as independent. I paired it first; it failed the every-pair
   rule (pair 5 = -0.26 %), so it is committed default **OFF** with its VERDICT. Rung c was then paired against the
   base path (A = both switches off), as the rule "A = this rung's switch off (earlier rungs on)" requires when no
   earlier rung was accepted.
3. **Monotonicity premise.** TASK §1 assumed the softcap map T is monotone over BF16. The exhaustive check shows it is
   not: MLX's `tanh` has 8 decreasing steps at |x| ≥ 236. The screen therefore does not rely on monotonicity. Its
   threshold uses a per-BF16-pattern table built from the running max/min of the production T (kernels.py comment;
   `model_impl._threshold_table`).
4. **"No arithmetic narrowing of any value that reaches the token decision."** The q8 values decide only which rows
   are rechecked. Each rechecked value is the production kernel's own BF16 output, `array_equal` to the full kernel's
   (570/570 cycles gathered-equal). Rows are excluded only by a rigorous bound.
5. **Global smoke.** `python -m enginetailor.smoke` exits 2 at import (`No module named 'torch'`, control venv Python
   3.9). It does the same on a pristine `git archive` of the base, so the failure comes from the environment. The lane
   smoke `python -m enginetailor.models.inkling2.smoke` is **SMOKE PASS** after every edit.

## Evidence before coding (R0)

**Top kernels / wall share** (the manager's capture, cited in TASK §1, `runs/native-s4-floor-reanchor-a/RESULT.md`
R4/R6a):
- the verify lm_head `multirow_gemv` 3×2304×201024 costs **0.807 ms per e1k cycle**, at the 1148 GB/s read roof;
- the verify + 2 Markov argmaxes cost 3 × 43 µs;
- 1 ms/cycle = 14.96 suite s.

No new capture was taken. At roof, the only lever is bytes.

**Census** (`r0/census.json`, `tools/r0_census.py`): base, MTP on, 331 e1k + 239 e100k verify cycles = **1,709 real
final-norm rows**, kept by a hook that changes no behaviour.
- Real rows have ‖x‖₁ median **7,722** (range 3,713 to 9,916).
- The top-1 vs top-2 compared-value gap has median 2.06; 17 rows have an exact tie.

| rung | bound B (median) | median \|C\| | p98 | max | fail @K=4096 | true argmax ∈ C |
|---|---:|---:|---:|---:|---:|---|
| (a) q4 g64 (draft copy) | 27.3 logits | 26,937 | ~200k | 200,058 | 63 % | 100 % |
| (b) q4 + m=8 / 16 / 32 exact channels | 27.3 / 26.9 / 26.2 | 18,160 / 15,152 / 11,153 | ~199k | 200,058 | 62 / 60 / 58 % | 100 % |
| **(c) q8 g64** | **2.36** | **1** | **7** | **25** | **0 %** (0 % at K=64) | **100 %** |

**R0 falsifier** (`r0/price.json`):
- clause 1 does not fire: rung (c) meets the bar;
- clause 2 does not fire: the priced saving is 0.58 ms per e1k cycle (dependent chain) ≥ 0.20.

**R0 STOP did not fire.**

**Price** (`r0/price2b.json`, real BF16 lm_head and real rows; one command buffer; 48 cycles where each input depends on
the previous target; best of 7, µs per verify head):

| piece | µs |
|---|---:|
| stock: BF16 multirow + astype/softcap/bias + `mx.argmax` | 1092.5 |
| BF16 multirow alone | 903.0 |
| rung 0: BF16 multirow + table epilogue + parallel argmax | 933.9 |
| **rung c screen, TM 2 / BM 8** (q8 pass + L\* + select + gathered recheck + final) | **510.5** |
| q8 screen kernel alone (506.6 MB, ≈ 1.09 TB/s) | 466.2 |
| tile sweep TM/BM 4/8, 4/4, 2/16 | 519.9 / 515.5 / 516.3 |
| verify epilogue + argmax only: stock vs rung 0 (chain op 21.8) | 103.6 vs 36.3 |
| draft [V] argmax: `mx.argmax` vs rung 0 | 63.5 vs 26.2 |

For reference, MLX's 3-row q8 `quantized_matmul` alone costs 423 µs (independent chain, `r0/price-pass1.json`). The
custom pass also emits the bound and the tile maxima.

KernelWiki (`r0/kernelwiki.txt`, hypotheses only):
- `msl-quantized-gemv` (packed unpack / per-group scale-bias factoring: the screen factors s·Σq·x + b·Σx per group);
- `msl-gemv` (reduction order: why the recheck must reuse the production template);
- `quantized-matmul-validation`, `gemm-moe`;
- for selection: `fusion`, `runtime-measurement`, `mlx-execution`.

No page covered certified selection; the threshold select replaces `argpartition` (383 µs in T1).

## Hypothesis (falsifiable, written before coding)

A q8 g64 screen of the verify lm_head, with a rigorous per-row bound, certifies the argmax on ≥ 98 % of real verify
rows with ≤ 64 candidates. It costs ≤ 0.55 ms per head, against ~1.09 ms today. The paired e1k TPOT then improves in
every pair, and the tokens are identical by construction.

Measured result: 100 % of rows certify, with at most 25 candidates. The head costs 0.51 ms. All 5 pairs are positive.

## Rung 0 — exact table epilogue + parallel argmax (`RUNTIME_V_ARGMAX_PAR`, committed default OFF)

- **What it does.**
  - `kernels.argmax_rows` is a two-pass argmax: 2048-wide chunk partials, then one threadgroup per row. It follows MLX
    0.32.4's `mx.argmax` rule, which I probed (`r0/nan-probe.log`): NaN is the maximum and the first NaN wins; then
    strictly greater; ties go to the smallest index.
  - The verify's compared value is read from `ttab[bits(bf16)] + bias`. `ttab` is the production MLX op chain
    evaluated once per BF16 pattern.
  - The draft's two Markov argmaxes use the plain variant.
- **Exactness.**
  - `ttab + bias == production` on 570/570 real cycles.
  - Argmax equal on 1,709/1,709 real rows and 1,500/1,500 constructed rows (ties, BF16-quantized, -inf prefixes, NaN,
    all-equal).
  - Draft proposals equal: 3,440 identity draft calls are `array_equal` to `mx.argmax`.
- **Paired** (`r2/paired-ab-rung0.json`, e1k TPOT/256, AB BA AB BA AB):

  | pair | gain |
  |---:|---:|
  | 1 | +0.62 % |
  | 2 | +2.06 % |
  | 3 | +2.48 % |
  | 4 | +1.16 % |
  | 5 | **-0.26 %** |

  - The median is +1.16 %, but one pair is negative, so the pre-registered every-pair rule **fails**. The run was
    stopped after the primary metric, since the rule had already failed.
  - Not committed as a default (VERDICT REJECTED in `vendor/model_impl.py`). The screen does not need it.

## Rung c — certified q8 screen (`RUNTIME_V_HEAD_SCREEN`, candidate commit fa92518e)

**What changed.** Only the exact verify (`forward(..., verify="exact")`, L > 1) is affected. Decode (1 row), prefill
and the draft's logits are byte-for-byte the same code path. `res.logits` is still the unchanged full pass: it stays
lazy, and only `mtp_trace` or the fallback evaluates it. The pieces:
1. `prepare_verify_head` runs once, from `attach_draft`:
   - `mx.quantize(W, 64, 8)`: wq 463.2 MB, scales and biases 14.5 MB each;
   - `err` [V, 36] BF16 (14.5 MB): the per-group max |W − deq| plus FP32 margins, rounded **up**;
   - `ttab` / `ptab` (65,536 each);
   - kernels pre-compiled for 2- and 3-row verifies.
   - Extra resident memory: +0.51 GB.
2. `screen_argmax` issues 5 dispatches in one command buffer:
   - **q8 pass**: one simdgroup per TM = 2 vocab rows, all verify rows at once. It emits u = l̃ + B and per-tile max
     (l̃ − B), with B = (1 + 2⁻¹⁴) Σ_g E·‖x_g‖₁ + CA·‖x‖₁, where CA covers both kernels' FP32 accumulation;
   - **L\*** → threshold P[v\*], computed from the BF16 round-down of L\* through the table;
   - **select**: atomic compaction of every row with u > P for any verify row, CAP = 256;
   - **gathered recheck**: `_MULTIROW_GEMV_SOURCE` with the row pointer taken from the candidate list. The template is
     the same, and the values are array_equal to the full kernel's;
   - **final**: first maximum of `ttab + bias` over the candidates.
3. **Certificate** = 1 ≤ count ≤ 256 and every row's L\* finite. If it fails, every target is -1 and `native.py` takes
   the full pass. This is counted in `mtp["screen_fallbacks"]` and adds no host sync on the fast path.

**Dispatch count.** The full pass (gemv + 3 epilogue ops + argmax) is replaced by gemv-free 5 dispatches. The BF16 head
is no longer read on the fast path; only the ≤ 256 gathered rows are.

**Paired** (`r2/paired-ab-rungc.json`, A = both switches off = the base path, B = screen on; AB BA AB BA AB; tokens
identical in all runs; 0 fallbacks):

| experiment | pair 1 | pair 2 | pair 3 | pair 4 | pair 5 | median | rule |
|---|---:|---:|---:|---:|---:|---:|---|
| e1k TPOT/256, gain (A ms → B ms) | +1.59 (9.155→9.009) | +1.85 (9.144→8.975) | +2.52 (9.177→8.945) | +2.27 (9.147→8.940) | +2.40 (9.153→8.934) | **+2.27 %** | every pair > 0: **PASS** |
| e100k TPOT/128, gain | +1.64 | +2.60 | +1.14 | +1.34 | +1.86 | +1.64 % | guard ≤ +1 % worse: PASS |
| e1k TTFT/64, B−A | -5.69 | -0.82 | -0.85 | -0.67 | -0.31 | -0.82 % | within 2 %: PASS |

**ms saved per cycle (e1k):** 0.206 ms of TPOT × 1.832 tokens per cycle ≈ **0.38 ms per cycle** end-to-end. The
isolated head saves 0.58 ms.

## Identity (`runs/native-verify-lmhead-screen-a/r4/`, `tools/identity.py`, HEAD fa92518e)

Setup: judge call shape (`prefill_step=2048`), MTP on, depth 2, exact verify, judge warm-up. HEAD arm = committed
defaults (screen ON, rung 0 OFF); base path = both off. The audit compares every verify row's screen target with
`mx.argmax(softcap(raw) + bias)` of that cycle.

| cell | tokens | HEAD == t59 r0/r1/r2 | base path == t59 | HEAD == base tokens | verify rows: screen == BF16 argmax | fallbacks |
|---|---:|---|---|---|---|---:|
| e1k/o1024 | 1024 | T/T/T | T/T/T | yes | 1,721 / 1,721 | 0 |
| e10k/o1024 | 1024 | T/T/T | T/T/T | yes | 1,740 / 1,740 | 0 |
| e100k/o1024 | 1024 | T/T/T | T/T/T | yes | 1,700 / 1,700 | 0 |
| e1k/o8192 | 8192 | T/T/T | T/T/T | yes | 13,305 / 13,305 | 0 |
| e10k/o8192 | 8192 | T/T/T | T/T/T | yes | 11,951 / 11,951 | 0 |
| e100k/o8192 | 8192 | T/T/T | T/T/T | yes | 12,570 / 12,570 | 0 |

- **Gate suite ×128** (p1024/p4096/p16384): HEAD MTP on, HEAD MTP off, base on and base off are all equal, and
  MTP-on == MTP-off. Audit 0 fallbacks, all equal (`identity-a2.json`).
- **Run files.** Part a2 = o1024 cells + gate on the committed defaults. Parts b and c = o8192 cells.
- **Superseded part a.** An earlier part a (`identity-a-bothon.json`) ran its HEAD arm with rung 0 also ON. It was
  ALL IDENTICAL too, and its 3,440 draft argmaxes were all equal. It is superseded by a2.
- **Near-tie set** (`r0/price-pass1.json`): 3,418 rows constructed by moving x along W_a − W_b of the top-2 rows. All
  3,418 screen targets equal the BF16 argmax, with 0 fallbacks.
- **Judge texts.** Trial 61 == trial 59 on 18/18 texts (`r4/judge/ttft-repeats-and-text-identity.txt`).

## Judge trials (both on `fa92518e28b677f422f8a633ee0b0e730d8fd5af`)

Fast trial 60 (SCREENED, 58.66 s):

| cell | TTFT s (R) | TPOT ms (R) |
|---|---|---|
| e1k/o1024 | 0.2474 (0.2521) | 9.121 (9.292), -1.84 % |
| e10k/o1024 | 1.9814 (1.9627) | 9.550 (9.605), -0.58 % |
| e100k/o1024 | 24.862 (24.667) | 12.185 (12.214), -0.24 % |

Full trial 61 (**ADMITTED 318.12 s**; semantic PASS, 0 garbled; trial-internal gate/control ABORTED, recorded only, as in
R):

| cell | TTFT s: R → 61 | TPOT ms: R → 61 | ΔTPOT |
|---|---|---|---:|
| e1k/o1024 | 0.25213 → 0.25738 | 9.2918 → 9.1984 | -1.01 % |
| e1k/o8192 | 0.27133 → 0.27794 | 9.0013 → 8.8520 | -1.66 % |
| e10k/o1024 | 1.96267 → 1.97268 | 9.6049 → 9.5104 | -0.98 % |
| e10k/o8192 | 1.97829 → 1.99836 | 8.3791 → 8.2649 | -1.36 % |
| e100k/o1024 | 24.66701 → 24.71788 | 12.2141 → 12.1867 | -0.22 % |
| e100k/o8192 | 24.65042 → 24.78121 | 11.2899 → 11.2722 | -0.16 % |

TTFT repeats: t59 → t61 (s).

| cell | t59 | t61 |
|---|---|---|
| e1k/o1024 | .2384 .2521 .2527 | .2492 .2634 .2574 |
| e1k/o8192 | .2706 .2742 .2713 | .2779 .2766 .2784 |
| e10k/o1024 | 1.9627 1.9622 1.9664 | 1.9639 1.9727 1.9751 |
| e10k/o8192 | 1.9754 1.9783 1.9799 | 1.9827 2.0003 1.9984 |
| e100k/o1024 | 24.667 24.647 24.676 | 24.833 24.707 24.718 |
| e100k/o8192 | 24.689 24.650 24.628 | 25.028 24.755 24.781 |

## Integration-rule check (`r4/judge/integration-check.json`)

- **TTFT sums vs R:**

  | prompt | candidate s | R s | ratio | result |
  |---|---:|---:|---:|---|
  | e1k | 0.53532 | 0.52346 | **1.0227** | **FAIL** (limit 1.02) |
  | e10k | 3.97105 | 3.94096 | 1.0076 | ok |
  | e100k | 49.49909 | 49.31743 | 1.0037 | ok |

- **TPOT:** all six cells ≤ R.
- **Rule: does not hold → STOP.**
- **Suite:** 318.12 s, below R (320.42 s) but above the WIN bar (304.40 s).

**Post-trial diagnostic** (evidence only; nothing committed; `r4/ttft-residency.json`, `tools/ttft_residency.py`):
- Setup: one process under the lock, judge call shape. Arm A = screen off with the q8 arrays **freed** (active memory
  19.04 GB); arm B = rebuilt and on (19.51 GB). Pairs AB BA AB BA AB.
- e1k/o1024: TTFT B−A median **-0.64 %** (B slower in 2/5 pairs); TPOT **-2.70 %** (B faster in 5/5).
- e10k/o64: TTFT -0.25 % (B slower in 1/5).
- So residency of the 0.51 GB copy does not raise TTFT in-process, and the trial-61 TTFT shift is not reproduced. It
  is consistent with judge-process or host-state effects, but this is unproven.

## Gate

| entry | result | file |
|---|---|---|
| `PYTHONSAFEPATH=1 <control .venv>/python <control>/enginetailor/models/inkling2/gate_native_judge.py --runtime-worktree .` | **GATE PASS**: native judge trial 61 ADMITTED fa92518e at full tier, suite 318.12 s (-54.80 % vs oMLX MTP-off), semantic PASS, 0 garbled (1 admitted full trial, none contrary); rc 0 | `r4/judge/gate.txt` |
| same with `--negative-control` | CONTROL PASS: every perturbed copy convicted | `r4/judge/gate-negative-control.txt` |
| worktree copy `python -m enginetailor.models.inkling2.gate_native_judge` | GATE PASS (same line), rc 0 | `r4/judge/gate-worktree-copy.txt` |

## Smoke

- **Lane smoke**: SMOKE PASS after every edit (`logs/lane-smoke-{1,2,3}.log`).
- **Global smoke** fails at import because torch is missing, identical at base (ambiguity 5).

## Variants and VERDICTs

| variant | where | verdict |
|---|---|---|
| rung c `RUNTIME_V_HEAD_SCREEN` (q8 screen) | `vendor/model_impl.py` comment, `vendor/kernels.py` | candidate (commit default ON); task verdict STOP by the integration rule |
| rung 0 `RUNTIME_V_ARGMAX_PAR` | `vendor/model_impl.py` comment | REJECTED (every-pair rule); default OFF |
| rungs (a)/(b): q4 g64, ± m exact channels | `vendor/model_impl.py` comment, `r0/census.json` | REJECTED at R0 (offline); no code kept |
| screen tiles TM/BM 4/8, 4/4, 2/16, 8/4, 8/8, 4/16 | `r0/price-pass1.json`, `r0/price2b.json` | screened standalone; TM 2 / BM 8 chosen |

## Self-check (TASK §5)

0. **Done criterion.** Full trial 61 returned. RESULT front matter is valid. The final line is TASK-DONE.
   `worker_handoff` was run after this file was written.
1. **array_equal.**
   - Selected token: 1,709 R0 rows, 43,581 identity rows and 3,418 near-tie rows.
   - Gathered recheck == full-kernel rows: 570/570 cycles.
   - `ttab + bias` == production epilogue: 570/570 cycles.
   - Draft argmax (rung 0): 3,440/3,440.
   - KV/conv state is unchanged by construction: the forward pass up to `h` is untouched and the targets are
     identical, so rollback and draft inputs are identical. Token identity confirms this.
   - Dispatches per verify: the full-pass epilogue + argmax (≥ 4 after the gemv) is replaced by 5 screen dispatches,
     and the BF16 gemv is no longer evaluated on the fast path.
2. **Token identity.** All six full-length cells and the gate prompts; MTP-on == MTP-off; trial 61 texts == trial 59
   texts (18/18).
3. **Prefill unchanged.** `git diff 3b7c0bc2 fa92518e` touches only the following. Prefill takes `verify=False` → the
   unchanged `else` branch.
   - `Model.forward`'s `verify == "exact" and L > 1` branch;
   - `logits_from_hidden`'s optional `raw` argument;
   - new functions;
   - the MTP loop's target / fallback;
   - `attach_draft`;
   - the draft's argmax, behind the OFF switch.
4. **Integration rule.** Checked per prompt length and per cell against trial 59; `regressions` names the e1k failure.
5. **Protected files and exact HEAD.**
   - `git diff --name-only 3b7c0bc2 HEAD` = `native.py`, `vendor/kernels.py`, `vendor/model_impl.py`,
     `vendor/mtp_draft.py`. All are in `source_change_paths`.
   - No gate, oracle, judge, baseline, prompt or loader edits.
   - The judge measured the exact HEAD fa92518e. Nothing was committed after the full trial.
6. **Front matter** parses (`worker_handoff`).

## Reopen (what evidence would change the verdict)

- **TTFT is the only blocker.**
  - A same-host re-run of the full judge on fa92518e would answer whether the +0.3..+2.5 % TTFT shift in all 18
    repeats is caused by the change. The pre-registered rule forbids me from redrawing it.
  - Alternatively, an A/A of the base 3b7c0bc2 the same day that reproduces e1k TTFT ≥ 1.02 × trial 59 would show the
    shift is host drift.
  - If the shift is attributable, candidates to test are the load-time `prepare_verify_head` temporaries (the MLX
    buffer cache after load) and the +0.51 GB residency inside the judge's process. My in-process A/B ruled out the
    residency in a warm single process only.
- **Rung 0** reopens only with a paired run in which every pair is positive. Its isolated saving (≈ 67 µs per verify +
  2 × 37 µs per draft) is inside per-pair noise.

## Skills, recipes and knowledge pages used

**Skills read this turn:**
- `skills/enginetailor-acceptance/SKILL.md`: change class "algebraically identical" (the selected token is bit-exact;
  the q8 data never reaches a compared value). The gate is the sole authority.
- `skills/enginetailor-measurement-design/SKILL.md` §1–3 with `references/metal.md`:
  - one `mx.eval` per production unit, with warm compile before timing;
  - real inputs captured at the call site (the census hook);
  - dependent chains for latency pricing (`r0_price2.py`, after the independent-chain pass overlapped cycles).
- `skills/metal-profile-report/SKILL.md` "Choose the evidence": the manager's named capture is the headroom evidence;
  the unprofiled full-process benchmark (judge) decides.
- `skills/enginetailor-profiling/SKILL.md` §5: the RESULT evidence fields above.

**Recipes.** TASK `recipe_ids` is none. New local note (hypothesis + local evidence):
`runs/native-verify-lmhead-screen-a/r2/recipes/certified-lmhead-screen.md`.

**Metal KernelWiki** (`r0/kernelwiki.txt`): `msl-quantized-gemv`, `msl-gemv`, `quantized-matmul-validation`,
`gemm-moe`, `fusion`, `runtime-measurement`, `mlx-execution`.

**Missing capability:** none.

## Timeline (UTC, 2026-11-26; dispatch 02:24:43, deadline 06:54:42)

| time | step |
|---|---|
| 02:24-02:28 | read contract, TASK, prior evidence |
| 02:29-02:32 | R0 census: monotonicity, 570 verify cycles kept, ladder (a)/(b)/(c) |
| 02:33-02:47 | kernels written; price pass 1 / 2 / 2b; NaN rule probed and matched; R0 PASS at dispatch + 23 min |
| 02:48-02:51 | rung 0 paired: e1k pair 5 negative → rejected (run stopped) |
| 02:52-02:58 | rung c paired PASS; committed fa92518e at 02:58:24 (dispatch + 34 min) |
| 02:58-03:15 | identity (a, b, c, a2): ALL IDENTICAL, 0 fallbacks |
| 03:18-03:20 | fast-1 → trial 60 SCREENED |
| 03:21-03:41 | full-1 → trial 61 ADMITTED 318.12 s (started dispatch + 56 min) |
| 03:45-03:49 | integration check (e1k TTFT sum 1.0227 → STOP); gate PASS, control PASS; TTFT residency diagnostic |

TASK-DONE native-verify-lmhead-screen-a
