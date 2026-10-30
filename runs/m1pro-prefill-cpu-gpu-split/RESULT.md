---
slug: m1pro-prefill-cpu-gpu-split
verdict: STOP
gate: n/a
gate_status: NOT_RUN
default_on: false
win_bar_met: false
strategic_merge: false
regressions: no source regression shipped (the lane defaults OFF and is the dispatch-base BF16 GEMM); the opted-in lane is 1.237x slower on 4K TTFT and 1.139x on 16K TTFT
metric_name: suite_ttft_ms
metric_before: 1568.8
metric_after: 1780.9
metric_direction: lower
metric_scope: descriptive in-process screen (2 timed reps per arm, fresh process per arm, both Metal locks, arms alternated); NOT a registered bench_context block, twin calibration or rank-statistics estimate
metric_level: L2
cell: m1pro-decode-bw
gate_module: enginetailor.models.mlx.gate_questions_precision
precision: mixed
recipe_outcomes: batch-token-independent-projections-around-causal-state=DID_NOT_HOLD;prestage-across-the-guard-drain=HELD
direction_id: m1pro-prefill-cpu-gpu-split
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: The registered S1 falsifier fired. At 4K the fixed M4 25% CPU/GPU projection-column split is 1.392x slower (2082 -> 2898 ms TTFT), the calibrated per-role table is 1.237x slower, and a 3.125% split that cannot move GPU work is still 1.141x slower, so the loss is the fixed per-call cross-device join (~2.1 ms) against a best-case per-call saving of ~0.8 ms; no f(L) step function can make it win, and 16K is 1.139x slower while 1K is inert by construction.
direction_evidence: RESULT.md,runs/m1pro-prefill-cpu-gpu-split/s1-split-screen.json,runs/m1pro-prefill-cpu-gpu-split/scripts/s1_e2e.py,runs/m1pro-prefill-cpu-gpu-split/scripts/s1_probe2.py
direction_reopen_trigger: A mechanism that removes the per-call cross-device join (no forced mid-graph materialization, no cross-device concatenate) while keeping the CPU arm's work independent of an already-enqueued GPU window; or a host whose CPU:GPU BF16 GEMM ratio is at least 1:2 (this pair measures ~1:4 to 1:5.5) where the balanced share leaves the saving above the join cost. Re-measure with the same alternating in-process screen at 4K before building any adaptivity.
summary: One length-adaptive CPU/GPU prefill projection-column split candidate falsified its pre-priced S1 at 4K on this host; the lane is committed opt-in-only with its kill switch, install proof and unit tests, and no registered benchmark, precision gate or semantic review was run because no performance admission existed to judge.
---

# m1pro-prefill-cpu-gpu-split — length-adaptive CPU/GPU prefill projection split

**Outcome: STOP at the pre-registered S1 falsifier.** TASK.md's S1 gate is
explicit: reproduce the M4 fixed 25% projection-column split at 4K and, "if the
fixed split shows no win at 4K either, that is the falsification, STOP with the
measured table". It shows a 1.392x **loss**. The calibrated and near-zero
fractions also lose, so this is a mechanism-level stop, not a calibration
miss. Stages S4-S7 were therefore not run: with no performance admission there
is nothing for the precision gate, the negative controls or the semantic review
to qualify, and none of them is reported as passed.

All work ran on
`task/m1pro-prefill-cpu-gpu-split` from dispatch base
`20936368eaa48c6fba017ed83c490ad9523e95e9`, committing to
`c28f01e5`. Declared precision for the lane is **mixed** (BF16 storage; CPU/GPU
split accumulation on the prefill path only).

## 1. What the lane does

At `M > 1` every Qwen3 projection is the BF16 GEMM `x @ weight.T`; the int8
lane's `M <= 1` quantized GEMV is the decode path and is untouched. The
candidate hands a fixed slice of that GEMM's **output columns** to the CPU,
enqueues the GPU slice first (`mx.async_eval`) and computes the CPU slice under
`mx.stream(mx.cpu)` while the GPU runs, then joins the halves with one
`mx.concatenate`. Columns, not rows, because each output column is an
independent reduction over the input dim: no cross-device reduction is needed,
and the KV cache, the causal state and the token order are all unchanged.

`f` is a step function of the row count actually dispatched. That is exactly
equivalent to a per-tier step here because the prefill schedule is chunked:
`_prefill_logits` feeds 1023 rows at the 1K tier, 4095/4096 rows at 4K and
16K, so `CPU_SPLIT_MIN_TOKENS = 2048` turns the 1K tier off and gives both long
tiers one calibrated step. `ENGINETAILOR_FUSION_CPU_SPLIT=1` opts in;
`ENGINETAILOR_FUSION_CPU_SPLIT_FRACTION=<f>` overrides every split role with one
fraction for a sweep (it implies opt-in, so a sweep cannot silently measure the
unsplit path).

**The lane ships OFF.** The measured verdict is negative, so the shipped
default must not cost anything: unset and `=0` both leave the dispatch-base
`x @ weight.T` bit-exactly (only a dead `getattr` is added), and the whole
public engine identity, parameter tree and provenance are unchanged.

## 2. S1 — the falsifier: fixed and calibrated splits at 4K

Protocol: fresh process per arm (the same arm shape the registered bench uses),
both Metal locks held, one untimed warm-up visit, the production generator
`candidate_fusion.generate_tokens`, 128 greedy tokens, 2 timed reps per process,
arms alternated round by round. `off` is the unchanged dispatch-base path.

| 4K arm | TTFT samples (ms) | mean | vs off |
|---|---|---:|---:|
| off (unsplit) | 2090.1, 2074.3, 2077.9, 2087.4, 2093.1, 2086.1, 2086.4, 2083.4, 2082.9, 2076.2, 2075.6, 2076.4, 2082.5, 2081.8, 2079.7, 2076.8, 2076.1, 2079.9, 2080.7, 2081.9 | 2082.0 | 1.000x |
| fixed 25% (M4 reproduction) | 2917.0, 2928.2, 2821.9, 2829.0, 2939.5, 2953.7 | 2898.2 | **1.392x** |
| calibrated per-role table | 2588.7, 2591.4, 2558.3, 2563.6 | 2575.5 | **1.237x** |
| uniform 3.125% control | 2392.1, 2385.3, 2362.0, 2365.5 | 2376.2 | **1.141x** |
| per-role table, q at 18.75% | 2596.5, 2595.9, 2617.8, 2610.4, 2582.1, 2580.9 | 2597.3 | 1.248x |

Two runs labelled `adaptive` (2078.4, 2077.0, 2067.5, 2071.5 ms) are
**excluded**: the lane's default flipped to OFF between runs and the screen
script had not yet been updated to opt in, so both arms ran the unsplit path.
That is why the sweep override now implies opt-in. Excluding them is the
conservative choice -- including them would only have made the split look
better.

The 3.125% control is the decisive row: a fraction that small cannot move GPU
work, so its +14% cannot be a GEMM-load effect. It is the fixed cost of leaving
the lazy graph. Over 140 split calls per 4K request (28 layers x 5 roles) the
excess is 2.1 ms per call, while the best per-call saving the CPU can offer at
its ideal fraction is 0.72 ms (gate_proj 8.436 -> 7.722 ms in isolation).
Saving < fixed cost at every role and every fraction, so **no f(L) can win on
this host**.

## 3. S2 — per-role calibration, mechanism and measured overlap

Shape probe (synthetic BF16 weights at the real shapes, M=4096, best of 5 after
2 warmups): the GPU BF16 GEMM runs at ~3.06 TFLOPS, the CPU at ~0.82 TFLOPS
marginal (1:4 for the K=1024 shapes, 1:5.5 for K=2048/K=3072). The balanced CPU
share is therefore ~20% of columns.

| role (out x in) | GPU full ms | best f | split ms | ratio |
|---|---:|---:|---:|---:|
| gate_proj / up_proj (3072x1024) | 8.436 | 0.1875 | 7.722 | 0.951 |
| q_proj (2048x1024) | 5.187 | 0.125 | 4.850 | 0.948 |
| k_proj / v_proj (1024x1024) | 2.762 | 0.0625 | 2.760 | 0.985 |
| o_proj (1024x2048) | 5.263 | never | — | 1.378 at 0.0625 |
| down_proj (1024x3072) | 8.574 | never | — | 1.436 at 0.0625 |

`o_proj`/`down_proj` are not in the table at all: their larger input dim leaves
the CPU arm slower at every fraction tested.

**The overlap itself works in isolation.** For gate_proj at f=0.1875 inside one
call with a pre-materialized input: CPU slice 7.024 ms, GPU slice 6.309 ms,
overlapped 7.722 ms -- 89% of the smaller arm's work is hidden behind the other,
and the concatenate costs 0.36 ms. In the real forward that same call costs
+2.1 ms instead of saving 0.7 ms, because the split forces a mid-graph
materialization (`mx.async_eval` on the GPU slice evaluates the whole producer
chain for `x`) and the join then re-enters the GPU graph. The 4K layer no longer
pipelines across its 7 projections, and that lost pipelining is the difference.

Per-tier overlap accounting for the opted-in lane (measured): CPU share of
prefill FLOPs 5.6-8.3% of projections depending on role mix (2.9% of the 129
GFLOP per-layer projection total with the calibrated table); realized overlap of
the smaller arm 89% per isolated call, **negative end to end** -- the join cost
(140 x 2.1 ms = 294 ms at 4K) exceeds the whole projection saving available
(~100 ms at best). No CPU-side throughput claim is made beyond that.

## 4. Other tiers (descriptive)

| tier | off TTFT ms | opted-in TTFT ms | ratio |
|---|---:|---:|---:|
| 1024 | 402.6, 407.2 | 400.6, 401.9 | 0.991 (inert: 1023-row chunk < 2048, identical BF16 expression; the spread bounds screen noise) |
| 16384 | 18149.7, 18146.9 | 20721.8, 20633.1 | **1.139** |

Weighted suite projection with the registered `--primary ttft` weights
(16/4/1) over these descriptive medians: 1568.8 ms -> 1780.9 ms, **+13.5%
worse**. Note for the campaign: because the weights multiply *times*, the
absolute contributions are 20% / 25% / 55% for 1K / 4K / 16K -- the longest
tier still carries most of the weighted sum, so a 16K regression is expensive
even at weight 1.

## 5. S3 — tests

`python -m pytest tests/test_mlx_candidate_fusion.py -q` -> **76 passed**
(72 pre-existing + 4 new, plus assertions added to one new test). The new
coverage: the lane ships OFF and no env is the dispatch-base BF16 GEMM
(bit-identical at 2048 rows, no `_split_attr`, no provenance key); the opt-in
install splits only the measured roles, keeps the full output shape and stays
within BF16 rounding of the GPU GEMM, and leaves rows below the gate
bit-identical; the install-time proof rejects a degenerate slice; cleanup drops
the fraction attribute. `python -m enginetailor.smoke` -> **SMOKE PASS** after
every edit.

Kill-switch check: with the lane off, the 4K token digest is
`b1b29b1b7056e0cb` in all 22 timed reps and the executed expression is the
dispatch base's `x @ weight.T`, so the rollback is exact by construction.

## 6. Not run, and why

- **S5 registered bench** (`bench_context run --twin --blocks 10 --max-blocks 14
  --primary ttft`): not started. TASK.md forbids starting one without an S1 win,
  and its 55-minute slot would have bought a verdict on a candidate already
  measured 24% slower at 4K and 14% slower at 16K.
- **S6 precision gate + both negative controls**: not run. `precision: mixed`
  remains the lane's declared precision; no numerical pass is claimed. The
  observed evidence is only descriptive: the first 8 output tokens are identical
  to the unsplit arm at 4K (`[16, 13, 576, 2197, 49629, 264, 6094, 44378]`)
  while the 128-token digest differs (`49f198c5e9c7fc7d` vs `b1b29b1b7056e0cb`),
  which is the expected signature of BF16 accumulation-order drift on the CPU
  columns -- and is also independent evidence that the CPU arm really ran.
- **S7 semantic review**: not run, for the same reason.

## 7. Recipe outcomes

- `batch-token-independent-projections-around-causal-state` — **DID_NOT_HOLD**.
  The recipe's own failure mode fired: "layout preparation or materialization can
  exceed the small-M saving". Projection-column partitioning around an
  independent reduction is sound arithmetic, but on this CPU/GPU pair the
  materialization the split inserts (+2.1 ms/call) is 3x the entire saving the
  partition can deliver (0.72 ms/call), so the mechanism is bounded by the
  join, not by the GEMM balance. The existing transfer note already records a
  FAILED_TO_HOLD on an M4 for wide target projections; this adds a second host
  and an explicit per-call cost accounting.
- `prestage-across-the-guard-drain` — **HELD**, as a predictor. The recipe's
  rule is that work issued *after* a device drain is exposed one-for-one while
  work issued *before* it is free. The split's CPU GEMM is issued after a forced
  mid-graph drain and was exposed exactly as predicted: +296 ms over 140 calls at
  a 3.125% share, i.e. the CPU-side cost plus the join, no overlap credit. Anyone
  applying this recipe should treat a lazy-graph `async_eval` as a drain.

## 8. Decision

**STOP.** The lane is committed as an opt-in mechanism only, with its kill
switch, install-time proof, calibration constants and tests, so a future host or
a future join-free mechanism can be measured without re-deriving it. Reopening
requires the evidence named in `direction_reopen_trigger` above; no redraw of
this candidate on this host is worth GPU time.

`recipe_outcomes` were recorded above; `runs/m1pro-prefill-cpu-gpu-split/` holds
the screen JSON and the two probe scripts as untracked run artifacts.

TASK-DONE m1pro-prefill-cpu-gpu-split
