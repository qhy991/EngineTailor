---
slug: minicpm5-wf-probe-6
verdict: STOP
gate: NOT_RUN
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: ane_ms_per_predict
metric_before: 12.438
metric_after: 11.607
metric_direction: lower
metric_level: L1
cell: 1
gate_module: enginetailor.models.minicpm.gate
precision: int8-ane-mlp
fp8_baseline_attr:
recipe_outcomes: ane-program-rotation-costs-wavefront-throughput=HELD;overlapped-lane-speedup-is-bounded-by-the-slower-lane=CONFIRMED
direction_id: minicpm5-wf-prefill-transfer
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_CEILING_TOO_SMALL
direction_reason: Asked whether probe-5's +6.82% program-rotation cost can be recovered. Two findings, one solid and one negative. Solid, and it closes the question regardless of mechanism: the whole rotation cost is worth about 1.2 percentage points end to end, not 6.8. Four arms all holding 42 programs resident and varying only which ones the predicts touch move the ANE lane 7.16% (12.438 -> 11.607 ms per predict) while end-to-end prefill moves 1.15 points (-29.34% -> -30.49% vs production), because attention wait rises from 5.77 to 17.99 ms in the same comparison. The ANE lane overlaps GPU attention, so time saved there lands in a lane that was already idle. This confirms the overlap ceiling flagged but unmeasured since probe-2. Negative: the mechanism is NOT identified. The pre-registered split read switching +2.41% and locality +4.75% on the English cell, but per-round ANE totals span 28% within a single arm against a 7% effect, and the Chinese cell failed its own pre-registered noise bound at 3.22% with the switching term reading -2.68%. The noise bound was the wrong statistic - a difference of two medians over 10 rounds carries sampling error comparable to the effect. Resolving locality versus switching needs 40+ rounds, which is not worth spending for a 1.2-point ceiling. Also reconfirmed: the wavefront KV divergence is deterministic, reproducing bit-identically to probe-5 on both cells (logits max abs 24.10400390625 and 56.03125), which further strengthens probe-5 section 4 against probe-2's stand-in-weight attribution.
direction_evidence: RESULT.md,READING-RULES.md,runs/minicpm5-wf-probe-6/evidence-rotation.json,runs/minicpm5-wf-probe-5/RESULT.md
direction_reopen_trigger: SUPERSEDED 2026-11-03 by runs/minicpm5-wf-probe-7/. This trigger named an owner gate decision as the only thing that could make this direction produce a merge. The owner made it (option D, two layers with independent vetoes, implemented), and the amended gate's stability layer admits int8_all at exactly its Chinese floor of 166/171 -- so the gate was never the blocker. probe-7 measured the real int8 ANE path's free-running output as non-language on both long cells (required facts preserved 0 of 2) while gpu_k2 stays token-identical to baseline on all 16 cases. Reopening requires a program whose free-running output is readable, with semantics re-measured before any timing. The rotation-cost finding below is unaffected: it is bounded at about 1.2 points end to end and is not worth a dedicated task; if it is ever revisited it needs 40+ rounds per arm, not 10.
summary: Bounded probe-5's +6.82% rotation cost rather than recovering it. Holding all 42 programs resident in every arm and varying only which the predicts touch moves the ANE lane 7.16% but end-to-end prefill only 1.15 points, because attention wait rises 5.77 -> 17.99 ms to absorb it. The locality-versus-switching split failed: per-arm round spread is 28% against a 7% effect, and the Chinese cell failed its pre-registered noise bound with the switching term inverted.
---

# MiniCPM5-2B/M4 — can the +6.82% rotation cost be recovered?

Archive-only. No runtime source changed. Reading rules were written and
committed **before** the numbers existed; see `READING-RULES.md`, which also
records the two pre-run observations and holds the verdict table this receipt
is scored against.

## The question, and why it needed an experiment rather than a fix

probe-5 measured the ANE lane at 11.12 ms per predict with one program reused
83 times and 11.88 ms with 42 distinct programs rotating. I attributed the
+6.82% to decompression, because only the 42-program run drove
`stored_in_compressor` (+2.130 GiB against the control's zero).

That attribution had a rival I had not ruled out: the ANE loading a different
37 MB of weights on each predict, a switching cost indifferent to memory
pressure. The two have opposite fixes — reduce pages touched versus reduce
programs rotated — so acting on a guess would have sent the next task the
wrong way.

## Design

All 42 int8 programs load in **every** arm. Compression, wired pages and
footprint are identical across arms by construction, so the only variable is
which programs the predicts touch.

| arm | program per layer | bytes touched | switch per predict |
|---|---|---|---|
| `wf_rot42` | layer L uses program L | 42 × 37 MB | yes |
| `wf_rot2` | layer L uses program 20 or 21 | 2 × 37 MB | yes |
| `wf_rot1_L20` | every layer uses program 20 | 1 × 37 MB | no |
| `wf_rot1_L05` | every layer uses program 5 | 1 × 37 MB | no |

`full` runs in every round as a drift sentinel, because probe-5 lost a whole
cell to a 4% co-drift of both its GPU arms and had no sentinel inside the
interleave to see it. `wf_rot1_L05` exists as a noise bound: probe-3 measured
per-layer predict at 9.54–14.23 ms with no layer-index trend, a spread wider
than the effect, so one single-program arm could look good for reasons
unrelated to rotation.

10 rounds per arm per cell, arm order rotated each round. Three arms run the
wrong weights for most layers on purpose and are timing arms only; `wf_rot42`
is the sole arm whose KV and logits mean anything.

## Result 1 — the rotation cost is worth about 1.2 points end to end

`retrieve-en-exception`, T=2029, medians of 10 rounds:

| arm | ANE ms/predict | d vs `rot1_L20` | wavefront vs full | attention wait |
|---|---|---|---|---|
| `wf_rot42` | 12.438 | +7.16% | −29.34% | 5.77 ms |
| `wf_rot2` | 11.886 | +2.41% | −30.04% | 15.63 ms |
| `wf_rot1_L20` | 11.607 | 0.00% | −30.49% | 17.99 ms |
| `wf_rot1_L05` | 11.517 | −0.78% | −31.02% | 16.01 ms |

**A 7.16% improvement in the ANE lane buys 1.15 points end to end**, and the
Chinese cell agrees on this part (5.57% lane, 0.00 points: `rot42` and
`rot1_L20` both read −32.06%). The reason is in the last column: attention
wait rises from 5.77 to 17.99 ms across the same comparison. The ANE lane runs
concurrently with GPU attention, so time saved in it lands in a lane that was
already idle.

This is the first measurement of the overlap ceiling that has been flagged but
unmeasured since probe-2 established the overlap itself. **Once the ANE lane
drops below GPU attention, further ANE speedup buys almost nothing.** It
applies to every future lever on this schedule, not only to rotation: int8,
palettization, a faster MLP program, all of them cash out against the same
ceiling.

So the answer to "can the 6.82% be recovered" is that **recovering all of it
is worth about 1.2 points**, and the question of how to recover it is not
worth the next task.

## Result 2 — the mechanism is not identified, and my noise bound was wrong

The pre-registered split on the English cell reads switching **+2.41%** and
locality **+4.75%**. I am not reporting that as the answer, for two reasons.

**Per-arm round spread is 4× the effect.** Raw ANE totals per round:

```
rot42       1014 1034 1031 1001 1076  896  935 1148 1072 1041    span 28%
rot1_L20    1029  946  879  929 1021  944  822  981 1051 1012    span 28%
```

The medians are stable and all three validity conditions passed (full drift
−0.17%, spread 1.51%, compressor +0.058 GiB, swapouts flat). But a 28%
within-arm span against a 7% effect means 10 rounds cannot separate a 2.41%
term from a 4.75% one, whatever the medians happen to land on.

**The Chinese cell failed its own pre-registered noise bound.**

| | English | Chinese |
|---|---|---|
| `d(rot1_L05)`, the noise bound | −0.78% ✓ | **+3.22% ✗** |
| `d(rot2)`, the switching term | +2.41% | **−2.68%**, inverted |
| `d(rot42)`, the total | +7.16% | +5.57% |

Two arms that differ only in which single program they reuse came out 3.22%
apart, and the switching term read *faster than baseline*. Per
`READING-RULES.md`, `|d(rot1_L05)| > 2%` means no attribution is reported, so
the Chinese cell contributes nothing to the split.

**The bound itself was the wrong statistic.** I used the difference of two
arms' medians as a noise estimate, but that difference carries its own
sampling error over 10 rounds, comparable in size to the effect. The English
cell's 0.78% was two medians landing close, not evidence that the apparatus
resolves 2%. A correct design would bound noise from the within-arm
distribution, which these receipts show to be 28%, and would need 40+ rounds.

Given Result 1, that is not worth running.

## Result 3 — the wavefront KV divergence is deterministic

| cell | logits max abs, probe-5 | logits max abs, here |
|---|---|---|
| `retrieve-en-exception` | 24.10400390625 | **24.10400390625** |
| `retrieve-zh-exception` | 56.03125 | **56.03125** |

Bit-identical across two independent runs, same 41 of 42 KV layers, same first
differing layer (1). A divergence that reproduces to the bit is not noise.
This further undercuts probe-2's attribution of that divergence to stand-in
weights — already refuted in probe-5 §4 by running correct per-layer weights,
and now shown to be deterministic as well.

## What this probe changes

- **The rotation cost is bounded, not explained.** About 1.2 points end to
  end. probe-5's +6.82% figure for the lane stands, reproduced here at +7.16%
  and +5.57%, three independent measurements in the same direction.
- **The overlap ceiling is measured.** This is the durable finding. Any lever
  that speeds the ANE lane on this schedule cashes out against GPU attention,
  and the lane is already below it.
- **`READING-RULES.md`'s rule 4 fired and I am declining it anyway**, because
  the validity conditions I wrote did not include a within-arm spread check and
  should have. The rules are kept unedited, including the bound that was wrong.

## Not claimed

- **That rotation cost is locality, or that it is switching.** Measured and
  unresolved. The English split is reported as a number the apparatus cannot
  support.
- **That −29.34% supersedes probe-5's −32.53%.** This run entered under
  heavier host pressure (`stored_compressed` 6.152 GiB at stage B against
  probe-5's 3.516) and the same `rot42` configuration read 4.7% slower.
  Cross-run comparison is invalid; only within-cell arm comparisons are used.
- **Anything about the registered gate.** `int8_all` still fails it 427/433
  and that decision is the owner's.
- **That the attention-wait rise is purely absorption.** It is consistent with
  the overlap ceiling, and the arms differ in ANE time by construction, so the
  rise is expected. Attributing it precisely would need the GPU lane timed
  independently, which this run does not do.
