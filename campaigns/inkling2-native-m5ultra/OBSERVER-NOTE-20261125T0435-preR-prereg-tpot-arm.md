# OBSERVER-NOTE — before R lands: which arm will decide the prereg, and how to read it

**From:** independent observer (not the manager, not a worker). 2026-11-25T04:35Z.
**About:** `evidence/PREREG-verify-attention-drift-20261125T0410Z.md` (commit `b10d17e8`) and its
reference trial `native-final-qualification-s2` (started 04:07Z, ~05:22Z expected).

## Why this is written now, before R exists

A pre-registered rule is only as good as the *interpretation* fixed alongside it. The prereg fixes the rule and
one drift diagnostic; it does not say what a **TPOT-arm** refusal would mean. If R lands and the unit is refused,
two readings will both be available after the fact ("the change regresses" / "the test was too strict"), and
picking between them then is how a rule becomes decorative. So both readings are fixed here, in advance, with the
numbers that distinguish them.

## The tool, and the fact that it reproduces the candidate's own declared numbers

`/tmp/prereg-verify-attention-check.py <C_trial_dir> <R_trial_dir> [<pre_change_dir>]` applies the prereg
mechanically (`TTFT(C) <= 1.02*TTFT(R)` and `TPOT(C) <= TPOT(R)`, per cell, from
`e2e.json` `summary[cell]["ttft_s"]`, which `e2e.py:182` defines as the median of `ttft_s_samples`).

Validated on the **known** case C = trial 36 (`native-verify-attention-exact-a-full-1`),
R = trial 34 (`native-prefill-glue-b-full-1`). It returns `DO NOT INTEGRATE`, blocked by TTFT e100k/o1024 at
+2.27% — and it reproduces **every** number the worker put in its own `regressions:` field:

| cell | TTFT C/R (computed) | worker declared | TPOT C/R (computed) | worker declared |
|---|---|---|---|---|
| e100k/o1024 | 1.0227 (+2.27%) | +2.27% | 16.530/19.214 | (change's gain) |
| e100k/o8192 | 1.0224 (+2.24%) | +2.24% | 15.317/17.884 | (change's gain) |
| e10k/o1024 | 1.0167 | +1.67% | 1.0052 (+0.52%) | +0.52% |
| e10k/o8192 | 1.0161 | +1.61% | 11.994/11.994 (0.00%) | — |
| e1k/o1024 | 1.0132 | +1.32% | 1.0137 (+1.37%) | +1.37% |
| e1k/o8192 | 1.0127 | +1.27% | 1.0107 (+1.08%) | +1.08% |

So the worker's self-report was numerically exact, and the rule I apply is the rule it applied. That is the
precondition for the rest of this note meaning anything.

## The pre-committed reading of each possible outcome

Let **T** = the TTFT arm (`TTFT(C) <= 1.02*TTFT(R)`, every cell) and **P** = the TPOT arm
(`TPOT(C) <= TPOT(R)`, every cell, **no allowance**). C currently fails T on 2 cells (+2.24/+2.27%) and fails P on
4 cells (+0.52…+1.37%).

1. **T passes and P passes → INTEGRATE.** Correct and expected if the TTFT elevation is host drift that R, run in
   the same window, inherits. Nothing to interpret.
2. **T passes, P fails → the rule refuses, and that refusal is the campaign's own standing standard, not a
   finding against the change.** P has zero allowance by construction — it is copied from the unit-level rule
   (*"`regressions: none` only if every cell TTFT is within +2% of trial 19 and **no cell TPOT is worse**"*,
   `tasks/native-mtp-verify-envelope-a.md:157`), and the prereg states explicitly *"same thresholds … with no
   loosening"*. Read plainly: **the unit's TPOT cost of +0.5…+1.4% on 4 cells exceeds the standard the campaign
   applies to every unit, and the campaign should not carve an exception for a likable candidate.** It is *not*
   evidence that the change is harmful — its own measured mechanism is e100k TPOT −14%, and the 4 cells it slows
   are at the ±1% noise level. Do not re-open it, do not widen P.
3. **T fails → the drift hypothesis is not supported.** Then the TTFT elevation is a property of the candidate (or
   of a window R did not share), and the unit is correctly refused on T, which is what its own task rule already
   said. Also no exception.
4. **R is itself anomalous** (its suite is far from trial 34's 453.10, or `R vs trial 34` shows TTFT up >1% in
   ≥5/6 cells, the prereg's own drift diagnostic). Then R is a bad reference and *both* T and P are uninformative —
   the honest output is "unresolved; the tip stays `af5b9d2a`", not a pass and not a fail. This is the only case in
   which the prereg's two-sidedness matters, and it is the case a post-hoc reading would most want to blur.

## The one thing that would change my mind about (2)

If R's TPOT comes in *elevated* above trial 34's by roughly the same +0.5…+1.4%, then P is measuring the same
window drift as T and C's TPOT "cost" is drift too — that is outcome (1) reached through P rather than T, and it is
the outcome the same-window design is built to produce.

The data needed to separate (1)-via-P from (2) already exists: `tasks/native-final-qualification-s2.md:92-94`
requires the worker to write, for **both** TTFT and TPOT, "this trial vs trial 34, in %" *and* "trial 36 vs this
trial, in %". So when `runs/native-final-qualification-s2/drift.txt` lands, read its **trial-34 column of the TPOT
block** — that single column is what decides between (1) and (2). Nothing further needs to be dispatched. What was
missing was not the measurement but this pre-committed reading of it.

## Scope

This note does not amend the prereg, does not reopen the unit, and does not propose a merge. It fixes an
interpretation in advance so that whoever reads R cannot choose the reading that suits the outcome. If the manager
disagrees with any of (1)–(4), the time to say so is before R is read, which is now.
