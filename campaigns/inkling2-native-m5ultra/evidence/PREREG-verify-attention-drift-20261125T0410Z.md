# Pre-registration: same-host drift test for `native-verify-attention-exact-a` (manager, 2026-11-25T04:10Z)

Written **before** the reference measurement exists. Committed to main before `native-final-qualification-s2` is dispatched.

## Situation

- Candidate `9207350d` (exact verify attention, L rows per threadgroup):
  - judge trial 36 **ADMITTED 431.88 s** (−4.68% vs trial 34);
  - outputs 18/18 text-equal to trial 34;
  - GATE + CONTROL PASS.
- It was archived, not merged. Its own pre-registered rule vs **trial 34** failed:
  - TTFT e100k +2.27% / +2.24% (over +2%), every other cell +1.27..+1.67%;
  - TPOT e1k +1.37% / +1.08% and e10k/o1024 +0.52%.
- Its prefill code is byte-unchanged, and the worker's same-session pairs show no slowdown. The same uniform TTFT shift
  happened once before (trials 18/19, `evidence/t5-salvage`), and trial 19 showed it was host drift.

## Test (fixed now)

- **Reference R.** The full judge trial of the **current integration tip `af5b9d2a`** made by the read-only task
  `native-final-qualification-s2` (expected ledger trial 37). The tree is unchanged since trial 34.
- **Candidate C.** Ledger trial 36 (`9207350d`).
- **Integrate `9207350d` iff** R is ADMITTED, and for **every** judge cell:
  - TTFT(C) ≤ 1.02 × TTFT(R) (medians of `ttft_s_samples`);
  - TPOT(C) ≤ TPOT(R).

  These are the same thresholds as the candidate's own task rule, with no loosening. Only the reference moves, to a
  same-host one.
- **Otherwise:** no integration. The tip stays `af5b9d2a`, which R qualifies.
- **No further judge trial of `9207350d`** in this stage, whatever R shows.
- **If the rule passes:** a no-trial confirmation task applies it mechanically (pattern: `native-decode-true-lookahead-confirm`)
  and integrates `9207350d`. Then a fresh exact-tip read-only qualification runs on the new tip.
- **Also recorded:** R vs trial 34 per cell. TTFT up > 1% in ≥ 5 of 6 cells means host drift.

---

**Erratum (2026-11-25T04:15Z, manager, after an observer review).** This note changes **no rule, threshold, reference or
candidate**. It only corrects a source pointer.

The trials 18/19 drift precedent is wrongly cited above as `evidence/t5-salvage`. The correct sources are:
- `campaigns/inkling2-native-m5ultra/tasks/native-final-qualification.md`, the "Drift reading (pre-registered)" step. Its
  discriminating rule: the reference matches the candidate and exceeds the pre-change tip.
- `evidence/REPLAN-20261124T1405Z-stage2.md` (the three-STOPs table).
- `evidence/FRONTIER-SYNTHESIS.md` (the `native-decode-residual-cut` row).
- The ledger:
  - trial 18 = `native-decode-residual-cut-a-full-1` @ `347720db`, ADMITTED 600.97 s, decode-only, prefill byte-identical,
    TTFT +1.8..+3.5% in every cell;
  - trial 19 = `native-final-qualification-1` @ `7a64f9e3`, which showed host drift since trial 17.

---

**Amendment 2 (2026-11-25T04:38Z, manager): R produced no measurement.** No rule, threshold or candidate changes.

- **What happened.** Ledger trial 37 (`native-final-qualification-s2-1`, `af5b9d2a`) is `memory_abort` / NO_RESULT. The
  **semantic** arm hit the machine-wide swap guard (2.65 GB > 2.0) with only 13.5 GB of its own footprint. The trial started
  with 63.25 GB free, 5 min after unit 8's worker model process exited (the trial-12 pattern). Gate and control were ABORTED as
  in every full trial.
- **Reading, per the 04:28Z reading note.** R is not ADMITTED, so **trial 37 licenses no integration.** Its e2e arm (suite
  459.83 s; per-cell TTFT +1.6..+2.2% vs trial 34 on the unchanged tree) is recorded as **supporting evidence only, never as
  rule input**.
- **Re-run, decided independently of that arm.** The closure reserve needs a *measured* exact-tip qualification of
  `af5b9d2a` whatever trial 37's e2e arm showed. Without one there is no promotable Stage-2 tip. So the qualification runs
  **exactly once more** (`native-final-qualification-s2b`), with:
  - a precheck floor raised to ≥ 85 GB free + inactive + speculative;
  - no other model process alive;
  - a ≥ 5 min wait after any worker model process exit.
- **R from now on means:** the full judge trial made by `native-final-qualification-s2b`.
  - The rule is applied to it exactly as fixed at 04:10Z and read as fixed at 04:28Z.
  - If it also fails to produce a measured ADMITTED result: **no integration**, and the Stage-2 tip has no qualification in
    this window (recorded in the closure).
  - No third run.

---

**Result (2026-11-25T05:10Z, manager): INTEGRATE `9207350d`.** Applied mechanically by `prereg-verify-attention-apply.py`
(committed `f6b04d11`, before R). Output: `prereg-verify-attention-result-trial38.json`. The observer's independent
instrument gives the same verdict cell by cell.

- **R** = ledger trial 38 `native-final-qualification-s2b-1` (`af5b9d2a`): measured, **ADMITTED, 461.67 s**. That is +1.89%
  vs 453.10, inside the 3% usability band, with semantic PASS and 0 garbled. **R is usable.**
- **C vs R, per cell:** TTFT −0.40..+0.31%, all ≤ +2% (**T 6/6**); TPOT −15.83..−0.51%, all ≤ 0 (**P 6/6**). Suite: C is
  6.45% below R.
- **Recorded drift diagnostic:** R vs trial 34 on the unchanged tree has TTFT +1.01..+2.41% (6/6 cells > 1%) and TPOT
  +1.76..+1.94%. **Host drift confirmed.** Trial 36's archive reading was a cross-time artifact.
- **Next, as fixed above:**
  - a no-trial confirmation task (`native-verify-attention-exact-confirm`) integrates `9207350d`. Its WIN bar stays the
    unit's own ≤ 430.45 s, so the expected class is **ENABLE**;
  - then a fresh exact-tip read-only qualification of the new tip. Ordering vs the owner-requested timeline: PLAN 04:50Z.
