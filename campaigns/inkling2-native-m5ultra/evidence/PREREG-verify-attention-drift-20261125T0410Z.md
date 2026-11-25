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
