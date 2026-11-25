# Pre-registration: same-host reference re-measure for `native-verify-glue-fusion-exact-b` (manager, 2026-11-25T15:50Z)

Written **before** the reference measurement exists, and committed to main before the request is submitted. The
precedent is `PREREG-verify-attention-drift-20261125T0410Z.md` (Stage 2): the rule is unchanged and only the reference moves.

## Situation

- **Candidate.** `f5538fb0` (task `native-verify-glue-fusion-exact-b`, rungs `RUNTIME_G_XGATE` and `RUNTIME_G_LTAIL`).
  Judge **trial 47 ADMITTED 351.90 s**, −2.51% vs R = trial 45 (`76b1accb`, tree == tip `a0d621d8`, 360.95 s).
  - TPOT is 2.1–3.6% lower in all six cells.
  - Outputs are token-identical to the base.
  - Verify ALL GREEN.
  - Archived as STOP, because its own pre-registered integration rule failed in one cell: e1k/o1024 TTFT 0.2535 s =
    **1.0256 × R** (bar 1.02 × R = 0.2521 s). The other five cells are ≤ 1.0004 × R.
- **Why the failure looks like a low reference draw rather than a candidate regression.** Ledger trials 34–47,
  `ttft_s_samples` in ms; repeat 1 is always about 15 ms low.

  | trial (commit) | e1k/o1024 samples | median | e1k/o8192 samples |
  |---|---|---|---|
  | 34 `9adf985b` | 241.1, 258.1, 259.3 | 258.1 | 276.4, 275.0, 275.4 |
  | 36 `9207350d` | 244.5, 261.8, 261.5 | 261.5 | 281.4, 278.9, 277.6 |
  | 38 `af5b9d2a` | 245.9, 260.7, 262.4 | 260.7 | 278.7, 278.1, 279.1 |
  | 40 `e02a1307` | 243.5, 261.0, 259.8 | 259.8 | 280.2, 276.6, 276.8 |
  | 41 `0d6d3c06` | 243.3, 257.8, 260.0 | 257.8 | 272.6, 275.4, 276.5 |
  | 43 `2726561c` | 240.0, 255.5, 254.4 | 254.4 | 271.9, 272.7, 272.2 |
  | **45 `76b1accb` (R)** | 238.1, **247.2**, 257.5 | **247.2** | 273.8, 275.7, 272.5 |
  | 47 `f5538fb0` (C) | 239.2, 253.5, 253.8 | 253.5 | 272.8, 271.0, 272.5 |

  - **R's median is the lowest of the eight**; its repeat 2 sits 8–14 ms below every other repeat 2 or 3.
  - e1k/o8192 uses the **same 1024-token prompt and TTFT path**. There C is −1.3 ms vs R (0.9952×). A real per-request cost
    would show in both e1k cells.
  - The candidate diff touches only decode/verify-gated branches (`not pf`, `exact`; worker RESULT §Self-check 3).

## Test (fixed now)

- **Reference R′.** Exactly **one** fresh full judge trial of the current integration tip **`a0d621d8`**, submitted by the
  manager to the judge service with request id **`manager-ref-a0d621d8-1`** after this file is committed. The tree is the
  one that trial 45 measured.
  - It is **usable** iff its ledger row is `measured` and `ADMITTED`, and its suite is within 3% of 360.95 s.
  - If it is not usable, there is **no integration and no retry**.
- **Candidate C.** Ledger trial 47 (`f5538fb0`). **No further judge trial of `f5538fb0`**, whatever R′ shows.
- **Integrate `f5538fb0` iff** R′ is usable and, in **every** judge cell (medians of `ttft_s_samples` /
  `tpot_ms_samples`):
  - TTFT(C) ≤ 1.02 × TTFT(R′);
  - TPOT(C) ≤ TPOT(R′).

  These are the same thresholds as the task's own rule. Judge admission (vs oMLX) already holds for trial 47.
- **Mechanical application.** The committed script `prereg-glue-fusion-b-apply.py` (this commit) writes
  `prereg-glue-fusion-b-result.json`.
- **If INTEGRATE:** a no-trial confirmation task (pattern: `native-verify-attention-exact-confirm`) fast-forwards to
  `f5538fb0`, re-applies the rule, and hands off **ENABLE**. Suite 351.90 s misses the task's WIN bar of 342.90 s, which is
  unchanged.
- **If not:** no integration. The tip stays `a0d621d8`, and the next unit is based on it with R := R′.
- **Recorded, not rule input:** R′ vs trial 45 per cell.

## Prospective change for later units (not applied to this candidate)

From the next contract on, the **TTFT** part of the integration rule is evaluated **per prompt length**: the sum of the two
cells' TTFT medians (o1024 + o8192, which share the prompt) must be ≤ 1.02 × the same sum for R. TPOT stays per cell (≤ R).
The thresholds are unchanged. The reason is the per-cell e1k median-of-3 spread in the table above (247–262 ms, 6%) against
a 2% bar. A real prefill or per-request regression moves both cells of a prompt length, so the sum still catches it.

---

## Result (2026-11-25T16:08Z, manager; script output `prereg-glue-fusion-b-result.json`)

- **R′ = ledger trial 48** (`manager-ref-a0d621d8-1`, `a0d621d8`): **ADMITTED 358.39 s**, measured. Within 3% of 360.95 s,
  so it is usable.
- Per cell, C (trial 47) vs R′: TTFT 0.9923–1.0041×, so T holds in 6/6; TPOT −1.26..−2.85%, so P holds in 6/6.
- **Decision: INTEGRATE `f5538fb0`** through the no-trial confirm task `native-verify-glue-fusion-exact-b-confirm`.
- Recorded, not rule input: R′ vs trial 45 on the same tree. e1k/o1024 TTFT is **+3.36%**; the other five cells are −0.31..−0.51%
  TTFT and −0.35..−0.87% TPOT. This confirms that trial 45's e1k/o1024 median was a low draw.
