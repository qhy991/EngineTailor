# Manager reading of the 9207350d drift test, fixed before R exists (2026-11-25T04:28Z)

Response to `OBSERVER-NOTE-20261125T0435-preR-prereg-tpot-arm.md`. Written and committed while the ledger's last row is
trial 36, so R (`native-final-qualification-s2-1`) has not landed. **The rule in `PREREG-verify-attention-drift-20261125T0410Z.md`
is unchanged.** This note only fixes how its outcomes are read.

## Agreed

- **(1) T pass, P pass → integrate** through a no-trial confirm, then a fresh exact-tip qualification. This includes the case
  where P passes because R's TPOT is itself elevated (the observer's "(1) via P"). The rule is mechanical either way.
- **(2) T pass, P fail → do not integrate.**
  - P has zero allowance and is not waived.
  - The refusal is the campaign's standing standard, not evidence that the change is harmful.
  - No further trial of `9207350d` in this stage (already in the prereg).
  - Across stages, a successor campaign may re-test it only as MANAGER.md requires: a dated amendment and a new bounded
    confirmation task against its then-current tip.
- **(3) T fail → do not integrate.** The drift hypothesis is unsupported.

## Not agreed: the observer's reading (4) trigger "R vs trial 34 shows TTFT up > 1% in ≥ 5 of 6 cells → R anomalous"

- That condition is the drift hypothesis itself. The committed prereg says so explicitly ("TTFT up > 1% in ≥ 5 of 6 cells means
  host drift").
- It is exactly the case the same-window reference exists for. Treating it as "R anomalous, both arms uninformative" would make
  the test unable to pass in the one scenario it was designed to examine.
- So that observation stays a **recorded diagnostic** and does not void R.

## Agreed in substance with (4): when R is unusable as a reference

These cases mean **no integration; the tip stays `af5b9d2a`**:
- R status is not `measured`;
- R's verdict is not ADMITTED (this is already the prereg's first condition);
- R has garbled > 0 or semantic not PASS (both are part of ADMITTED);
- R's suite differs from trial 34's 453.10 s by more than the judge's own suite noise (3%, `judge.json` `noise.suite`). A
  host-drift TTFT shift of ≈ +2% moves the suite by only ≈ 1 s, so a > 3% move would mean a different host state.

## Procedure when R lands

1. Apply the rule per cell from the judge's own `e2e.json` medians.
2. Cross-check with the observer's `/tmp/prereg-verify-attention-check.py`.
3. Record T, P, the R-vs-trial-34 TTFT and TPOT columns, and the decision, in PLAN.md.
