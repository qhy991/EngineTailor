# Review round 1 (fresh `opus` reviewer, 2026-11-28) — verbatim summary of the verdict and required changes

**Verdict: APPROVE WITH CHANGES — do not deploy until 1–7 are fixed.** The increment algebra and the stage-1
regression surface are correct. The holes are in incumbent selection, the stopping rule, prune ordering, and one
pre-existing timing hole that this tier now leans on.

Checked by the reviewer:
- `test_admission_tier.py` 44/44 on /usr/bin/python3 3.9.6.
- `fast`/`full`/`milestone` summarise and decide byte-for-byte as before (the only addition is a `pair_changes`
  key); trial 23 still re-derives ADMITTED.
- The stage-1 config loads; the code is 3.9-clean.
- Two scratch probes, both deleted: a git fixture showing that a `.gitattributes` outside the vendored tree changes
  checked-out vendor bytes while the tree hash stays the same, and the runner timing parse.

## Required

1. **A worker can plant a slow incumbent.** Any exact measured admission row of the tree qualifies, whatever its
   verdict, and tree identity alone is the key.
   - Attack: an ident `.gitattributes` filter, or a runtime sandbag keyed on the round id in argv paths.
   - Plain noise does the same through resubmission.
   - Fix: the incumbent must be an accepted row of the lane tip itself or of its lane ancestry; match the source
     digest and binary as well as the tree; refuse checkouts whose bytes differ from the tree's blobs (git
     hash-object --no-filters).
   - Reconcile with D2, which said "latest" and a bootstrap pin.
2. **The stopping rule is keyed on the commit**, so the same engine under a new hash starts clean.
   - Fix: count as contrary every measured admission row with the same source digest against the same incumbent
     trial.
   - Refuse ADMITTED when the candidate's digest equals the incumbent's.
3. **The gate never checks that the lane tip is still current**: Y can be admitted against L after X was merged.
   - Fix: require `inc.lane_tip == rev-parse refs/heads/<lane_branch>`.
4. **Pruning runs before `append_trial`.** An exception, such as a chmod'ed run dir from a leftover daemon,
   escapes `finally`: no row and no receipt.
   - Fix: write the row and receipt first; prune in try/except, record the outcome, never raise.
   - Key pruning on `frames_equal == frames_total` and `audio_equal`, not on `exact`.
5. **The m4 statistic is the ratio of medians, but D2 says the median of the 3 pair increments.**
   - Example: candidate [95, 99.5, 89.5] against baseline [100, 100, 90] gives −5.0% one way and −0.56% the other.
   - Fix: use the median of `pair_changes` in the judge and the gate.
6. **`freeze --add-cells` rebinds `cases_sha256` blindly.**
   - Fix: require the previous cases file (its sha equal to the old `cases_sha256`) and allow only appended
     entries; require `--runs ≥ 2`; write the capture atomically.
7. **Pre-existing, now blocking: `runner.py`** takes the first `([\d.]+) real` match in stdout+stderr, so a
   candidate printing "100.00 real" sets its own `real_s` (verified). The peak footprint likewise bypasses the
   ceiling, and candidate children outlive the run.
   - Fix: parent-side monotonic timing; parse only the last /usr/bin/time block of stderr and cross-check it;
     `start_new_session` plus `killpg` after each run.

## Non-blocking

- `--negative-control --accept-neutral` on a NOT_SIGNIFICANT commit: the "verdicts flipped" case is a no-op; flip
  to REJECTED.
- The gate re-derives with the current config's noise, not the row's.
- The receipt check covers 7 keys; compare the whole dict.
- The gate trusts the incumbent row's `change` and tree fields; re-derive them.
- The 22-frame suite guard comes from R1 but is missing from D2's list; record it.
- The option-B "keep the v2 path" promise is reversed; record it.
- `best()` and the CSV columns ignore the admission tier.
- A CLI `submit` racing the service can produce a stock-incumbent row.
- Stop the service during `--add-cells`.
- Tests: `submit()` is never exercised; `runs_for` is AB-only; the receipts lambda mirrors the row; the test-6
  skip counts as a PASS; there is no edited-existing-cell `--add-cells` test.
