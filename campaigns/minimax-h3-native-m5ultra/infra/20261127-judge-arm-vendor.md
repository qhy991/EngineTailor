# Infra change 2026-11-27 — the judge verifies each arm's build against its own vendored tree

Authority: `OWNER-NOTE-20261127-manager-autonomy-economics.md` §2, an owner-delegated infra commit. The manager writes
it. A fresh `opus` reviewer that did not write it reviews it (`20261127-judge-arm-vendor-REVIEW.md`). After that, the
config is re-pinned and one A/A `fast` trial runs before any candidate trial.

## Defect (measured)

- **Ledger trial 2** (`dit-load-prep-b-fast-1`, candidate `75ca31cf`) ended `error` / `NO_RESULT` with
  `RuntimeError: vendored sources changed since this build; rebuild`. No cell ran.
- **Cause.**
  - `orchestrate/minimax_h3_judge.py` `submit` → `measure` → `runner.run_cell(rec_build, …)` → `build.verify(record)`.
  - The default `vendor=contracts.VENDOR_DIR` resolves inside the *judging process's* checkout. That checkout's
    `vendor/h3c` digest is `6fe9b940…`, the baseline sources.
  - So the candidate arm, built from `trials/<id>/checkout/…/vendor/h3c` (digest `e4d45f85…`), is refused.
  - If the judging checkout held the candidate's sources instead, the baseline arm would be refused.
- **Consequence.** Only a candidate that leaves `vendor/h3c/**` byte-identical could ever be measured. Every source
  direction of the campaign was blocked.
- Trial 1 (A/A) could not show this, because both of its arms had the same sources.
- Worker diagnosis: `runs/dit-load-prep-b/RESULT.md` §0 (task worktree). Manager reproduction:
  `infra/test_arm_vendor.py`, check 1.

## Change

`orchestrate/minimax_h3_judge.py` only. No evaluator file (`judge.json:evaluator_paths`), no testdata, no reference
store, no baseline build is touched.

- New `arm_vendor_verification(build_mod, vendors)` context manager. For the duration of a trial's measurement block
  it rebinds `build_mod.verify` (the module object `runner` calls). The rebound check calls the **stock**
  `build.verify(record, vendor)` with the vendor tree the judge itself chose for that arm:
  - the candidate → `checkout/enginetailor/models/minimax_h3/vendor/h3c`, the frozen candidate commit;
  - the baseline → `baseline_vendor(config, build_mod)`, the tree already checked against `baseline_source_digest`.

  The arm is keyed by the build's `binary` path. A build that is not one of the two arms is refused. The stock
  function is restored in `finally`.
- All four stock checks still run on every cell run: build tree digest, vendor tree digest (now the arm's own),
  binary sha256 and shader sha256.
- `submit` keeps the two vendor paths, builds the `{binary: vendor}` map and refuses a trial if both builds share one
  binary path.

**Why this does not weaken acceptance.**
- `build.verify` exists to "refuse a stale or tampered build".
- After the change each build is compared with the exact sources it claims to come from:
  - the candidate's sources are the frozen commit (its digest is recorded as `candidate_source_digest`);
  - the baseline's are the pinned digest.
- The frame/PCM judgement (`gate.judge_cell`), the evaluator-equality check against the lane, the noise bars, `decide`
  and the ledger are unchanged.

## Offline check (CPU only, no model run)

`python3 campaigns/minimax-h3-native-m5ultra/infra/test_arm_vendor.py <cand build.json> <cand vendor>`, on the real
candidate build of `dit-load-prep-b` and the judge's real baseline build. Result: **9/9 PASS**:
- the stock verify refuses the candidate (reproduces trial 2) and accepts the baseline;
- the hook accepts each build against its own tree;
- the hook refuses each of these:
  - an unknown build;
  - a changed binary sha;
  - a vendor tree edited after the build;
  - the candidate checked against the baseline tree;
- the stock function is restored after the hook.

## Re-pin and deployment (performed after the review approves)

1. `~/.config/enginetailor/minimax-h3-judge/judge.json` `pins`:
   - The judge-script entry moves from the owner checkout path
     (`~/Research/enginetailor-minimax-h3-native/orchestrate/minimax_h3_judge.py`, which the service does not run) to
     the file the service actually runs, `~/EngineTailor-internal/orchestrate/minimax_h3_judge.py`, with its new
     sha256.
   - The capture pin is unchanged.
   - The previous config is kept as `judge.json.bak-20261127-pre-arm-vendor`.
2. `enginetailor/models/minimax_h3/gate_judge.py` `JUDGE_CONFIG_SHA256` is re-pinned **on main only**, which is the
   copy the independent verifier executes (`verify.sh` runs main's `gate_judge.py --runtime-worktree <task>`).
   - The lane branch (`owner/minimax-h3-native-engine`, the judge's evaluator reference) and the campaign
     integration branch keep their evaluator files byte for byte.
   - So candidate trees still match the lane: `check_evaluators` passes, and `evaluators_sha256` re-derives from the
     task worktree as before.
   - The one consequence: main's `gate_judge.py` digest differs from the lane's by this constant. A main checkout
     cannot itself be submitted as a candidate. That was already true for any non-lane edit.
3. The judge service (tmux `owner-minimax-h3-judge-service`) is restarted with the same command and `--until`, so it
   runs the reviewed code.
4. One A/A `fast` trial (`aa-arm-vendor-fast-1`, candidate `507f744e` = the baseline sources) runs before any
   candidate trial.

## Past ledger rows

- Trial 1 (A/A, both arms on the baseline sources) is unaffected: the hook gives the same result when the two trees
  are equal.
- Trial 2 stays an `error` row. Its reason now has a documented cause.
- No row is rewritten. `evaluators_sha256` stays comparable, because no evaluator file changed in candidate trees.
