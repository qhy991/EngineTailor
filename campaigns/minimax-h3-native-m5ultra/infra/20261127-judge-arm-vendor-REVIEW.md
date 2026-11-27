# Review — infra change 20261127-judge-arm-vendor (commit dc3eb15a)

Reviewer: a fresh `opus` subagent (Claude Opus 5.5) spawned by the manager. It did not write the change. It did a
read-only review and re-ran the offline test (9/9). Saved verbatim below as the owner note §2 requires.

---

VERDICT: APPROVE WITH CHANGES

The hook is correct and minimal, and it does not weaken any stock check. Three things must be fixed before deployment: a symlink hole that this fix newly opens, a capture pin that points at a file the service never reads, and the deployment order.

**1. Is the defect real?** Yes, and the diagnosis is correct.
- `build.py:98` defaults `vendor` to `contracts.VENDOR_DIR`. That is the importing checkout's tree (`contracts.py:15`).
- `runner.py:66` calls `build_mod.verify(build_record)` without a vendor. The check that fails is `build.py:102`.
- Measured digests: the control checkout's `vendor/h3c` is `6fe9b940` (the baseline). Trial 2's frozen checkout is `e4d45f85`. Trial 2 died after 3.1 s, at the first verify (the warm-up run).
- I re-ran `test_arm_vendor.py`: 9/9 PASS.
- The worker's suggested fix, verifying against `record["vendor_dir"]`, would have been weaker, because that field is self-reported by the build. The judge-chosen map in this change is better.

**2. Does it fix the defect without changing the unchanged case?** Yes.
- Arms are keyed by binary path (`minimax_h3_judge.py:301-303`). The stock verify runs with each arm's own tree (`:243-247`).
- For an unchanged candidate, all three trees hash to `6fe9b940`, so the outcome is the same. No ledger field is added.
- Caveat: an A/A trial cannot exercise the new mapping, because both trees are equal. The first real test is the next candidate trial. Compare its baseline medians with trial 1.

**3. Can it admit something the old judge rightly refused?**
- **Tampered binary or shader:** the four stock checks (`build.py:100-107`) still run against the in-memory record on every run. Test cases 6 and 7 cover this. No hole.
- **Build not from the frozen commit:** each trial gets a fresh directory (`:189`, `exist_ok=False`), a fresh build and a fresh `git worktree add` (`:191`). **One gap is newly reachable:** a candidate can commit `vendor/h3c/*.c` as a *symlink* to a file outside the tree.
  - Under Python 3.9, `source_digest`'s `rglob` + `read_bytes` follow file symlinks (I checked on the service's interpreter), and `copytree` copies the target's content.
  - So the judge would measure code that is not in the commit, which would then merge as a dangling link. The old judge refused this, though only by accident. → Required change 1.
  - Code that loads files from outside the tree at run time is a residual risk; see Recommended.
- **Swapping arms:** the arm order is fixed in code (`:329-334`). A candidate record checked against the baseline tree fails (test case 8).
- **Stale cached baseline `build.json`:** the cache is keyed on source digest and binary sha (`build.py:64-68`). The baseline is now anchored to the pinned tree rather than the control checkout's working tree, which is stricter than before. The compiler is not compared; that predates this change (see Recommended).
- **Binary path collision:** refused by an exact-string check (`:302-303`). The candidate directory is fresh, and the baseline is built before the candidate, so path aliasing cannot reach the candidate's binary.
- **Concurrency:** `serve` is single-threaded (`:414-427`), and the patch is local to the process. A CLI `submit` runs in a separate interpreter. There is an older race on `baseline/build`, which is built outside the lock (`:299`); this change does not affect it.
- **Monkeypatch leakage:** `try/finally` inside `@contextmanager` (`:249-253`) restores `verify` on any `BaseException`, including the `MemoryError` path, before `submit`'s handlers run and before the lock is released. The test only covers a normal exit.

**4. Is the re-pin plan sound?** The direction is right, but it is incomplete.
- **Which `gate_judge.py` runs:** the control checkout's copy really is the one executed. `acceptance_runner.py:219-226` (`trusted_entry`, `gate_registry.py:358-365`) runs `<verify.sh REPO>/enginetailor/.../gate_judge.py`, and the receipt argv confirms it. But "main's copy" really means whatever branch `~/EngineTailor-internal` has checked out. Today that is `infra/minimax-h3-judge-arm-vendor`, and the service also runs from that working tree (pid 4332, cwd `~/EngineTailor-internal`).
- **`evaluator_digest`:** it reads the runtime worktree (`gate_judge.py:73-75,193`), so it compares lane bytes with lane bytes.
- **No check will break on main differing from the lane:**
  - `check_evaluators` compares the candidate with the lane, not with main (`:196-206`).
  - The guard diffs three-dot from `.task-base` (`guard.py:300-325`).
  - `verification_evidence.py:210-214` compares before/after within one root.
  - Dispatch bases on the integration branch (`lifecycle.py:390-396`). main, the lane, the integration branch and `75ca31cf` all carry `gate_judge` `a3c1de0d` today.
  - It would break if main were ever merged into the integration branch or the lane, or a task were based on main: every candidate would then be refused. → Required change 4.
- **Capture pin:** it has the same wrong-path defect as the judge-script pin. `gate.load_capture` reads the control checkout's `testdata` (`gate.py:30-31`), but the pin points at the owner checkout. The bytes are equal today (`e391e89e`). The judge also executes the control checkout's `build.py`, `runner.py`, `gate.py`, `contracts.py` and `h3-cases.json`, and none of them is pinned. Today they equal the lane's (`ed14af02`, `23b7fa73`, `bfb68a84`, `a5cf9698`).
- **Restart timing:** pins check the *file on disk*, every time a request arrives (`:123-125`, `:422`). Re-pinning while the old process is still running would let the old code in memory serve under the new pin.

**5. Are past ledger rows still interpretable?** Yes.
- Trial 1 (A/A, `NOT_SIGNIFICANT`, evaluators `0bc1bb…`) would get the same result under the hook.
- Trial 2 stays an `error` row. No row is rewritten.
- The evaluator digest moved between trials 1 and 2 because the lane moved (`2ce37ea0`). Re-pinning on main only keeps `f282e1dd`.
- Rows carry no judge or config sha, so the boundary between the old and new judge must be documented.
- The round id `dit-load-prep-b-fast-1` cannot be reused (`:189`); the next trial needs a new id.

**Required changes**
1. In `submit`, before building, refuse with `Refused` if the candidate's `vendor/h3c` is a symlink or contains one. Add that case to `test_arm_vendor.py`.
2. In the re-pin, also move the capture pin to `~/EngineTailor-internal/enginetailor/models/minimax_h3/testdata/h3-baseline-capture.json`. Preferably also pin the control checkout's `build.py`, `runner.py`, `gate.py`, `contracts.py` and `h3-cases.json`.
3. Spell out the deployment order:
   1. Stop the service while the queue is empty.
   2. Fast-forward main (`dc3eb15a` plus change 1).
   3. Put `~/EngineTailor-internal` on a clean main.
   4. Take the pins from `git show main:<path>`.
   5. Commit the `JUDGE_CONFIG_SHA256` re-pin on main.
   6. Run `gate_judge.py --commit <A/A commit>` on CPU. It must print "no admissible judge verdict", not "evidence unavailable".
   7. Restart the service, then run the A/A `fast` trial under a new id.
4. Record in the change record and in `PLAN.md`:
   - never merge main into `campaign/minimax-h3-native-m5ultra` or the lane, and never dispatch from main, while their `gate_judge.py` copies differ;
   - the number of the first trial run under the new judge.

**Recommended**
- Add a CPU-only test of the `submit` path: stub `runner.run_cell` to call `verify` and return an exact record, use a candidate with different vendor sources, and include a restore-after-exception case.
- Add `judge_sha256` and `config_sha256` to each ledger row. `gate_judge.decide` (`:103`) ignores extra keys.
- Refuse a trial when the candidate's and baseline's `compiler` differ, and pin the baseline binary `8040a0c6…` in the config.
- Residual risk for the owner to acknowledge: this is the first time candidate C code runs under the judge. It runs outside any worker fence and can write the ledger, receipts and baseline tree, and it can load files from outside the tree. Consider running `h3` under `sandbox-exec`, allowing writes only to the run's output directory.

---

## Round 2 (same reviewer, delta 590b25eb), verbatim summary

APPROVE. I re-ran `test_arm_vendor.py`: 15/15 PASS. None of the findings below blocks deployment.
- **Symlink check:** correct, and it runs before any build. It covers every path component down to `vendor/h3c`, plus
  file symlinks, directory symlinks, hidden files and dangling links. I confirmed this on Python 3.9.6.
- **`baseline_binary_sha256` pin:** it does nothing until `judge.json` has the key. Better to make `load_config`
  require it.
- **Compiler refusal:** fail-closed, which is right. The `build()` cache never rebuilds on a compiler change, so
  document the recovery procedure.
- **`judge_sha256`:** it hashes the file on disk, not the code that was loaded. Compute it once at import.
- **`_config_sha256`:** it re-reads the file after parsing. Hash the bytes that were parsed (cosmetic).
- **Deployment section:** it meets required changes 2-4.
- **Declined items** (stubbed `submit` test; `sandbox-exec` fence): both acceptable as recorded.

All four suggestions were applied in the deployment commit (manager).
