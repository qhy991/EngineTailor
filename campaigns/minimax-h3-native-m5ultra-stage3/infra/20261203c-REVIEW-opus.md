VERDICT: APPROVE-WITH-NITS

# Review: infra 2026-12-03c (sandboxed prepare TMPDIR + `request --wait`)

Reviewer: a fresh `opus` subagent (Claude Opus 5.5), independent of the author. Read-only on the repo. I did not run h3
and did not take the GPU lock. I reviewed the patched file `/tmp/s3mgr/mainwt/orchestrate/minimax_h3_judge.py` (main
`dd15f302` plus this patch only). Line numbers below are in that file unless another file is named.

**Bottom line**
- The diff is correct and does not weaken isolation.
- The new writable directory cannot carry state into the measured runs, across trials, or across arms. I checked this
  under the real run profile with `sandbox-exec`.
- The `--wait` mapping is right for every status `serve` can write.
- No finding is blocking.
- Finding 1 is a hole that existed before this patch, but this patch is what makes it usable: the prepare step can leave
  data in the MPSGraph scratch directory, and the measured runs can read it. Every re-pin needs the owner, so fix 1
  (and the cheap hardening in 2 and 3) in this same re-pin if possible.

## Answers to the five questions

1. **Can the new directory pass state?** No, given the configured `evidence_root`
   (`~/Research/minimax-h3-judge`, under `$HOME`).
   - *Runs:* the run profile denies reads under `$HOME` and allows back only the build tree, the model, testdata,
     `~/Library` and the run's own `out`. I rendered the profile and ran `sandbox-exec … /bin/ls` under it:
     `<trial>/prepare-tmp` and `<trial>/` both give "Operation not permitted".
   - *Across trials:* each trial gets a fresh directory (`freeze`, `exist_ok=False`, :812). A later trial's prepare
     profile denies reading other trials' directories (also under `$HOME`).
   - *Across arms:* the baseline never prepares, and its runs cannot read the directory.
   - *Across the two attempts of one trial:* the emptiness check closes that path.
   - *What persists:* only an empty directory in the evidence tree.
   - *Caveat:* the guarantee comes from the `$HOME` read-deny, not from the readable list (finding 3).
   - *A real path does exist:* the MPSGraph scratch directory (finding 1).
2. **Is "refuse if non-empty after each attempt" enough, and in the right place?**
   - It catches every entry kind: `iterdir()` lists hidden files and does not follow entries, so a symlink, a
     subdirectory or a hidden file inside the directory is refused. I tested each case.
   - It runs after both attempts.
   - Timeouts and model-directory changes are refused before the check, which is fine because they are refused anyway.
   - What it misses: the candidate can remove or replace the directory itself (finding 2).
   - The refusal message hides the exit code (finding 6).
3. **Collisions, retry or resume:**
   - No collision with any other name in the trial directory.
   - It cannot already exist in production: retries use a new round id and there is no resume path.
   - If it does exist, the trial fails closed, but as an `error` rather than a refusal (finding 5).
4. **`--wait` status reporting:** correct. Exit 0 means "measured", not ADMITTED (finding 8). A stale-receipt edge
   case is new (finding 8).
5. **Other issues:** no test covers the new code (finding 9); `.resolve()` runs before `mkdir()` (finding 4);
   leftover bytes are kept and not counted (finding 7).

## Findings

### 1. (non-blocking, existed before this patch; recommended for this re-pin) The MPSGraph scratch directory is an unchecked path from prepare to the runs

- **Code:**
  - `runner.py:132` adds `mpsgraph_scratch()` (`$DARWIN_USER_TEMP_DIR/com.apple.MetalPerformanceShadersGraph`) to the
    writable list of *every* profile, the prepare profile included.
  - `prepare_candidate` never snapshots or empties that directory.
  - `run_cell`'s scrub skips every entry whose mtime is earlier than the run's start
    (`runner.py:67`, `st_mtime < since - 1`). Anything the prepare leaves there therefore survives every measured run of
    both arms, and later trials too.
  - The run profile can read it: the read-deny at `runner.py:146` covers only `$HOME`, `/private/tmp` and `/Volumes`.
    Under the rendered run profile, `sandbox-exec /bin/ls` listed both the MPSGraph directory and `$DARWIN_USER_TEMP_DIR`.
- **The prepare step really writes there:**
  - The sandboxed prepares of trials 26, 27 and 28 each left `mpsgraph-<pid>-…/scratchPad_0/` behind:
    `mpsgraph-82217-2026-12-03_11_15_24-…`, `mpsgraph-82726-…_11_16_49-…` and `mpsgraph-97895-…_11_43_19-…`.
    The times match their refusal times, and those trials never reached a run.
  - The directory now holds about 1,490 entries that are never cleaned up.
- **Failure scenario A (determinism and repeat time):**
  1. Attempt 1 writes its artifacts into the build tree and also copies them to `<MPSGraph>/x`.
  2. The judge deletes the build-tree artifacts.
  3. Attempt 2 copies them back from `<MPSGraph>/x`.
  - Result: `prepared`, "deterministic", with a near-zero `repeat_wall_s`. This defeats "the repeat must rebuild every
    artifact from scratch" (:1071).
- **Failure scenario B (cell-keyed cache):**
  - The prepare can read `TESTDATA_DIR/h3-cases.json`, so it can stash a cache keyed on a cell's inputs in the MPSGraph
    directory.
  - The runs read the stash. It never appears in `prepare.artifacts`, so the reviewer who checks artifacts never sees it.
- **Why this is not blocking:**
  - The diff neither creates nor widens this path. A sandboxed prepare that does not use Metal could already do this.
  - But the patch comment "Like `runner.run_cell`" (:1017) is not accurate: `run_cell` scrubs this directory after every
    run, and the prepare step does not.
  - The older comment at :1014, "writes only to its own build tree", is also not accurate.
- **Fix (judge-only, about 6 lines):**
  - Take `_tree_state(runner.mpsgraph_scratch())` before attempt 1.
  - After each attempt, refuse any new entry that is not an empty directory, and remove the new empty ones.
  - Use a snapshot diff, not an mtime filter.
  - The one recorded successful sandboxed prepare (patched, 11:30–11:31) left nothing there, so an honest prepare passes.

### 2. (non-blocking) The candidate can remove or replace `prepare-tmp` itself; the check follows the replacement, and failures become `error` instead of `refused`

- **Probes, under the real prepare profile:**
  - `sandbox-exec … /bin/rmdir <scratch>` → exit 0.
  - `sandbox-exec … /bin/ln -s <x> <scratch>` → exit 0. A `subpath` rule matches its own root path.
  - `mkdir` of a sibling in the trial directory → EPERM.
  - `mv <scratch> <build>/moved` → exit 0. The build-tree diff catches this case.
- **What happens at :1045, with a mocked `_run_group` on the patched function:**

  | what the prepare does to `prepare-tmp` | outcome |
  |---|---|
  | removes it | `FileNotFoundError` → `status: error` |
  | replaces it with a file | `NotADirectoryError` → `error` |
  | `chmod 000` with content inside | `PermissionError` → `error` |
  | replaces it with a symlink to an empty directory | **passes** |

- **Impact:**
  - No state reaches the runs, because the replacement sits in the trial directory, which the runs cannot read.
  - (a) An `error` row reads like an infrastructure fault, which the owner can void, rather than a refusal of the
    candidate.
  - (b) With a symlink to a *non-empty* directory, the judge, which is unsandboxed, writes the first five names from a
    directory the candidate chose into the ledger `reason`. This is a small information leak.
- **Fix:**
  - `st = os.lstat(scratch)`. Refuse unless `S_ISDIR` and not `S_ISLNK`, and only then call `os.listdir`.
  - Wrap the check in `except OSError` and raise `Refused` from it.

### 3. (non-blocking) "The runs cannot read it" holds because of the `$HOME` deny, not because of the readable list

- The comment at :1020 and the rationale say the runs cannot read the directory because it "is not in their readable
  list".
- That reasoning is wrong. The profiles are `(allow default)`. The readable list only re-allows paths inside the three
  denied roots (`runner.py:146`).
- The claim is true today only because `evidence_root` is under `$HOME`.
- **Failure scenario:** the owner moves `evidence_root` to a path outside those roots (for example `/opt/...` or
  `/private/var/...`). The runs can then read `prepare-tmp`. The emptiness check still makes that harmless, but the
  stated invariant would be gone.
- **Fix:** call `scratch.rmdir()` after the last attempt and before the `unsupported` return.
  - The directory has just been verified empty, so this cannot fail on honest runs.
  - It makes "does not persist" structural.
  - It also fails on a planted symlink, which catches case 2's symlink.
  - Alternatively, assert that `scratch` is under `Path.home()`.

### 4. (non-blocking, hardening) `.resolve()` runs before `mkdir()` (:1021–1022)

- If `<trial>/prepare-tmp` already existed as a dangling symlink, `resolve()` would turn it into the target path.
  `mkdir()` would then create the target, and the target would be added to the writable list.
- This cannot happen today:
  - `freeze` creates the trial directory fresh (:812).
  - Before prepare, only two things write into it: `git worktree add` (into `checkout/`) and the pinned, trusted
    Makefile (into `build/src`).
- `directory` is already resolved (:811), so `.resolve()` adds nothing.
- **Fix:** `scratch = directory / "prepare-tmp"; scratch.mkdir()`, then the lstat check from finding 2.

### 5. (non-blocking) Collisions, retry and resume

- **No name collision.** The trial directory holds `checkout/`, `build/`, `runs/`, `prepare-N.log`, `receipt.json`,
  `prune.json` and `review-pack/`.
- **Retries:** a retry uses a new round id (`-r2`).
- **Resume:** `submit` has no resume path. `serve` never re-runs a receipt left `reserved` (:1481).
- **A second call on the same directory:** `FileExistsError` → `error`. That fails closed, but it is misclassified.
- **An unstated invariant:** `scratch` must lie outside `cwd`.
  - `before = _tree_state(cwd)` (:1011) is taken *before* the `mkdir`.
  - If `scratch` were under `cwd`, `prepare-tmp` would show up as a new build-tree entry, and every successful prepare
    would be refused.
  - In production this does not happen: `cwd` is `<trial>/build/src`.
  - But the existing test calls with `directory == cwd` (`test_admission_tier.py:413`). It escapes only because its
    mock exits 2.
  - **Fix:** add an assert, or use a non-colliding directory in the test.

### 6. (non-blocking) The refusal message hides the exit code

- The emptiness check (:1045) runs before `code != 0` (:1053).
- **Scenario:** a crashing prepare leaves an LLVM temp file behind. This is exactly trial 26's failure, had the
  `payload-*.bin` create succeeded and the mmap failed. The trial is then recorded as "left files in its temp dir" with
  no `exit -6`.
- `prepare-N.log` still records the exit code.
- **Fix:** put `code` in the message.

### 7. (non-blocking) Leftover bytes are kept and not counted

- On a refusal, whatever is in `prepare-tmp` stays under `evidence_root` permanently. The `finally` block (:1407) removes
  only `build/src`.
- Bytes written to `prepare-tmp` are not counted toward `prepare_max_bytes`.
- **Scenario:** a prepare fills the disk while it holds the GPU lock. The debris then outlives the trial, unlike junk in
  the build tree.
- **Fix:** record the entry names and total bytes in the reason, then `rmtree` the directory on the refusal path.

### 8. (non-blocking) `request --wait` (:1518–1525): correct, with two notes

**What a receipt can contain:**
- `serve` writes `{"status": "done", **summary(record)}` (:1488).
- `summary()` always contains `status` (:1457). Its value is `record["status"]`, which is one of `measured`,
  `refused`, `memory_abort` or `error`:
  - `running` is always overwritten by the success path or by one of the `except` handlers;
  - the initial `refused` is never `None`.
- So `"done"` never survives the merge.
- A request that fails to parse, or a `submit` that raises, gets `{"status": "rejected"}` (:1491).

**The new client mapping:**

| receipt status | client result |
|---|---|
| `measured` | exit 0 |
| `refused`, `memory_abort`, `error`, `rejected` | exit 1 |
| `reserved` | keeps waiting |
| none written yet | keeps waiting |

- This is right, and it matches `submit`'s CLI exit code (0 if and only if `measured`).
- `"done"` in the success set is dead code, and harmless.
- The comment at :1522 leaves out `memory_abort`.

**Note 1:** exit 0 means *measured*. A REJECTED or NOT_SIGNIFICANT verdict also exits 0, so callers must read `verdict`.

**Note 2 (new edge case):**
- The duplicate check (:1505) looks only at `requests/<id>.json`.
- **Scenario:** someone deletes a processed request file but keeps its receipt, then requests the same id again.
  1. `serve` skips the new request because the receipt exists (:1481).
  2. The client now returns the *old* body at once, with exit 0 if that old trial was measured.
  - Before this patch the client would have timed out with exit 4.
- **Fix:** also treat an existing `receipts/<id>.json` as `duplicate_id`, or check the body's
  `candidate_commit`/`tier` against the request.

### 9. (non-blocking) No test covers the new code

- `test_admission_tier.py:413` passes because it checks argv *positions*, which the new `TMPDIR=` argument does not
  shift past the profile index.
- It does not check `TMPDIR`, the writable list, or the refusal.
- **Suggested tests:**
  - (a) argv contains `TMPDIR=<dir>/prepare-tmp/` and the profile's `file-write*` allow list contains it.
  - (b) a stub that leaves a regular file, a hidden file, a subdirectory or a symlink in `$TMPDIR` is refused, after
    attempt 1 and after attempt 2.
  - (c) a stub that uses `$TMPDIR` and cleans up is `prepared`.
  - (d) under the run profile, `sandbox-exec` cannot list `<trial>/prepare-tmp`.
  - (e) the cases from findings 1 and 2 once they are fixed.
  - (f) `request --wait` against a fake `QUEUE` with a receipt in each status, checking exit codes 0 and 1.

### Outside this diff (for the owner's queue; not part of this verdict)

- I found this by reading the code; I did not probe it.
- `run_cell`'s scrub decides by mtime, and a run can set an entry's mtime into the past: `utimes` counts as a
  `file-write*` inside its writable subpath.
- So a candidate run can probably stash data in the MPSGraph directory for its later runs. The scrub would then neither
  remove it nor report it as `scratch_odd`.
- That is an evaluator change (`runner.py`, pinned), so it is owner territory.

## The author's claims, checked

| claim | checked | result |
|---|---|---|
| New judge sha256 `159b5325…` | `shasum` of the patched file | ✓. Current `main` and the `judge.json` pin are `31c6e150…`, which matches the `judge_sha256` of trials 25–28. |
| The patch applies to `main`, and the worktree holds only this change | `git apply --check`; compared the changed lines | ✓. Its +/- lines are identical to the worktree diff. |
| Trials 26 and 27 were refused with "prepare run 1 failed with exit -6" | ledger | ✓. **Trial 28** (`vae-bf16-optin-a-screen-1`, 03:42Z, after the proposal was written) failed the same way, with the same LLVM error in `prepare-1.log`: a third instance. |
| Kernel deny `file-write-create …/T/payload-97cfc2.bin` | `trace-tmpw.log` | ✓ |
| Trial 24 ran before the stage-2 sandbox; stage 2 judged no trials | ledger timestamps; commit time | ✓. Trial 24 ran at 01:06:57Z; commit `7ac0bceb` is 06:23Z on 11-28; the next trial is 25, on 12-03. |
| Trial 25 (unsandboxed) prepared 54 artifacts, and the TMPDIR-only diagnostic matches 54/54 | `artifacts-tmpdir.json` against the trial-25 ledger row | ✓ |
| The patched `prepare_candidate` on a real GPU gave `prepared`; both attempts identical; 54 artifacts byte-identical to trial 25 | `judge-prepare/` logs | Partly. Both logs show "adaln tables prepared", 12.65 s and 12.37 s real; the proposal's "14 s" is the diagnostic's 14.09 s. `prepare-tmp/` is empty. But the returned dict was not saved and the artifacts were deleted, so "identical" cannot be checked from disk. **Suggestion:** save the result JSON with the evidence. |
| `summary` already had `status` at `bef1be30`, and the client waited for `done`/`rejected` | `git show bef1be30` | ✓ (:1000, :1029, :1056 there) |
| Receipts for trials 25–27 hold `measured`/`refused` | queue receipts | ✓. `serve` is running (pid 71445). |

## Tests (CPU, run from `/tmp/s3mgr/mainwt` with `.venv/bin/python`, patched file)

All three suites exited 0:

| suite | result |
|---|---|
| `campaigns/minimax-h3-native-m5ultra/infra/test_prepare_step.py` | ALL PASS (26/26) |
| `campaigns/minimax-h3-native-m5ultra/infra/test_admission_tier.py` | ALL PASS (108/108) |
| `campaigns/minimax-h3-native-m5ultra-stage3/infra/test_optin_tier.py` | ALL PASS (49/49) |

Extra probes. They used only auto-removed temp directories; no repo file was touched; no GPU; no lock.
- **Rendered profiles:**
  - The prepare profile can write `build/src`, `prepare-tmp`, `/dev` and the MPSGraph directory.
  - The run profile's readable list does not include `prepare-tmp`.
- **`sandbox-exec /bin/ls` under the run profile:**
  - `prepare-tmp` → EPERM; the trial directory → EPERM.
  - The MPSGraph directory and `$DARWIN_USER_TEMP_DIR` → readable (finding 1).
- **Under the prepare profile:** see finding 2. Removing or replacing `prepare-tmp`, and `mv` into the build tree, are
  allowed; creating a sibling in the trial directory is denied.
- **Mocked `_run_group` on the patched function:**
  - clean → `unsupported`;
  - a hidden file, a subdirectory or a symlink → `Refused` with the entry's name;
  - removed, replaced by a file, `chmod 000` → `FileNotFoundError`, `NotADirectoryError`, `PermissionError`;
  - replaced by a symlink to an empty directory → passes;
  - second call on the same directory → `FileExistsError`.

## Re-review (delta: patched file sha256 `7a100491…`)

VERDICT: APPROVE-WITH-NITS. F1 is only partly fixed, and the new code comment claims more than the code does (R1).

**Checked:**
- The attempt loop in `_prepare_attempts` is verbatim apart from the two `leftovers` lines.
- I re-ran every suite on the delta. All passed:

  | suite | result |
  |---|---|
  | `test_prepare_sandbox.py` | 27/27 |
  | `test_prepare_step.py` | 26/26 |
  | `test_admission_tier.py` | 108/108 |
  | `test_optin_tier.py` | 49/49 |

**Earlier findings now fixed:**

| finding | how the delta fixes it |
|---|---|
| F2 | A removed directory or a symlink is now `Refused`. No listing goes through a symlink, so the name leak is gone. |
| F3, F7 | `prepare-tmp` is removed in `finally`. A symlink is unlinked, not followed, and `shutil.rmtree.avoids_symlink_attacks` is True. |
| F4 | `scratch` is built from `directory.resolve()`, so the leaf is never resolved. A leftover leaf now fails with `FileExistsError`, which fails closed. |
| F6 | The exit code is in the refusal message. |
| F8 | A receipt that already exists now counts as a duplicate id. |

**R1 (non-blocking, the same class as F1; the comment at the new :1018–1022 must be corrected): the mtime-based scrub can be bypassed.**
- `_sandbox_leftovers` reuses `runner.scrub_mpsgraph_scratch(started)`. That function judges only the mtime of each
  *top-level* entry.
- I used the new test's harness: a real `sandbox-exec`, a compiled stub, and the MPSGraph directory redirected to a
  temp directory. Two plain-C stubs both got `prepared`, and their stash survived. A later run's
  `scrub_mpsgraph_scratch(now)` reported nothing:
  - (a) **Nested write into an existing leftover.** The stub ran `fopen("<mps>/mpsgraph-0-old/scratchPad_0/state.bin")`.
    Adding a file to `scratchPad_0` does not change the top-level entry's mtime.
    - The real directory holds 11 such `mpsgraph-<pid>-…/scratchPad_0/` leftovers today, from trials 26–28 and the
      diagnostic runs.
    - So this needs no special API at all.
  - (b) **A new directory with its mtime set back.** The stub ran `mkdir`, wrote `state.bin`, then set the directory's
    mtime an hour into the past with `utimes`. `utimes` is not in the API scan.
- So F1's scenarios A (repeat copied back) and B (stash read by the runs) still work. The code comment "anything but
  empty directories there refuses the trial" is false.
- **Fix (judge-only):**
  - Take a recursive `_tree_state(runner.mpsgraph_scratch())` before attempt 1 and compare it after each attempt.
  - Refuse any new or changed entry other than a new empty directory, and remove those empty directories.
  - `_tree_state` records `st_ctime_ns`, which `utimes` cannot set back, so this catches both (a) and (b).
- **The same blind spot exists in the measured runs.**
  - Through (a) and (b), a candidate run can leave data for its later runs, because `runner.py:67` makes the same
    mtime-only check.
  - That is evaluator code, so the owner must change it.
  - Until then, emptying the stale entries from the real MPSGraph directory between trials closes (a), but not (b).

**R2 (non-blocking):** a sandboxed prepare can `chmod 000` its `prepare-tmp`; the sandbox permits mode changes inside
its writable subpath. I found this by reading the code; I did not probe the delta for it.
- `iterdir()` in `_sandbox_leftovers` then raises `PermissionError`, and the trial becomes `status: error`, not a
  refusal.
- `rmtree(ignore_errors=True)` in `finally` then silently leaves the directory in place.
- The runs still cannot read it (the `$HOME` deny).
- **Fix:** catch `OSError` and raise `Refused`; `chmod 0o700` before the `rmtree`.

**Tests:** consider adding the two bypass stubs from R1 and the `chmod 000` case from R2.

**Unlisted delta item:** the worktree also changes `campaigns/minimax-h3-native-m5ultra/infra/test_admission_tier.py:413`.
The trial directory is now `<tmp>-trial`, outside the build tree, which addresses F5's test point. This is fine. One nit:
the sibling directory is never removed, so every run of the suite leaves an empty `tmpXXXX-trial/` in `$TMPDIR`.

## Re-review 2 (final delta: patched file sha256 `0f3ee6ea…`)

VERDICT: APPROVE-WITH-NITS. Nothing blocks. R1 is still open and the comment at :1020–1022 still claims more than the
code does: fix both before the re-pin if possible.

**The build-tree guard (F5):**
- `realpath(cwd) in [scratch, *scratch.parents]` (:1024) runs before `mkdir`. It raises `ValueError`, which `submit`
  records as `error`, the right outcome for a broken setup.
- The direction is correct. A `cwd` *under* `scratch` is impossible because `scratch` is created fresh.
- In production, `<trial>/build/src` is not an ancestor of `<trial>/prepare-tmp`, so the guard never triggers.
- The `test_admission_tier.py:413` change and the new in-tree check in `test_prepare_sandbox.py` are fine. The empty
  `tmpXXXX-trial/` siblings are still left behind (nit).

**The saved real-GPU result (`judge-prepare-e2e-final.json`): verified.**
- Status `prepared`, 54 artifacts.
- I compared the artifact hashes with the trial-25 ledger row myself: all 54 equal. Same binary, `c198358b`.
- `prepare_tmp_exists_after: false`; `mpsgraph_new_entries_after: []`.
- Two caveats:
  - The run used judge `7a100491…`, from before the guard. The guard alone does not change behaviour on this layout.
  - "No new MPSGraph entries" from an honest prepare also means the snapshot-diff fix for R1 would not refuse an
    honest prepare.

**Probed again on `0f3ee6ea`, with a real `sandbox-exec`, a compiled stub, and the MPSGraph directory redirected:**

| case | result |
|---|---|
| R1 (a): nested write into an old leftover | `prepared`; the stash survives; a later run's scrub reports `[]` |
| R1 (b): `utimes` set back | `prepared`; the stash survives; a later run's scrub reports `[]` |
| R2: the stub writes into `$TMPDIR`, then `chmod 0` on it | `PermissionError`, so `status: error` instead of `refused`; `prepare-tmp` with its file stays on disk |

- R2 is now confirmed by a probe, not just by reading the code.
- R2 is not exploitable: the runs cannot read the directory (the `$HOME` deny).
- The fixes are unchanged from the first re-review.

**Suites on `0f3ee6ea`, all re-run by me:**

| suite | result |
|---|---|
| `test_prepare_sandbox.py` | 28/28 |
| `test_prepare_step.py` | 26/26 |
| `test_admission_tier.py` | 108/108 |
| `test_optin_tier.py` | 49/49 |

## Re-review 3 (patched file sha256 `309341ef…`)

VERDICT: APPROVE-WITH-NITS. R1 and R2 are fixed. Nothing blocks; one leftover note (R3) and one nit (R4) are below.

**Confirmed on the delta:**
- **The snapshot check.**
  - `_mpsgraph_state()` (recursive `_tree_state`, ctime included) is taken once before attempt 1.
  - After each attempt, the usual scrub runs, then `_state_diff` must be empty.
  - New paths are removed shallowest-first.
  - `_tree_state` never records the root itself, so an honest create-then-scrub of a top-level directory leaves no diff.
- **`_force_remove`.**
  - It unlinks symlinks and non-directories without following them.
  - Its `chmod 0o700` pass only descends into real directories.
  - `rmtree` avoids symlink attacks on this Python.
- **The unlistable temp dir** is now a refusal.
- **Re-probed with a real `sandbox-exec`, a compiled stub, and the MPSGraph directory redirected:**

  | case | result |
  |---|---|
  | nested write into an old `scratchPad_0` | refused; stash removed |
  | `utimes` set back | refused; stash removed |
  | `chmod 0` on the temp dir | refused, `<unlistable: Permission denied>`; `prepare-tmp` gone |
  | rename of an old entry | refused; the renamed copy removed |

- **GPU evidence `judge-prepare-e2e-final.json`:**
  - Judge `309341ef`; status `prepared`.
  - I compared the 54 artifacts with the trial-25 ledger row myself: all identical.
  - `prepare-tmp` gone; no new MPSGraph entries.
- **Suites, re-run by me:**

  | suite | result |
  |---|---|
  | `test_prepare_sandbox` | 37/37 |
  | `test_prepare_step` | 26/26 |
  | `test_admission_tier` | 108/108 |
  | `test_optin_tier` | 49/49 |

**R3 (non-blocking): a refused trial can still leave data in an entry that existed before it.**
- Changed pre-existing entries are refused but not removed.
- **Probe:** the stub ran `setxattr("<mps>/mpsgraph-0-old", "user.stash", …)`.
  - The trial was refused ("changed the MPSGraph scratch directory").
  - The xattr `carried-in-xattr` stayed on the old directory.
- The same applies to rewriting a pre-existing file or swapping an entry for a back-dated symlink.
- **Why it matters:** the next trial takes this state as its starting snapshot, and its runs can read it, because
  `/private/var/folders` is not read-denied. So a candidate could plant data in one trial and read it in the next, at
  the cost of a refused trial whose ledger reason is conspicuous.
- **Fix:** remove the top-level entry of *every* changed path, not just the new ones. The entries in this directory are
  the scratch of processes that have already exited, so removing them is safe.
- **Process step until then:** after any refusal for "changed the MPSGraph scratch directory", the manager clears that
  directory before the next trial.
- The same two-trial pattern is already easier through the runs' own mtime-only scrub (`runner.py:67`, owner-side), so
  this does not block.

**R4 (nit): pure deletions of pre-existing entries also refuse the trial.**
- macOS cleans old files out of the temp directory on its own (`dirhelper`). If that happens during a prepare, an honest
  trial is refused.
- A deletion cannot carry data, so the diff could ignore paths that exist only in the snapshot taken before the prepare.
