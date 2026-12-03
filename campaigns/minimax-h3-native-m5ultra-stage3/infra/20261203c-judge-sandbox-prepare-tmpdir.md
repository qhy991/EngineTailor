# Infra proposal 2026-12-03c: the sandboxed prepare step needs a writable TMPDIR (+ `request --wait` never returns)

**Status:** owner-authorized 2026-12-03 ("Manager applies, I re-pin"). Applied on `main` after three fresh-opus review rounds
(`20261203c-REVIEW-opus.md`: APPROVE-WITH-NITS ×3, every nit fixed). Judge sha256
`1a60515d35206d9ec4ad7fff25f4828a6c26c9223c0475acd77c411119695376`.
**Applied 2026-12-03T04:43Z:**
- The owner set that sha256 in `judge.json` `pins`; the diff against `judge.json.bak-20261203124354-pre-641c646d` is that one
  line. The new config sha256 is `302d0f719212283ea483c79424f7fab5616c5352db3f50bf9777658691f3bc0e`.
- The owner restarted `serve` (pid 35904, `--until 2026-12-07T03:00:00Z`).
- The manager re-pinned `JUDGE_CONFIG_SHA256` in `gate_judge.py` on `main` only. The lane keeps its copy, per the standing
  rule.
- After the re-pin: all four suites pass, SMOKE PASS, and the gate CLI fails closed on the lane tip (no measured opt-in
  trial).

## Symptom

Every sandboxed tier is refused before any measurement. That covers optin-screen, optin-confirm, admission and milestone, so
**no opt-in candidate can be judged.**
- Ledger trials 26 and 27 (`s3-mgr-knob-core-reuse-4`, `-r2`, lane tip `36eba4e0`, optin-screen) were both refused with
  `NO_RESULT` and "prepare run 1 failed with exit -6".
- `prepare-1.log` reads: `LLVM ERROR: MMapOstream: failed to allocate mmap'd buffer`, after about 2 s with a 17 MB footprint.

## Root cause (reproduced outside the judge, evidence `~/Research/s3mgr-sbx-diag-20261203/`)

1. The sandboxed prepare has never succeeded before.
   - Trial 24 (milestone) ran on 2026-11-28 at 01:06Z, before the stage-2 sandbox existed (commit `7ac0bceb`).
   - Stage 2 judged no trials.
   - The 2026-11-28 sandbox check ran only the **stock baseline's runs**, never a candidate's prepare.
2. `runner.run_cell` sets `TMPDIR=<out>/tmp/` for a sandboxed run, inside its writable output directory.
   `prepare_candidate` does not: the prepare inherits `TMPDIR=/var/folders/…/T/`, which its profile does not let it write.
3. A system framework's in-process LLVM creates `$TMPDIR/payload-XXXXXX.bin`, maps it, and aborts when the create fails.
   Kernel trace: `Sandbox: h3(…) deny(1) file-write-create /private/var/folders/vv/…/T/payload-97cfc2.bin`. That is the only
   write denial. The binary itself never names this file.
4. The cause is not the OS: there has been no macOS update since 2026-11-24 (`softwareupdate --history`).
   It is not the Metal cache (`cachew` variant still fails), not the mach allow-list (`nomach` still fails) and not the NAX
   path (`H3_NAX=0` still fails).

## Fix 1: `prepare_candidate`

When sandboxed, the prepare gets a private `TMPDIR=<trial>/prepare-tmp/`.
- The directory is outside the build tree, so the `h3_prep_*`/`.metallib` artifact rules are unchanged.
- It is added to the profile's writable list.
- The runs cannot read it: it is not in their readable list.
- After each attempt it must be empty again, otherwise the trial is refused.

This is the same arrangement `run_cell` already uses for runs.

## Fix 1b: review 2026-12-03c (folded into the same re-pin)

- **F1, pre-existing: MPSGraph scratch.** The prepare profile could already write the MPSGraph scratch directory, which
  every run can read, and nothing scrubbed it after a prepare.
  - Trials 26/27/28 each left an `mpsgraph-<pid>-…/scratchPad_0` there.
  - Now `_sandbox_leftovers` runs `runner.scrub_mpsgraph_scratch(started)` after every sandboxed attempt, as `run_cell`
    does after every run. Anything but an empty directory refuses the trial.
- **#2: the temp dir is checked without following links.** A temp dir that was removed, or replaced by a symlink, refuses
  the trial as `refused`, not `error`.
- **#3: `prepare-tmp` is removed at the end** (try/finally), so no run can read it whatever `evidence_root` is.
- **#4: `.resolve()` runs on the trial directory before `mkdir`**, never on the new path.
- **#5: the temp dir must lie outside the build tree** (`ValueError`, fail closed).
  - `test_admission_tier.py` now passes a sibling trial dir; it used to pass the build tree itself.
- **#6: refusal messages carry the prepare's exit code.**
- **#8: `request` treats an id whose receipt is kept as a duplicate**, so `--wait` cannot return a stale result.
- **#9: new CPU test `test_prepare_sandbox.py`.** It runs a real `sandbox-exec` with a compiled C stub and a redirected
  MPSGraph scratch.

- **Re-review R1: a full snapshot of the MPSGraph scratch.**
  - The top-level mtime scrub alone missed writes into an older entry and back-dated (`utimes`) entries.
  - Now a recursive `_tree_state` snapshot (including ctime) is taken before attempt 1, and after every attempt the tree
    must equal it once the usual scrub has run.
  - New paths are force-removed, so a refused trial leaves no stash. A modified old entry is refused.
- **Re-review R3/R4 (third round).** Every touched top-level MPSGraph entry is removed whole, so a changed old entry
  cannot keep a nested file or an xattr past the refusal. Deletions are ignored: they carry no data, and macOS may
  prune its temp dir.
- **Re-review R2: an unlistable (chmod 0) temp dir.** It is refused rather than an error, and `_force_remove` makes it
  removable before deleting it.
- **One-time hygiene (no code):** under the GPU lock, the manager removed the 11 empty `mpsgraph-*/scratchPad_0` folders
  that crashed prepares had left in the real MPSGraph scratch (trials 26/27/28 plus diagnostics). The directory now
  holds only empty top-level directories, as the 2026-11-28 sandbox check expects.

Left for the owner's queue, outside this change: `run_cell`'s mtime-based scrub can probably be evaded by a run that
back-dates an entry (`utimes`). That is a pinned evaluator change in `runner.py` (review "Outside this diff").

## Fix 2: `request --wait`

`serve` writes `{"status": "done", **summary(record)}`, and `summary()` contains the trial's own `status` key
(`measured`/`refused`/`error`), which overwrites `"done"`. The client waits for `done`/`rejected`, so it never returns before
its `--timeout`.
- This bug predates stage 3: `summary` already listed `status` at `bef1be30`.
- Observed: the trial-25/26/27 clients were still waiting 12–46 min after their receipts were written.

The fix is on the client side only: any status other than `reserved` is final; exit 0 for `done`/`measured`, 1 otherwise.
The receipt format does not change.

## Verification (patched copy only, in a scratch worktree of `main` `dd15f302`; the pinned file is untouched)

- `test_prepare_sandbox.py` 45/45 (new); `test_prepare_step.py` 26/26; `test_admission_tier.py` 108/108;
  `test_optin_tier.py` 49/49.
- Real GPU, the final patched judge (sha256 `1a60515d…`), `prepare_candidate(sandbox=True)` on a lane-tip build
  (binary `c198358b…`), against the live MPSGraph scratch (~1,500 old entries):
  - status `prepared`; both attempts identical;
  - all 54 artifacts byte-identical to trial 25's unsandboxed prepare;
  - the snapshot check passed, so an honest Metal/MPSGraph prepare changes nothing old;
  - `prepare-tmp` gone afterwards; walls 18.9 s and 18.5 s.
  - Evidence: `~/Research/s3mgr-sbx-diag-20261203/judge-prepare-e2e-final.json`.
- Trial 28 (A1, `fc33cd7a`) was refused the same way after this note was first written: the third instance.
- Diagnostic variant with only `TMPDIR` pointed at a writable directory: exit 0, 54/54 artifacts identical to trial 25.

## Apply sequence (if authorized)

1. Manager: get the fresh-opus review (`20261203c-REVIEW-opus.md`), apply on `main`, commit, then hand the owner the new
   judge sha256.
2. **Owner:**
   - set `pins["/Users/infini-studio/Research/EngineTailor-internal/orchestrate/minimax_h3_judge.py"]` in
     `~/.config/enginetailor/minimax-h3-judge/judge.json` to that sha256;
   - restart `serve` (`--until 2026-12-07T03:00Z`).
3. Manager: re-pin `JUDGE_CONFIG_SHA256` in `gate_judge.py` on `main` only (the lane keeps its copy, per the standing rule),
   rerun the suites, then re-submit the `--core-reuse=4` knob screen as the first sandboxed end-to-end check.
   - Its default-path checks (s1-establish and m4 exact) double as the sandboxed A/A for this change.
