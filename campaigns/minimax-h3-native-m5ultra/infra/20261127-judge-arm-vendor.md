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

## Review round 1 (fresh opus reviewer): APPROVE WITH CHANGES → applied

Saved verbatim: `20261127-judge-arm-vendor-REVIEW.md`. Changes applied in the second infra commit:
1. **Symlinks refused** (required 1). `refuse_vendor_symlinks(checkout)` runs before any build. It refuses a
   candidate if `vendor/h3c`, any path component above it, or any entry below it is a symlink. Without it, the
   now-reachable candidate arm could build bytes that are not in the commit, because `source_digest` and `copytree`
   follow symlinks. The real vendor trees (main, `75ca31cf`) contain 0 symlinks.
2. **Extra refusals** (recommended):
   - the baseline binary must equal the pinned `baseline_binary_sha256` (`8040a0c6…`, new config key);
   - the candidate and baseline compilers must be equal.
3. **Self-describing rows** (recommended): each ledger row and receipt now carries `judge_sha256` (the running judge
   file) and `config_sha256`. `gate_judge.decide` ignores extra keys.
4. **Tests.** The offline test grew from 9 to **15/15 PASS**: a restore-after-exception case and four symlink cases
   were added.

Not adopted:
- A stubbed CPU test of `submit`. A wrong arm mapping fails at the first `verify` (the warm-up run, about 3 s), so
  the next real trial is a cheap test of it.
- A `sandbox-exec` fence around `h3`. That is an evaluator (`runner.py`) change. **Residual risk for the owner:** this
  is the first time candidate C code runs under the judge outside a worker fence. Candidate diffs are reviewed by
  the `rlar` reviewer and the manager before a trial.

## Review round 2: APPROVE (15/15 re-run)

The reviewer's non-blocking suggestions are applied:
- `JUDGE_SHA256` is computed once at import, so a row names the code that actually ran, not the file on disk;
- `config_sha256` hashes the bytes that were parsed;
- `baseline_binary_sha256` is a required config key.

**Recovery after a compiler update:** the compiler-equality refusal fails closed, and `build()`'s cache never
rebuilds on a compiler change, so every trial will be refused. To recover:
1. Rebuild the baseline with
   `python -m enginetailor.models.minimax_h3.build --out ~/Research/minimax-h3-judge/baseline/build --vendor <baseline tree> --force`.
2. Run the baseline smoke and an A/A.
3. Re-pin `baseline_binary_sha256` and `JUDGE_CONFIG_SHA256` through a new infra record.

## Re-pin and deployment (exact order, review required change 3)

1. Stop the service while its queue is empty. It runs in tmux `owner-minimax-h3-judge-service`.
2. Fast-forward `main` to the infra branch (`dc3eb15a` plus the review commit). Put `~/EngineTailor-internal` on
   `main`.
3. `judge.json`: the previous config is kept as `judge.json.bak-20261127-pre-arm-vendor`.
   - `pins` now name the files in the **control checkout the service actually reads**
     (`~/EngineTailor-internal/…`), with sha256 taken from `git show main:<path>`. The pinned files are:
     - `orchestrate/minimax_h3_judge.py`;
     - every `evaluator_paths` entry except `gate_judge.py` (that file holds the config sha, so pinning it would be
       circular), which includes `build.py`, `runner.py`, `gate.py`, `contracts.py`, `profile_parse.py`,
       `h3-cases.json`, `h3-baseline-capture.json` and the anchors.
   - The two old pins on the owner checkout path are dropped; their bytes are equal (`e391e89e` capture,
     `59d8eacb` pre-change judge).
   - New key `baseline_binary_sha256`.
4. Commit `gate_judge.JUDGE_CONFIG_SHA256` re-pinned **on main only**.
5. CPU check: `gate_judge.py --commit <A/A commit>` must print `no admissible judge verdict`, not `evidence
   unavailable`.
6. Restart the service with the same command and `--until`. Then run the A/A `fast` trial `aa-arm-vendor-fast-1`
   (candidate `507f744e`). Its trial number is the **first trial under the new judge**, and it is recorded below.

**Standing rule while main's `gate_judge.py` differs from the lane's** (review required change 4):
- never merge `main` into `campaign/minimax-h3-native-m5ultra` or into `owner/minimax-h3-native-engine`;
- never dispatch a task based on `main`.

Either would make every candidate carry a non-lane evaluator, and the judge would refuse it. A later owner decision
can re-align the lane, the integration branch and main in one step.

## Past ledger rows

- Trial 1 (A/A, both arms on the baseline sources) is unaffected: the hook gives the same result when the two trees
  are equal.
- Trial 2 stays an `error` row. Its reason now has a documented cause.
- No row is rewritten. `evaluators_sha256` stays comparable, because no evaluator file changed in candidate trees.

## Deployed 2026-11-27T12:40Z — first trial under the new judge = **ledger trial 3**

`aa-arm-vendor-fast-1` (fast, candidate `507f744e` = the baseline sources) ran 12:40:06Z → 12:53:26Z (about 13.3 min):

| cell | candidate median s | baseline median s | change | exact runs |
|---|---:|---:|---:|---:|
| s1-establish | 43.02 | 42.62 | +0.94% | 2/2 |
| s3-intervene | 50.475 | 50.375 | +0.20% | 2/2 |
| s4-water | 95.00 | 96.23 | −1.28% | 2/2 |
| suite | 188.49 | 189.22 | **−0.39%** | all exact |

- Verdict: `SCREENED`.
- Peak footprint: 20.27 GB. Swap growth: −0.04 GB.
- Every cell is inside `noise.cell` (1.5%), and the baseline medians match trial 1 (s1 43.29, s3 51.18, s4 95.67).
- The A/A exercises only the equal-source path. The arm mapping with different sources is first exercised by the next
  candidate trial (`dit-load-prep-c-full-1`).
