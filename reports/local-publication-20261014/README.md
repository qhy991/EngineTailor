# Local working-copy publication — 2026-10-14

Source, documentation and bounded experiment records are included in this snapshot.
Raw Metal trace bundles and tensor dumps listed in LOCAL-ARTIFACTS.json remain
on the original host; this manifest records byte counts and SHA-256, not a
remote backup or replay guarantee. Process lock/PID files are transient.
Existing experiment verdicts retain their scope; publication is not hardware
qualification and does not promote archived candidates into accepted runtime.

## Publication and merge

- Local history before the snapshot: `897a6304d`; retained backup branch:
  `backup/local-main-before-publication-20261014`.
- Local snapshot: `3fe6ec0376535034f5d49188e50fb41390113261`.
- Remote main merged into the publication:
  `9135b68296d8ab7ff6be74827b384791c60c2235`.
- Both histories are preserved by a merge, with no rebase or force push.
- 6,274 raw files (13,919,962,531 bytes) remain local. See LOCAL-ARTIFACTS.json.
- 37 embedded experiment checkouts have 33 unique source archives. See
  EMBEDDED-CHECKOUTS.json for commit IDs, archive hashes and `.task-base` bytes.
  Every embedded checkout had a clean tracked tree. They are archives, not
  submodules or live qualified runtime selections.
- The local version of the engine design review is retained separately as
  engine-design-workflow-review-local.md; the main report retains the remote review.

The merge keeps campaign-clock adoption, bounded executor permissions, progress
stop rules, submission preflight, planning/feedback interfaces, multi-mode review,
absolute qualification deadlines and atomic cancellation receipts. Qualification
cleanup also captures descendant process groups so detached lock-run adapters
cannot retain device locks after cancellation. Timeout metadata is preserved.
Discovery trees were regenerated from the canonical skills.

## Validation

CPU-only checks; no model run, GPU optimization or hardware requalification was
launched for publication.

- First targeted suite: 264 passed, 4 skipped, 37 subtests passed. Its two
  failures were corrected (timeout metadata and the optional SDK test double).
- Additional campaign suite: 156 passed, 45 subtests passed. The one stale
  dispatch test double was updated for the trusted gate-source argument.
- Combined progress/environment/target-delivery rerun: 149 passed; the remaining
  detached-process cleanup failure was fixed and verified in a focused suite:
  10 passed, covering timeout, SIGTERM, SIGINT and SIGHUP with same-group and
  detached descendants, plus handler restoration and device-lock release.
- Skill projection check and generated run-index check passed.
- Reviewed base projection inventory, CPU smoke and synthetic substrate passed
  using the Xcode compiler/SDK and the parent workspace Python environment.
- 22,793 new blobs inspected: none exceeds 100 MiB (largest: 36,762,759 bytes).
  Source archives contain 11,286 files with no high-confidence credential match.

The four skipped tests require the optional pinned Humanize SDK. Historical
experiment records retain their original qualification scope and failure status.
