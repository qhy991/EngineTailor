---
verdict: FAIL
default_on: false
win_bar_met: false
strategic_merge: false
cell: "16"
metric_level: L2
primary_metric: vae_decode_ms
metric_profile_authority: false
gate: NOT_RUN
direction_id: flux-vae-sub10-r3-p0-exact-tip-qualification-r10-v6-source-pin
direction_outcome: TESTED_FAIL
direction_reason_code: VERIFIER_REJECTED
direction_reason: "The immutable setup emitted a nonzero result from a worker-added assertion that expected the pinned v6 watchdog-gap constant to be 1.0 instead of its actual 0.5; the zero-retry contract therefore forbids advancing to monitored authorities."
direction_evidence: "runs/flux1-vae-b200-r3-p0-exact-tip-qualification-r10/qualification-r9/qualification.json;runs/flux1-vae-b200-r3-p0-exact-tip-qualification-r10/qualification-r9/setup/helper-v6-v7.diff"
recipe_outcomes: "ceiling-estimates-expire-when-the-tip-moves=NOT_APPLICABLE;native-fragment-reachability-gates-fuse=NOT_APPLICABLE"
---

# R3 R10 exact-tip FLUX VAE selector qualification

## Outcome

`FAIL / TESTED_FAIL / VERIFIER_REJECTED`.

The immutable source and destination hashes for all seven ecosystem-closure files and all six manager controls matched their pinned values. The file-only diff also proved that the canonical R2 v6 audit helper and R3 v7 helper differ only at `MAX_WATCHDOG_POLL_GAP_SECONDS`, from `0.5` to `0.75`.

Immediately afterward, a worker-added validation assertion returned nonzero because it incorrectly encoded the old constant as `1.0`. The task says the first red must finalize `FAIL` with zero retry, so the assertion was not corrected or rerun and the monitor/watchdog and all later authorities were not started.

## Authority accounting

- Immutable task base / HEAD: `1e497ab21b1f64cd4f4112d7708c5540aecccade`.
- Lease: physical GPU 3; `CUDA_VISIBLE_DEVICES=3`.
- Monitor / watchdog starts: 0.
- Formal CUDA children: 0.
- Smoke runs: 0.
- Focused test runs: 0.
- Accepted gate runs: 0.
- Negative-control runs: 0.
- Rollback gate runs: 0.
- Literal benchmark runs: 0.
- Selector-profile launcher runs: 0.
- Metric before / after: not measured; no metric or profile authority.
- Source/default authority: none.
- Product, test, recipe, intake, environment, and package edits: none.
- Source commits: none; HEAD remains at the dispatch base.

The complete machine-readable failure receipt is in `runs/flux1-vae-b200-r3-p0-exact-tip-qualification-r10/qualification-r9/qualification.json`; the byte-level comparison is preserved beside it under `setup/helper-v6-v7.diff`.

## Recipes

- `ceiling-estimates-expire-when-the-tip-moves`: `NOT_APPLICABLE`; this source-neutral qualification stopped before any metric authority or tip comparison.
- `native-fragment-reachability-gates-fuse`: `NOT_APPLICABLE`; this task did not assess or implement a fusion direction.
- Drafts: none; the result is a procedural setup failure, not a generalizable optimization lesson.

## Reopen condition

Dispatch a fresh, newly rooted zero-retry qualification and validate the pinned v6-to-v7 change against the actual canonical old value `0.5` before launching the literal monitor sequence. This attempt cannot be resumed or retried.

## Cost

Started `2026-08-09T23:58:17Z`; fail-closed at `2026-08-10T00:02:09Z`. Candidates tried: 0. Gate runs: 0.

TASK-DONE flux1-vae-b200-r3-p0-exact-tip-qualification-r10
