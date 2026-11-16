---
run: multi-sa-leg1-baseline
issue: 463
originating_issue: 209
round: 97 (worktree archive)
kind: worktree archive (unfinished experiment + two unmerged commits)
device_runs: 0
base: 3e5bf676
date: 2026-11-17
source_worktree: /Users/haiyan-mini/src/EngineTailor/qwen-dlite-baseline-c7bd1c5fd2cf
source_head: 0facd2ad (2 commits ahead of origin/main, no PR)
---

# META — qwen35-dlite leg-1 baseline archived

## What was on disk

- 2 unmerged commits on `agent/qwen-dlite-baseline-c7bd1c5fd2cf`:
  `e72e0b7f` (draft-body w4g32 quantization, 39 lines) and `0facd2ad`
  (resource-guard README section, 15 lines).
- `runs/multi-sa-leg1-baseline/` untracked: RESULT with `TBD` result sections,
  bench/gate/probes/timeline receipts and scripts (420 KiB).
- `runs/multi-sa-leg1-ab/` ignored by `.gitignore`: 1.7 MiB of bench/canary/
  semantic driver logs and scripts.

No process referenced the tree; the runs in §5 of the RESULT were killed by
supervisors, not left alive.

## Disposition

- Tracked: archive `RESULT.md` (original content + archive note) and `META.md`.
- Local archive: `evidence/baseline/`, `evidence/ab/`, `evidence/patches/`
  (two format-patches + merge-base diff), `SHA256SUMS` (2.2 MiB, 307 files).
- Neither commit is merged or verified; the archive is the only preservation.
  Adoption would need a new task with the registered bench/gate.
- Worktree removed after the archive commits were pushed; branch kept.
