---
run: qwen-image21-round35-1328-20261110
issue: 463
originating_issue: 282
round: 97 (worktree archive)
kind: worktree archive (archive-only; incomplete measurement, no source change)
device_runs: 0
base: 3e5bf676
date: 2026-11-17
source_worktree: /Users/haiyan-mini/src/EngineTailor/bounded-direction-35-646d69990b74
source_head: 553cd5d7 (ancestor of origin/main)
---

# META — round-35 1328² half archived from its worktree

## What was on disk

- `ROUND35-IN-PROGRESS.md` (handoff note; runner had been killed, no live process).
- `experiments/qwen-image21-round35-1328-20261110/` — 5 files: PLAN, the
  partially filled RESULT (W/A1/B1/B2 measured, A2 missing), analyze/run/timeline
  scripts.
- `runs/qwen-image21-round35-1328-20261110/` — unfilled RESULT skeleton + META.

No tracked source was modified; the branch is an ancestor of `origin/main`.

## Disposition

- Tracked: this archive `RESULT.md` and `META.md`.
- Local archive: `evidence/experiment/`, `evidence/original-runs/`,
  `evidence/ROUND35-IN-PROGRESS.md`, plus `SHA256SUMS` (8 files, 64 KiB).
- The sibling 1024² half already has its own merged archive
  (`runs/qwen-image21-round35-kv-1024-20261110/`, STOP at the 1% value gate).
- Worktree removed after the archive commits were pushed; branch kept.
