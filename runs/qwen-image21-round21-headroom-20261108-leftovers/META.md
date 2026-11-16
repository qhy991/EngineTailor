---
run: qwen-image21-round21-headroom-20261108-leftovers
issue: 463
originating_issue: 228
round: 97 (worktree archive)
kind: worktree archive (supporting data for an already-archived run)
device_runs: 0
base: 3e5bf676
date: 2026-11-17
source_worktree: /Users/haiyan-mini/src/EngineTailor/profile-encode-reuse-35b9ecf2fc62
source_head: 25cc37ac (ancestor of origin/main)
---

# META — round-21 supporting data archived

## What was on disk

Three untracked files only: `hit_rate.json`, `hitrate_analysis.py`, and a local
`run_round21.py` variant (223-line diff from main's copy). The canonical run
record was already on `main`:

- `runs/qwen-image21-round21-headroom-20261108/`
- `experiments/qwen-image21-round21-headroom-20261108/`

No tracked source modification; HEAD is an ancestor of `origin/main`.

## Disposition

- Tracked: this archive `RESULT.md` and `META.md`.
- Local archive: the three files + `run_round21-vs-main.diff` + `SHA256SUMS`
  (44 KiB).
- Worktree removed after the archive commits were pushed; branch kept.
