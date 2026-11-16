---
run: qwen-image21-round19-prefetch-small-window-20261108-alt-harness
issue: 463
originating_issue: 222
round: 97 (worktree archive)
kind: worktree archive (unmerged alternate harness)
device_runs: 0
base: 3e5bf676
date: 2026-11-17
source_worktree: /Users/haiyan-mini/src/EngineTailor/prefetch-small-window-784f919f2af8
source_head: 08f890da (1 commit ahead of origin/main, no PR)
---

# META — round-19 alternate harness archived

## What was on disk

- One unmerged commit `08f890da` touching 6 files (459 insertions): README,
  `run_all.sh`, `rss_wrapper.py`, `macos_page_cache_eviction_probe.py`, and a
  rewritten `run_round19.py` using a ticket-scoped output dir.
- One uncommitted line: `ppm.unlink(missing_ok=True)` in `run_round19.py`.

This branch is **not** an ancestor of `origin/main`; the shipped round-19
implementation and its RESULT are a different, merged line.

## Disposition

- Tracked: this archive `RESULT.md` and `META.md`.
- Local archive: the 6 harness files under `evidence/alt-harness/`, the commit
  as `0001-...patch`, the one-line fix as `ppm-unlink-uncommitted.diff`, and
  `SHA256SUMS` (8 files, 72 KiB).
- The fix is real (see RESULT) and is **not** applied to main's live runner by
  this archive ticket; it is recorded for a follow-up.
- Worktree removed after the archive commits were pushed; branch kept.
