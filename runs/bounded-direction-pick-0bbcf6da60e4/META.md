---
run: bounded-direction-pick-0bbcf6da60e4
issue: 463
originating_issue: 282
round: 97 (worktree archive)
kind: worktree archive (duplicate dispatch; no unique data)
device_runs: 0
base: 3e5bf676
date: 2026-11-17
source_worktree: /Users/haiyan-mini/src/EngineTailor/bounded-direction-pick-0bbcf6da60e4
source_head: fe8627fe (ancestor of origin/main)
---

# META — duplicated round-35 dispatch archived

## What was on disk

- `experiments/qwen-image21-round35-1328-20261110/` — a byte-identical copy of the
  sibling line's 1328² experiment files (5 files).
- `runs/qwen-image21-round35-1328-20261110/META.md` — byte-identical copy.
- `runs/qwen-image21-round35-kv-1024-20261110/` — already tracked on `origin/main`
  (the line's real 1024² result, STOP).

No tracked source was modified; HEAD is an ancestor of `origin/main`.

## Disposition

- Tracked: this archive `RESULT.md` and `META.md`.
- Local archive: the 5 copied experiment files, the identical META copy and
  `SHA256SUMS` (56 KiB).
- The real result is `runs/qwen-image21-round35-kv-1024-20261110/` on `main`.
- Worktree removed after the archive commits were pushed; branch kept.
