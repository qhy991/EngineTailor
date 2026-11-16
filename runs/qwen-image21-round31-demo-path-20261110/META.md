---
run: qwen-image21-round31-demo-path-20261110
issue: 463
originating_issue: 261
round: 97 (worktree archive)
kind: worktree archive (completed suite, conclusion never written)
device_runs: 23 sealed draws (2026-11-10; not re-run here)
base: 3e5bf676
date: 2026-11-17
source_worktree: /Users/haiyan-mini/src/EngineTailor/keep-continuation-d1863d2d688d
source_head: 4a1cdda6 (ancestor of origin/main)
---

# META — round-31 zero-config demo path archived

## What was on disk

- `experiments/qwen-image21-round31-demo-path-20261110/` — 76 files, 25 MiB:
  PLAN, unfilled RESULT skeleton, RESUME note, `run_round31.py`,
  `analyze_round31.py`, `timeline_round31.py`, `suite.log`, and 23
  `arms/*/draw-seed*/{receipt.json,run.log,image.ppm}` draws.
- `runs/qwen-image21-round31-demo-path-20261110/` — META only (no RESULT).

The suite had reached `ALLDONE`; no process referenced the tree at archive time.
No tracked source was modified; HEAD is an ancestor of `origin/main`.

## Disposition

- Tracked: archive `RESULT.md` and this `META.md`.
- Local archive: `evidence/` (79 files, 25 MiB) plus `SHA256SUMS`.
- The analysis script had a formatting bug that blocked the pairing section; a
  temporary 2-line fix produced `analysis-recovered.txt` (patch preserved).
  The original script and RESULT skeleton are archived unchanged.
- The completed KEEP record for this round is the sibling resident-form line:
  `runs/qwen-image21-round31-demo-loop-20261110/`.
- Worktree removed after the archive commits were pushed; branch kept.
