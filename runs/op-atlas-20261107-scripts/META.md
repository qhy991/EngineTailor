---
run: op-atlas-20261107-scripts
issue: 463
originating_issue: 211
round: 97 (worktree archive)
kind: worktree archive (superseded unmerged implementation)
device_runs: 0
base: 3e5bf676
date: 2026-11-17
source_worktree: /Users/haiyan-mini/src/EngineTailor/op-atlas-slice-4fa8447ce20e
source_head: 0d189289 (ancestor of origin/main)
---

# META — op-atlas unmerged scripts archived

## What was on disk

`experiments/op-atlas-20261107/` untracked: `README.md`, `.gitignore`,
`scripts/measure_atlas.py` (747 lines), `scripts/finalize_atlas.py` (131 lines).
No cells, manifest, logs or receipts. No tracked source modification.

## Relation to main

The shipped vertical slice is `experiments/op-atlas-20261107/` on `main`
(`atlas_probe.py`, 904 lines, plus cells and RESULT, commit `180ee224`). The two
implementations share ~34 non-empty lines; this tree keeps 598 unique lines.
The local scripts never produced a cell, so their data value is zero; their
record is preserved here.

## Disposition

- Tracked: this archive `RESULT.md` and `META.md`.
- Local archive: `evidence/experiment/` (4 files, 56 KiB) + `SHA256SUMS`.
- Worktree removed after the archive commits were pushed; branch kept.
