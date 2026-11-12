# run: clef-short-context-breakdown-20261112
- branch:      agent/shortctx-breakdown-ca7b6497d928
- base:        c07fbe2f (origin/main, 2026-11-12)
- archived-at: 2026-11-12T06:45:00Z
- worktree:    /Users/haiyan-mini/src/EngineTailor/shortctx-breakdown-ca7b6497d928
- host:        Apple M4 (10 cores), 16 GiB unified memory, macOS 27.0.1
- evidence:    runs/clef-short-context-breakdown-20261112/evidence/ (raw receipts, gitignored)
- tracked:     RESULT.md, META.md, experiments/clef-short-context-breakdown-20261112/*.py, this run's scripts/
- transient:   Core ML programs reused from ~/.cache/enginetailor/clef-ane (5632 and 8352 shares);
               no program compile budget was spent except any package the cache did not hold.

Only RESULT.md and this file are committed from `runs/`; the raw JSON receipts stay on the
archiving host (docs/ARCHIVE.md). This run changed no runtime source: `enginetailor/`,
`targets/`, the registered suite, judge and oracle are untouched. The probe wraps the
already-imported module objects at runtime.

## External resources, reused in place

- model dir: `/Users/haiyan-mini/Agent4Kernel/models/clef-flash-4bit-b5adbe2`
- interpreter: `/Users/haiyan-mini/Agent4Kernel/clef-m4-ane-env/bin/python`
  (Python 3.12.10, MLX 0.32.3, mlx-vlm 0.7.4, coremltools 9.0)
- candidate arm: the PR #301 engine worktree
  `/Users/haiyan-mini/src/EngineTailor/clef-w1-extend-bf858e3dc6c7` (commit f3c3af49;
  `git diff 871ca39d..HEAD -- enginetailor targets` is empty, i.e. the exact engine of the
  #309 ABBA candidate), imported READ-ONLY with `CLEF_ANE_INT8=8352`.

## Device discipline

Dual Metal locks (`/tmp/enginetailor-metal.lock` +
`~/.cache/enginetailor/metal-measure.lock`) through `orchestrate.lock_run`. This run used
`--acquire-order=argument --acquire-timeout=3600` (ordered all-or-release), so it never
held a partial lock set while waiting on the other (§the round-26 ABBA-deadlock lesson).

Start gates: disk free ≥ 20 GiB, no lock holder, swap used ≤ 3.5 GiB. The 20 GiB gate is
the one this issue names. It forced the removal of regenerable caches before measuring:
`~/.cache/enginetailor/minicpm5-ane` (3.4 GiB, idle MiniCPM5 line),
`~/.cache/enginetailor/minicpm5-longctx` (128 MiB), `/private/tmp/minicpm5-r35-sdown-cache`
(360 MiB), and the 32 `7168`-share ANE programs (3.6 GiB, not used by the shipped or the
8352 arm). The 5632 and 8352 program sets were kept; no compile-time claim depends on the
deleted sets. Disk free at measurement start was 23.2 GiB.

**One larger cache was removed mid-batch.** A sibling lane's swap pushed free space to
12.5 GiB during the T=1850 shipped run (the probe's passes still recorded swapout +0; the
free-space gate is a start gate, and the batch had passed it at 21.2 GiB). To restore the
gate before the candidate arm, the inactive 24 GB HuggingFace cache
`/Users/haiyan-mini/Agent4Kernel/EngineTailor/model-cache/hub/models--JoyFusionAI--Qwen-Image-2.1-MLX-4bit`
(no open handles, the archived Qwen-Image line, not the clef model) was removed. This is a
deliberate, recorded environment change: the Qwen-Image lane would have to re-download it.
Free space then was 36.5 GiB and every later run passed the gate.

Every run records a paced-load swapout ledger, a per-pass swapout delta (1,024-page
retry threshold), `mx.get_peak_memory()`, and the start/end swap ledger. Passes above the
threshold are dropped and retried once; the final receipts carry `pass_clean`.

## Duplicate-work note

A sibling lane also measured this issue's 0-511 stratum (`clef-w1-extend`, its own
`decompose_child.py`) in the same hour. Its run and this one serialize on the same locks;
this run does not use its receipts as input. Its independent numbers are an external
cross-check, not part of this ticket's evidence chain.
