# run: qwen-image21-text-cache-m4-512-20261105
- branch:      agent/timeline-next-optimization-cb90343f294a
- base:        3adc720cb08804c95dc232fb4ce11ad1600397e3 (main @ #175 dispatch base)
- head:        0adf103132c0933990b72a6568ae9b1e5d6d731d (RESULT-bearing commit; this META-only follow-up records it)
- archived-at: 2026-11-05T15:05:00Z
- worktree:    /Users/haiyan-mini/src/EngineTailor/timeline-next-optimization-cb90343f294a
- evidence:    0 bytes copied into the tracked archive; trace-OFF receipts, the 58 s trace-ON capture (receipt, signpost/GPU XML exports, crosscheck JSON, before/after PNGs), contention snapshots and the fault probe stay in the local experiment `runs/` directories (gitignored) and are cited by local path + SHA-256 in `RESULT.md` §7 and §10
- transient:   0 runtime-cache/process-id files in the tracked archive

Files: `RESULT.md` (STOP conclusion with frozen falsifiers, trace-OFF numbers, same-recorder timeline before/after, mechanism and unmeasured list), `META.md` (this record). The tracked archive is conclusion-only per `docs/ARCHIVE.md`; the reusable apparatus is committed under `experiments/qwen-image21-timeline-m4-20261105/` (candidate monkey patch, rusage-instrumented measure, partial-capture window overrides in crosscheck/render, event-form trace XML exporter, fault probe, contention snapshot). The reusable lesson is `recipes/mlx-first-eval-window-rusage-before-compile` (ANTI). Timeline hardware numbers come from trace-ON runs (`runs/tl-after/`, 58 s partial window; before = #175 `structure-512-trace` exports re-windowed to the same 58 s slice) — trace-ON numbers are analysis-only per the ticket constraint, and the partial window is labelled throughout.
