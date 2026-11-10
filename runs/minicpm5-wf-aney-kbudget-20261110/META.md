# run: minicpm5-wf-aney-kbudget

- branch:      agent/minicpm5-252-kbudget-archive
- base:        c30fee016a3d895e1bbeae96d1aa0316ed28c878
- head:        c30fee016a3d895e1bbeae96d1aa0316ed28c878 (read-only; no runtime source changed)
- archived-at: 2026-11-10T00:00:00Z
- worktree:    /Users/haiyan-mini/src/EngineTailor/minicpm-244
- issue:       #252 (rounds 29-31, MiniCPM5-2B / M4 agent workload)
- evidence:    devlocal/minicpm5-252-ane-fp16/ (untracked per AGENTS.md; not copied into the archive)
- transient:   0 runtime-cache/process-id files

## Target and environment

- Model: MiniCPM5-2B BF16, revision f97400052a43d642bbc6e9975e2397e3ae6a6b52
- Device: one Apple M4, 16 GiB unified memory, idle and exclusive
- Suite: targets/minicpm5-2b-m4-bf16-agent-v1/agent-suite.json, 16 cases,
  433 oracle tokens (en 262, zh 171)
- Toolchain: MLX 0.32.3, coremltools 9.0, NumPy 2.5.4
- Interpreter: /Users/haiyan-mini/Agent4Kernel/clef-m4-ane-env
- Run root: /Users/haiyan-mini/Agent4Kernel/et-arm-residency
- ANE programs: compiled Core ML .mlmodelc reused in place from the existing
  program cache; fp16 75,517,159 bytes/layer, int8 per-channel symmetric
  37,802,092 bytes/layer. Not copied, per AGENTS.md.
- Probe helpers (`probe_common`) reused in place from
  runs/minicpm5-wf-probe-1/evidence/scripts
- Locks: every device stage ran under orchestrate.lock_run holding both
  /tmp/enginetailor-metal.lock and ~/.cache/enginetailor/metal-measure.lock

## Geometry

42 layers, hidden 2048, intermediate 6144, PAD 1024, SPLIT 1024, FLOOR 1025.
`OVER_BUDGET = {1, 7, 8, 40, 41}` — probe-8's numerically saturating layers,
excluded from every K budget, which is why the budgets top out at K=37.

## Status

Read-only measurement nomination. No registered gate, `gate_dspark`, control or
benchmark was drawn as an acceptance; no runtime source was modified; the ANE
wavefront default remains off. K=32 is a recommendation awaiting the owner's
decision, not a shipped value.

The `gate` figures in RESULT.md §3 come from the registered scorer
(`enginetailor.models.minicpm.gate.score`) called inside the measurement
harness so that both scales come from one run. They compare arms; they are not
an acceptance draw.

## Memory accounting

Swapout guard sampled 30 times per timing run. Growth is 0 in every run
reported as `MEASURED` (K=20, 24 ×2, 28, 32 ×2, 34). K=37 voided at 9012 pages
and is reported as `VOID_SWAPOUTS` rather than discarded. The noise harness
independently shows K=37 paging during program load (+2924 pages between
`pages_boot` and `pages_after_programs`) while every smaller budget is
identical at all three checkpoints.

## Corrections carried in this archive

Two errors made by this agent during the round are recorded in RESULT.md rather
than quietly fixed:

1. The first CPU-vs-ANE census reported 0 CPU failures because its pass test
   was `corr < 0.99` with no finiteness check, and `nan < 0.99` is False. The
   recount with finiteness tested first is §6. The receipt's `summary` block was
   recomputed from its own rows and keeps the original as `summary_original`.
2. A claim that K=37's paging was intermittent, based on one noise run, was
   withdrawn after checking `pages_after_programs` in that same run.

Files: RESULT.md (this run's report) and this file. Raw measurements stay in the
worktree under devlocal/minicpm5-252-ane-fp16/ per AGENTS.md.
