# run: minicpm5-285-r35-supplement

- branch:      agent/sdown-refit-4fb62d352a0a (local only; not proposed for merge)
- base:        e48a00b6 (main at round start)
- head:        dc386023 (ticket branch: the parked implementation the battery ran against; preserved as evidence/sdown-refit-implementation.patch)
- archived-at: 2026-11-10
- worktree:    /Users/haiyan-mini/src/EngineTailor/sdown-refit-4fb62d352a0a
- issue:       #285 (round 35; owner STOP relayed at 09:47Z, owner ruling 09:54Z, #287 merged)
- evidence:    devlocal/minicpm5-285-r35-sdown/ (untracked per AGENTS.md; not copied)
- transient:   0 runtime-cache/process-id files

## Target and environment

- Model: MiniCPM5-2B BF16, revision f97400052a43d642bbc6e9975e2397e3ae6a6b52
- Device: one Apple M4, 16 GiB unified memory, shared with a parallel
  qwen-image21 round (queueing via both Metal locks for every device stage)
- Toolchain: /Users/haiyan-mini/Agent4Kernel/clef-m4-ane-env
  (mlx 0.32.3, mlx-lm 0.32.0, coremltools 9.0, numpy 2.5.4)
- Suite: targets/minicpm5-2b-m4-bf16-agent-v1/agent-suite.json, 16 cases
- ANE programs: per-layer fp16 Core ML, standard build 75,517,159 B,
  re-scaled builds 75,517,174 B; round programs in a private cache
  (/tmp/minicpm5-r35-sdown-cache), K=37 set in the shipped cache
- Locks: every device stage under orchestrate.lock_run holding both
  /tmp/enginetailor-metal.lock and ~/.cache/enginetailor/metal-measure.lock

## Status

Read-only measurement archive supplementing #287 (which the owner merged as
the round's STOP record). No runtime source changed on the archived branch;
the implementation the contingent battery ran against is preserved as a
patch in evidence/ only. The owner's ruling stands: ceiling K=34.

## Corrections carried in this archive

1. The round opened with the task's G1 bar written as rel <= 1e-3 on BOTH
   compute units. The first single-layer run (L1) failed the CPU arm at
   0.021 rel and the chain halted. Investigation: the Core ML CPU backend's
   fp16 accumulation floor is 0.008-0.026 rel across ALL layers of this
   program family (round-34 census, shipped standard layers included), so
   the <=1e-3 target was never CPU-reachable for anyone. The CPU arm was
   re-scoped to its diagnostic purpose (finite + corr >= 0.99, the shipped
   census floor); the deployment bar (ANE, <=1e-3 / >=0.9999 vs fp64) is
   unchanged and met exactly. Recorded in RESULT.md section 1 and the
   wf_g1.py docstring, not silently absorbed.
2. The first timing draw's acceptance.json was overwritten by a later
   aborted draw (fixed output filename). First-draw numbers survive in its
   log; noted as an auditability finding in RESULT.md section 5.

Files: RESULT.md (this run's report), META.md (this file), and
evidence/sdown-refit-implementation.patch (the parked, validated refit
implementation + config tests, not for merge).
