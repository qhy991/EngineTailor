# run: minicpm5-275-ane-drafter-probes
- branch:      agent/drafter-probes-0617bf7c7095
- base:        895c4123a7fedfd2ad80d5409b9df2039560914f
- head:        (see PR)
- archived-at: 2026-11-10T11:00:00+08:00
- worktree:    /Users/haiyan-mini/src/EngineTailor/drafter-probes-0617bf7c7095
- issue:       #275 (round 34, closes the measurement gap left by #251 round 28)
- evidence:    receipts/*.json + scripts/ (this dir); raw logs and .mlpackage
               cache stay in the worktree devlocal/ per AGENTS.md
- transient:   0 runtime-cache/process-id files

## Target and environment

- Model: MiniCPM5-2B BF16 @f97400052a43d642bbc6e9975e2397e3ae6a6b52 (lm_head only)
- Drafter: openbmb/MiniCPM5-2B-DSpark @114a20fdbf53220712c7fbdd7dccddbf1dedebb4
- Device: one Apple M4, 16 GiB, macOS 27.0.1, idle-ish (shared host; one other
  measurement lane queued on the same locks during part of the run)
- Interpreter: /Users/haiyan-mini/Agent4Kernel/ane-explore-m4-20261016/venv
  (coremltools 9.0, numpy 2.4.6, mlx 0.32.3)
- Locks: every device stage ran under orchestrate.lock_run holding both
  /tmp/enginetailor-metal.lock and ~/.cache/enginetailor/metal-measure.lock
- Memory: stored_compressed precheck <4 GiB before each run; one run (mlp-L0
  re-run) started at 7.5 GiB under the parallel lane's residue and finished at
  2.3 GiB; its number (1.289 ms) matches L1-L4 measured at 2.3 GiB, no
  contamination signature.

## Status

Probe-only round. No runtime source modified; no gate drawn (nothing to gate);
DSpark default remains OFF. RESULT.md carries the verdict (MEASURED_STOP).

Files: RESULT.md, META.md, scripts/ (probe_one.py, round_sim.py, synthesize.py),
receipts/ (16 probe JSON + round_sim.json).
