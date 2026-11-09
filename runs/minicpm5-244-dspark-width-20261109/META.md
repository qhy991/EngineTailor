# run: minicpm5-244-dspark-width
- branch:      agent/minicpm5-244-profile
- base:        5353a28bbb2845376ce3920a9b86432975789520
- head:        5353a28bbb2845376ce3920a9b86432975789520 (read-only; no runtime source changed)
- archived-at: 2026-11-09T12:40:00Z
- worktree:    /Users/haiyan-mini/src/EngineTailor/minicpm-244
- issue:       #244 (round 26, MiniCPM5-2B / M4 agent workload)
- evidence:    devlocal/minicpm5-244-profile/ (untracked per AGENTS.md; not copied into the archive)
- transient:   0 runtime-cache/process-id files

## Target and environment

- Model: MiniCPM5-2B BF16, revision f97400052a43d642bbc6e9975e2397e3ae6a6b52
- Drafter: openbmb/MiniCPM5-2B-DSpark, revision 114a20fdbf53220712c7fbdd7dccddbf1dedebb4,
  647558522 bytes, SHA256 ae9ff4a8c944e2f88f266cc9452f6b8908a6d2bfce57cd4cf12cfb5cb979bc97
- Device: one Apple M4, 16 GiB unified memory, idle and exclusive
- Suite: targets/minicpm5-2b-m4-bf16-agent-v1/agent-suite.json, 16 cases
- Interpreter: devlocal/minicpm5-244-profile/venv, built from
  environments/requirements-mac.lock; `orchestrate.target_minicpm check` PASS
- Locks: every device stage ran under orchestrate.lock_run holding both
  /tmp/enginetailor-metal.lock and ~/.cache/enginetailor/metal-measure.lock

## Status

Read-only measurement nomination. No registered gate, control or benchmark was
drawn; no runtime source was modified; the DSpark default remains OFF at seven
proposals. The width arms were measured through a devlocal reimplementation of
the generate loop because `DSparkEngine` rejects `block_size != 7`; that copy is
validated only by reproducing the shipped arm's acceptance (2.063 per round) to
three decimals.

## Memory accounting

Swapouts delta 0 across all 64 arm-repeats of the 8-repeat timing run, in both
int8 configurations (22,811,017 before and after). One earlier paired run
swapped (+3,768,310) and is reported in RESULT.md as a recorded contamination
rather than discarded.

Files: RESULT.md (this run's report) and this file. Raw measurements stay in the
worktree under devlocal/minicpm5-244-profile/ per AGENTS.md.
