# run: minicpm5-244-dspark-admission

- branch:      agent/minicpm5-244-dspark-admission
- base:        5cc71a578c60221e9f8af6e28366601540fabc1f
- head:        5cc71a578c60221e9f8af6e28366601540fabc1f (read-only; no runtime source changed)
- archived-at: 2026-11-10T04:35:00Z
- worktree:    /Users/haiyan-mini/src/EngineTailor/minicpm-244
- issue:       #244 (MiniCPM5-2B / M4 agent workload, DSpark admission at 7 proposals)
- evidence:    devlocal/minicpm5-244-dspark-admission/ (untracked per AGENTS.md; not copied into the archive)

## Target and environment

- Model: MiniCPM5-2B BF16, revision f97400052a43d642bbc6e9975e2397e3ae6a6b52
- Drafter: openbmb/MiniCPM5-2B-DSpark, revision 114a20fdbf53220712c7fbdd7dccddbf1dedebb4,
  647558522 bytes, SHA256 ae9ff4a8c944e2f88f266cc9452f6b8908a6d2bfce57cd4cf12cfb5cb979bc97
- Device: one Apple M4, 17179869184 B unified memory, macOS 27.0.1
- Interpreter: devlocal/minicpm5-244-profile/venv — Python 3.14.3, mlx 0.31.2,
  mlx-lm 0.31.3. Required: the DSpark path reads KVCache.state, whose arity
  differs in mlx-lm 0.32.0, where this gate crashed in an earlier session.
- Suite: targets/minicpm5-2b-m4-bf16-agent-v1/agent-suite.json, 16 cases, 433 tokens
- Locks: both /tmp/enginetailor-metal.lock and ~/.cache/enginetailor/metal-measure.lock
  held for the gate draw, the control draw and the semantic attempt

## Status

GATE PASS and CONTROL PASS on the exact tip; the 16-case semantic review did
not run. Admission is incomplete and the DSpark default remains OFF at seven
proposals. No runtime source was modified and no gate or control criterion was
touched.

The semantic blocker is a provenance break in the frozen original reference,
not a model or suite problem: the recorded producing commit
6247e326454e347f594ace9e0d3c2f1008d2ff4e does not resolve in this repository,
so semantic_compare.commit_pin rejects it before collection starts. A second
break waits behind it (the recorded snapshot path moved from ~/Downloads to
~/.cache, and frozen_reference compares the whole snapshot dict including
path). Every content binding of the frozen reference verifies intact, which is
recorded in RESULT.md section 4 because it decides how expensive the fix is.

Two options are stated for the owner and neither is taken in this round:
re-capture the reference, or admit on the numeric gate alone with the semantic
review recorded as outstanding.

## Memory accounting

Swapouts moved 28,656,853 -> 28,818,441 across the two draws, a delta of
161,588 pages. This does not void the result: the gate's verdict is
teacher-forced greedy token agreement, which is deterministic and independent
of wall time or page pressure. The latency samples carried in the receipt are
explicitly out of scope for speed by the receipt's own
generation_latency_scope field, and no speed number is claimed from this run.

Before the draws: free 0.18 GiB with ~6.84 GiB reclaimable, stored_compressed
1.07 GiB. After: free 9.95 GiB, stored_compressed 0.48 GiB.

Files: RESULT.md (this run's report) and this file. Raw receipts stay in the
worktree under devlocal/minicpm5-244-dspark-admission/ per AGENTS.md.
