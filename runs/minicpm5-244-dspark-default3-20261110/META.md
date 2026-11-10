# run: minicpm5-244-dspark-default3

- branch:      agent/minicpm5-244-dspark-default-3
- base:        a3af443b3e30876e416b57eaf793b335208731c4 (before #281 merged)
- head:        d102cc8764654772d6ee4654f082cd4532948925 — the commit every
  measurement below was drawn at. The branch was afterwards rebased onto main
  with #281 merged, which renamed that commit to 0fac0594. `git diff d102cc87
  <tip> -- enginetailor/ orchestrate/ targets/` is empty, so the runtime source
  the gate certified is byte-identical to the branch tip; the rebase brought in
  documentation only.
- archived-at: 2026-11-10T08:55:00Z
- worktree:    /Users/haiyan-mini/src/EngineTailor/minicpm-244-b
- issue:       #244 (MiniCPM5-2B / M4 agent workload), PR #284
- evidence:    devlocal/minicpm5-244-default3/ (untracked per AGENTS.md; not copied into the archive)

## Target and environment

- Model: MiniCPM5-2B BF16, revision f97400052a43d642bbc6e9975e2397e3ae6a6b52
- Drafter: openbmb/MiniCPM5-2B-DSpark, revision 114a20fdbf53220712c7fbdd7dccddbf1dedebb4,
  647558522 bytes, SHA256 ae9ff4a8c944e2f88f266cc9452f6b8908a6d2bfce57cd4cf12cfb5cb979bc97
- Device: one Apple M4, 17179869184 B unified memory
- Interpreter: devlocal/minicpm5-244-profile/venv — Python 3.14.3, mlx 0.31.2,
  mlx-lm 0.31.3. Required: the DSpark path reads KVCache.state, whose arity
  differs in mlx-lm 0.32.0.
- Suite: targets/minicpm5-2b-m4-bf16-agent-v1/agent-suite.json, 16 cases, 433 tokens
- Semantic reference: the re-derived capture from
  runs/minicpm5-244-dspark-admission-20261110/, baseline 6247e326
- Lease: each command acquired ~/.cache/enginetailor/metal-measure.lock itself.
  No lock_run, no second flock. Wrapping a lease-owning command inverts the
  canonical sorted acquisition order and deadlocks; see
  recipes/device-lease-wrapper-inverts-lock-order.md.

## Status

GATE PASS, CONTROL PASS and the 16-case semantic review PASS at the exact tip,
with all sixteen answers byte-identical to the baseline. The change moves the
default proposal count from seven to three; the DSpark default itself remains
OFF. No gate or control criterion was altered. One defect in the gate's own
context-boundary check was found by running it and fixed in the same branch.
