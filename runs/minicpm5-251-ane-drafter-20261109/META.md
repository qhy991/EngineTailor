# run: minicpm5-251-ane-drafter
- branch:      agent/ane-drafter-explore-78babb28a8d8
- base:        ed4f067 (runs: #244 round 26 tip)
- head:        read-only estimate; no runtime source changed
- archived-at: 2026-11-09T15:45:00Z
- worktree:    /Users/haiyan-mini/src/EngineTailor/ane-drafter-explore-78babb28a8d8
- issue:       #251 (round 28, MiniCPM5-2B / M4 agent workload, ANE-drafter estimate)
- evidence:    analysis over round-26 registered artifacts; no new device runs
- transient:   0

## Target and environment

- Model: MiniCPM5-2B BF16, revision f97400052a43d642bbc6e9975e2397e3ae6a6b52
- Drafter: openbmb/MiniCPM5-2B-DSpark, revision 114a20fdbf53220712c7fbdd7dccddbf1dedebb4,
  647558522 bytes, SHA256 ae9ff4a8c944e2f88f266cc9452f6b8908a6d2bfce57cd4cf12cfb5cb979bc97
- Device: one Apple M4, 16 GiB unified memory (no device stage run this round)
- Suite: targets/minicpm5-2b-m4-bf16-agent-v1/agent-suite.json, 16 cases

## Data provenance

- Per-case draft/verify splits: re-derived from round-26 registered comparison
  artifacts `devlocal/minicpm5-244-profile/results/dspark/{run1,run2-int8off}/comparison.json`
  (80 ON rows each; medians over 5 paired repeats per case). The source runs
  satisfy the round-26 protocol: ABBA arm alternation, both Metal locks held,
  vm_stat sampled per arm-repeat, Swapouts delta 0.
- ANE rate curve: runs/qwen-image21-round25-ane-attn-20261109/RESULT.md §6a
  (35 MB → 6.13, 82 MB → 5.36, 151 MB → 3.85 TMAC/s); extrapolation model and
  its risk stated in RESULT.md §2a.
- Dependency-chain finding: static reading of
  enginetailor/models/minicpm/dspark.py and engine.py (line citations in
  RESULT.md §3).

## Status

Estimate-only STOP. No new measurements, no model conversion, no runtime source
change; the DSpark default remains OFF at seven proposals. The verdict rests on
a structural dependency finding (zero overlap window) plus a bounded serial-swap
estimate (+4.4 optimistic / +1.8 neutral / <=0 pessimistic request points over
-16.30%, below the 5% bar).

Files: RESULT.md (this run's report) and this file.
