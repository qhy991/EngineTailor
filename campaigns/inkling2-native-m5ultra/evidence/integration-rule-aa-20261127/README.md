# Integration rule A/A replay (manager, 2026-11-27, read-only)

`aa_rule_sim.py` replays the Stage-3/4 integration rule and the proposed v2 guards on every pair of same-tree full judge
trials in `~/Research/inkling2-native-judge-evidence/ledger/trials.jsonl` (9 groups, 26 ordered pairs; 5 groups / 14
pairs from trial 54 on, the current host regime). Output: `aa_rule_sim.json`.

| rule (candidate vs reference R) | unchanged tree fails | tree truly 0.5% faster fails |
|---|---:|---:|
| Stage 3/4: per-length TTFT sum ≤ 1.02 × R, **every cell TPOT ≤ R** | **64%** (all pairs 65%) | **29%** (all 35%) |
| v2 guards: TTFT unchanged, every cell TPOT ≤ **1.010** × R′ | 7% (all 19%) | 0% (all 4%) |
| v2 gain route 1: suite ≤ 0.995 × R′ | passes 0% | passes 50% |
| v2 gain route 2: suite < R′ (+ paired in-process A/B) | passes 50% (A/B must reject) | passes 100% |

Same-tree single-trial suite A/A since trial 54: max |Δ| 0.47%; worst-cell TPOT excess max 1.04%. Older groups (trials
34/38, 36/40/41) drifted up to 1.9% in every cell together — host drift between trials hours apart, which is why v2 needs
an adjacent reference R′.
