---
slug: minicpm-decode-longoffset-int8-scoped
candidate_commit: a3e1038175b379c6901b9d1f429aa9c833463ec7
verdict: ENABLE
gate: PASS
default_on: true
win_bar_met: false
strategic_merge: true
regressions: none
metric_name: equal_cell_tpot_ms_sum
metric_before: 311.3237393389302
metric_after: 298.5282938037797
metric_direction: lower
metric_level: L2
cell: minicpm5-m4-agent-v1
gate_module: enginetailor.models.minicpm.gate_ane
precision: int8_g64
fp8_baseline_attr:
recipe_outcomes: weight-only-w8-scoped-by-m-metal=HELD
direction_id: minicpm-decode-longoffset-int8-scoped
direction_outcome: TESTED_WIN
direction_reason_code: MEASURED_WIN
direction_reason: Fixed long-offset gate33 omitting0,1,11 preserves all six complete answer meanings and the admitted short gate36 selection; exact a3e10381 returns BENCH ADMIT with TPOT HL4.221971513percent p0.0009765625, both cell guards and complete gate/control/rollback/6plus16 quality passing.
direction_evidence: RESULT.md,runs/minicpm-decode-longoffset-int8-scoped/bench/bench-longctx.json,runs/minicpm-decode-longoffset-int8-scoped/timing-summary.json,runs/minicpm-decode-longoffset-int8-scoped/final-v2-gate.log,runs/minicpm-decode-longoffset-int8-scoped/final-v2-control.log,runs/minicpm-decode-longoffset-int8-scoped/longctx-review.json,runs/minicpm-decode-longoffset-int8-scoped/rollback-proof.json,runs/minicpm-decode-longoffset-int8-scoped/semantic/receipt.json,runs/minicpm-decode-longoffset-int8-scoped/semantic-validation.log
direction_reopen_trigger:
summary: Worker ENABLE at a3e10381; TPOT median-sum311.323739 to298.528294ms, pairedHL4.221972percent p0.0009765625,10valid main plus3valid MLX blocks with zero contamination, complete quality PASS; independent supervisor verification pending.
---

Worker **ENABLE nomination**, default ON with `strategic_merge: true`, on
`a3e1038175b379c6901b9d1f429aa9c833463ec7`. The registered benchmark printed **BENCH ADMIT**;
TPOT median-sum is **311.323739339 → 298.528293804 ms**
(**4.110013% lower**). The paired HL gain is
**4.221971513%**, exact one-sided p **0.0009765625**.
No major-WIN label is claimed, so `win_bar_met: false` is intentional.
The integration value is a stable measured decode saving with the admitted short
precision policy retained and an exact BF16 rollback. Independent supervisor
verification/integration is **pending at report creation**, not a worker claim.

The only source change is `enginetailor/models/minicpm/candidate.py`
(38 insertions,2 deletions versus dispatch). Source was committed before all final
receipts and timing; no commit follows the final semantic collection. This report
and every `runs/**` artifact remain untracked/ignored for the orchestrator.

**Authority and preparation.** Read compiled `.task-contract.json` first, then
TASK, AGENTS, CONTRIBUTING, philosophy/architecture, the dated OBJECTIVE amendment,
recipes/history, profiling, engine-design, acceptance and applicable Apple ANE
instructions. This is the bounded worker role on `task/minicpm-decode-longoffset-int8-scoped`.
The ANE T1 fit guidance did not justify an ANE experiment; this trial reuses the
existing MLX GPU int8 implementation. No CUDA/vendor probe, dependency install,
stock-site-package edit, download, oracle/judge/original edit or remote write ran.

The contract is v2 with no legacy warnings or unknown metric/repeat/gate fields.
Target: MiniCPM5-2B BF16 weights revision
`f97400052a43d642bbc6e9975e2397e3ae6a6b52`, one Apple M4 16GiB,
`longctx-v1-b1-ctx8320-o128`, six fixed real-input cells, fresh B1 KV,
greedy128 outputs with EOS ignored. Interpreter is the immutable
`/Users/haiyan-mini/Agent4Kernel/enginetailor-mac-ane-venv/bin/python`,
MLX0.31.2/MLX-LM0.31.3, with the task's model path, TMPDIR and SDKROOT.
Every device stage used `orchestrate.lock_run` with both
`/tmp/enginetailor-metal.lock` and `~/.cache/enginetailor/metal-measure.lock`;
models ran sequentially. CUDA visibility/lease was never changed.

The trusted controller identified `bc6f948b11d3a3ce76e40cfae7a9d59bff08ad46` as its integration best and dispatch
base. Git comparison confirms its MiniCPM runtime and long-context inputs are
unchanged from independently qualified `c354c14a`. Trusted `submission_preflight`
was invoked under this worker's permissions and returned `not_configured`:
there is no `trusted-judge.json`, `tests/submit.py` or external `best` action here.
The campaign integration state supplies the incumbent authority; no unverified
worker HEAD was treated as best. The trusted absolute guard passed before
experiments and on final source; smoke passed initially and after source edits.
`runs/LATEST.md` and previous handoffs were absent at dispatch.
See `preparation.json`, `host.json`, `preflight-guard.log`,
`final-v2-guard.log`, `smoke-initial.log`, `smoke-candidate-v2.log`.
The TASK launch clarification waives remote issue/Project/PR/push in favor of
existing local controller TRACKING.md; no out-of-allowlist tracking file was made.
Git reported a nonfatal packed-refs maintenance-lock warning during commits;
both task commits and the final clean HEAD were verified.

**Measured boundary and falsifiable hypothesis.** Before source changes,
`diag/baseline.json` measured the actual pipelined Session path with a timer around
model graph construction. All128 physical long decode forwards per127 consumed
outputs used the `offset_bound` fallback. Construction was2.521–2.666ms/output,
4.640–4.944% of decode wall. This is host construction work, which can overlap GPU
execution; it is not GPU-busy share, an idle gap or wholly recoverable time.
Xctrace/kernel attribution is unavailable on this host. Historical barrier timings
of MLP/attention/RoPE are not GPU shares and were not used as such.

Hypothesis: reuse the existing public `mx.quantized_matmul` int8_g64 gate copies
at long offsets with a fixed layer subset chosen by real-trajectory divergence;
retain short gate36 and BF16 prefill, and obtain a stable registered TPOT gain
without any quality/resource/TTFT guard failure. Any failed/uncertain complete
answer, failed numerical/control/rollback check or BENCH REJECT falsifies admission.
`plan.json` preserves the initial forecast and `selection-history.json` its
rejected additive interpretation; `conditional-selection.json` and
`candidate-selection.json` record the correction. The fresh all36 diagnostic
and historical43b timing motivate the trial, not its final performance claim.

The initial all36 reproduction on the dispatch runtime changes agent4K at
zero-based71 (`85` → `84`) and agent8K at64 (`86` → `152`). On native BF16 both
reference/challenger decisions are ties; all36 reference-minus-challenger margin
is-0.25 in each controlled replay. `diag/attribution.json` contains76 trials:
native BF16, all36 and36 single-layer reversions per agent cell. Each trial resets
to the same BF16 prefill and replays the full reference prefix, retaining only one
logits row. No long FP32 oracle or frozen answer was regenerated.

- Reverting1 or6 alone restores the4K prefix; reverting0 gives8K a+0.125 margin.
  Jointly reverting0/1 still changes4K finances; adding6 fails both agents.
  These failed filters are `diag/subset34.json` and `diag/subset33-agents.json`.
- The72 additional conditional trials in `diag/conditional34.json` measure every
  remaining reversion with0/1 already BF16. Layer2 now restores4K despite not doing
  so from all36. Layer19's earlier trial restored the targeted4K split but created
  an earlier split at64: a target margin alone misses a regression.
- Highest shared conditional margin selects20, but committed `f2c8c9ba` drops
  the document4K snapshot-binding constraint while preserving finances. It is
  rejected before any admission bench despite GATE PASS/CONTROL PASS, BF16 rollback
  and its own separate16-agent collection. Full rejection:
  `longctx-review-f2c8c9ba.json`, `candidate-f2c8c9ba.patch`,
  `semantic-rejected-f2c8c9ba/`. No receipt was copied to the final candidate.
- Next-ranked shared repair11 preserves the full long document streams and4K
  agent stream;8K finances are unchanged. This becomes final source `a3e1038175b379c6901b9d1f429aa9c833463ec7`.
  No registered timing draw was spent on failed nominations, and no failed draw
  was redrawn.

**Selected execution and ownership.** One Engine owns the original BF16 weights,
existing36 quantized gate copies, position tables and compiled functions. Session
owns fresh native KV and the unchanged pipelined logical/pending offsets.
The int8-on T1 execution envelope is8448 (8192+128 rounded to native256 allocation).
Multi-row prefill keeps the original4096 RoPE limit and native long-prefill fallback.
Only offsets>=4096 select gate33, omitting layers0,1,11; both original offset AND
allocated-capacity bounds retain the admitted short gate36 selection. A larger
capacity below4096 selects BF16. Up/down/head and attention projection precision
are unchanged. No input, token or question-dependent selection exists.

The long source has127 compiled physical forwards plus one native growth fallback
per request, not literally every step compiled. Cosine+sine logical storage grows
2,097,152→4,325,376 bytes (+2,228,224); no additional weight copies are needed for
long scope. These are logical source/storage facts, not measured memory traffic.
`ENGINETAILOR_MINICPM_INT8=0` restores both BF16 projection selection AND the original
4096 compiler/table envelope. `rollback-proof.json` checks all768 final-position
logits rows and all84 populated final KV arrays per cell against dispatch with
INT8=0: bit-exact on every case. Raw: `diag/rollback-baseline.json`,
`diag/rollback-v2.json`; finite BF16 values are compared by exact FP32 expansion.
No claim about unused padding or every intermediate KV snapshot is made.

**Exact-commit correctness.** `final-v2-gate.log` prints GATE PASS and
`final-v2-control.log` prints CONTROL PASS on the final source. Confident agreement
is100% (103+89 positions), with one nonconfident flip per case. Numerical results
are unchanged from dispatch:

| Oracle-covered cell | RMS before → after | Frozen RMS budget | Worst after / budget |
|---|---:|---:|---:|
| minicpm5-documents-1024 | 0.021166676718 → 0.021166676718 | 0.021558138165 | 0.056196421817 / 0.116396103225 |
| minicpm5-documents-2048 | 0.019844648415 → 0.019844648415 | 0.021161104613 | 0.041732146453 / 0.134706618215 |

The registered confident-position agreement floor is97%, with unchanged1.05x RMS
and2x worst anchor budgets. Corrupt and realistic degradation controls are rejected.
Only documents1024/2048 have the frozen FP32 oracle; four long cells are judged by
the unchanged complete-answer protocol and benchmark. Numerical PASS is not a
substitute for semantic judgment.

Read all six complete production/frozen-original pairs in `longctx-pairs.md`;
`longctx-review.json` binds the exact source, corpus, original corpus, output hash,
all token IDs, stopping rule and reviewer identity. Both long document streams and
agent4K are identical to originals. Short outputs retain the dispatch candidate's
meaning-equivalent wording. On agent8K the first127 tokens including EOS match;
only final post-EOS `atonic` becomes `ечно`. All included rows, financial values,
arithmetic and total are identical. The original already has an unrelated final
fragment because EOS is ignored; no correction narrative, extra financial claim
or incomplete second answer is introduced. This is recorded as equivalent, not
identical. Original mixed-unit/non-JSON arithmetic is inherited, not factual gold.

The fresh final `semantic/receipt.json` covers16 real agent questions,13 identical
and3 equivalent. All complete original/candidate answers were read. Changed cases:
`code-zh-fix` adds “function” to an identical `return sorted(items)` explanation;
`retrieve-zh-exception` retains Mira, snapshot restoration/checksum validation and
the local-index rebuild prohibition (“无法进行文档分区的重建” → “无法进行任何重建操作”
within the same service context); `history-en-plan` keeps offline documentation
review and the full destination while changing the third proposed step from
“Finalize and commit” to “Update docs if needed.” Full excerpts, inherited omissions
and reasoning are in fresh `semantic/review.json`. Existing wrong dry_run/falsy-value
answers and relative-path omissions are unchanged, not newly introduced errors.
The trusted absolute validator prints SEMANTIC REVIEW ACCEPTED in
`semantic-validation.log`; this validates binding/coverage, not an independent
semantic oracle. This MiniCPM suite uses greedy EOS stopping or256 tokens; the
long suite separately uses128 fixed tokens. No source commit follows collection.

**Registered performance.** Exactly once, under both Metal locks, with the pinned
absolute interpreter and otherwise unchanged command:

```sh
python -m enginetailor.models.minicpm.bench_longctx run --out runs/minicpm-decode-longoffset-int8-scoped/bench --primary tpot --baseline-ref bc6f948b11d3a3ce76e40cfae7a9d59bff08ad46
```

All six cells, original warmup and128-token/session checks, ABBA/BAAB visits,
untimed final lookahead drain,10 required valid main blocks and3 stock-MLX blocks
were retained. **10/10 main +3/3 floor valid, zero contaminated**; `tokens_ok:true`,
all12 Session-match checks true, `stopped:null`, `contended:false`. Source metadata
records the exact final commit with `dirty:false`. `timing-summary.json` recomputes
the unchanged original judge exactly; this CPU check is not a second hardware draw
or independent acceptance.

| Metric | Paired HL gain | Exact p_faster | Exact p_slower | Cell guard |
|---|---:|---:|---:|---|
| TPOT | 4.221971513% | 0.0009765625 | 1.0 | PASS |
| TTFT | -0.122461866% | 0.947265625 | 0.0654296875 | PASS |

HL gain is expm1(HL of paired per-block log baseline/candidate ratios); the headline
latency reduction uses the sum of per-cell visit medians. They are distinct.
All four long TPOT cells have p_faster0.0009765625. No TTFT gain is established.
The unchanged per-cell guard requires p_slower<=0.05/6 AND slowdown>1%; this is a
regression guard, not a minimum positive integration-gain floor. Agent8K TTFT has
paired median_gain-0.175821% and raw p_slower0.0322265625; both fail that guard's
regression condition. This nominal difference is disclosed rather than described
as bit-exact latency.

The following are visit medians (ms). Main baseline/candidate have20 timed visits
per cell; floor candidate/MLX have6. The last column is the registered median of
three within-block geometric candidate/MLX ratios, not a cross-session ratio of
the main medians. Stock MLX is reported as the floor, not an admission threshold.

**TPOT**

| Cell | Baseline main | Candidate main | Candidate floor | MLX floor | Paired candidate/MLX |
|---|---:|---:|---:|---:|---:|
| documents-1024 | 45.582163 | 45.486261 | 45.471628 | 48.936538 | 0.932124 |
| documents-2048 | 46.779906 | 46.736150 | 46.735276 | 49.739782 | 0.937898 |
| documents-4096 | 53.481889 | 49.504336 | 49.519423 | 50.988262 | 0.968392 |
| documents-8192 | 56.231602 | 53.778135 | 53.812720 | 53.868321 | 0.999149 |
| agent-4096 | 53.055841 | 49.341778 | 49.444487 | 50.974530 | 0.970369 |
| agent-8192 | 56.192340 | 53.681634 | 53.749909 | 53.709430 | 0.996958 |

**TTFT**

| Cell | Baseline main | Candidate main | Candidate floor | MLX floor | Paired candidate/MLX |
|---|---:|---:|---:|---:|---:|
| documents-1024 | 1269.954958 | 1267.482062 | 1265.741146 | 1280.396395 | 0.986274 |
| documents-2048 | 2662.478625 | 2665.518792 | 2659.804583 | 2623.206230 | 1.012427 |
| documents-4096 | 5918.456146 | 5921.460355 | 5894.464063 | 5841.045458 | 1.010612 |
| documents-8192 | 14074.388479 | 14092.837124 | 14042.845625 | 13439.989500 | 1.044275 |
| agent-4096 | 5989.972000 | 5990.085812 | 6009.748021 | 5813.277979 | 1.034521 |
| agent-8192 | 14100.968938 | 14128.067854 | 14139.239937 | 13486.050438 | 1.047932 |

Noise provenance is the preserved calibration r2 twin: TTFT HL-0.0768%,SD0.3196%,
sign-p0.7539 over10 blocks (`runs/minicpm-ctx-calibration-r2/RESULT.md` in the trusted
controller archive). It contains **no TPOT twin calibration**. No fresh calibration,
positive effect-size floor, acceptance rule or invalidation rule was introduced;
the registered TPOT Wilcoxon verdict alone judges performance admission.

The benchmark took 88.670 minutes. Host swap-outs remained
11400370→11400370; swap use
1120.38→1112.38MiB (no growth), thermal pressure
0 throughout block snapshots, free disk ended 44.706GiB.
Registered arm memory guards passed. The final production diagnostic observed
peak physical footprint 7,691,048,096 bytes;
that is a bounded diagnostic observation, not a measured whole-benchmark physical
peak. Every stage and this report are inside the unchanged worker deadline
2026-10-29T01:58:17Z, including report/handoff reserve. No clock extension occurred.

**Recipe and limits.** `weight-only-w8-scoped-by-m-metal=HELD`: reuse the installed
M-scoped int8 GEMV, retain BF16 prefill, price long-context meaning explicitly and
admit only the full stable workload gain. Conditional numerical effects and the
failed layer20 document answer correct the initial interpretation. The transfer
draft is `runs/minicpm-decode-longoffset-int8-scoped/recipes/weight-only-w8-scoped-by-m-metal.transfer.md`;
no global recipe/index edits are made outside the source allowlist. The earlier
5% language in historical experience is not an integration minimum.

Measured: complete quality outputs, exact rollback, host construction work and
this combined long-step/precision selection's stable TPOT gain. Inferred only:
less weight traffic and reduced submission work explain plausible benefit.
Physical bandwidth, GPU-busy shares and causal separation of compilation from
int8 savings on this exact tip remain unmeasured. This is one fixed workload;
no scientific saturation, universal model quality, other workload, target delivery,
main promotion or independent acceptance is claimed. The manager owns independent
verification, eligible source integration, progress-ledger update and final target
qualification/delivery. All failed nominations and raw evidence remain present.

The worker source is committed and clean. RESULT.md and all runs/** stay
untracked/ignored; the supervisor must archive them. The final worker handoff check
and one source/evidence-bound round-progress record follow report creation.

TASK-DONE minicpm-decode-longoffset-int8-scoped
