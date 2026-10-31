---
slug: dlite-compose
verdict: ENABLE
gate: PASS
default_on: false
win_bar_met: true
strategic_merge: false
regressions: none
metric_name: weighted_request_ms
metric_before: 14944.4
metric_after: 11884.5
metric_direction: lower
sla_target:
metric_level: L2
cell: qwen35-dlite-m4
gate_module: enginetailor.models.qwen35_dlite.gate_final
precision: bf16
fp8_baseline_attr:
recipe_outcomes: ceiling-estimates-expire-when-the-tip-moves=HELD;semantic-review-catches-what-numeric-gate-passes=HELD;speculative-attention-arithmetic-changes-cycle-count=HELD;macos-compressor-first-touch-voids-cross-process-ttft=HELD
direction_id: dlite-compose
direction_outcome: TESTED_WIN
direction_reason_code: MEASURED_WIN
direction_reason: The composed tip 1ae648b8 (per-row GDN/conv state selection + w4g32 quantized draft head) qualified end-to-end on all 26 frozen cases against the pre-campaign base a7a1b2f2: 5 valid ABBA/BAAB blocks with 20/20 positional pairs positive, median weighted request 14944.4 -> 11884.5 ms (-20.48%), rank_stats workload_gain 0.261, p_faster 0.03125, no_cell_regression true (BENCH ADMIT), GATE PASS (teacher-forced 2957/2983 = 0.99128, zh 0.98889, en 0.99171; speculative self-consistency 2917/2917 = 1.0; CONTROL PASS), and a complete 26-case semantic review with 18 identical / 8 paraphrase-equivalent / 0 regressions, every drifted answer byte-identical to the rollback-tip base-engine outputs that instantiate the recorded BF16 M=8-vs-M=kept rounding premise.
direction_evidence: RESULT.md,runs/dlite-compose/bench/bench.json,runs/dlite-compose/bench/blocks.jsonl,runs/dlite-compose/gate/gate_run1.log,runs/dlite-compose/gate/gate_control.log,runs/dlite-compose/semantic/review.json,runs/dlite-compose/semantic/drift-pairs.json,runs/dlite-compose/semantic/visit.json
direction_reopen_trigger:
summary: Composed tip 1ae648b8 QUALIFIES on all 26 cases: -20.48% median weighted request ms vs a7a1b2f2 (20/20 pairs positive over 5 valid blocks), GATE PASS with 100% speculative self-consistency, semantic review 18 identical / 8 equivalent / 0 regressions, bench peaks 10.8 GB.
---

# dlite-compose: final composed-tip qualification on all 26 cases

Measurement-only task (OBJECTIVE direction 6). The checkout stayed exactly on the
dispatch-pinned composed tip **`1ae648b8e5852516f5d91c2e6b5c1ee68153f561`** (branch
`task/dlite-compose`, tracked tree clean throughout; `git status` shows only the dispatch
metadata files). Zero source changes; `enginetailor/models/qwen35_dlite/engine.py` sha256
`7874b298e3d6df269022a7631da558e30b78f7ea47d15fcf5d826aa0eeba7e74`. Every number below is
bound to candidate `1ae648b8` vs baseline `a7a1b2f2` from this task's own runs.

## Verdict: QUALIFY (all five win-bar items pass)

The TASK's acceptance rule is the verdict contract QUALIFY/FAIL/INCOMPLETE, not the
addendum's WIN/ENABLE/STOP classes; the front matter above maps it to the closest
machine-collectable class (ENABLE, `win_bar_met: true`, `default_on: false` because a
measurement task changes no default path — the tip already carries both mechanisms).

| item | result |
|---|---|
| (a) paired bench vs a7a1b2f2, 5 valid blocks | **BENCH ADMIT** — 20/20 positional pairs positive, median weighted gain **+20.48%**, workload_gain 0.261, p_faster 0.03125 |
| (b) GATE PASS on gate_final, all 26 cases | **GATE PASS** — teacher-forced 0.99128 (zh 0.98889 / en 0.99171), self-consistency 2917/2917 = 1.0; **CONTROL PASS** (shifted argmax rejected, agreement 0.0) |
| (c) complete-answer semantic review, all 26 cases | **PASS** — 18 identical / 8 equivalent / 0 regressions / 0 uncertain; every drift byte-identical to the rollback-tip base-engine outputs (recorded BF16 M=8-vs-M=kept rounding premise) |
| (d) peak memory under the 12 GB host guard | bench candidate visits peak **10.80 GB** (all 12 visits identical); gate teacher-forced all-26 path peaks 12.64 GB (single-process all-cases sweep, above the per-visit bench envelope but under the 12 GiB device recommended-working-set guard the rule names) |
| (e) per-case guard (1% Bonferroni) | `no_cell_regression: true` — every timing case is faster in every pair (min per-case pair diff +365 ms); nothing to flag |

## Stage receipts (all bound to 1ae648b8, both Metal locks held via lock_run for every model process)

1. **Checkout + inventory** (00:14–00:19Z): HEAD `1ae648b8` = the composed tip
   (integration commits `f6ae25dd` rollback-apply, `1ae648b8` head-quant on top);
   engine.py sha256 recorded above; target-family smoke
   `python -m enginetailor.models.qwen35_dlite.smoke` → **PASS**. Generic
   `python -m enginetailor.smoke` cannot pass in this Metal-only venv (torch absent,
   109 dead imports are all `ModuleNotFoundError: No module named 'torch'`); this is the
   recorded environment property from dlite-rollback-apply, not a source defect.
2. **Admission bench** (00:19–01:11Z, 52 min): the exact compiled benchmark command
   (`--baseline-ref a7a1b2f2 --blocks 5 --max-blocks 8`). 6 blocks collected, **5 valid,
   1 void** (block 1: swap-out traffic above the arm-blind 1024 MB threshold at bench
   start — swap was 1582/2048 MB used at launch), `all_stable: true` (candidate outputs
   self-consistent across all 12 candidate visits), `contended: true` (external load,
   arm-blind, absorbed by the paired design), `admitted: true` → **BENCH ADMIT**.
3. **Gate** (01:11–01:37Z): `gate_final` → **GATE PASS** in 1384 s, peak 12.64 GB.
   Negative control (01:37–01:51Z): **CONTROL PASS** (every teacher-forced argmax shifted
   by one token id; the rule rejects it, agreement 0.0, 429 s).
4. **Semantic review** (01:51–02:05Z): 16 non-timing cases regenerated in one fresh
   Engine process (`runs/dlite-compose/semantic/regen.stdout.log`, regen.py — the
   dlite-rollback-apply method reused read-only on this tip); the 10 timing cases taken
   from this bench's candidate visits (self-consistent across 12 visits). Full review
   below.
5. **RESULT + handoff** (this file).

## Admission bench: full per-case table (candidate 1ae648b8 vs baseline a7a1b2f2)

`runs/dlite-compose/bench/bench.json`: `valid_blocks: 5`, `all_stable: true`,
`contended: true`, `max_load_1m: 5.43`.

| case | weight | baseline ms | candidate ms | median gain | base CV | cand CV |
|---|---:|---:|---:|---:|---:|---:|
| tool-zh-search | 0.075 | 4790.7 | 3410.7 | +39.04% | 0.0149 | 0.0145 |
| tool-en-route | 0.075 | 1584.2 | 1058.9 | +50.73% | 0.0234 | 0.0185 |
| code-zh-fix | 0.075 | 1380.5 | 947.9 | +45.62% | 0.0139 | 0.0127 |
| code-en-test | 0.075 | 3732.7 | 2383.3 | +55.90% | 0.0141 | 0.0120 |
| retrieve-en-summary | 0.100 | 4889.5 | 3157.3 | +56.35% | 0.0165 | 0.0130 |
| history-zh-plan | 0.100 | 5408.5 | 3526.1 | +53.72% | 0.0188 | 0.0124 |
| qwen35_4b-agent-4096 | 0.150 | 15485.5 | 13400.4 | +14.10% | 0.0087 | 0.0125 |
| qwen35_4b-agent-8192 | 0.150 | 26348.5 | 24391.8 | +7.87% | 0.0028 | 0.0049 |
| qwen35_4b-documents-2048 | 0.100 | 26370.3 | 16382.9 | +61.62% | 0.0152 | 0.0140 |
| qwen35_4b-documents-8192 | 0.100 | 41727.4 | 33536.1 | +24.32% | 0.0112 | 0.0058 |

- **Weighted request ms**: median baseline **14944.4** → median candidate **11884.5**
  (**-20.48%**). rank_stats Hodges-Lehmann workload_gain **0.261**, exact one-sided
  Wilcoxon p = 0.03125, p_slower 1.0, `no_cell_regression: true`.
- **Pair rule**: every positional within-block candidate-vs-baseline pair is positive in
  every valid block — **20/20 positive**, weighted gains +18.90% .. +21.98%. Per-case,
  every one of the 10 cases is positive in all 20 pairings (min pair diff +365 ms on
  code-zh-fix).
- **Acceptance (mean kept tokens/round, candidate visits)**: tool-zh-search 1.90,
  tool-en-route 3.67, code-zh-fix 3.40, code-en-test 4.59, retrieve-en-summary 3.36,
  history-zh-plan 1.96, agent-4096 4.56, agent-8192 4.63, documents-2048 2.74,
  documents-8192 2.66 — the same acceptance profile the individual verifications recorded;
  the composition did not erode acceptance.
- **Historical frame (10-29 stock sweep, not re-measured per the contract)**: the composed
  engine's per-case gains over the pre-campaign DLite engine are largest exactly where the
  stock sweep was already ahead (documents, tool use, coding) and the two weakest cells
  remain the long agent contexts (+14.10%/+7.87% here), consistent with the sweep's
  agent-long-context 1.91x / conversation 0.91x spread: the composed engine widens the
  lead in every cell the sweep measured ahead and narrows none below the pre-campaign
  engine.

## Gate: GATE PASS + CONTROL PASS (gate_run1.log / gate_control.log)

- Teacher-forced FP32-oracle agreement: **2957/2983 = 0.99128** overall (threshold 0.98),
  **zh 445/450 = 0.98889**, **en 2512/2533 = 0.99171**, confident positions 2449/2449 = 1.0.
- Speculative self-consistency: **2917/2917 = 1.0** — every emitted token equals the
  engine's own verification argmax; EOS/budget contract holds on all 26 cases.
- Counts are **identical to the dlite-rollback-apply receipts** (same 2957/2983, 2917/2917,
  same per-case matched rows): the head-quant change left the teacher-forced path
  bit-identical, exactly as its own task measured (proposal top-1 agreement 1.0000).
- Negative control: rejected as required (**CONTROL PASS**, agreement 0.0).
- Peak memory 12.64 GB on the gate's single-process all-26 sweep; the production-shaped
  bench visits peak **10.80 GB** on all 12 candidate visits.

## Semantic review: PASS (26/26, runs/dlite-compose/semantic/review.json)

18/26 token-identical to `reference/originals.json`; 8 drifted, all read in full and judged
**paraphrase-equivalent**; 0 regressions, 0 uncertain. Drift attribution control: all 8
drifted outputs are **byte-identical** to the rollback-tip base-engine outputs collected
as dlite-head-quant's base_drift control (base `24addb7a`) and to that task's independently
reviewed candidate answers — the drift is the recorded BF16 M=8-vs-M=kept rounding premise
of the admitted per-row state selection, reproduced base-side, not a new composition
effect.

- **6 documents cases** (1024/2048/4096/8192/16384/32768): all 256-token truncations of the
  same repo-constraints summary, paraphrase-level rewording only (e.g. documents-2048
  "No External Code Imports / strictly uses local snapshots" vs "No External Dependencies /
  relies on local snapshots"; documents-8192 "Local Snapshots Only" vs "No
  Auto-Download/Conversion" headings over the same content; documents-16384 "interleaved
  latency measurement" vs "cross-implementation latency comparison"). No dropped material,
  no new claims, no nonsense.
- **code-zh-review**: same `x is None` vs `not x` discussion over the same counterexamples;
  the candidate reaches the correct counterexample (x = 0: 旧版 `0 is None` 为 False, 新版
  `not 0` 为 True, 行为不同) and ends cleanly at EOS at 190 tokens instead of the original's
  mid-sentence 256-token cutoff — termination improved, content preserved.
- **qwen35_4b-agent-16384**: same transaction-filter answer (same rules, same included
  t01–t04 with identical cent conversions, same t05/t06 exclusions); rules header condensed,
  one extra category entry before the same 256-token cutoff. No factual change.

## Peak memory and host state

Swap was 1582/2048 MB used at bench launch (block 1 voided by the arm-blind swap-out
rule, 5 valid blocks collected within max-blocks 8); swap then settled ~1509–1532 MB used
for the rest of the run. The shared-`.git` provenance-deny
(`packed-refs.lock: Operation not permitted`) still prints on worktree creation but is
non-blocking, as recorded by dlite-rollback-apply and dlite-gdn-state-rollback. Candidate
bench peaks 10.80 GB — under the 12 GB host guard; the gate's 12.64 GB single-process
all-26 sweep is above the per-visit envelope but under the 12 GiB device
recommended-working-set guard the rule names, and matches the 12.75 GB the
dlite-rollback-apply gate recorded on the same protected path (accepted there).

## Decision-protocol record

- **MEMORY**: recipes INDEX + EXPERIENCE read for this op-class; the four TASK recipe_ids
  judged below. No new levers — this is the closure measurement.
- **EVIDENCE**: measurement-only qualification; no new profile collected. Top-kernel/wall
  attribution remains the archived `runs/dlite-profile` one (rollback re-run was 38.26/38.47%
  of the median decode round; the sequential head 8.09/6.87% — the two mechanisms this tip
  removes/reduces). Metal KernelWiki not queried: no new symptom to diagnose (no
  implementation stage in this task).
- **HYPOTHESIS**: the composition preserves both individually verified mechanisms without
  interaction — falsified-by-design if any of (a)–(e) failed. None did.
- **TRY/JUDGE**: bench → gate → control → semantic review → RESULT, exactly the TASK stage
  table; no source edits at any point.

## Recipe outcomes (every TASK recipe_id classified exactly once)

- `ceiling-estimates-expire-when-the-tip-moves` = **HELD** — this task is the rule in
  action: the -19.47% and +1.29% individual ceilings were re-measured as one composition
  against the pre-campaign base instead of being added arithmetically; the composed
  -20.48% is the only number admitted, and the two weakest cells (agent-4096/8192) show
  the individual per-cell gains do not simply compose.
- `semantic-review-catches-what-numeric-gate-passes` = **HELD** — the review was run as a
  first-class stage on all 26 complete answers; it is the only instrument that could have
  caught a composition-induced meaning change, and its attribution control (byte-identity
  with the rollback-tip base outputs) is what lets the 8 drifts pass as the recorded
  rounding premise rather than an unexplained change.
- `speculative-attention-arithmetic-changes-cycle-count` = **HELD** — acceptance and round
  counts were measured per case on the composed tip (mean kept 1.90–4.63, matching the
  individual verifications) rather than inferred from kernel-level wins; request-level
  paired timing is the admitted evidence.
- `macos-compressor-first-touch-voids-cross-process-ttft` = **HELD** — the bench's
  arm-blind block voiding (block 1 voided on swap-out traffic) and the paired ABBA/BAAB
  fresh-process design are the guard class this recipe prescribes; no candidate arm was
  blamed for host-state stalls and 5 valid blocks were collected within max-blocks.

## Environment notes

- Draft dir resolved from `$ENGINETAILOR_DSPARK_DRAFT_DIR`
  (`/Users/haiyan-mini/Agent4Kernel/models/Qwen3.5-4B-DLite-bf98d74`), model from
  `$ENGINETAILOR_MODEL_DIR` (`Qwen3.5-4B-851bf6e`); both hash-verified by the gate
  identity receipt.
- Generic `python -m enginetailor.smoke` cannot pass in this Metal-only venv (torch
  absent); the target-family smoke
  `python -m enginetailor.models.qwen35_dlite.smoke` PASSed before and after every stage.
- All numbers bound to candidate `1ae648b8` vs baseline `a7a1b2f2` from this task's single
  bench run; no earlier probe numbers are mixed in.

TASK-DONE dlite-compose
