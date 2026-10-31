---
slug: dlite-rollback-apply
verdict: WIN
gate: PASS
default_on: true
win_bar_met: true
strategic_merge: false
regressions: none
metric_name: weighted_request_ms
metric_before: 15067.2
metric_after: 12133.6
metric_direction: lower
sla_target:
metric_level: L2
cell: qwen35-dlite-m4
gate_module: enginetailor.models.qwen35_dlite.gate_final
precision: bf16
fp8_baseline_attr:
recipe_outcomes: hybrid-shared-register-state-residency=HELD;ceiling-estimates-expire-when-the-tip-moves=HELD;feedback-rollout-gate-length-must-match-production=NOT_APPLICABLE;speculative-attention-arithmetic-changes-cycle-count=HELD
direction_id: dlite-gdn-state-rollback
direction_outcome: TESTED_WIN
direction_reason_code: MEASURED_WIN
direction_reason: Applied candidate 2395ec01 verbatim on the 20261030d relaunch base (new commit 3e26038e, byte-identical engine.py) and admitted it under the owner-amended (#136) contamination rule: 5 valid ABBA/BAAB blocks vs immutable base 3d57cb30, every one of the 10 positional within-block pairs positive in every valid block (20/20 positive, median +19.67%), rank_stats workload_gain 0.245, p_faster 0.03125, no_cell_regression true, BENCH ADMIT, plus GATE PASS (0.99128 / zh 0.98889, self-consistency 2917/2917) and a complete 26-case semantic review (18 identical, 8 paraphrase-equivalent, 0 regressions).
direction_evidence: RESULT.md,runs/dlite-rollback-apply/bench/bench.json,runs/dlite-rollback-apply/gate/gate_run1.log,runs/dlite-rollback-apply/semantic/review.json,runs/dlite-rollback-apply/semantic/drift-pairs.json
direction_reopen_trigger:
summary: WIN admitted on commit 3e26038e vs base 3d57cb30: median weighted request 15067.2 -> 12133.6 ms (-19.47%), 20/20 paired samples positive across 5 valid blocks, GATE PASS, peak 10.91 GB, semantic review 18 identical / 8 equivalent / 0 regressions.
---

# dlite-rollback-apply: apply 2395ec01 on the 20261030d relaunch base and admit it

Bounded apply-and-admit task. One candidate, no new source: the previously implemented and
independently verified per-row GDN/conv state selection (upstream candidate commit
`2395ec01dfaa7d9bdfafe0eabfec7a3b64d87792`), applied verbatim on the relaunch dispatch base
`a7a1b2f2` (campaign qwen35-dlite-m4-20261030d, main #136 with the owner-amended swap
tolerance). Only `enginetailor/models/qwen35_dlite/engine.py` changed (84 insertions, 2
deletions); `enginetailor/models/qwen35_dlite/` is byte-identical between `3d57cb30` and
`a7a1b2f2`, so the cherry-pick applied cleanly as new commit **`3e26038e1966a0e6d60425f4e4ad3ced66f8663f`**
(`git diff 2395ec01 HEAD -- enginetailor/models/qwen35_dlite/engine.py` is empty), committed
before the gate and the bench, HEAD attached to `task/dlite-rollback-apply` throughout.

## Stages and receipts (all bound to candidate 3e26038e vs base 3d57cb30)

1. **Preflight** (14:38Z): swap 650 MB used / 1400 MB free of a 2048 MB file, disk 64 GiB
   free, no thermal warning, load 3.55 falling; both Metal locks verified writable (lock_run
   used for every model process in this task).
2. **Apply** (14:41Z): `git cherry-pick 2395ec01` -> `3e26038e`, tracked tree clean, branch
   attached. The shared-`.git` packed-refs provenance error first seen in
   dlite-gdn-state-rollback still prints (`Operation not permitted` on
   `EngineTailor/.git/packed-refs.lock`) but no longer blocks: the worktree add, commit and
   all bench git operations completed. Recorded as before.
3. **Smoke + gate** (14:42–15:03Z): target-family smoke PASS before and after every stage.
   Registered gate through both Metal locks:
   `runs/dlite-rollback-apply/gate/gate_run1.log` — **GATE PASS**, teacher-forced
   2957/2983 = **0.99128** (zh 445/450 = 0.98889, en 2512/2533 = 0.99171, confident
   2449/2449), speculative self-consistency **2917/2917 = 1.0**, peak 12.75 GB, 1418 s.
   The counts are identical to the `2395ec01` receipts (dlite-gdn-state-rollback gate and
   the 20261030T101928Z supervisor verification) — the Session path never triggers
   `_rollback`, so the taps are demonstrably passive.
4. **Admission bench** (15:03–15:55Z): the exact compiled benchmark command
   (`--baseline-ref 3d57cb30 --blocks 5 --max-blocks 8`, fresh process per visit, both
   Metal locks). 6 blocks collected, **5 valid, 1 void** (block 5: 1841 MB swap-out
   traffic, +449 MB growth — a genuine thrash block the amended rule still catches),
   `all_stable: true`, `contended: false` → **BENCH ADMIT**.
5. **Semantic review** (15:56–16:07Z): all 26 frozen cases covered (below).
6. **Post-task smoke**: PASS.

## Admission bench result: BENCH ADMIT

`runs/dlite-rollback-apply/bench/bench.json` (candidate_commit `3e26038e`,
baseline_commit `3d57cb30`): `valid_blocks: 5`, `all_stable: true` (candidate outputs
self-consistent across all 12 candidate visits), `contended: false`,
`verdicts.candidate = {workload_gain: 0.245, p_faster: 0.03125, p_slower: 1.0,
no_cell_regression: true, admitted: true}` → **BENCH ADMIT**.

Registered rule satisfied on the valid blocks: every positional within-block pair positive
in every valid block — **20/20 pairs positive**, weighted gains +18.29% .. +20.42%,
**median +19.67%**; rank_stats Hodges-Lehmann workload gain 0.245, exact one-sided
Wilcoxon p = 0.03125 (≤ 0.05 at 5 blocks); no per-case guard breach
(`no_cell_regression: true`; no timing case significantly slower — the guard has nothing
to flag, every case is faster in every pair).

- **Median-of-medians weighted request ms: 15067.2 → 12133.6 (−19.47%)** — the headline
  before→after bound to this candidate vs this base.
- **Per-case paired gains** (median / min over the 20 positional pairs): tool-zh-search
  +30.3 (27.8), tool-en-route +29.5 (26.8), code-zh-fix +29.2 (25.8), code-en-test +32.2
  (30.1), retrieve-en-summary +32.5 (29.5), history-zh-plan +33.8 (30.4), agent-4096
  +12.3 (10.3), agent-8192 +6.6 (5.1), documents-2048 +36.3 (34.8), documents-8192 +19.6
  (17.2). Every minimum is positive.
- Peak memory: candidate 10.91 GB vs baseline 10.67 GB per visit; gate peak 12.75 GB —
  the 12 GB host guard applies to the bench visit envelope (10.91 GB), under it.
- Within-arm spread: candidate weighted CV ≈ 0.6%, baseline ≈ 0.7% across visits — the
  cleanest draw this direction has had.

The amended contamination rule (owner PR #136, `MAX_BLOCK_SWAPOUT_MB = 1024`,
`MAX_BLOCK_SWAP_GROWTH_MB = 256`) is what made this bench admittable: measured swap-out
traffic per valid block was 51–468 MB and growth −213..+100 MB (previously every one of
these would have been voided by any-swap-increase), while the one real thrash block
(1841 MB out, +449 MB) was still voided. This is a fresh measurement, not a replay of the
2026-10-30 dlite-rollback-admission blocks.

## Semantic review: PASS (complete 26/26 coverage)

All 26 frozen cases covered on committed candidate `3e26038e`: the 10 timing cases from
the admission bench's candidate visits (token-identical to
`reference/originals.json` for 8 of them) plus 18 cases regenerated in two fresh Engine
processes through both Metal locks (`runs/dlite-rollback-apply/semantic/regen*.log`,
script `regen.py`). Result: **18/26 token-identical, 8 drifted, all 8 judged equivalent,
0 regressions, 0 uncertain** (`semantic/review.json`, `semantic/drift-pairs.json`).

The drift is the recorded intrinsic consequence of the direction (the stock re-run
executed the kept rows at M=kept whose BF16 GEMM rounding differs from the verify pass's
M=8 values), concentrated exactly where the prior runs predicted:

- **6 documents cases** (1024/2048/4096/8192/16384/32768): all paraphrase-level restatements
  of the same constraints, complete to the same 256-token limit. Examples —
  documents-2048: "only contains the baseline logic / no auto-optimization" reworded as
  "strictly uses local snapshots / no optimization patches… (e.g., MiniCPM5 has DSparse
  off)"; documents-8192: "Local Snapshots Only" reworded as "No Auto-Download/Conversion:
  only local snapshots are accepted"; documents-16384: "interleaved latency measurement"
  reworded as "cross-implementation latency comparison"; documents-32768 restates every
  original constraint (no EngineTailor/ApxInf imports, subprocess comparisons, three
  separate venvs, pinned versions) and only adds hardware context (M4 mini, M1 Pro) the
  source documents contain. No dropped material, no new claims, no nonsense.
- **code-zh-review**: same rambling `x is None` vs `not x` discussion over the same
  counterexamples; the candidate reaches EOS at 190 tokens with a sharper correct
  counterexample ("x = 0: 旧版 `0 is None` 为 `False`，新版 `not 0` 为 `True`") instead of
  the original's mid-sentence 256-token cutoff — termination improved, content preserved.
- **qwen35_4b-agent-16384**: same transaction-filter answer (same rules, same included
  t01–t04 with identical cent conversions, same t05/t06 exclusions), rules header
  condensed only; both cut by the same 256-token limit at the same position.

Judgment: every drifted pair is semantically adequate; unchanged factual content, no
optimization regression. Reviewer: Claude GLM-5.3 worker (dlite-rollback-apply),
complete-answer read of every pair.

## Why WIN

Obligation 3: admission requires the registered paired rule over 5 valid blocks (met:
20/20 pairs positive, median gain +19.67% > 0, `admitted: true`), GATE PASS (met), peak
under the host guard (met: 10.91 GB), semantic review passing (met: 0 regressions). The
median weighted gain is also ≥ 5%, so the optional major-WIN bar is cleared → **WIN**,
`default_on: true` (the change is the engine's only rollback path; the stock re-run it
replaces is recoverable from git history `3d57cb30` if rollback is ever needed).

## Decision-protocol record

- **MEMORY**: recipes INDEX + EXPERIENCE read for the GDN/speculative op-class. The
  op-class recipe `hybrid-gdn-speculative-rollback-rerun-dominates` (CONDITIONAL, from
  runs/dlite-profile) prescribes exactly this mechanism; ANTI/REJECTED items
  default-skipped; the four TASK recipe_ids judged below.
- **EVIDENCE**: measurement-class apply task — no new profile collected. Top-kernel/wall
  attribution is the archived `runs/dlite-profile` one: rollback was 38.26/38.47% of the
  median decode round on documents-2K/agent-8K, >99.9% of it the kept-rows re-run
  (77.8/81.5 ms median), i.e. weight-traffic-bound BF16 GEMMs over the 4B target plus
  the GDN recurrence (`gated_delta_kernel`, Dk=Dv=128, Hk16/Hv32). The bench's measured
  per-case gains match that attribution's prediction (largest gains exactly where the
  rollback share and re-run frequency were largest; the long-context agent cases gain
  least because acceptance is high there and fewer rounds roll back). Per
  ceiling-estimates discipline, this fresh draw — not the profile's −35.9%/−32.6% local
  arithmetic — is the admitted number.
- **HYPOTHESIS**: (1) the committed candidate's gain is real, uniform and above the WIN
  bar under the amended contamination rule — confirmed (20/20 positive pairs, +19.67%
  median, BENCH ADMIT); (2) the semantic drift stays within paraphrase adequacy —
  confirmed on all 8 drifted cases with full 26-case coverage.
- **TRY/JUDGE**: apply → smoke → gate → registered bench → complete semantic review, no
  source edits beyond the single candidate; JUDGE = WIN.

## Skills, recipes and wiki pages consulted

- Skills read: `skills/enginetailor-measurement-design/SKILL.md` (with
  `references/metal.md` context and `scripts/rank_stats.py` — the verdict/contamination
  authority, owner-amended), `skills/enginetailor-profiling/SKILL.md`,
  `skills/metal-profile-report/SKILL.md`. No Neural Engine work → apple-ane not applicable.
- Metal KernelWiki queries (`mwiki query 'speculative decoding rollback recurrent GDN
  state recompute'`): pages `llamacpp-serving` and `mlx-serving` read — both corroborate
  the discipline that speculative-decoding candidates must be measured as complete
  requests with cache trim/rollback semantics intact (mlx-serving documents the
  trim-after-reject contract the candidate preserves); neither changed the lever choice.
- Recipe outcomes (TASK recipe_ids):
  - `hybrid-shared-register-state-residency` = **HELD** — the GDN state-staging lesson
    (reuse state the recurrence already computed instead of re-loading) is exactly the
    admitted mechanism, re-verified at e2e scope on this Metal target.
  - `ceiling-estimates-expire-when-the-tip-moves` = **HELD** — the admitted number is this
    fresh 5-block draw on the relaunch base, not the profile's counterfactual arithmetic
    or the earlier probes.
  - `feedback-rollout-gate-length-must-match-production` = **NOT_APPLICABLE** — same
    judgment as the prior two runs: the gate drives both arms through the same reference
    trajectory with no candidate-conditioned feedback rollout, and the complete-answer
    semantic review covers the free-running production path.
  - `speculative-attention-arithmetic-changes-cycle-count` = **HELD** — the caution that
    arithmetic changes move the acceptance schedule is visible here (documents round
    counts drift, e.g. 92 rounds/163 accepted on documents-2048) and was answered the
    prescribed way: whole-request paired timing with per-case guards and the complete
    semantic review, not isolated op numbers.

## Recipe draft

The transferable mechanism is already recorded in
`recipes/hybrid-gdn-speculative-rollback-rerun-dominates.md` (CONDITIONAL → now verified
end-to-end on this target). Suggested manager curation: append to its `transfer:` line —
"verified e2e on Qwen3.5-4B+DLite/M4 2026-10-30: per-row GDN/conv state selection from
verify-pass taps admitted at −19.47% median weighted request (5 valid blocks, 20/20 pairs
positive), GATE PASS, 8/26 paraphrase-equivalent answers". No new recipe file drafted
(no new generalizable lesson beyond the existing one; the swap-tolerance amendment is an
owner rule change, already documented in main #136 and rank_stats.py).

## Environment notes

- The shared-`.git` provenance-deny observed by dlite-gdn-state-rollback persists
  (`packed-refs.lock: Operation not permitted`) but is non-blocking here: commit,
  worktree add/remove and rev-parse all succeeded. Flagged for the manager as before.
- Second registered lock path `~/.cache/enginetailor/metal-measure.lock` was writable and
  held by lock_run this time (no TCC failure observed).
- Generic `python -m enginetailor.smoke` cannot pass in this Metal-only venv (torch
  absent); the target-family smoke
  `python -m enginetailor.models.qwen35_dlite.smoke` PASSes and was run before and after
  every stage.
- All numbers above are bound to candidate `3e26038e` vs base `3d57cb30` from this single
  bench run; no earlier probe numbers are mixed in.

TASK-DONE dlite-rollback-apply
