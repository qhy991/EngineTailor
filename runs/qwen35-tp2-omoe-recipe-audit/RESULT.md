---
slug: qwen35-tp2-omoe-recipe-audit
title: Qwen3.5 TP2 OMoE recipe validation audit
verdict: PARTIAL
gate: recipe_id_level_archived_outcome
default_on: false
win_bar_met: false
metric_name: recipes_with_direct_recipe_level_outcome
metric_before: 13
metric_after: 15
metric_direction: higher
metric_level: L0
cell: qwen35-122b-sglang-tp2
precision: fp8
summary: All 86 OMoE recipes are classified, but only 15 of the 52 target-relevant recipes have a direct recipe-level archived outcome after P14 and P20; 37 relevant recipes still lack such evidence. Campaign memory coverage is lifecycle closure, not per-recipe experimental validation.
---

# Qwen3.5 TP2 OMoE recipe audit — PARTIAL

## Answer

No: the accumulated OMoE recipes have not all been individually validated on
this model and target.

The campaign manifest is complete as an accounting inventory: 86/86 recipe IDs
are classified, with 52 marked `relevant` and 34 marked `not_applicable` for
this target. There are no unassessed IDs. That is not the same as 52 individual
experiments.

The coverage implementation closes every relevant recipe as soon as its mapped
direction reaches a terminal state. It does not require the direction's result
to cite or test every mapped recipe. The campaign's own
`MEMORY-CLASSIFICATION.md` also states that `relevant` means target-compatible
preconditions worth testing or evidence-closing, not that the recipe holds.

## Conservative recipe-level trace audit

An exact recipe-ID search over the archived P0-P6 `TASK.md` and `RESULT.md`
documents found direct traceability for only 13 of the 52 relevant IDs. It found
no recipe-ID-level outcome for 39. This is deliberately conservative: some
mechanisms may have been explored indirectly, but the archive does not support
claiming that all 52 were individually validated.

The current continuation added two direct target outcomes:

- P14: `torch-compile-fusion-reopens-graph-replay-stop` — STOP because compile
  crashes during decode CUDA Graph capture even with graph max batch 8.
- P20: `qk-norm-rope-fusion-under-graph` — exact-output PASS, but only -0.13%
  to +0.73% across decode B1/B8/B32/B108 and no material prefill change.

That raises direct recipe-level evidence to 15/52 and leaves 37/52 without a
direct recipe-level archived outcome. P19 supplies related negative evidence
for `decode-gemm-flashinfer-tail`, but its broad dense-backend substitution is
not equivalent to the recipe's role-selective tail map and is not counted as a
direct validation.

## Interpretation

`memory_coverage = 100%` means every inventory entry was either mapped to a
terminal direction or classified out of scope. It is valid orchestration
closure, but it must not be presented as “all recipes were experimentally
verified.” The machine-readable lists and audit method are in
`evidence/recipe-validation-audit.json`.

Physical GPU 3 was neither queried nor used during the added experiments.
