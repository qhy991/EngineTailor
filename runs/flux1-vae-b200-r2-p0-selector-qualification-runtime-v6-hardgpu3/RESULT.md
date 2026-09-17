---
slug: flux1-vae-b200-r2-p0-selector-qualification-runtime-v6-hardgpu3
verdict: FAIL
gate: n/a
default_on: false
win_bar_met: false
strategic_merge: false
regressions: "administrative compiled-contract contradiction; runtime authority not started"
metric_name: vae_decode_ms
metric_before:
metric_after:
metric_direction: lower
sla_target:
metric_level: L2
cell: 16
gate_module: omoe.gate_flux_vae
precision: bf16
fp8_baseline_attr:
metric_profile_authority: false
recipe_outcomes: ceiling-estimates-expire-when-the-tip-moves=HELD;native-fragment-reachability-gates-fuse=HELD
direction_id: flux-vae-r2-p0-selector-qualification
direction_outcome: TESTED_FAIL
direction_reason_code: VERIFIER_REJECTED
direction_reason: "The immutable TASK requires both exactly one compiled-contract invocation and a final rerun, so no execution can satisfy the authority contract; the manager stopped the task before continuous monitoring or CUDA began."
direction_evidence: RESULT.md
direction_reopen_trigger:
summary: "Manager-directed administrative FAIL: the exact-once compiled-contract contradiction makes green qualification impossible; no runtime, metric, profile, source, or default authority is claimed."
---

# Result — FLUX VAE R2 Phase-0 selector qualification runtime-v6-hardgpu3

## Outcome

`FAIL / TESTED_FAIL / VERIFIER_REJECTED` by blocking manager stop. The
immutable task says the compiled-contract check must pass "exactly once" and
the hard budget likewise permits one check, while required sequence step 6
orders a final rerun of that same check. One initial compiled-contract check
had already passed. Running it again would violate the exact-once contract;
not running it would violate the final sequence. A green authority set is
therefore impossible without changing the immutable task.

No continuous monitor or CUDA authority began. After the manager stop was
queued, the already-issued task-start endpoint receipt appeared; it is not a
continuous-monitor, CUDA, gate, timing, or selector authority and is not used
to support any runtime claim. No authority was started or retried after the
blocking stop.

This task claims no metric, profile, correctness, performance, source, merge,
or default authority. It makes no candidate or residual-headroom claim, and it
does not propose runtime-v7. The accepted selectors remain ON because this
administrative measurement changed no default (`default_on: false`).

## Five-step decision record

1. **Memory.** I consulted `recipes/INDEX.md`, `EXPERIENCE.md`, and both
   declared recipes. `ceiling-estimates-expire-when-the-tip-moves` requires a
   coherent fresh exact-tip authority rather than stitched prior evidence.
   `native-fragment-reachability-gates-fuse` requires dynamic per-arm execution
   proof rather than selector flags or source inspection.
2. **Evidence.** The worktree materialized and hash-validated the immutable
   controls, all seven transitive ecosystem inputs, frozen runtime surfaces,
   model files, exact dispatch commit/tree, lease, environment pins, and local
   import roots. The sole initial compiled-contract invocation printed
   `task contract: PASS (v2)`. The task text itself nevertheless imposes the
   contradictory final second invocation.
3. **Hypothesis.** Qualification could be authoritative only if one fresh run
   satisfied every immutable authority count. The simultaneous exactly-once
   and rerun requirements falsify that precondition before runtime execution.
4. **Try.** The setup and one permitted compiled-contract check completed.
   The manager then issued a blocking stop before the continuous monitor or
   CUDA sequence. No repair, replay, benchmark, selector run, or candidate was
   attempted.
5. **Judge.** The only compliant result is administrative `FAIL`. Skipping the
   final check cannot produce green, and a second invocation is forbidden.
   The retry path is closed and no runtime-v7 is recommended.

## Immutable administrative evidence

| Item | Observed value |
|---|---|
| Branch | `task/flux1-vae-b200-r2-p0-selector-qualification-runtime-v6-hardgpu3` |
| HEAD / `.task-base` / campaign ref | `1e497ab21b1f64cd4f4112d7708c5540aecccade` |
| Dispatch tree | `e52d8285f92fc48c51864553a04da6f5b76f4e33` |
| TASK SHA-256 | `f53fb73cb7b301c5b50ea494893ce9b620deb68c96acfcbc3cbaa18ff1f3a96a` |
| Compiled contract SHA-256 | `4ff48e9ff29041b0723c5d21bed2f2f28dfab19cb9f96ffe773af0c8ba5f64e3` |
| Initial compiled-contract check | PASS, invoked once |
| Lease | `.gpu-lease == CUDA_VISIBLE_DEVICES == ANE_CAMPAIGN_GPUS == 3` during setup |
| Continuous monitor | not started |
| CUDA / vendor / smoke / tests | not started |
| Gate / negative control / rollback | not started |
| Literal benchmark / selector | not started |
| Source/default/dependency changes | none |
| Worker commit | none; measurement task remains at dispatch base |

## Recipe outcomes

- `ceiling-estimates-expire-when-the-tip-moves=HELD`: it forbids substituting
  runtime-v5 or the earlier runtime-v6 evidence for this failed fresh authority.
- `native-fragment-reachability-gates-fuse=HELD`: because the required dynamic
  selector proof was never run, flags and static inspection cannot be promoted
  into a reachability claim.

No recipe was drafted or changed. This is an administrative contract failure,
not a reusable target-runtime mechanism.

## Mutation and handoff

No product source, oracle, gate, test, recipe, index, intake, dependency,
site-package, default, campaign source, or shared ledger was changed. No commit
was created. `RESULT.md` and `runs/**` remain uncommitted evidence. The five
temporary executable controls outside the current run are removed before
handoff; their hash-bound copies remain under current-run evidence.

TASK-DONE flux1-vae-b200-r2-p0-selector-qualification-runtime-v6-hardgpu3
