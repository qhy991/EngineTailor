---
slug: flux1-vae-b200-r2-p0-selector-qualification-runtime-v6-final
verdict: FAIL
gate: n/a
default_on: false
win_bar_met: false
strategic_merge: false
regressions: "resource-closure freshness failed before runtime authority"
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
direction_reason: "The immutable task start was 329 seconds after the resource closure's final census, exceeding the frozen 300-second freshness limit by 29 seconds, so no legal fresh runtime-v6-final authority could begin."
direction_evidence: RESULT.md,runs/flux1-vae-b200-r2-p0-selector-qualification-runtime-v6-final/evidence/qualification.json,runs/flux1-vae-b200-r2-p0-selector-qualification-runtime-v6-final/evidence/resource-precondition-failure.json
direction_reopen_trigger:
summary: "Fail-closed before runtime authority: the resource closure expired 29 seconds before task start, so no gate, metric, profile, source, or default authority is claimed."
---

# Result — FLUX VAE R2 Phase-0 selector qualification runtime-v6-final

## Outcome

`FAIL / TESTED_FAIL / VERIFIER_REJECTED`. The manager-pinned resource closure's
last freshness census was `2026-08-09T07:33:48Z`, making
`2026-08-09T07:38:48Z` the latest legal worker start under the immutable
300-second limit. The dispatch sidecar `.task-started` records
`2026-08-09T07:39:17Z`: 329 seconds after the census and 29 seconds too late.
That immutable prerequisite cannot be repaired inside this task.

The hard device binding itself is consistent:
`.gpu-lease == CUDA_VISIBLE_DEVICES == ANE_CAMPAIGN_GPUS == 3`, HEAD and the
campaign ref equal `1e497ab21b1f64cd4f4112d7708c5540aecccade`, and the
manager handoff session is absent while the worker owns the GPU-3 flock. Those
facts do not cure the expired closure.

No compiled-contract, NVML, `nvidia-smi`, CUDA, vendor probe, smoke, pytest,
gate, negative-control, rollback, benchmark, selector, NCU, or nsys command
ran. No runtime-v5 or prior runtime-v6 authority was stitched into this task.
Therefore `metric_profile_authority` is false, the gate is `n/a`, and this task
makes no metric, profile, performance, selector-count, headroom, candidate,
source, or default-change claim. Per the frozen fail-closed rule, it does not
propose runtime-v7.

## Five-step decision record

1. **Memory.** I read `recipes/INDEX.md`, the relevant FLUX entry in
   `EXPERIENCE.md`, both task-declared recipes, and the archived runtime-v5 and
   runtime-v6 failure evidence. `ceiling-estimates-expire-when-the-tip-moves`
   held: prior exact-tip measurements cannot substitute for this task's fresh
   authority. `native-fragment-reachability-gates-fuse` held: selector flags
   cannot substitute for live accepted-versus-rollback launch counts.
2. **Evidence.** The immutable closure says its final census at `07:33:48Z` is
   the freshness authority and explicitly requires `.task-started` no later
   than `07:38:48Z`. The observed start was `07:39:17Z`. All 32 enumerated
   immutable inputs, five current-run executable evidence copies, three frozen
   runtime surfaces, protected source files, recipes, model config, and model
   weights were materialized or read in place and hash-validated; the only red
   static prerequisite was the 329-second closure-to-start interval.
3. **Hypothesis.** One coherent runtime-v6-final qualification is possible only
   if the task begins while the manager's clean-GPU census is still within its
   pre-registered 300-second validity window.
4. **Try.** I performed the read-only timestamp comparison and immutable hash
   materialization. The freshness check failed deterministically by 29 seconds.
   I stopped before the first compiled-contract or GPU/runtime authority, so no
   retry or contaminated partial sequence exists.
5. **Judge.** A red or missing authority is dispositive under the task's
   zero-retry contract. The result is `FAIL`, not `STOP`, with no admitted gate,
   metric, profile, selector proof, or default change.

## Immutable closure and authority ledger

| Item | Observed result |
|---|---|
| HEAD / `.task-base` / campaign ref | `1e497ab21b1f64cd4f4112d7708c5540aecccade` / exact |
| Dispatch tree | `e52d8285f92fc48c51864553a04da6f5b76f4e33` |
| TASK / compiled contract SHA-256 | `d3297591576f135a3dbc7cc4f65589f5004de7574e3df19977826a1ec1e7ade0` / `03c4a92b93058726b35eeb42c7a523ac46a1084cabf657bee60ca0f066928b8f` |
| Resource closure SHA-256 | `e3d52c1c060496a1eb37dfaf336543e899b2798cd796fa98d4c7d559a6b189fa` |
| Closure final census / latest legal start | `07:33:48Z` / `07:38:48Z` |
| Actual task start | **FAIL**, `07:39:17Z` = 329 seconds after census, 29 seconds late |
| Lease | PASS, `.gpu-lease == CVD == pool == 3` |
| Immutable inputs and frozen surfaces | PASS, exact hashes |
| Initial/final compiled-contract checks | not attempted; freshness precondition failed |
| Monitor/watchdog/CUDA positive control | not attempted |
| Initial/final smoke and 101 focused tests | not attempted |
| Three gate lanes | not attempted; gate `n/a` |
| Literal benchmark / selector process | not attempted |
| Metric/profile authority | false |

The fail-closed receipt is
`runs/flux1-vae-b200-r2-p0-selector-qualification-runtime-v6-final/evidence/qualification.json`;
the direct prerequisite receipt is
`runs/flux1-vae-b200-r2-p0-selector-qualification-runtime-v6-final/evidence/resource-precondition-failure.json`.

## Recipe outcomes and mutation audit

- `ceiling-estimates-expire-when-the-tip-moves=HELD`: it prevents stitching
  runtime-v5 or either failed runtime-v6 task into this expired fresh run.
- `native-fragment-reachability-gates-fuse=HELD`: the required selector proof
  depends on live per-arm CUDA symbol/count evidence, not source flags. Since
  runtime authority never began, no reachability proof is claimed.

No recipe was drafted because this is a campaign-specific qualification
precondition failure, not a reusable target-runtime mechanism. No product
source, oracle, gate, test, recipe, index, intake content, dependency,
site-package, default, campaign source, or shared ledger changed. No commit was
created; this read-only measurement task remains exactly at its dispatch base.
`RESULT.md` and all `runs/**` evidence remain uncommitted. The accepted
selectors remain ON because this task made no default change
(`default_on: false` describes the absence of a worker default mutation).

TASK-DONE flux1-vae-b200-r2-p0-selector-qualification-runtime-v6-final
