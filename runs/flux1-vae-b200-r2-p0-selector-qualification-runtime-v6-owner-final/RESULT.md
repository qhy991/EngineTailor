---
slug: flux1-vae-b200-r2-p0-selector-qualification-runtime-v6-owner-final
verdict: FAIL
gate: n/a
default_on: false
win_bar_met: false
strategic_merge: false
regressions: pre-monitor environment preflight initialized or queried CUDA before the mandated formal monitored CUDA preflight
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
recipe_outcomes: ceiling-estimates-expire-when-the-tip-moves=HELD;native-fragment-reachability-gates-fuse=HELD
direction_id: flux-vae-r2-p0-selector-qualification
direction_outcome: TESTED_FAIL
direction_reason_code: VERIFIER_REJECTED
direction_reason: "The intended non-GPU environment preflight reported cuda_initialized_or_queried=true before the mandatory monitor and formal CUDA-preflight child, so the zero-retry ordering contract rejects this authority set."
direction_evidence: RESULT.md,runs/flux1-vae-b200-r2-p0-selector-qualification-runtime-v6-owner-final/evidence/qualification.json,runs/flux1-vae-b200-r2-p0-selector-qualification-runtime-v6-owner-final/evidence/environment-order-failure.json
direction_reopen_trigger:
summary: "Fresh resource closure, immutable controls, and the first compiled-contract checkpoint passed, but a pre-monitor CUDA-order violation forces a source-neutral verifier-rejected FAIL."
---

# Result — FLUX VAE R2 Phase-0 selector qualification runtime-v6 owner-final

## Outcome

`FAIL / TESTED_FAIL / VERIFIER_REJECTED`. The fresh hard-GPU3 resource
closure, exact dispatch base/tree, complete immutable materialization, model
hashes, protected-source hashes, runtime-surface hashes, and initial compiled
contract all passed. The next intended non-GPU environment preflight exited 2
and recorded `cuda_initialized_or_queried: true` before the required
direct-NVML monitor and formal CUDA-preflight child existed.

That ordering is immutable scientific authority in this task. Environment
retries are zero, and the owner authorization permits neither another
qualification replay nor runtime-v7. I therefore stopped before the monitor,
watchdog, formal CUDA positive control, smoke/tests, gates, literal timing, and
selector. No metric, profile, source, default, or performance authority is
claimed; accepted selectors remain ON because this measurement made no default
change.

## Five-step decision record

1. **Memory.** I consulted `recipes/INDEX.md`, `EXPERIENCE.md`, and both
   declared recipes. `ceiling-estimates-expire-when-the-tip-moves` held because
   only one coherent fresh exact-tip authority set could count; prior runtime-v5
   gates or timing could not be stitched into this run.
   `native-fragment-reachability-gates-fuse` held because the prescribed
   selector proof required dynamic accepted/rollback counts, never flag state.
2. **Evidence.** The dispatch began at `08:33:06Z`, about six seconds after the
   authoritative GPU3 census completed at `08:32:59.832321027Z`. HEAD, task
   base, and campaign ref were all
   `1e497ab21b1f64cd4f4112d7708c5540aecccade`; the complete immutable hash
   inventory passed, as did the first compiled-contract checkpoint. The next
   process recorded the dispositive ordering failure in
   `evidence/environment-preflight.json`.
3. **Hypothesis.** The source-neutral qualification hypothesis was that the
   already-accepted selectors could be observed through one fully monitored,
   retry-free sequence, eventually proving the prescribed 18 up2 and 21
   rollback launches without changing source or defaults.
4. **Try.** No candidate was legal. Materialization and the initial contract
   check each ran once. The environment preflight ran once, returned 2, and was
   not retried. No later GPU or runtime authority was started.
5. **Judge.** A process touched or queried CUDA before the mandatory monitor and
   formal CUDA child. Under the frozen zero-retry contract this is `FAIL`, not
   the green measurement `STOP` that only a complete fresh sequence could earn.

## Immutable evidence

| Item | Result |
|---|---|
| Resource closure / GPU lease | PASS; physical GPU 3 lease, exact fresh closure |
| Commit / campaign ref / tree | PASS; exact `1e497ab...` / `e52d828...` |
| Immutable manager, prior-run, ecosystem, and runtime hashes | PASS |
| Model config / weights SHA-256 | PASS; `ad6f0a...` / `f5b59...` |
| Initial compiled-contract checkpoint | PASS, exactly once |
| Intended non-GPU environment preflight | **FAIL**, exit 2; CUDA initialized or queried |
| Monitor/watchdog/formal CUDA positive control | Not attempted after prerequisite failure |
| Smoke/tests/gates/benchmark/selector/final checkpoint | Not attempted after prerequisite failure |

The failure receipt is
`runs/flux1-vae-b200-r2-p0-selector-qualification-runtime-v6-owner-final/evidence/environment-order-failure.json`;
the complete fail-closed qualification receipt is the adjacent
`qualification.json`.

## Recipe outcomes and mutation audit

- `ceiling-estimates-expire-when-the-tip-moves=HELD`: no prior measurement was
  reused or admitted after this fresh authority set failed.
- `native-fragment-reachability-gates-fuse=HELD`: no static or flag-only
  selector claim was substituted for the dynamic proof that was never reached.

No recipe was drafted. No product source, test, recipe, index, intake,
dependency, site package, default, campaign source, or shared ledger changed.
No commit was created. The five executable controls materialized outside the
current run were removed; their exact copies and hashes remain under current
run evidence. HEAD remains at `.task-base`, with zero tracked or staged diff.

TASK-DONE flux1-vae-b200-r2-p0-selector-qualification-runtime-v6-owner-final
