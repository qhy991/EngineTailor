---
slug: flux1-vae-b200-r2-p0-selector-qualification-runtime-v6
verdict: FAIL
gate: n/a
default_on: false
win_bar_met: false
strategic_merge: false
regressions: dispatch lease 0 contradicts the task's frozen physical-GPU-3 resource closure; the initial compiled-contract authority also failed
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
direction_reason: "The immutable dispatch lease is 0 while TASK.md requires lease 3 and forbids override, so no legal GPU authority could start; the exact initial compiled-contract command was also red under the zero-retry contract."
direction_evidence: RESULT.md,runs/flux1-vae-b200-r2-p0-selector-qualification-runtime-v6/evidence/qualification.json
direction_reopen_trigger:
summary: "Fail-closed before CUDA: the dispatch lease contradicts the frozen GPU-3 task, so runtime-v6 has no gate, metric, profile, source, or default authority."
---

# Result — FLUX VAE R2 Phase-0 selector qualification runtime-v6

## Outcome

`FAIL / TESTED_FAIL / VERIFIER_REJECTED`. The immutable worker dispatch exposes
`CUDA_VISIBLE_DEVICES=0` and records `.gpu-lease=0`; the frozen task and manager
resource closure require both values to equal `3` for physical GPU 3, UUID
`sha256:d52a8965cb16039f8981cf945b49554622a612cc970f45f5f5b3945109d1921b`. The worker addendum forbids
overriding the dispatch-owned lease. Using device 0 would violate the task, and
changing to device 3 would violate the dispatch boundary, so no legal CUDA or
NVML authority exists in this worktree.

The resource-closure freshness check itself passed: the final census was
`2026-08-09T06:29:46Z`, the worker started at `06:33:30Z`, and the 224-second
gap is below 300 seconds. That does not cure the device-identity mismatch.

Independently, the exact initial compiled-contract command exited 1 because the
broad ecosystem snapshot transitively pinned by the intake had not been
materialized by the task's enumerated copy list. After the transitive snapshot
and review pins were copied, a second invocation passed. The task permits zero
environment/authority retries, so the second result is retained as a diagnostic
and cannot erase the initial failure.

No CUDA, NVML, `nvidia-smi`, smoke, pytest, gate, benchmark, selector, NCU, or
nsys command ran. No runtime-v5 result was stitched into runtime-v6. Therefore
`metric_profile_authority` is false, the gate is `n/a`, and this task makes no
metric, profile, performance, headroom, candidate, source, or default-change
claim. Per the task's fail-closed rule, it does not propose runtime-v7.

## Five-step decision record

1. **Memory.** I consulted `recipes/INDEX.md`, `EXPERIENCE.md`, and both
   task-declared recipes. `ceiling-estimates-expire-when-the-tip-moves` held:
   runtime-v5 evidence could not be reused as a fresh exact-tip authority.
   `native-fragment-reachability-gates-fuse` held: selector flags cannot replace
   live accepted-versus-rollback execution counts.
2. **Evidence.** I bound the dispatch commit/tree, task and compiled-contract
   hashes, model hashes, 14 enumerated controls, six transitive ecosystem pins,
   12 protected source hashes, three recipe hashes, runtime-surface hashes, and
   the closure-to-start interval. The decisive readings were task-required
   lease `3` versus dispatch lease/environment `0`, plus the red exact initial
   compiled-contract command.
3. **Hypothesis.** Runtime-v6 could produce one coherent qualification only if
   the worker's immutable lease matched the resource closure and the initial
   compiled contract passed. Both are pre-registered, falsifiable prerequisites.
4. **Try.** Read-only materialization and hash checks were performed. The lease
   equality check failed. The initial contract check also failed; its later
   diagnostic pass is explicitly non-authoritative. The mandatory GPU sequence
   was not started because either available device choice would violate a
   governing constraint.
5. **Judge.** A red or missing authority is dispositive under the zero-retry
   contract. The result is `FAIL`, not `STOP`, with no admitted metric or
   selector proof and no source/default change.

## Immutable closure and authority ledger

| Item | Observed result |
|---|---|
| HEAD / `.task-base` / campaign ref | `1e497ab21b1f64cd4f4112d7708c5540aecccade` / exact |
| Dispatch tree | `e52d8285f92fc48c51864553a04da6f5b76f4e33` |
| Task / contract SHA-256 | `23747f370e259caf8999fe0ce68c2ce243bdcda999f58f1bf21b4a874bdbe1e8` / `67278b3c3ec69c1c094387c31d42169c62827ef103cee8eb6b6ef37b9f956c14` |
| Model config / weights SHA-256 | `ad6f0acb584ceb3d136d1e32b684dec65db24bffe9223df2bac0b45539d4e6b5` / `f5b59a26851551b67ae1fe58d32e76486e1e812def4696a4bea97f16604d40a3` |
| Resource-closure freshness | PASS, 224 seconds ≤ 300 |
| Required vs observed lease | **FAIL**, `3` vs `0` |
| 14 enumerated immutable inputs | PASS, exact hashes |
| Five executable evidence copies | PASS, exact hashes |
| Initial compiled-contract command | **FAIL**, missing transitive broad snapshot |
| Second compiled-contract invocation | PASS diagnostic, not admitted; retry used |
| Monitor/watchdog/CUDA positive control | not attempted, illegal lease |
| Smoke/tests/three gate lanes | not attempted |
| Literal benchmark/selector process | not attempted |
| Metric/profile authority | false |

The full fail-closed receipt is
`runs/flux1-vae-b200-r2-p0-selector-qualification-runtime-v6/evidence/qualification.json`.

## Recipe outcomes and mutation audit

- `ceiling-estimates-expire-when-the-tip-moves=HELD`: it prevented stitching
  runtime-v5's otherwise-useful measurements into this run; only a coherent
  fresh exact-tip authority could qualify the denominator.
- `native-fragment-reachability-gates-fuse=HELD`: the required selector proof
  depends on live per-arm symbol/count evidence, not source flags. Since the
  precondition failed, no such proof is claimed.

No recipe was drafted because this is a campaign-specific qualification
failure, not a reusable target-runtime mechanism. No product source, test,
recipe, index, intake content, dependency, site package, default, campaign
ledger, or shared ledger changed. No commit was created; this read-only
measurement task remains exactly at its dispatch base. `RESULT.md` and all
`runs/**` evidence remain uncommitted.

TASK-DONE flux1-vae-b200-r2-p0-selector-qualification-runtime-v6
