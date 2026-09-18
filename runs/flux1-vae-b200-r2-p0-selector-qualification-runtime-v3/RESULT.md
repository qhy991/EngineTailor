---
slug: flux1-vae-b200-r2-p0-selector-qualification-runtime-v3
verdict: FAIL
gate: FAIL
default_on: false
win_bar_met: false
strategic_merge: false
regressions: task-start external-driver contamination; final smoke failed under the unactivated user-local Python command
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
recipe_outcomes: ceiling-estimates-expire-when-the-tip-moves=HELD;native-fragment-reachability-gates-fuse=NOT_APPLICABLE
direction_id: flux-vae-r2-p0-selector-qualification
direction_outcome: TESTED_FAIL
direction_reason_code: VERIFIER_REJECTED
direction_reason: "The one-shot task-start receipt found every forbidden PID and both forbidden external-driver command predicates, so the no-retry contract rejected qualification before any CUDA authority; the later final smoke also failed without the pinned interpreter."
direction_evidence: RESULT.md,runs/flux1-vae-b200-r2-p0-selector-qualification-runtime-v3/evidence/qualification.json,runs/flux1-vae-b200-r2-p0-selector-qualification-runtime-v3/evidence/process-task-start.json
direction_reopen_trigger:
summary: "Runtime-v3 failed closed at task start on explicit external-driver contamination; no gate, metric, selector count, source, or default conclusion is claimed."
---

# Result — FLUX VAE R2 Phase-0 selector qualification runtime-v3

## Outcome

`FAIL / TESTED_FAIL`. The exact dispatch tip, resource-closure freshness,
manager-control hashes, and initial compiled contract were valid. The required
one-shot task-start inventory then found all four PIDs that TASK.md explicitly
requires absent (`878495`, `878521`, `878523`, and `881151`) and five live
commands matching the two forbidden external-driver predicates. This is a
terminal contamination event under the zero-retry contract.

Physical GPU 3 itself was idle at that receipt: UUID
`sha256:d52a8965cb16039f8981cf945b49554622a612cc970f45f5f5b3945109d1921b`, 4 MiB reported used, 0% utilization,
and no compute application. That does not cure the independent global command
predicate failure. I did not wait for the processes to disappear, rerun the
receipt, start the CUDA preflight, run a gate, collect timing, or invoke the
selector launcher.

The configured gate is therefore missing and cannot be accepted. There is no
fresh `vae_decode_ms`, no selector execution proof, no performance conclusion,
and no source or default change.

## Five-step decision record

1. **Memory.** I consulted `recipes/INDEX.md` and both task-declared recipes.
   `ceiling-estimates-expire-when-the-tip-moves` prohibited reusing the
   quarantined runtime-v1 timing as a current denominator.
   `native-fragment-reachability-gates-fuse` required complete dynamic
   accepted/rollback counts rather than selector flags or static source.
2. **Evidence.** The task and compiled contract hashes, exact commit/tree,
   direction snapshot, intake, 16 manager controls, model files, protected
   source, recipes, lease identity, and the one-shot physical/global process
   receipt were recorded. The task-start receipt is the decisive evidence.
3. **Hypothesis.** A clean one-shot qualification would have produced accepted
   Welford counts `(10,3,13,13)=39`, rollback `(5,2,7,7)=21`, differential
   `(5,1,6,6)=18`, two versus zero selected strided-dgrad launches, and one
   native SM100 SDPA launch in each arm without input or model-state mutation.
4. **Try.** The mandatory pre-CUDA receipt ran once. It observed the four
   forbidden PIDs and five predicate-matching commands, including the external
   driver and a relaunched `kda15-gpu` evaluation descendant. The receipt
   exited nonzero before any CUDA authority. No retry was used.
5. **Judge.** TASK.md makes this contamination terminal. The selector
   hypothesis is untested, `metric_profile_authority` is false, and the only
   admissible disposition is `FAIL / TESTED_FAIL` with no metric, headroom,
   candidate, source, or default claim.

## Immutable closure and process evidence

| Item | Recorded value |
|---|---|
| Dispatch commit / campaign ref | `1e497ab21b1f64cd4f4112d7708c5540aecccade` |
| Dispatch tree | `e52d8285f92fc48c51864553a04da6f5b76f4e33` |
| Task / contract SHA-256 | `82f08b28d64fb4384aec3a51a881b8b2d24e5c9fd7571d6e56cd94f6a3aa1f20` / `1c1c4e3eda6207e5afa4dfec8ea4c84fd90375232c591d9dc036a3ce107aa085` |
| Direction / intake SHA-256 | `ffe9b6c772ce22c39d7ca7cc009f46c7d299a30b71e4f6716a7671afd027a761` / `af88f62f1899309fbccd4f198fb1e8411e9c07d2fe93c6517a5b2d726500b807` |
| Resource closure → worker start | `2026-08-09T03:57:12Z` → `2026-08-09T03:59:19Z`, 127 seconds (limit 300) |
| Lease | physical GPU 3, UUID `sha256:d52a8965cb16039f8981cf945b49554622a612cc970f45f5f5b3945109d1921b` |
| Model config / weights SHA-256 | `ad6f0acb584ceb3d136d1e32b684dec65db24bffe9223df2bac0b45539d4e6b5` / `f5b59a26851551b67ae1fe58d32e76486e1e812def4696a4bea97f16604d40a3` |
| Task-start process receipt | `evidence/process-task-start.json` |
| Complete failure receipt | `evidence/qualification.json` |

The full process receipt preserves PID, PPID, PGID, command, and attempted
cwd/ancestry collection. The external processes belong to another user, so
`/proc/<pid>/cwd` and ancestry reads were permission-denied; the commands and
relationships remained visible through the system process inventory and were
already sufficient to trip the exact predicates.

## Authority ledger

| Authority | Outcome |
|---|---|
| Manager controls and hashes | PASS, all 16 exact |
| Initial compiled contract | PASS |
| Task-start resource/process precondition | **CONTAMINATED; one attempt, no retry** |
| Continuous monitor | NOT STARTED; no CUDA authority followed the terminal precondition |
| CUDA stream/BF16 matmul and vendor probe | NOT RUN |
| Initial smoke and 101 focused tests | NOT RUN |
| Accepted gate / negative control / rollback gate | NOT RUN |
| Literal median-of-five / selector profile | NOT RUN |
| Final smoke | FAIL; no retry |
| Final focused tests / final compiled contract | NOT RUN after failed smoke |
| Static source, control, model, and git audit | PASS |

The final smoke was attempted once with the prescribed foreground `pipefail`
and `tee` shape. The command resolved `$HOME/.local/bin/python`
instead of the required venv interpreter, loaded user-local Torch, failed its
imports, and emitted no `SMOKE PASS`. TASK.md forbids a smoke retry and forbids
continuing to the focused tests after a failed smoke, so neither was attempted
again. This is independently disqualifying, although the earlier task-start
contamination had already made qualification impossible.

## Metric and selector disposition

No gate, CUDA-event sample, `RESULT_JSON`, GPU-busy profile, bucket table,
untruncated CUDA symbol ledger, accepted/rollback state fingerprint, or selector
count was produced. The required selector values remain preregistered
hypotheses, not observations. `metric_before` and `metric_after` are therefore
blank, and `metric_profile_authority` is false.

## Recipe outcomes

- `ceiling-estimates-expire-when-the-tip-moves=HELD`: no runtime-v1/v2 timing
  was reused after this dispatch, and no stale denominator was admitted.
- `native-fragment-reachability-gates-fuse=NOT_APPLICABLE`: no profiler arm
  ran, so flags and static source were not mislabeled as observed reachability.

No recipe was edited because this resource/environment failure adds no new
optimization mechanism.

## Mutation and handoff audit

No product source, test, recipe, index, intake, dependency, site package,
default, campaign file, or shared ledger changed. No commit was created:
`.task-base == HEAD == campaign ref`, commits after base are zero, and tracked
and staged diffs are empty. All 16 manager-provided copies were hash-bound in
the evidence and removed before handoff; their canonical sources remain in
`$HOME/Agents-Native-Engine`. The retained task artifacts are the
uncommitted root result and current-run evidence under `runs/**`.

TASK-DONE flux1-vae-b200-r2-p0-selector-qualification-runtime-v3
