---
slug: flux1-vae-b200-web-up2-tip-requal
verdict: FAIL
gate: n/a
default_on: false
win_bar_met: false
strategic_merge: false
regressions: "exclusive-GPU authority failed; no admissible gate or metric was produced"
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
recipe_outcomes: native-fragment-reachability-gates-fuse=NOT_APPLICABLE;residual-add-norm-fusion=NOT_APPLICABLE;walloss-b200-pointwise-portfolio=NOT_APPLICABLE
direction_id: flux-vae-web-up2-gn-silu-triton
direction_outcome: TESTED_FAIL
direction_reason_code: VERIFIER_REJECTED
direction_reason: "The physical UUID leased as CUDA_VISIBLE_DEVICES=0 contained foreign benchmark processes before model authority and at final audit, so TASK.md requires FAIL and forbids an admissible gate or timing claim."
direction_evidence: RESULT.md,runs/flux1-vae-b200-web-up2-tip-requal/authority-failure.md
direction_reopen_trigger: "Redispatch the unchanged exact-tip qualification only after device 0 is exclusively leased and both initial and final physical-UUID process inventories are clean."
summary: "Exact-tip qualification stopped at the mandatory exclusivity authority because foreign processes occupied the leased B200; no source, gate, or latency claim was made."
---

# Result: FAIL

This archive-only requalification is `FAIL / TESTED_FAIL /
VERIFIER_REJECTED`. The immutable task closure, package/model receipts, smoke,
focused tests, and protected-source audit all passed. The physical GPU
exclusivity authority did not: a foreign `lichangye` Python process occupied
the leased B200 before any model authority, and a later foreign GDN benchmark
still occupied the same UUID at final audit.

TASK.md explicitly makes any foreign GPU process a failure. I therefore did
not run the four gate/control lanes, the diagnostic reachability decode, the
paired rollback/default timing, or the literal benchmark. `gate: n/a` and the
blank metric fields are intentional: no gate failed, and no contaminated or
historical number is relabeled as fresh exact-tip evidence.

## Five-step decision protocol

1. **MEMORY** — I read `recipes/INDEX.md`, the three declared recipes, the
   FLUX VAE entries in `EXPERIENCE.md`, and the archived source-WIN evidence.
   The historical win remains context only. All three fresh recipe outcomes
   are `NOT_APPLICABLE`: the mandatory uncontaminated execution precondition
   failed before reachability, rounded-residual, or portfolio timing could be
   judged. This does not refute any recipe.
2. **EVIDENCE** — I used the `omoe-profiling` and CUDA optimization skills to
   fix the comparison contract. Their normal profiler escalation is superseded
   by this task's explicit ban on nsys/NCU and new candidates. The decisive
   fresh evidence is the physical-UUID inventory in
   `authority-failure.md`; the environment, imports, tests, and protected
   hashes are green, but hardware exclusivity is red.
3. **HYPOTHESIS** — The corrected exact-tip snapshot would be eligible for
   default/control, rollback/control, reachability, and timing qualification
   only if its leased B200 were exclusive. The initial process inventory
   falsified that admission hypothesis before model execution.
4. **TRY** — I materialized the byte-identical ecosystem closure, verified the
   compiled contract, probed the pinned environment, and ran both required
   smoke/focused-test passes. I made zero candidates and zero tracked edits.
   No model decode was launched after the red process inventory.
5. **JUDGE** — The contract permits only `FAIL / TESTED_FAIL` after a red
   authority. There is no performance verdict, product regression claim, or
   next-candidate recommendation. A fresh dispatch may re-run the unchanged
   qualification once the leased physical UUID is exclusive.

## Authority disposition

| Required authority | Result |
|---|---|
| Immutable base/task/contract/intake closure | PASS |
| Vendor and model receipts | PASS |
| Initial/final smoke | PASS / PASS |
| Initial/final focused tests | 72 passed / 72 passed |
| Protected-source guard and hashes | PASS; exact base match |
| Physical-GPU process inventory | **FAIL**; foreign PID 1841363 initially and PID 1907472 finally |
| Default faithful/control gates | not run; inadmissible after red exclusivity authority |
| Rollback faithful/control gates | not run; inadmissible after red exclusivity authority |
| Reachability and rounded-residual proof | not run |
| Paired A/B and literal benchmark | not run; no metric admitted |

## Delivery state

`HEAD == .task-base == e94efbf9de6a5d13172177f26319f4ee7703eb79`.
Committed, staged, and unstaged tracked diffs are empty. This measurement task
made no commit, as required; `RESULT.md` and compact evidence under `runs/**`
remain uncommitted for supervisor archival. No source, tests, recipes, index,
intake, campaign file, package, dependency, site-package, selector, or default
was modified.

TASK-DONE flux1-vae-b200-web-up2-tip-requal
