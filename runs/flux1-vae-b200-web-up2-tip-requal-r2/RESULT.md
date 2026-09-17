---
slug: flux1-vae-b200-web-up2-tip-requal-r2
verdict: FAIL
gate: n/a
default_on: false
win_bar_met: false
strategic_merge: false
regressions: "GPU exclusivity authority failed; no admissible gate or metric was produced"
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
direction_reason: "A foreign process appeared on the leased physical UUID immediately before model authority and every bounded re-admission inventory remained red through expiry, so TASK.md forbids an admissible gate or timing claim."
direction_evidence: RESULT.md,runs/flux1-vae-b200-web-up2-tip-requal-r2/authority-failure.md
direction_reopen_trigger: "Run the unchanged exact-tip qualification only in a newly authorized session whose leased physical UUID satisfies two consecutive clean inventories before model work."
summary: "Exact-tip qualification failed the mandatory leased-GPU exclusivity authority; no source, gate, reachability, or latency result was admitted."
---

# Result: FAIL

This archive-only exact-tip requalification is `FAIL / TESTED_FAIL /
VERIFIER_REJECTED`. Immutable closure, package/model receipts, smoke, 72
focused tests, and protected-source checks passed. GPU exclusivity did not: a
foreign process appeared on the leased B200 immediately before model authority,
and the bounded re-admission window expired without two clean inventories.

`gate: n/a` and blank metrics are intentional. One faithful gate process was
inadvertently launched after its precheck printed a foreign-process row; its
output is explicitly inadmissible and discarded. No remaining gate/control
lane, diagnostic decode, paired timing, or literal benchmark was run, and no
contaminated or historical value is relabeled as fresh evidence.

## Five-step decision protocol

1. **MEMORY** — Consulted `recipes/INDEX.md`, `EXPERIENCE.md`, and all three
   declared recipes before execution. Their historical findings remain context
   only. Fresh classifications are all `NOT_APPLICABLE` because uncontaminated
   execution never reached the recipe-specific reachability, rounded-residual,
   or portfolio timing authorities; this result refutes none of them.
2. **EVIDENCE** — Used the `omoe-profiling` and CUDA timing-contract skills to
   fix the evidence ladder. TASK.md's measurement-only contract superseded
   normal nsys/NCU escalation. The decisive evidence is the physical-UUID
   process inventory in `authority-failure.md`; all CPU-safe authorities are
   green and resource admission is red.
3. **HYPOTHESIS** — The integrated tip is eligible for faithful/control,
   rollback/control, reachability, and paired/literal timing only under an
   exclusive leased B200. The immediate pre-authority inventory falsified that
   admission hypothesis.
4. **TRY** — Materialized the five byte-identical ecosystem controls, checked
   the compiled contract, probed the pinned environment, and ran initial/final
   smoke, 72 focused tests, and oracle guards. No candidate, tracked edit,
   package mutation, nsys, or NCU run was made.
5. **JUDGE** — The contract permits only `FAIL / TESTED_FAIL` after this red
   authority. There is no performance verdict, regression claim, strategic
   merge, or next-candidate recommendation.

## Authority disposition

| required authority | result |
|---|---|
| Base/HEAD/tree, task/contract, and ecosystem closure | PASS |
| Vendor, package, model, selector, and device receipts | PASS |
| Initial/final smoke | PASS / PASS |
| Initial/final focused tests | 72 passed / 72 passed |
| Initial/final protected-source guard | PASS / PASS |
| Physical-GPU admission | **FAIL**; foreign PIDs persisted through bounded expiry |
| Four faithful/control lanes | no admissible result; one contaminated faithful process discarded, three not run |
| Default/rollback reachability | not run |
| Paired A/B and literal front-matter benchmark | not run; no metric admitted |

## Delivery state

`HEAD == .task-base == e94efbf9de6a5d13172177f26319f4ee7703eb79`.
Committed, staged, and unstaged tracked diffs are empty. This measurement task
made no commit, as required. `RESULT.md` and compact evidence under `runs/**`
remain uncommitted for supervisor archival; no source/default was changed.

TASK-DONE flux1-vae-b200-web-up2-tip-requal-r2
