---
slug: flux1-vae-b200-r2-p0-selector-qualification
verdict: FAIL
gate: n/a
default_on: false
win_bar_met: false
strategic_merge: false
regressions: "tip-critical FLUX runtime closure mismatch: nvidia-cudnn-frontend 1.27.0 vs required 1.26.0; required pytest module absent"
metric_name:
metric_before:
metric_after:
metric_direction: lower
sla_target:
metric_level: L2
cell: 16
gate_module: omoe.gate_flux_vae
precision: bf16
fp8_baseline_attr:
recipe_outcomes: ceiling-estimates-expire-when-the-tip-moves=NOT_APPLICABLE;native-fragment-reachability-gates-fuse=NOT_APPLICABLE
direction_id: flux-vae-r2-p0-selector-qualification
direction_outcome: TESTED_FAIL
direction_reason_code: VERIFIER_REJECTED
direction_reason: "The directive-pinned R2 venv exposes nvidia-cudnn-frontend 1.27.0, but the immutable exact-tip FLUX mid-attention runtime requires 1.26.0; qualification stopped at environment preflight and produced no gate, metric, or selector-profile authority."
direction_evidence: RESULT.md,runs/flux1-vae-b200-r2-p0-selector-qualification/evidence/qualification.json
direction_reopen_trigger:
summary: "Exact-tip qualification failed closed on a tip-critical cuDNN Frontend version mismatch and a missing test runner before GPU acceptance authority."
---

# Result: FAIL

The immutable campaign tip and model receipt match the task, but the required
qualification cannot be authoritative in the directive-pinned environment.
The installed `nvidia-cudnn-frontend` is `1.27.0`, while the exact-tip native
mid-attention path fail-closes on any value other than `1.26.0`. In addition,
the exact focused-test command exits before collection because this Python has
no `pytest` module. The task forbids worker-side package or site-package repair
and declares any red or missing authority `FAIL / TESTED_FAIL`; therefore no
gate, benchmark, or selector profile was run and no performance or reachability
claim is made.

## Five-step decision protocol

1. **MEMORY** — Consulted `recipes/INDEX.md`, `EXPERIENCE.md`, and both
   task-declared recipes. Historical `16.1673 ms` and aggregate launch evidence
   were not reused as exact-tip authority.
2. **EVIDENCE** — Verified the dispatch closure, model hashes, worktree-local
   imports, vendor inventory, runtime hard pins, initial smoke, and the exact
   focused-test command. The task explicitly forbids NCU/nsys and candidate
   work, so neither was attempted.
3. **HYPOTHESIS** — Preregistered the task's falsifiable selector claim: the
   accepted arm would need `39 = 18 up2 + 21 up3` named Triton launches, two
   selected SM100 strided-dgrad launches, and one native SDPA; rollback would
   need exactly 21 up3 launches, zero selected dgrad/up2, and one native SDPA.
4. **TRY** — The vendor probe and CPU smoke passed. Environment reconciliation
   found the fail-closed cuDNN Frontend mismatch, and the exact focused suite
   failed immediately with `No module named pytest`. No source, dependency,
   selector, default, or package was changed.
5. **JUDGE** — The qualification is `FAIL / TESTED_FAIL / VERIFIER_REJECTED`.
   Gate, metric, and selector-profile authority are all false; partial or prior
   observations are not a denominator and do not qualify the accepted tip.

## Environment and preflight evidence

| component | observed | required/status |
|---|---|---|
| Python | `3.12.3` | directive venv; recorded, not claimed byte-identical to predecessor |
| torch / CUDA | `2.11.0+cu130` / `13.0` | exact-tip pin matches |
| Triton | `3.6.0` | present |
| Diffusers | `0.39.0` from the R2 overlay | present |
| cuDNN Frontend | `1.27.0` | **FAIL**, exact-tip pin is `1.26.0` |
| cuDNN backend | distribution `9.19.0.56`, runtime API `91900` | exact-tip backend pin matches |
| FlashInfer | `0.6.14` | present |
| DeepGEMM | `0.1.4.post1` | present |
| sgl-kernel | `0.4.4` | present |
| SGLang | absent | recorded; not tip-critical for this FLUX closure |
| pytest | absent | **FAIL**, required focused command cannot collect |

`ANE_MODEL_DIR`, the venv, overlay `PYTHONPATH`, `TMPDIR`, and
`CUDA_VISIBLE_DEVICES=1` match the directive. All 66 discovered `omoe` modules
resolved inside this task worktree. Model config and weights matched
`ad6f0acb...d4e6b5` and `f5b59a26...d40a3` exactly.

## Authority ledger

| authority | result | consequence |
|---|---|---|
| vendor probe | PASS | complete inventory preserved |
| initial `python -m omoe.smoke` | PASS | imports, CPU op harness, recipe schema green |
| exact four-file focused suite | **FAIL** | Python reports `No module named pytest` |
| accepted gate / negative control / combined rollback gate | NOT RUN | terminal preflight failure; no retry or environment repair authorized |
| literal median-of-5 benchmark | NOT RUN | `metric_before` and `metric_after` intentionally empty |
| bounded two-arm torch-profiler diagnostic | NOT RUN | no selector launch-count authority |
| final smoke | PASS | worktree imports and recipe schema remain green |
| protected-source guard / compiled contract | PASS | oracle untouched; v2 contract still exact |
| final focused suite | NOT RUN | same missing runner; repeating cannot repair the precondition |

The full machine-readable receipt is
`runs/flux1-vae-b200-r2-p0-selector-qualification/evidence/qualification.json`.
It explicitly sets `metric_profile_authority: false`, leaves all selector
counts null, and binds the raw vendor, smoke, test, environment, and audit
receipts.

## Recipe outcomes

- `ceiling-estimates-expire-when-the-tip-moves=NOT_APPLICABLE`: the required
  fresh metric never became runnable, so this task neither validates nor
  overturns a ceiling estimate. Its procedural warning was honored by refusing
  to reuse the predecessor median.
- `native-fragment-reachability-gates-fuse=NOT_APPLICABLE`: the two-arm
  execution ledger was not run after the terminal preflight failure. No flag or
  static source call is presented as reachability evidence.

## Immutable closure and hygiene

- `HEAD == .task-base == campaign/flux1-vae-b200-web-continuation-r2 ==
  1e497ab21b1f64cd4f4112d7708c5540aecccade`; tree
  `e52d8285f92fc48c51864553a04da6f5b76f4e33`.
- TASK, compiled contract, direction snapshot, and intake hashes are
  `ed5c25ab...56bd5`, `8adb4231...d9cf`, `25d7142e...4018`, and
  `af88f62f...b807` respectively. All nine manager-owned control files match
  the canonical checkout byte-for-byte.
- Physical GPU 1 is NVIDIA B200
  `sha256:2e6b38ab064dc71498f6c23737ea4783d292d59f717055f015b6ac4b643945b0`; recorded process inventories
  contained no foreign process.
- Initial/final guard and contract validation pass. There are zero tracked or
  staged changes, zero commits after `.task-base`, and no source/default/test/
  recipe/index/intake/ledger/dependency/site-package mutation. Only required
  untracked control and runtime evidence artifacts plus this uncommitted report
  are present.
- The task closed within its 90-minute hard wall. No worker commit is created,
  as required for this archive-only measurement task.

TASK-DONE flux1-vae-b200-r2-p0-selector-qualification
