# OBJECTIVE — Wall-OSS-0.5 / B200 kernel-level megakernel continuation

## Owner authorization

- The owner explicitly authorized this continuation on 2026-07-29.
- Create a new coverage-v1 campaign. Do not rewrite or force-reopen
  `walloss05-b200-action-megakernel`: it is terminal, its 48-hour budget has
  expired, and it predates the R4--R12 evidence.
- Treat the old campaign, R4--R12 worktrees, run artifacts, and current
  repository documents as predecessor evidence. Do not count them as newly
  dispatched work.

## Fixed target

| Field | Value |
|---|---|
| Model | `x-square-robot/wall-oss-0.5` |
| Checkpoint | `$HOME/walloss/models/wall-oss-0.5` |
| Checkpoint revision | `b7dc23a82dbf70a65859c9fdd596703234597028` |
| Wall-X | `$HOME/walloss/wall-x` at `6764e8f12f320819e86d5476b3ed68fb8f45b43c` |
| Environment | `$HOME/walloss/conda-envs/wallx` |
| Hardware | 1 NVIDIA B200, SM100 |
| Workload | B=1, two 448x448 cameras, H=32, D=26, ten flow steps, native BF16, TF32 off |
| Primary metric | synchronized `e2e_action_chunk_ms`, lower is better |
| Primary interval | already-constructed model input through final normalized GPU action |
| Correctness | unchanged `omoe.gate_walloss` faithful gate and negative control |

The external Wall-X checkout, checkpoint, oracle, judges, and benchmark
acceptance semantics are immutable.

## Accepted predecessor and rollback

The branch-local accepted optimum is R11:

- worktree:
  `$HOME/ane-walloss05-b200-prepared-padding-r11`
- commit: `b03bb8bef1b10cc1f4965bf22b910d8808bab3b1`
- paired R9 to R11: `85.220581 -> 80.212460 ms`
- saved: `5.008121 ms / 5.876657%`
- final GPU busy: about `72.090 ms`
- structure: one vision CUDA Graph followed by one action CUDA Graph, with a
  certified prepared boundary

R11 is branch-local and default-off. It is not known to be present on `main`.
The Manager must independently audit the R11 source and artifacts and explicitly
choose a valid derivation/integration base. Never silently assume `main` is R11.

R12 is a measured STOP:

- worktree:
  `$HOME/ane-walloss05-b200-whole-call-graph-r12`
- one non-nested whole-call graph, one `cudaGraphLaunch`, 19,839 child kernels
- paired `80.050808 -> 81.864988 ms`
- regression: `1.814180 ms / 2.266286%`

Do not repeat whole-call graph enlargement. R11 remains the rollback unless a
new candidate passes independent acceptance.

## Scientific goal

Move from graph-level execution aggregation toward measured kernel-level
megakernel optimization. The objective is to reduce:

1. graph child-kernel count;
2. GPU busy time;
3. intermediate global-memory round trips;
4. synchronization or materialization at operator boundaries.

Reducing `cudaGraphLaunch` count alone is not a kernel-level megakernel result.
Do not call a candidate a megakernel unless its fusion/persistence boundary and
remaining child-kernel topology are explicitly reported.

Prefer bounded, composable megakernels over a slogan-driven whole-model kernel.
Do not begin with a 36-layer by 10-flow-step monolith.

## Measurement contract

For every performance candidate:

- compare against an independently requalified R11-derived current tip;
- use one resident GPU and an order-balanced same-session A/B or AB/BA;
- use at least two warmups and at least five synchronized samples per arm;
- record every raw sample, median, min/max, order, GPU busy, child-kernel
  count, graph launches, kernels outside graphs, and relevant memory traffic;
- require a primary WIN of at least 5% lower `e2e_action_chunk_ms`;
- require the improvement to exceed `max(2%, 2 ms)` noise;
- run guard, smoke, family gate, negative control, candidate kill-switch
  control, and independent verification before merge;
- keep every candidate explicit and default-off until independently accepted.

The primary benchmark continues to exclude processor/input construction so
that it remains comparable with R6--R12.

Add secondary stage timing for:

1. raw image decode, if the input actually begins as encoded bytes;
2. resize/crop/color/layout/normalize and tensor construction;
3. CPU-to-GPU transfer;
4. vision execution;
5. action execution;
6. final postprocessing.

The existing seeded NumPy input has no JPEG/video decode. Do not report
camera-to-action latency unless a real raw-image interval is implemented and
measured. Secondary preprocessing work cannot change the primary acceptance
interval without a separately versioned metric.

## Mandatory predecessor reading

Before planning or dispatch, read:

- `AGENTS.md`
- `PHILOSOPHY.md`
- `EXPERIENCE.md`
- `recipes/INDEX.md` and every target-relevant recipe
- `docs/WALLOSS-B200-OMOE-TRAJECTORY.md`
- `docs/WALLOSS-NEXT-TWO-EXPERIMENTS-ANALYSIS.md`
- `docs/MEGAKERNEL-AS-MODEL-OPTIMIZATION-THESIS.md`
- `docs/EXPERIENCE-GROUNDED-MANAGER-DIRECTION-COVERAGE.md`
- old campaign state, PLAN, tasks, events, and artifacts
- R11 and R12 source, RESULT, raw measurements, and manifests

Consult these local KernelWiki sources as hypothesis evidence:

- `technique-persistent-kernels`
- `technique-kernel-fusion`
- `pr-flashinfer-1668`
- `lang-cute-dsl`

KernelWiki evidence does not authorize integration. Exact Wall-OSS shapes and
end-to-end measurements do.

## Initial direction inventory

The Manager must register, prioritize, and ultimately disposition at least the
following directions. It may split them after source/profile evidence.

### D1 — same-epoch R11 arithmetic attribution

Freeze a current-epoch R11 baseline and determine where the roughly 72.09 ms
GPU busy is spent. Produce a causal stage/kernel census that separates vision,
step-0 prefix/KV work, steps 1--9, attention, GEMM, normalization, activation,
fixed-index glue, solver updates, and graph overhead.

This is measurement work, not a performance WIN. It is the evidence gate for
all arithmetic candidates.

### D2 — native-GQA attention

Test whether the current expanded-GQA dataflow has at least 4.1 ms of
recoverable end-to-end ceiling. Only then build an isolated numerical and
performance prototype. Only integrate with an R11-derived graph if the
isolated result and role coverage project to the 5% end-to-end bar.

### D3 — bounded action persistent or megakernel runner

Explore one layer, one flow step, or another profile-supported bounded region.
Candidate regions may fuse fixed-index glue, solver updates, residual work, or
compatible epilogues. Explicitly model register, SMEM/TMEM, occupancy, grid
synchronization, and graph-capture constraints.

CLC is eligible only when the exact output tile count is at least roughly
2--3 times the SM count and an isolated measurement beats the simpler
scheduler. A B200 label is not sufficient evidence for CLC.

### D4 — SwiGLU or gate-up epilogue fusion

Reopen only after the current profile shows enough residual share. Prefer
source-level epilogue fusion that removes an intermediate write/read. Preserve
the exact Wall-OSS expert-width and token-type behavior; do not substitute a
homogeneous grouped-MoE formulation.

### D5 — exact-shape SM100 BF16 GEMM

Benchmark the actual Wall shapes, including:

- `(32x1024) x (1024x2560)`
- `(32x2048) x (2048x1024)`
- `(32x1024) x (1024x4096)`

TGV/CUTLASS/CuTe-DSL is eligible for integration only when an exact shape
shows at least 1.20x isolated speedup over the selected baseline kernel and
measured invocation coverage projects to at least 5% end-to-end improvement.

### D6 — GPU image preprocessing fusion

First measure the secondary preprocessing interval. Explore a fused GPU
preprocessor only if it has material full-pipeline share. Report it separately
from the model-compute megakernel result.

### D7 — Manager-autonomous discoveries

The Manager may register any target-valid, evidence-backed, falsifiable new
direction derived from current profiling, source inspection, hardware
features, or composition of prior mechanisms. The list above is a starting
frontier, not a closed menu.

## Experience-grounded autonomous coverage

Use coverage policy v1:

1. snapshot all recipes and relevant historical experience;
2. explicitly classify each item as relevant, not applicable, or subsumed,
   with evidence;
3. register every relevant inherited direction;
4. register every Manager- or worker-discovered direction;
5. attach a structured outcome to every worker;
6. use `parked` only with a concrete reopen trigger;
7. use an evidence-backed skip when the precondition or projected ceiling is
   false;
8. never silently drop a direction.

Historical experience is a prior, not a closed checklist. The Manager retains
full autonomy to reorder directions and invent new ones, but must explain every
non-adoption.

The campaign may finish only when:

- all target-relevant memory directions have a disposition;
- all Manager/worker directions have a disposition;
- there are no unresolved, parked, or blocked directions;
- the active frontier has no eligible direction with a projected 5% ceiling;
- a final synthesis pass finds no additional evidence-backed direction;
- the frontier-closure artifact and final scoreboard are recorded.

Budget exhaustion or repeated STOPs trigger an evidence-backed replan. They do
not excuse silent direction omission.

## Execution rules

- One dependent worker at a time on one leased B200.
- Use Codex workers with non-fast mode and ultra reasoning effort.
- Preserve the owner's dirty `main` changes. Workers must use isolated
  worktrees and surgical diffs.
- Do not install or upgrade the shared environment.
- Do not edit external Wall-X, checkpoint files, oracle, judges, or acceptance
  semantics.
- Never merge on a worker's claim alone.
- Archive every tested outcome and preserve rejected variants with their
  measured verdict.

## Immediate action

1. Create a new continuation campaign from this OBJECTIVE with a fresh,
   explicit budget.
2. Write its PLAN and baseline/derivation audit.
3. Sync memory and register the initial direction frontier.
4. Dispatch the first bounded worker supported by current evidence. D1 is the
   default first task unless the independent artifact audit proves an even
   more immediate prerequisite.
5. Continue supervising, verifying, recording, replanning, and dispatching
   until the coverage-based terminal condition is legitimately satisfied.
