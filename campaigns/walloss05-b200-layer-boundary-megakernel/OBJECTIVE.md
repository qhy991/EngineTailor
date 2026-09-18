# OBJECTIVE — Wall-OSS-0.5 / B200 layer-boundary megakernel

## Owner authorization

- The owner explicitly authorized a new OMOE campaign on 2026-07-30.
- Start it only through `orchestrate/campaign/loop_start.sh`, with a persistent
  Codex `/goal` manager and the deterministic supervisor.
- Use Codex `gpt-5.6-sol`, `xhigh` reasoning effort, and Fast mode disabled for
  both manager and workers.
- This is a new research campaign. Preserve the completed
  `walloss05-b200-ptx-sass-operator-optimization` campaign and treat all of its
  tasks, results, exact-artifact profiles, negative results, and frontier
  closure as predecessor evidence. Do not force-reopen or silently repeat it.

## Fixed target

| Field | Value |
|---|---|
| Model | `x-square-robot/wall-oss-0.5` |
| Checkpoint | `$HOME/walloss/models/wall-oss-0.5` |
| Checkpoint revision | `b7dc23a82dbf70a65859c9fdd596703234597028` |
| Prepared Wall-X | `$HOME/walloss/wall-x-prepared-padding-r11` at `334c872832e3a10332054b6044b8a7127194f68e` |
| Environment | `$HOME/walloss/conda-envs/wallx` |
| Hardware | one leased NVIDIA B200, SM100 |
| Workload | B=1, two 448x448 cameras, H=32, D=26, ten flow steps, native BF16, TF32 off |
| Primary metric | synchronized `e2e_action_chunk_ms`, lower is better |
| Primary interval | already-constructed model inputs through final normalized GPU action |
| Correctness | unchanged `omoe.gate_walloss` faithful gate and negative control |

The oracle, gate, harness, benchmark semantics, external Wall-X checkout,
checkpoint, and stock shared environment are immutable.

## Accepted starting state and classification

The accepted current tip from the predecessor campaign is:

- paired final latency: `44.578466 -> 41.471683 ms`;
- final 5% admission bar: `2.073584 ms`;
- final vision graph body: `4.066619 ms` GPU busy;
- final action graph body: `25.972847 ms` GPU busy;
- topology: one compiled vision CUDA Graph followed by one compiled action
  CUDA Graph;
- current classification: graph-level bounded fusion, not a genuine
  persistent or layer-boundary megakernel.

Read the exact predecessor closure and results before planning:

- `campaigns/walloss05-b200-ptx-sass-operator-optimization/manager-evidence/final-saturation-closure.md`
- `runs/walloss05-b200-m32-gemm-epilogue-p4/RESULT.md`
- `runs/walloss05-b200-native-gqa-fa2-audit-p5/RESULT.md`
- `runs/walloss05-b200-postfix-compile-fusion-p6/RESULT.md`
- `runs/walloss05-b200-full-step-compile-p7/RESULT.md`
- `runs/walloss05-b200-vision-compile-p8/RESULT.md`

The predecessor campaign legitimately saturated its own PTX/SASS
operator-optimization premise. This campaign may continue only by testing a
new premise: a source-controlled SM100 backend or ABI/graph-break repair that
eliminates intermediate operator boundaries and global-memory materialization.

## Scientific question

Can a dependency-closed Wall-OSS layer region on B200 be implemented as a
genuine bounded megakernel, or as a source-controlled fused backend boundary,
that removes enough `cat`, `copy`, mRoPE, attention, epilogue, residual, or
normalization traffic to improve synchronized end-to-end action latency by at
least 5% while preserving the faithful gate?

A candidate is not a megakernel merely because it is inside one CUDA Graph.
For every candidate, report:

1. the exact producer-to-consumer fusion or persistence boundary;
2. the number and identity of child kernels removed or retained;
3. intermediate global-memory round trips removed;
4. synchronization and cross-CTA coordination introduced;
5. PTX/SASS and ptxas resource evidence from the exact binary;
6. paired end-to-end latency and correctness.

Prefer one transformer-layer or one dependency-closed sublayer boundary over a
whole-model persistent kernel.

## Quantitative admission model

At the accepted `41.471683 ms` tip:

- default 5% WIN bar: `2.073584 ms`;
- action `cat`: about `1.86184 ms`;
- all direct/generated copies: about `2.105789 ms`;
- mRoPE: about `0.97948 ms`;
- `cat + copy`: about `3.967629 ms`;
- `cat + copy + mRoPE`: about `4.947109 ms`;
- FA2 split + combine: about `3.85562 ms`;
- residual/RMSNorm family: about `2.31973 ms`.

Consequences:

- deleting all `cat + copy` permits at most about `1.894045 ms` of added math
  backend latency while still clearing the default bar;
- additionally deleting mRoPE permits at most about `2.873525 ms` of added
  backend latency;
- the predecessor plain Triton M=32 GEMM candidate regressed the exact M=32
  bucket by about `5.162536 ms`, so that implementation cannot satisfy either
  budget;
- no single surviving vision kernel family reaches the bar; a vision candidate
  must conservatively remove more than half of the compiled vision body.

Before implementation, every direction must identify a conservative,
dependency-closed recoverable amount of at least `2.073584 ms`. An optimistic
zero-work fantasy is not admissible.

A 2--3% result may be retained as research evidence or a default-off strategic
ENABLE only when it is independently verified, reusable, and names a concrete
consumer. It does not replace the 5% default-WIN bar.

## Mandatory predecessor and method reading

Before dispatch, read and cite:

- `AGENTS.md`
- `PHILOSOPHY.md`
- `EXPERIENCE.md`
- `recipes/INDEX.md` and all target-relevant recipes
- `docs/WALLOSS-B200-OMOE-TRAJECTORY.md`
- `docs/WALLOSS-NEXT-TWO-EXPERIMENTS-ANALYSIS.md`
- `docs/MEGAKERNEL-AS-MODEL-OPTIMIZATION-THESIS.md`
- `docs/EXPERIENCE-GROUNDED-MANAGER-DIRECTION-COVERAGE.md`
- predecessor campaign state, PLAN, direction manifest, tasks, events, manager
  evidence, exact profiles, and archived results
- the CUDA/PTX/SASS optimization skill and its PTX/SASS audit, experiment, and
  workload-policy references
- local KernelWiki evidence for persistent kernels, low-SM utilization,
  Triton Blackwell, CuTe DSL, PDL/GDC, and FlashInfer TGV/tiny-GEMM source
  implementations

Prior experience is evidence, not a forced router. The manager must classify
each relevant direction and give an explicit evidence-backed reason for every
non-adoption, while retaining autonomy to register new profile-, source-, or
composition-derived directions.

## Initial direction frontier

The manager must register, prioritize, and ultimately disposition these
directions. It may split or add directions when evidence warrants it.

### L0 — P9 graph-break, ABI, and materialization reachability census

Use the final accepted P8 tip and exact paired trace. Map these known breaks to
the surviving tensors and kernel launches:

- mRoPE pybind breaks;
- `aten.equal` data-dependent breaks;
- `is_current_stream_capturing` host-bool breaks;
- the P3 `fused_residual_rmsnorm_` pybind boundary;
- relevant `wrap_triton`, non-Tensor-return, and skipped-function breaks.

Attribute every reachable `cat`, copy, mRoPE, attention-layout, epilogue, and
residual materialization to its exact producer and consumer. Distinguish:

- a graph-count reduction;
- a launch deletion;
- a global-memory round-trip deletion;
- a merely cosmetic compiler graph change.

L0 is measurement/source analysis, not a performance WIN. It must produce a
GO/STOP table for dependency-closed candidate boundaries. No implementation
direction may proceed unless its conservative recoverable share clears
`2.073584 ms`.

### L1 — P10 source-controlled SM100 fused-epilogue/layout megakernel

Probe a pinned, isolated, source-controlled SM100 backend such as CUTLASS,
CuTe DSL, or a vendored FlashInfer TGV/tiny-GEMM implementation. The new
premise is not “beat nvjet as a standalone GEMM.” It is:

- get sufficiently close to the incumbent TCGen/TMA GEMM;
- control output layout and epilogue;
- delete adjacent `cat`, copy, cast, mRoPE, activation, or residual
  materialization;
- remain graph-capturable and faithful for the exact Wall-OSS shapes.

Require the exact benchmarked binary to show appropriate SM100 TCGen/TMEM/TMA
instructions where intended, with ptxas resources, register pressure, local
memory/spills, grids, and occupancy recorded. STOP before integration when the
isolated math regression already exceeds the quantified fusion budget.

Do not mutate shared `site-packages`. Use a pinned vendored/editable source
tree inside the task worktree or another task-local environment.

### L2 — QKV-to-attention layer boundary

Only after L0 admission, test a bounded boundary such as:

`QKV GEMM -> layout -> mRoPE -> native-GQA attention -> output projection`

Standalone attention replacement is closed by predecessor P5: its strongest
coherent projected saving was about `1.871524 ms`, below the final default bar.
Reopen only when a source-controlled backend can also remove adjacent
layout/copy/mRoPE work and the combined conservative ceiling clears the bar.

Preserve exact unequal-head GQA, masks, KV length, capture behavior, and
teacher-forced correctness.

### L3 — MLP-to-residual layer boundary

Only after L0 admission, test a bounded boundary such as:

`gate/up GEMM -> SiLU/mul -> down projection -> residual -> RMSNorm`

Prefer a source-level epilogue/layout design that removes intermediate
writes/reads. A standalone residual/RMSNorm rewrite or ordinary standalone
GEMM replacement is not admissible unless fresh evidence changes its ceiling.

### L4 — vision-block megakernel

The entire final compiled vision body is about `4.066619 ms`, but no single
family is larger than about `0.81 ms`. Proceed only if L0 or a dedicated source
audit identifies a block-level boundary that can conservatively remove more
than `2.073584 ms` across GEMM, RoPE, attention, norm, MLP, and layout work.

Do not call another whole-vision compiler graph a megakernel. The candidate
must materially reduce child kernels or global-memory traffic inside the graph.

### L5 — persistent scheduling, PDL/GDC, or CLC

Current common grids of roughly 24, 80, and 128 CTAs are below the B200's 148
SMs, and the final action graph shows almost no device-idle gap between busy
sum and span. Therefore:

- do not apply CLC merely because the target is Blackwell;
- require at least roughly 2--3 times the SM count in independent schedulable
  tiles, or a larger fused region that creates such work;
- do not apply PDL/GDC without a measured dependent-launch gap or producer
  tail that it can overlap.

This direction may reopen only when a new fused boundary changes those
preconditions.

### L6 — manager-autonomous discoveries

The manager may register any target-valid, falsifiable direction derived from
fresh profiling, source inspection, hardware features, or composition of prior
mechanisms. Each discovery needs:

- a precise boundary and hypothesis;
- a conservative recoverable-share calculation;
- a source-reachability path;
- a falsifier and STOP condition;
- dependencies on earlier evidence.

The initial list is a starting frontier, not a closed menu.

## Explicit do-not-repeat rules

- Do not tune a tiny copy/pointwise PTX or SASS kernel in isolation. The
  predecessor representative was about `0.843635 ms` over 648 launches,
  used 16 registers with no spills, and was tiny-grid/launch-latency limited.
- Do not repeat the predecessor ordinary Triton M=32 GEMM implementation.
- Do not repeat whole-call graph aggregation; it regressed
  `80.050808 -> 81.864988 ms`.
- Do not infer recoverable latency from fewer Dynamo graph breaks alone.
- Do not use attractive SASS, occupancy, register count, or a microbenchmark
  as acceptance evidence.
- Do not attempt a 36-layer by 10-flow-step monolithic persistent kernel as the
  first implementation.

Any reopen requires a named changed precondition and fresh evidence.

## Measurement and acceptance contract

For every performance candidate:

- compare against a freshly requalified accepted P8-derived current tip;
- use one resident leased B200 and an order-balanced same-session A/B or AB/BA;
- use at least two warmups and at least five synchronized samples per arm;
- record all raw samples, median, range, order, GPU busy, span, child-kernel
  count, graph launches, kernels outside graphs, and relevant memory traffic;
- record exact source revision, build flags, binary/JIT artifact hashes,
  ptxas resources, PTX, SASS, and focused NCU evidence;
- require at least 5% lower `e2e_action_chunk_ms` and an absolute improvement
  greater than `max(2%, 2 ms)` for a default WIN;
- run guard, smoke, faithful family gate, negative control, kill-switch
  control, and independent verification before merge;
- keep candidates explicit and default-off until independently accepted.

PTX is compiler intent; final SASS and paired end-to-end behavior are the
executed truth. A candidate that spills into local memory is rejected unless a
large paired end-to-end win justifies it.

## Experience-grounded autonomous coverage

Use coverage policy v1:

1. snapshot all recipes and relevant historical experience;
2. classify every item as relevant, not applicable, or subsumed with evidence;
3. register every relevant inherited direction;
4. register every manager- or worker-discovered direction;
5. attach a structured outcome to every worker;
6. use `parked` only with a concrete reopen trigger;
7. use an evidence-backed skip when preconditions or projected ceiling fail;
8. never silently drop a direction.

The manager retains autonomy to reorder directions and invent new ones. The
campaign may finish only when:

- all target-relevant memory directions have a disposition;
- all registered and discovered directions have a disposition;
- no worker is active;
- no unresolved, parked, or blocked direction remains;
- no dependency-closed frontier item has a conservative 5% ceiling;
- a final synthesis pass finds no additional evidence-backed direction;
- the frontier-closure artifact and final performance/megakernel
  classification are recorded.

Repeated STOPs require an evidence-backed replan while budget remains. Budget
exhaustion does not excuse silent omissions.

## Execution rules

- One dependent worker at a time on one leased B200.
- Use Codex manager and workers with `gpt-5.6-sol`, `xhigh`, and Fast mode off.
- Preserve the owner's dirty `main`; all experimental edits belong in isolated
  worktrees and must be surgical.
- Do not install or upgrade the shared environment.
- Never edit the external Wall-X checkout, checkpoint, oracle, judges, or
  benchmark semantics.
- Never merge on a worker's claim alone.
- Archive every tested outcome and preserve rejected variants with their
  measured verdict.

## Immediate manager action

1. Read the required predecessor artifacts and write `PLAN.md`.
2. Requalify the accepted P8-derived tip and write a baseline/derivation audit.
3. Sync and classify memory, then register L0--L6 with dependencies and
   quantified admission conditions.
4. Dispatch L0 as the first bounded worker.
5. Dispatch L1/L2/L3/L4 only when L0 records a conservative dependency-closed
   ceiling above `2.073584 ms`; otherwise evidence-close the direction.
6. Continue autonomously through verification, merge/archive, replan, and
   frontier closure without asking the human for routine direction choices.
