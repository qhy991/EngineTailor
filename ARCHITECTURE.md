# Architecture and growth boundaries

This document answers one question: **where should a new piece of work live?**
It complements [PHILOSOPHY.md](PHILOSOPHY.md), which defines why the repository
exists, and [AGENTS.md](AGENTS.md), which defines how an experiment is accepted.

`omoe` is deliberately a research substrate rather than a general framework.
Specialization is expected. Unbounded cross-target coupling is not.

## The three planes

```text
control plane
  base@immutable -> target campaign -> TASK -> compiled contract
       -> isolated worktree -> independent verify -> archive / integrate
       -> final qualification -> promote -> strict target publication

runtime plane
  gate / bench / serve -> model-family path -> execution path
                       -> backend registry -> library or native kernel

knowledge plane
  RESULT + raw evidence -> runs/
  dated target outcome  -> EXPERIENCE.md
  selected live option  -> bounded Op.variants
  transferable lesson  -> recipes/
```

The planes may exchange immutable descriptions and receipts. They should not
reach into one another's mutable process state.

## Source-control lifecycle boundary

The branch graph is part of the architecture, not an operator convention:

```text
main --one-way projection--> base@commit --> campaign/<name>
                                           |       ^
                                           v       |
                                      task/<slug>--'
                                                verified source only

campaign tip --final read-only qualification--> main target delta
                                                + refreshed base
                                                + orphan target/<target-id>
```

Each campaign owns exactly one fixed `(model, hardware, workload)` identity.
Tasks start at exact campaign commits; they never inherit a moving checkout.
WIN/ENABLE source integrates into the campaign lane, while all terminal
outcomes write archive/experience provenance to `main`. Only a terminal
campaign tip with an independently verified, archived measurement at that
exact tip may be promoted. Promotion applies the post-base delta, not the
minimal base tree, so projection deletions cannot enter `main`. The base's
generated source receipt binds its source tree, exclusion policy, and exact
reviewed file inventory; an unclassified new file makes projection fail closed.
Promotion rejects committed `main` drift that overlaps qualified target paths.

The stable `target/<target-id>` ref is a manifest-bounded orphan source tree.
It excludes unrelated families, tasks, campaigns, and global knowledge from
its reachable history. The generated `base` and target projections are never
development destinations. See
[docs/TARGET-LIFECYCLE.md](docs/TARGET-LIFECYCLE.md).

For every runtime, ecosystem discovery crosses this boundary first as immutable
advisory snapshots and then as a separate reviewed optimization intake. The
generic campaign/task contract owns this step; an SGLang, native CUDA, MLX, or
future runtime adapter only consumes the admitted trial set. Discovery may
propose source revisions, but it cannot select a backend or prove a win. See
[docs/ECOSYSTEM-INTAKE.md](docs/ECOSYSTEM-INTAKE.md).

## The target-slice compiler

Growth stays bounded by compiling one target slice before entering the runtime:

```text
                         control plane
task contract --------> TargetSpec
target probe ----------> CapabilitySnapshot
experience + search ---> OptimizationPlan      (mutable; experiments)
verified selection ----> ExecutionPlan         (immutable; runtime contract)
                                  |
                                  v
                         target runtime closure
                                  |
                                  v
                         Exported Engine + receipt
```

The four boundary contracts have different owners and lifetimes:

| contract | contains | must not contain |
|---|---|---|
| `TargetSpec` | model, hardware, precision, workload identity and service shape | backend guesses, search history, or untyped numeric SLA claims |
| `CapabilitySnapshot` | observed device facts and available implementations | a policy decision about which implementation wins |
| `ExecutionPlan` | exact model/path/backend/memory/service selections | mutable Agent state, ambient process policy, rejected candidates |
| export contract | plan hash, runtime closure, weights/dependency contracts, qualification evidence | the Manager, knowledge-retrieval logic, or experiment backlog |

`OptimizationPlan` deliberately does not appear in the runtime contract. It is
the Agent's revisable argument about what to try next. An `ExecutionPlan` is the
deterministic result of owner-approved, gate-verified choices and must be
serializable, diffable, hashable, and replayable.

This boundary gives the Agent a **bounded target closure** to read: the
`TargetSpec`, observed capabilities, selected model family, required execution
path and backends, oracle/gate interfaces, and relevant indexed experience.
Adding another model, accelerator, precision, or workload may add another
slice; it must not force every Agent to load the cross-product of every target
or make a shared `model.py` the implicit global planner.

## Repository zones

| zone | responsibility | stability |
|---|---|---|
| `omoe/harness.py`, `omoe/gate*.py`, oracle functions in `omoe/model*.py` | correctness authority | trusted; semantics do not move in optimization tasks |
| `omoe/ops/` | small, reusable operator portfolios | stable `Op`/registry boundary; only accepted/rollback/conditional variants stay live |
| `omoe/backends/` | dispatch to Torch, community kernels, or native ABI | model-agnostic where practical; no reverse import from a concrete model |
| `omoe/quantization/` | training-free artifact, quality, hardware, execution-adapter, and admission contracts | backend-neutral Interface; CUDA and Metal stay separate Implementations |
| `omoe/model*.py`, `omoe/graph*.py`, `omoe/serve*.py` | model-family execution paths | target-specialized; split by responsibility when a seam is real |
| `native/`, `vendor/`, `targets/` | compiled assets and target manifests | provenance required; generated caches stay untracked |
| `orchestrate/` | task, verification, campaign, archive, and export control plane | trusted infrastructure; one implementation per lifecycle transition |
| `recipes/`, `EXPERIENCE.md` | curated, reusable knowledge | small and searchable |
| `runs/` | immutable experiment record | indexed summaries in Git; raw evidence follows `runs/README.md` |
| `scratch/` | disposable exploration | never a durable source of truth |

Branch lifetime follows the same ownership rule: `main`, `base`, and stable
`target/*` refs are durable; `campaign/*` lasts while a target is being
developed/audited; `task/*` and its worktree are deleted after exact archive
and candidate checks. One stable target ref replaces per-experiment release
branches.

## Dependency direction

New code follows these arrows:

```text
CLI / gate / serve
        |
        v
model-family execution path
        |
        +----> ops registry ----> Op + variants
        |
        +----> backend registry -> library/native implementation

orchestrate/ ----> commands and immutable receipts
recipes/runs <---- completed experiment evidence
```

In particular:

- An `ops` module does not import a model.
- A backend does not import a concrete model helper. Move the shared helper to
  `ops`, `backends`, or a neutral utility module instead.
- Model-family code selects an implementation at construction/capture time;
  avoid adding environment parsing to inner token loops.
- New runtime selection flows through `TargetSpec -> CapabilitySnapshot ->
  ExecutionPlan`. Existing `ANE_*`/`OMOE_*` selectors are compatibility inputs,
  not a second planner.
- Oracle state and candidate-only caches must not share mutable ownership.
- A new hardware optimization is a named variant or backend, not another
  conditional copied into every model path.
- A second implementation of a control-plane transition is a refactoring
  signal. Single and batch dispatch, verification, archive, and merge must
  share their preparation and provenance logic.
- Source tasks may integrate only into their campaign's recorded destination;
  provenance tasks write only to `main`; final promotion is a separate checked
  transition. A task must not choose its own destination.

Existing exceptions can be migrated incrementally. This document is a boundary
for new work, not a request for a risky big-bang rewrite.

### External runtime boundary

An SGLang-style runtime remains outside the native `omoe` runtime plane. Its
optimization closure is represented by `ane.sglang-e2e-target`, not by copying
SGLang model and scheduler code into `omoe` or adding ambient backend flags.
The contract admits an arbitrary number of pinned Git repositories, exactly
one baseline and one candidate runtime, direct command vectors, source-root
assertions, artifact hashes, a trusted gate/negative control, and one exact E2E
metric. The lifecycle emits an immutable receipt; only a verified winner may
later become an `ExecutionPlan` or exported-engine dependency.

`ane.ecosystem-snapshot` records target-specific online search facts, evidence,
immutable source revisions, and compatibility risks without making a selection.
The runtime-neutral `ane.optimization-intake` separately pins those snapshots
and records an explicit decision for every candidate. The SGLang manifest pins
the intake instead of owning search freshness or admission policy. Discovered,
deferred, and rejected projects never enter an execution plan merely because
retrieval found them.

### Environment compatibility boundary

Legacy `ANE_*` settings and existing `OMOE_*` backend-seam selectors may be
parsed once by an adapter at process or engine construction. The adapter
validates them and projects them into the same typed plan fields used by native
`TargetSpec` compilation. After that boundary:

- model, graph, scheduler, and service paths receive explicit plan data;
- token loops do not read environment variables;
- an exported plan does not change when the parent process changes;
- unknown or contradictory legacy settings fail at compilation instead of
  silently selecting a different path; and
- any frozen environment emitted for an untouched backend is a compatibility
  projection of the plan, never an independent source of truth.

During migration, direct legacy constructors may retain their historical
behavior while plan-aware constructors are introduced. That compatibility lane
must be named and tested; it must not justify adding new environment branches.

Current migration status:

- `omoe.engine_plan` owns plan-schema-v5 target, typed SLA envelope,
  capability, graph, serve, typed KV-cache, and scale-out provider decisions, canonical JSON,
  semantic validation, and stable hashing, while retaining byte-stable
  plan-schema-v1/v2/v3/v4 readers for exported-plan compatibility; mutable
  deployment queue/timeout policy remains outside this target contract; family
  bindings live in `plan_qwen3.py` and `plan_llama.py`, so a target closure does
  not load every model policy; typed readers reject unknown fields instead of
  silently discarding a misspelled or future policy; schema V2+ also binds the
  normalized target hardware identity to the capability's device name when
  present, and checks compute capability when the target explicitly names an
  `sm_*`, instead of treating those values as unchecked labels;
- the Qwen3 OpenAI-serving lane compiles once in `Engine`, passes the model and
  graph slices explicitly, bounds graph caches, binds remaining compatibility
  flags and the qualified JIT root once at construction, and exposes the
  effective hash and target on `/health`; startup always probes the actual
  host, so a caller-supplied capability snapshot is an equality assertion and
  cannot replace observation;
- Qwen3 export schema V3 qualifies the same canonical plan and Runtime ABI,
  snapshots them before build, binds its semantic hash and complete-file
  SHA-256 across the receipt, portable contract, engine config, manifest, and
  bundle inventory, starts the generated runtime through `Engine.from_plan`,
  and runs one real generated
  token through that exact lane during qualification; the generated smoke
  program also embeds and asserts the receipt-bound expected plan hash;
- plan-selected FP8 activation/GEMM and source-SwiGLU implementations are bound
  explicitly and fail closed when unavailable instead of silently consulting
  a changed environment; DeepGEMM FP8 and source-SwiGLU are separate feature
  markers, and the source-SwiGLU minimum-M/fallback portfolio is recorded in
  the model plan;
- SGL JIT capability means its source and TVM-FFI loader closure is present,
  not merely that a Python wrapper imports; the selected source root and
  reachable JIT modules are bound/materialized during startup before health is
  reported;
- direct `Qwen3`, `GraphDecoder`, and `BatchedGraphDecoder` callers that omit a
  plan retain their historical behavior for gates and experiment harnesses;
- backend-local selectors not yet converted to typed arguments receive one
  exact startup-checked compatibility projection from the plan, then bind
  immutable/cache-once state before request execution;
- export V1 remains readable across its historical constructor boundary:
  current sources use `Engine.from_legacy_environment`, while source commits
  that predate it retain `Engine(...)`; schema-V1 source profiles likewise omit
  only the known plan modules when those files did not yet exist at the pinned
  source commit, preserving that commit's historical closure without weakening
  historical plan schema; in both cases the current planner cannot reinterpret their
  frozen selectors; and
- Llama now shares `Engine.from_plan` and Export-V3 with Qwen3: its typed model
  and graph slices are passed into the candidate path while remaining
  backend-local selectors receive the same one-time compatibility projection;
  the Llama oracle remains unchanged; and
- plan schema V3 introduced ownership of the KV layout, schema V4 adds the
  typed target SLA envelope, and schema V5 binds provider/world/TP/collective
  identity for target-driven scale-out. The default remains the contiguous oracle
  path. An explicitly selected paged compatibility lane derives page count from
  the target shape, allocates fixed Torch device pages, normalizes per-request
  ownership through `PagedKVRuntime`, reuses page-aligned radix prefixes, and
  fails closed for continuous batching, Llama graph decode, or an unregistered
  paged-attention backend. Those restrictions are removed only after their GPU
  parity and CUDA-graph gates pass.

## Where new work goes

| new artifact | destination |
|---|---|
| accepted, rollback, or conditional implementation of an existing op | existing `Op.variants` entry with its VERDICT and selection rule |
| ordinary rejected implementation | exact `runs/<slug>/diff.patch`; promote only its transferable mechanism to `recipes/` |
| new reusable op | one module under `omoe/ops/` plus one entry in `omoe.ops.registry` |
| library/native implementation | `omoe/backends/` or `native/`, selected through a registry seam |
| one model-family execution strategy | the existing family module; create a family package only when there are at least two cohesive subcomponents |
| one target's static hardware/runtime facts | `targets/<target>.env` or its manifest |
| task result | `runs/<slug>/RESULT.md` and compact provenance |
| dated win or loss | one line in `EXPERIENCE.md` |
| transferable mechanism | one recipe and one `recipes/INDEX.md` row |
| exploratory script/output | `scratch/`; promote the conclusion before relying on it |

Do not create a new top-level directory for one candidate, model flag, or
benchmark. A new top-level zone needs an owner, a README, a lifecycle, and a
reason none of the zones above fits.

## Training-free quantization

Quantization is a semantic change, so it uses two independent Seams instead of
being encoded as another backend flag:

```text
v3 TASK
  |
  +--> QuantArtifact ----> snapshot Adapter ----> pinned files + hashes
  |          |
  |          +-----------> execution Adapter ----> CUDA Implementation
  |                                      `-------> Metal Implementation
  |
  `--> QualityContract
             |
             +--> same-quant reference: implementation correctness
             `--> base-model reference or absolute floor: model quality

both oracle receipts + hardware fit + performance gate --> admission
```

`QuantArtifact` separates weight, activation, KV-cache, and compute dtypes. It
also records scheme, group size, role scope, calibration/search provenance, and
an explicit proof obligation that no gradients or optimizer steps were used.
The source may be a derived PTQ artifact or imported AWQ, GPTQ, GGUF,
MLX-packed, or FP8 safetensors. Recognizing a format does not imply that an
execution Implementation exists for the target.

Artifact Adapters and execution Adapters are intentionally different
Interfaces. The former resolve immutable files; the latter declare a real
in-tree implementation and its hardware features. The current registry exposes
the implementations that already exist: CUDA Torch/DeepGEMM FP8 and Metal MLX
weight-only W8. Unsupported artifact/backend pairs fail closed.

Resource admission compares measured peak bytes with the backend/OS-reported
currently allocatable memory. It applies no policy reserve or percentage
haircut. Energy and thermal data may be reported, but are not admission gates
unless the hardware itself fails to complete the workload.

Merging an Adapter and promoting one quantized configuration are separate
decisions. Adapter code may land default-off after the same-quant execution
oracle passes. A configuration becomes default-on only after the user-selected
quality contract, target gate, hardware fit, and pinned performance bar all
pass.

## Knowledge retention without repository sprawl

The useful unit is the **conclusion plus provenance**, not every byte produced
by a profiler:

1. `RESULT.md` records the hypothesis, target, commands, numbers, and verdict.
2. `diff.patch`, commit ids, environment/target manifests, and hashes make the
   result reproducible.
3. Small decisive logs belong beside the result.
4. Large traces, tensor dumps, SQLite databases, and repeated warmup logs live
   in external/LFS storage when available; the run keeps their URI and digest.
5. Generalizable mechanisms are promoted to `recipes/`; target chronology is
   promoted to `EXPERIENCE.md`.

Existing archives are historical data and are not deleted or rewritten merely
to satisfy the newer layout.

An Experience Database, when introduced, is a **logical index** over these
sources rather than a fifth competing archive:

```text
experience query
  (hardware, model, operator, problem, constraints)
        |
        +--> runs/          raw experiment and provenance
        +--> EXPERIENCE.md dated target outcome
        +--> Op.variants    bounded accepted/rollback/conditional portfolio
        `--> recipes/       transferable mechanism and preconditions
```

Index entries may add normalized fields and links, but they do not absorb,
rewrite, or delete their canonical evidence. This lets knowledge retrieval
stay compact while the experiment history remains auditable.

## Structural definition of done

A structural change is complete when:

- it removes or centralizes a source of duplication;
- existing oracle and candidate semantics are unchanged unless the task
  explicitly owns them;
- every new public component has one discoverable registry or documented entry;
- durable evidence has a searchable summary and provenance;
- no temporary process state becomes a new source of truth; and
- branch growth follows the target lifecycle: fixed target identity, immutable
  dispatch base, qualified promotion, manifest-bounded publication, and safe
  cleanup;
- a runtime-selection change is visible as an `ExecutionPlan` diff, rather than
  only as a different ambient environment; and
- the lightweight syntax/import/smoke checks relevant to the touched boundary
  still pass.

More tests are not the goal. A smaller number of authoritative boundaries is.
