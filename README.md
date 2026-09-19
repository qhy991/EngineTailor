# EngineTailor — one model, one engine

EngineTailor is an agent-oriented inference optimization substrate. For one
fixed **model, hardware, precision and workload**, it helps an agent reuse
existing kernels, build a complete target engine, measure it against a trusted
reference, and keep independently verified improvements. The Python package is
named `omoe`.

**Read one target's complete execution path. Share the tools that build and
verify it.** Each target should expose its actual compute, memory and generation
schedule without requiring the reader to navigate every other model or the
campaign manager. This is the direction of the repository, not a claim that
all existing lanes are already isolated.

- **Run or read a model:** [current model and adapter map](omoe/models/README.md).
- **Install and reproduce:** [detailed user guide](docs/USER-GUIDE.md).
- **Understand the organization:** [architecture](ARCHITECTURE.md) and
  [staged migration](docs/TARGET-ENGINE-MIGRATION.md), and
  [Llama pilot design (中文)](docs/LLAMA-TARGET-DESIGN.md).
- **Develop an optimization:** [agent rules](AGENTS.md),
  [target lifecycle](docs/TARGET-LIFECYCLE.md), [task contract](docs/TASK-CONTRACT.md).

## What is in the repository

| Area | Purpose |
|---|---|
| [`omoe/models/`](omoe/models/README.md) | Model implementations, workload paths, gates and external-runtime adapters |
| `omoe/harness.py`, `omoe/ops/`, `omoe/backends/`, `native/` | Verification tools, operator portfolios, reused kernels and native assets |
| [`orchestrate/`](orchestrate/) | Bounded agent tasks, independent verification, campaign integration and export |
| `omoe/runtime/`, `omoe/artifacts/`, `omoe/control_plane/` | Existing shared serving and deployment infrastructure |
| [`targets/`](targets/README.md), `tasks/`, `campaigns/` | Environment facts, target contracts and optimization objectives |
| [`runs/`](runs/README.md), [`recipes/`](recipes/INDEX.md), [`EXPERIENCE.md`](EXPERIENCE.md) | Results and provenance, transferable lessons, dated outcomes |

The native LLM lanes include Qwen3, Llama and Qwen3.5. Other workloads include
Pi05 and WallOSS action generation, Oasis rollout and Flux VAE decoding.
MLX and llama.cpp are runtime integrations; OMDepth is an external stereo
engine gate; Kimi SiTU currently provides an operator gate. See the source map
for exact entries and limits. A listed adapter is not a complete local model
implementation or a new E2E performance claim.

## Getting started

Choose the target's environment before installing. The
[user guide](docs/USER-GUIDE.md#getting-started) covers CUDA, Apple silicon and
Jetson setups, weights and pinned dependencies.

Once the core dependencies are installed, the CPU-only structure check is:

```bash
python -m omoe.smoke
```

For the existing Qwen3-4B CUDA lane, with weights and dependencies configured:

```bash
export ANE_MODEL_DIR=/path/to/models/Qwen3-4B
python -m omoe.models.qwen3.run "What is the capital of France? /no_think"
python -m omoe.models.qwen3.gate
```

These are command payloads. On broker-managed hosts every CUDA invocation must
run inside the required `gpu-run` lease; see [GPU rules](AGENTS.md#shared-gpu-leases).
Other targets use their own gate and workload, listed in the model map. CPU
smoke checks imports and interfaces; a passing smoke is not model acceptance.

## Running the engine

Use the [run and benchmark examples](docs/USER-GUIDE.md#running-the-engine)
for the selected target. Standalone inference does not require a campaign or
HTTP service. If the workload needs multi-request serving, reuse the existing
serving infrastructure and qualify that serving workload separately.

Plan-bound packaging is available only through supported exporter profiles;
see [engine export](docs/ENGINE-EXPORT.md). Do not assume every listed model
already has a standalone export.

## How it works

1. Fix a target and reference: model revision, hardware, precision and workload.
2. Measure the baseline and bottleneck under a declared protocol.
3. Reuse an existing implementation first; write custom code where measurement
   justifies it.
4. Run trusted quality checks and the exact E2E benchmark. Operator checks are
   exploratory filters, not target acceptance.
5. Independently verify, retain eligible source, and archive every outcome.

The runtime organization follows [one complete engine per target](ARCHITECTURE.md).
A target forward can call selected library kernels directly. The target owns
its execution order and local state; a shared serving Host owns service state
when needed. The optimizer and experiment history remain outside the forward.

## The optimization workflow

New target development uses the existing campaign lifecycle:

```text
main -> generated base -> campaign/<name> -> task/<slug>
                          ^                 |
                          +-- verified -----+
                          |
                          +-- final qualification -> main + target/<target-id>
```

Every terminal task is archived. Only eligible source enters the campaign, and
only the qualified final target is promoted. See the
[authoritative lifecycle](docs/TARGET-LIFECYCLE.md); never merge base deletions
back into main.

### Single-task mode (manual orchestration)

Use the [bounded task guide](docs/USER-GUIDE.md#single-task-mode-manual-orchestration)
for diagnostics and legacy/manual operation. Candidate methods remain open;
the target, budget, metric and acceptance rule are fixed in the task contract.

### Campaign mode — autonomous optimization

A manager plans bounded tasks; a deterministic supervisor independently
verifies and integrates eligible work. Workers do not self-dispatch. The
[campaign guide](docs/USER-GUIDE.md#campaign-mode--autonomous-optimization)
explains budgets, termination and evidence retention.

#### Launching a campaign, step by step

Follow the [launch instructions](docs/USER-GUIDE.md#launching-a-campaign-step-by-step)
after reviewing the current base projection and target intake. Start the durable
manager/supervisor loop, not a supervisor process alone.

## Experimental results

The [dated result tables](docs/USER-GUIDE.md#experimental-results) retain the
published comparisons. Each is a separate model/hardware/workload experiment,
with its own baseline and protocol; they are not a cross-hardware leaderboard.
The [documentation map](docs/README.md#current-measurements) links current
scoreboards, and [runs/](runs/README.md) explains the available evidence.

## Reproducibility

Use the [reproduction guide](docs/USER-GUIDE.md#reproducibility), the target's
pinned environment and the exact task contract. Repository presence, an archived
WIN, and successful export are different facts; a fresh source revision needs
its own qualification before receiving a new performance claim.

## Roadmap

The immediate organization work is target-local execution, explicit state
ownership and accurate dependency closures. The
[migration plan](docs/TARGET-ENGINE-MIGRATION.md) starts with shared dependency
ownership, a small complete Llama target, then Qwen and the remaining workloads.
It names the existing coupling and the checks required to remove it.

The broader [serving/deployment roadmap](docs/OMOE-ENGINE-PLATFORM.md) applies
when a target needs those facilities. It does not require every standalone
engine to become a service platform.

## Documentation index

[Philosophy](PHILOSOPHY.md) · [Architecture](ARCHITECTURE.md) ·
[Source map](omoe/models/README.md) · [User guide](docs/USER-GUIDE.md) ·
[Documentation map](docs/README.md) · [Migration plan](docs/TARGET-ENGINE-MIGRATION.md)

## License

MIT © 2026 Haiyan Qin — see [LICENSE](LICENSE).

Parts of this repository are derived from third-party projects and keep their
original licenses: two CUDA kernels under `omoe/kernels/` are derived from
**SGLang** (Apache-2.0), one from **DeepGEMM** (MIT) and it includes
**CUTLASS/CuTe** headers (BSD-3-Clause), and the π₀.₅ backbone under
`omoe/models/pi05/` is derived from **LeRobot / openpi** (Apache-2.0). Each
such file carries an SPDX header naming its upstream source and the change
made; [NOTICE](NOTICE) lists them all, and the Apache-2.0 text is in
[licenses/Apache-2.0.txt](licenses/Apache-2.0.txt).

The operators under `native/` are original work: each ships its `src/`,
`include/`, `build.sh` and a `provenance.txt` recording the exact `nvcc`
invocation, and each states that upstream projects were consulted for
algorithm semantics only (see [docs/library-source-fusion.md](docs/library-source-fusion.md)).

Third-party product names are used nominatively to identify the systems
measured against; no affiliation or endorsement is implied.

## About this release

This is the open-source release accompanying **EngineTailor** (DAI 2026). It is a
curated projection of the working repository, not its full history: it was
assembled as a single commit so that none of the development tree's bulk or its
authors' local paths travel with it.

**What is here.** Every model lane the paper evaluates and every lane the
substrate supports — Qwen3-4B/B200, Llama-3.1-8B/B200, Qwen3.5-2B/RTX 5070,
Pi0.5/Jetson Orin, and the MLX, Oasis, Flux-VAE and WALLOSS lanes — together
with the full agent control plane (`orchestrate/`), the operator portfolios
(`omoe/ops/`, `omoe/backends/`), the transferable-mechanism library
(`recipes/`), the acceptance harness and its tests, and the run record that
backs each reported number.

**What is not here, and why.**

- **Raw experiment evidence.** Each run ships its `RESULT.md` — the conclusion,
  its metric provenance and its verdict — and the runs the paper cites also ship
  `evidence/environment.json`. Profiler traces, Nsight databases, tensor dumps
  and archive tarballs are not distributed: they are hundreds of megabytes and,
  as `runs/README.md` states, "a run remains useful even when its large object
  is unavailable." A `RESULT.md` may therefore cite a sibling file that this
  release does not contain.
- **Prebuilt CUDA artifacts.** `native/*/prebuilt/**.so` are omitted. Each
  operator ships its `src/`, `include/`, `build.sh` and a `provenance.txt`
  recording the exact `nvcc` invocation and toolchain that produced the original
  binary, so the artifact is reproducible rather than merely present.
- **The paper's own source and figures.** They are distributed with the paper.
- **One model lane.** The GLM-5.2/8×B300 work is still in flight and is not part
  of this release. One retrospective (`runs/glm52-b300-local-retrospective-20260809/`)
  is kept because a shipped recipe cites it as evidence.

**Reproduction.** `requirements-lock.txt`, `environment-b*.yml` and
`targets/*.env` describe the installation targets;
the paper's own environment index binds each reported number to the
environment that produced it; the runs it names ship here as `RESULT.md`.
