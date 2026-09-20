# EngineTailor — one model, one engine

**Build and optimize an inference engine for a specific model, hardware,
precision and workload.** EngineTailor gives AI agents readable execution
paths, reusable kernels, trusted correctness checks and an experiment lifecycle
that preserves the evidence behind each decision. The Python package is `omoe`
(*one model, one engine*).

A target owns its forward pass, weight layout, memory and execution schedule.
Shared tools handle verification, measurement and experiment management.
Standalone inference can run directly; campaigns automate optimization, and
serving infrastructure is available for workloads that need it.

[Model source map](omoe/models/README.md) ·
[Installation & usage](docs/USER-GUIDE.md) ·
[Architecture](docs/ARCHITECTURE.md) ·
[Results & evidence](docs/README.md#current-measurements)

[![EngineTailor paper workflow: parallel isolated tasks, serial protected acceptance, and retained evolution memory](docs/paper-figures/optimization-workflow.png)](docs/paper-figures/optimization-workflow.png)

*From the paper: agents explore in isolated worktrees; protected checks decide
which candidates advance the engine. Outcomes and reusable lessons inform the
next task. Current admission and direction-closure rules are defined by the
[task lifecycle](docs/TARGET-LIFECYCLE.md).*

## What you can do

- **Read and run a target.** Follow its weight preparation, prefill/decode or
  rollout, and state lifetime in the model package.
- **Improve an execution path.** Reuse library kernels first, profile the
  remaining bottleneck, and compare changes against the trusted reference.
- **Run bounded agent experiments.** Fix the workload, budget and acceptance
  rule; independently verify candidates and preserve both wins and rejects.
- **Package supported targets.** Bind an execution plan to its source closure,
  dependencies and qualification evidence using the existing exporter profiles.

## Models and adapters

Each entry has its own dependencies and validation protocol. The scope column
identifies what is actually implemented.

| Family | Scope | Start here |
|---|---|---|
| Llama | Native LLM; independent BF16 batch-1 target and legacy interfaces | [Target guide](omoe/models/llama/b300_bf16_b1/README.md) |
| Qwen3 | Native LLM; independent BF16 batch-1 subset, other paths retained | [Target guide](omoe/models/qwen3/b300_bf16_b1/README.md) |
| Qwen3.5 | Dense hybrid and native MoE; explicit cache and recurrent state | [Execution map](omoe/models/qwen35/README.md) |
| Pi05 | Vision/language/action stages and action generation | [Runtime guide](omoe/models/pi05/README.md) |
| WallOSS | Action generation using an external Wall-X model | [Adapter guide](omoe/models/walloss/README.md) |
| Oasis | Candidate denoiser within an upstream-backed world-model rollout | [Runtime guide](omoe/models/oasis/README.md) |
| Flux VAE | VAE decoding | [Runtime guide](omoe/models/flux/README.md) |
| MLX / Metal | Pinned MLX-LM execution and candidate portfolio | [Adapter guide](omoe/models/mlx/README.md) |
| llama.cpp / Metal | External GGUF inference and measurement | [Adapter guide](omoe/models/llamacpp/README.md) |
| SGLang TP2 | External Qwen3.5 provider, separate from native MoE | [Provider guide](omoe/models/qwen35/SGLANG-TP2.md) |
| OMDepth | External stereo engine and EPE/D1 validation | [Adapter guide](omoe/models/omdepth/README.md) |
| Kimi SiTU | Operator ABI and correctness validation | [Operator guide](omoe/models/kimi/README.md) |

The model-organization refactor is complete for this scope. Independent runtime
subsets, shared reference helpers and external adapters retain their distinct
roles. The [completion record (中文)](docs/REFACTOR-COMPLETION.md) documents the
changes and CPU checks. Full-model GPU quality and performance were not rerun
for this maintenance change; historical results apply to their recorded source
and environment. GLM-5.2 is not included in this release.

## Get started

### 1. Choose a target environment

Use the [installation guide](docs/USER-GUIDE.md#getting-started) for CUDA,
Apple silicon, Jetson or RTX setups. Dependencies and weights are target-specific;
see [`requirements.txt`](requirements.txt), [`environments/`](environments/)
and [target environments](targets/README.md).
Agent campaigns additionally require the tools described in the
[campaign guide](docs/USER-GUIDE.md#campaign-mode--autonomous-optimization).

### 2. Check the installation

With the core dependencies installed, run the CPU-only import/interface check:

```bash
python -m omoe.smoke
```

This checks repository structure and operator interfaces without model weights.
It does not replace the selected model's correctness gate.

### 3. Run a model

For the existing Qwen3-4B CUDA path, after configuring its dependencies and weights:

```bash
export ANE_MODEL_DIR=/path/to/models/Qwen3-4B
python -m omoe.models.qwen3.run "What is the capital of France? /no_think"
python -m omoe.models.qwen3.gate
```

On broker-managed hosts, execute CUDA command payloads inside the required
`gpu-run` lease; see [GPU execution rules](AGENTS.md#shared-gpu-leases).
For other targets, follow the model guide above. The independent Llama and
Qwen3 batch-1 entrypoints use explicit local snapshots and checksum manifests.

See [run and benchmark examples](docs/USER-GUIDE.md#running-the-engine) for
workload-specific commands and [engine export](docs/ENGINE-EXPORT.md) for
supported packaging profiles.

## How optimization works

1. **Fix the target.** Pin model revision, hardware, precision and workload.
2. **Measure.** Establish a baseline and identify recoverable time.
3. **Reuse, then specialize.** Select existing kernels before writing custom code.
4. **Verify.** Keep the reference unchanged; use the target's quality gate and
   exact end-to-end benchmark. Operator checks are exploratory filters.
5. **Retain evidence.** Independently verify eligible changes, archive every
   outcome and record transferable lessons.

The [target lifecycle](docs/TARGET-LIFECYCLE.md) manages bounded experiments:
`main` supplies the reviewed substrate, `base` is its generated projection,
`campaign/*` integrates verified work, and `task/*` isolates each experiment.
Final target qualification precedes deployment publication. Code-maintenance
merges do not themselves issue a target qualification receipt.

Start with [agent rules](AGENTS.md), the [task contract](docs/TASK-CONTRACT.md)
and the [campaign launch guide](docs/USER-GUIDE.md#launching-a-campaign-step-by-step).

## Repository map

| Path | Contents |
|---|---|
| [`docs/`](docs/README.md) | Design, experiment protocol, usage and results documentation |
| [`environments/`](environments/) | Hardware environment definitions and optional dependency pins |
| [`scripts/`](scripts/) | Installation, profiling and external-engine measurement tools |
| [`omoe/models/`](omoe/models/README.md) | Model execution, state, adapters and per-model gates |
| [`omoe/ops/`](omoe/ops/), [`omoe/backends/`](omoe/backends/), [`native/`](native/) | Operator portfolios, backend implementations and native source |
| [`orchestrate/`](orchestrate/) | Task dispatch, independent verification, campaigns and export |
| `omoe/runtime/`, `omoe/artifacts/`, `omoe/control_plane/` | Shared serving and deployment infrastructure |
| [`targets/`](targets/README.md), `tasks/`, `campaigns/` | Target environments, contracts and objectives |
| [`runs/`](runs/README.md), [`recipes/`](recipes/INDEX.md) | Experiment evidence and reusable lessons |

## Results and reproducibility

[![Paper optimization histories across eight target and workload panels, showing admitted states, fixed references, environment repairs and rejected or stopped branches](docs/paper-figures/optimization-trajectories.png)](docs/paper-figures/optimization-trajectories.png)

*Recorded optimization histories across model, hardware and workload targets.
Each panel is normalized to its own reference; panel heights are not a
cross-target ranking. Connected states show cumulative history, not additive
speedups. Gray marks environment repair; red marks failed or stopped branches.
Click the figure for full resolution. These are historical paper results,
not new measurements of the refactored source.*


[Result tables](docs/USER-GUIDE.md#experimental-results) and
[current scoreboards](docs/README.md#current-measurements) identify the model,
hardware, workload and baseline behind each comparison. Use the exact task,
source revision and environment when reproducing a result; see the
[reproduction guide](docs/USER-GUIDE.md#reproducibility).
[Figure provenance](docs/paper-figures/README.md) records the original assets
and their checksums.

This open-source repository accompanies **EngineTailor (DAI 2026)**. Its initial
release was a curated snapshot; subsequent commits preserve maintenance and
refactoring history. Run reports and selected environment records are included.
Large profiler traces, tensor dumps, model weights and prebuilt CUDA binaries
are not bundled. Native operators provide source, build scripts and provenance;
a report may refer to raw evidence omitted from the release. See
[archive conventions](runs/README.md) for details.

See the [root-layout guide](docs/ROOT-LAYOUT.md) for moved paths and retained
root entrypoints.

## Documentation

[Philosophy](docs/PHILOSOPHY.md) · [Architecture](docs/ARCHITECTURE.md) ·
[User guide](docs/USER-GUIDE.md) · [Documentation index](docs/README.md) ·
[Refactor completion](docs/REFACTOR-COMPLETION.md) ·
[Target qualification plan](docs/TARGET-ENGINE-MIGRATION.md)

## License

MIT © 2026 Haiyan Qin — see [LICENSE](LICENSE).

Derived code retains its upstream license, including SGLang (Apache-2.0),
DeepGEMM (MIT), CUTLASS/CuTe (BSD-3-Clause) and the LeRobot/openpi Pi05 backbone
(Apache-2.0). See [NOTICE](NOTICE), file-level SPDX headers and
[third-party license texts](licenses/). Third-party names identify implementations
and comparison systems; no affiliation or endorsement is implied.
