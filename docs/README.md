# Documentation map

## Start and adapt

- [Prepare workloads and tests](reproduction/PREPARE-WORKLOAD.md) ([Chinese](reproduction/PREPARE-WORKLOAD.zh-CN.md)): configuration, real inputs, timing protocol and supported adaptation.
- [Minimal complete substrate](SUBSTRATE.md): Mac/CPU setup and a complete synthetic Llama run.
- [User guide](USER-GUIDE.md): environments, model execution and campaign startup.
- [Model source map](../enginetailor/models/README.md): actual execution paths and support limits.
- [Architecture](ARCHITECTURE.md) and [philosophy](PHILOSOPHY.md): target ownership and shared method.
- [Naming](NAMING.md): the canonical package, configuration and commands.

## Contracts and verification

- [CI floor](CI.md): the two workflows, how to tell an infrastructure red from a code red, and the local substitute while the account billing block stops hosted jobs.
- [Target lifecycle](TARGET-LIFECYCLE.md) and [task contract](TASK-CONTRACT.md).
- [Operator/layer task design](OPERATOR-TASK-DESIGN.md): profiling, skills, live ABI, noise calibration and bounded iteration.
- [Ecosystem intake](ECOSYSTEM-INTAKE.md), [optimization floor](OPTIMIZATION-FLOOR-checklist.md), [native engine floor](NATIVE-ENGINE-FLOOR-checklist.md).
- [Experiment protocol](EXPERIMENT.md), [metrics](METRIC-CONTRACT.md), [benchmark methodology](BENCHMARK-METHODOLOGY.md), [quality evaluation](QUALITY-EVAL.md).
- [Engine export](ENGINE-EXPORT.md), [plugin SDK](PLUGIN-SDK.md), [capsule catalog](CAPSULE-CATALOG.md).
- [Target implementation migration](TARGET-ENGINE-MIGRATION.md) and [MLX/Metal](MLX-METAL.md).

## Research memory

- [Framework comparisons](FRAMEWORK-COMPARISON.md) ([Chinese](FRAMEWORK-COMPARISON.zh-CN.md)): current M4 measurements and historical NVIDIA peer tables, with source, precision, quality and timing boundaries.
- [MiniCPM5 DSpark / Apple M4 case](experiments/MINICPM5-M4-DSPARK.md) ([Chinese](experiments/MINICPM5-M4-DSPARK.zh-CN.md)): twelve-task process, accepted and rejected directions, exact-source gains, qualified delivery and remaining work.
- [MiniCPM5 / Apple M4 experiment](experiments/MINICPM5-M4.md) ([Chinese](experiments/MINICPM5-M4.zh-CN.md)): explored directions, measured outcomes, architecture and reproduction evidence.
- [Recipes](../recipes/INDEX.md): reusable mechanisms and their limits.
- [Archive policy](ARCHIVE.md): location and provenance of the previous research snapshot.
- [Hashing policy](HASHING.md): what to pin with SHA-256 and what Git already identifies.
- [New experiment evidence](../runs/README.md): how future task results are retained.
