# Documentation map

Repository-wide design starts in
[docs/PHILOSOPHY.md](PHILOSOPHY.md) and
[docs/ARCHITECTURE.md](ARCHITECTURE.md). This directory holds supporting
contracts, current scoreboards, environment notes, and historical studies.

## Start with a target

- [Current model implementations, workload paths and adapters](../omoe/models/README.md)
- [Installation, operation, campaign guide and dated results](USER-GUIDE.md)
- [One-command Qwen3-0.6B Metal campaign reproduction](reproduction/README.md)
- [Target engine migration: findings, decisions and acceptance](TARGET-ENGINE-MIGRATION.md)
- [Llama 首个目标详细设计：接口、状态与迁移步骤](LLAMA-TARGET-DESIGN.md)

The source map distinguishes a complete workload implementation from an
external adapter or operator gate. The architecture is the policy; the
migration plan explicitly separates implemented documentation from pending
runtime work.

## Stable contracts

- [Benchmark methodology](BENCHMARK-METHODOLOGY.md)
- [Metric contract](METRIC-CONTRACT.md)
- [Task contract](TASK-CONTRACT.md)
- [Target campaign and branch lifecycle](TARGET-LIFECYCLE.md)
- [Engine export](ENGINE-EXPORT.md)
- [OMOE inference-engine platform north star and milestones](OMOE-ENGINE-PLATFORM.md)
- [OMOE public plugin SDK](PLUGIN-SDK.md)
- [Capsule Catalog deployment and recovery](CAPSULE-CATALOG.md)
- [Generic ecosystem intake](ECOSYSTEM-INTAKE.md)
- [SGLang-style end-to-end optimization](SGLANG-E2E-OPTIMIZATION.md)

## Current measurements

- [OMoE current status and experiment reading guide](OMOE-STATUS.md)
- [Progress ladder](PROGRESS.md), rendered from
  [progress.jsonl](progress.jsonl)
- [Qwen3 B200 tip](TIP-SCOREBOARD-qwen3-4b-b200.md)
- [Llama 3.1 B200 tip](TIP-SCOREBOARD-llama31-8b-b200.md)
- [Qwen3.5 RTX 5070 tip](TIP-SCOREBOARD-qwen35-2b-rtx5070.md)
- [Pi05 Orin tip](TIP-SCOREBOARD-pi05-omoe-orin.md)
- [Qwen3 B200 optimization ledger](OPTIMIZATION-LEDGER-qwen3-4b-b200.md)
- [GLM-5.2 B300 local experiment and Codex-trace retrospective](../runs/glm52-b300-local-retrospective-20260809/RESULT.md)

Scoreboards are target snapshots, not universal recommendations. Prefer the
dated result and exact workload over a filename that merely mentions the same
hardware.

## Environments and transfer

- [B200 to RTX 5070 transfer](B200-TO-5070-TRANSFER.md)
- [Pi05 on Orin environment](ENV-orin-pi05.md)
- [RTX 5070 FlashInfer/GDN environment](ENV-rtx5070-flashinfer-gdn.md)
- [MLX/Metal](MLX-METAL.md)
- [MLX stock baseline](MLX-STOCK-BASELINE.md)

## Optimization floors and studies

- [Agent-optimizability rubric (historical research draft)](FORMALIZATION.md)
- [Optimization floor checklist](OPTIMIZATION-FLOOR-checklist.md)
- [Native-engine floor checklist](NATIVE-ENGINE-FLOOR-checklist.md)
- [Calibration](CALIBRATION.md)
- [Harness research evidence assessment](HARNESS-RESEARCH-EVIDENCE-ASSESSMENT.md)
- [Experience-grounded autonomous manager direction coverage](EXPERIENCE-GROUNDED-MANAGER-DIRECTION-COVERAGE.md)
- [Wall-OSS B200 OMoE trajectory and performance breakdown](WALLOSS-B200-OMOE-TRAJECTORY.md)
- [Megakernel as a model-optimization thesis](MEGAKERNEL-AS-MODEL-OPTIMIZATION-THESIS.md)
- [Wall-OSS next two experiments analysis](WALLOSS-NEXT-TWO-EXPERIMENTS-ANALYSIS.md)
- [Quality evaluation](QUALITY-EVAL.md)
- [Library/source fusion](library-source-fusion.md)

Campaign briefs and dated studies remain here as historical context. A
repeatable experiment's raw record belongs under `runs/`; a transferable
mechanism belongs under `recipes/`; a chronological outcome belongs in
`EXPERIENCE.md`.

## Adding a document

Add a document here only if it is useful across more than one run or is the
current canonical view for one target. Link it from this page or from the
relevant target scoreboard. Per-run narratives stay in `runs/<slug>/RESULT.md`
so this directory does not become a second experiment archive.
