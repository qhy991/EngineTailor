---
slug: qwen35-tp2-p18-sparse-prefill-graph
verdict: WIN
gate: PASS
default_on: false
win_bar_met: true
strategic_merge: false
regressions: versus the dense 32K graph ladder, B108 was -0.53% and 32K prefill was -0.09%, both inside the sub-percent noise band
metric_name: prefill_cuda_graph_capture_seconds
metric_before: 102.83
metric_after: 49.15
metric_direction: lower
metric_level: L2
cell: qwen35-122b-sglang-tp2
gate_module: omoe.gate_qwen35_sglang_tp2
precision: fp8
fp8_baseline_attr: sglang_checkpoint_native_block_fp8
recipe_outcomes: hybrid-prefill-attention-trtllm-sm100=HELD
direction_id: qwen35-tp2-p18-sparse-prefill-graph
direction_outcome: TESTED_WIN
direction_reason_code: MEASURED_COMPOSED_WIN
direction_reason: Keeping every default prefill graph bucket through 16K and adding only 32K preserved all seven exact workload cells and P13 throughput while cutting capture time by 52.2% and graph memory by 1.15 GiB.
direction_evidence: RESULT.md,runs/qwen35-tp2-p18-sparse-prefill-graph/evidence/sparse-prefill-graph-summary.json,runs/qwen35-tp2-p18-sparse-prefill-graph/evidence/EXTERNAL-ARTIFACTS.json
direction_reopen_trigger: Add another sparse bucket only when a registered prompt-length class requires it, and re-run exact outputs because graph shape is numerical state.
summary: Compose the P13 32K Triton chunk with the normal prefill graph buckets through 16K plus one 32K bucket; this retains the runtime win while removing 31 irrelevant captures, 53.68 seconds of startup, and 1.15 GiB of graph memory.
---

# Qwen3.5 TP2 P18 sparse 32K prefill graph ladder — WIN

## Decision

For the P13 Triton 32K launch, do not accept the automatically generated dense
512-token ladder between 16K and 32K. Configure the prefill graph list as:

- every normal generated bucket through 16K; and
- one additional bucket at 32768.

This retains all registered 1K/8K/32K and decode service cells while avoiding
31 unused intermediate captures. It is the recommended composition whenever
the P13 32K chunk is selected.

## Exact full-matrix result

The sparse ladder passed three rounds across all seven frozen cells: 21/21
outputs exact. Relative to the immediately preceding dense-32K matrix, median
throughput changed by:

| Cell | Sparse versus dense |
|---|---:|
| decode B1 | +0.75% |
| decode B8 | +0.09% |
| decode B32 | +0.07% |
| decode B108 | -0.53% |
| prefill 1K | +0.16% |
| prefill 8K | +0.20% |
| prefill 32K | -0.09% |

Every cell is within one percent. These are parity measurements, not seven
independent speed claims. The important retained value is P13's bracketed
`+12.98%` at B1 32K versus the 16K chunk.

## Startup and memory result

| 32K launch | Captured prefill buckets | Capture time | Graph memory |
|---|---:|---:|---:|
| dense generated ladder | 106 | 102.83 s | 9.87 GiB |
| sparse through-16K + 32K | 75 | 49.15 s | 8.72 GiB |

The sparse ladder removes 31 captures, cuts capture time by 52.20%, and saves
1.15 GiB. Available memory after all graph captures increased from 23.97 to
25.11 GiB. Usable KV capacity remained 3,819,548 tokens and maximum running
requests remained 109.

## Mechanism and boundary

The 32K graph itself is required for the single-chunk runtime win and dominates
the remaining memory cost. Intermediate 16.5K-to-31.5K buckets are unnecessary
for the registered workload, yet each adds capture work and graph state. The
sparse list removes only those unrequested shapes.

Do not generalize this into arbitrary graph-bucket deletion. P10 showed that a
decode bucket change can alter frozen output. This composition is accepted only
because every intended bucket and the complete seven-cell matrix were re-run
exactly.

## Infrastructure disposition

The launch wrapper, exact runner, service record, and runtime artifacts are
sealed externally with size and SHA-256 metadata. Physical GPUs 1/2, source,
checkpoint, provider binaries, and frozen oracle stayed pinned. No runtime
source change is admitted.

TASK-DONE qwen35-tp2-p18-sparse-prefill-graph
