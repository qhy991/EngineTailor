---
slug: qwen35-tp2-p3-scheduler-resource-controls
verdict: STOP
gate: n/a
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: captured84_full_moe_cuda_graph_us
metric_before: 115.80800265073776
metric_after: 115.84000289440155
metric_direction: lower
metric_level: L1
cell: qwen35-122b-sglang-tp2
precision: fp8
fp8_baseline_attr: sglang_checkpoint_native_block_fp8
direction_id: qwen35-tp2-p3-scheduler-resource-controls
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: DeepGEMM num_sms was noise-equivalent after five-seed confirmation, while the CUTLASS resource candidate won the isolated FC2 leaf but lost that gain in the complete captured-route MoE CUDA Graph.
direction_evidence: RESULT.md,runs/qwen35-tp2-p3-scheduler-resource-controls/evidence/deepgemm-num-sms-summary.json,runs/qwen35-tp2-p3-scheduler-resource-controls/evidence/cutlass-grid148-summary.json,runs/qwen35-tp2-p3-scheduler-resource-controls/evidence/EXTERNAL-ARTIFACTS.json
direction_reopen_trigger: Reopen only with a full-MoE change that removes work outside FC2 or a new runtime whose same-session full-path confidence interval is below parity.
summary: Runtime SM-count tuning did not survive confirmation; Stage6/REG120/TMEM64/grid148 improved the isolated real-route FC2 leaf but was 0.0345 percent slower in the complete MoE CUDA Graph, so no OMoE runtime source was promoted.
---

# Qwen3.5 TP2 P3 scheduler and resource controls — STOP

## Decision

Two quota-stopped Qwen3.5 directions were completed locally and tested on an
exclusive physical B200 GPU 2. Neither enters the OMoE runtime:

1. DeepGEMM `num_sms=64` did not produce a repeatable improvement over the
   installed `num_sms=148` path.
2. The CUTLASS Stage6/REG120/TMEM64 kernel with a grid of one persistent CTA
   per physical SM has a real isolated-FC2 improvement, but the complete MoE
   CUDA Graph is tied/slightly slower. The source is preserved default-off on
   experimental GitHub branches, not merged into the production selector.

The consulted recipe
`register-budget-requires-occupancy-limiter-match` held: reducing resources
and changing occupancy is insufficient unless the launch grid and full-path
bottleneck both benefit.

## DeepGEMM runtime SM-count sweep

The screen covered `num_sms={24,32,48,64,96,128,148}` on three seeds using
the real layer-0 shared-expert down-projection weights. The apparent 64-SM lead
was then repeated with five new seeds, 21 paired blocks per seed, 500 warm
iterations and 64 forced-cold iterations per block.

| Scope | Regime | Candidate/control geomean | 95% bootstrap CI | Paired wins |
|---|---|---:|---:|---:|
| GEMM | warm | 0.998483 | [0.995854, 1.000937] | 53/105 |
| GEMM | cold | 0.999609 | [0.998939, 1.000277] | 41/105 |
| quant + GEMM wrapper | warm | 1.002069 | [0.999546, 1.004867] | 44/105 |
| quant + GEMM wrapper | cold | 0.999270 | [0.995302, 1.003409] | 50/105 |

Every output was finite and bitwise identical. All confidence intervals cross
parity, and the wrapper's warm direction is slower. `tc_util` is not consumed
by the installed SM100 heuristic, while PDL only changes launch dependency
metadata in this lane, so the current runtime-control family is closed.

## CUTLASS Stage6/REG120/TMEM64/grid148

The candidate keeps the narrow `128x8x128` Stage6 kernel and its two-resident-
CTA-capable register/TMEM/shared-memory footprint, but launches only one
persistent scheduler CTA per the B200's 148 physical SMs. This avoids the
duplicated scheduler wave that made grid296 about 4% slower.

Two fresh random-data seeds across three real-route scales produced 36/36
isolated FC2 wins and exact BF16 output:

| Route case | Candidate/stable geomean | Leaf speedup | Wins |
|---|---:|---:|---:|
| captured84 | 0.987324 | 1.268% | 12/12 |
| active128 | 0.960868 | 3.913% | 12/12 |
| active256 | 0.997924 | 0.208% | 12/12 |
| all cases | 0.981914, CI [0.976656, 0.986965] | 1.809% | 36/36 |

The complete captured84 MoE CUDA Graph includes preparation, quant/shuffle,
W13, SiLU, second quant, FC2, and weighted combine. In 12 alternating-order
rounds it measured 115.808 us stable versus 115.840 us candidate, a geomean
ratio of 1.000345 with CI [1.000161, 1.000553] and 0/12 candidate wins. The
output SHA-256 was identical. The leaf saving is therefore fully diluted by
the reachable full path and is not a service or end-to-end win.

## Source preservation

No runtime source from this rejected lane is merged into OMoE. Reproducible,
default-off source is preserved in `qhy991/SGLang-DGMK`:

- SGLang branch `goal/cutlass-fp8-moe-narrow-stage6-reg120-tmem64-grid148`,
  commit `f833e1057b50b24713282e8cf71278cf8c5b58b7`;
- independent vendor branch
  `vendor/cutlass-sm100-blockwise-stage6-reg120-tmem64-grid148`, commit
  `a13d947308f00084d0bea424589ad2c18959f7c8`.

The SGLang route remains behind its strict balanced-routing environment
contract and stock CUTLASS remains the default. Current qualified Qwen3.5 TP2
serving uses FlashInfer routed MoE, so this CUTLASS-only leaf result is not
described as a production-provider improvement.

Raw samples and logs remain outside Git under the external experiment root.
Only compact summaries and hashes are committed; no tracing or build output is
included.

TASK-DONE qwen35-tp2-p3-scheduler-resource-controls
