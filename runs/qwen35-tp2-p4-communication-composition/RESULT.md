---
slug: qwen35-tp2-p4-communication-composition
verdict: STOP
gate: FAIL
default_on: false
win_bar_met: false
strategic_merge: false
regressions: decode-b32-i1024-o64 exact output mismatch for both alternative fusion paths
metric_name: decode_b108_generated_tokens_per_second
metric_before: 2705.925229
metric_after:
metric_direction: higher
metric_level: L2
cell: qwen35-122b-sglang-tp2
precision: fp8
fp8_baseline_attr: sglang_checkpoint_native_block_fp8
direction_id: qwen35-tp2-p4-communication-composition
direction_outcome: TESTED_STOP
direction_reason_code: CORRECTNESS_STOP
direction_reason: The default auto-selected MNNVL path passed every frozen output, while forced TRT-LLM fusion and disabled FlashInfer fusion both changed the frozen B32 output before timing; NCCL protocol controls remained slower than the isolated JIT path and cannot rescue either failed service path.
direction_evidence: RESULT.md,runs/qwen35-tp2-p4-communication-composition/evidence/allreduce-summary.json,runs/qwen35-tp2-p4-communication-composition/evidence/service-summary.json,runs/qwen35-tp2-p4-communication-composition/evidence/EXTERNAL-ARTIFACTS.json
direction_reopen_trigger: Reopen only after an upstream communication implementation restores the frozen TP2 outputs, then repeat a bracketed service A/B rather than promoting isolated all-reduce timing.
summary: Communication composition is closed source-neutral: default MNNVL is the only tested exact service path, both alternative fusion paths fail the frozen B32 output, and NCCL protocol forcing loses to JIT at large messages.
---

# Qwen3.5 TP2 P4 communication composition — STOP

## Decision

Keep the SGLang B200 default, which resolves FlashInfer all-reduce fusion to
`mnnvl`. No source, launch default, or environment setting is promoted.

The isolated all-reduce study found real backend differences, but the service
correctness authority closed both alternatives before their performance could
be considered:

- forced `trtllm` fusion changed the frozen output for
  `decode-b32-i1024-o64` during warmup;
- disabling FlashInfer fusion, which exposes the JIT custom all-reduce path,
  changed the same frozen output during warmup;
- the untouched default passed all four frozen cases in two independent
  five-round runs.

Performance cannot rescue a wrong candidate, so the microbenchmark win is not
an end-to-end optimization claim.

## Isolated mechanism

For the default message sweep, JIT was best for tiny messages and for messages
at or above 4 MiB. FlashInfer TRT-LLM was narrowly best from roughly 128 KiB
through 3 MiB. At production-scale messages from 16 to 128 MiB, JIT latency was
`33.265–227.010 us`, versus NCCL default `57.106–280.507 us`: a 19.1–41.8%
latency reduction in isolation.

Protocol forcing did not expose a better NCCL option. `Simple` was the best
NCCL protocol at every tested large size, but still measured
`56.988–280.480 us`; `LL128` measured `67.270–386.687 us`, and `LL` measured
`130.142–967.543 us`. None beat JIT, and none changes the service verdict.

## Service controls and noise

The exact source was SGLang commit
`2a51dee179cb3ebde8cf54185017eba65217203a`. Baseline A medians were
`203.387`, `2028.012`, and `2705.925 tok/s` for decode B1/B32/B108, plus
`20120.576 input tok/s` for prefill B1 1K. Baseline B measured `201.727`,
`2023.718`, `2715.994`, and `19177.844`, respectively.

Decode B108 reproduced within +0.37%, while prefill shifted -4.69% and the last
baseline-A round was a pronounced low outlier. This brackets the cross-instance
and thermal noise and prevents treating sub-percent movements as wins.

Raw logs and full service samples remain in external experiment storage. Git
contains only compact numerical summaries and content hashes.

TASK-DONE qwen35-tp2-p4-communication-composition
