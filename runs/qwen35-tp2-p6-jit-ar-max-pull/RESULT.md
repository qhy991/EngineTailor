---
slug: qwen35-tp2-p6-jit-ar-max-pull
verdict: STOP
gate: FAIL
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none measured; service qualification was stopped before candidate timing because the frozen runtime identity was unavailable
metric_name: decode_b108_generated_tokens_per_second
metric_before:
metric_after:
metric_direction: higher
metric_level: L2
cell: qwen35-122b-sglang-tp2
precision: fp8
fp8_baseline_attr: sglang_checkpoint_native_block_fp8
direction_id: qwen35-tp2-p6-jit-ar-max-pull
direction_outcome: TESTED_STOP
direction_reason_code: INFRASTRUCTURE_STOP
direction_reason: The opt-in 128 MiB pull ceiling is implemented, CPU-tested, and pushed with the 16 MiB default unchanged, but no service A/B is admissible after the frozen FlashInfer DSOs drifted and the default B108 baseline changed output.
direction_evidence: RESULT.md,runs/qwen35-tp2-p6-jit-ar-max-pull/evidence/candidate-summary.json,runs/qwen35-tp2-p5-hybrid-attention-gdn/evidence/runtime-artifact-drift.json,runs/qwen35-tp2-p4-communication-composition/evidence/allreduce-summary.json
direction_reopen_trigger: Restore or reseal the frozen runtime under the artifact manifest, prove an exact B1/B108 baseline, then run seven-round baseline-A / 128-MiB-candidate / baseline-B service brackets.
summary: The JIT pull-ceiling knob is safely available on its pushed SGLang branch, but it remains opt-in and unqualified because the service authority drifted before A/B measurement.
---

# Qwen3.5 TP2 P6 JIT all-reduce pull ceiling — STOP

## Decision

Do not change the production 16 MiB ceiling. The 128 MiB candidate remains an
opt-in research switch on the pushed SGLang branch and is not promoted.

SGLang commit `335ca6750` adds
`SGLANG_JIT_CUSTOM_ALL_REDUCE_MAX_PULL_SIZE_BYTES`, validates positive integer
input, and preserves the existing 16 MiB behavior when unset. Four focused CPU
tests passed. The branch is
`dgmk/goal/qwen35-tp2-jit-ar-max-pull`.

## Motivation and stop

The earlier isolated communication sweep showed that JIT remains attractive
at large messages: at 96 MiB it measured `171.361 us`, versus `217.385 us` for
NCCL Simple. That mechanism justified a service screen despite a projected
end-to-end effect of only about `1.47%` at B108.

The matched service harness was prepared for seven rounds in
baseline-A / candidate / baseline-B order. Its first launch was rejected by a
duplicate local GPU lock before model load. Before the clean retry could run,
the shared FlashInfer cache had been rebuilt and a same-source default baseline
changed the frozen B108 output. The loaded DSO hashes also differed from the
last exact baseline. Candidate timing under that environment would not answer
the production question, so the run was stopped.

This is not a negative performance result. It is an infrastructure stop with a
precise reopen condition: restore the frozen binary identity or seal a new
reference, require the new runtime-manifest preflight to pass, then execute the
already-defined bracketed service comparison.

TASK-DONE qwen35-tp2-p6-jit-ar-max-pull
