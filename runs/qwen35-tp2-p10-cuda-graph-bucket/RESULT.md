---
slug: qwen35-tp2-p10-cuda-graph-bucket
verdict: FAIL
gate: FAIL
default_on: false
win_bar_met: false
strategic_merge: false
regressions: adding an exact B108 decode CUDA Graph bucket changed the frozen B108 output after B1/B8/B32 passed
metric_name: qualified_custom_decode_graph_buckets
metric_before: 1
metric_after: 0
metric_direction: higher
metric_level: L0
cell: qwen35-122b-sglang-tp2
gate_module: omoe.gate_qwen35_sglang_tp2
precision: fp8
fp8_baseline_attr: sglang_checkpoint_native_block_fp8
recipe_outcomes: decode-attention-context-bucket-graph=FAILED_TO_HOLD
direction_id: qwen35-tp2-p10-cuda-graph-bucket
direction_outcome: TESTED_FAIL
direction_reason_code: CORRECTNESS_FAIL
direction_reason: Replacing the B108 request's default padded graph tier with an exact 108 graph changed the frozen B108 output, so the potential padding reduction cannot be timed or promoted.
direction_evidence: RESULT.md,runs/qwen35-tp2-p10-cuda-graph-bucket/evidence/cuda-graph-bucket-summary.json,runs/qwen35-tp2-p10-cuda-graph-bucket/evidence/EXTERNAL-ARTIFACTS.json
direction_reopen_trigger: Reopen only after the exact graph tier reproduces frozen B108 across repeated controls, or after the frozen service contract explicitly permits the numerical change.
summary: CUDA Graph batch shape is part of the numerical service contract on this provider. The exact B108 tier is not an admissible optimization even though lower decode buckets remain exact.
---

# Qwen3.5 TP2 P10 exact B108 CUDA Graph bucket — FAIL

## Decision

Keep the resolved default decode CUDA Graph bucket set. Do not add batch 108
to the explicit capture list for this Qwen3.5-122B TP2 B200 provider.

The unchanged baseline passed three exact rounds at B1/B8/B32/B108, with
medians of `200.456`, `1029.961`, `2012.823`, and `2706.208` generated tok/s.
The candidate preserved the frozen B1, B8, and B32 warmup outputs, then changed
the B108 output before any performance round could begin.

## Failed mechanism

The launch requested the full default batch list plus `108`:

```text
--cuda-graph-bs-decode 1 2 4 8 12 16 24 32 40 48 56 64 72 80 88 96 104 108 112 120 128
```

At runtime the provider could host 109 running requests. The default path can
therefore pad B108 to its resolved 109 capture tier; the candidate instead
replayed an exact 108 tier. That one-row shape change was enough to change the
frozen output from
`0c8c42d59d6d992b05cc74d3a8d0d91c2d837108560c18d97738cbde4bdc8b24`
to `cd0f5314684ba3479f7fd2d3eee0bca82b92861a7942d7704ce230dd090d84ab`.

The theoretical padding saving is therefore outside the accepted service
semantics. Lower-batch exactness cannot authorize B108 timing.

## Infrastructure disposition

Both arms rechecked the pinned runtime binaries before launch and used physical
GPUs 1/2, source `2a51dee179cb3ebde8cf54185017eba65217203a`, the accepted
checkpoint manifest, and frozen matrix v3. The exact runner, wrappers, passing
baseline, and failure log are sealed externally with size and SHA-256 metadata.
No runtime source or launch option is admitted.

TASK-DONE qwen35-tp2-p10-cuda-graph-bucket
