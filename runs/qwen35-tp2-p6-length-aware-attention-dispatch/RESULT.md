---
slug: qwen35-tp2-p6-length-aware-attention-dispatch
verdict: FAIL
gate: FAIL
default_on: false
win_bar_met: false
strategic_merge: false
regressions: page-size 32 and page-size 16 dispatch candidates both changed the frozen B108 output on round 2
metric_name: decode_b108_exact_output_rounds
metric_before: 3
metric_after: 1
metric_direction: higher
metric_level: L0
cell: qwen35-122b-sglang-tp2
gate_module: omoe.gate_qwen35_sglang_tp2
precision: fp8
fp8_baseline_attr: sglang_checkpoint_native_block_fp8
recipe_outcomes: hybrid-prefill-attention-trtllm-sm100=HELD
direction_id: qwen35-tp2-p6-length-aware-attention-dispatch
direction_outcome: TESTED_FAIL
direction_reason_code: CORRECTNESS_FAIL
direction_reason: Threshold-8192 request-time dispatch preserved the lower-load matrix and long-prefill speedups but changed the frozen B108 output with page sizes 32 and 16; the unchanged control passed all three B108 rounds.
direction_evidence: RESULT.md,runs/qwen35-tp2-p6-length-aware-attention-dispatch/evidence/dispatch-summary.json,runs/qwen35-tp2-p6-length-aware-attention-dispatch/evidence/EXTERNAL-ARTIFACTS.json
direction_reopen_trigger: Reopen only with an upstream phase selector that does not monkeypatch backend objects at request time and that passes repeated exact B108 plus mixed short/long traffic before performance admission.
summary: Dynamic TRT-LLM long-prefill dispatch is rejected for default-on use despite strong long-prefill throughput because both tested page sizes fail the frozen B108 exact-output gate; retain the explicit isolated-service opt-in from P5.
---

# Qwen3.5 TP2 P6 length-aware attention dispatch — FAIL

## Decision

Do not merge the experimental provider, gate, or request-time dispatch source.
Keep the P5 phase-specific `--prefill-attention-backend trtllm_mha` recipe as
an explicit long-prefill service opt-in, with production defaults unchanged.

The candidate selected Triton below 8192 prompt tokens and TRT-LLM MHA at or
above that threshold. Page size 32 was the better static balance: relative to
the same-source P5 baselines it measured `-6.16%` at 1K, `+20.43%` at 8K, and
`+94.83%` at 32K. Page size 16 measured `-7.78%`, `+19.36%`, and `+93.46%`.
Every static page-size sample matched its frozen output.

## Lower-load dynamic screen

The page-size 32 dispatcher passed three exact rounds at decode B1/B8/B32 and
prefill 1K/8K/32K. Against the frozen matrix medians, decode changed only
`+0.32%`, `-0.26%`, and `-0.08%`; 1K prefill changed `-2.05%`, while 8K and
32K improved `18.61%` and `90.93%`. Those results made a full B108 guard
mandatory rather than sufficient for admission.

## Exact-output rejection

For page size 32, B108 warmup and the first measured round matched the frozen
output. Round 2 changed position 0 from expected
`0c8c42d59d6d992b05cc74d3a8d0d91c2d837108560c18d97738cbde4bdc8b24`
to `273cabf4e3b756cb9ba1a3500c945d8e9d850eb9ddeb7c3683bbe9550424379d`.
Page size 16 repeated the failure at the same round and position, producing
`5fac4c87709ddaee7fc799006cf3b24369f047dfbc18d618bf021e78d29e31a8`.

An unchanged Triton control then passed warmup plus all three measured B108
rounds under the same source, checkpoint, physical GPUs 1/2, and frozen oracle.
Its median was `2696.699 tok/s` with values `2717.702`, `2694.187`, and
`2696.699`. This control rejects baseline nondeterminism as the explanation and
attributes the failure to the dispatch candidate.

## Infrastructure disposition

The exact experimental launcher, harness, overlay, guard scripts, and gate
snapshot were sealed in external storage with size and SHA-256 metadata. Git
contains only compact summaries and artifact references. No candidate runtime
source is admitted by this archive. The existing production defaults and the
already-qualified explicit long-prefill option are unchanged.

TASK-DONE qwen35-tp2-p6-length-aware-attention-dispatch
