---
slug: qwen35-tp2-p11-long-prefill-chunk
verdict: WIN
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: chunk 32768 was 0.16% slower at 8K; the TRT-LLM prefill process changed frozen B108 output on every independent launch and remains forbidden outside isolated B1 long-prefill service
metric_name: prefill_b1_i32767_input_tokens_per_second
metric_before: 56267.84192318188
metric_after: 57073.579758296844
metric_direction: higher
metric_level: L2
cell: qwen35-122b-sglang-tp2
gate_module: omoe.gate_qwen35_sglang_tp2
precision: fp8
fp8_baseline_attr: sglang_checkpoint_native_block_fp8
recipe_outcomes: hybrid-prefill-attention-trtllm-sm100=HELD
direction_id: qwen35-tp2-p11-long-prefill-chunk
direction_outcome: TESTED_WIN
direction_reason_code: MEASURED_SCOPED_WIN
direction_reason: On the already-qualified isolated B1 32K TRT-LLM prefill service, chunk and max-prefill size 32768 retained exact output and beat both seven-round 16384 controls by 2.05% and 1.10%, or 1.43% versus pooled controls.
direction_evidence: RESULT.md,runs/qwen35-tp2-p11-long-prefill-chunk/evidence/long-prefill-chunk-summary.json,runs/qwen35-tp2-p11-long-prefill-chunk/evidence/EXTERNAL-ARTIFACTS.json
direction_reopen_trigger: Reopen wider deployment only if TRT-LLM MHA passes the frozen B108 matrix across independent process launches; retest another chunk only with a bracketed exact B1 long-prefill replay.
summary: Add chunked-prefill-size 32768 and max-prefill-tokens 32768 to the existing process-level TRT-LLM MHA opt-in only for isolated B1 32K prefill. The repeatable gain is small but real; 8K and mixed/high-batch traffic keep their prior settings.
---

# Qwen3.5 TP2 P11 long-prefill chunk sizing — scoped WIN

## Decision

For the already-qualified isolated B1 32K TRT-LLM prefill service, add:

```text
--prefill-attention-backend trtllm_mha
--chunked-prefill-size 32768
--max-prefill-tokens 32768
```

Keep the existing 16K chunk at B1 8K, where the candidate was `-0.16%`. Do
not use either TRT-LLM launch in mixed or high-batch service. This is a
small process-level configuration win, not a global default or source change.

## Exact scoped screen

Both arms matched the frozen outputs for three rounds at B1 8K and B1 32K:

| Case | 16K chunk | 32K chunk | Change |
|---|---:|---:|---:|
| B1 prefill 8K | 56406.763 | 56316.531 | -0.16% |
| B1 prefill 32K | 56190.421 | 57038.873 | +1.51% |

Because the 32K result is below the historical five-percent bar, it was not
accepted from this single A/B.

## Seven-round bracketed confirmation

Independent process launches produced:

| Arm | Median input tok/s |
|---|---:|
| 16K control before | 55925.980 |
| 32K candidate | 57073.580 |
| 16K control after | 56453.850 |
| pooled 16K controls | 56267.842 |

The candidate beat the before and after controls by `2.05%` and `1.10%`,
respectively, and the pooled controls by `1.43%`. All 21 confirmation samples
matched the frozen B1 32K output. The gain therefore survives temporal drift
and is retained despite being modest.

## Scope boundary rechecked

The unchanged Triton process passed frozen B108 for three measured rounds at
`2696.561 generated tok/s`. In contrast, the 16K TRT-LLM prefill process failed
B108 on all three independent restarts and produced two different wrong output
hashes. The 32K chunk also changed B108 to a third hash.

This does not invalidate the P5 contract, whose qualified scope was explicitly
`B1 prefill at 8192 and 32767 input tokens`; it strengthens the requirement for
separate process routing. The chunk win cannot be composed into mixed traffic.

## Infrastructure disposition

Every arm rechecked the pinned runtime binaries and used physical GPUs 1/2,
source `2a51dee179cb3ebde8cf54185017eba65217203a`, the accepted checkpoint
manifest, and frozen matrix v3. Exact runners, wrappers, service records,
restart failures, and confirmation controls are sealed externally with size
and SHA-256 metadata. No runtime source is admitted.

TASK-DONE qwen35-tp2-p11-long-prefill-chunk
