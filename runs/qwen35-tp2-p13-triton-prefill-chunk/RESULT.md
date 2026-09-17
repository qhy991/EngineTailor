---
slug: qwen35-tp2-p13-triton-prefill-chunk
verdict: WIN
gate: PASS
default_on: false
win_bar_met: true
strategic_merge: false
regressions: full-matrix decode B1/B8 changed -0.12%/-0.36% and prefill 8K changed -0.77%; dense 32K graph capture added about 54 seconds and 4.43 GiB versus the 16K launch
metric_name: prefill_b1_i32767_input_tokens_per_second
metric_before: 29011.968940567145
metric_after: 32777.679623617834
metric_direction: higher
metric_level: L2
cell: qwen35-122b-sglang-tp2
gate_module: omoe.gate_qwen35_sglang_tp2
precision: fp8
fp8_baseline_attr: sglang_checkpoint_native_block_fp8
recipe_outcomes: hybrid-prefill-attention-trtllm-sm100=HELD
direction_id: qwen35-tp2-p13-triton-prefill-chunk
direction_outcome: TESTED_WIN
direction_reason_code: MEASURED_SCOPED_WIN
direction_reason: Default Triton with chunk and max-prefill 32768 avoided the two-part 32K request and beat both seven-round controls by about 13%, while the complete service matrix remained exact and non-32K cells stayed within one percent except an unusably noisy 1K control.
direction_evidence: RESULT.md,runs/qwen35-tp2-p13-triton-prefill-chunk/evidence/triton-prefill-chunk-summary.json,runs/qwen35-tp2-p13-triton-prefill-chunk/evidence/EXTERNAL-ARTIFACTS.json
direction_reopen_trigger: Revisit another chunk only for a new prompt-length bucket; reduce startup and graph-memory cost by pruning graph buckets without changing the exact workload buckets.
summary: For Triton service classes that include B1 32K prefill, set chunked-prefill-size and max-prefill-tokens to 32768; this adds about 13% at 32K with an exact seven-cell matrix, but remains slower than the isolated TRT-LLM long-prefill route and carries a dense graph-capture cost.
---

# Qwen3.5 TP2 P13 default-Triton prefill chunk — WIN

## Decision

For a Triton service class that must handle B1 32K prefill, use:

```text
--chunked-prefill-size 32768
--max-prefill-tokens 32768
```

This is a workload-specific launch option, not a new universal default. The
already-qualified isolated TRT-LLM B1 32K service remains substantially faster
at roughly 57K input tok/s. The Triton option is valuable when a service must
retain the default attention provider or carry mixed traffic in one exact
process.

## Initial exact screen

All samples matched the frozen outputs:

| Case | 16K chunk | 8K chunk | 32K chunk |
|---|---:|---:|---:|
| B1 prefill 8K | 46828.834 | 47280.111 | 46540.470 |
| B1 prefill 32K | 29040.815 | 26695.325 | 32747.290 |

The 8K chunk regressed 32K by 8.08%. The 32K chunk improved 32K by 12.76%
but was 0.62% lower at 8K, so the larger chunk advanced to confirmation only
for the 32K-heavy service class.

## Seven-round bracketed confirmation

Independent process launches measured:

| Arm | Median input tok/s |
|---|---:|
| 16K control before | 29014.200 |
| 32K candidate | 32777.680 |
| 16K control after | 28995.094 |
| pooled 16K controls | 29011.969 |

The candidate beat the two adjacent controls by 12.97% and 13.05%, and the
pooled controls by 12.98%. All 21 outputs were exact.

## Complete service matrix

A fresh baseline/candidate matrix passed all seven frozen cells for three
rounds. Decode B1/B8/B32/B108 changed by `-0.12%`, `-0.36%`, `+1.03%`, and
`+1.86%`; the last positive movement is treated as non-regression rather than
an independent win. Prefill 8K changed `-0.77%`, while 32K repeated at
`+12.99%`.

The 1K control was temporally unstable (`13.1K` to `19.9K` input tok/s), so no
1K speed claim is made. The candidate's three 1K samples were stable at
`19.3K` to `20.0K`, and every output remained exact.

## Deployment cost

The larger maximum creates a dense prefill graph ladder through 32K. Relative
to the 16K launch, prefill graph capture rose from about 49 to 103 seconds and
graph memory from 5.44 to 9.87 GiB. Usable KV capacity stayed at 3,819,548
tokens and maximum running requests stayed at 109, so steady capacity did not
fall, but cold-start and reserved-memory costs remain material.

The next bounded step is to preserve every existing bucket through 16K and add
only the exact 32K bucket. That follow-up must re-run the full frozen matrix;
bucket sparsification is not assumed numerically invisible.

## Infrastructure disposition

All arms used physical GPUs 1/2, source
`2a51dee179cb3ebde8cf54185017eba65217203a`, the accepted checkpoint
manifest, and the same pinned provider binaries. Exact runners, server records,
and control samples are sealed externally with size and SHA-256 metadata. No
runtime source change is admitted.

TASK-DONE qwen35-tp2-p13-triton-prefill-chunk
