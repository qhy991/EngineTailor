---
slug: qwen35-tp2-p19-dense-fp8-backends
verdict: FAIL
gate: FAIL
default_on: false
win_bar_met: false
strategic_merge: false
regressions: FlashInfer TRT-LLM and Triton changed the frozen B8 output; FlashInfer CUTLASS could not implement a checkpoint GEMM and CUTLASS is rejected upstream on SM100
metric_name: full_matrix_qualified_dense_fp8_backends
metric_before: 4
metric_after: 0
metric_direction: higher
metric_level: L0
cell: qwen35-122b-sglang-tp2
gate_module: omoe.gate_qwen35_sglang_tp2
precision: fp8
fp8_baseline_attr: sglang_checkpoint_native_block_fp8
recipe_outcomes: blockscaled-fp8-scope-by-M=HELD
direction_id: qwen35-tp2-p19-dense-fp8-backends
direction_outcome: TESTED_FAIL
direction_reason_code: CORRECTNESS_FAIL
direction_reason: Every alternative dense/shared FP8 backend failed before full-matrix timing; the two runnable alternatives both passed B1 then produced distinct wrong B8 hashes.
direction_evidence: RESULT.md,runs/qwen35-tp2-p19-dense-fp8-backends/evidence/dense-fp8-backends-summary.json,runs/qwen35-tp2-p19-dense-fp8-backends/evidence/EXTERNAL-ARTIFACTS.json
direction_reopen_trigger: Reopen a backend only after its exact B8 output matches the pinned oracle, or after an upstream SM100 implementation makes the unsupported checkpoint shape runnable.
summary: Retain DeepGEMM for dense/shared FP8 GEMMs; no alternative backend qualifies across the exact Qwen3.5 TP2 matrix.
---

# Qwen3.5 TP2 P19 dense/shared FP8 backends — FAIL

## Decision

Retain DeepGEMM. None of the four alternative backends qualifies for the full
service matrix, and no runtime source or launch default is admitted.

| Candidate | Earliest decisive result |
|---|---|
| FlashInfer TRT-LLM | B1 exact; B8 output mismatch |
| Triton | B1 exact; B8 output mismatch |
| FlashInfer CUTLASS | checkpoint GEMM rejected by `can_implement` |
| CUTLASS | explicitly deprecated by pinned SGLang on SM100 |

The two B8 failures produced different hashes. This is consistent with the
known shape sensitivity of block-scaled FP8 paths and rules out treating the
B1 pass as general backend correctness.

## Baseline authority

The unchanged DeepGEMM service passed all six screened cells. Its one-round
values were 201.530, 1033.712, 2030.623, and 2713.969 generated tok/s for
B1/B8/B32/B108, plus 46470.289 and 28977.696 input tok/s for 8K/32K
prefill. Performance was interpreted only after exact output.

## B1 follow-up

FlashInfer TRT-LLM was separately bracketed for seven B1 rounds because B1 had
passed the screen. Candidate median was 200.608 tok/s. The controls moved from
204.792 before to 191.464 after, a 6.51% drift. The candidate is +1.19% versus
the pooled 14-sample control median, but that difference is far smaller than
the control movement and is not a reliable speed claim. More importantly, the
same backend already fails B8, so the B1-only result cannot qualify a general
service backend.

## Infrastructure disposition

The final screen corrected two earlier harness-only admission mistakes before
any candidate conclusion was drawn. Physical GPUs 1/2, source, checkpoint,
provider binaries, and frozen inputs stayed pinned. Candidate launchers,
failure logs, exact results, and the B1 bracket are sealed externally with size
and SHA-256 metadata.

TASK-DONE qwen35-tp2-p19-dense-fp8-backends
