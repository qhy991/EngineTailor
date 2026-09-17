---
slug: qwen35-tp2-p14-torch-compile
verdict: FAIL
gate: FAIL
default_on: false
win_bar_met: false
strategic_merge: false
regressions: both compile scopes crashed during decode CUDA Graph capture with an illegal memory access before the service became ready
metric_name: startup_qualified_compile_arms
metric_before: 2
metric_after: 0
metric_direction: higher
metric_level: L0
cell: qwen35-122b-sglang-tp2
gate_module: omoe.gate_qwen35_sglang_tp2
precision: fp8
fp8_baseline_attr: sglang_checkpoint_native_block_fp8
recipe_outcomes: torch-compile-fusion-reopens-graph-replay-stop=DID_NOT_HOLD
direction_id: qwen35-tp2-p14-torch-compile
direction_outcome: TESTED_FAIL
direction_reason_code: CORRECTNESS_FAIL
direction_reason: Whole-service compile and a second launch restricted to decode graph batches through 8 both hit the same illegal memory access during graph capture, so neither candidate reached the exact-output gate.
direction_evidence: RESULT.md,runs/qwen35-tp2-p14-torch-compile/evidence/torch-compile-summary.json,runs/qwen35-tp2-p14-torch-compile/evidence/EXTERNAL-ARTIFACTS.json
direction_reopen_trigger: Reopen only after the pinned SGLang and Torch stack can capture the compiled Qwen3.5 hybrid decode path without an illegal address, then repeat the frozen matrix before timing.
summary: Keep Torch compilation disabled for this service; reducing the compile and graph batch ceiling to 8 does not repair graph-capture safety.
---

# Qwen3.5 TP2 P14 Torch compile — FAIL

## Decision

Keep Torch compilation disabled. The candidate never became a serving process,
so no performance sample is admissible and no runtime source change is retained.

The first arm enabled compilation with a maximum compiled batch of 8 while
retaining the standard decode graph ladder through 128. The server failed while
capturing the decode graph with an illegal memory access. A follow-up isolated
the candidate further by limiting the decode graph to batches through 8. It
failed at the same capture boundary with the same CUDA error.

## Controls

The unchanged service passed three exact rounds before each valid candidate:

| Control | B1 tok/s | B8 tok/s | B32 tok/s | B108 tok/s |
|---|---:|---:|---:|---:|
| standard graph ladder | 202.234 | 1029.690 | 2022.114 | 2705.995 |
| graph batches through 8 | 189.680 | 993.606 | — | — |

The lower second control is not interpreted as a product regression: it was a
separate small-batch launch used only to test whether graph size caused the
crash. Its six recorded outputs were exact.

## Failure boundary

Both valid attempts reached model loading and failed in decode CUDA Graph
initialization before health admission. The second attempt removes graph sizes
above 8 from the equation, so the failure is not caused solely by capturing
B16–B128. Disabling decode graphs would evade the crash but violates the service
performance contract and was not treated as a candidate.

One earlier retry collided with the GPU lease and produced no scientific
evidence. It is retained only as an infrastructure log and is excluded from the
two-attempt conclusion above.

## Infrastructure disposition

Physical GPUs 1/2, source
`2a51dee179cb3ebde8cf54185017eba65217203a`, checkpoint, provider binaries,
and frozen inputs stayed pinned. Candidate launchers and all valid logs are
sealed externally by size and SHA-256. No candidate code or launch default is
admitted.

TASK-DONE qwen35-tp2-p14-torch-compile
