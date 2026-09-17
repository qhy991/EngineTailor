---
slug: qwen35-tp2-p7-gdn-backend-requalification
verdict: FAIL
gate: FAIL
default_on: false
win_bar_met: false
strategic_merge: false
regressions: every explicit GDN backend arm either changed a frozen output or required a BF16 SSM state setting whose matched Triton control changed the frozen B8 output
metric_name: qualified_gdn_backend_arms
metric_before: 1
metric_after: 0
metric_direction: higher
metric_level: L0
cell: qwen35-122b-sglang-tp2
gate_module: omoe.gate_qwen35_sglang_tp2
precision: fp8
fp8_baseline_attr: sglang_checkpoint_native_block_fp8
recipe_outcomes: gdn-prefill-flashinfer-conventions=FAILED_TO_HOLD
direction_id: qwen35-tp2-p7-gdn-backend-requalification
direction_outcome: TESTED_FAIL
direction_reason_code: CORRECTNESS_FAIL
direction_reason: The current default passed all seven frozen service cells, but explicit FlashInfer and CuteDSL GDN prefill/decode selections changed frozen outputs; FlashInfer decode additionally requires BF16 SSM state on SM100, and an explicit BF16-SSM Triton control also changed B8.
direction_evidence: RESULT.md,runs/qwen35-tp2-p7-gdn-backend-requalification/evidence/gdn-backend-summary.json,runs/qwen35-tp2-p7-gdn-backend-requalification/evidence/EXTERNAL-ARTIFACTS.json
direction_reopen_trigger: Reopen only after upstream establishes frozen-output-equivalent SM100 GDN kernels and a BF16 SSM state path that passes explicit Triton controls across B1/B8/B32/B108 before candidate timing.
summary: The deferred GDN portfolio is now closed on current Qwen3.5-122B TP2/B200: the unchanged default is exact, while every explicit prefill/decode arm fails correctness or a correctness-critical launch precondition, so no candidate runtime source or launch option is admitted.
---

# Qwen3.5 TP2 P7 GDN backend requalification — FAIL

## Decision

Keep the current SGLang GDN defaults. Do not promote explicit FlashInfer or
CuteDSL prefill/decode options for the Qwen3.5-122B TP2 B200 service cell. No
candidate timing is admissible because every arm failed before the correctness
gate completed.

The unchanged baseline passed three exact rounds across decode B1/B8/B32/B108
and prefill 1K/8K/32K. Its medians were `203.322`, `1032.437`, `2021.760`, and
`2705.459` generated tok/s for decode, plus `20656.060`, `47018.177`, and
`29006.326` input tok/s for prefill. This establishes a healthy same-artifact
control rather than carrying forward the earlier deferred classification.

## Prefill rejection

Both explicit prefill choices changed the frozen B108 output during warmup:

- FlashInfer produced
  `7c3e80a7ee846b77dbe2cfcae1abdd449d69c53b29a442633e176e60835544f2`;
- CuteDSL produced
  `7ad8276109e2fd3fb245ebde0fb0be8fbf730c05014d5b69d55d8f6af40c11c2`;
- the expected hash was
  `0c8c42d59d6d992b05cc74d3a8d0d91c2d837108560c18d97738cbde4bdc8b24`.

The high instantaneous prefill rates visible during the failed warmups are not
performance results and are not used in the decision.

## Decode rejection

Default-state CuteDSL changed B1 from the expected
`14192583edcd207554b6d1938950d29893a2507878fcb284ebd301e8fe516d34` to
`e6962376314eb27fea4cf7355116f886e0980d5d35695fba4c858a5a798d3d8b`.
With BF16 SSM state it again failed B1, this time with
`07dd8e44ff885072e9200977730875a11a4ae67044f5a25a99bd8365347af77e`.

On SM100, FlashInfer decode refuses to start unless SSM state uses BF16. The
BF16 auto route resolved to FlashInfer, and both automatic and explicit
FlashInfer runs passed B1 but changed B8 to the same
`c3082c1400b6cd03fe484286e63139e22242c02f725a4fac1ed68c29c5b3d01d`.
Most importantly, an explicit BF16-SSM Triton control also passed B1 but
changed B8, to
`dd22451ef6dddfb56f60dc2bb4c3b9caea5430566d75a3010ebab8527aa0e637`.
The expected B8 hash was
`618220301190a82b53dcda9cfa1794214f4098090d8b9125e4061cfaa6600d83`.

Therefore the FlashInfer requirement itself is not compatible with the frozen
service semantics, and no throughput comparison can be admitted. The distinct
Triton and FlashInfer hashes also prevent attributing the result to a single
shared random deviation.

## Infrastructure disposition

Every arm rechecked the three pinned runtime binaries before launch and used
physical GPUs 1/2, source `2a51dee179cb3ebde8cf54185017eba65217203a`, the
accepted checkpoint manifest, and frozen matrix v3. The exact experimental
harnesses, wrappers, runners, passing baseline, and failure logs are sealed in
external storage with size and SHA-256 metadata. Git receives only this compact
negative result, its summary, and reusable recipe guidance. Production source,
defaults, gates, and the frozen oracle remain unchanged.

TASK-DONE qwen35-tp2-p7-gdn-backend-requalification
