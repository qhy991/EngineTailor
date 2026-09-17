---
slug: qwen35-tp2-p5-hybrid-attention-gdn
verdict: WIN
gate: PASS
default_on: false
win_bar_met: true
strategic_merge: false
regressions: the prefill-only TRT-LLM MHA selector is 44.11% slower at 1K and must remain length-scoped; ReplaySSM still fails its mandatory service control
metric_name: prefill_b1_i32767_input_tokens_per_second
metric_before: 28990.103199355643
metric_after: 56549.81916116607
metric_direction: higher
metric_level: L2
cell: qwen35-122b-sglang-tp2
gate_module: omoe.gate_qwen35_sglang_tp2
precision: fp8
fp8_baseline_attr: sglang_checkpoint_native_block_fp8
recipe_outcomes: hybrid-prefill-attention-trtllm-sm100=HELD;gdn-prefill-flashinfer-conventions=NOT_APPLICABLE
direction_id: qwen35-tp2-p5-hybrid-attention-gdn
direction_outcome: TESTED_WIN
direction_reason_code: MEASURED_SCOPED_WIN
direction_reason: The phase-specific TRT-LLM MHA selector preserves the frozen output and improves B1 prefill by 19.40% at 8K and 95.07% at 32K, but regresses 44.11% at 1K; admit it only as a long-prefill opt-in while decode and short prefill stay Triton.
direction_evidence: RESULT.md,runs/qwen35-tp2-p5-hybrid-attention-gdn/evidence/attention-prefill-summary.json,runs/qwen35-tp2-p5-hybrid-attention-gdn/evidence/microbench-summary.json,runs/qwen35-tp2-p5-hybrid-attention-gdn/evidence/runtime-artifact-drift.json,runs/qwen35-tp2-p5-hybrid-attention-gdn/evidence/EXTERNAL-ARTIFACTS.json
direction_reopen_trigger: Qualify a request router or separate long-prefill deployment under a full exact-output mixed-traffic matrix before considering default-on; restore the old runtime artifacts before revisiting ReplaySSM or the deferred GDN portfolio.
summary: P5 delivers an exact-output, source-neutral long-prefill launch optimization: --prefill-attention-backend trtllm_mha yields +19.40% at 8K and +95.07% at 32K, while its -44.11% result at 1K makes length scoping mandatory.
---

# Qwen3.5 TP2 P5 hybrid attention and GDN — scoped WIN

## Decision

Keep the production SGLang attention and GDN defaults, but admit
`--prefill-attention-backend trtllm_mha` as an opt-in for qualified long
prefill. It is exact and materially faster at 8K and 32K, while short prefill
and decode remain on Triton. P5 stays source-neutral.

ReplaySSM has a useful kernel-level signal, but its service preconditions are
not semantics-preserving on the frozen TP2 authority. The broad GDN backend
portfolio also remains deferred after the shared runtime cache was rebuilt.

## ReplaySSM

The isolated packed-state benchmark favored ReplaySSM at larger batches. At
B108, replay lengths 4, 8, and 16 measured `0.0621`, `0.0616`, and `0.0620 ms`
against `0.0826 ms` for the packed baseline, or `1.33–1.34x`. B32 and B64
showed `1.23–1.24x`; B1 regressed for every replay length.

An untouched service baseline on the still-frozen runtime passed seven rounds
with medians of `202.405 tok/s` at B1 and `2706.196 tok/s` at B108. ReplaySSM
requires `mamba_radix_cache_strategy=no_buffer` and overlap scheduling disabled.
That matched control changed the frozen B108 output during warmup before any
candidate timing. Since the control itself is wrong, the ReplaySSM service arm
is closed without a performance claim.

The stale ReplaySSM CLI validation attribute was independently repaired in
SGLang commits `31f755dc2` and `2febdf75d`; the full server-argument test file
passed `102` tests. That infrastructure fix does not override the service
correctness failure.

## Long-prefill attention win

The first forced global `trtllm_mha` screen was stopped before the lengthy
startup path completed. A later isolated retry reached a healthy service and
measured `56188.873` input tok/s at 32K. The same-environment Triton baseline
then measured `28990.103`, and a phase-specific candidate retry measured
`56549.819`. Both candidates produced the exact frozen output; their medians
differed by only `0.642%`. The phase-specific result is a `95.066%` gain over
baseline and supersedes the earlier startup classification.

The prompt-length sweep establishes the routing boundary:

- 1K: `20228.297 -> 11306.414` input tok/s, `-44.106%` — reject;
- 8K: `46928.779 -> 56032.983`, `+19.400%` — admit opt-in;
- 32K: `28990.103 -> 56549.819`, `+95.066%` — admit opt-in.

Every baseline/candidate pair matched its frozen output hash. The server
reported `decode_backend=triton, prefill_backend=trtllm_mha`, so the accepted
option does not widen into decode. It is deliberately not default-on because
the 1K regression proves the selector needs workload-length scoping. Forced
`fa4` remains a startup STOP.

## Deferred GDN portfolio

The later portfolio intended to test explicit FlashInfer attention plus
FlashInfer/CuteDSL GDN prefill and decode. Its default B108 decode baseline
changed the frozen output. The two loaded FlashInfer DSOs no longer matched
the content captured by the last exact B108 baselines:

- fused MoE: `55e9b433...` became `d95797cb...`;
- MNNVL communication: `7f56dd74...` became `1510d271...`.

The old binaries were not present elsewhere on the host or experiment volume.
The long-prefill A/B established a new scoped reference under the observed
hashes and exact prefill outputs; it does not repair the B108 decode authority.
The five unrun GDN/backend arms are therefore deferred, not classified as
performance failures.

## Infrastructure closure

OMoE commit `14804ce59` adds an opt-in, fail-closed runtime artifact manifest
to the TP2 gate. It validates that each frozen DSO is mapped by the admitted
provider process and matches its canonical path, size, and SHA before requests
begin. The complete TP2 gate unit file passed `23/23`; the protected
infrastructure change was landed on main so future task branches inherit it as
their trusted base. The reusable
`hybrid-prefill-attention-trtllm-sm100` recipe records the length bucket,
phase-specific selector, exactness, and artifact-identity requirements. Raw
logs remain in external storage; Git contains only compact values and hashes.

TASK-DONE qwen35-tp2-p5-hybrid-attention-gdn
