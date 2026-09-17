---
slug: qwen35-tp2-p8-phase-specific-attention
verdict: FAIL
gate: FAIL
default_on: false
win_bar_met: false
strategic_merge: false
regressions: decode-only FlashInfer and TRT-LLM MHA changed frozen B8 outputs; decode/prefill FA4 could not start on SM100 head_dim=256; prefill-only FlashInfer changed frozen B108
metric_name: qualified_new_phase_specific_attention_arms
metric_before: 1
metric_after: 0
metric_direction: higher
metric_level: L0
cell: qwen35-122b-sglang-tp2
gate_module: omoe.gate_qwen35_sglang_tp2
precision: fp8
fp8_baseline_attr: sglang_checkpoint_native_block_fp8
recipe_outcomes: attention-decode-kernel-swap=FAILED_TO_HOLD
direction_id: qwen35-tp2-p8-phase-specific-attention
direction_outcome: TESTED_FAIL
direction_reason_code: CORRECTNESS_FAIL
direction_reason: The unchanged Triton baseline passed all seven frozen cells, but both executable decode-only alternatives changed B8, prefill-only FlashInfer changed B108, and FA4 was unsupported for the model's SM100 head_dim=256 startup path.
direction_evidence: RESULT.md,runs/qwen35-tp2-p8-phase-specific-attention/evidence/phase-attention-summary.json,runs/qwen35-tp2-p8-phase-specific-attention/evidence/EXTERNAL-ARTIFACTS.json
direction_reopen_trigger: Reopen only after upstream provides frozen-output-equivalent decode kernels or FA4 supports SM100 head_dim=256 with seqused_q/seqused_k; first repeat B8 and B108 exact guards before timing.
summary: Phase-specific selectors do not rescue the remaining alternative attention backends on this provider. Keep Triton decode and retain the separately qualified TRT-LLM long-prefill process opt-in; admit no P8 source or launch option.
---

# Qwen3.5 TP2 P8 phase-specific attention — FAIL

## Decision

Keep Triton for decode. Do not promote FlashInfer, TRT-LLM MHA, or FA4 as a
decode selector for the Qwen3.5-122B TP2 B200 service cell. Do not replace the
already qualified long-prefill TRT-LLM process option with FlashInfer or FA4.
No candidate performance sample is admissible because every new arm failed
before its correctness gate completed.

The unchanged baseline passed three exact rounds across decode B1/B8/B32/B108
and prefill 1K/8K/32K. Its medians were `201.857`, `1034.191`, `2021.796`, and
`2707.832` generated tok/s for decode, plus `19412.043`, `46662.759`, and
`28908.380` input tok/s for prefill.

## Decode rejection

Phase separation proved that the earlier global-backend failures were not
merely caused by changing prefill. Both executable decode-only alternatives
changed the frozen B8 output during warmup:

- FlashInfer produced
  `777b6d70758bef8c8db6328ce37b587c377343ab3cf57115814d8fd9e3901df5`;
- TRT-LLM MHA produced
  `b8a83e98b6e9f3f47ac5f001d2900d7aa86903667a5f61f71473574d54697146`;
- the expected hash was
  `618220301190a82b53dcda9cfa1794214f4098090d8b9125e4061cfaa6600d83`.

Decode-only FA4 could not start. Its SM100 implementation asserted that
`head_dim=256` does not support the model's `seqused_q/seqused_k` path. This is
a concrete compatibility boundary, not a timing result.

## Prefill rejection

Prefill-only FlashInfer left decode on Triton but changed frozen B108 from
`0c8c42d59d6d992b05cc74d3a8d0d91c2d837108560c18d97738cbde4bdc8b24`
to `4b5eb4b19c5891ce57ad4992bf9a4d4a55220d23b72b45b81787841f74223a30`
during warmup. Prefill-only FA4 hit the same SM100 `head_dim=256`
`seqused_q/seqused_k` startup assertion as decode-only FA4.

These failures leave the earlier phase-specific TRT-LLM long-prefill result as
the only qualified explicit full-attention backend option. It remains scoped
to isolated 8K/32K prefill services and is not a decode or universal default.

## Infrastructure disposition

Every arm rechecked the three pinned runtime binaries before launch and used
physical GPUs 1/2, source `2a51dee179cb3ebde8cf54185017eba65217203a`, the
accepted checkpoint manifest, and frozen matrix v3. Exact harnesses, wrappers,
runners, the passing baseline, and all failure logs are sealed in external
storage with size and SHA-256 metadata. Git receives compact negative evidence
and reusable recipe boundaries only; production source and defaults are
unchanged.

TASK-DONE qwen35-tp2-p8-phase-specific-attention
