---
slug: qwen35-tp2-p12-cache-kvsplit
verdict: FAIL
gate: FAIL
default_on: false
win_bar_met: false
strategic_merge: false
regressions: disabling radix cache and setting Triton KV splits to 4 or 16 each changed the frozen B8 output during warmup
metric_name: qualified_cache_and_kv_split_arms
metric_before: 3
metric_after: 0
metric_direction: higher
metric_level: L0
cell: qwen35-122b-sglang-tp2
gate_module: omoe.gate_qwen35_sglang_tp2
precision: fp8
fp8_baseline_attr: sglang_checkpoint_native_block_fp8
recipe_outcomes: scheduler-poll-skipping-and-page-major-kv=HELD,attention-decode-kernel-swap=HELD
direction_id: qwen35-tp2-p12-cache-kvsplit
direction_outcome: TESTED_FAIL
direction_reason_code: CORRECTNESS_FAIL
direction_reason: The unchanged service passed all seven frozen cells, but every cache or reduction-shape candidate changed the B8 output before timing could begin.
direction_evidence: RESULT.md,runs/qwen35-tp2-p12-cache-kvsplit/evidence/cache-kvsplit-summary.json,runs/qwen35-tp2-p12-cache-kvsplit/evidence/EXTERNAL-ARTIFACTS.json
direction_reopen_trigger: Reopen only after an upstream implementation restores the frozen B8 output for the exact cache or reduction shape, then repeat the full service matrix before timing.
summary: Radix-cache disablement and Triton KV split counts 4 and 16 are all correctness rejects on the pinned Qwen3.5 TP2 service; defaults remain unchanged and no candidate timing is admitted.
---

# Qwen3.5 TP2 P12 cache and KV-split controls — FAIL

## Decision

Keep radix caching enabled and retain the default Triton decode split count of
8. No launch option or runtime source change is admitted.

The unchanged service passed three exact rounds across decode B1/B8/B32/B108
and prefill B1 at 1K/8K/32K. Each candidate then failed at the same earliest
high-batch discriminator, `decode-b8-i1024-o64`, during warmup:

| Candidate | Actual output SHA-256 | Expected output SHA-256 |
|---|---|---|
| disable radix cache | `f7cc6fbd...48b0a` | `61822030...00d83` |
| Triton KV splits 4 | `29bcf239...4f010` | `61822030...00d83` |
| Triton KV splits 16 | `43c42f2e...873c` | `61822030...00d83` |

The three wrong hashes are distinct. This rules out one shared transient and
shows that cache policy and decode reduction shape both participate in the
service's numerical contract.

## Baseline authority

The exact baseline medians were 203.156, 1032.642, 2021.504, and 2702.583
generated tok/s for B1/B8/B32/B108. Prefill medians were 18865.711,
46785.819, and 28953.979 input tok/s at 1K/8K/32K. All 21 measured outputs
matched the frozen oracle.

Explicit cache flushes were already issued by the harness before every
request. Therefore the radix-cache failure cannot be dismissed as accidental
prefix reuse; disabling the cache changes the executed state/layout path even
for uncached requests.

## Infrastructure disposition

All arms used physical GPUs 1/2, source
`2a51dee179cb3ebde8cf54185017eba65217203a`, the accepted checkpoint
manifest, and the same pinned provider binaries. The baseline record, failure
logs, and exact runner snapshots are sealed externally with size and SHA-256
metadata. Failed candidates were stopped before performance interpretation.

TASK-DONE qwen35-tp2-p12-cache-kvsplit
