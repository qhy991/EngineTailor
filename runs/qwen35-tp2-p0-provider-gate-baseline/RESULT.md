---
slug: qwen35-tp2-p0-provider-gate-baseline
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: decode_bucket_geomean_tokens_per_second
metric_before: 1033.0833197910401
metric_after: 1033.0833197910401
metric_direction: higher
metric_level: L2
cell: qwen35-122b-sglang-tp2
gate_module: omoe.gate_qwen35_sglang_tp2
precision: fp8
fp8_baseline_attr: sglang_checkpoint_native_block_fp8
recipe_outcomes: ceiling-estimates-expire-when-the-tip-moves=HELD;feedback-rollout-gate-length-must-match-production=NOT_APPLICABLE;fp8-b1-stage1-razor-rejects-faithful-fusion=HELD;decode-beat-sglang-same-day-board=HELD;cross-backend-norm-rope-cast-parity=HELD;closure-inventory-reachability-probe=HELD;growing-window-ramp-cost-is-first-touch=NOT_APPLICABLE;autoregressive-rollout-compounds-fusion-drift=NOT_APPLICABLE
direction_id: qwen35-tp2-p0-provider-gate-baseline
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: The exact stock SGLang TP2 FP8 target is qualified and bucket-specific exposure is measured, but this source-neutral Phase-0 task tested no optimization candidate and authorizes no source or default change.
direction_evidence: RESULT.md,runs/qwen35-tp2-p0-provider-gate-baseline/nonoverlap-source-reachability-ledger.json
summary: Frozen stock-provider baseline, seven paired profiles, and seven production-route histograms pass; no candidate was tested and no performance merge is eligible.
---

# Result

This is a green read-only qualification with a `STOP` performance verdict.
The registered SGLang provider, checkpoint-native block FP8 path, frozen
workload, guardrails, and evidence closure all pass. No optimization candidate
was implemented or benchmarked, so before and after metrics are intentionally
identical, the default remains unchanged, and nothing is eligible to merge.

## Qualification evidence

- `GATE PASS`: graph and eager each agree with the independent native oracle
  at 254/256 = 99.21875%; graph/eager is 256/256; cold-cache sequential is
  256/256; Paris, reset/prefix, DeepGEMM parity, and B108 capacity all pass.
- `CONTROL PASS`: the mechanically corrupted independent teacher oracle is
  convicted by the registered negative lane.
- Frozen matrix v2 SHA-256 is
  `96fcbbc43c6404ab90e6042673b3224df6c48a9aac9a68aa55fc4f18d4f592b7`.
  All 21 interleaved samples are retained without outlier deletion. Decode
  B1/B8/B32/B108 p50 is
  201.316/1027.860/2030.209/2711.365 generated token/s; decode geomean is
  1033.0833197910401. Prefill 1K/8K/32767 p50 is
  20570.428/46877.360/29239.077 input token/s; prefill geomean is 30436.173.
- Formal graph-on arm SHA-256
  `ca8026bde7ff5486b5a82994b7efd971e0ca8dfa05bc9c93b344470ad353d04d`
  contains 7/7 frozen input/output matches and 14/14 complete rank-local
  traces. Formal v1 is a sealed pre-sample foreign-process collision; formal
  v2 is the only contract-permitted retry.
- Production route-replay probe SHA-256
  `756a25e3360f6e08ef3de586140712f751914e9a8db0cf3d5b2d99c3bcd50946`
  captures exact logical expert IDs from the same fused
  `flashinfer_trtllm` calls. Seven `48 x 256` histograms close exactly and
  include uniform and bounded adversarial-top-8 controls.
- A later same-mechanism B108 graph-on supplement SHA-256
  `b677ba54d43f9b565acab74707eef72fcb71cbe8619f5ba08f2c3dc44a932bbb`
  exactly matches the formal/frozen graph-on output, closes 939,168
  assignments per layer, and releases GPU0/2 to zero. It is retained in the
  supplemental source evidence tree and hash-bound from this archive.
- Strict join v1 SHA-256
  `02c77508842d5f599a769e25847e343a3ae8fee869c98177217e944c1778048b`
  remains a sealed failure because eager B108 used batch geometry 108 while
  frozen production used the capacity-clamped CUDA Graph batch 109. The
  controlled bucket diagnostic SHA-256
  `f31acb66390e966e3f8a07fcce9c55b7ba37690949cf83244d0f9fdd15e464e1`
  proves eager and exact-108 graph output/route identity.
- The SGLang-native CUDA Graph mapping probe SHA-256
  `030e1e93916e2a37810a6b963c69d2abb876e2338c233a6a856ed841b1f89972`
  captures batch 109 and binds both TP graph traces to the same-server
  formal/frozen output and production route. Strict join v2 SHA-256
  `79721d0bca4ef70df75d64ee52b549e3384f64153ae41e8c9afc2bae0c0dd359`
  passes 7/7 with `policy_relaxed=false`.
- `python -m omoe.smoke` passes before final handoff. `HEAD` and `.task-base`
  are both `733137ccb1df871c119a90f79399028c3268efe1`, with no tracked diff.

## Non-overlapping source-reachability ledger

The complete kernel, overlap, and fuse tables are under
`runs/qwen35-tp2-p0-provider-gate-baseline/profiler-analysis/`. They use
six output-identical graph-off profiles plus B108's graph-native capture for
Python/source attribution, and graph-on profiles for formal timing. The JSON
ledger SHA-256 is
`6b447b6d192fa9c3657302cbc413651503b910e6c043cf57e518abab13869947`.

Each first-to-last GPU event interval has exactly one owner. Cross-stream
overlap is recorded but never added a second time; empty intervals are
host/graph gaps. Percentages below therefore close to 100% per bucket:

| Case | TP comm | routed MoE | DeepGEMM | full attention | GDN | quant/copy/pointwise | other GPU | host/graph gap |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| decode B1 | 11.09% | 14.05% | 16.53% | 3.31% | 5.48% | 15.97% | 1.80% | 31.78% |
| decode B8 | 8.07% | 29.26% | 17.73% | 3.96% | 9.10% | 17.19% | 1.91% | 12.79% |
| decode B32 | 7.16% | 39.65% | 12.99% | 3.86% | 14.31% | 14.85% | 1.70% | 5.46% |
| decode B108 | 29.48% | 30.86% | 7.12% | 3.18% | 13.31% | 11.36% | 1.15% | 3.54% |
| prefill 1K | 45.74% | 17.67% | 3.65% | 1.18% | 4.12% | 5.65% | 0.55% | 21.44% |
| prefill 8K | 6.51% | 29.64% | 6.51% | 20.19% | 13.91% | 11.65% | 0.72% | 10.86% |
| prefill 32767 | 12.17% | 14.91% | 3.29% | 46.87% | 7.16% | 5.72% | 0.80% | 9.06% |

These are exposure ceilings, not proven headroom or speedup estimates. Exact
symbols, launches, raw overlap-inclusive duration, non-overlap microseconds,
source hashes, loaded DSO paths/hashes, and partition closure are retained in
the JSON. Representative observations are:

- B108 NCCL ring BF16 all-reduce is 968.95 ms raw and 29.8% of formal GPU
  busy union with 99.9% exclusive signal.
- B32's leading FlashInfer routed FP8 BMM is 129.12 ms raw; the separate
  routing kernel is fully hidden and is not double-counted as savings.
- B1's leading DeepGEMM kernel is 106.35 ms raw and reaches the exact pinned
  `deep_gemm/_C.so`.
- full-attention `_fwd_kernel` is 34.86 ms at prefill 8K and 625.01 ms at
  prefill 32767, with 100% exclusive signal in both paired reports.
- GDN symbols include packed recurrent decode, FLA chunk, and causal
  convolution kernels and reach `Qwen3_5GatedDeltaNet` source.

The next clean P1 census may investigate B108 NCCL, B32/B108 routed MoE, and
8K/32767 attention as separate fixed-shape directions. NCU efficiency and a
same-session end-to-end recovery are required before exposure is called
headroom.

## Expert-token evidence

Assignments per layer are 8,696/69,568/278,272/939,168 for decode
B1/B8/B32/B108 and 8,192/65,536/262,136 for prefill 1K/8K/32767. Active
experts range from 128--247, 194--256, 214--256, 232--256, 97--244, 135--256,
and 161--256 across the respective layers.

B108 is a deliberate execution-form sentinel. Its eager batch-108 output is
`cd0f5314...`; frozen production capacity-clamps to CUDA Graph batch 109 and
produces `0c8c42d5...`. The eager record is retained as the strict-v1 negative,
not accepted as mapping authority. B108 source attribution instead uses the
graph-native batch-109 traces whose same-server request and production route
both equal the formal/frozen `0c8c42d5...` output. Thus the original strict
four-way equality remains in force; no oracle or policy was weakened. The
supplemental comparisons show identical prefill routing across forms, while
their different generated continuations change 10,602 decode layer/expert
cells with aggregate L1 count difference 192,064.

## Recipe decisions

- `ceiling-estimates-expire-when-the-tip-moves=HELD`: all estimates bind the
  pinned source head and must be regenerated after a tip move.
- `feedback-rollout-gate-length-must-match-production=NOT_APPLICABLE`: no
  feedback or shape-changing rollout candidate was tested.
- `fp8-b1-stage1-razor-rejects-faithful-fusion=HELD`: the exact FP8 fidelity
  gate remains authoritative; this task introduced no fusion candidate.
- `decode-beat-sglang-same-day-board=HELD`: same-day pinned SGLang is the
  measured deployment anchor.
- `cross-backend-norm-rope-cast-parity=HELD`: graph/eager and trusted
  same-quant parity remain mandatory.
- `closure-inventory-reachability-probe=HELD`: the ledger closes exact source,
  kernel, loaded binary, and hash reachability.
- `growing-window-ramp-cost-is-first-touch=NOT_APPLICABLE`: all buckets are
  fixed shapes with cache flush; no growing-window ramp is measured.
- `autoregressive-rollout-compounds-fusion-drift=NOT_APPLICABLE`: no numeric
  fusion candidate was introduced; future candidates must reapply this gate.

No source variant exists and no `VERDICT` implementation docstring is needed.
Reopen this baseline only when provider/checkpoint/hardware/workload identity
moves or a bounded P1 candidate has independent efficiency evidence.

TASK-DONE qwen35-tp2-p0-provider-gate-baseline
