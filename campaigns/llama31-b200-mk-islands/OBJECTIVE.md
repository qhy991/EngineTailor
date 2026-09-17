# Objective — llama31-b200-mk-islands

Decompose the monolithic Llama-3.1-8B B=1 decode megakernel into **megakernel islands +
CUDA-graph glue**, by boundary economics rather than op-count aesthetics.

## Substrate and numbers

- Substrate: `task/llama31-b200-tk-dataflow-sub3ms` @ `070022f972f5` (megakernel ~4.649 ms/token).
- Reference to beat FIRST: the all-native strict CUDA-graph baseline **3.4928 ms**.
- BF16 physical floor ~2.3 ms (15.0 GB weight bytes/token ÷ ~6.9 TB/s achievable).
- Phase-45 B1 timestamps (read-only evidence in the substrate worktree,
  `docs/evidence/llama_megakernel/phase45_b200_20260806_padded_n16_b1/RESULT.md`):
  Gate/Up 1424 µs @ 5.3 TB/s; Down 991 µs @ 3.8 TB/s; QKV 0.446 ms.

## KEEP and deepen (the parts that pay)

- Fused MLP-segment dataflow: shared-page weight pipelining, TMEM gated-dual accumulator planes.
- (layer, op)-granular dependency counters instead of whole-kernel waits.
- B=1 matvec specialization and GQA packing.
- The landed FP8 Gate/Up weight-stream direction (probe 1.538x measured) composes multiplicatively
  with any structural change; coordinate with the tk-dataflow line, do not fork its work.

## CARVE OUT where a ~1.3 µs graph boundary buys percent-level specialization

1. **lm_head + argmax**: vocab-scale reduction misfits the 148-SM static partition
   (Hazy precedent: left outside their megakernel).
2. **Down matvec** as a specialized persistent 148-CTA kernel with its own resource shape:
   3.8 → ≥6 TB/s target, Amdahl projection ~+7.8% e2e.
3. **Attention**: per-context decision (partial+reduction split at long context;
   remember the 2%-share short-context prior — do not optimize what the wall clock ignores).

## Rules

- Every carve-out task must present a measured boundary account:
  (drain + launch cost of the new boundary) vs (measured specialization gain), both in graph authority.
- Every claim in graph authority mode; eager-only wins are launch illusions.
- Success ladder: integration tip < 3.4928 ms first; then march toward sub-3 ms.
