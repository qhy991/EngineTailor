---
id:          gemm-swiglu-epilogue-fusion
op:          gemm.projection
technique:   op-fusion
bottleneck:  memory-bandwidth
hardware:    sm_100 (B200)
regime:      prefill, batched (B>1), long-prompt (T>=512); GEMM-M >= ~2048
verdict:     WIN
effect:      bf16 batched-prefill B16x512 wall 53.33 -> 48.23 ms (-9.6%) opt-in, then DEFAULT-ON at 1.20x the two-kernel path (same-session 2026-07-20: off 54.05 -> on 50.27 ms, B16x128 14.20 -> 13.32); standalone silu_and_mul ~3.9 ms/36-layers removed
evidence:    GATE PASS 127/128 = 99.2% all 8 stages on the DEFAULT (no env) and on the ENGINETAILOR_BP_SRC_SWIGLU=0 kill switch; CONTROL PASS convicts at 14.8%. Numbers in runs/qwen3-4b-b200-deepgemm-body-default-on/RESULT.md + EXPERIENCE 2026-07-20.
source:      task/qwen3-4b-b200-deepgemm-fi-swiglu-epilogue, task/qwen3-4b-b200-deepgemm-body-default-on
date:        2026-07-20
model-scope: dense-transformer
preconditions: DeepGEMM installed & JIT-compiles from editable headers (NVCC/NVRTC); GEMM shape large enough that heuristics pick a fusible BLOCK_N (>=256 here, M>=~2048); output activation is a gated pointwise (SwiGLU/GeGLU); bf16 GEMM (fp8 board already fuses silu+quant elsewhere)
failure-modes: DeepGEMM tile heuristic picks unfusible BLOCK_N at small M (=224 @M=1024) -> JIT static-assert fails BY DESIGN; DeepGEMM dense bf16 caps ~0.96x cuBLAS so the win = silu-removed minus GEMM-deficit; a process-wide bf16_gemm_nt call at the SAME sentinel N would silently get SwiGLU (sentinel is shape-keyed)
code: enginetailor/models/clef_flash/a04.py:_c14_create_mlp,_A13_GATE_SOURCE,_A13_STEEL_HEADER; enginetailor/models/clef_flash/m4a012.py:_c14_create_mlp,_A13_GATE_SOURCE,_A13_STEEL_HEADER; experiments/qwen3_tts_m4_e2e/kernel_944fd18d.py:_fused_projection_swiglu,run; enginetailor/models/qwen3_tts/mlx/kernels.py:install_944
---

## Mechanism

A gated activation after a projection GEMM (`silu(gate)*up` on the concatenated
`[gate|up]` output) is a **separate memory-bound kernel**: it reads the full
`[M, 2I]` GEMM output back from HBM and writes `[M, I]`. On B200 at Qwen3-4B's
`M=8192, 2I=19456` that standalone `silu_and_mul` is ~0.11-0.14 ms/layer =
~3.9 ms across 36 layers — pure round-trip traffic, because the GEMM already
had those accumulators in registers/TMEM and threw them away.

Fusing SwiGLU into the GEMM **epilogue** — computing `silu(gate)*up` from the
accumulators and storing only `[M, I]` — deletes that kernel outright and
halves the store traffic. The epilogue math is ~free -- but only once the activation is
lowered to single hardware instructions. With a naive IEEE divide the epilogue
still cost +0.009 ms/layer over the identity store; rewriting `silu` via the
`tanh.approx.f32` identity made it *negative* (-0.0008 ms/layer), which is what
promoted this fusion from opt-in to default-on. See
[epilogue-transcendental-lowering](epilogue-transcendental-lowering.md).

## Why it's CONDITIONAL, not a slam-dunk WIN

Two independent gates:

1. **The library must expose (or let you add) a VALUE epilogue on a DENSE GEMM.**
   Surveyed on this box: FlashInfer's SwiGLU-fused GEMMs are all
   `tcgen05.mma.kind.block_scale` (NVFP4/MXFP8) and its dense `epilogue_op` hook
   is elementwise *post-cast* — it sees one accumulator fragment after cast, so
   it **cannot** express a gated (two-operand) activation. DeepGEMM's dense
   bf16 kernel had only index-remap epilogues (`EpilogueIdentity`/`HeadSplits`).
   The lever that worked: DeepGEMM JIT-compiles kernels from **editable headers**
   (cache key folds each header's hash → edits are live, no `_C.so` rebuild),
   and `SHAPE_N` is a template constant under `compiled_dims='n'`, so a new
   value-epilogue can be selected at COMPILE time with
   `else if constexpr (SHAPE_N == <sentinel> && bf16 && !accum)` — zero runtime
   cost, stock path untouched for every other shape.

2. **The GEMM library must be competitive with the vendor BLAS.** DeepGEMM dense
   bf16 tops out at **0.96x cuBLAS** at this shape (measured across all
   `compiled_dims`). So the wall win is `silu_removed - GEMM_deficit`
   (~3.9 - 0.7 ms here). If the fusible GEMM were >5% slower than the standalone
   GEMM, the fusion would lose despite deleting a kernel.

## Recipe

1. Confirm the library JITs from editable headers and the target dtype's dense
   kernel reaches the epilogue via a template-visible `SHAPE_N`/`BLOCK_N`.
2. Write a store-epilogue twin that loads the second gated operand from the
   SAME accumulator tile (here `up` at `+BLOCK_N/2` TMEM columns), applies the
   activation, and stores half the N width — **preserve the upstream
   bank-group/TMA store geometry**, halve the store trip count, and move any
   tmem-empty-barrier arrival to the new last store (else it deadlocks).
3. **Match the two-kernel rounding on purpose** (round operands to the storage
   dtype first, then activation in fp32) so the fused op is bit-identical to the
   kernel it replaces — keeps gate risk ~0.
4. Interleave `[gate|up]` weights offline (granularity `BLOCK_N/2`) so each pair
   lands in one accumulator tile; do it once in `__init__`.
5. Output a **compact** `[M, I]` buffer via an over-declared `as_strided`
   view (`(M, 2I), (I, 1)`) so the host TMA descriptor writes into the compact
   tensor (dense consumer, no full-width scratch).
6. **Probe each new GEMM-M once** before trusting it (heuristics are
   M-dependent; small M picks an unfusible tile and fails the JIT by design) and
   fall back to the unfused path; skip the probe below a min-M.
7. Keep opt-in until default + candidate gates both PASS.

## Transfer

- HELD: Qwen3-4B/B200 bf16 batched prefill (this task) — WIN at M>=2048.
- HELD: Qwen3-4B/B200 bf16 B=1 `forward_prefill` long PP (task
  qwen3-4b-b200-b1-pp-deepgemm-swiglu-port, 2026-07-20) — pure wiring port of
  the batched fusion (same interleaved weights, grow-only scratch, per-M
  `shape_ok` probe, vendored kernel unchanged). B=1 GEMM M == prompt T, so
  PP@8192 hits the same M=8192 tuned shape: PP@8192 68.2 → 65.3 ms (−4.3%,
  same-session), PP@4096 improved ~−1.6%, TG within +0.25%. GATE PASS 99.2%
  bf16 default + fp8; long-T (T≥2048) teacher-forced top-1 vs oracle 100% @4k/8k
  (the standard gate prefills <2048, so this needs a separate long-prompt
  `graph_teacher_forced` check).
- HELD-AS-SHAPE-GUARD: Llama-3.1-8B/B200 HTTP G=1 admission (task
  llama31-b200-serve-g1-prefill-fast, 2026-07-23) uses T=2..63, so the long-M
  fusion is inapplicable. Checking T<2048 only *after* lazy state construction
  nevertheless interleaved all 32 `[28672,4096]` weights on the first T=34
  call: +7,526,690,816 allocated bytes for an exact fallback. Moving the
  applicability return ahead of state construction kept the fallback bit-exact
  (maxabs 0), left the state absent, and limited the first full-prefill
  allocation delta to 8,537,600 bytes. General rule: reject an inapplicable
  shape before building packed/JIT backend state; do not count the long-T WIN
  as short-serving headroom.
- N/A: fp8 board — already fuses silu+per-token-quant in a separate kernel
  (`fp8-epilogue-numerics`), so no standalone silu to remove; FlashInfer's fp8
  swiglu-epilogue is MXFP8-only.
- Untested: GeGLU / other gated activations (same mechanism, swap the epilogue
  math); other libraries whose dense GEMM isn't header-JIT'd (would need a
  rebuild — see the `epilogue_type` plumbing route).

**catalog: asr-prefill-silu.** Apple M2 qwen3_asr prefill, candidate-only (metal-library/history/asr-msl-portfolio msl_prefill_silu): the authored MSL SiLU/product kernel keeps the native BF16 intermediate rounding - the gate/up pair is rounded to BF16 before the product, matching pinned MLX 0.31.2 - which is the Metal instance of step 3 above. No individual acceptance exists; the prefill family's compile and source-pair runs closed STOP/archive-only (EXPERIENCE 2026-10-08). The transferable part is the rounding contract, not a speed claim.

**catalog: clef-steel-gate-swiglu-epilogue.** In the Clef-Flash Steel BlockMMA gate projection the SwiGLU is fused into the GEMM epilogue: an explicit half-rounded sigmoid/SiLU then multiply by the up operand (A13SwiGLU), with 64x32x32 BlockMMA tiling and padded inputs, storing only the activated half. It is a constituent of the retained C14/A04/M4 bundles, not a separately measured whole-model win; preserve the embedded Apple MIT notices and the BF16/FP16 boundary order when adapting.

**catalog: tts-predictor-fused-projection-swiglu-m2.** The M=2 branch fuses gate/up and SwiGLU into one kernel and then runs the original down matmul, fixed at BF16 hidden 1024 / intermediate 3072 and qualified only for M in {1,2}. It is one component of the k944 bundle, so the whole-bundle E2E gain must not be attributed to this M2 component.
