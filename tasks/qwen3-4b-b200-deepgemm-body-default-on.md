# TASK: Default-on SRC SwiGLU + DeepGEMM body parity (source) — Qwen3-4B / B200

> Continues the **library-source** track after MERGED
> `qwen3-4b-b200-deepgemm-fi-swiglu-epilogue` (opt-in `ANE_BP_SRC_SWIGLU=1`,
> bf16 B16×512 53.3→48.2 ms). Two coupled goals: (1) **productize** the win as
> default-on bf16 batched prefill; (2) **edit DeepGEMM source** so the fused
> GEMM *body* closes the ~3.7% deficit vs cuBLAS (RESULT: epilogue is free;
> body is the remaining lever).

## 1. Target (fixed)

- Tip: `origin/main` after the SwiGLU merge (`28ff6a3` or later).
- Hardware: 1× B200 + `flock /tmp/ane-b200-gpu-$N.lock`.
- Env: `conda activate sglang`,
  `ANE_MODEL_DIR=/mnt/OS-oKqEXySb/models/Qwen3-4B`,
  `TMPDIR=/mnt/OS-oKqEXySb<repo>/tmp`.
- Primary: **bf16 B16×512** batched prefill wall.
- Secondary: B16×128 (must not regress >3% vs tip-with-fusion-off or tip-default).

### Acceptance (WIN)

All required:

1. **Default-on**: bf16 batched prefill uses the DeepGEMM SwiGLU epilogue
   without requiring `ANE_BP_SRC_SWIGLU=1` (keep `ANE_BP_SRC_SWIGLU=0` as kill
   switch). Cold start must materialize `vendor/deep_gemm_omoe` reliably.
2. Same-session wall **bf16 B16×512 ≤ 47.5 ms** (stretch ≤47.0), measured with
   the new default. Baseline is tip with fusion off (~52–53) and prior opt-in
   fused (~48.2) — beat the fused opt-in by closing the GEMM body gap.
3. Microbench at M=8192: fused DeepGEMM gate_up→h body+epilogue ≥ **0.99×**
   the wall of `cuBLAS gate_up + flashinfer silu_and_mul` (today ~1.15× on the
   *fused* op vs two-kernel, but DeepGEMM *identity* body alone was 0.96×
   cuBLAS — raise the body).
4. `python -m omoe.smoke` PASS; `python -m omoe.gate 128` PASS on the **new
   default** (no env). Negative control still convicts.
5. RESULT names every DeepGEMM source file / heuristic edit.

STOP is valid if default-on works but body cannot reach 0.99× — still merge
default-on as PARTIAL if gate-green and B16×512 ≤48.5 with clear body numbers.

## 2. Why this lever

- Prior RESULT: value-epilogue ≈ free (+0.02 ms); DeepGEMM dense bf16 tops
  **0.961× cuBLAS** at (M=8192,K=2560,N=19456). Closing that gap is pure source
  (tile heuristics, `compiled_dims`, multicast, stages) inside the vendored
  DeepGEMM copy / `omoe/kernels/deepgemm_swiglu/` patch surface.
- Short-M fragility already handled by `shape_ok` probe; do not break it.
- FlashInfer still has no bf16 dense SwiGLU-epilogue GEMM — stay on DeepGEMM
  unless you *prove* a FI/CUTLASS source path that beats the patched DeepGEMM
  body at this shape.

## 3. Allowed edit surfaces

- `omoe/backends/dg_swiglu.py` — default-on, build robustness, tile overrides.
- `omoe/kernels/deepgemm_swiglu/**` and the derived `vendor/deep_gemm_omoe`
  patch set (headers / heuristics only; keep stock `site-packages` untouched).
- `<home>` overlays **only if** you mirror the same
  change into the tracked omoe patch (do not leave the engine depending on an
  untracked overlay).
- `omoe/model.py` wiring only as needed for default-on / kill switch.

Out of scope: fp8 board (separate reopen), attention rewrite, oracle edits.

## 4. Ground rules

- Never edit oracle `forward` / `_attn` / `_cos_sin` / `linear` / judges.
- Prefer heuristic / compile-time / JIT-header edits over rewriting the MMA loop.
- Keep bit-identical (or gate-class) SwiGLU numerics vs tip `silu_and_mul`.
- Smoke after every edit; gate is acceptance authority.

## 5. Loop

1. MEMORY: `runs/qwen3-4b-b200-deepgemm-fi-swiglu-epilogue/RESULT.md`,
   recipe `gemm-swiglu-epilogue-fusion`.
2. EVIDENCE: same-session A/B fusion-off vs on; isolate DeepGEMM identity body
   vs cuBLAS at M=8192; list current tile (`BLOCK_M/N/K`, stages).
3. HYPOTHESIS: which heuristic/tile/`compiled_dims` change closes the body gap.
4. TRY: default-on → body source edits → microbench → wall → gate.
5. JUDGE: WIN / PARTIAL (default-on only) / STOP + reopen.

## 6. Report

- `RESULT.md` + commit. Print
  `TASK-DONE qwen3-4b-b200-deepgemm-body-default-on`.
