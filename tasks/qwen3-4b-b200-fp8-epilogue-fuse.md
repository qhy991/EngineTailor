# TASK: Fuse fp8 prefill epilogues (SwiGLU+act-quant) — close best-of gap — Qwen3-4B / B200

> After `fp8-widen-linears` (merged), omoe fp8 B16×512 is ~**43.1 ms** vs SGLang
> fp8 ~**39.4 ms**. Profile: GEMM already fp8; residual includes SwiGLU +
> per-token act-quant. Prior `prefill-nongemm-fuse` got **41.44 ms** with
> `ANE_BP_FUSED_SWIGLU_QUANT` but missed ≤41.0 and was not merged. Reopen that
> epilogue lever on **current main** (which already has k/v+lm_head fp8).

## 1. Target (fixed)
- Model: Qwen3-4B, **origin/main** (`c0511a7` or newer — includes fp8-widen).
- Hardware: 1× B200 exclusive + `flock /tmp/ane-b200-gpu-$N.lock`
- Env: `conda activate sglang`, `ANE_MODEL_DIR=/mnt/OS-oKqEXySb/models/Qwen3-4B`
- Primary WIN (any one is enough to ship; prefer #1):
  1. `ANE_PREFILL_GEMM=fp8` B=16×512 median-of-≥5 ≤ **41.0 ms**, OR
  2. ≥ **3%** faster than same-day omoe fp8 baseline (~43.1) with gate PASS →
     merge as default-on under fp8 (env-off for A/B).
  Plus always: `ANE_PREFILL_GEMM=fp8 python -m omoe.gate 128` PASS; default bf16
  gate PASS; B16×128 fp8 no regress >3%.
- Stretch: ≤ SGLang fp8 same-day (`measure_sglang.py --quantization fp8`).
- Out of scope: rewriting attention; multi-GPU; making fp8 the global default.

## 2. Ground rules
- Work only in this worktree. Never edit oracle `forward` / `_attn`.
- REUSE FIRST: `omoe/backends/fp8_gemm.py`, prior fused SwiGLU+quant probe on
  branch `task/qwen3-4b-b200-prefill-nongemm-fuse` / archive RESULT (copy ideas,
  do not blind-merge unreviewed diffs).
- Known LOSERS: flashinfer ragged prefill attn; sgl fused_qk_norm_rope on
  prefill k; fp8 fused-qkv; KV side-stream overlap.
- Env-gate candidates (`ANE_BP_*`); default ON only after numbers + gate.

## 3. Loop
1. Baseline omoe fp8 (with widen defaults) + SGLang fp8 on B16/{128,512}.
2. Profile epilogue share → fuse SwiGLU↔quant (and one more epilogue if needed).
3. Gate → bench → RESULT.md. Mergeable PARTIAL OK if ≥3% and gate-green.

## 4. Done
`RESULT.md`, commit, print `TASK-DONE qwen3-4b-b200-fp8-epilogue-fuse`.
