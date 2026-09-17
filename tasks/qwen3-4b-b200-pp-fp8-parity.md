# TASK: B=1 PP@4k/8k fp8 parity vs SGLang fp8 — Qwen3-4B / B200

> Best-of board: omoe fp8 B=1@4096 **25.72 vs SGLang fp8 24.35** (1.06× behind);
> @8192 **57.01 vs 52.52** (1.09×). Historical win was vs SGLang **bf16**. Close the
> absolute gap under fp8 parity without hurting short-T auto dispatch.

## 1. Target (fixed)
- Model: Qwen3-4B, **origin/main**.
- Hardware: 1× B200 exclusive + flock.
- Env: `conda activate sglang`, `ANE_MODEL_DIR=/mnt/OS-oKqEXySb/models/Qwen3-4B`
- Primary WIN (all):
  1. `ANE_PREFILL_GEMM=fp8` PP@4096 ≤ SGLang fp8 same-day (or ≤24.8 ms).
  2. `ANE_PREFILL_GEMM=fp8` PP@8192 ≤ SGLang fp8 same-day (or ≤54.0 ms).
  3. TG/decode no regress >2%; short T=64 under `auto` stays bf16 (no force-fp8).
  4. `ANE_PREFILL_GEMM=fp8 python -m omoe.gate 128` GATE PASS.
- Stretch: both cells absolutely ahead of SGLang fp8.
- Out of scope: batched B>1 (owned by sibling tasks); making fp8 default.

## 2. Ground rules
- Only touch B=1 `forward_prefill` / related backends; leave batched path alone
  unless a shared helper is strictly necessary.
- REUSE fp8_gemm; prefer widen remaining B=1 Linears, better quant fusion, or
  removing residual non-GEMM copies — measure first.
- Anchor with `measure_sglang.py --quantization fp8 --batch 1 --input-len {4096,8192}`.

## 3. Loop
1. Same-day SGLang fp8 + omoe fp8 baselines @4k/8k (median≥5).
2. Profile B=1 fp8 prefill → one candidate → gate → bench.
3. STOP if residual is attention/cuDNN peak with no measured Linear left.

## 4. Done
`RESULT.md`, commit, print `TASK-DONE qwen3-4b-b200-pp-fp8-parity`.
