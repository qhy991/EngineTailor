# TASK: Widen prefill fp8 Linears to close best-of gap vs SGLang fp8 — Qwen3-4B / B200

> Fairness board (`runs/fp8-fairness/20260717T123147Z-omoe-rerun/`): under **quant
> parity**, SGLang `--quantization fp8` still beats omoe `ANE_PREFILL_GEMM=fp8` on
> primary cells (B16×512 **39.5 vs 44.6 ms**, 1.13×; B64×128 40.4 vs 45.4).
> omoe only fp8s **4 projections** (q/o/gate_up/down); SGLang W8A8s **all Linears**.
> Close that coverage gap without breaking gate.

## 1. Target (fixed)
- Model: Qwen3-4B, start from **origin/main** (has batched-prefill-fp8).
- Hardware: 1× B200 exclusive + `flock /tmp/ane-b200-gpu-$N.lock`
- Env: `conda activate sglang`, `ANE_MODEL_DIR=/mnt/OS-oKqEXySb/models/Qwen3-4B`
- Primary WIN (all):
  1. Under `ANE_PREFILL_GEMM=fp8`, B=16×512 prefill ≤ **41.0 ms** (halfway to SGLang
     39.5) OR ≤ SGLang fp8 same-day if achievable; median-of-≥5.
  2. B=16×128 no regress >3% vs current fp8 (~12.0 ms).
  3. B=1 PP@4096/8192 no regress >3% vs current fp8 (~25.7 / 57.0).
  4. `ANE_PREFILL_GEMM=fp8 python -m omoe.gate 128` → GATE PASS (≥98%).
  5. Default bf16 path stays gate-green; widen remains env/auto opt-in.
- Stretch: B16×512 ≤ SGLang fp8 same-day; B64×128 ≤ SGLang fp8.
- Out of scope: rewriting attention megakernels; multi-GPU; making fp8 the default.

## 2. Ground rules
- Work only in this worktree. Never edit reference oracle `forward` / `_attn`.
- REUSE `omoe/backends/fp8_gemm.py` + existing weight quant in `__init__`.
- Candidates to A/B (measure each; keep VERDICT):
  1. **fp8 k/v projections** (today bf16 for attention feed) — biggest coverage gap.
  2. Any remaining Linear not yet fp8 on prefill / batched-prefill paths.
  3. Better act-quant amortization / shared-input reuse (already partial for q).
- If k/v fp8 fails gate or slows attention: STOP that arm with numbers; try next.
- Exclusive GPU; RESULT.md with scoreboard vs SGLang fp8 (use
  `measure_sglang.py --quantization fp8`).

## 3. Loop
1. Baseline: omoe fp8 + SGLang fp8 on B16/{128,512}, B64/128, B1/{4096,8192}.
2. Profile GEMM share under fp8; confirm remaining bf16 Linear time.
3. Port widen → smoke → gate(fp8) → bench.
4. If still >41 ms @B16×512: one more candidate or STOP with roofline (non-GEMM).

## 4. Done
`RESULT.md`, commit on branch, print `TASK-DONE qwen3-4b-b200-fp8-widen-linears`.
