# TASK: Fix fp8 SwiGLU+quant fusion numerics — reopen epilogue WIN — Qwen3-4B / B200

> Prior `fp8-epilogue-fuse` (`1f2dbe1`) delivered same-session latency wins
> (B16×512 **44.34→42.25 ms, −4.7%**) behind `ANE_BP_FUSED_SWIGLU_QUANT=1`, but
> `ANE_PREFILL_GEMM=fp8 python -m omoe.gate 128` failed stage-1 at **125/128**.
> Tip profile: standalone `per_token_quant_fp8` ≈ **4.0 ms** ≈ the fair fp8 gap
> to SGLang. This task is **numerics-first**: make the fused candidate gate-green
> without giving back the latency.

## 1. Target (fixed)
- Model: Qwen3-4B, **origin/main** (pull tip; then **seed** the stopped candidate
  from branch `task/qwen3-4b-b200-fp8-epilogue-fuse` @ `1f2dbe1` —
  `omoe/backends/fp8_gemm.py` + `omoe/model.py` + RESULT notes).
- Hardware: 1× B200 exclusive + `flock /tmp/ane-b200-gpu-$N.lock`
- Env: `conda activate sglang`, `ANE_MODEL_DIR=/mnt/OS-oKqEXySb/models/Qwen3-4B`
- Primary WIN (all required):
  1. `ANE_PREFILL_GEMM=fp8 ANE_BP_FUSED_SWIGLU_QUANT=1 python -m omoe.gate 128`
     prints **GATE PASS** (stage-1 ≥98%), AND
  2. Same-session A/B vs fused-off: B16×512 fp8 ≥ **3%** faster (or ≤ **41.0 ms**),
     AND B16×128 / B64×128 no regress >1% vs fused-on prior numbers if possible
     (must not regress vs fused-off baseline).
  3. Default bf16 gate PASS; fused remains **default-off** until (1)+(2), then
     default-on under `ANE_PREFILL_GEMM=fp8` only if stable.
- Stretch: B16×512 fp8 ≤ SGLang fp8 same-day (`measure_sglang.py --quantization fp8`).
- Out of scope: new GEMM backends; bf16 fair-board work; rewriting attention.

## 2. Ground rules
- Work only in this worktree. Never edit oracle `forward` / `_attn`.
- Evidence first: read `runs/qwen3-4b-b200-fp8-epilogue-fuse/RESULT.md` and
  `runs/profile/qwen3-4b-b200/tip-20260718/BOTTLENECK-REPORT.md`.
- REUSE the existing Triton fused helper; prefer **matching two-kernel bit
  patterns** (amax/scale/cast order, bf16 materialization, reduction dtype)
  over inventing a new kernel family.
- Diagnose which stage-1 prompts flip; isolate fused vs two-kernel maxabs /
  top-1 on those prompts before more microbench.
- Env-gate: keep `ANE_BP_FUSED_SWIGLU_QUANT` (default 0 until accepted).

## 3. Loop
1. Cherry-pick / port stopped candidate → smoke.
2. Reproduce GATE FAIL 125/128; dump disagreeing trajectories.
3. Fix numerics (1–2 variants max) → gate → same-session latency A/B.
4. If gate-green + ≥3%: RESULT + commit + TASK-DONE. Else STOP with reopen note.

## 4. Done
`RESULT.md`, commit, print `TASK-DONE qwen3-4b-b200-fp8-epilogue-numerics`.
