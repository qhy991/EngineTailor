# TASK: DeepGEMM fp8 dense GEMM probe for batched/B=1 prefill — Qwen3-4B / B200

> bf16 GEMM tiling is STOP'd (near roofline). The only path under the bf16 floor
> is bitwidth. Current fp8 path = `sgl_per_token_quant_fp8` + `torch._scaled_mm`
> (~39.3 ms B16×512). Installed DeepGEMM exposes `fp8_gemm_*` / grouped /
> `per_*_cast_to_fp8` — probe whether a **source-visible DeepGEMM fp8** backend
> beats `_scaled_mm` at Qwen3 prefill shapes without breaking the gate.

## 1. Target
- Tip: `origin/main` ≥ `acb5922`. Idle B200 + flock; conda `sglang`;
  `ANE_MODEL_DIR=/mnt/OS-oKqEXySb/models/Qwen3-4B`.
- Primary wall: **fp8 B16×512** (`ANE_PREFILL_GEMM=fp8`).
- Secondary: B16×128, B64×128, B=1 PP@4k/8k fp8 (no >3% regression).
- Hot shapes (approx): M∈{2048,8192}, K∈{2560,9728}, N∈{2560,3584,9728,151936}.

### Acceptance (WIN) — all required
1. Opt-in env (e.g. `ANE_FP8_GEMM=deepgemm`) improves same-session median
   **fp8 B16×512 by ≥1.5 ms** vs tip `_scaled_mm` (stretch: ≤37.5 ms absolute
   **or** ≥3% ahead of same-day SGLang fp8 if the tip-scoreboard sibling
   published a number).
2. `ANE_PREFILL_GEMM=fp8 ANE_FP8_GEMM=deepgemm python -m omoe.gate 128` PASS
   (standard ≥98%; report stage-4).
3. bf16 default path untouched and still gate-green.
4. RESULT lists DeepGEMM APIs used, scale/layout contract (per-token vs block /
   UE8M0), weight-prep cost, and microbench vs `_scaled_mm` per projection.

STOP is valid if DeepGEMM scale/layout cannot match the accepted rowwise
contract without gate FAIL, or if e2e gain <1.0 ms after amortizing casts.

## 2. Why this lever (not STOP'd siblings)
- Scoreboard: GEMM is ~85% bf16 / majority of fp8 wall; tiling STOP; bitwidth open.
- Do **not** retry: FA4 latency bars @T512, attn-fp8-out, down→RMS epilogue,
  fp8 SGL qknorm `MODE=full`, decode fp8 (closed roofline at M≤64).
- Prefer **header/API reuse** of stock `deep_gemm` over greenfield kernels.
  Vendoring a thin omoe wrapper (`omoe/backends/dg_fp8.py`) is OK; mutating
  site-packages is OK only if reversible and documented (same pattern as
  `dg_swiglu`).

## 3. Suggested probe order
1. Microbench: `deep_gemm.fp8_gemm_nt` (and siblings) vs `torch._scaled_mm`
   on exact Qwen3 projection shapes; document required act/weight cast.
2. Wire one projection (prefer `down` or `gate_up`) behind env → gate.
3. Widen to q/o/gate_up/down (+ optional lm_head) if green.
4. Optional stretch: DeepGEMM fp8 gate_up + SwiGLU/quant epilogue (only if
   dense API exists; do not invent mega_moe-only paths for Qwen3 dense).

## 4. Rules
- Never edit oracle `forward` / `_attn` / `_cos_sin` / `linear` semantics.
- Keep `_scaled_mm` as fallback when DeepGEMM unavailable / shape_ok false.
- Dual scoreboard: Board A = tip fp8 vs candidate; Board B = candidate vs
  same-day SGLang fp8 (measure or cite sibling scoreboard).
- Budget ≤5h.

## 5. Done
RESULT under `runs/qwen3-4b-b200-deepgemm-fp8-prefill/`, EXPERIENCE line,
commit, print `TASK-DONE qwen3-4b-b200-deepgemm-fp8-prefill`.
