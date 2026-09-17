# TASK: SGL CuteDSL TGV bf16 GEMM probe vs cuBLAS — Qwen3-4B / B200

> DeepGEMM body STOP'd on cluster 2×1 vs cuBLAS 2×2; merged-QKV cluster-pin
> STOP'd (no cuBLASLt override). SGLang now ships **editable** CuteDSL TGV
> bf16 GEMM (`sglang.jit_kernel.cutedsl_bf16_gemm`) with explicit
> `use_2cta` / tactic configs for SM100. Different API → precondition flip
> for the GEMM-side residual (~cuBLAS ceiling, merged N=6144 cluster drop).

## 1. Target
- Model: Qwen3-4B tip `origin/main`.
- Hardware: idle B200 + flock.
- Shapes (must measure all):
  - merged QKV: M=8192, K=2560, N=6144
  - o_proj: M=8192, K=4096, N=2560
  - gate_up (if still cuBLAS anywhere): M=8192, K=2560, N=19456 — expect
    DeepGEMM SwiGLU path already owns batched bf16; skip if confirmed.
  - down: M=8192, K=9728, N=2560

### WIN
1. At least one hot role where CuteDSL TGV is ≥ **1.05×** cuBLAS (bit-exact or
   ≤1 bf16 ULP) **and** e2e B16×512 improves ≥ **0.5 ms** same-session with
   gate PASS when wired opt-in, OR
2. STOP with a complete tactic×shape table proving no role clears 1.05×
   (still a valid success — closes the CuteDSL lever).

- Headroom: ~0.5–2 ms if merged-QKV recovers 2×2-class multicast.
- Budget: ≤4h. Do not rewrite DeepGEMM SwiGLU.
- Out of scope: fp8 CuteDSL; changing attention.

## 2. Levers
1. Read `cutedsl_bf16_gemm.py` tactics (`use_2cta`, cta_m/n, stages).
2. Microbench vs `torch.nn.functional.linear` / current omoe GEMM backend at
   the shapes above (median-of-≥20 after warm).
3. If a role wins: opt-in `ANE_BP_CUTEDSL_GEMM=1` (or role-specific) on
   batched bf16 prefill only; kill switch required.
4. Respect EXPERIENCE: microbench wins often fail e2e — wall A/B mandatory.

## 3. Rules
- No oracle edits. Vendorize if header edits needed (do not patch site-packages
  in place without a private copy).
- RESULT.md + commit + `TASK-DONE qwen3-4b-b200-cutedsl-tgv-gemm-probe`.
