# TASK: Extract standalone RMSNorm/RoPE + fuse add-norm→GEMM prologue — Qwen3-4B / B200

> Method from `docs/library-source-fusion.md` route (2): when library boundaries
> block fusion, extract the **critical pointwise** into an omoe-owned kernel,
> then fuse on *our* boundary. Target: residual `fused_add_rmsnorm` output
> feeding QKV/gate_up without a full hidden write/reread where possible.

## 1. Target
- Model: Qwen3-4B tip `main`.
- Hardware: idle B200 + flock.
- Primary: bf16 B16×512; also report B=1 PP@8k if prologue helps long-T.

### WIN
1. B16×512 **≤ tip − 0.6 ms** same-session with gate PASS, OR
2. Proven microbench: fused add+rms→(scale applied in GEMM load) ≥ **1.15×**
   tip add_norm+GEMM pair at M=8192, **and** e2e improves ≥0.4 ms with gate PASS.

PARTIAL/STOP OK if extraction is correct but e2e < bar (record BW math).

- Headroom: add_norm ~1.85 ms; theoretical hidden traffic ~6 GB/36 layers;
  fusion-scout rank-5 ceiling ~0.5–0.9 ms.
- Budget: ≤6h, ≤4 candidates.
- Out of scope: replacing cuBLAS GEMM body; attention megakernel; fp8 default
  residual stack swap (FI residual is load-bearing under fp8).

## 2. Levers
1. Read FI / SGL RMSNorm CUDA; extract minimal bf16 RMSNorm (+ fused add) into
   `omoe/kernels/` (Triton OK for prototype; CUDA if Triton loses).
2. Prologue experiments: (a) write normed x once still faster; (b) fuse inv_rms
   into custom GEMM load (needs CUTLASS/DeepGEMM prologue — hard); (c) two-stream
   norm overlapping GEMM (SGLang #7740 style) if true fusion stalls.
3. bf16-only default; fp8 keeps FI residual.

## 3. Rules
- No oracle edits. Numerics: residual stream bit-exact vs tip preferred.
- RESULT.md + commit + `TASK-DONE qwen3-4b-b200-standalone-norm-rope-extract`.
