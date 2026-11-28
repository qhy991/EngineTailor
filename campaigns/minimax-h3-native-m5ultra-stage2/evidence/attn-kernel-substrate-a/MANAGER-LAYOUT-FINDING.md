# Manager finding: the substrate's real-point attention inputs were mis-laid out (2026-11-28T10:05Z)

**Defect.** `attn-kernel-substrate-a` dumped Q/K/V from an **oracle-flag** m4 run, then read them as head-major
`[56, N, 128]`. Under the oracle flags at N = 34900 that layout is wrong:
- `h3_gpu_grouped_qkv_linear_rope_bf16` (`vendor/h3c/h3_gpu.m:3849-3870`) clears `headMajorSDPAInputs`.
- It takes the tensor-op route only when `rows <= 2048`. At 34900 rows it returns through `h3_gpu_linear_bf16` +
  `h3_gpu_qkv_rope_bf16`, with `headMajorSDPAInputs = NO`.
- So the SDPA inputs are **row-major `[N, 56, 128]`**.
- Under stock, the int8 path `h3_gpu_grouped_qkv_linear_rope_int8` sets `headMajorSDPAInputs = YES`
  (`h3_gpu.m:4091`), which is head-major.

**Symptom the worker reported.** K0 (the same MPSGraph graph) did not reproduce the engine's attention output on
the dumps (rel-L2 1.49; worker RESULT §6, "engine-SDPA layout pin unresolved").

**Consequences.**
- **Invalid:** every real-point *error* number for K2, N1 and N2, and the A3 ratio 1.33–1.72×. Reading row-major
  as head-major makes each "head" a rotation of all 56 real heads over about 623 contiguous tokens. That
  destroys per-head K structure, which is exactly what K smoothing and per-block scales exploit.
- **A3 is therefore unknown, not failed.** The random-point ratio (1.02) carries no information, because uniform
  random data has no channel outliers.
- **Still valid:**
  - all timing numbers (layout does not change the kernels' work);
  - random-point errors;
  - K1's faithfulness (M4 ≈ 0 at every point, real or random);
  - the FP32 reference validation;
  - the MLX anchor (94.1 / 78.7 TF/s).

**Fix.** G2a dumps Q/K/V from the **stock** trajectory, where they are head-major. It first pins the layout: a
standalone MPSGraph SDPA on the dump must reproduce the engine's attention output byte for byte. Only then does it
recompute the real-point op errors.
