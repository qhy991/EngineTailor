# TASK: FlashInfer sm_120 GEMM backends for decode M=1 — Qwen3.5-2B / RTX 5070

> Corrected profile: **gemm/fp8 bucket ~85%** of decode GPU-busy (body bf16
> `gemvx` ~9.8 ms + fp8 lm_head Cutlass ~1.7 ms). This box has
> `flashinfer.gemm` with **Sm120** kernels (`mm_bf16`, `mm_fp8`, `tinygemm_bf16`,
> shape-specialized `mm_M1_*`). Deep-optimize the **GEMM backend**, not attention.

## 1. Target (fixed)
- Model: Qwen/Qwen3.5-2B, main tip (≥ `67f16dc`).
- HW: RTX 5070 Laptop 8GB WSL2, sm_120. **`flock /tmp/ane-rtx5070-gpu.lock`**.
- Env: `conda activate ane`, `CUDA_HOME=/usr/local/cuda`. Pin
  `nvidia-cutlass-dsl==4.5.3`. Gate: `python -m omoe.gate_qwen35`.
- Available: `flashinfer.gemm` (confirmed); `sgl_kernel` **absent** (torch
  act-quant fallback only); `omoe/backends/gemm.py` TinyGEMM portfolio (B200
  history — re-score on sm_120).
- Primary WIN (any):
  1. Isolated M=1 microbench ≥ **1.15×** vs current tip kernel on a hot shape
     (priority: body `gemvx` roles `mlp.gate_up`/`mlp.down`/`attn.q`, then
     fp8 `lm_head`) **and** e2e gen ≥ **1.03×** @4k or @8k with gate128 PASS
     + negative-control → ship opt-in `ANE_QWEN35_DECODE_GEMM_BACKEND=...`
     (default ON only if both depths improve).
  2. Or STOP with a per-role backend scoreboard (torch / `_scaled_mm` /
     flashinfer mm_* / tinygemm) — honest lose is success.
- Out of scope: attention kernels; host-gated lm_head repair; oracle edits;
  installing sgl_kernel; default-on mlp fp8 without gate (prior rejects).

## 2. Ground rules
- Work only in this worktree. Extend `omoe/backends/gemm.py` and/or
  `fp8_gemm.py`; keep torch path as fallback.
- Inventory importables first; probe **CUDA-graph capturable** paths only for
  anything wired into `forward_static` / generate.
- Sibling arms: `decode-body-gemv` (attn.q fp8 role), `decode-gemm-compose`,
  `decode-gemm-epilogue` — do not duplicate their primary candidate; share
  microbench tables in RESULT.
- Unload Ollama before GPU work.

## 3. Loop
1. Shape inventory + M=1 microbench matrix (current vs FI backends).
2. Wire ONE winning backend behind env → smoke → gate → e2e bench.
3. Else STOP with scoreboard + roofline note (BW vs latency per role).

## 4. Done
`RESULT.md`, commit, `TASK-DONE qwen35-2b-rtx5070-decode-gemm-flashinfer`.
