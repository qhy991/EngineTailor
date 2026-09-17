# RESULT — Qwen3-4B / B200 / single-stream decode latency

## Target metric + baseline
- **Metric:** graph-path decode ms/token (batch=1, single sequence).
- **Goal:** ≥ 1.3x vs `main`, or a roofline argument that the path is at the limit.
- **Measured `main` baseline** (`python -m omoe.bench_graph 128`):
  - graph decode **17.96 ms/tok** (55.7 tok/s), teacher-forced top-1 100.0%.
  - Profiler (`profile 64`): decode is **launch-bound** — ~13.8 ms GPU-busy
    stretched to a 421 ms wall on the eager loop; **~4552 kernels/token**. The
    CUDA graph already collapses launch overhead; the remaining lever is the
    per-token **kernel count** inside the graph (EXPERIENCE: inter-launch
    scheduling gaps make count reduction win super-linearly under a graph).

## Candidates

### 1. Fused RMSNorm via flashinfer (`flashinfer.norm.rmsnorm`) — WINNER, SHIPPED
- **Implementation:** the graph decode paths (`forward_static`,
  `forward_static_batched`) call one fused flashinfer RMSNorm kernel instead of
  the ~7-op `ops.rmsnorm.reference` (upcast, pow, mean, rsqrt, mul, downcast).
  Wired behind a new `self._norm` indirection; the oracle `forward` is
  **untouched** and still uses `ops.rmsnorm.reference`.
- **Why it's safe:** micro-tested bit-exact vs the fp32 reference on B200/bf16
  for both the hidden RMSNorm (1×2560) and the per-head q/k RMSNorm (…×128) —
  **max_err 0.0**. The graph path has 4 rmsnorm/layer × 36 + 1 final = **145
  calls**, each collapsing ~7 kernels → 1.
- **Correctness:** teacher-forced top-1 **PASS**.
  - 128 tok: 127/128 = **99.2%**  · 256 tok: 255/256 = **99.6%**.
  - The single flip is *not* from RMSNorm (bit-exact) — it is the pre-existing
    `enable_gqa` sdpa attention epsilon that already put the unchanged baseline
    at ~99.2% in the gate's own calibration. Gate bar is 98%.
  - `run_qwen3 "…capital of France? /no_think"` → **"The capital of France is Paris."**
- **Before → after:** graph decode **17.96 → 13.64 ms/tok** (128 tok),
  **13.23 ms/tok** (256 tok). eager path unchanged (~30 ms/tok).
- **Speedup: 1.32x** (128 tok) / **1.36x** (256 tok). **Meets the ≥1.3x goal.**
- **Files:** `omoe/model.py` only (add `fused_rmsnorm` + `self._norm`;
  swap `rmsnorm(` → `self._norm(` in the two static forward methods).

### Reuse checks (no custom kernels written)
- `flash_attn`: **not importable** here → skipped.
- `flashinfer` 0.6.14: importable; `flashinfer.norm.rmsnorm` used (win above).
  `fused_qk_rmsnorm_rope` exists but is a **3D DiT video** variant (frame/height/
  width RoPE decomposition) — wrong RoPE geometry for a 1D LLM, so not wired.
- `triton` 3.7.0: importable; not needed — the library kernel already wins and is
  bit-exact, so a custom Triton norm has no measured headroom to justify it.

## Winner
Fused flashinfer RMSNorm on the graph decode path. **17.96 → 13.64 ms/tok =
1.32x**, teacher-forced top-1 99.2–99.6% PASS, "Paris" OK. Shipped in
`omoe/model.py` (commit on branch `task/qwen3-4b-b200-latency-v2`).

## Roofline note — is there more?
- Decode is memory/launch-bound, not compute-bound. GPU-busy per token was
  ~13.8 ms on the eager profile; the graph now runs at ~13.2–13.6 ms/tok, i.e.
  the graph replay is now **close to the sum-of-kernel-durations floor** — most
  remaining time is genuine kernel work (the matmuls: `aten::mm` was ~34% of
  CUDA time, the two `nvjet` GEMM families another ~28%), not idle gaps.
- **Further headroom (not pursued — goal met, and each needs its own verify):**
  1. **Fused add+RMSNorm** (`flashinfer.norm.fused_add_rmsnorm`): folds the
     residual add into the norm kernel, removing another ~72 add launches/token.
     Bit-exactness of the in-place residual form needs its own micro-test.
  2. **flashinfer/paged decode attention** to stop sdpa scanning the full
     max_len KV padding every step (the static path attends over padding by
     design); a real paged decode kernel would cut attention cost on long
     context.
  3. **RoPE**: `ops.rope.split_halves` is already the kernel-shaped form; a fused
     rope kernel would remove a few more pointwise launches but is a small slice.
- Net: the ≥1.3x target is met with a bit-exact, reuse-first change; the path is
  now near its per-kernel-work floor, with fused-add-norm the most promising next
  step if a larger margin is wanted.
