# RESULT — standalone RMSNorm/RoPE extract + add-norm→GEMM prologue fusion

**Slug:** `qwen3-4b-b200-standalone-norm-rope-extract`
**Verdict:** **STOP-PARTIAL.** Extraction is correct and kept (omoe-owned bf16
add-RMSNorm Triton kernel + the `add_invrms` fusion primitive, gate-green, no
regression). The fusion WIN is **falsified by microbench + BW math**: (a) a
standalone Triton norm cannot match the vendored SGL kernel's bandwidth, and
(b) eliminating the normed write only pays if the per-row `inv_rms` is applied in
a GEMM epilogue — and the FLOP-heavy projection GEMMs are on cuBLAS (no hook),
while the one lib with a hook (DeepGEMM) loses on the body.

## 1. Target & bars
- Qwen3-4B, 1× B200, bf16 batched prefill **B16×512** (N=8192, H=2560, 36 layers).
- WIN #1: B16×512 ≤ tip − 0.6 ms + gate PASS. WIN #2: microbench ≥1.15× the
  add_norm+GEMM pair at M=8192 **and** e2e ≥0.4 ms + gate PASS.
- Tip B16×512 ≈ **50.11 ms** (`runs/qwen3-4b-b200-bf16-gemm-tail`), of which the
  residual `add_norm` is **~1.85 ms** GPU self-time (72 calls, 2/layer).

## 2. EVIDENCE — where the time is (from the gemm-tail profile, re-confirmed)
GEMMs are at hardware peak (1495–1660 TF/s ≈ 92% roofline); the non-GEMM tail is
SGL's own tuned kernels: qknorm 2.08 + rope_store 1.38 + **add_norm 1.85** + sdpa
3.11 ≈ 8.4 ms. The task targets the 1.85 ms add_norm via the "extract the
pointwise, fuse on our boundary" route (docs/library-source-fusion.md #2).

**The fusion reformulation** (algebraically exact, gamma folds offline):
`y = x_normed @ Wᵀ` with `x_normed[n,k] = residual[n,k]·inv_rms[n]·γ[k]`
`  = inv_rms[n] · (residual @ (γ⊙W)ᵀ)[n,m]`. So fold γ into the projection weight
`W' = γ⊙W` (free, once), have the norm kernel emit only `inv_rms` (per-row, no
(M,H) normed write), and apply `inv_rms` on the GEMM boundary. On the QKV path
`inv_rms` even **cancels** through q_norm/k_norm (RMSNorm is scale-invariant to a
per-token scalar), so only `v` carries it.

## 3. TRY — microbench (`scratch/bench_fused_norm_prologue.py`, M=8192 H=2560, bf16)
| kernel | ms/call | GB/s | ms/prefill (72) |
|---|---|---|---|
| [1] SGL JIT `fused_add_rmsnorm` (tip default) | 0.02496 | **5041** | **1.797** |
| [2] omoe Triton `fused_add_rmsnorm` (extraction) | 0.03755 | 3351 | 2.704 |
| [3] omoe Triton `add_invrms` (fusion primitive, no normed write) | 0.03222 | 2603 | 2.320 |
| [+] fused v-scale (M×1024), torch broadcast | 0.03894 | — | 1.402 (36 layers) |

- **The extraction loses to SGL.** A one-row-per-program Triton norm hits ~3350
  GB/s vs SGL's hand-tuned ~5040 GB/s at H=2560. So there is *no standalone speed
  win* from owning the kernel — SGL is already the better kernel.
- **The `add_invrms` primitive still loses to SGL's *full* add_norm** (2603 vs
  5041 GB/s) even though it does strictly less work. The kernel-quality gap
  dominates the ⅓-traffic saving from dropping the normed write.
- **The downstream `inv_rms` application is not free.** A per-row scale of `v`
  (M×1024) is itself a read+write kernel.

## 4. BW math — the firm ceiling (using SGL's measured 5041 GB/s as the floor)
Eliminating the (M,H) normed write drops add_norm traffic 3→2 (≈⅓). Even with a
hypothetical **SGL-quality** `inv_rms`-only kernel *and* a **free** downstream
scale, the ceiling is:

- both-path ideal: `1.797 × ⅓ = ` **0.599 ms/prefill** — barely at WIN #1's 0.6 ms
  bar *before* any downstream scale cost, i.e. practically unreachable.
- QKV path only (36 norms): save `0.300 ms` on norm writes − `0.242 ms` fused
  v-scale (M×1024 @ 5 TB/s) = **+0.058 ms net.** Below WIN #2's 0.4 ms e2e bar.
- Measured (my actual Triton primitive): QKV-path pair is **−1.663 ms (0.35×)**,
  i.e. a large *regression*, because my primitive is slower than SGL's full
  kernel and torch's v-scale is 1.4 ms.

The post-attention (gate_up) path *could* carry `inv_rms` for free in the
existing DeepGEMM SwiGLU epilogue (`silu(inv_rms·gate)·(inv_rms·up)` — but note
silu is nonlinear so the scale can't factor out, it must land pre-activation
inside the epilogue). That is the only genuinely-free application site, worth
~0.30 ms — a **separate lever** with its own numerics risk, and on its own it
cannot clear either bar.

## 5. JUDGE — STOP-PARTIAL
**Kept (correct, gate-green, non-default):**
- `omoe/kernels/rmsnorm_triton.py` — `fused_add_rmsnorm` (extraction),
  `add_invrms` (fusion primitive), `rmsnorm`. Residual **bit-exact**, normed
  **≤1 bf16 ULP** (3.12e-02, same class as SGL/FI) — `selftest` proves it.
- `omoe/backends/norm.py::triton_standalone` — registered `triton` backend
  (default OFF; re-scorable by `report()`/gate if the BW gap ever flips).

**Gate (default path, unchanged):** `python -m omoe.gate 128` → **GATE PASS**,
all 8 stages: [1] 127/128=99.2%, [2] distinct-B16 99.2%, [3] distinct-B64 99.4%,
[4] batched-prefill-B16-T128 98.8%, [5] qk-toggle both, [6] "Paris" ✓, [7]/[8]
batched+prefix identical; decode 2.75 ms/tok. Confirms the additive changes
(new kernel files, non-default backend, one recipe-verdict fix) do not regress.

**STOP** on "fuse add-norm→GEMM prologue to beat the bar." Two hard walls:
1. A standalone Triton norm cannot match SGL's bandwidth (3350 vs 5040 GB/s), so
   the extraction has no standalone speed value.
2. The write-elimination only pays with a free per-row output scale = a GEMM
   epilogue hook. cuBLAS (QKV/o/down) has none; DeepGEMM has one but loses on the
   bf16 body (documented STOP in `bf16-gemm-tail`). Ceiling ≤0.6 ms even ideal.

**What would reopen it:**
- An SGL-quality omoe `inv_rms`-only kernel (CUDA, warp-reduce, ≥5 TB/s) **plus**
  landing `inv_rms` inside the **DeepGEMM gate_up→SwiGLU epilogue** (pre-silu
  per-row scale) — the one free application site. Would need to clear the DeepGEMM
  body's cluster-tile loss on this shape too.
- A cuBLASLt/CUTLASS QKV path exposing a per-M output-scale epilogue at cuBLAS
  parity (same wall the gemm-tail task hit from the GEMM side).
