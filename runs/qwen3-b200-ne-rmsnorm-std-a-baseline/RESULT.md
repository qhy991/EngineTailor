---
slug: qwen3-b200-ne-rmsnorm-std-a-baseline
verdict: ENABLE
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: true
regressions: none
metric_name: qwen3_bf16_c16_graph_decode_ms_per_tok
metric_before: 2.668037575185592
metric_after: 2.6576071574286684
metric_direction: lower
sla_target:
metric_level: L1
cell: native-qwen3-b200-c16
gate_module: omoe.gate
precision: bf16
fp8_baseline_attr:
summary: self-developed torch-free fused add-RMSNorm + stable C ABI, env-gated default-OFF via the T1 seam; gate/control PASS, decode within 1%, model.py byte-identical
---

# TASK A — Standalone fused add-RMSNorm: baseline kernel + native ABI

**Verdict: ENABLE** (`strategic_merge: true`). A genuinely self-developed,
torch-free, oracle-correct standalone `fused_add_rmsnorm` operator + a stable C ABI,
env-gated `OMOE_RMSNORM_NATIVE_A` (default OFF), wired through the T1 backend seam
with `omoe/model.py` **byte-identical**. No default-path regression; named consumer =
candidate B / the full native decode table. Not a WIN (one operator, prefill-wired —
a single op cannot make the decode step torch-free).

## Target (from `.task-contract.json`)

- **Model / HW / workload:** Qwen3-4B, 1× B200 sm_100 (CC 10.0), OpenAI continuous
  batching c16, max-len 2048, greedy, BF16. Leased `CUDA_VISIBLE_DEVICES=1`.
- **Gate (authority):** `python -m omoe.gate 128` → GATE PASS. **Guardrail metric:**
  `qwen3_bf16_c16_graph_decode_ms_per_tok` (lower); flag-ON must be within 1% of
  flag-OFF (~2.68). Correctness oracle-judged vs `omoe/ops/rmsnorm.py:reference`
  (fp32 reduction), NOT bitwise vs any SGL/FlashInfer kernel.
- No contract ambiguity: all fields resolved from `.task-contract.json`.

## Decision protocol

1. **MEMORY.** `recipes/INDEX.md` + EXPERIENCE: the only prior standalone add-RMSNorm
   (2026-07-20 `standalone-norm-rope-extract`, STOP-PARTIAL) was a **Triton** extract
   chasing a *speed* win ("standalone can't match SGL BW"). Preconditions differ:
   this task is a **CUDA/C++** torch-free kernel + C ABI as a *correctness-first
   substrate* (expected ENABLE, no speed claim), not a Triton fusion for latency — so
   it is not a default-skip. T1 (`sgl_jit_aot`) is the guard-clean seam template.
2. **EVIDENCE.** The add-RMSNorm is a known non-GEMM residual-tail kernel on the
   batched-prefill path (EXPERIENCE 2026-07-17: norm ~4.4 ms of the B16×512 prefill).
   The T1 seam `omoe/backends/sgl_jit_ops.fused_add_rmsnorm` is default-ON for bf16
   batched prefill (`model._bp_sgl_add_norm`, hidden 2560 supported) and is
   gate-exercised (stages 2/3/4 run `forward_prefill_batched`). The **decode** graph
   calls `fused_add_rmsnorm` → FlashInfer directly (a different function), so a
   seam-wired op leaves decode ms/tok unchanged by construction — hence the ENABLE
   class, not a decode WIN.
3. **HYPOTHESIS (falsifiable).** A self-developed bf16 CUDA add-RMSNorm that does the
   residual add in bf16 then reduces the bf16-rounded residual in fp32 (matching the
   reference's `.float()` reduction) will be (a) **residual-bit-exact** to the
   reference add and (b) within ~1 bf16 ULP of the reference normed output — so
   `OMOE_RMSNORM_NATIVE_A=1 omoe.gate 128` passes ≥98% and decode stays within 1%,
   while the `.so` links no torch/tvm-ffi (objdump/nm/ldd) and model.py stays frozen.
4. **TRY.** Built it; smoke after every edit. Kept the variant with a VERDICT
   docstring in `omoe/backends/native_rmsnorm_a.py` + `native/rmsnorm_a/README.md`.
5. **JUDGE.** Gate is the accept authority → PASS both states, control PASS, guard
   PASS, boundary proven → **ENABLE / merge as substrate.** (Below.)

## Baseline vs flag-ON (same box, this session)

| stage | flag OFF (baseline) | flag ON (`OMOE_RMSNORM_NATIVE_A=1`) |
|---|---|---|
| [1] B=1 top-1 | PASS 126/128 = 98.4% | PASS 126/128 = 98.4% |
| [2] distinct-B16 (prefill via native) | PASS 507/512 = 99.0% | PASS 504/512 = 98.4% |
| [3] distinct-B64 (prefill via native) | PASS 2040/2048 = 99.6% | PASS 2034/2048 = 99.3% |
| [4] batched-prefill-B16-T128 (native) | PASS 509/512 = 99.4% | PASS 507/512 = 99.0% |
| [5] qk-backend toggle | PASS (99.6/99.4) | PASS (99.3/99.5) |
| [6] Paris probe / [7] batched / [8] prefix | PASS / PASS / PASS | PASS / PASS / PASS |
| **gate verdict** | **GATE PASS** | **GATE PASS** |
| negative control | CONTROL PASS (convicts 12–15%) | CONTROL PASS (convicts 12–15%) |
| gate graph decode | 2.68 ms/tok (min 2.68 / max 2.69) | 2.68 ms/tok (min 2.67 / max 2.72) |

My kernel drives the batched-prefill add-RMSNorm prelude, which stages 2/3/4 all run
(uniform-length in=64/64/128 → `forward_prefill_batched`). Flag-ON shifts them by
≤6/512 tokens — the accepted ≤1-bf16-ULP faithful class (each independent kernel
reshuffles a few borderline argmax flips; EXPERIENCE 2026-07-19). Stage 1 (B=1,
FlashInfer path, not wired) is unchanged at 98.4%. All stages ≥98.4% (bar 98%).

**Benchmark (`bench_pp_tg --tg-only --depths 4096,8192 --repeats 5`):**

| depth | flag OFF ms/tok | flag ON ms/tok | Δ |
|---|---|---|---|
| TG@4096 | 2.668037575185592 | 2.657607157428668 | −0.39% |
| TG@8192 | 2.807580653255380 | 2.807128496145404 | −0.02% |

Both within 1% (my kernel is not on the B=1 decode path the benchmark times, so Δ is
noise-level). Guardrail metric flag-OFF 2.668 == flag-ON 2.658 within 1% ✓.

**Flag OFF after the seam edit** (default-path unchanged proof):
`omoe.gate 128` reproduces the baseline **exactly** — stages 507/2040/509, GATE PASS,
decode 2.69 ms/tok. The `native.enabled()` check short-circuits before any dlopen, so
the default path is byte-unchanged. Runs: `runs/qwen3-b200-ne-rmsnorm-std-a-baseline/`.

## Per-op correctness vs the reference oracle (`omoe/ops/rmsnorm.py`)

Stated BF16 tolerance: **max_abs ≤ 3.2e-2 (2 bf16 ULP at unit magnitude)**; residual
stream bit-exact. Measured worst = 1 ULP. Judged vs `add_reference` (=
`reference(residual+delta)`); NOT bitwise vs SGL/FlashInfer (different fp32 reduction
order). `runs/.../probe_native.py`, and `tests/test_native_rmsnorm_a.py`.

| shape (bf16) | residual bit-exact | out max_abs | out max_rel | elements differing |
|---|---|---|---|---|
| (1, 2560)     | True | 0.000e+00 | 0.000e+00 | 0 / 2560 |
| (4, 2560)     | True | 0.000e+00 | 0.000e+00 | 0 / 10240 |
| (16, 2560)    | True | 9.766e-04 | 5.263e-03 | 1 / 40960 |
| (64, 2560)    | True | 7.812e-03 | 7.752e-03 | 3 / 163840 |
| (2048, 2560)  | True | 1.562e-02 | 7.353e-03 | 20 / 5242880 |
| (8192, 2560)  | True | 1.562e-02 | 7.752e-03 | 115 / 20971520 |

worst max_abs **1.562e-2 = exactly 1 bf16 ULP**. At (2048,2560) vs the same oracle:
FlashInfer max_abs **6.250e-2**, native **1.562e-2** → candidate A is **4× tighter**.
The residual stream is bit-exact on every shape, so nothing accumulates across the 36
layers. `tests/test_native_rmsnorm_a.py`: 8/8 tests PASS (oracle, residual-bit-exact,
faithful-class-beats-flashinfer, fallback-on-unsupported, linkage).

## Dependency-boundary report (the point of the task)

Runtime `.so` = `native/rmsnorm_a/prebuilt/sm_100/libomoe_rmsnorm_a.so`
(sha256 `100e14c524ffed167798dc44879143ecf3a416264a296b9dc3b95c2cc07bcfb7`).

- **`objdump -p` DT_NEEDED:** `libcudart.so.13`, `libstdc++.so.6`, `libgcc_s.so.1`,
  `libc.so.6` — **no** libtorch/libc10/libtvm_ffi/libflashinfer/sgl.
- **`nm -D -u`:** undefined dynamic symbols resolve only to `@libcudart.so.13`
  (`__cuda*`, `cudaGetLastError`) + glibc/libstdc++/libgcc — zero torch/tvm-ffi.
- **`ldd` recursive closure:** libcudart + libc/libstdc++/libgcc_s + libdl/libpthread/
  librt/libm + ld-linux only → torch-free closure.
- **fresh-process `/proc/self/maps` probe:** after a real op call the native `.so` is
  mapped and `abi_version()==1`. Loaded via **ctypes**, not `torch.ops.load_library`.
- **Embedded cubin:** `cuobjdump -lelf` → 2× `sm_100` cubins (SASS, no PTX) → no
  runtime `ptxas`/JIT (compatible with the campaign build-toolchain removal).

Full logs: `runs/.../dependency_boundary.log`,
`native/rmsnorm_a/prebuilt/sm_100/provenance.txt`.

## Guard report

`python -m orchestrate.guard task/qwen3-b200-ne-rmsnorm-std-a-baseline --worktree .`
→ **`guard: PASS — judges and oracle untouched by this branch.`**
`git diff --name-only <base> HEAD` confirms `omoe/model.py` is **absent** (byte-identical).

## Native surface + ABI + build

- **Layout:** `native/rmsnorm_a/{include/omoe_rmsnorm_a.h, src/rmsnorm_a.cu,
  build.sh, README.md, prebuilt/sm_100/{libomoe_rmsnorm_a.so, provenance.txt}}`.
- **C ABI (frozen at `OMOE_RMSNORM_A_ABI_VERSION 1`):** `omoe_tensor_t` = raw device
  `void* data` + `int64 shape[2]` + `int64 stride[2]` (elements) + `int32 ndim` +
  `int32 dtype` (`omoe_dtype_t`); entry `omoe_rmsnorm_a_fused_add(input, residual,
  weight, eps, void* stream)` (`cudaStream_t` as `void*`) + `omoe_rmsnorm_a_abi_version()`.
  In-place: `residual += input`; `input = (residual*inv_rms)*weight`; fp32 reduction.
  No torch/tvm-ffi type crosses the ABI. Nonzero status ⇒ caller falls back.
- **Kernel:** one CUDA block per token row, fp32 shared-memory tree reduction;
  correctness-first baseline (BLOCK=256; strided column loop for any hidden).
- **Build:** `nvcc 13.2.78` / `ptxas 13.2.78`; flags `-shared -Xcompiler -fPIC
  --cudart shared -gencode arch=compute_100,code=sm_100 -O3 -std=c++17`.
- **Dispatch:** `omoe/backends/native_rmsnorm_a.py` (ctypes loader, `enabled()` behind
  `OMOE_RMSNORM_NATIVE_A`, `NativeUnavailable` fallback) wired at the top of
  `omoe/backends/sgl_jit_ops.fused_add_rmsnorm` (the T1 seam). Override the artifact
  with `OMOE_RMSNORM_NATIVE_A_SO`.
- **Rollback:** flag OFF (default), or `.so` absent / arch or dtype mismatch → seam
  falls back byte-for-byte to the SGL AOT/JIT / FlashInfer path.

## OSS consulted (algorithm + license only; runtime kernel is our own source)

Per `docs/library-source-fusion.md`: FlashInfer `norm.fused_add_rmsnorm` and sglang
`jit_kernel/csrc/elementwise/fused_add_rmsnorm.cuh` — consulted for the in-place
add-then-norm contract and the dtype-cast placement only. Algorithm = standard
RMSNorm (Zhang & Sennrich 2019) + residual-add fold, matching the omoe reference. No
third-party kernel source copied. Vendor env: unchanged (probe
`runs/.../vendor-env.md`); no pip install/upgrade.

## Recipes consulted / produced

- Consulted `residual-add-norm-fusion` (CONDITIONAL) + `aot-header-jit-ops-tvm-ffi-free-load`
  (T1 seam template) — both HELD as guidance (seam pattern reused; sub-linear-fusion
  caveat is why this is ENABLE-substrate not a WIN).
- Produced `recipes/standalone-native-operator-c-abi-seam.md` (CONDITIONAL): the
  reusable standalone-operator + C ABI + torch-free-linkage + guard-clean-seam pattern
  for the remaining native ops.

## Files committed (source/test/recipe/native-surface only)

```
native/rmsnorm_a/include/omoe_rmsnorm_a.h
native/rmsnorm_a/src/rmsnorm_a.cu
native/rmsnorm_a/build.sh
native/rmsnorm_a/README.md
native/rmsnorm_a/prebuilt/sm_100/libomoe_rmsnorm_a.so
native/rmsnorm_a/prebuilt/sm_100/provenance.txt
omoe/backends/native_rmsnorm_a.py
omoe/backends/sgl_jit_ops.py            (T1 seam: native dispatch prepended)
tests/test_native_rmsnorm_a.py
recipes/standalone-native-operator-c-abi-seam.md
recipes/INDEX.md
```
`omoe/model.py` NOT modified. `RESULT.md` and `runs/**` left untracked (never `git add`).

## VERDICT docstrings

`omoe/backends/native_rmsnorm_a.py` and `native/rmsnorm_a/README.md` both carry the
ENABLE VERDICT (durable torch-free substrate + stable ABI, env-gated default-OFF,
named consumer = candidate B / native decode table; not a latency win — one op,
prefill-wired). Reopen as a WIN only when the full native decode table lands and the
whole decode step becomes torch-free.

## Cost

Started `2026-07-24T11:06:10Z`; finished ~`2026-07-24T11:55Z` (~49 min wall, budget
≤10h). Candidates: **1** (the correctness-first baseline kernel). Gate-equivalent
runs: **5** (baseline gate + neg-control, flag-ON gate + neg-control, post-edit
flag-OFF gate) + **2** benches + 8-test unit suite + per-op probe. GPU: leased
`CUDA_VISIBLE_DEVICES=1` only.

TASK-DONE qwen3-b200-ne-rmsnorm-std-a-baseline
