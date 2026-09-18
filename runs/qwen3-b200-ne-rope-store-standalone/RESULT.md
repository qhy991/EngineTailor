---
slug: qwen3-b200-ne-rope-store-standalone
task_contract_version: 1
cell: native-qwen3-b200-c16
backlog_id: NE0
campaign_phase: path_bringup
verdict: ENABLE
strategic_merge: true
default_on: false
win_bar_met: false
model: Qwen3-4B
hardware: 1x NVIDIA B200 sm_100, CUDA 13.2 nvcc/ptxas, driver 13.x (GPU lease CUDA_VISIBLE_DEVICES=0)
precision: bf16
primary_metric: qwen3_bf16_c16_graph_decode_ms_per_tok
metric_direction: lower
metric_flag_off_ms_per_tok: {"tg@4096": 2.6947, "tg@8192": 2.8301}
metric_flag_on_ms_per_tok:  {"tg@4096": 2.6932, "tg@8192": 2.8298}
metric_delta_pct: {"tg@4096": -0.06, "tg@8192": -0.01}
gate_flag_off: PASS
gate_flag_on: PASS
negative_control_flag_off: PASS
negative_control_flag_on: PASS
guard: PASS
model_py_byte_identical: true
native_kernel_exercised: true
native_call_count_gate_flag_on: 864
native_call_count_decode_bench_flag_on: 0
candidates: 1
gate_runs: 4
cost_wall: ~71 min (started 2026-07-24T22:36:02Z)
---

# RESULT — Standalone NeoX RoPE + KV-store (3rd native operator, guard-clean pattern)

**VERDICT: ENABLE (`strategic_merge: true`).** A third self-developed, torch-free
standalone operator (`native/rope_store/`) — fused NeoX RoPE + KV-cache scatter —
behind a stable C ABI, dispatched from the guard-clean
`sgl_jit_ops.apply_rope_inplace_with_kvcache` seam, env-gated
`OMOE_ROPE_STORE_NATIVE` **default OFF**. RoPE is oracle-correct within a stated
bf16 tolerance; the KV-cache write is bitwise-exact. `omoe/model.py` is
byte-identical (guard PASS). Not a WIN (one op, env-gated OFF; the seam is
prefill-only so the decode metric is byte-unchanged) — this delivers durable
substrate, per the win-bar. Named consumer = the KV `store_cache` / the native
decode table.

## Contract resolution / ambiguities

- All target/benchmark/metric/gate values taken verbatim from `.task-contract.json`
  (no legacy-contract warnings; `warnings: []`).
- **Environment deviation (recorded per directive).** The dispatch-mandated
  `TMPDIR=$DATA/.../ane-data/tmp` sits on a mount that is **100% full of
  other projects' data** (sol-execbench 160G, AKW-Exp 31G, sglang-exp 19G, … — not
  this worker's to delete) and free space fluctuates to 0 MB as other writers hit
  it, causing ENOSPC on torch's inductor PCH, the nvcc build, and even the
  harness's stdout capture. Root disk (`/dev/vda4`) has ~54 G free. This worker's
  scratch was redirected to root (`TMPDIR=$HOME/ane-rope-store-tmp`,
  `TORCHINDUCTOR_CACHE_DIR`/`TRITON_CACHE_DIR` on root) via
  `runs/qwen3-b200-ne-rope-store-standalone/env.sh`. The **pinned conda env,
  `ANE_MODEL_DIR`, and the GPU lease (`CUDA_VISIBLE_DEVICES=0`) are UNTOUCHED**; no
  files on `/mnt` were deleted or modified. Every gate/smoke/bench below ran under
  this env. Phase-0 vendor probe passed with `--require`
  (`runs/.../vendor-env.md`).
- GPU lease honored: all compute ran on physical GPU 0 (uuid
  `GPU-30b619de-…`); the two ~150 GiB foreign jobs observed mid-session were on
  GPUs 1 & 2 (verified by `--query-compute-apps=gpu_uuid`), never GPU 0, so timing
  was uncontended.

## Operator semantics (fixed Qwen3-4B, bf16)

For each token `t` (position `p = positions[t]`, slot `l = out_loc[t]`):
rotate its 32 q heads and 8 k heads (head_dim = rope_dim = 128, NeoX / rotate_half,
`interleave=False`, θ=1e6 baked into `cos_sin_cache`) **in place**; **write** the
rotated k row into `k_cache[l]` and the unrotated v row into `v_cache[l]`
(cache rows are `num_kv_heads*head_dim = 1024` wide). Matches the SGL
`jit_kernel/elementwise/rope.cuh:fused_rope_store_kernel` contract and the omoe
oracle `omoe/ops/rope.py:qk_reference`. `cos_sin_cache` is float32,
`cat(cos(freqs), sin(freqs))` per position (first 64 cos, next 64 sin) — the exact
layout `omoe/model.py:_sgl_rope_cache` builds.

## Two correctness parts

### 1. RoPE rotation — oracle-judged vs `qk_reference` (bf16-ULP class)

Per-op max abs error of the in-place-rotated q/k vs the fp32 reference
(`omoe/ops/rope.py:reference`, cos/sin reconstructed as `cat(h,h)` from the shared
half-cache), `runs/.../rope-err.log`:

| N (tokens) | q max abs | k max abs | q ULP | KV bitwise |
|-----------:|----------:|----------:|------:|:----------:|
| 1          | 0.000e+00 | 0.000e+00 | 0.00  | True |
| 16         | 7.811e-03 | 7.810e-03 | 0.50  | True |
| 64         | 1.440e-02 | 1.489e-02 | 0.92  | True |
| 2048       | 1.561e-02 | 1.547e-02 | 1.00  | True |
| 8192       | 1.562e-02 | 1.561e-02 | 1.00  | True |

Stated tolerance **≤ 2 bf16 ULP (3.125e-2)**; measured worst **~1.0 ULP
(1.56e-2)**. Position 0 is an exact identity (cos=1, sin=0 → 0.0). NOT bit-equal to
the SGL/FlashInfer kernel (different fp32 rounding order) — this is the same
faithful class the teacher-forced top-1 gate accepts.

### 2. KV-cache write — bitwise-exact

`tests/test_native_rope_store.py` (12/12 OK): `k_cache[out_loc]` is `torch.equal`
to the in-place rotated k (the kernel scatters the same rounded bf16 bytes),
`v_cache[out_loc]` is `torch.equal` to v; every non-written slot keeps its prior
sentinel content (`test_untouched_rows_and_high_reused_loc`, nonzero/high/distinct
`out_loc`); int32 and int64 index dtypes both covered; bad-dtype and non-NeoX
requests raise `NativeUnavailable` (seam falls back, never corrupts memory).
(Duplicate `out_loc` within one call is a data race in this AND the SGL kernel and
never occurs in real decode/prefill — deliberately not asserted.)

## Gate / control / decode (accept authority)

| run | flag OFF | flag ON (`OMOE_ROPE_STORE_NATIVE=1 ANE_BP_SGL_QK_FUSE=0`) |
|---|---|---|
| gate 128 | **PASS** (8/8) | **PASS** (8/8) |
| stage-1 top-1 | 126/128 = 98.4% | 126/128 = 98.4% |
| stage-4 batched-prefill-B16-T128 | 509/512 = 99.4%, firsts 16/16 | 507/512 = 99.0%, firsts 14/16 |
| stage-6 "Paris" probe | PASS | PASS |
| negative control | **PASS** (convicts) | **PASS** (convicts) |

Flag ON perturbs only the batched-prefill path (the ~1-ULP RoPE rounding flips 2
borderline first-token argmaxes at stage-4 — 16/16 → 14/16 firsts, still 99.0% ≥
98%); all stages stay green. **Native kernel proven exercised**: the flag-ON gate
driver reports `native_rope_store.CALL_COUNT = 864` (and 432 in the negative
control) — the seam really dispatched our `.so` (not a silent fallback).

Decode metric (`benchmark_command`, tg-only, depths 4096/8192, n-gen 128,
repeats 5, `runs/.../bench-flagoff.log` / `bench-flagon.log`):

| depth | flag OFF ms/tok | flag ON ms/tok | Δ |
|------:|----------------:|---------------:|----:|
| 4096  | 2.6947 (min 2.6926 / max 2.6953) | 2.6932 | −0.06% |
| 8192  | 2.8301 (min 2.8285 / max 2.8358) | 2.8298 | −0.01% |

Both within 1% (well within noise). **`CALL_COUNT = 0` on the decode-only bench**
confirms the graph-decode path never calls the seam — the decode metric is
byte-unchanged by construction (the seam is prefill-only; `forward_static`/
`forward_static_batched` write KV via `index_copy_` and rotate via `apply_rope`).

## Dependency-boundary report (torch-free `.so`)

Runtime `.so`
`native/rope_store/prebuilt/sm_100/libomoe_rope_store.so` (51 KiB, sha256
`8dc64a8e1ab7424e2f8b1f89304fa846fbe18da99d42b4fdf7b7be1f72429b90`):

- **`objdump -p` NEEDED**: `libcudart.so.13`, `libstdc++.so.6`, `libgcc_s.so.1`,
  `libc.so.6` — no `libtorch*`/`libc10*`/`libtvm_ffi*`/`libflashinfer*`/`sgl*`.
- **`nm -D -u`**: undefined symbols resolve only to `@libcudart.so.13`
  (`__cudaLaunchKernel`, `cudaGetLastError`, …), glibc/CXXABI, GCC unwind — no
  torch/tvm/flashinfer/sgl symbol.
- **Fresh-process `/proc/self/maps`** (`runs/.../boundary-maps.log`): dlopen via
  ctypes alone, `torch not in sys.modules`, only `libcudart.so.13.2.75` mapped,
  FORBIDDEN mapped = NONE.
- **`cuobjdump -lelf`**: 2 embedded `sm_100` cubins (one per kernel), no PTX → no
  runtime ptxas/JIT.

## Native surface / ABI / build

```
native/rope_store/
  include/omoe_rope_store.h              # frozen C ABI v1: omoe_rope_store_desc_t
                                         #  (raw dev ptrs + element strides + dims
                                         #   + dtype/idtype enums), 2 exported syms
  src/rope_store.cu                      # our own warp-per-(token,head) rope kernel
                                         #  + warp-per-(token,kv_head) v-store kernel
  build.sh                               # nvcc -> cubin-only sm_100 torch-free .so
  prebuilt/sm_100/libomoe_rope_store.so  # committed artifact (SASS cubin embedded)
  prebuilt/sm_100/provenance.txt         # versions/flags/sha/objdump/nm/cuobjdump
```

Build flags: `-shared -Xcompiler -fPIC --cudart shared -gencode
arch=compute_100,code=sm_100 -O3 -std=c++17`. Toolchain: **nvcc/ptxas 13.2.78**
(cuda_13.2.r13.2). C ABI carries raw device pointers + element strides + dims +
`omoe_rope_store_dtype_t`/`_idtype_t` + `cudaStream_t` as `void*`; status codes let
the caller fall back. ABI version queried at load (`omoe_rope_store_abi_version()`).

## How the native kernel is exercised by the gate

The default bf16 batched-prefill uses the fused `qknorm_rope_store` megakernel,
which does **not** call this seam. Setting `ANE_BP_SGL_QK_FUSE=0` disables the
megakernel so the prelude calls `apply_rope_inplace_with_kvcache` separately →
native branch fires. Confirmed by the in-process `CALL_COUNT` probe (864 in the
flag-ON gate). The graph-decode path never touches the seam, so decode is
unaffected either way.

## OSS consulted (algorithm + license only — runtime kernel is our own source)

`sglang/jit_kernel/csrc/elementwise/rope.cuh` (`fused_rope_store_kernel`) — for the
`cos_sin_cache` row layout (half cos / half sin), the NeoX pair math, the k_cache
`-num_qo_heads*head_dim` host-offset *semantics*, and the fp32-rotate placement.
No third-party kernel source copied; our `.cu` includes only `<cuda_runtime.h>`,
`<cuda_bf16.h>`, and the C ABI header. Per `docs/library-source-fusion.md`.

## Files committed (worker-owned only)

- `native/rope_store/**` (include header, `src/rope_store.cu`, `build.sh`,
  `README.md`, `prebuilt/sm_100/libomoe_rope_store.so` + `provenance.txt`)
- `omoe/backends/native_rope_store.py` (ctypes adapter + `CALL_COUNT` probe)
- `omoe/backends/sgl_jit_ops.py` (env-gated native branch + import; the ONLY edit
  to an existing file besides recipes)
- `tests/test_native_rope_store.py`
- `recipes/rope-kvstore-standalone-c-abi.md` + `recipes/INDEX.md` row

**NOT committed** (orchestrator-owned runtime artifacts, left untracked):
`RESULT.md`, everything under `runs/`. `omoe/model.py` is **byte-identical**
(`git diff <base> HEAD -- omoe/model.py` empty; guard PASS). Benchmark side-effects
(`docs/progress.jsonl`, `scratch/bench_results/*`) are measurement artifacts, left
uncommitted.

## Rollback

Flag OFF (default) → `native_rope_store.enabled()` short-circuits before any dlopen
→ seam is byte-identical to the AOT/JIT `run_rope_store`. `.so` absent / arch
mismatch / any shape-dtype-launch mismatch → `NativeUnavailable` → same fallback.
Zero default-path risk.

## VERDICT docstrings

Each variant carries its own `VERDICT`/rationale docstring:
`omoe/backends/native_rope_store.py` (module docstring: ENABLE substrate),
`native/rope_store/src/rope_store.cu` (header comment: correctness-first baseline),
and the recipe front matter (`verdict: CONDITIONAL`, effect Δ≈0 substrate).

TASK-DONE qwen3-b200-ne-rope-store-standalone
