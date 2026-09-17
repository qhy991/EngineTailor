---
slug: qwen3-b200-ne-kvstore-standalone
verdict: ENABLE
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: true
regressions: none
metric_name: qwen3_bf16_c16_graph_decode_ms_per_tok
metric_before: 2.74
metric_after: 2.72
metric_direction: lower
sla_target:
metric_level: L1
cell: native-qwen3-b200-c16
gate_module: omoe.gate
precision: bf16
fp8_baseline_attr:
summary: 4th/last self-developed torch-free standalone seam operator (bare KV store_cache, a pure bitwise scatter) wired env-gated default-OFF via sgl_jit_ops.store_cache; flag-ON gate PASS + control PASS + decode within 1%, model.py byte-identical (guard PASS); completes standalone coverage of the four floor seam ops.
---

# Standalone KV store_cache (4th / last native seam operator) — ENABLE

Fourth and last self-developed, torch-free standalone seam operator via the
proven guard-clean C-ABI-seam pattern (after standalone RMSNorm A/B, per-head
q/k-norm, and fused NeoX RoPE+KV-store). The bare **KV store_cache** is a **pure
scatter with no math**, so it has exactly **one** correctness class and it is
**bitwise-exact** (`torch.equal`) — never a tolerance. Landing it completes
standalone coverage of the four floor seam ops. Env-gated `OMOE_KVSTORE_NATIVE`
(default OFF) ⇒ no default-path regression; the graph-decode metric is
byte-unchanged whether the flag is ON or OFF (the seam is prefill-only; decode
writes KV via `index_copy_`).

## Decision protocol

1. **MEMORY** — `recipes/INDEX.md` + EXPERIENCE: the standalone-operator C-ABI
   seam is a proven CONDITIONAL/ENABLE substrate (`standalone-native-operator-c-abi-seam`,
   `qknorm-per-head-standalone-c-abi`, `rope-kvstore-standalone-c-abi`). No
   ANTI/REJECTED precondition blocks a fourth application; owner directed
   finishing the seam. Reuse the surface/ABI/test/dispatch shape verbatim.
2. **EVIDENCE** — the seam already exists: `sgl_jit_ops.store_cache` (L239+)
   dispatches `sgl_jit_aot.store_cache → JIT StoreKVCacheKernel`. Reference
   semantics read from `sglang/jit_kernel/csrc/elementwise/kvcache.cuh`
   (`StoreKVCacheKernel::run`): a per-row coalesced byte copy split across
   `num_split` warps, with an always-on OOB-slot assert. `store_cache` is called
   at `omoe/model.py:1601` with `k/v` as `(N, kv_size)` and `k_cache/v_cache` as
   `(slots, kv_size)`, `kv_size = 8·128 = 1024` bf16 (`row_bytes=2048`).
3. **HYPOTHESIS** — a self-developed CUDA scatter kernel behind a byte-oriented C
   ABI, dispatched from the existing seam env-gated default-OFF, will be
   BITWISE-exact vs the reference scatter, torch-free at runtime, and leave the
   default path + decode metric byte-unchanged. Falsifiable: any non-bitwise
   write, a forbidden runtime dep, a guard/gate/control regression, or a
   model.py edit fails it.
4. **TRY** — built `native/kvstore/`, wired the seam, iterated to 12/12 bitwise
   unit tests; smoke PASS after every edit.
5. **JUDGE** — ENABLE (`strategic_merge: true`). Not a WIN (one op, Δ≈0); the
   durable direction is the completed four-op standalone seam.

## Baseline (flag OFF) vs flag-ON — gate / control / decode

| measurement | flag OFF (default) | flag ON (`ANE_BP_SGL_MODE=store OMOE_KVSTORE_NATIVE=1`) |
|---|---|---|
| `omoe.gate 128` | **GATE PASS** | **GATE PASS** |
| stage-1 top-1 | 126/128 = 98.4% (bar 98%) | 126/128 = 98.4% |
| distinct-B16 / B64 | 99.0% / 99.6% | 98.6% / 99.5% |
| batched-prefill-B16-T128 | 99.4% | 99.0% |
| qk-backend toggle (B64) | — | sgl-fused 99.5% / separate 99.5% |
| "Paris" probe / batched / prefix | PASS / PASS / PASS | PASS / PASS / PASS |
| negative control | **CONTROL PASS** | **CONTROL PASS** (convicts: top1 14.8%, bprefill 11.9%) |
| graph decode (median of 5) | **2.74 ms/tok** (min 2.74 / max 2.78) | **2.72 ms/tok** (min 2.72 / max 2.73) |

Decode Δ = (2.72−2.74)/2.74 = **−0.7%** (within the 1% budget; noise — the seam
is prefill-only). A flag-OFF run under the exercising config
(`ANE_BP_SGL_MODE=store`, native OFF) also GATE-PASSED at 2.74 ms/tok, confirming
`mode=store` is a valid gate-passing config that routes through the bare
`store_cache` seam.

### `benchmark_command` — TG decode guardrail (repeats=5)

`python -m omoe.bench_pp_tg --arch qwen3 --model /mnt/OS-oKqEXySb/models/Qwen3-4B --tg-only --depths 4096,8192 --n-gen 128 --repeats 5 --json`

| depth | flag OFF ms/tok | flag ON ms/tok | Δ |
|---|---|---|---|
| 4096 | 2.6917 (min 2.6912 / max 2.6933) | 2.6914 (min 2.6896 / max 2.6929) | −0.01% |
| 8192 | 2.8314 (min 2.8267 / max 2.8336) | 2.8304 (min 2.8261 / max 2.8337) | −0.04% |

Byte-unchanged decode by construction (graph-decode never calls the store seam).

## KV-write bitwise results (`tests/test_native_kvstore.py`, 12/12 PASS)

Pure scatter ⇒ one correctness class, bitwise (`torch.equal`), no tolerance:

- **written rows == source**: `k_cache[indices] == k` and `v_cache[indices] == v`
  byte-for-byte, across token counts N ∈ {1, 16, 64, 2048, 8192} (c16 decode +
  batched-prefill) and index patterns:
  - **contiguous** (`arange`) — `test_bitwise_contiguous`
  - **scattered / out-of-order / high** (near `size_limit`, `randperm`) —
    `test_bitwise_scattered_and_high`
  - **reused slot** (a later call overwrites the slot byte-for-byte) —
    `test_reused_slot_overwrite`
- **non-written rows untouched**: sentinel-filled cache, distinct/high/out-of-order
  slots → every unaddressed slot keeps its prior content —
  `test_untouched_rows`
- **int32 and int64 indices** both work; `CALL_COUNT` proves a real native
  dispatch — `test_int64_indices`
- **graceful fallback** on shape/index-dtype/cache-stride mismatch (raises
  `NativeUnavailable` → seam falls back, never corrupts) — 3 `test_fallback_*`

## How the native kernel was confirmed exercised by the gate

`runs/qwen3-b200-ne-kvstore-standalone/probe_callcount.py` rebuilds the gate's own
model and runs the `batched-prefill-B16-T128` stage in-process under
`ANE_BP_SGL_MODE=store OMOE_KVSTORE_NATIVE=1`, then reads the monotonic
`native_kvstore.CALL_COUNT`:

```
availability: {'flag_on': True, 'loaded': True, 'abi_version': 1, 'enabled': True}
stage: True  batched-prefill-B16-T128 ... top-1 vs oracle 507/512 = 99.0%
CALL_COUNT before=0 after=144 delta=144
PROBE PASS: native KV store_cache hit 144 times during the gate batched-prefill stage
```

144 native dispatches (36 layers × 4 batched-prefill store calls) prove the seam
routes to our torch-free `.so`, not a silent fallback, while the gate stage passes.

## Dependency-boundary report (torch-free `.so`)

Runtime `.so`: `native/kvstore/prebuilt/sm_100/libomoe_kvstore.so`
(sha256 `39d4704bce77c87048cca68126abede0f0bb558d26dd55e6fde4d995c4af1da8`).

- **`objdump -p` NEEDED**: `libcudart.so.13`, `libstdc++.so.6`, `libgcc_s.so.1`,
  `libc.so.6` — **no** `libtorch*` / `libc10*` / `libtvm_ffi*` / `libflashinfer*`
  / `sgl*`.
- **`nm -D -u`**: only `__cuda*@libcudart.so.13`, `cudaGetLastError@libcudart.so.13`,
  and glibc/CXXABI (`__cxa_*`, `_Unwind_Resume`, `__stack_chk_fail`). No torch/tvm.
- **fresh-process `/proc/self/maps`** (`runs/.../boundary_probe.py`): dlopen'd
  standalone with ctypes → only `libomoe_kvstore.so` + `libcudart` + system libs
  mapped; **forbidden mapped: NONE**. `BOUNDARY PROBE PASS`.
- Exported C symbols (`nm -D … T`): `omoe_kvstore_store`, `omoe_kvstore_abi_version`.

## Native surface layout + ABI + build

```
native/kvstore/
  include/omoe_kvstore.h                 # frozen C ABI v1 (byte-oriented desc)
  src/kvstore.cu                         # own warp-per-(row×split) scatter
  build.sh                               # nvcc -> cubin-only sm_100 torch-free .so
  prebuilt/sm_100/libomoe_kvstore.so     # committed artifact (SASS cubin embedded)
  prebuilt/sm_100/provenance.txt         # versions, flags, sha256, objdump/nm
  README.md
omoe/backends/native_kvstore.py          # ctypes loader + torch adapter + CALL_COUNT
omoe/backends/sgl_jit_ops.py             # env-gated native branch in store_cache
tests/test_native_kvstore.py             # bitwise + untouched + linkage (12 tests)
recipes/kvstore-scatter-standalone-c-abi.md (+ INDEX row)
```

- **C ABI** (`omoe_kvstore_desc_t`): raw device ptrs (`k, v, k_cache, v_cache,
  indices`) + **byte** widths/strides (`row_bytes`, `k/v_row_stride_bytes`,
  `cache_row_stride_bytes`) + `indices_stride` (elements) + `size_limit` +
  `idtype` enum (I32/I64) + `num_split` perf hint. No torch/tvm-ffi type crosses;
  `cudaStream_t` passed as `void*`. The copy is pure bytes, so the element dtype
  is not part of the ABI.
- **Kernel**: one warp per `(item = w/num_split, split = w%num_split)` copies its
  contiguous byte chunk of both the k and v rows in the widest aligned vector
  (16B `uint4` → 4B `uint` → 1B). For `row_bytes=2048, num_split=4` each warp
  copies 512 B = one `uint4`/lane, fully coalesced. `num_split` is a perf knob
  only (never a bit effect); an OOB slot id trips an always-on assert (mirrors OSS).
- **Build flags**: `-shared -Xcompiler -fPIC --cudart shared -gencode
  arch=compute_100,code=sm_100 -O3 -std=c++17`. **nvcc/ptxas** release 13.2,
  V13.2.78 (cuda_13.2.r13.2). `cuobjdump -lelf` confirms embedded sm_100 cubins
  (no PTX, no runtime JIT).

## Guard report (`omoe/model.py` frozen)

```
$ python -m orchestrate.guard 31a109f234fa3802411b5e0c8d74da24a2168799
guard: PASS — judges and oracle untouched by this branch.
```

`git diff --name-only <base> HEAD` contains **no** `omoe/model.py` (changed
count 0). The only tracked edit is `omoe/backends/sgl_jit_ops.py` (the env-gated
branch); the seam short-circuits before any dlopen when the flag is OFF, so the
default path is byte-unchanged.

## OSS consulted + license/provenance

Our own CUDA source. The algorithm (an index-addressed scatter memcpy of fixed
rows into a KV cache) is standard. Consulted `sglang` `jit_kernel/csrc/elementwise/
kvcache.cuh` (`StoreKVCacheKernel`) for the coalesced warp-copy **split
semantics** and the always-on OOB-slot **assert** only — algorithm + license, not
source — per `docs/library-source-fusion.md`. No third-party kernel source was
copied; the runtime `.so` links nothing from sglang/flashinfer/tvm-ffi/torch.
sglang is Apache-2.0 (algorithm/API reference only).

## Files committed (worker-owned only)

`git diff --name-only <base> HEAD`:

```
native/kvstore/README.md
native/kvstore/build.sh
native/kvstore/include/omoe_kvstore.h
native/kvstore/prebuilt/sm_100/libomoe_kvstore.so
native/kvstore/prebuilt/sm_100/provenance.txt
native/kvstore/src/kvstore.cu
omoe/backends/native_kvstore.py
omoe/backends/sgl_jit_ops.py
recipes/INDEX.md
recipes/kvstore-scatter-standalone-c-abi.md
tests/test_native_kvstore.py
```

`RESULT.md` and everything under `runs/**` are intentionally **untracked**
(orchestrator-owned). Reverted the benchmark's incidental append to the tracked
`docs/progress.jsonl` and moved its `scratch/bench_results/*.json` snapshots into
`runs/.../bench_snapshots/` so the worktree source inputs are clean.

## Rollback

Flag OFF (default) or the `.so` absent/arch-mismatch/ABI-mismatch ⇒
`native_kvstore.enabled()` is False / raises `NativeUnavailable` ⇒ the seam falls
back to the existing AOT/JIT `store_cache`. The operator is a pure accelerator,
never a correctness dependency. `omoe/model.py` is untouched, so reverting the
`sgl_jit_ops.py` branch fully removes it.

## VERDICT docstrings

- `omoe/backends/native_kvstore.py` module docstring: **VERDICT (ENABLE)** — the
  fourth/last self-developed torch-free standalone seam operator + stable C ABI,
  env-gated default-OFF with graceful fallback, model.py byte-identical; completes
  the four floor seam ops; KV write bitwise-exact; decode byte-unchanged.

## Cost

Single worker session; **~28 min** wall from `.task-started`
(2026-07-25T01:49:41Z). Candidates: **1** (the native scatter kernel). Gate runs:
3 full `omoe.gate 128` (baseline default, baseline mode=store, flag-ON) + 2
negative controls + 1 in-process CALL_COUNT probe + 2 TG benchmarks; 12/12 unit
tests; 1 guard; 3-way boundary proof. No second operator; no oracle/gate/harness
or model.py edit; no pip install/env mutation.

TASK-DONE qwen3-b200-ne-kvstore-standalone
