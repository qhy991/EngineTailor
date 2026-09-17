---
slug: qwen3-b200-ne-swiglu-standalone
verdict: ENABLE
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: true
regressions: none
metric_name: qwen3_bf16_c16_graph_decode_ms_per_tok
metric_before: 2.6907
metric_after: 2.6677
metric_direction: lower
sla_target:
metric_level: L1
cell: native-qwen3-b200-c16
gate_module: omoe.gate
precision: bf16
fp8_baseline_attr:
summary: self-developed torch-free standalone SwiGLU activation, opt-in ANE_MLP_BACKEND=native-swiglu, oracle-exact (0.0 err vs fp32 ref), flag-ON decode within 1% (-0.85%/-0.81%), gate PASS, model.py byte-identical.
---

# RESULT — Standalone SwiGLU activation (final campaign op 12/12, guard-clean pattern)

**Verdict: ENABLE** (`strategic_merge: true`). A genuinely self-developed,
torch-free standalone **SwiGLU activation** kernel (`silu(gate) * up` over the
half-split `gate_up`) behind a stable C ABI, opt-in via
`ANE_MLP_BACKEND=native-swiglu` (default path unchanged). This is the **fifth**
standalone native-engine seam operator and the **first wired ON the decode metric
path** — so the 1% flag-ON decode guardrail is a *real* bar, and it is met
(native is marginally faster, well inside 1%). Named consumer = the native decode
operator table. **Not a WIN** (one memory-bound op ≈ FlashInfer; no default-path
change). `omoe/model.py` byte-identical (guard PASS).

## Decision protocol trail

1. **MEMORY.** `recipes/INDEX.md` + `EXPERIENCE.md`: the proven guard-clean
   pattern is `standalone-native-operator-c-abi-seam` (CONDITIONAL, ENABLE) with
   four merged applications (rmsnorm A/B, qknorm, rope-store, kvstore). The
   kernel-body recipe is `native-elementwise-256bit-vectorization` (WIN), which
   lists **silu-mul** explicitly as a memory-bound bf16 elementwise candidate.
   EXPERIENCE 2026-07-15 `fused-gated-mlp`: `flashinfer-swiglu`/`sgl-swiglu` were
   MERGED-OPT-IN/PARTIAL (not a true dual-GEMM epilogue). No ANTI precondition
   blocked a standalone activation kernel.
2. **EVIDENCE.** The op is a pointwise bf16 elementwise activation
   (`gate_up (N,2·9728) → out (N,9728)`), read/write ≈ 3·N·9728·2 B — memory-
   bound, launch/occupancy-bound at decode B. Roofline says a correctly vectorized
   own kernel moves the same DRAM bytes in the same L1 budget as FlashInfer's
   `silu_and_mul`, so it can meet the 1% guardrail. Named surface: the decode
   graph calls `self._swiglu(gate_up)` at `omoe/model.py:1797` and `:1934`.
3. **HYPOTHESIS (falsifiable).** A self-developed cubin-only torch-free bf16
   SwiGLU kernel (fp32 sigmoid/silu, single final round, 128-bit vectorized
   loads/stores) registered as `native-swiglu` will (a) match the fp32-accumulated
   reference within a stated bf16 tolerance, (b) keep flag-ON decode within 1% of
   the default, and (c) leave `model.py` byte-identical (guard PASS). Falsified if
   any of the three fails.
4. **TRY.** One kernel variant (`swiglu_bf16_kernel`, 128-bit uint4 vectors,
   2-D grid). Smoke PASS before/after every edit; 11/11 unit tests PASS.
5. **JUDGE.** All three sub-claims hold → **ENABLE**, keep registered non-default.

## Baseline (default `flashinfer-swiglu`) vs native-swiglu (flag ON)

Model Qwen3-4B, B200 sm_100, lease `CUDA_VISIBLE_DEVICES=3`, conda `sglang`.

| check | default (flag OFF) | native-swiglu (flag ON) |
|---|---|---|
| `omoe.gate 128` | **GATE PASS**, 8/8 stages, top-1 **126/128 = 98.4%** | **GATE PASS**, 8/8 stages, top-1 **126/128 = 98.4%** |
| Paris probe (stage 6) | PASS | PASS |
| negative control | **CONTROL PASS** (convicts 14.8/12.3/14.4/12.1%) | **CONTROL PASS** (convicts 14.8/12.3/14.4/12.1%) |
| gate decode line | 2.72 ms/tok (median 5) | 2.70 ms/tok (median 5) |

### Contract benchmark — `bench_pp_tg --tg-only --depths 4096,8192 --repeats 5` (the 1% guardrail)

| metric | default | native-swiglu | Δ | guardrail |
|---|---|---|---|---|
| `qwen3_bf16_c16_graph_decode_ms_per_tok` TG@4096 | 2.6907 | **2.6677** | **−0.854%** | within 1% ✓ |
| `qwen3_bf16_c16_graph_decode_ms_per_tok` TG@8192 | 2.8308 | **2.8077** | **−0.814%** | within 1% ✓ |

Native is marginally *faster* but this is within-noise / within-guardrail — **not**
claimed as a WIN (win_bar: do not claim WIN from one op). No decode regression.

### Default path unchanged (post-edit, flag unset)

The registry edit is purely additive (a `get()` dict key + an `MLP_BACKENDS`
whitelist entry); the flag-OFF path still calls `flashinfer_swiglu` unchanged.
Re-ran `omoe.gate 128` post-edit with no flag: **GATE PASS**, 8/8 stages, top-1
**126/128 = 98.4%**, Paris PASS, graph decode **2.72 ms/tok** (median 5) —
identical to the pre-edit baseline (2.72), confirming the additive registry edit
did not perturb the default path.

## Correctness — oracle-judged vs the fp32-accumulated reference

Reference: `ref = (F.silu(gate.float()) * up.float()).to(bf16)` (fp32 sigmoid/silu,
single final round). Stated bf16 tolerance: **rtol = 2⁻⁷ (7.8e-3), atol = 2⁻⁶
(1.6e-2)**. `tests/test_native_swiglu.py`, real Qwen3-4B `inter = 9728`:

| shape | tokens N | layout | max abs err | max rel err | verdict |
|---|---|---|---|---|---|
| `(N, 2·9728)` | 1, 16, 64, 2048 | contiguous | **0.000e+00** | **0.000e+00** | bit-identical to fp32 ref |
| `(9728·2,)` | 1 | 1-D | 0.000e+00 | 0.000e+00 | ✓ |
| `big[::2]` | 16 | **row-strided** (stride0 = 2·2·9728) | 0.000e+00 | 0.000e+00 | ✓ |
| `(4, 8, 2·9728)` | 32 | 3-D leading dims | within tol | within tol | shape `(4,8,9728)` preserved |

fp32 accumulation + a single round reproduces the reference *exactly* — tighter
than the ~1–2 bf16-ULP class of the four floor ops (which had reductions/
rotations). Fallback (`NativeUnavailable` → default backend) verified for non-bf16,
non-unit last-dim stride, and CPU tensors.

## The native kernel is genuinely exercised (not fallen back)

`runs/.../probe_kernel_hit.py`: build `Qwen3(cfg, weights, device)` with
`ANE_MLP_BACKEND=native-swiglu`, then call the exact decode seam
`model._swiglu(gate_up)` for B∈{1,16,64}:

```
mlp_backend      = native-swiglu
swiglu callable  = native_swiglu
native available = {..., 'loaded': True, 'abi_version': 1}
CALL_COUNT before=0 after=3 (delta=3)
PROBE OK: native SwiGLU kernel dispatched on the decode seam
```

`CALL_COUNT` bumps only on a real native dispatch (never on the fallback), so
delta=3 proves the `.so` kernel — not FlashInfer — served all three decode shapes.

## Dependency-boundary report (the point of the campaign)

`native/swiglu/prebuilt/sm_100/libomoe_swiglu.so`
(sha256 `e4e79795d799e77beabd23b74c737138d4ac82957f727813eb45cdae4c708c05`):

```
objdump -p NEEDED:   libcudart.so.13, libstdc++.so.6, libgcc_s.so.1, libc.so.6
nm -D -u:            __cuda* / cudaGetLastError @libcudart.so.13, glibc/CXXABI runtime only
                     (NO torch / c10 / tvm_ffi / flashinfer / sgl / cublas / cudnn / nvrtc / triton)
nm -D  (exported):   omoe_swiglu_forward, omoe_swiglu_abi_version
cuobjdump -lelf:     sm_100 cubin embedded (SASS, no PTX runtime JIT)
SASS memory ops:     2x LDG.E.128.CONSTANT (gate + up), 1x STG.E.128  (fully 128-bit vectorized)
```

Clean-child `/proc/self/maps` probe (`runs/.../maps_probe.txt`): a process that
does **not** import torch dlopen's the `.so`, calls `omoe_swiglu_abi_version()==1`,
and maps only `libcudart.so.13.2.75` + `libc/libstdc++/libgcc_s/libm/libdl/...`
— zero forbidden libs. "Standalone" is about what the `.so` LINKS; torch appears
only in the ctypes adapter (`omoe/backends/native_swiglu.py`), a dispatch-time use
in the calling process.

## Guard — `omoe/model.py` byte-identical

`git diff --name-only <base> HEAD` does **not** include `omoe/model.py`.

```
$ python -m orchestrate.guard task/qwen3-b200-ne-swiglu-standalone --worktree .
guard: PASS — judges and oracle untouched by this branch.
```
`git diff --name-only <base> HEAD` (base 6765528): only `native/swiglu/**`,
`omoe/backends/{native_swiglu.py,mlp.py,__init__.py}`, `tests/test_native_swiglu.py`,
`recipes/{swiglu-activation-standalone-c-abi.md,INDEX.md}` — **`omoe/model.py`
absent**.

## Native surface, ABI, build

```
native/swiglu/
  include/omoe_swiglu.h    # frozen C ABI v1: desc{gate_up,out ptrs; n_rows,inter,
                           #   in/out_row_stride (elements); dtype enum}; forward + abi_version
  src/swiglu.cu            # our own kernel: fp32 siluf(x)=x/(1+expf(-x)); union V128
                           #   (uint4 == 8 bf16) load/store; 2-D grid (blockIdx.y=row)
  build.sh                 # nvcc -> cubin-only sm_100 torch-free .so + provenance
  prebuilt/sm_100/libomoe_swiglu.so    # committed SASS-cubin artifact
  prebuilt/sm_100/provenance.txt       # versions/flags/sha256/objdump/nm/SASS
  README.md
```

Build flags: `-shared -Xcompiler -fPIC --cudart shared -gencode
arch=compute_100,code=sm_100 -O3 -std=c++17`. Toolchain: **nvcc/ptxas release
13.2 V13.2.78** (build-time only; the runtime never invokes nvcc/ptxas — cubin is
embedded). Semantics: `out[r,j] = bf16(silu(fp32(gate[r,j])) * fp32(up[r,j]))`,
`inter = intermediate_size = 9728` (read from config; ABI needs only
`inter % 8 == 0` for the 8-bf16 vector path, else the adapter falls back).

## OSS consulted (algorithm + license only; runtime kernel is our own source)

- `omoe/backends/mlp.py:torch_swiglu` + `omoe/model.py` oracle `F.silu(gate)*up`
  — the reference shape/semantics (concat `[gate|up]`, `inter = shape[-1]//2`).
- FlashInfer `activation.silu_and_mul` and `sgl_kernel.silu_and_mul` — consulted
  for the vec-8 activation *semantics* and Apache-2.0 license only, per
  `docs/library-source-fusion.md`. **No third-party kernel source was copied**;
  `src/swiglu.cu` is our own CUDA.

## Files committed (source / test / recipe / native surface ONLY)

```
native/swiglu/include/omoe_swiglu.h
native/swiglu/src/swiglu.cu
native/swiglu/build.sh
native/swiglu/README.md
native/swiglu/prebuilt/sm_100/libomoe_swiglu.so
native/swiglu/prebuilt/sm_100/provenance.txt
omoe/backends/native_swiglu.py
omoe/backends/mlp.py                 # + native_swiglu backend, registered in get()
omoe/backends/__init__.py            # + "native-swiglu" in MLP_BACKENDS whitelist + docstring
tests/test_native_swiglu.py
recipes/swiglu-activation-standalone-c-abi.md
recipes/INDEX.md                     # + one index line
```

**Never committed:** `RESULT.md`, everything under `runs/**` (untracked). The
benchmark's incidental append to `docs/progress.jsonl` and `scratch/bench_results/`
was reverted/left untracked — not worker-owned source.

**Rollback:** `git revert <commit>` (or drop the branch). The op is opt-in and
default-OFF; with the flag unset the engine is byte-identical to base.

## VERDICT docstrings (per variant)

- `omoe/backends/mlp.py:native_swiglu` — **ENABLE**: the registered backend +
  graceful fallback (docstring in source).
- `omoe/backends/native_swiglu.py` module — **ENABLE**: ctypes loader + adapter +
  `CALL_COUNT` (docstring in source).
- `native/swiglu/src/swiglu.cu:swiglu_bf16_kernel` — the single kept kernel
  variant (128-bit vectorized fp32-silu). No rejected variants: the first design
  met oracle-exact + within-1% + guard-clean.

## STOP/FAIL conditions (none triggered)

STOP if a torch-free kernel could not meet the oracle tolerance, the 1% flag-ON
decode guardrail, the boundary, or guard-clean registration. FAIL if any
gate/control/guard were red, the `.so` linked a forbidden dep, or `model.py`
changed. **None occurred** — every gate/control/guard is green, the `.so` is
torch-free, and `model.py` is byte-identical.

## Cost

- Started: `.task-started` = 2026-07-25T02:48:36Z.
- Candidate kernels: **1** (accepted first try). Gate runs: baseline gate +
  negctrl, flag-ON gate + negctrl, post-edit default gate = **5** model-load gate
  invocations; 2 benchmark runs (baseline + native); 1 unit-test suite (11 tests);
  1 kernel-hit probe. Elapsed ≈ 39 min wall (well under the ≤8h budget).

metric: `qwen3_bf16_c16_graph_decode_ms_per_tok` — default 2.6907 (TG@4k) /
2.8308 (TG@8k); native-swiglu 2.6677 / 2.8077; `lower` is better; both within 1%.

TASK-DONE qwen3-b200-ne-swiglu-standalone
