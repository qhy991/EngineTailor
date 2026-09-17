---
slug: qwen3-b200-ne-qknorm-standalone
verdict: ENABLE
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: true
regressions: none
metric_name: qwen3_bf16_c16_graph_decode_ms_per_tok
metric_before: 2.809
metric_after: 2.810
metric_direction: lower
sla_target:
metric_level: L1
cell: native-qwen3-b200-c16
gate_module: omoe.gate
precision: bf16
fp8_baseline_attr:
summary: 2nd self-developed torch-free standalone operator (per-head q/k RMSNorm) wired env-gated OFF through the guard-clean C-ABI seam; gate PASS, oracle-correct, decode within noise, model.py byte-identical.
---

# RESULT — qwen3-b200-ne-qknorm-standalone

**Standalone fused in-place per-head q/k RMSNorm — second self-developed native
operator via the now-proven guard-clean C-ABI-seam pattern.**

Verdict: **ENABLE** (`strategic_merge: true`). A second genuinely self-developed,
torch-free, oracle-correct standalone operator + stable C ABI, env-gated
default-OFF (`OMOE_QKNORM_NATIVE`) with graceful fallback, wired through the
existing `sgl_jit_ops.fused_inplace_qknorm` backend seam with **`omoe/model.py`
byte-identical** (guard PASS). Not a WIN (one op; env-gated OFF). Named consumer =
the next seam op / the native decode table. This is the intended class per the
TASK win-bar and `.task-contract.json` (`campaign.backlog_status: ELIGIBLE`,
`cell: native-qwen3-b200-c16`).

## Contract resolution

`.task-contract.json` was complete (no legacy-contract warnings): target
Qwen3-4B / 1×B200 sm_100; acceptance `python -m omoe.gate 128` (bf16); benchmark
`omoe.bench_pp_tg --tg-only --depths 4096,8192 --n-gen 128 --repeats 5`
(`direction: lower`); guardrail `omoe.gate 128`; primary metric
`qwen3_bf16_c16_graph_decode_ms_per_tok`. No ambiguity to record.

## Decision protocol

1. **MEMORY** — `recipes/INDEX.md` + `EXPERIENCE.md`: the merged
   `standalone-native-operator-c-abi-seam` (fused_add_rmsnorm A/B) is the exact
   precedent; no ANTI/REJECTED against re-applying the pattern to a second op. The
   preconditions (an env-gated seam that intercepts the op without editing the
   guard-frozen `omoe/model.py`) hold for `fused_inplace_qknorm`.
2. **EVIDENCE** — the op is the per-head q/k RMSNorm the seam already dispatches
   to `sgl_jit_aot.qknorm → JIT`; it is per-`(token,head)` independent, so a
   warp-per-head-row kernel is correct at any token count. This is a
   substrate/bring-up operator (deploy-footprint bottleneck: make the op
   torch-free), not a latency-headroom hunt — the win-class is ENABLE by design.
3. **HYPOTHESIS** — a self-developed CUDA warp-per-head-row RMSNorm behind a
   stable C ABI, shipped as a cubin-only torch-free `.so` loaded by ctypes and
   dispatched env-gated at the top of the seam, will (a) match the per-head oracle
   within a bf16-ULP tolerance, (b) link no torch/tvm-ffi, (c) pass
   `ANE_QK_BACKEND=separate OMOE_QKNORM_NATIVE=1 omoe.gate 128` + negative
   control, and (d) leave both the default (sgl-fused) path byte-unchanged and the
   separate path within 1%. Falsifiable on any of a–d.
4. **TRY** — built, iterated to oracle-correctness, smoke PASS after every edit,
   gate as the accept authority. One candidate; no razor block.
5. **JUDGE** — MERGED as ENABLE (all four claims held). No STOP condition met.

## Baseline vs flag-ON (gate / control / decode)

| check | flag OFF (baseline) | flag ON (`ANE_QK_BACKEND=separate OMOE_QKNORM_NATIVE=1`) |
|---|---|---|
| `omoe.gate 128` | **PASS** 8/8 (top-1 127/128=99.2%; stage-5 separate 99.4%) | **PASS** 8/8 (top-1 127/128=99.2%; stage-5 separate 99.4%; Paris ✓; batched/prefix ✓) |
| `--negative-control` | (n/a for baseline) | **CONTROL PASS** — gate convicts all broken B=1 + batched kernels |
| guard (`orchestrate.guard <base>`) | — | **guard: PASS** — judges and oracle untouched; `omoe/model.py` byte-identical |

Gate stage-5 graph-decode timing: flag-OFF 2.79 ms/tok (min 2.78/max 2.80),
flag-ON 2.82 ms/tok (min 2.78/max 2.85) — overlapping, within measurement noise.

### Decode benchmark (`bench_pp_tg`, md-of-5), same-path honest A/B

The native kernel only intercepts the `ANE_QK_BACKEND=separate` q/k-norm path, so
the honest isolation is separate+native OFF vs separate+native ON (same decode
path, native kernel is the only variable):

| depth | separate, native **OFF** | separate, native **ON** | Δ |
|---|---|---|---|
| TG@4096 | 2.8086 ms/tok | 2.8099 ms/tok | **+0.046%** |
| TG@8192 | 2.9458 ms/tok | 2.9468 ms/tok | **+0.034%** |

Both within the ±1% budget → the native q/k-norm is latency-neutral vs the SGL
JIT qknorm on the same path.

Default (sgl-fused) path is **byte-unchanged** by the native code (flag OFF, no
`ANE_QK_BACKEND`): TG@4096 = **2.690 ms/tok**, TG@8192 = 2.829 ms/tok — this is
the ~2.68 ms/tok contract baseline, and it never calls `fused_inplace_qknorm`, so
adding the native branch cannot move it (confirmed by guard PASS + model.py
byte-identical). The separate-path A/B above is the metric this operator can move;
`metric_before`/`after` in the front matter report it (TG@4096).

## Per-op correctness (vs the per-head `rmsnorm.reference`, real shapes)

Oracle = `omoe/ops/rmsnorm.py:reference` applied per length-128 head vector
(fp32 reduction), separate q/k weights, `eps=1e-6`. **Stated BF16 tolerance: ≤ 2
bf16 ULP at unit magnitude = 3.125e-2** (ATOL 3.2e-2). NOT bitwise vs the SGL
warp/CTA kernel (different fp32 reduction order).

| N (tokens) | q maxabs | q maxrel | k maxabs | k maxrel |
|---|---|---|---|---|
| 1    | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 |
| 16   | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 |
| 64   | 3.906e-03 | 5.587e-03 | 0.000e+00 | 0.000e+00 |
| 2048 | 1.562e-02 | 7.812e-03 | 7.812e-03 | 7.752e-03 |
| 8192 | 3.125e-02 | 7.812e-03 | 1.562e-02 | 7.299e-03 |

q shapes = (N, 32, 128); k shapes = (N, 8, 128). Worst 3.125e-2 (= 2 bf16 ULP) at
N=8192 — one element among N·32·128; well inside the teacher-forced top-1 gate
that PASSes 99.2%. `tests/test_native_qknorm.py` asserts this plus in-place
strided-view semantics and a fall-through on a bad shape.

## Dependency-boundary report (the point of the campaign)

Runtime `.so`: `native/qknorm/prebuilt/sm_100/libomoe_qknorm.so`
(sha256 `ad3f46ac6dc8d9d292c45361ba1febe6154867fba52729f62f16be00cfeec936`).

```
objdump -p NEEDED:  libcudart.so.13, libstdc++.so.6, libgcc_s.so.1, libc.so.6
nm -D -u:           only __cuda*/cudaGetLastError@libcudart.so.13 + glibc/CXXABI
                    (NO torch / c10 / tvm_ffi / flashinfer / sgl / cublas / nvrtc)
/proc/self/maps:    libomoe_qknorm.so mapped after a real native call;
                    availability(): loaded=True abi_version=1 enabled=True
```

Full report: `runs/qwen3-b200-ne-qknorm-standalone/dependency-boundary.txt`.
Forbidden claims avoided: our own CUDA source (not a wrapper / not a precompiled
OSS `.so` / not torch-linked); loaded via ctypes, never `torch.ops.load_library`.

## Guard report

```
$ python -m orchestrate.guard 4d0bce7cd6cdfe08d00ad3bc64bf21549cd40708
guard: PASS — judges and oracle untouched by this branch.
```

`omoe/model.py` byte-identical vs base (`git diff --name-only <base> HEAD` shows
no model.py).

## Native surface, ABI, build flags, toolchain

```
native/qknorm/
  include/omoe_qknorm.h              # C ABI, OMOE_QKNORM_ABI_VERSION 1
                                     #   omoe_qknorm_tensor_t {data, shape[3],
                                     #   stride[3], ndim, dtype}; entry
                                     #   omoe_qknorm_fused_inplace(q,k,qw,kw,eps,stream)
  src/qknorm.cu                      # our own warp-per-(token,head)-row kernel;
                                     #   fp32 __shfl_down reduction; 2 launches
                                     #   (q weight, then k weight)
  build.sh                           # nvcc -> cubin-only torch-free .so
  prebuilt/sm_100/libomoe_qknorm.so  # committed artifact
  prebuilt/sm_100/provenance.txt     # versions/flags/sha256/objdump/nm/cubin
```

Build flags: `-shared -Xcompiler -fPIC --cudart shared -gencode
arch=compute_100,code=sm_100 -O3 -std=c++17 -Iinclude`. Toolchain: **nvcc/ptxas
release 13.2, V13.2.78** (build-time only; the cubin is embedded — two sm_100
cubins per `cuobjdump -lelf`, no runtime ptxas/JIT). Driver 13.x, B200 sm_100.

## OSS consulted (reference only — algorithm + license)

- `sglang/jit_kernel/csrc/elementwise/qknorm.cuh` — the per-head in-place q/k-norm
  contract (q `(N,Hq,D)`, k `(N,Hk,D)`, separate weights, unit-stride head_dim)
  and the dtype-cast placement. Apache-2.0 (SGLang, tip pinned env).
- FlashInfer `norm` — the fp32-reduction RMSNorm cast placement. Apache-2.0.

No third-party kernel source copied; the runtime kernel is our own source
(standard RMSNorm, Zhang & Sennrich 2019, applied per head). Per
`docs/library-source-fusion.md`. No `pip install`/upgrade; shared pinned env
untouched.

## Files committed (source / test / recipe / native surface only)

```
native/qknorm/{README.md,build.sh,include/omoe_qknorm.h,src/qknorm.cu,
              prebuilt/sm_100/{libomoe_qknorm.so,provenance.txt}}
omoe/backends/native_qknorm.py          # ctypes loader + torch adapter + enabled()
omoe/backends/sgl_jit_ops.py            # env-gated native branch at top of seam
tests/test_native_qknorm.py             # per-head oracle + linkage + in-place tests
recipes/qknorm-per-head-standalone-c-abi.md  (+ recipes/INDEX.md row)
```

Commit `ec1b38e`. **Not committed** (orchestrator-owned runtime artifacts, left
untracked): `RESULT.md`, `runs/**`, `docs/progress.jsonl`, `scratch/**`.
`git diff --cached --name-only` was verified source/test/recipe/native only.

## Rollback

`OMOE_QKNORM_NATIVE` OFF (default) → `enabled()` short-circuits before any dlopen
→ the seam uses the existing AOT/JIT qknorm, byte-unchanged. If the `.so` is
absent or the arch/ABI mismatches, the loader raises `NativeUnavailable` and the
seam falls through — the operator is a pure accelerator, never a correctness
dependency.

## VERDICT docstrings (per variant)

- `omoe/backends/native_qknorm.py` module docstring — VERDICT (ENABLE): durable
  substrate; env-gated OFF; oracle-judged; named consumer = next seam op / native
  decode table. Kept.
- `native/qknorm/src/qknorm.cu` header — self-developed correctness-first
  warp-per-head-row baseline; provenance (own source, OSS consulted for
  algorithm+license only). Kept.

## Cost

Start `.task-started` = 2026-07-24T14:42:03Z; finish ≈ 2026-07-24T15:25Z
(≈ 43 min wall, well under the 10h budget). Candidates: 1 (single native kernel,
oracle-correct on first build). Gate runs: 3 (flag-OFF baseline, flag-ON,
negative-control) + 3 benchmarks (default baseline, separate OFF, separate ON) +
guard + smoke (×3) + 9 per-op unit tests. No second operator; no auto-respawn.

TASK-DONE qwen3-b200-ne-qknorm-standalone
