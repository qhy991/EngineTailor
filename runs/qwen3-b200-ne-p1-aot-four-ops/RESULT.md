---
slug: qwen3-b200-ne-p1-aot-four-ops
verdict: ENABLE
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: true
regressions: none
metric_name: qwen3_bf16_c16_graph_decode_ms_per_tok
metric_before: 2.70
metric_after: 2.70
metric_direction: lower
sla_target:
metric_level: L1
cell: native-qwen3-b200-c16
gate_module: omoe.gate
precision: bf16
fp8_baseline_attr:
summary: AOT-compiled the four SGL JIT ops into one self-contained tvm-ffi-free .so, env-gated OMOE_SGL_JIT_AOT (default OFF), byte-identical to JIT, gate PASS both flag states, no default-path regression.
---

# Phase-1 AOT bring-up of the four SGL JIT ops — ENABLE

**Durable direction (one sentence):** it makes the Phase-1 runtime-JIT-toolchain
removal *executable* — the four ops now run from a build-time `.so` loaded with
`torch.ops.load_library` (torch only), byte-identical to the JIT kernels, so the
named consumer task T2 can block/uninstall `tvm-ffi`/`ninja`/`nvcc` in an isolated
runtime without touching kernel math or the default path.

Contract resolved from `.task-contract.json` (no ambiguities): metric
`qwen3_bf16_c16_graph_decode_ms_per_tok` (lower), gate `python -m omoe.gate 128`,
benchmark `omoe.bench_pp_tg --tg-only --depths 4096,8192 --n-gen 128 --repeats 5`,
correctness bar = **per-op tensor byte-identity** (not a statistical threshold).

## Decision protocol

1. **MEMORY** — `recipes/INDEX.md`: consulted
   [`closure-inventory-reachability-probe`](recipes/closure-inventory-reachability-probe.md)
   (names this exact seam + Phase-1 AOT consumer — HELD, reused its probe idea) and
   [`header-jit-source-fusion`](recipes/header-jit-source-fusion.md) (vendor
   header-JIT sources rather than black-box — HELD, informed the vendoring surface).
   No ANTI/REJECTED entry for AOT/build-load. EXPERIENCE.md had no prior AOT attempt.
2. **EVIDENCE** — the merged Phase-0 inventory
   (`runs/qwen3-b200-ne-p0-inventory-clean/closure-inventory.md`) names the removal
   seam: `sgl_jit_runtime.load_jit` compiles the four ops via `tvm_ffi.cpp.load_inline`
   (shells `ninja`+`nvcc`); even the prebuilt branch `from tvm_ffi import load_module`.
   Confirmed by disassembly: the JIT `.so` `DT_NEEDED libtvm_ffi.so` and imports the C
   symbols `TVMFFIEnvGetStream` (hot path — CUDA stream) + `TVMFFIGetTypeInfo` +
   error helpers; on the success path only `TVMFFIEnvGetStream` runs.
3. **HYPOTHESIS** — *AOT-compile the four ops for sm_100 at build time and load them at
   runtime through a torch.ops custom-op binding whose `.so` defines its own
   `TVMFFIEnvGetStream` (→ torch current stream) and links no `-ltvm_ffi`; then the AOT
   path executes the four ops with outputs bitwise-identical to JIT while importing/
   mapping none of tvm_ffi/ninja/nvcc.* Falsifiable by `torch.equal` and by the
   import/`.so`-map snapshot.
4. **TRY** — implemented; `omoe.smoke` PASS after every edit; kept one variant.
5. **JUDGE** — **ENABLE (MERGED substrate)**. Gate PASS both flag states, byte-identical,
   no default regression, one named consumer (T2). Not a WIN: the WIN bar needs the
   isolated BLOCKED-toolchain runtime with measured removed bytes, which is T2 (see
   *Honest scope* below). No STOP: a tvm-ffi-free byte-identical binding was achieved.

## Variant (VERDICT docstrings live in-source)

`vendor/sgl_jit_aot/{aot_shims.cu, op_*.cu}` + `omoe/backends/sgl_jit_aot.py`
(loader) + `omoe/backends/sgl_jit_ops.py` (env-gated dispatch). VERDICT ENABLE: same
`Kernel<...>::run` template instantiations as the JIT wrappers; only the marshaling
(at::Tensor→`tvm::ffi::TensorView` via a stack `DLTensor`) and the loader change.

## Correctness — per-op byte-identity (the bar for a mechanism change)

`tests/test_sgl_jit_aot.py` (`python -m unittest tests.test_sgl_jit_aot`) — **6/6 PASS**,
JIT vs AOT `torch.equal` on identical inputs across real c16 shapes
(hidden 2560, head_dim 128, 32 q-heads, 8 kv-heads, kv_size 1024):

| op | function | shapes (n) | outputs checked (torch.equal) | result |
|----|----------|-----------|-------------------------------|--------|
| fused_add_rmsnorm | `fused_add_rmsnorm` | 16, 128, 4096 | input, residual (in-place) | ✅ equal |
| qknorm | `fused_inplace_qknorm` | 16, 128 | q, k (in-place) | ✅ equal |
| rope | `apply_rope_inplace` | 16, 128 | q, k (in-place) | ✅ equal |
| rope+store | `apply_rope_inplace_with_kvcache` | 16, 128 | q, k, k_cache, v_cache | ✅ equal |
| store_cache | `store_cache` | 16, 128 | k_cache, v_cache (in-place) | ✅ equal |
| wrapper | `sgl_jit_ops` flag-ON dispatch | 64 | input, residual | ✅ equal |

## Gate / negative-control / decode — both flag states green

| judge | flag OFF (default) | flag ON (AOT) |
|-------|--------------------|---------------|
| gate 128 top-1 | **126/128 = 98.4%** (bar 98%) | **126/128 = 98.4%** |
| distinct-B16 / B64 / batched-prefill-B16 | 99.0 / 99.6 / 99.4% | 99.0 / 99.6 / 99.4% |
| qk-backend toggle (sgl-fused / separate) | PASS / PASS | PASS / PASS |
| "Paris" probe / batched-decode / prefix-cache | PASS / PASS / PASS | PASS / PASS / PASS |
| **GATE** | **PASS** | **PASS** |
| stage-5 graph decode ms/tok (median of 5) | **2.70** (min 2.69 / max 2.70) | **2.70** (min 2.69 / max 2.70) |
| negative control | **CONTROL PASS** | **CONTROL PASS** |

Evidence: `runs/<slug>/{baseline-gate-128.txt, baseline-negctrl.txt,
aot-off-gate-128-postedit.txt, aot-on-gate-128.txt, aot-on-negctrl.txt}`.

### Benchmark — TG@4k/8k, 5 repeats (guardrail: within 1%)

| depth | ms/tok flag OFF | ms/tok flag ON | Δ |
|------:|----------------:|---------------:|---:|
| 4096 | 2.6772 | 2.6789 | **+0.064%** |
| 8192 | 2.8191 | 2.8188 | **−0.010%** |

Both within the 1% guardrail (byte-identical kernels → decode differs only by
measurement noise). Evidence: `runs/<slug>/{baseline-bench-tg.json, aot-on-bench-tg.json}`.

## Startup-import proof (non-destructive; reuses the Phase-0 reachability idea)

`vendor/sgl_jit_aot/startup_import_probe.py` runs the four ops in a **fresh child
interpreter** (isolated four-ops seam, no model/CUTLASS import) and snapshots
`sys.modules` + `/proc/self/maps`:

| | BEFORE (JIT, flag=0) | AFTER (AOT, flag=1) |
|--|----------------------|---------------------|
| `tvm_ffi` python module imported | **yes** | **no** |
| mapped `.so` from the four ops | `libtvm_ffi.so`, `libtvm_ffi_testing.so`, `core.abi3.so`, `sgl_kernel_jit_fused_add_rmsnorm…so`, `…fused_rope…so`, `…kvcache…so`, `…qknorm…so` | **none** |
| omoe AOT `.so` mapped | — | `libomoe_sgl_jit_aot.so` (+ torch only) |
| blocked toolchain (tvm_ffi/ninja/nvcc/nvvm/tileiras) | present | **NONE** |

→ **STARTUP-IMPORT PROOF: PASS**. The AOT four-ops path imports/maps none of the
runtime-JIT toolchain. Evidence: `runs/<slug>/aot-import-proof.json` (+ `-jit-baseline.json`).

`.so` self-containment verified structurally: `objdump -p libomoe_sgl_jit_aot.so`
`DT_NEEDED` = {libtorch, libtorch_cpu, libc10, libc10_cuda, libcudart.so.13, libstdc++,
libgcc_s, libc} — **no `libtvm_ffi.so`**; `nm -D -u` = 0 undefined `TVMFFI*` symbols;
`TVMFFIEnvGetStream` defined locally (T).

### Honest scope (why ENABLE, not WIN)

The **full model boot** (`omoe.tools.closure_inventory`, flag OFF and ON, saved to
`runs/<slug>/closure-inventory-flag{off,on}.{json,md}`) still imports `apache-tvm-ffi`
at boot in **both** states — via the **CUTLASS DSL** (`nvidia_cutlass_dsl`), which is
`in_closure: False` (imported in the dev env, **not shipped** in the release closure).
So a model-level "tvm_ffi absent" claim cannot be shown non-destructively on this shared
pinned env. AOT of the four ops removes *their* dependence on the runtime-JIT toolchain
(proven by the isolated seam probe above; the build-only `ninja`/`nvcc`/`nvvm`/`tileiras`
= 365 MiB have no consumer once `load_jit` is never called). The remaining
`apache-tvm-ffi` (8.4 MiB, dev-only via CUTLASS) and the measured removed-bytes proof
require the isolated BLOCKED-toolchain runtime — the **named consumer task T2** — which
is where WIN is claimable. Per `win_bar`, ENABLE is the correct verdict here.

## Default-ON vs default-OFF decision

**Default-OFF** kill switch. Flag-ON is byte-identical and gate/control/decode are all
green (default-ON would be *permitted*), but this is packaging/mechanism infra ahead of
measured payoff: on the shared pinned env JIT and AOT are byte-identical with identical
decode, and the real payoff (toolchain removal from the startup closure) is realized only
in T2's isolated env. Default-OFF guarantees zero default-path risk and preserves the
exact JIT rollback seam; T2 flips it ON. Fallback is byte-for-byte the JIT path when the
flag is OFF, the prebuilt `.so` is absent, or a non-compiled (op, combo) is requested.

## AOT build recipe + provenance

`python vendor/sgl_jit_aot/build_aot.py` → `vendor/sgl_jit_aot/prebuilt/sm_100/`:

- **artifact**: `libomoe_sgl_jit_aot.so`, 513192 bytes,
  sha256 `1c1acf3e6a4d9403231fb2edf76e997eee622b686e0c9081566f214f166070f3`
- **source**: SGLang **0.5.15** `jit_kernel` `.cuh`, vendored under
  `vendor/sgl_jit_aot/src/` via `orchestrate.exporter.qualification._copy_sgl_jit_runtime`
  (LICENSE + csrc + include, per-file sha256 in `manifest.json`)
- **license**: Apache-2.0 (SGLang) — `vendor/sgl_jit_aot/src/LICENSE`
- **compile**: nvcc 13.2.78, `-gencode=arch=compute_100,code=sm_100 -DSGL_CUDA_ARCH=1000
  -std=c++20 -O3 --expt-relaxed-constexpr` (matches the JIT `build.ninja`), CXX11_ABI=1,
  torch 2.11.0+cu130; linked torch+cudart, **not** `-ltvm_ffi`; `-Wl,-Bsymbolic`
- **combos** (fixed c16, mirrors JIT cache keys): rmsnorm`<false,bf16>`,
  qknorm`<128,true,bf16>`, rope`<true,128,true,bf16>`, kvcache`<2048,true>`

## Files committed (source / test / recipe / vendored asset only)

`git diff --cached --name-only` before commit `e58b57b` — no `RESULT.md`, no `runs/`:

- `omoe/backends/sgl_jit_aot.py` (torch-only loader + dispatch)
- `omoe/backends/sgl_jit_ops.py` (env-gated dispatch, JIT fallback)
- `tests/test_sgl_jit_aot.py`
- `recipes/aot-header-jit-ops-tvm-ffi-free-load.md` + `recipes/INDEX.md`
- `vendor/sgl_jit_aot/**` (sources, per-op TUs, build_aot.py, startup_import_probe.py,
  prebuilt `.so` + manifest.json, LICENSE)
- `.gitignore` (track `vendor/sgl_jit_aot`, keep the derived DeepGEMM copy ignored)

**Rollback seam**: `OMOE_SGL_JIT_AOT` unset (default) OR prebuilt `.so` absent OR
uncompiled combo → byte-for-byte the current JIT path (`load_jit`).

## Cost / counts

- Wall: **~2.35 h** (`.task-started` 2026-07-24T03:12:59Z → 05:33Z), budget ≤ 8 h.
- Candidates: **1** coherent mechanism (AOT + tvm-ffi-free loader).
- Gate runs: **3** × `omoe.gate 128` (baseline, flag-ON, flag-OFF post-edit) + **2** ×
  negative-control; **2** × TG benchmark; **1** × byte-identity unittest (6 cases);
  **1** × isolated import proof; **2** × full closure_inventory (flag OFF/ON); smoke PASS
  after every edit.

TASK-DONE qwen3-b200-ne-p1-aot-four-ops
