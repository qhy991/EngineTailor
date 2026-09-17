---
slug: qwen3-b200-ne-p1-build-only-removal
verdict: ENABLE
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: true
regressions: none
metric_name: qwen3_bf16_c16_graph_decode_ms_per_tok
metric_before: 2.6680
metric_after: 2.6609
metric_direction: lower
sla_target:
metric_level: L1
cell: native-qwen3-b200-c16
gate_module: omoe.gate
precision: bf16
fp8_baseline_attr:
summary: The qwen3-4b-b200 c16 runtime now boots and serves the OpenAI workload with the CUDA build toolchain (nvcc/ninja/nvvm/tileiras, 364.9 MiB) blocked and ZERO per-startup nvcc/ninja — via a byte-identical FlashInfer prebuilt-.so loader + routing the 5th SGL op to the AOT'd separate path; gate/control/decode green within 1%; tvm-ffi (8.35 MiB) retained so this is the build-only seam (4.07% <5%), not the full phase-SLA.
---

# Phase-1 build-only toolchain removal (no per-startup nvcc/ninja)

**Consumes merged T2** (`qwen3-b200-ne-p1-isolated-removal`: the block harness +
serve-proof + blocker map). T2 proved the four AOT ops run tvm-ffi/nvcc/ninja-free
but the *runtime* still nvcc-JIT-compiled at startup via **flashinfer** (silu, rope)
and an un-AOT'd **5th** SGL op. This task removes that per-startup nvcc/ninja need —
the ~365 MiB build toolchain, 98% of the seam — and makes
`python scripts/aot_serve_proof.py --scope build-only` **PASS**. It does **not**
remove the last 8.35 MiB `apache-tvm-ffi` (flashinfer's module loader); that is a
separate full-scope task. Expected class **ENABLE** — durable substrate, byte
removal 4.07% (<5%), phase-SLA (tvm-ffi-free) not cleared → **not a WIN**.

Cost: **136.8 min** wall (`.task-started` 2026-07-24T07:52:49Z), <<8h budget.
Candidates: **1** coherent deliverable (FlashInfer prebuilt-.so loader + 5th-op
route). Gates/proofs: **2** full gate (baseline + routed) + **2** negative-control
+ **1** enumeration gate + **3** `--scope build-only` serve-proofs (warm-cache,
vendored, committed-final) + **2** decode bench (baseline + routed) + **1** qk-fuse
batched-prefill A/B (2 shapes) + **6** covering-test cases.

---

## 1. Baseline vs routed (shared env; the guardrail) — same-session, idle GPU

Routed profile = the c16 build-only routes ON: `OMOE_FLASHINFER_NO_JIT=1`
(FlashInfer prebuilt-.so loader), `ANE_BP_SGL_QK_FUSE=0` (5th op → AOT'd separate
qknorm+rope_store), `OMOE_SGL_JIT_AOT=1`. All loads are byte-identical, so routed
== baseline within noise.

| check | baseline (default) | routed (c16 build-only) | bar |
|---|---|---|---|
| `omoe.gate 128` stage-1 top-1 | **126/128 = 98.4%** PASS | **126/128 = 98.4%** PASS | ≥98% |
| gate stages 1–8 (distinct B16/B64, batched-prefill, qk-toggle, Paris, prefix) | all PASS | all PASS (98.6/99.5/99.0/99.5%, Paris ✓) | all green |
| `omoe.gate 128 --negative-control` | **CONTROL PASS** | **CONTROL PASS** (top-1 19/128=14.8%) | convicts |
| TG@4096 graph-decode ms/tok (r5) | **2.6680** (min 2.6672/max 2.6687) | **2.6609** (**−0.27%**) | ≤1% |
| TG@8192 graph-decode ms/tok (r5) | **2.8118** (min 2.8104/max 2.8168) | **2.7850** (**−0.95%**) | ≤1% |
| `omoe.smoke` | PASS | PASS | PASS |

Both routed decode depths are within the 1% guardrail (marginally faster =
measurement noise; the FlashInfer `.so` and the AOT SGL ops are byte-identical to
the JIT path). Evidence: `runs/<slug>/evidence/{baseline,routed}-{gate-128,negctrl}.txt`,
`{baseline,routed}-bench-tg.json`.

> **Measurement note:** the very first baseline bench read 7.0/6.3 ms/tok with
> inverted/loose variance — transient contention on the shared box (see the
> repeated EXPERIENCE "measurement trap"). A clean idle re-measure gave the true
> 2.668/2.812, matching T2's 2.677/2.818. The contended run is preserved as
> `baseline-bench-tg.CONTENDED.json`; all A/B numbers above are clean-idle.

## 2. `--scope build-only` serve proof — the deliverable (PASS)

`python scripts/aot_serve_proof.py --scope build-only` boots `omoe.serve_openai`
(qwen3, c16, capacity 16, max-len 2048, pad_bucket 2.0) under the T2 block harness
(nvcc/ninja/nvvm/tileiras + the JIT `.so` blocked; `tvm_ffi` allowed), drives 16
concurrent distinct completions + a Paris probe, and snapshots the server maps.
**Ran 3× → SERVE-PROOF PASS every time** (warm-cache, vendored-bundle, and the
committed-tree final @ `3bfbc07`):

```
health.mode = cbatch   capacity = 16   pad_max_ratio = 2.0   batched_prefill = True
n_ok = 16/16           paris = True     swiglu_fell_back = False
checks: all_requests_ok ✓ health_cbatch ✓ paris ✓ aot_so_mapped ✓ jit_op_so_absent ✓
        libnvvm_absent ✓ tileiras_absent ✓ no_blocked_import_errors ✓ zero_jit_compiled ✓
maps: libomoe_sgl_jit_aot MAPPED | libnvvm absent | tileiras absent | sgl_kernel_jit_ absent
      libtvm_ffi MAPPED (expected; allowed under build-only) | libnvrtc MAPPED (allowed)
```

`swiglu_fell_back=False` ⇒ the DeepGEMM CuTe-DSL SwiGLU stayed active (tvm_ffi
allowed, compiles via NVRTC which is not part of the blocked build seam).
`no_blocked_import_errors` + `zero_jit_compiled` ⇒ **no nvcc/ninja subprocess and
no JIT `.so` built** during boot+serve. Evidence:
`runs/<slug>/evidence/serve-build-only-final.{json,log}` (+ `-vendored`, warm).

## 3. FlashInfer no-nvcc-JIT loader (blockers #1 silu, #3 rope, + #4 attention n/a)

**Mechanism.** FlashInfer's silu/rope are runtime-JIT `JitSpec`s. Its
`build_and_load()` runs `build()` → `write_ninja()` (`nvcc --version`) +
`run_ninja` (execs `ninja`) **unconditionally when the module is not `is_aot` —
even with a warm `.so` cache** (ninja no-ops the up-to-date build, but the
subprocess is what a build-only deploy blocks; this is the subprocess-not-.so trap
T2 found). The `is_aot` branch instead does `tvm_ffi.load_module(<name>.so)` (a
plain dlopen) and skips `build()` entirely.

`omoe/backends/flashinfer_no_jit.py` (env-gated `OMOE_FLASHINFER_NO_JIT=1`, default
**OFF**, wired into `omoe/model.py`) therefore:
1. repoints `flashinfer.jit.env.FLASHINFER_AOT_DIR` at a prebuilt-`.so` bundle
   (priority: `OMOE_FLASHINFER_AOT_DIR` → vendored `vendor/flashinfer_aot/<ver>/<arch>`
   → the warm `FLASHINFER_JIT_DIR`). `jit/env.py` documents overriding this var as
   the sanctioned AOT hook, and `JitSpec.aot_path` reads it dynamically, so `is_aot`
   flips True for every module present. **No nvcc/ninja.**
2. forces `FLASHINFER_DISABLE_JIT=1` so any module *not* in the bundle fails loudly
   (`MissingJITCacheError`) instead of shelling nvcc.

The loaded `.so` is **byte-identical** to what the JIT branch would dlopen after
building → decode/prefill numerics and ms/tok unchanged (§1).

**Enumerated module set** (traced `JitSpec.build_and_load` across full `gate 128` +
the c16 serve): the qwen3-bf16 c16 path loads **only `silu_and_mul` + `rope`, both
`is_aot=True`** (loaded prebuilt, 0 builds). Blocker **#4** (flashinfer attention)
does **not** apply under build-only: c16 decode/prefill attention uses fa4/SDPA (not
a FlashInfer JIT module), and `tvm_ffi` is allowed anyway. `flashinfer.norm` is
never loaded either (c16 uses the SGL AOT residual norms). Evidence:
`runs/<slug>/evidence/flashinfer-modules-{serve-path,server,server-vendored}.json`.

> `flashinfer-jit-cache` (the intended upstream AOT bundle the TASK cited as
> installed) is **NOT installed** in the pinned env — `has_flashinfer_jit_cache()`
> is False, `flashinfer-cubin` 0.6.12 IS. So `FLASHINFER_AOT_DIR` defaults to a
> non-existent dir and `FLASHINFER_DISABLE_JIT` alone would break every op. This
> task's vendored bundle stands in for the missing package (ambiguity resolved).

**Vendored bundle (`vendor/flashinfer_aot/0.6.12/100a/`, tracked):** `rope/rope.so`
(1.64 MiB) + `silu_and_mul/silu_and_mul.so` (74 KiB), copied **byte-identical**
(sha256 in `manifest.json`) from the pinned env's warm JIT cache. The committed
serve-proof confirms the server resolved `aot_dir` to this vendored dir, so the
proof is reproducible without the user cache. `scripts/flashinfer_prewarm.py
--collect vendor/flashinfer_aot` regenerates it.

## 4. 5th op (blocker #2): route, not AOT — `ANE_BP_SGL_QK_FUSE=0`

`sgl_fused_qknorm_rope_store` (the fused single-kernel qk-norm+RoPE+KV-store) is the
un-AOT'd 5th op; it JIT-builds via `tvm_ffi.cpp.load_inline` → ninja/nvcc on first
batched-prefill call. **Decision: route it off** (`ANE_BP_SGL_QK_FUSE=0`) rather
than AOT it. Why: with the fuse off, `forward_prefill_batched` falls back to the
**already-AOT'd (merged T1)** separate `fused_inplace_qknorm` + `apply_rope_inplace_with_kvcache`
(both compiled combos in `libomoe_sgl_jit_aot.so`; served via `torch.ops`, no
tvm-ffi/nvcc). Routing reuses proven, toolchain-free substrate; AOT-ing a 6th
kernel would add surface for no build-only benefit. The 5th op's own module is
lazy — importing it compiles nothing (asserted by the covering test); with the
kill switch off it is never called, so `load_inline` never fires (serve-proof:
`sgl_kernel_jit_` absent, zero JIT compiled).

**Batched-prefill impact** (same-session median-of-5×9, idle GPU, `scratch/ab_qk_fuse.py`,
`OMOE_SGL_JIT_AOT=1`): routing the fuse **off** (my path) vs the single fused kernel:

| shape | fused single (on) | separate/AOT (routed off) | Δ of routing off |
|---|---|---|---|
| B16×512 batched prefill | 49.112 ms | **50.583 ms** | **+1.47 ms / +2.99%** |
| B16×128 batched prefill | 12.920 ms | **12.805 ms** | **−0.115 ms / −0.90%** |

So the build-only route gives up the fuse's ~3% batched-prefill win at longer T
(neutral/faster at short T). This is **batched prefill only** — the gated decode
metric (§1) is unaffected. Evidence: `runs/<slug>/evidence/qkfuse-ab-B16x{512,128}.txt`.

## 5. MLP/rope routing (blockers #1, #3): handled by the loader, no route change

Because the FlashInfer loader (§3) makes silu (decode+prefill MLP) and rope load
prebuilt with no nvcc, **no MLP/rope backend switch was needed** — the byte-identical
default kept decode within 1% for free (better than the TASK's fallback
`ANE_MLP_BACKEND=torch` at +0.8%). The prebuilt-.so path is strictly preferred to a
slower backend swap. Kill switch: `OMOE_FLASHINFER_NO_JIT=0` (default) restores the
stock JIT path.

## 6. Byte measurement (removable build toolchain)

From the merged Phase-0 inventory
(`runs/qwen3-b200-ne-p0-inventory-clean/closure-inventory.json`, `totals` +
`removal_seam.members`), corroborated by the build-only serve maps (§2):

| member | version | bytes | MiB | removed by this task? | corroboration under build-only serve |
|---|---|---:|---:|:--:|---|
| nvidia-nvvm | 13.2.78 | 146,867,298 | 140.06 | **yes** | `libnvvm` **absent** (not mapped) |
| nvidia-cuda-nvcc | 13.2.78 | 140,562,423 | 134.05 | **yes** | no `nvcc` subprocess (no BlockedByHarness) |
| nvidia-cuda-tileiras | 13.2.78 | 94,754,072 | 90.36 | **yes** | `tileiras` **absent** |
| ninja | 1.13.0 | 400,770 | 0.38 | **yes** | not imported, not invoked |
| cuda-toolkit | 13.0.2 | 9,942 | 0.01 | **yes** | — |
| **build-only removable** | | **382,594,505** | **364.87** | **yes** | + `sgl_kernel_jit_` absent, zero JIT compiled |
| apache-tvm-ffi | 0.1.11 | 8,758,866 | 8.35 | **NO — retained** | `libtvm_ffi` **MAPPED** (loader) |

- **Removable now: 382,594,505 B = 364.87 MiB = 4.07%** of the 8.7661 GiB
  (9,412,547,029 B) non-weight installed footprint. **Weight bytes are separate:
  8,044,982,000 B.**
- Full seam (build-only + tvm-ffi + cuda-python) = 391,372,146 B = 373.2 MiB =
  **4.158%** — the ~4.16% the TASK cites. Of it, **apache-tvm-ffi 8.35 MiB (0.093%)
  is RETAINED**: `import flashinfer` and the AOT `torch.ops` loader still map
  `libtvm_ffi.so` under build-only.
- **4.07% < 5% and the full phase-SLA (tvm-ffi-free) is NOT cleared → NOT a WIN.**

## 7. What a full-scope closure needs (reopens the phase-SLA)

To remove the residual 8.35 MiB tvm-ffi and pass `--scope full`: a **tvm-ffi-free
FlashInfer module loader** (its `JitSpec.load`/AOT branch hard-calls
`tvm_ffi.load_module`; the four-op recipe's self-contained `torch.ops` loader
already shows the pattern — own `TVMFFIEnvGetStream`, `-Wl,-Bsymbolic`, no
`-ltvm_ffi`) applied to the prebuilt flashinfer `.so`, **plus** confirming the
DeepGEMM CuTe-DSL path (or routing it off) does not re-pull tvm-ffi. That is the
named separate full-scope task; this task deliberately did not attempt it (budget).

## 8. Files committed (source/test/recipe/harness/vendored only) + rollback

```
omoe/backends/flashinfer_no_jit.py                     # the no-nvcc-JIT loader shim (env-gated, default OFF)
omoe/model.py                                          # +12 lines: guarded install() after the flashinfer import
scripts/aot_serve_proof.py                             # --scope build-only applies the c16 profile (setdefault) + records routes
scripts/flashinfer_prewarm.py                          # regenerate the vendored bundle
tests/test_flashinfer_no_jit.py                        # covering test (6 cases)
vendor/flashinfer_aot/{manifest.json,README.md,0.6.12/100a/{rope,silu_and_mul}/*.so}   # vendored prebuilt bundle
recipes/flashinfer-prebuilt-so-aot-dir-no-nvcc.md      # transferable mechanism
recipes/INDEX.md                                       # +1 row
.gitignore                                             # +1 line: !vendor/flashinfer_aot/
```
Commit `3bfbc07` (verified boundary-clean: no `runs/`, `RESULT.md`, or
`progress.jsonl`). **Rollback:** `git revert 3bfbc07` (or delete the new files +
revert the 3 edits) — default path is byte-identical to base `812e1ef` (the shim is
a strict no-op unless `OMOE_FLASHINFER_NO_JIT=1`). `RESULT.md` + `runs/**` untracked.

Consulted recipes: **isolated-block-harness-reveals-jit-subprocess-deps** (HELD — the
warm-cache-still-runs-ninja trap was exactly the blocker), **aot-header-jit-ops-tvm-ffi-free-load**
(HELD — the AOT separate path served the 5th op toolchain-free), **closure-inventory-reachability-probe**
(HELD — build-only class bytes). New: **flashinfer-prebuilt-so-aot-dir-no-nvcc**.

## 9. VERDICT docstrings (per variant)

- **`flashinfer_no_jit` loader (ENABLE, default-OFF):** repoint `FLASHINFER_AOT_DIR`
  → prebuilt `.so` + `FLASHINFER_DISABLE_JIT=1`; silu/rope take `is_aot` (dlopen),
  no nvcc/ninja. Byte-identical (decode −0.27%/−0.95%, within 1%); serve-proof PASS;
  smoke+gate+control PASS. Durable substrate that makes the 365 MiB build-toolchain
  removal executable. Kill switch: `OMOE_FLASHINFER_NO_JIT=0`.
- **5th-op route `ANE_BP_SGL_QK_FUSE=0` (MERGED-as-route):** batched prefill →
  already-AOT'd separate qknorm+rope_store; avoids the un-AOT'd `load_inline`. Costs
  +2.99% B16×512 / −0.90% B16×128 batched prefill (decode unaffected). The fuse
  remains default-ON off the build-only profile.
- **build-only serve isolation (ACHIEVED):** c16 serves with nvcc/ninja/nvvm/tileiras
  blocked; 365 MiB not-invoked/not-mapped. **tvm-ffi (8.35 MiB) STILL required** →
  build-only seam cleared, full phase-SLA not (reopens per §7).

## 10. Reproduce

```
# baseline / routed guardrails (idle GPU)
python -m omoe.gate 128 ; python -m omoe.gate 128 --negative-control
python -m omoe.bench_pp_tg --arch qwen3 --model $ANE_MODEL_DIR --tg-only --depths 4096,8192 --n-gen 128 --repeats 5 --json
OMOE_SGL_JIT_AOT=1 OMOE_FLASHINFER_NO_JIT=1 ANE_BP_SGL_QK_FUSE=0 python -m omoe.gate 128   # routed
# the deliverable
python scripts/aot_serve_proof.py --scope build-only --out /tmp/b.json --server-log /tmp/b.log   # -> SERVE-PROOF PASS
python -m unittest tests.test_flashinfer_no_jit tests.test_aot_block_env
```

TASK-DONE qwen3-b200-ne-p1-build-only-removal
