---
slug: qwen3-b200-ne-p1-isolated-removal
verdict: ENABLE
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: true
regressions: none
metric_name: qwen3_bf16_c16_graph_decode_ms_per_tok
metric_before: 2.6771
metric_after: 2.6778
metric_direction: lower
sla_target:
metric_level: L1
cell: native-qwen3-b200-c16
gate_module: omoe.gate
precision: bf16
fp8_baseline_attr:
summary: Reproducible block harness proves the 4 AOT ops run tvm-ffi/nvcc/ninja-free, but the full c16 runtime provably still needs the toolchain at startup (flashinfer per-startup JIT + tvm-ffi module loader; un-AOT'd fused_qknorm_rope_store) — so the 373.2 MiB is NOT yet removable; harness+measurement merged as the named-consumer substrate.
---

# Phase-1 isolated-execution proof + measured toolchain removal (path_bringup)

**Named consumer of merged T1 (`qwen3-b200-ne-p1-aot-four-ops`).** T1 AOT-compiled
the four SGL JIT ops into a tvm-ffi-free `.so` (byte-identical, env-gated OFF) and
deferred the *runtime-level* isolation proof to this task. I built that proof
apparatus — a reproducible, committed **block harness** that blocks the
runtime-JIT toolchain (imports + PATH tools + subprocess exec + `.so` dlopen) — and
ran the qwen3-bf16-c16 runtime under it.

**Headline finding (honest, evidence-backed):** the block harness is a durable
substrate and it *works* — the four AOT ops execute correctly with
`tvm-ffi`/`ninja`/`nvcc`/`nvvm`/`tileiras` **all blocked**. But the harness also
proved the win-bar is **not** achievable: the whole c16 runtime *provably still
needs the runtime-JIT toolchain at startup*, and not because of the four ops. The
dominant consumers are **flashinfer** (its module loader hard-imports `tvm_ffi`;
its non-AOT JIT ops — `silu_and_mul`, `rope` — shell `nvcc`/`ninja` on *every*
startup, warm cache included) and **omoe's own un-AOT'd `fused_qknorm_rope_store`**
batched-prefill kernel. The Phase-0 reachability inventory missed these because
JIT ops invoke `nvcc`/`ninja` as **subprocesses** (never a mapped `.so`) and load
via `tvm_ffi.load_module` — the exact "package-lock lies" trap the floor checklist
warns about. So the AOT of four ops is *necessary but far from sufficient*; the
373.2 MiB toolchain is **not removable** from the c16 deployment as-is.

Per the win-bar's own clause — *"If the c16 serve+gate cannot be shown under the
block harness, this is ENABLE/STOP, not WIN — do not claim a phase-SLA clear from
an import snapshot alone"* — this is **ENABLE**: I deliver the reproducible harness
+ covering test + serve-proof tool + the byte measurement, and a precise,
named-consumer map of what must be AOT'd next. No default-path change; all
guardrails green flag ON and OFF.

Cost: **74.8 min** wall (`.task-started` 2026-07-24T05:59:21Z). Candidates: **1**
coherent deliverable (the block harness). Gates: **2** full gate runs (OFF+ON) +
**2** negative-control runs + **3** serve-boot attempts + **1** four-ops isolated
proof + **1** flag-on closure inventory + covering-test (6 tests).

---

## 1. Baseline vs AOT-ON (shared env, default path — the guardrail)

Both flag states PASS; the four AOT ops are byte-identical, so AOT-ON is a no-op on
accuracy and decode (they are barely on the default decode path — see §4).

| check | AOT OFF (baseline) | AOT ON | bar |
|---|---|---|---|
| `omoe.gate 128` top-1 (stage 1) | **126/128 = 98.4%** PASS | **126/128 = 98.4%** PASS | ≥98% |
| gate stages 1/1b/1c/1d/probe/batched/prefix | all PASS | all PASS | all green |
| `omoe.gate 128 --negative-control` | **CONTROL PASS** | **CONTROL PASS** | convicts |
| TG@4096 graph-decode ms/tok | **2.6771** (min 2.6756 / max 2.6785, r5) | **2.6778** (+0.03%) | ≤1% vs 2.70 |
| TG@8192 graph-decode ms/tok | **2.8179** (min 2.8164 / max 2.8206, r5) | **2.8199** (+0.07%) | ≤1% |
| byte-identity `tests/test_sgl_jit_aot` (4 ops AOT==JIT) | — | **6 tests OK** (torch.equal) | bitwise |
| `omoe.smoke` (with harness files present) | **PASS** | — | PASS |

Evidence: `runs/<slug>/evidence/baseline-gate-128.txt`, `aot-on-gate-128.txt`,
`baseline-negctrl.txt`, `aot-on-negctrl.txt`, `baseline-bench-tg.json`,
`aot-on-bench-tg.json`, `byte-identity-test.txt`, `guard-smoke.txt`.

## 2. The block harness (committed, reproducible)

`scripts/aot_block_env.py` + `scripts/aot_block_site/sitecustomize.py`. Activated
in a fresh interpreter by putting `scripts/aot_block_site` on `PYTHONPATH` and
setting `OMOE_AOT_BLOCK=1` (`OMOE_AOT_BLOCK_TVMFFI=1` for full scope) — the
`sitecustomize` shim calls `install()` at startup, before anything imports the
toolchain. Non-destructive: mutates only this process's `sys.meta_path` /
`os.environ["PATH"]` / audit hooks; installs/uninstalls nothing; never touches the
shared conda env.

What it blocks:
1. **imports** — a front-of-`meta_path` finder raises `ImportError` for `ninja`
   (and, in full scope, `tvm_ffi`) and for any `sgl_kernel_jit_*` runtime-JIT
   module;
2. **PATH tools** — `nvcc`/`ninja`/`cicc` shadowed by failing stubs prepended to
   `PATH` (we shadow, never delete a dir, so subprocess `python` still resolves);
3. **subprocess exec** — an audit hook raises if anything execs
   `nvcc`/`ninja`/`cicc` by absolute path (this is what caught flashinfer);
4. **the JIT `.so`** — `TVM_FFI_CACHE_DIR` repointed at an empty dir; a
   `ctypes.dlopen` audit hook refuses `libnvvm`/`tileiras`/`sgl_kernel_jit_`
   (and, full scope, `libtvm_ffi`). The AOT `.so` (`libomoe_sgl_jit_aot.so`,
   loaded by torch not ctypes) is untouched.

Two scopes: **build-only** (365 MiB build toolchain; keeps `apache-tvm-ffi`) and
**full** (+`tvm_ffi`, 373.2 MiB).

**Covering test** `tests/test_aot_block_env.py` (6 tests, all PASS) asserts the
blocks fire through the real `sitecustomize` activation: `ninja` blocked in both
scopes, `tvm_ffi` blocked in full scope, `nvcc`/`ninja` resolve to the shadow
stub, the runtime-JIT `load_jit` fails *loudly* under full scope, and
`sgl_jit_aot.enabled()` is True (AOT active) under both scopes. Module self-check:
`python scripts/aot_block_env.py --self-check` → `AOT-BLOCK-ENV SELF-CHECK PASS`.

## 3. Serve proof — the isolated-execution results

`scripts/aot_serve_proof.py` boots `omoe.serve_openai` (qwen3, c16) under the
harness with `OMOE_SGL_JIT_AOT=1`, polls `/health`, drives 16 concurrent distinct
`/v1/completions` + a "capital of France→Paris" probe, and snapshots the server's
`/proc/<pid>/maps`.

### 3a. POSITIVE — the four AOT ops run fully isolated (achieved)
`runs/<slug>/evidence/four-ops-under-full-block.txt` — under the **full** block
(`tvm_ffi`+`ninja`+`nvcc`+`nvvm`+`tileiras` all blocked), all four AOT ops execute
on the real c16 shapes:

```
aot_enabled: true
tvm_ffi_in_modules: false
libomoe_sgl_jit_aot_mapped: true
libtvm_ffi_mapped: false   libnvvm_mapped: false   tileiras_mapped: false   sgl_kernel_jit_mapped: false
RESULT: PASS — four ops ran with tvm-ffi/nvcc/ninja all blocked
```

This confirms T1's tvm-ffi-free claim at runtime, under a committed harness. `VERDICT
(PASS)`: the four SGL ops' AOT path needs none of the runtime-JIT toolchain.

### 3b. NEGATIVE — the whole c16 runtime does NOT start under the block (the finding)
`serve-proof-full.json` / `serve-full.stderr.log` (full scope, default backends).
The CuTe-DSL SwiGLU (`dg_swiglu`) fell back gracefully as designed
(`dg_swiglu unavailable, falling back to unfused MLP: BlockedByHarness: tvm_ffi`),
then the batched-prefill graph capture **hard-crashed**:

```
omoe/model.py:1561 forward_prefill_batched
  omoe/backends/sgl_fused_qknorm_rope_store.py:88 apply_qknorm_rope_store
    omoe/backends/sgl_jit_runtime.py:191 load_jit
      from tvm_ffi.cpp import load_inline
        -> BlockedByHarness: import of 'tvm_ffi' is blocked
```

`sgl_fused_qknorm_rope_store` is a **fifth** SGL JIT op (fused qk-norm+RoPE+KV-store,
repo kernel `omoe/kernels/qknorm_rope_store/…`) that **T1 did not AOT-compile**; the
c16 batched prefill JIT-builds it via `tvm_ffi.cpp.load_inline` → `ninja`/`nvcc`.

`serve-proof-build-only.json` (build-only scope, MLP+qk routed off the fusions):
crashes earlier at `flashinfer.silu_and_mul` → `get_cuda_version()` →
`subprocess([nvcc,"--version"])` (the decode MLP JIT), and then at
`flashinfer.rope.apply_rope_pos_ids` → the same `nvcc` path.

### 3c. Why no config serves under the block while meeting decode≤1%
The blockers, mapped by iterated routing (each an independent runtime-JIT consumer):

| # | consumer | where | needs | routable? |
|---|---|---|---|---|
| 1 | `flashinfer.silu_and_mul` (decode MLP, default `ANE_MLP_BACKEND=flashinfer-swiglu`) | `forward_static*` | `nvcc`+`ninja` every startup (non-AOT `JitSpec`); loads via `tvm_ffi` | `ANE_MLP_BACKEND=torch` (decode **+0.84%/+0.78%**, within 1%) |
| 2 | `sgl_fused_qknorm_rope_store` (batched prefill) | `forward_prefill_batched` | `tvm_ffi.cpp.load_inline`→`ninja`/`nvcc` | `ANE_BP_SGL_QK_FUSE=0` → separate AOT qknorm+rope_store |
| 3 | `flashinfer.rope` (`flashinfer_qk`, qk `separate` path) | decode/prefill | `nvcc` (non-AOT `JitSpec`) | only `rope_backend=reference` (torch, slow) |
| 4 | **flashinfer itself** (attention `BatchDecode`/`BatchPrefill`) | every c16 step | **`import flashinfer` ⇒ `tvm_ffi`** (`libtvm_ffi.so` dlopen) | **not routable** — only torch SDPA, which blows decode≤1% |

Blocker #4 is fatal for the win-bar (which explicitly requires **tvm-ffi blocked**):
`import flashinfer` itself loads `libtvm_ffi.so`, and flashinfer provides the c16
attention with no fast non-flashinfer alternative. Probe: under full scope,
`import flashinfer` → `BlockedByHarness: import of 'tvm_ffi' is blocked`; under
build-only, the flashinfer decode wrapper builds fine (attention is prebuilt,
loads via `tvm_ffi`, no `nvcc`) — i.e. attention needs `tvm_ffi` but not `nvcc`.

## 4. Byte measurement + closure corroboration

From the merged Phase-0 inventory (`runs/qwen3-b200-ne-p0-inventory-clean/closure-inventory.json`)
and my flag-ON re-run (`runs/<slug>/evidence/closure-inventory-flagon.json`):

| member | version | bytes | MiB | class | removable-after-4ops-AOT (claimed) | **actually needed at c16 startup** |
|---|---|---:|---:|---|:--:|:--:|
| nvidia-nvvm | 13.2.78 | 146,867,298 | 140.1 | build-only | yes | via nvcc subprocess (flashinfer JIT) |
| nvidia-cuda-nvcc | 13.2.78 | 140,562,423 | 134.1 | build-only | yes | **yes** (flashinfer silu/rope JIT `--version`+build) |
| nvidia-cuda-tileiras | 13.2.78 | 94,754,072 | 90.4 | build-only | yes | via nvcc |
| apache-tvm-ffi | 0.1.11 | 8,758,866 | 8.35 | startup-only | yes | **yes** (flashinfer loader + fused_qknorm_rope_store + CUTLASS) |
| ninja | 1.13.0 | 400,770 | 0.4 | build-only | yes | **yes** (flashinfer/`load_inline` build) |
| cuda-toolkit | 13.0.2 | 9,942 | 0.0 | build-only | yes | — |
| cuda-python | 13.3.1 | 18,775 | 0.0 | startup-only | yes | — |
| **seam total** | | **391,372,146** | **373.2** | | claimed removable | **NOT removable as-is** |

- Non-weight installed: **8.7661 GiB** (9,412,547,029 B). Seam = **4.158%** of it.
- **Weight bytes (separate): 8,044,982,000 B (8.045 GB).**
- Build-only subset = **364.9 MiB** (382,594,505 B); `apache-tvm-ffi` = **8.35 MiB**.

**WIN rests on the phase-SLA clause, not the ≥5%-bytes clause (4.16% < 5%) — and the
phase-SLA is NOT cleared** (§3). **CUTLASS/tvm-ffi determination:** the flag-ON
closure inventory's *own evidence* corroborates the block-harness finding rather
than the "removable" label:
- `reachable_python_modules`: `tvm_ffi` is imported at **boot**, `in_closure: True`
  — *even with `OMOE_SGL_JIT_AOT=1`*; `cutlass` at boot `in_closure: False`.
- `shared_libraries`: **`libtvm_ffi.so` is MAPPED** in the flag-ON decode process
  (alongside `libtvm_ffi_testing.so`, `core.abi3.so`).
- `ninja` is *not* imported as a module — which is exactly why the reachability
  probe classed it "build-only"; the harness caught it invoked as a **subprocess**.

So `apache-tvm-ffi`'s `removable_after_aot: true` in the seam is a **classifier
assumption** ("startup-only ⇒ bypassable after AOT"), which the mapped
`libtvm_ffi.so` and the block-harness serve crash **falsify** for the c16 runtime.
The real runtime consumer of `tvm_ffi` is not (only) the dev-only CUTLASS DSL — it
is **flashinfer's module loader** (`JitSpec.load == tvm_ffi.load_module`, used even
for AOT flashinfer modules) plus omoe's un-AOT'd `fused_qknorm_rope_store`.

## 5. default-ON decision

**default OFF, no default-path change.** Flipping `OMOE_SGL_JIT_AOT` on for the c16
profile would not enable any byte removal (the toolchain stays needed by flashinfer
+ the 5th op), so there is no payoff to justify a default flip, and the graceful
JIT fallback + zero-risk kill switch are preserved. The harness/serve-proof are
inert unless `OMOE_AOT_BLOCK` is set. Guardrails reproduce within 1% both states
(§1).

## 6. Files committed (source/test/recipe/harness only) + rollback

```
scripts/aot_block_env.py               # the block harness (imports/PATH/subprocess/.so)
scripts/aot_block_site/sitecustomize.py# startup shim (PYTHONPATH + OMOE_AOT_BLOCK)
scripts/aot_serve_proof.py             # serve-under-harness proof driver
tests/test_aot_block_env.py            # covering test (6 tests)
recipes/isolated-block-harness-reveals-jit-subprocess-deps.md   # transferable lesson
recipes/INDEX.md                       # + one row
```
No edits to model/kernel/oracle/gate/harness or the AOT `.so`. **Rollback:** delete
the five new files and revert the one `recipes/INDEX.md` row — the tree and default
path are byte-identical to base (`594bc03`). `RESULT.md` and `runs/**` are
untracked.

## 7. VERDICT docstrings (per variant)

- **`aot_block_env` / `aot_serve_proof` (ENABLE):** durable, reusable
  isolated-execution substrate. It correctly blocks the runtime-JIT toolchain and
  *proved the four AOT ops run toolchain-free* (§3a). No default-path change; gate
  PASS both flag states; smoke PASS. Merges as the named-consumer substrate for the
  remaining AOT work.
- **"c16 runtime serves with the toolchain blocked" (STOP / falsified):** the
  runtime *provably* needs the blocked toolchain at startup — `nvcc`/`ninja` via
  flashinfer's per-startup JIT (`silu_and_mul`, `rope`), `tvm_ffi` via flashinfer's
  module loader and omoe's un-AOT'd `fused_qknorm_rope_store`. Residual bytes: the
  full **373.2 MiB stays** (plus flashinfer's own cubin/JIT footprint). **What
  would reopen it:** AOT-compile / prebake the remaining runtime-JIT ops —
  (i) omoe `fused_qknorm_rope_store` (same tvm-ffi-free `torch.ops` recipe as T1);
  (ii) flashinfer `silu_and_mul`+`rope` (or ship flashinfer AOT ops + set
  `FLASHINFER_DISABLE_JIT` with a bundled cache); (iii) a **tvm-ffi-free flashinfer
  module loader** (its `JitSpec.load` hard-calls `tvm_ffi.load_module` even for AOT
  modules — the single largest blocker). With those, re-run
  `scripts/aot_serve_proof.py --scope full` to close the phase-SLA.

## 8. Reproduce

```
# baseline / AOT-on guardrails
python -m omoe.gate 128; python -m omoe.gate 128 --negative-control
python -m omoe.bench_pp_tg --arch qwen3 --model $ANE_MODEL_DIR --tg-only --depths 4096,8192 --n-gen 128 --repeats 5 --json
# block harness
python scripts/aot_block_env.py --self-check
python -m unittest tests.test_aot_block_env -v
# serve proof (both fail by design — the finding)
python scripts/aot_serve_proof.py --scope full      --out /tmp/f.json --server-log /tmp/f.log
python scripts/aot_serve_proof.py --scope build-only --out /tmp/b.json --server-log /tmp/b.log
```

TASK-DONE qwen3-b200-ne-p1-isolated-removal
