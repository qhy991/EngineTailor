---
slug: qwen3-b200-ne-p0-inventory-clean
verdict: ENABLE
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: true
regressions: none
metric_name: qwen3_bf16_c16_graph_decode_ms_per_tok
metric_before: 2.69
metric_after: 2.69
metric_direction: lower
sla_target:
metric_level: L1
cell: native-qwen3-b200-c16
gate_module: omoe.gate
precision: bf16
fp8_baseline_attr:
summary: Re-landed the verified Phase-0 closure-inventory tool with clean commit hygiene (source/test/recipe only); gate 126/128=98.4%, decode 2.69 ms/tok unchanged, named removal seam = runtime-JIT toolchain 373.2 MiB (4.16% non-weight).
---

# Phase-0 closure inventory — clean-commit recovery

**Verdict: ENABLE** (`strategic_merge: true`, `default_on: false`). This task
**recovers** an already-verified Phase-0 deliverable (branch
`task/qwen3-b200-ne-p0-closure-inventory`, commits `ebae17a` tool+test /
`c27447c` recipe) whose independent verify was ALL GREEN but whose auto-merge was
blocked purely for commit hygiene — it had committed orchestrator-owned paths
(root `RESULT.md` + `runs/**`). Here the identical source is re-landed with the
correct hygiene: **only** `omoe/tools/**`, `tests/test_closure_inventory.py`, and
`recipes/**` are committed; `RESULT.md` and everything under
`runs/qwen3-b200-ne-p0-inventory-clean/` are left **untracked** for the
supervisor's archive step.

Why this is a durable direction (one sentence): it ships a gate-safe,
machine-readable reachability inventory that splits the deployment closure into
build-only / startup-only / steady-state and names exactly one removable
dependency group (the runtime-JIT toolchain, 373.2 MiB) with an
immediately-executable Phase-1 consumer (AOT-compile the four SGL JIT ops for
sm_100), turning "shrink the deploy footprint" from a guess into an executable
removal — with **no default model-path change**.

## Fixed target (from `.task-contract.json`)

- Model: **Qwen3-4B** at `/mnt/OS-oKqEXySb/models/Qwen3-4B` (`ANE_MODEL_DIR`).
- Hardware: **1× NVIDIA B200 sm_100**, CUDA 13.x; dispatch-pinned lease to
  **physical GPU 2** (`CUDA_VISIBLE_DEVICES=2`, corrected mid-session per the
  scheduler; GPU 2 confirmed free, foreign compute proc was on another GPU).
- Workload: OpenAI-compatible continuous batching, capacity/concurrency=16,
  max-len=2048, greedy temp=0, bounded-ratio pad bucket 2.0, distinct prompts; BF16.
- Env: conda `sglang`, torch 2.11.0+cu130. `scripts/probe_vendor_env.py --require`
  → **PASS** (all tip packages present, pinned; artifact under `runs/<slug>/vendor-env.md`).

## Decision protocol trace

1. **MEMORY** — this is `e2e.pipeline` / `deploy-footprint` op-class. Consulted
   `recipes/INDEX.md`: no prior ANTI/REJECTED on deploy-footprint reachability;
   the transferable method is exactly the recipe this task re-lands
   (`closure-inventory-reachability-probe`, WIN/method). No loser to skip.
2. **EVIDENCE** — the tool *is* the profiler: it reuses the release exporter's
   authoritative closure resolver (`orchestrate.exporter.qualification`) so the
   distribution set matches `receipt.json`, then traces reachability in a **clean
   child interpreter** (sys.modules phases + `/proc/self/maps` + CUDA-profiler
   launched kernels over the eager section). Measured wall/byte share is the top
   distributions table below.
3. **HYPOTHESIS** — (recovery) the verified source, re-run fresh on the pinned
   GPU, reproduces the recorded evidence within noise and remains gate-safe
   (additive ⇒ gate before==after). Falsifiable by any gate/control failure or
   >1% decode drift.
4. **TRY** — recovered the 4 source/test files verbatim from `ebae17a`, the
   recipe from `c27447c`, appended the single INDEX line to the *current* INDEX;
   smoke PASS after the edit; re-ran the full baseline + guard set.
5. **JUDGE** — ENABLE, merge-eligible. The inventory names a real removable
   dependency with a real executable seam; no bytes are removed *in this task*
   (measurement/tooling only), so **not** a WIN.

## Correctness gate (acceptance authority) — before == after

`python -m omoe.gate 128` on the pinned GPU, run at baseline (§2) and again as the
final guard (§3); byte-identical stage verdicts, identical decode:

| stage | result |
|---|---|
| [1] top-1 agreement | **126/128 = 98.4%** (bar 98%) PASS |
| [2] distinct-B16 | 507/512 = 99.0% PASS |
| [3] distinct-B64 | 2040/2048 = 99.6% PASS |
| [4] batched-prefill-B16-T128 | 509/512 = 99.4% PASS |
| [5] qk-backend toggle | sgl-fused 99.6% / separate 99.4% PASS |
| [6] Paris probe | "…capital of France? /no_think" → contains **"Paris"** PASS |
| [7] batched decode identical | PASS |
| [8] prefix cache | PASS |
| **stage-5 graph decode** | **2.69 ms/tok** median of 5 (baseline 2.69/2.69, guard 2.69/2.70), ~371–372 tok/s |

`GATE PASS` both runs. `python -m omoe.gate --negative-control` → **CONTROL PASS**
both runs (top-1 collapses to 14.8% and all four checks REJECTED, i.e. the gate
correctly convicts the deliberately-broken kernels).

## TG benchmark (declared `benchmark_command`, TG@4k/8k, 5 repeats)

`python -m omoe.bench_pp_tg --arch qwen3 --model … --tg-only --depths 4096,8192
--n-gen 128 --repeats 5 --json` (JSON at `runs/<slug>/bench-baseline.json`):

| depth | ms/tok (this run) | tok/s | min/max | prior committed baseline | drift |
|---|---|---|---|---|---|
| 4096 | **2.678** | 373.4 | 2.677 / 2.681 | 2.6785 | **−0.02%** |
| 8192 | **2.818** | 354.9 | 2.815 / 2.821 | 2.8211 | **−0.11%** |

Both depths reproduce the prior committed baseline within **0.11%** — well inside
the structural 1% guardrail. `regressions: none`.

## Inventory artifact

- JSON: `runs/qwen3-b200-ne-p0-inventory-clean/closure-inventory.json`
- Summary: `runs/qwen3-b200-ne-p0-inventory-clean/closure-inventory.md`
- `--self-check` → **SELF-CHECK PASS** (78 dists, 8.7661 GiB).
- `python -m unittest tests.test_closure_inventory` → **9/9 OK**.

**Totals:** 78 distributions in closure (79 roots); **non-weight installed
8.7661 GiB** (9,412,547,029 bytes); **weight bytes reported separately**
8,044,982,000 (7.492 GiB); JIT source 187,489 B; tvm-ffi cache 20.2 MiB total /
**1.92 MiB** c16 subset. Runtime probe available: True.

**Reachability split (installed bytes):**

| class | dists | MiB |
|---|---:|---:|
| build-only | 5 | 364.9 |
| startup-only | 33 | 1915.1 |
| steady-state | 27 | 6645.6 |
| unreached | 13 | 50.9 |
| absent-optional | 1 | 0.0 |

**Top distributions by installed bytes (abridged):**

| dist | version | MiB | class | license |
|---|---|---:|---|---|
| flashinfer-cubin | 0.6.12 | 1773.9 | startup-only | Apache-2.0 |
| sglang-kernel | 0.4.4 | 1731.5 | steady-state | Apache-2.0 |
| torch | 2.11.0 | 1084.2 | steady-state | BSD-3-Clause |
| triton | 3.6.0 | 638.1 | steady-state | MIT |
| nvidia-cublas | 13.1.0.3 | 569.5 | steady-state | NVIDIA-Proprietary |
| nvidia-cudnn-cu13 | 9.19.0.56 | 470.9 | steady-state | NVIDIA-Proprietary |
| nvidia-cuda-nvrtc | 13.0.88 | 217.5 | steady-state | NVIDIA-Proprietary |
| nvidia-nvvm | 13.2.78 | 140.1 | **build-only** | NVIDIA-Proprietary |
| nvidia-cuda-nvcc | 13.2.78 | 134.1 | **build-only** | NVIDIA-Proprietary |
| nvidia-cuda-tileiras | 13.2.78 | 90.4 | **build-only** | NVIDIA-Proprietary |

Top loaded `.so` (steady-state process): libcublasLt.so (716.9/516.5 MiB),
libcudnn_engines_precompiled.so (491.2), libtorch_cuda.so (435.0),
libtorch_cpu.so (430.3), libtriton.so (396.4), … (full list in the artifact).

## Named removal seam (the one removable dependency)

**runtime-JIT toolchain** = `apache-tvm-ffi` + `ninja` + CUDA
`nvcc`/`nvvm`/`tileiras` (+ `cuda-python`/`cuda-toolkit` shells).
`sgl_jit_runtime.load_jit` compiles the **four** SGL JIT ops (fused add-RMSNorm,
q/k norm, RoPE+KV store, KV store) at runtime via `tvm_ffi.cpp.load_inline`, which
shells out to `ninja`+`nvcc`. These distributions enter the deployment closure
*only to produce* the per-op `.so`; a prebuilt sm_100 cubin does not need them.

- **Recoverable installed bytes: 373.2 MiB** (391,372,146 B = **4.16%** of
  non-weight) + **1.92 MiB** c16 JIT cache.

| member | version | MiB | class | removable after AOT |
|---|---|---:|---|:--:|
| nvidia-nvvm | 13.2.78 | 140.1 | build-only | yes |
| nvidia-cuda-nvcc | 13.2.78 | 134.1 | build-only | yes |
| nvidia-cuda-tileiras | 13.2.78 | 90.4 | build-only | yes |
| apache-tvm-ffi | 0.1.11 | 8.4 | startup-only | yes |
| ninja | 1.13.0 | 0.4 | build-only | yes |
| cuda-python | 13.3.1 | 0.0 | startup-only | yes |
| cuda-toolkit | 13.0.2 | 0.0 | build-only | yes |
| nvidia-cuda-nvrtc | 13.0.88 | 217.5 | steady-state | **no** (honestly excluded) |
| nvidia-nvjitlink | 13.0.88 | 94.3 | steady-state | **no** (honestly excluded) |

The honest exclusion is the point: `nvrtc`/`nvjitlink` stay mapped in
`/proc/self/maps` through steady-state decode, so they are **not** counted as
recoverable even though they live in the same NVIDIA CUDA family.

**Executable Phase-1 seam / consumer.** Phase-1 `path_bringup`: AOT-compile the
four ops in `omoe.backends.sgl_jit_ops` for sm_100 at build time — reuse
`orchestrate.exporter.qualification._copy_sgl_jit_runtime` to stage
`csrc`+`include`+`LICENSE` with source hashes, bundle the cubin/`.so`, and make
`sgl_jit_runtime.load_jit` **load the prebuilt module by source-hash** instead of
calling `load_inline`. Acceptance for the Phase-1 removal: a clean runtime with
`ninja`/`nvcc`/`tvm-ffi` **BLOCKED** starts and serves, tensor output
byte-identical to the JIT kernels, gate 128 top-1 ≥98% + negative control PASS +
graph-decode within 1%.

## Files committed (source/test/recipe ONLY) + provenance

Recovered verbatim; the commit's changed-path set vs base
(`61a2f8c`) is a **subset of** `{omoe/tools/**, tests/test_closure_inventory.py,
recipes/**}`:

- `omoe/tools/__init__.py` — from `ebae17a`
- `omoe/tools/closure_inventory.py` — from `ebae17a` (module docstring carries the
  `VERDICT: ENABLE` block; measurement/tooling only, additive)
- `omoe/tools/closure_inventory.schema.json` — from `ebae17a`
- `tests/test_closure_inventory.py` — from `ebae17a` (9 tests)
- `recipes/closure-inventory-reachability-probe.md` — from `c27447c`
- `recipes/INDEX.md` — **+1 line** appended to the *current* INDEX (existing
  entries preserved), matching the entry `c27447c` added.

`RESULT.md` (this file) and all of `runs/qwen3-b200-ne-p0-inventory-clean/**` are
left **untracked** by design (the archive step collects them). Verified staged
set before commit contained no `RESULT.md` and no `runs/` path.

**Rollback:** additive — `git revert` the recovery commit (or delete the six
files); no default path, kernel, backend, oracle, gate, or harness is touched, so
the tree and all e2e numbers are unchanged.

**Source/license provenance:** all recovered files are repo-internal (omoe repo
license). The tool imports only repo-owned `orchestrate.exporter.*` and stdlib;
it installs nothing and edits no dependency. Tip env (unchanged, pinned): torch
2.11.0+cu130, flashinfer 0.6.12, deep_gemm 0.1.4, triton 3.6.0, sgl_kernel 0.4.4,
sglang 0.5.15, flash_attn.cute 0.0.0.

## VERDICT docstring (tool)

`omoe/tools/closure_inventory.py` module docstring:
> VERDICT: ENABLE. A gate-safe inventory that reuses the release exporter's
> closure resolution (so the distribution set matches `receipt.json`), adds
> per-distribution installed bytes + license + build/startup/steady class, and
> emits the exact removal seam (runtime-JIT toolchain) whose immediately-executable
> consumer is the Phase-1 AOT bring-up of the four SGL JIT ops. No latency delta
> by construction; its value is making the next removal executable.

## Accounting

- Cost: started `2026-07-24T01:57:53Z`; ~24 min wall to gate/guards done (budget
  ≤4h, well under).
- Candidate count: **1** (recovery of the single verified deliverable — no new lever).
- Gate count: **2** full `omoe.gate 128` runs (baseline + final guard), **2**
  `--negative-control` runs, **1** TG benchmark, **1** full inventory runtime
  probe, **1** self-check, **1** unittest (9/9).
- Ambiguities: none. `.task-contract.json` had no legacy-contract warning; all of
  target/benchmark/metric/repeats/gate resolved directly from it.

TASK-DONE qwen3-b200-ne-p0-inventory-clean
