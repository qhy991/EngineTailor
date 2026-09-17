---
slug: walloss05-thor-phase0-cutlass46-fp8-gemm
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: e2e_action_chunk_ms
metric_before: 616.4517650031485
metric_after: 616.4517650031485
metric_direction: lower
sla_target:
metric_level: L2
cell: 15
gate_module: omoe.gate_walloss
precision: bf16
fp8_baseline_attr:
recipe_outcomes: prefill-fp8-board-crippled-by-absent-tip-kernels-and-deepgemm-footgun=HELD;prefill-fp8-triton-fused-act-quant=HELD;header-jit-source-fusion=HELD
direction_id: thor-cutlass46-fp8-source
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: CUTLASS v4.6.1 emitted native SM110 UTCQMMA, but both exact full operators were 2.188-2.189x slower than BF16 and projected negative recovery, so the ordered protocol stopped before model integration.
direction_evidence: RESULT.md
direction_reopen_trigger: Reopen when a single-kernel scaled epilogue or producer-fused quantization makes the complete exact M32 K1024 N4096 consumer faster than BF16 by enough to project at least 1 ms role recovery.
summary: Native SM110a CUTLASS FP8 was proven and retained, but the exact Wall-OSS M32 consumer was 2.188x slower than BF16, forcing STOP before runtime integration.
---

# RESULT — Wall-OSS-0.5 Thor CUTLASS v4.6.1 FP8

## Terminal verdict

**STOP / TESTED_STOP / MEASURED_STOP.** CUTLASS v4.6.1 did prove the
previously missing backend fact: the packaged `sm_110a` artifact contains
native FP8 `UTCQMMA` instructions. That was necessary but not sufficient.

On the first real Wall-OSS action `gate_up` bucket, the best prequantized
CUTLASS path was already slower than BF16 (`0.028512` versus `0.024240 ms`).
The complete dynamic-FP8 operator was `0.053040 ms`, or `2.188x` the BF16
latency, and projected a `21.516 ms` regression over the independently measured
`18.109191 ms` role. The other bounded configuration reached the same
conclusion.

The TASK requires STOP before model integration when the full operator is not
faster. Consequently:

- `fp8_cutlass46` was not registered in
  `omoe.walloss_runtime.CANDIDATE_VARIANTS`;
- no action module was replaced in the product runtime;
- no layer-mask fallback, candidate gate, or paired model A/B was legal;
- the accepted `fused_rmsnorm` default remains unchanged;
- the headline L2 metric is therefore the fresh accepted-path baseline,
  `616.451765 -> 616.451765 ms`.

`gate: PASS` above is the final green qualification of the unchanged accepted
BF16 tip, following the established measured-STOP convention. It is not a
claim that the unregistered FP8 composition passed the task-configured
candidate gate. No FP8 path is being accepted or shipped.

## Five-step decision record

### 1. Memory

I read the task contract, `PHILOSOPHY.md`, the campaign OBJECTIVE and PLAN, the
manager's native-FP8 replan, the archived role profile and Triton STOP, the
existing FP8 backend, Wall-OSS candidate runtime, vendored AOT patterns,
relevant experience, and all three declared recipes before selecting a
configuration.

| Item | SHA-256 / identity |
|---|---|
| compiled task contract | `9f73dff2c1e6a3eb42b5bc977c08fbc7039995b290ce2b2f2ba1898af8b8b607` |
| TASK | `1844e16e6600e298ed97912a8207b99da35863c33c99af6f24ecf9667324c208` |
| philosophy | `d9f93df407dac5c5d27b7c1fb312a9b0ce557b52fa9b49cbdafaabe6955c83ad` |
| manager native-FP8 replan | `989e8149f561d9a85b6f9fcc1edb000e3847d870d504d9839d8f9dab07b1ee68` |
| archived role-profile RESULT | `9946de153ddcacb9facead85455b36248556ea4f936239b0885e467afe221492` |
| archived Triton RESULT | `15dc616fad343a0f68279cf8ec268d5e55a3661a1832a2682182e2d89ea6e9b0` |
| task base | `37e57e98f44203a8a3f428e5b2b3ed6300d04105` |
| worker commit | `bf7ef3c620be955bea906b745e2912cb9924e5d5` |

The prior independent profile measured `43.470123 ms` of action projections
eligible in principle for FP8 (`7.122556%` of its `610.316370 ms` accepted
denominator), including `18.109191 ms` over 360 calls to action expert
`gate_up_proj` at exact `M=32, K=1024, N=4096`.

All task Python, smoke, CUDA, compile, disassembly, model, and GPU work ran as
UID/GID 1000 in `ane-walloss05-thor-runtime`, with the prescribed worktree,
model, Wall-X, HOME, PYTHONPATH, TMPDIR, and leased
`CUDA_VISIBLE_DEVICES=0`. The qualified container interpreter was required by
the TASK's fixed boundary; the shared portable venv lacks the pinned
`flash_attn` runtime. Nothing in the venv, image, overlays, checkpoint,
Wall-X checkout, or staged CUTLASS checkout was mutated. Every compile,
disassembly, and GPU/model command held the shared Thor lock. Quiet `pmon`
receipts show no foreign compute before each board, gate, or control.

### 2. Evidence

The fresh accepted `fused_rmsnorm` denominator used the exact task workload,
two warmups, five synchronized measurements, TF32 off, and finite
`(1,32,26)` float32 output:

| Samples (ms) | Median | Min | Max |
|---|---:|---:|---:|
| `613.313084, 618.457407, 616.451765, 620.267900, 615.872324` | `616.451765` | `613.313084` | `620.267900` |

The one permitted stock probe used `_scaled_mm` with scalar unit scales,
FP32 output, explicit FP32 row-by-output-channel scaling, and one BF16
rounding. It executed on SM110 but was rejected:

| Path | Median (10 warmups, 50 samples) | Relative to BF16 | Cosine | rel-L2 |
|---|---:|---:|---:|---:|
| BF16 linear | `0.024496 ms` | `1.000x` | — | — |
| stock scalar-scale full candidate | `0.078512 ms` | `3.205x` slower | `0.999300718` | `0.037403714` |

The stock API did not directly express the required row-by-output-channel
scale product at FP32 accumulation precision; preserving that algebra required
the explicit post-matmul work included above. The speed failure was decisive,
so it was not wrapped under another name and no stock `_scaled_mm`
implementation was retried.

### 3. Hypothesis

A CUTLASS v4.6.1 dense E4M3 `GemmUniversal`, compiled specifically for
`sm_110a` through the supported SM100 collective builder, could issue native
Thor FP8 tensor instructions. A one-SM tile suited to low M might then beat the
exact BF16 GEMM even after a same-stream CUDA epilogue applied FP32 per-row and
per-output-channel scales, optional BF16 bias, and a single BF16 rounding.

The bounded portfolio contained exactly two configurations:

| Name | Tile | Cluster | Schedule |
|---|---|---|---|
| `m64n128k64_c1` | `64x128x64` | `1x1x1` | `KernelScheduleAuto`, TMA warp-specialized, 1SM |
| `m64n256k64_c1` | `64x256x64` | `1x1x1` | `KernelScheduleAuto`, TMA warp-specialized, 1SM |

Weight quantization was outside the hot path. The full timing included the
existing one-pass `fp8_gemm.quantize_act`, E4M3 GEMM, FP32 scale epilogue,
optional bias support, output allocation, and BF16 conversion. Integration
required both a faster full operator and at least `1.0 ms` conservative
projected recovery.

### 4. Try

The clean staged CUTLASS checkout was verified at
`e05f953a5b3d38adc240df2ff928e0421c2abba3`. Its tree was clean, and the
required anchors were:

| Source anchor | SHA-256 |
|---|---|
| `LICENSE.txt` | `ad1513ca983da737a6843364ad19e8424a56d860736c2da773b8c5be527e1475` |
| `include/cutlass/arch/config.h` | `1baf70cb9b5c0feba43b78e5791f0befca0a38de0806e15f66ef1c46d95cb6e9` |
| `include/cute/arch/config.hpp` | `47dbe891dabdbfda797e4c1efc5cbdfbd84975eed1be5cf6ce606a7af545458a` |
| example 70 FP8 source | `198825780dbd3597260c5e880f7e2dd8a9b9fbae03a01f0c16ca166b2d8b9948` |

The build used CUDA `13.0.88`, Torch
`2.9.0a0+50eac811a6.nv25.09`, C++20, optimization and line info, Torch ABI 1,
and exactly `compute_110a,code=sm_110a`. Runtime imports only Torch and the
Python standard library, verifies the architecture, shape/dtype/config
contract and artifact hash, then loads the prebuilt `.so`; it never consults
the temporary CUTLASS checkout or compiler.

The first wrapper compile exposed that the manager-staged sparse checkout
omits optional `cutlass/util/packed_stride.hpp`. No device kernel or legal
configuration was instantiated in that attempt. I replaced the optional
helper with the equivalent CUTLASS-defined packed strides, re-ran smoke, and
then compiled the same pre-registered two configurations. This was a bounded
source-plumbing correction, not a third kernel candidate. The final compile
log is preserved and both kernels have zero stack and spills.

The real-model probe captured
`model.layers.0.moe.experts.1.gate_up_proj`: actual BF16 activation
`(32,1024)`, actual BF16 weight `(4096,1024)`, no bias, ten calls in the
official inference, and official output `(1,32,26)`. The actual weight was
quantized once outside timing. Each path used ten warmups and 50 individually
synchronized CUDA-event samples.

| Config | Registers / barriers | Prequantized | Full dynamic FP8 | BF16 / full | Projected role recovery |
|---|---:|---:|---:|---:|---:|
| `m64n128k64_c1` | `77 / 7` | `0.030368 ms` | `0.053072 ms` | `0.456738x` | `-21.539777 ms` |
| `m64n256k64_c1` | `80 / 7` | `0.028512 ms` | `0.053040 ms` | `0.457014x` | `-21.515871 ms` |
| BF16 | — | — | `0.024240 ms` | `1.000000x` | — |

Both CUTLASS kernels and the scale epilogue report zero stack, spill stores,
spill loads, and local memory. `cuobjdump` reports 1,024 bytes of static shared
memory for each function. The separate scale/bias epilogue uses 24 registers
and no barriers.

Both FP8 configurations produced the same finite real-bucket diagnostic:
cosine `0.999954820`, relative L2 `0.009711071`, and max absolute error
`0.1875` versus BF16. This clears the standalone cosine floor, but no model
composition survived to the distinct candidate-versus-`fused_rmsnorm`
ship check.

### 5. Judge

The final prebuilt artifact is 986,576 bytes with SHA-256
`7660239b91ae42d485ae89c56e339907700e497c7e12824b09b4068d9c6f5bd6`;
its manifest SHA-256 is
`b3e751c9b1f8f4946283be9cad4dc77c16a56bd4c047c04c4a3e6a1f1a06c0b9`.
The extracted cubin SHA-256 is
`ddcb219b178694ff03827bfac1c5f9cdd1ec09f918a8ca34b2e674017b2fec1d`.

Both `cuobjdump` and `nvdisasm` identify `sm_110a` and show four static
`UTCQMMA` instruction sites—two in each retained configuration. The final
`cuobjdump` SASS SHA-256 is
`9140229f210ecda7c9ba535eb2456b282e3119d35f402eaecd122edf29be8c4d`;
the final `nvdisasm` text SHA-256 is
`15d848458c2047167a3b6a4c418f3c310d7d79b7cee870e295c1aaeffe1a4065`.
Native FP8 codegen is therefore proven.

The timed artifact had SHA-256
`14a1274bf542d4ef07268d3e78ca0cc75c6133fd8d12ed79f8a462ea5d688bc0`.
After final Python verdicts and README provenance were added, the build was
re-run so the manifest's source hashes describe the committed sources. The
only SASS diff between the timed and final artifacts is nvcc's anonymous
namespace decimal tag in one function name; after normalizing that tag, both
complete SASS files have identical SHA-256
`07a59c153dda0e0005e8497c017b036aaba8cf77310630a1b20dff56664c6c56`.
The focused CUDA suite loaded and exercised the final hash.

The performance admission condition failed before model integration. Native
FP8 did not rescue this low-M consumer: even with activation prequantized, the
best CUTLASS body plus FP32 scale epilogue was `17.6%` slower than BF16; the
complete operator was `118.8%` slower. The conservative projection is not
merely below `+1.0 ms`, but negative by more than the role's entire BF16 share.

## Acceptance and regression results

| Check | Result |
|---|---|
| focused module suite | **PASS**, `8 passed` on SM110 |
| artifact fail-closed, shape/dtype, scale algebra, bias, finite, diagnostics, restoration | **PASS** |
| final repository smoke | **SMOKE PASS** |
| final oracle guard after commit | **PASS** |
| accepted-tip faithful gate | **GATE PASS** |
| oracle self-consistency | exact; normalized/action max delta `0` |
| accepted `fused_rmsnorm` vs oracle | rel-L2 `7.023949e-04`, cosine `0.999999821`, max abs `1.542449e-03`, finite `(1,32,26)` |
| negative control | **CONTROL PASS**; broken rel-L2 `2.171872e-01`, cosine `0.978222787`, max abs `3.774543e-01` |
| default/runtime change | none |

The focused tests cover manifest source hashes and artifact tamper rejection,
exact config/shape/dtype/device contracts, row-by-output scale equivalence,
optional bias, finite output, BF16 numerical diagnostics for both
configurations, exact 36-site matching, and fully restoring install/rollback.

Raw receipts remain uncommitted under `evidence/`: the baseline JSON, stock
probe, all 50-sample exact-shape measurements, build/check logs, source pins,
final manifest/resources, both disassemblers, normalized rebuild equivalence,
GPU censuses, focused tests, smokes, guard, faithful gate, and negative
control.

## Variant disposition

Both attempts remain named in `CONFIGS`, each with a final
`VERDICT — REJECTED / MEASURED_STOP` recording exact timing, projection,
registers, spills, and native-instruction mechanism.
`CutlassFP8Linear` and the exact 36-site prepare/install/restore context remain
runnable behind the vendor module for future re-scoring, while no product
runtime dispatch reaches them. The class verdict records the deciding
full-operator and role-projection numbers.

The new transferable ANTI recipe
`sm110-cutlass-fp8-aot` captures the mechanism: native FP8 SASS is necessary
but cannot substitute for exact full-consumer timing at low M. A future run
must first make the prequantized consumer competitive, then include dynamic
quantization and scale/bias epilogue costs.

## Declared recipe outcomes

| Declared recipe | Outcome | Concrete effect on this task |
|---|---|---|
| `prefill-fp8-board-crippled-by-absent-tip-kernels-and-deepgemm-footgun` | `HELD` | Backend qualification was load-bearing. The stock path was measured once and rejected; the pinned source route was proven directly instead of falling through to absent or unsuitable packages. |
| `prefill-fp8-triton-fused-act-quant` | `HELD` | The existing one-pass per-row `quantize_act` was reused, and its cost was included in every complete-operator sample. |
| `header-jit-source-fusion` | `HELD` | The legal BSD header source was pinned and deepened into a reproducible AOT `.so` plus fail-closed manifest, without touching site-packages or adding a runtime compiler dependency. |

## Delivery

Worker commit `bf7ef3c620be955bea906b745e2912cb9924e5d5` contains only the
allowed vendor source/license/build recipe/prebuilt artifact/manifest, focused
tests, and the mechanistic recipe plus index. `RESULT.md`, dispatch files,
raw evidence, and `runs/**` remain uncommitted as required. No oracle, gate,
benchmark, profiler, task contract, control plane, Wall-X source, dependency,
container image, overlay, checkpoint, default, attention path, or unrelated
projection changed.

TASK-DONE walloss05-thor-phase0-cutlass46-fp8-gemm
