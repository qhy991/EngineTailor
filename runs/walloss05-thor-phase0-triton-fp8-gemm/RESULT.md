---
slug: walloss05-thor-phase0-triton-fp8-gemm
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: e2e_action_chunk_ms
metric_before: 610.3489859960973
metric_after: 610.3489859960973
metric_direction: lower
sla_target:
metric_level: L2
cell: 15
gate_module: omoe.gate_walloss
precision: bf16
fp8_baseline_attr:
recipe_outcomes: prefill-fp8-board-crippled-by-absent-tip-kernels-and-deepgemm-footgun=HELD;prefill-fp8-triton-fused-act-quant=HELD;prefill-fp8-role-widen-unblocked-by-triton-actquant=DID_NOT_HOLD;prefill-fp8-role-layer-mask-razor-recovery=NOT_APPLICABLE;decode-body-fp8-layer-mask=NOT_APPLICABLE
direction_id: thor-fp8-first-path
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: "Pinned Triton 3.4 widened E4M3 operands to F16 before SM110 HMMA, and the best exact M32 K1024 N4096 full FP8 operator was 2.865x slower than BF16, so the ordered protocol stopped before model integration."
direction_evidence: RESULT.md
direction_reopen_trigger: "Reopen when an immutable Triton or repo-owned compiler path emits native SM110 FP8 MMA without E4M3-to-F16 widening and beats BF16 at exact M32 K1024 N4096 including activation quantization."
summary: "The repo-owned SM110 Triton backend was numerically sound but provenance- and performance-falsified at the first real action bucket; the accepted fused_rmsnorm tip remains unchanged."
---

# RESULT — Wall-OSS-0.5 Thor repo-owned Triton FP8 GEMM

## Terminal verdict

**STOP / TESTED_STOP / MEASURED_STOP.** The first real action `gate_up`
bucket faithfully falsified the registered direction before model integration.
All three allowed Triton configurations compiled for SM110 and produced finite,
high-cosine output, but none emitted native FP8 MMA and none beat the BF16
operator. The best complete FP8 hot path was `0.068912 ms` versus
`0.024048 ms` BF16: FP8 was `2.865x` slower and projects to a
`33.784546 ms` regression across the measured `18.109191 ms` role.

The TASK explicitly requires STOP before integration on either absent native
FP8 tensor-core codegen or a slower full operator. Consequently:

- `omoe.walloss_runtime.CANDIDATE_VARIANTS` was not changed;
- `ANE_WALLOSS_VARIANT=fp8_triton` was not registered or made default;
- no model-level FP8 candidate survived to paired A/B or candidate gate;
- the accepted `fused_rmsnorm` BF16 tip is unchanged, so the headline L2
  metric is `610.348986 -> 610.348986 ms`;
- the unchanged BF16 tip passed the faithful gate and its negative control.

`gate: PASS` in front matter is therefore the required green baseline
qualification for a measured STOP, not a claim that an unregistered FP8 model
composition passed.

## Five-step decision record

### 1. Memory

I read the machine contract first, then `PHILOSOPHY.md`, campaign
OBJECTIVE/PLAN, the manager SM110 backend audit, the prior Thor role profile and
its projection census, the existing FP8 quantization backend, Wall-OSS RMSNorm
swap pattern, relevant `EXPERIENCE.md` entries, and all five declared recipes.

| Item | Identity |
|---|---|
| task contract SHA-256 | `343b60ef39f5c761a5cf7b0623f7425ef623e54b51036b118f07af1f6dab0db6` |
| TASK SHA-256 | `8d673274673ddf30efa5ee8c9f1471f620a83e5edb8714cfb21828835109cb4e` |
| philosophy SHA-256 | `d9f93df407dac5c5d27b7c1fb312a9b0ce557b52fa9b49cbdafaabe6955c83ad` |
| manager backend audit SHA-256 | `9fee4d09ca973ebfba972abf7773a66d9f52422a6a7578104b34acdb005033fc` |
| prior role-profile RESULT SHA-256 | `9946de153ddcacb9facead85455b36248556ea4f936239b0885e467afe221492` |
| task base | `9957880f2a3c44af357b0225484f045c830ca07b` |
| worker commit | `ee8ce15b02bbe52d24893fd5df2b59e983e1b1e6` |

The prior independently measured headroom was `18.109191 ms` over 360 action
`gate_up` calls at exact `M=32, K=1024, N=4096`, inside
`43.470123 ms` total action projection work. The manager audit had already
excluded stock rowwise `_scaled_mm`/cuBLASLt and the image CUTLASS tree on
SM110, leaving pinned Triton 3.4 as the only legal backend hypothesis.

### 2. Evidence

All admitted Python, smoke, test, model, CUDA, compile, GPU census, and
disassembly commands ran as UID/GID `1000:1000` in
`ane-walloss05-thor-runtime`, with the exact worktree as Docker `--workdir`,
leased `CUDA_VISIBLE_DEVICES=0`, TF32 disabled, the prescribed environment,
and the shared Thor lock. Quiet `nvidia-smi pmon` receipts show no foreign
compute process before the baseline, probe, gate, or control.

An early command-boundary audit found that the container defaults to the
unrelated `/home/wwxq/Projects/users/wwxq/OMOE` working directory, which wins
over `PYTHONPATH` via `sys.path[0]`. Any exploratory output produced before
adding the exact Docker `--workdir` is excluded. Every number below comes from
the corrected worktree-bound rerun.

Fresh accepted-path baseline (`fused_rmsnorm`, two warmups, five synchronized
samples):

| Samples (ms) | Median | Min | Max |
|---|---:|---:|---:|
| `608.947722, 625.789522, 610.210612, 619.864537, 610.348986` | `610.348986` | `608.947722` | `625.789522` |

The artifact reports B=1, two 448x448 cameras, H=32, D=26, exactly ten flow
steps, output `(1,32,26)` float32 and finite, NVIDIA Thor SM110, Torch
`2.9.0a0+50eac811a6.nv25.09`, CUDA 13.0, Wall-X
`35831a3071ca837b10dcdd568aa9d0d2961a1546`, checkpoint
`b7dc23a82dbf70a65859c9fdd596703234597028`, and TF32 off.

### 3. Hypothesis

A small repo-owned Triton kernel could consume the existing per-row E4M3
activation quantization and one-time per-output-channel E4M3 weight
preparation, issue native SM110 FP8 tensor-core dot products, apply both FP32
scales plus optional bias in its epilogue, and beat BF16
`torch.nn.functional.linear` at the first real `M32 K1024 N4096` action
bucket. If so, its measured ratio against the `18.109191 ms` role would project
at least `1.0 ms` recovery and admit a temporary 36-site model swap.

This hypothesis had two independent falsifiers before integration:

1. compiled TTGIR/PTX/SASS must prove an explicit native SM110 FP8
   tensor-core MMA rather than scalar math or widened BF16/F16 MMA; and
2. Triton activation quantization plus FP8 GEMM, with weight prep excluded,
   must be faster than the real-weight BF16 operator.

### 4. Try

I added a CPU-import-safe, fail-closed module that:

- reuses `quantize_act` and `quantize_weight`;
- accepts only contiguous BF16 input flattening to `(32,1024)`;
- accepts only E4M3 `(32,1024)` activations and `(4096,1024)` weights with
  FP32 row/channel scales on one SM110 CUDA device;
- accumulates the Triton dot in FP32, applies row and output-channel scales and
  optional BF16 bias, and returns BF16;
- retains original BF16 modules and provides reversible preparation/install/
  restore helpers for exactly 36 action-expert `gate_up_proj` sites;
- keeps weight quantization outside the measured hot path and caches prepared
  swaps;
- retains all three bounded launch configurations with final `VERDICT`
  strings.

The real model probe captured
`model.layers.0.moe.experts.1.gate_up_proj`: actual BF16 activation
`(32,1024)`, actual BF16 weight `(4096,1024)`, no bias, ten invocations in one
official inference. Across 36 matching layers this is the prior census's 360
calls. Weight preparation cost `0.644615 ms` once and was excluded. Each
operator timing used ten warmups and 30 synchronized CUDA-event samples.

| Config | Tile | Warps / stages | FP8 full op median | BF16 / FP8 | Projected role recovery |
|---|---|---:|---:|---:|---:|
| `m32n128k128_w4_s3` | `32x128x128` | `4 / 3` | `0.068912 ms` | `0.348967x` | `-33.784546 ms` |
| `m32n256k64_w8_s4` | `32x256x64` | `8 / 4` | `0.069888 ms` | `0.344093x` | `-34.519514 ms` |
| `m32n64k128_w4_s4` | `32x64x128` | `4 / 4` | `0.069152 ms` | `0.347756x` | `-33.965273 ms` |

The shared BF16 median was `0.024048 ms`. The best FP8 diagnostic was finite,
cosine `0.999954820`, relative L2 `0.009711071`, and max absolute error
`0.1875`. It clears the task's standalone cosine floor but cannot compensate
for the provenance and speed failures.

Exactly three executable launch configurations were measured. A prior
constexpr plumbing correction occurred before an executable legal
configuration existed and did not expand the bounded portfolio.

### 5. Judge

All cubins identify `GPUTarget(backend='cuda', arch=110, warp_size=32)` and
were extracted from the just-compiled Triton objects, not a foreign cache.
Triton version was `3.4.0`; compiler and `libtriton` SHA-256 values were:

| Component | SHA-256 |
|---|---|
| `triton/compiler/compiler.py` | `63b9eee7d82feea9757d3582580583ea5c2e512baecd1c9ba2890a29dba0b9ae` |
| `_C/libtriton.so` | `ea1240b4e5f8f211ef194418fd3d5fe559dcd72dc7714017a8a588694bf69fe9` |

Compiled resource and instruction census:

| Config | Registers | Shared bytes | Spills | PTX E4M3→F16 | PTX F16 MMA | SASS HMMA |
|---|---:|---:|---:|---:|---:|---:|
| `m32n128k128_w4_s3` | 96 | 40,960 | 0 | 128 | 64 | 64 |
| `m32n256k64_w8_s4` | 96 | 55,296 | 0 | 64 | 32 | 32 |
| `m32n64k128_w4_s4` | 66 | 36,864 | 0 | 96 | 32 | 32 |

TTGIR retains `f8E4M3FN` loads but inserts `tt.fp_to_fp ... -> f16`. PTX then
emits `cvt.rn.f16x2.e4m3x2` followed by
`mma.sync...f16.f16.f32`; it emits zero FP8-operand MMA instructions. SASS
contains HMMA rather than scalar FFMA, proving tensor-core execution, but only
after the FP8 operands were widened. Thus advertised E4M3 type acceptance did
not become native FP8 tensor-core execution on this pinned SM110 compiler.

The primary cubin/PTX/disassembly hashes are:

| Artifact | SHA-256 |
|---|---|
| primary cubin | `77a7cb4089829a529a8b0ec889c3632a8cb78a8ee6ca572204c189ca348e975c` |
| primary PTX | `3c31d8e04883e7ec09128a9100a7359d470502008ef6564528cea6d480ef135d` |
| primary cuobjdump SASS | `9094b25fa44f99d464abff1aa73f7d495e6b715b96b28caaf79ddcbae017dc80` |
| primary nvdisasm SASS | `ace20bf7222d707ae15d20be2b747271399826e0571c2d36ce0453693b1d5585` |

The probe recorded the measured source hash before final verdict-only docstring
edits; the final committed module SHA-256 is
`0172fe49324d3f9dcf85be4913724e7dbb4d0125d7e4db370673d382e7e3caf4`.
Kernel semantics and the preserved compiled artifacts did not change.

Both admission conditions failed. The full FP8 operator is `2.865x` slower and
native FP8 MMA is absent. The conservative integration projection is far below
the required `+1.0 ms`, so the ordered protocol forbids the 36-site swap,
layer-mask fallback, exact candidate gate, and paired model benchmark.

## Acceptance and regression results

| Check | Result |
|---|---|
| focused module suite | **PASS**, `8 passed` on SM110, including all three CUDA configs |
| final repository smoke | **SMOKE PASS** |
| accepted-tip faithful gate | **GATE PASS** |
| oracle self-consistency | exact, normalized/action max delta `0` |
| accepted `fused_rmsnorm` vs oracle | rel-L2 `7.023949e-04`, cosine `0.999999821`, max abs `1.542449e-03`, shape `(1,32,26)`, finite |
| negative control | **CONTROL PASS**; broken rel-L2 `2.171872e-01`, cosine `0.978222787`, max abs `3.774543e-01` |
| default/runtime change | none |

Raw receipts are retained under `evidence/`, including the baseline JSON,
30-sample exact-shape JSON, TTIR/TTGIR/LLVM/PTX/cubin artifacts, both
disassemblers' SASS, resource/instruction summaries, final smoke, focused
tests, faithful gate, negative control, and quiet GPU censuses. The
orchestrator will archive them under this run.

## Variant disposition

The three tried launch candidates remain named in
`TRITON_FP8_CONFIGS`; each final verdict records exact-shape timing, resource
use, projection, codegen mechanism, and `REJECTED / MEASURED_STOP`.
`TritonFP8Linear` and its reversible swap helpers remain runnable for future
re-scoring but are unreachable from the product runtime. Its class verdict
states that integration stopped because Triton widened E4M3 to F16 and the
full operator was 2.86–2.91x slower.

No oracle, gate, benchmark, profiler, task contract, Wall-X source, dependency,
container image, overlay, checkpoint, default, graph, attention path, or
non-selected projection changed.

## Recipe outcomes

| Declared recipe | Outcome | Finding on Thor |
|---|---|---|
| `prefill-fp8-board-crippled-by-absent-tip-kernels-and-deepgemm-footgun` | `HELD` | DeepGEMM/sgl-kernel remain absent and backend qualification before role wiring was load-bearing; this task obeyed its explicit compiler/source audit instead of falling through to an unavailable backend. |
| `prefill-fp8-triton-fused-act-quant` | `HELD` | The existing one-pass Triton per-row activation quantizer was reused and included in every hot-path timing; quantization worked correctly, though it could not rescue the widened GEMM. |
| `prefill-fp8-role-widen-unblocked-by-triton-actquant` | `DID_NOT_HOLD` | Unlike high-M SM120, fused activation quantization did not make this low-M SM110 role viable: the compiler widened FP8 to F16 and the complete operator was slower than BF16. |
| `prefill-fp8-role-layer-mask-razor-recovery` | `NOT_APPLICABLE` | The candidate failed provenance/performance before integration, so no whole-role quality near-miss existed to justify a layer mask. |
| `decode-body-fp8-layer-mask` | `NOT_APPLICABLE` | This task targets M32 action prefill/projection work, not M1 decode, and no integrated composition reached a mask decision. |

The SM110-specific transferable lesson is that Triton E4M3 type acceptance is
not evidence of FP8 execution: inspect TTGIR for widening and PTX for the
actual MMA operand types before integrating. A committed recipe file was not
legal because the task contract names the three complete source edit paths and
does not include `recipes/`. This paragraph is the curation seed for the
manager to generalize after archive; no out-of-contract recipe edit was made.

## Delivery

The worker commit changes exactly:

- `omoe/ops/walloss_fp8.py`
- `tests/test_walloss_fp8.py`

`RESULT.md` and all raw evidence remain uncommitted/ignored as required. The
measured direction can reopen only when a pinned compiler path both emits
native SM110 FP8 MMA and wins the exact complete operator including activation
quantization; merely accepting E4M3 tensors is insufficient.

TASK-DONE walloss05-thor-phase0-triton-fp8-gemm
