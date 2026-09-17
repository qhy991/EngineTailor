---
slug: walloss05-thor-phase0-stock-scalar-fp8-highm
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: best_projected_e2e_recovery_ms
metric_before: 0.0
metric_after: 14.046335935592651
metric_direction: higher
sla_target: 1.0
metric_level: L2
cell: 15
gate_module: omoe.gate_walloss
precision: bf16
fp8_baseline_attr:
recipe_outcomes: prefill-fp8-board-crippled-by-absent-tip-kernels-and-deepgemm-footgun=HELD;prefill-fp8-role-widen-unblocked-by-triton-actquant=DID_NOT_HOLD;prefill-fp8-triton-fused-act-quant=HELD
direction_id: thor-stock-scalar-fp8-highm
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: Prefix-down was the sole numerical and performance filter win at plus 14.046336 ms projected recovery, but exact native SM110 FP8 proof was unavailable under the immutable UID and container, so no scope met the full qualification bar.
direction_evidence: RESULT.md
direction_reopen_trigger: An owner-qualified immutable profiler surface must expose either exact nvjet instruction counters or the exact runtime cubin SASS for prefix-down; only then may that one scope be nominated for a separate consumer task.
summary: Stock scalar-scale FP8 won the raw prefix-down filter but lacked mandatory exact native-FP8 proof, while the other seven reached scopes lost, so this archive-only census stops without integration.
---

# RESULT — Wall-OSS-0.5 Thor stock scalar-scale FP8 high-M census

## Terminal verdict

**STOP / TESTED_STOP / MEASURED_STOP.** The exact read-only census completed
all eight reached prefix and vision geometries with one actual-tensor capture,
the required 10 warmups and 50 synchronized samples per side, and an exact
stock-dispatch receipt for every scope.

One raw operator result was materially positive. Prefix `down_proj` at
`M606 K11008 N2048` measured `0.772560 ms` BF16 versus `0.382384 ms` for the
complete scalar-scale FP8 operator (`2.020377x` BF16/FP8), with cosine
`0.999716401`; across its exact 36 calls this projects `+14.046336 ms`.

It is not a task qualifier. The TASK additionally requires proof that the
exact stock kernel executes native SM110 FP8 tensor instructions rather than
widening its E4M3 operands. The actual-tensor Kineto trace identifies
`nvjet_qqsss_256x128_128x5_2x1_2cta_v_bz_TNT`, but:

- Nsight Compute 2025.3.1 is denied performance-counter access for the
  mandated UID/GID 1000 (`ERR_NVGPUCTRPERM`);
- CUDA-GDB 13.0 cannot load `libcudadebugger.so.1` in the immutable container;
- the exact runtime `nvjet` function is absent from the static SM110
  cuBLASLt fatbin function table, so unrelated tensor instructions in that
  library cannot prove this dispatch.

Kernel naming and E4M3 API inputs are not substituted for instruction proof.
Therefore prefix-down is disqualified, no scope clears the complete bar, and
no later consumer is nominated by this worker. The positive `metric_after`
front-matter value is the TASK's measured primary metric before the mandatory
native-proof razor; `win_bar_met` remains false.

The accepted `ANE_WALLOSS_VARIANT=fused_rmsnorm` runtime was never changed.
Its configured faithful gate and negative control both pass.

## Five-step decision protocol

### 1. Memory

Before measurement I read `.task-contract.json`, `TASK.md`, `PHILOSOPHY.md`,
the campaign OBJECTIVE and complete PLAN, the manager's
`phase0-stock-scalar-highm-next.md`, the archived role-profile and low/high-M
CUTLASS results, `omoe/backends/fp8_gemm.py`, `recipes/INDEX.md`, and all three
declared recipes.

That memory fixed the experiment:

- custom CUTLASS was already closed at low and sampled high M;
- stock rowwise-scaled `_scaled_mm` is unsupported on SM110;
- scalar-unit-scale `_scaled_mm` is a distinct stock dispatch that executed
  at M32 but had never been measured at these eight reached high-M shapes;
- stage ceilings of `109.520736 ms` and `68.168505 ms` are not projection
  timings and were not used;
- only an exact-call per-scope projection is legal, and scopes may not be
  summed.

### 2. Evidence

All Python, smoke, model, CUDA, profiler, debugger, and binary-inspection work
ran as UID/GID 1000 in the existing
`ane-walloss05-thor-runtime` container
`cd7296279f9092223f664721ba6d9a5ebd891140a11635d101d3bfb66573cc75`,
image
`sha256:516624fe3cc4a36655cca1e0da66fbbe8fb165f4b53634fa196b7e2bac8faec5`.
The dispatch lease was exactly `CUDA_VISIBLE_DEVICES=0`. The runtime was Torch
`2.9.0a0+50eac811a6.nv25.09`, CUDA `13.0`, Triton `3.4.0`, NVIDIA Thor SM110,
with TF32 false for matmul and cuDNN.

Every GPU/model/profiler command held
`/mnt/users/wangxiaojian/shared/thor-gpu.lock`, device/inode
`66305:31487090`. The board also fail-closed by trying and failing to acquire a
second exclusive lock from inside the already-locked process. Quiet `pmon`
receipts before the board, native-proof attempts, gate, and control showed no
foreign compute process.

The one official frozen-workload inference:

| Property | Receipt |
|---|---|
| official inferences | exactly `1` |
| target hooks | `0 -> 8 -> 0`; each representative hit exactly once |
| output | finite `(1,32,26)` |
| modules | 1,291; before/after identity SHA `f7a3cd065eafb38fe7822d78940f6195df5f2b056c13dc6f65662add3f1c4182` |
| parameters | 1,061; identity/data/version SHA `92d7fc966afa9de1dd166340472a61a17ab253171a488a3d905942c2cf390808` before and after |
| target tensors | activation/weight/optional-bias byte hashes unchanged for all eight scopes |
| candidate lifetime | each weight quantized exactly once; candidate buffers released before the next scope |
| board self-audit | **PASS**, including shapes, calls, sample counts, formulas, identities, and profiler dispatches |

### 3. Hypothesis

The stock scalar-scale FP8 dispatch could select a materially better schedule
at a reached high-M geometry than it selected at M32. The strongest expected
case was a tall-K projection where reduced operand traffic and FP8 tensor math
could outweigh Triton activation quantization plus the separate FP32
row-by-output-channel scaling and BF16 conversion.

The falsifier was exact and pre-registered: a scope needed finite output,
cosine strictly above `0.999`, a complete operator faster than BF16, at least
`1.0 ms` exact-call projected recovery, and credible exact native-SM110 FP8
proof. Missing any one condition forces STOP.

### 4. Try

For each scope, and for no other implementation:

1. the existing `fp8_gemm.quantize_weight` produced one E4M3 weight plus FP32
   per-output-channel scale outside timing;
2. the complete hot path ran the existing one-pass Triton
   `fp8_gemm.quantize_act`;
3. stock `torch._scaled_mm` consumed E4M3 operands with scalar unit FP32
   `scale_a`/`scale_b` and returned FP32;
4. ordinary Torch operations explicitly applied the FP32 row/channel scale
   product, optional FP32 bias, all hot allocations, and exactly one final BF16
   conversion.

`torch.nn.functional.linear` on the same actual tensors was the BF16 side.
After ten warmups per side, 50 CUDA-event samples were collected in alternating
BF16/FP8 order; every end event synchronized individually. All raw samples are
in `evidence/stock-scalar-highm-board.json`.

The smallest bounded Kineto replay per scope attributed three distinct stock
dispatches:

| Stock `_scaled_mm` kernel | Actual scopes |
|---|---|
| `nvjet_qqsss_256x128_128x5_2x1_2cta_v_bz_TNT` | prefix gate-up, down, o |
| `nvjet_qqsss_128x160_128x8_2x1_2cta_v_bz_TNT` | prefix qkv |
| `nvjet_qqsss_128x256_128x6_2x1_2cta_v_bz_TNT` | all four vision scopes |

Each raw Kineto trace and a compact stage summary remain under
`evidence/profiler/`.

### 5. Judge

The exact scope table is:

| Scope `(M,K,N)` × calls | BF16 min / median / max ms | Full FP8 min / median / max ms | BF16 / FP8 | Finite | Cosine | rel-L2 | max abs | Projected recovery ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| prefix gate-up `(606,2048,22016)` ×36 | `0.594752 / 0.634896 / 0.676256` | `2.213728 / 2.262288 / 2.358272` | `0.280643x` | yes | `0.999582112` | `0.028924078` | `0.136719` | `-58.586111` |
| prefix down `(606,11008,2048)` ×36 | `0.696704 / 0.772560 / 0.816992` | `0.322464 / 0.382384 / 0.430208` | **`2.020377x`** | yes | `0.999716401` | `0.023839563` | `0.250000` | **`+14.046336`** |
| prefix qkv `(606,2048,2560)` ×36 | `0.068128 / 0.098736 / 0.140640` | `0.215008 / 0.233376 / 0.287872` | `0.423077x` | yes | `0.999988079` | `0.004859559` | `0.531250` | `-4.847040` |
| prefix o `(606,2048,2048)` ×36 | `0.055648 / 0.084368 / 0.113344` | `0.149920 / 0.178992 / 0.220800` | `0.471351x` | yes | `0.999828458` | `0.018522574` | `0.125000` | `-3.406464` |
| vision gate-up `(2048,1280,6912)` ×32 | `0.306368 / 0.335392 / 0.405952` | `2.263648 / 2.377600 / 2.545216` | `0.141063x` | yes | `0.999799430` | `0.020069243` | `0.156250` | `-65.350655` |
| vision down `(2048,3456,1280)` ×32 | `0.097664 / 0.257776 / 0.289440` | `0.309248 / 0.377536 / 0.447008` | `0.682785x` | yes | `0.999935210` | `0.011450387` | `1.000000` | `-3.832320` |
| vision qkv `(2048,1280,3840)` ×32 | `0.152224 / 0.195712 / 0.227264` | `1.258208 / 1.283520 / 1.393856` | `0.152481x` | yes | `0.999866128` | `0.016378004` | `0.070312` | `-34.809855` |
| vision o `(2048,1280,1280)` ×32 | `0.057216 / 0.101680 / 0.122368` | `0.285664 / 0.291696 / 0.347328` | `0.348582x` | yes | `0.999979973` | `0.006380931` | `0.250000` | `-6.080512` |

Seven scopes fail the complete-operator speed condition directly. Prefix-down
passes numerics, speed, and projection, but fails mandatory native proof:

| Proof surface | Result |
|---|---|
| actual-tensor Kineto | exact kernel identity captured; no instruction class |
| Nsight Compute instruction counters | exact-shape replay returns, collection denied with `ERR_NVGPUCTRPERM` |
| Nsight Compute SASS import with launch-only section | same permission denial |
| CUDA-GDB break-on-launch | exact-shape replay returns, debugger backend missing |
| static cuBLASLt `cuobjdump` | library has SM110 fatbins, but exact runtime function is unresolved/not found |

The full qualification hierarchy is therefore:

- all eight APIs execute and outputs are finite: **PASS**;
- all eight cosine values exceed `0.999`: **PASS**;
- complete operator is faster and projects at least `1.0 ms`: **PASS for
  prefix-down only**;
- exact native FP8 evidence: **NOT ESTABLISHED** for prefix-down;
- fully qualifying scopes: **0**;
- integration/default change: **forbidden and not performed**.

## Acceptance and regression receipts

| Required item | Result |
|---|---|
| initial container smoke | **SMOKE PASS** |
| final container smoke | **SMOKE PASS**, byte-identical SHA-256 `ab9d29aafc81a5e11b8502d433f88c8e8f88aaba224120e59d021bd6252b7b52` |
| strict v2 task contract | **PASS** |
| oracle guard after provenance commit | **PASS**, judges/oracle untouched |
| configured faithful gate | **GATE PASS** |
| oracle self-consistency | exact; normalized/action max delta `0` |
| accepted `fused_rmsnorm` | rel-L2 `7.023949e-04`, cosine `0.999999821`, max abs `1.542449e-03`, finite `(1,32,26)` |
| configured negative control | **CONTROL PASS** |
| broken control | rel-L2 `2.171872e-01`, cosine `0.978222787`, max abs `3.774543e-01` |
| default/runtime/source change | none |

## Declared recipe outcomes

| Recipe | Outcome | Concrete effect |
|---|---|---|
| `prefill-fp8-board-crippled-by-absent-tip-kernels-and-deepgemm-footgun` | `HELD` | DeepGEMM and sgl-kernel remain absent, so explicit stock-backend qualification and fail-closed no-fallback receipts were load-bearing. Its 8 GiB weight-prep crater is not transferred to this 131.9 GB unified-memory target. |
| `prefill-fp8-role-widen-unblocked-by-triton-actquant` | `DID_NOT_HOLD` | The SM120 broad role-widening result did not transfer: only one of eight Thor scalar-scale geometries was faster, and even that scope lacked mandatory native proof. |
| `prefill-fp8-triton-fused-act-quant` | `HELD` | sgl-kernel is absent and the existing one-pass Triton per-row quantizer executed at every scope; its allocations and time were included in every complete FP8 sample. |

## Generalizable lesson for manager curation

No tracked recipe is legal in this measurement task. The archive supports one
conditional lesson for manager curation:

> Scalar-scale FP8 with a separate FP32 row/channel epilogue is
> geometry-sensitive even at high M. A tall-K, moderate-output projection
> (`K11008,N2048`) can recover the epilogue tax, while wide-N shapes with much
> larger `M×N` materialization lose badly. Rank exact complete operators by
> `(K work saved) / (M×N postscale bytes)` before composition, and pre-qualify
> an exact native-instruction proof surface; input dtype and kernel naming do
> not replace SASS/counters.

This is a mechanism, not a recommendation to self-dispatch. The manager owns
recipe curation and any future direction decision.

## Provenance and delivery boundary

| Item | Value |
|---|---|
| task base | `ae0933665db69503b2a3e6cedffec63a2e331354` |
| worker provenance commit | `f8a77db21a6de2b17f30a145c55645ae70e3df22` |
| base / worker tree | both `97dd5d2dd75192b508a5795581f4c27b24037954` |
| tracked diff | zero paths; one empty measurement provenance commit |
| board helper SHA-256 | `e761fa1a69046448454e3d740c03b07bdb9266099d927314e98b2863be5691f6` |
| board JSON SHA-256 | `f008f579634816798559bdc7dc43e2f6c19b71b9a9448b4c7fb6aebe517fdde4` |
| native-proof verdict SHA-256 | `214a72942f4a94673f71093d4242c36bb505b3b644900e097006001854b7196d` |

`RESULT.md`, `evidence/**`, dispatch files, and any later `runs/**` archive
remain uncommitted. No package, image, overlay, site-package, Wall-X checkout,
checkpoint, CUTLASS tree, source file, oracle, gate, benchmark, profiler,
control plane, graph, attention path, runtime variant, or default changed.

TASK-DONE walloss05-thor-phase0-stock-scalar-fp8-highm
