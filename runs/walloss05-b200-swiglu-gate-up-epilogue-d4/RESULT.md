---
slug: walloss05-b200-swiglu-gate-up-epilogue-d4
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: e2e_action_chunk_ms
metric_before: 66.04877696372569
metric_after: 66.04877696372569
metric_direction: lower
sla_target:
metric_level: L2
cell: walloss05-kernel-megakernel-continuation
gate_module: omoe.gate_walloss
precision: bf16
fp8_baseline_attr:
recipe_outcomes: gemm-swiglu-epilogue-fusion=DID_NOT_HOLD;epilogue-transcendental-lowering=NOT_APPLICABLE;header-jit-source-fusion=DID_NOT_HOLD;swiglu-activation-standalone-c-abi=HELD
direction_id: swiglu-gate-up-epilogue
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: Standalone native BF16 SwiGLU was graph-capturable and deleted one activation child kernel, but projected only 1.799 ms median and 1.742 ms mean e2e saving versus the fresh 3.302 ms bar; no legal header-JIT epilogue seam exists in the pinned wallx env.
direction_evidence: RESULT.md,runs/walloss05-b200-swiglu-gate-up-epilogue-d4/evidence/bench-baseline-fusion0.json,runs/walloss05-b200-swiglu-gate-up-epilogue-d4/evidence/profile-baseline-fusion0.json,runs/walloss05-b200-swiglu-gate-up-epilogue-d4/evidence/micro-census-native-swiglu.json,runs/walloss05-b200-swiglu-gate-up-epilogue-d4/evidence/gate-contract-fusion1-noop.log,runs/walloss05-b200-swiglu-gate-up-epilogue-d4/evidence/control-contract-fusion1-noop.log
direction_reopen_trigger: Reopen only if a fresh current-tip profile exposes at least 3.302 ms net removable action SwiGLU work after retained activation/GEMM cost, or a pinned-env source-reachable M32 gate-up epilogue GEMM becomes available without package or Wall-X mutation.
summary: STOP because the only dependency-closed native activation candidate missed the pre-integration razor; no D4 fusion was wired and the default path is unchanged.
---

# D4 action SwiGLU / gate-up epilogue fusion

## Outcome

**STOP.** I did not wire `ANE_WALLOSS_SWIGLU_FUSION=1` into the Wall-OSS model path. The only legal dependency-closed candidate available in the pinned `wallx` env was the existing torch-free native BF16 SwiGLU activation C ABI. It is graph-capturable and reduces the boundary kernel count, but its net measured saving does not clear the task's pre-integration bar.

The configured gate command with `ANE_WALLOSS_SWIGLU_FUSION=1` still passes because no D4 candidate was admitted or wired; the env knob remains a no-op in this STOP result. `ANE_WALLOSS_SWIGLU_FUSION=0` is the measured rollback/default path.

## Five-step decision record

### 1. Memory

- Worker base: `fe45bda7c33937d45219200fc1eee2ce59a9c5f5`.
- `TASK.md`: `a34010695b1d08a766229b59d507536f5a0ea75861a7f5b705c9cf6a17614178`.
- `.task-contract.json`: `b8821e83f17f9cf35fb2adad1dc73132f49a3e06d5fe55ac616c28abcbd31dfb`.
- GPU lease: `CUDA_VISIBLE_DEVICES=0`, NVIDIA B200, 148 SMs.
- Runtime: `$HOME/walloss/conda-envs/wallx/bin/python`, Python 3.10.20, Torch 2.10.0+cu128, CUDA 12.8.
- Wall-X patch root: `$HOME/walloss/wall-x-prepared-padding-r11`, commit `334c872832e3a10332054b6044b8a7127194f68e`.

I updated only the prepared-input attestation's dispatch-specific `TASK.md` and `.task-contract.json` hashes. No oracle, gate, harness, benchmark, profile, mask, precision, external Wall-X, or package state was changed.

## Evidence

Baseline with `ANE_WALLOSS_NATIVE_GQA=1` and `ANE_WALLOSS_SWIGLU_FUSION=0`:

- Smoke before edit: PASS.
- Smoke after attestation edit: PASS.
- Faithful gate: PASS, rel-L2 `2.646992e-03`, cosine `0.999996543`, max abs `6.350160e-03`.
- Negative control: PASS, rel-L2 `2.172822e-01`, cosine `0.978198886`.
- Five-sample e2e benchmark: `[67.271138, 66.666151, 65.639898, 66.048777, 65.476545]` ms; median `66.048777` ms.
- Fresh five-percent bar: `3.302439` ms.

Fresh current-tip profile of the same baseline:

- Wall median from profile samples: `65.641187` ms.
- Summed kernel GPU busy: `57.654094` ms across `17,274` kernels.
- Action graph BF16 SiLU: `396` launches / `1.878638` ms.
- Action graph BF16 multiply: `396` launches / `1.680772` ms.
- Raw perfect-deletion ceiling: `3.559410` ms, only `0.256971` ms above the fresh bar before retained work.

## Hypothesis

Route (b), a true gate-up GEMM epilogue, was not legal in this env: `deep_gemm`, `sgl_kernel`, `sglang`, and `flash_attn.cute` were unavailable, and the external Wall-X path reaches opaque torch `Linear` / nvjet/cuBLAS kernels. Installing packages or mutating external Wall-X was forbidden.

Route (a), a standalone native BF16 activation, was dependency-closed because `native/swiglu/prebuilt/sm_100/libomoe_swiglu.so` loaded in `wallx` with ABI version 1. The falsifier was whether replacing PyTorch SiLU+Mul with one native graph-captured activation, while retaining the gate_up output and down GEMM input, projected at least `3.302439` ms over 396 invocations.

## Try

The real-tensor micro-census captured action-expert inputs from an actual Wall-OSS invocation, then measured all 36 action expert layers with real weights and shape `[32,1024]`.

Per-layer graph replay medians:

| arm | median of layer medians |
|---|---:|
| incumbent `gate_up -> SiLU -> Mul -> down` | `0.021864` ms |
| native `gate_up -> swiglu_bf16_kernel -> down` | `0.017304` ms |

Projection over `36 * 11 = 396` invocations:

| delta basis | projected saving |
|---|---:|
| median delta of layer medians | `1.799424` ms |
| mean delta of layer medians | `1.742048` ms |
| required bar | `3.302439` ms |

Numerics for the boundary were within the continuous-output class: max rel-L2 `2.564433e-03`, max abs `2.0` on raw hidden units before the full model output gate.

Kernel identity from representative graph replay:

| arm | kernels | representative child kernels |
|---|---:|---|
| incumbent | 4 | gate_up nvjet GEMM, PyTorch BF16 `silu_kernel`, PyTorch BF16 `MulFunctor`, down nvjet GEMM |
| native activation | 3 | gate_up nvjet GEMM, `(anonymous namespace)::swiglu_bf16_kernel`, down nvjet GEMM |

The candidate deleted actual activation child work but retained the full `[32,4096]` gate_up output plus the compact `[32,2048]` down input, so it cannot realize the raw two-kernel perfect-deletion ceiling.

## Judge

The pre-integration razor failed: `1.799424` ms median-projected and `1.742048` ms mean-projected saving are only about 53-54% of the required `3.302439` ms. Per TASK.md, I stopped before integration. No default path changed and no generic GEMM portfolio or eager fallback was timed as a candidate.

Exact configured gate/control with `ANE_WALLOSS_SWIGLU_FUSION=1` also passed as an unchanged/no-op path:

- Gate: PASS, rel-L2 `2.646992e-03`, cosine `0.999996543`.
- Negative control: PASS, rel-L2 `2.172822e-01`, cosine `0.978198886`.

## Recipe outcomes

- `gemm-swiglu-epilogue-fusion=DID_NOT_HOLD`: the winning recipe needs a competitive header-JIT/value-epilogue GEMM and large-M regime. D4 is M=32 and the pinned `wallx` env has no legal DeepGEMM/SGL source seam.
- `epilogue-transcendental-lowering=NOT_APPLICABLE`: no value epilogue was built; the only legal candidate was standalone activation.
- `header-jit-source-fusion=DID_NOT_HOLD`: the source audit found no editable same-library header-JIT seam on the Wall-OSS action MLP boundary in the pinned env.
- `swiglu-activation-standalone-c-abi=HELD`: the native C ABI loaded, graph-captured, and replaced two PyTorch activation kernels with one native kernel. Its conditional warning also held: standalone activation was not enough for a D4 e2e WIN.

## Variant verdict

`standalone_native_swiglu_activation` - VERDICT STOPPED, not integrated. It tried route (a): replace the two PyTorch BF16 activation children after gate_up with the existing native BF16 `swiglu_bf16_kernel`. Gate/control remained PASS on the unchanged path; measured micro-census projected `1.799424` ms median / `1.742048` ms mean saving versus a `3.302439` ms bar, so the task rejected it before model integration.

Raw evidence remains untracked under `runs/walloss05-b200-swiglu-gate-up-epilogue-d4/evidence/`.

TASK-DONE walloss05-b200-swiglu-gate-up-epilogue-d4
