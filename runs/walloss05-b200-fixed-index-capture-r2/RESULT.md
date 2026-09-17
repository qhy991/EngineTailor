---
slug: walloss05-b200-fixed-index-capture-r2
verdict: WIN
gate: PASS
default_on: true
win_bar_met: true
strategic_merge: false
regressions: none
metric_name: e2e_action_chunk_ms
metric_before: 683.6304990574718
metric_after: 190.32031018286943
metric_direction: lower
sla_target:
metric_level: L2
cell: walloss05-action-megakernel
gate_module: omoe.gate_walloss
precision: bf16
fp8_baseline_attr:
recipe_outcomes: iterative-denoise-graph-replay=HELD;fused-expert-glue-kernel-count-floor-sm87=HELD;sdpa-relerr-acceptance-bar-vla=HELD
summary: "A pinned fixed-index OMoE adapter captures one graph for the nine repeated postfix Euler updates without changing Wall-X, passes gate/control, and lowers same-process order-balanced median-5 latency from 683.630 to 190.320 ms (-72.16%)."
---

# Wall-OSS-0.5 B200 fixed-index capture

## Verdict

**WIN, selected as the default after the manager independently repeated the
guard, smoke, gate/control, paired A/B, contract benchmark, and profile.**

The implementation keeps the prefix and first Euler update eager, then replays
one captured postfix graph for the remaining nine updates. It does not modify
or monkeypatch the external Wall-X checkout, checkpoint, oracle, gate,
benchmark, profiler, negative control, or site-packages.

Explicit rollback remains:

```text
ANE_WALLOSS_VARIANT=fused_rmsnorm
```

With neither an explicit variant nor `ANE_WALLOSS_VARIANT` set,
`select_variant()` now resolves to `fixed_index_capture`.

## Target and environment

| Item | Value |
|---|---|
| Model | `x-square-robot/wall-oss-0.5` |
| Checkpoint revision | `b7dc23a82dbf70a65859c9fdd596703234597028` |
| Wall-X commit | `6764e8f12f320819e86d5476b3ed68fb8f45b43c` |
| GPU lease | `CUDA_VISIBLE_DEVICES=1` |
| GPU | NVIDIA B200, `sm_100`, 191490555904 bytes |
| Python | 3.10.20 |
| PyTorch / CUDA | 2.10.0+cu128 / 12.8 |
| Workload | B=1, two 448x448 cameras, H=32/D=26, 10 Euler updates |
| Precision | checkpoint-native BF16, TF32 off |
| Attention | action/text PyTorch SDPA; vision FlashAttention-2 |

No package was installed or upgraded. The environment remains the pinned
Wall-X conda environment. The missing optional FlashInfer, DeepGEMM,
sgl-kernel, and CuTe packages recorded by
`runs/walloss05-b200-omoe-bringup/evidence/vendor-env.md` were not needed.

## Memory and evidence

The consulted recipes changed the implementation as follows:

- `iterative-denoise-graph-replay`: **HELD.** It required one graph, stable
  read-buffer addresses, in-place cache refresh, and all host decisions outside
  capture.
- `fused-expert-glue-kernel-count-floor-sm87`: **HELD.** The already accepted
  fused RMSNorm path was retained inside graph capture; this task did not
  replace it or reopen its numeric decision.
- `sdpa-relerr-acceptance-bar-vla`: **HELD.** The SDPA backend and the immutable
  rel-L2/cosine acceptance bars were preserved; the skipped-update negative
  control remained convicting.

Starting current-tip evidence:

| Measurement | `fused_rmsnorm` |
|---|---:|
| Profile wall median | 687.134758 ms |
| Summed kernel busy | 85.594279 ms |
| Wall minus busy | 601.540478 ms / 87.5433% |
| Executed CUDA kernels | 22,236 |
| Host `cudaLaunchKernel` calls | 20,407 |
| Host `cudaLaunchKernel` API time | 149.276533 ms |

The 601.5 ms wall gap and 20,407 host kernel launches selected fixed-shape graph
replay over another isolated GEMM or pointwise kernel.

## Capture-invalidating operation inventory

Read-only review of the pinned Wall-X call chain found:

1. `joint.py:130` evaluates `token_types.max()` as a Python condition. The
   first exact capture diagnostic failed there with
   `cudaErrorStreamCaptureUnsupported`.
2. The official model dynamically sorts/restores tokens through
   `permute`/`unpermute`, including the custom CUDA routing extension.
3. The official postfix loop recreates `action_mask`, performs
   `action_mask.any()`, clones and boolean-scatters the action embedding, then
   boolean-gathers the output on every step.
4. `_prepare_flow_postfix` computes CPU expert group sizes and rebinds each
   prefix-cache key/value tensor to a sliced view.
5. The official full-flow body rebinds `ctx["noisy_action"]` after the first
   update, so a graph input pointer saved before capture can accidentally be
   seeded from captured final state.
6. Position ids are a legal non-contiguous suffix view. For this target the
   observed stride is `(638, 638, 1)`; treating it as an invalid layout was the
   first adapter guard failure, not a CUDA blocker.

Preparation, mask/token-map validation, CPU group-size work, prefix-cache
slicing, and the first update now remain outside capture. The adapter:

- fingerprints the pinned revisions, B/H/D/step schedule, expert widths,
  action interval, token map, position ids, attention mask, and tensor metadata;
- lowers routing to precomputed device integer permutation/inverse maps and
  Python fixed expert boundaries;
- uses explicit fixed QKV/O/Norm/MLP execution over the two unequal-width
  experts instead of replacing Wall-X functions or module globals;
- replaces repeated boolean scatter/gather with stable buffers and
  `index_select`;
- clones and owns a persistent prefix cache, then refreshes its contents
  in-place while auditing every pointer;
- warms GEMM, SDPA, and allocator choices on the current and capture-like side
  streams before capturing exactly one graph.

The legal position-id view is accepted only when it has positive,
non-overlapping strides and a dense last dimension. Its exact shape,
stride, storage offset, dtype, and values are then fingerprinted, and capture
uses a stable clone. A CPU test rejects a last-dimension stride of two.

## Entry-buffer and replay audit

`save_noisy_action_entry` retains both the exact original Python tensor object
and an independent copy of its entry contents. Evolving graph state lives in
`x_static`; the context tensor is not the graph state.

Before first replay and again in `finally`, the adapter:

1. copies the saved entry contents into the original tensor;
2. restores that exact tensor object to `ctx["noisy_action"]`;
3. never copies the graph's final output back into the entry buffer.

CPU tests prove two consecutive restore cycles recover both object identity and
contents even after deliberate rebinding. The GPU A/B ran seven fixed-index
actions after one capture: `capture_count=1`, `replay_count=63`, exactly
`7 * 9`. Candidate output remained bit-exact with `fused_rmsnorm`.

## Correctness

Exact command:

```text
ANE_WALLOSS_VARIANT=fixed_index_capture python -m omoe.gate_walloss
```

| Check | Value |
|---|---:|
| Shape / finite | `(1,32,26)` / true |
| Candidate rel-L2 vs oracle | `7.173054e-04` |
| Candidate cosine vs oracle | `0.999999762` |
| Candidate max abs vs oracle | `1.307845e-03` |
| Result | `GATE PASS` |

Exact command:

```text
ANE_WALLOSS_VARIANT=fixed_index_capture python -m omoe.gate_walloss --negative-control
```

| Check | Value |
|---|---:|
| Broken rel-L2 | `2.172822e-01` |
| Broken cosine | `0.978198886` |
| Broken max abs | `3.764390e-01` |
| Result | `CONTROL PASS` |

The negative-control path intentionally stays on the faithful eager body with
one flow update removed; no second graph is captured.

## Same-process opposite-order A/B

The evidence runner loaded one model, warmed each arm twice, then used
alternating AB/BA order for five synchronized complete action samples per arm.

| Arm | Samples (ms) | Median | Min / max |
|---|---|---:|---:|
| `fused_rmsnorm` | 680.902, 683.630, 697.564, 687.548, 677.884 | **683.630** | 677.884 / 697.564 |
| `fixed_index_capture` | 188.744, 190.320, 192.910, 191.373, 189.193 | **190.320** | 188.744 / 192.910 |

Improvement: **493.310 ms / 72.160% lower**, exceeding both the 5% WIN bar
and the 2% or 2 ms noise rule. The final A/B outputs were bit-exact:
rel-L2 0, cosine 1, max abs 0.

Artifact:
`runs/walloss05-b200-fixed-index-capture-r2/ab_fused_rmsnorm_vs_fixed_index_capture.json`.

## Candidate profile and launch census

| Measurement | `fused_rmsnorm` | `fixed_index_capture` | Change |
|---|---:|---:|---:|
| Wall median | 687.135 ms | 194.865 ms | -71.64% |
| Summed kernel busy | 85.594 ms | 74.237 ms | -13.27% |
| Wall minus busy | 601.540 ms | 120.628 ms | -79.95% |
| Executed CUDA kernels | 22,236 | 20,090 | -9.65% |
| Host `cudaLaunchKernel` calls | 20,407 | 3,726 | -81.74% |
| Host `cudaGraphLaunch` calls | 0 | 9 | +9 |
| Kernel-launch API time | 149.277 ms | 27.518 ms | |
| Graph-launch API time | 0 | 14.414 ms | |
| Combined launch API time | 149.277 ms | 41.932 ms | -71.91% |

Candidate wall samples were 194.865, 191.806, and 198.573 ms.
The profiled call advanced replay count by exactly nine. Kineto's 20,090
kernel count measures graph-node kernel executions, not host submissions; the
host API census is the direct evidence for launch collapse.

Artifacts:

- `runs/walloss05-b200-fixed-index-capture-r2/profile_fixed_index_capture.json`
- `runs/walloss05-b200-fixed-index-capture-r2/profile_fixed_index_capture_trace.json`
- `runs/walloss05-b200-fixed-index-capture-r2/profile_fused_rmsnorm.json`
- `runs/walloss05-b200-fixed-index-capture-r2/profile_fused_rmsnorm_trace.json`

## Files and validation

Worker-owned source/tests:

- `omoe/walloss_runtime.py`
- `omoe/ops/walloss_fixed_index.py`
- `tests/test_walloss_fixed_index.py`

No vendor shim or external source edit was used.

Validation completed before worker commit:

- `python -m pytest -q tests/test_walloss_fixed_index.py`: 28 passed.
- `python -m omoe.smoke`: PASS.
- `python -m py_compile ...`: PASS.
- `git diff --check`: PASS.
- family gate: PASS.
- negative control: PASS.
- same-process opposite-order A/B: 72.16% WIN.
- plain Kineto candidate profile: complete, 100% kernel correlation.

Cost from `.task-started` through evidence/report preparation: approximately
one hour. Two bounded capture attempts were used: the first stopped on the
over-strict position-view guard; the second captured, replayed, and passed.

The source/tests commit is recorded after creation. `RESULT.md` and every
`runs/**` artifact remain untracked for supervisor archive.

TASK-DONE walloss05-b200-fixed-index-capture-r2
