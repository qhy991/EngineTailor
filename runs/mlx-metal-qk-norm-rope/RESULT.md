---
slug: mlx-metal-qk-norm-rope
verdict: WIN
gate: PASS
default_on: true
win_bar_met: true
strategic_merge: false
regressions: none
metric_name: product_ab_candidate_over_accepted_post_first_ms_per_token_ratio
metric_before: 1.0
metric_after: 0.8654034570114328
metric_direction: lower
sla_target: 0.950
metric_level: L2
cell: 14
gate_module: omoe.gate_mlx
precision: bf16
fp8_baseline_attr:
recipe_outcomes: qk-norm-rope-fusion-under-graph=HELD;cross-backend-norm-rope-cast-parity=HELD;compile-fusion-of-parity-mandated-seams=HELD;residual-add-norm-fusion=NOT_APPLICABLE
summary: fixed TG256 Q/K norm-to-RoPE Metal fusion cuts exact decode dispatches 1046 to 626 and reproduces a 13.46% product win default-ON with unchanged quality
---

# RESULT — MLX Metal Q/K RMSNorm-to-RoPE fusion

## Verdict

**WIN; `metal-qk-norm-rope` is the native default, with
`OMOE_MLX_METAL_QK_NORM_ROPE=0` restoring the complete captured accepted
Attention path.**

The sole fixed candidate passed every correctness, mechanism, product, and
post-graduation confirmation bar. The authoritative pre-graduation product
draw moved post-first latency from **9.198437 to 7.960359 ms/token**, a
candidate/accepted ratio of **0.865403** (13.460% lower). All six block effects
were negative, their ratio population CV was 1.884%, TTFT B/A was 1.013112,
and request-e2e B/A was 0.894029. The default-on confirmation independently
reproduced **8.303318 to 7.173209 ms/token**, B/A **0.863897** (13.610% lower),
with six negative blocks, 1.531% CV, TTFT B/A 0.989660, and request-e2e B/A
0.892620.

The final default gate passed 127/128 teacher-forced top-1, 64/64 sequential
B4, split-prefill 2/2, and Paris. Its negative control was convicted 0/128 and
0/64.

## Decision protocol

### 1. Memory and reuse

Consulted `recipes/INDEX.md`, `EXPERIENCE.md`, BACKLOG M4QK, CAMPAIGNS Cell 14,
the campaign objective/plan, and the archived
`runs/mlx-command-buffer-max-policy/RESULT.md`.

The implementation reused exactly the two authorized anchors:

- `8b37fad3f4188d8871d908bf6ed496fb3c7b8967`: the width-128 TG256 Metal
  reduction and MLX custom-kernel wrapper pattern.
- `6ed841d24b861a2e290010de47223f270dc4071f`: clean process-isolated product
  children and the Metal stage-counter interposer.

No package, site-package, model, oracle, gate, harness, reference fixture,
existing benchmark, command-buffer policy, geometry, partial mask, or second
candidate was changed.

### 2. Evidence

The accepted actual-MLX final-token trace issued **1,046 dispatches**. The
reducible Q/K seam comprised 420 dispatches across 28 layers; at the measured
2.908506 us/dispatch calibration this was a 1.221573 ms/token structural
ceiling, **11.72%** of the cited 10.419 ms/token accepted path. The
pre-registered conservative realization was 7.62%.

The largest protected roles were `affine_qmv_fast_*` at 169 dispatches,
`gg2_copybfloat16bfloat16` at 168, and SDPA at 28. The old Q/K seam contributed
56 per-head RoPE add kernels, 56 negative kernels, and 56 Q/K-specific
copy/square/reduction grids on top of the 57 non-Q/K norm grids. Those are the
specific dispatches the candidate was allowed to remove.

### 3. Falsifiable hypothesis

One 24-threadgroup, TG256, head-dim-128 multi-output Metal call per layer would
replace the four Q RMSNorm, four K RMSNorm, four Q RoPE, and four K RoPE
dispatch chains, reducing 1,046 to exactly 626 dispatches and realizing at
least 5% end-to-end post-first latency, while preserving the accepted BF16
rounding boundary, all protected paths, and the full gate.

The selected levers were reuse plus fusion. No bitwidth, layout, command-buffer,
SDPA, KV, residual, QMV, MTL4, function-stitching, or ICB lever was tried.

### 4. Try

`omoe/mlx_candidate_metal_qk_norm_rope.py` installs the accepted W8/lm-head
product verbatim, then patches only the 28 Attention instances. Its sole
kernel has grid `(6144,1,1)`, threadgroup `(256,1,1)`, 24 logical
threadgroups, and two outputs: Q `[1,16,1,128]` and K `[1,8,1,128]`. It uses
threadgroup-local reduction/storage only; there is no atomic or grid-wide
barrier.

Routing is restricted to B=1, L=1 decode with cache present, BF16 Q/K, 16/8
heads, head dimension 128, epsilon `1e-6`, existing FP32 norm-weight memos,
and an existing accepted RoPE-table row. Every miss calls the exact captured
shipping Attention implementation.

### 5. Judge

The mechanism, quality, primary product draw, default-path gate/control, and
the sole permitted default-on confirmation all passed. The candidate is
therefore **MERGED/default-on**, not MERGED-PARTIAL or STOP. The kill switch
and every fallback predicate remain focused-tested.

## Accepted BF16 RoPE evidence correction

TASK prose called the cached cos/sin rows FP32, but the accepted implementation
at dispatch time stores and slices them as BF16. The orchestrator correction
and the sacred accepted implementation are authoritative. The candidate
consumes the existing BF16 row directly, does not upcast the table, and
preserves the accepted order:

1. FP32 sum-of-squares and norm-weight multiplication;
2. explicit normalized-value cast to BF16;
3. BF16 cached cos/sin row;
4. rotate-half, multiply, then add.

The direct Metal parity probe was bit-equal for both Q and K (zero mismatches),
and the focused test explicitly rejects FP32 cos/sin input.

## Fresh accepted baseline

Before candidate edits, the accepted
`cached-norm-rope-gate-up-compiled-w8-scoped-lmhead` product path had five
post-first samples:

`[9.234666, 8.267647, 8.269448, 8.265601, 8.330830] ms/token`

Median post-first was **8.269448 ms/token**, median TTFT **234.108792 ms**,
median request e2e **1284.099958 ms**, and peak memory **2,457,327,324 bytes**.
This isolated baseline is provenance, not the paired acceptance denominator.

Its positive gate passed 127/128, 64/64, split-prefill 2/2, and Paris, with
timing samples
`[10.598354, 11.067298, 11.694265, 11.687769, 18.458394]` and median
11.687769 ms/token. Its control was convicted 0/128 plus 0/64.

## Correctness gates

| State | Main | Sequential B4 | Split | Paris | Timing median | Control |
|---|---:|---:|---:|---|---:|---:|
| accepted before edit | 127/128 | 64/64 | 2/2 | PASS | 11.687769 ms/token | 0/128 + 0/64 |
| candidate before product | 127/128 | 64/64 | 2/2 | PASS | 10.480697 ms/token | 0/128 + 0/64 |
| graduated default | 127/128 | 64/64 | 2/2 | PASS | 9.979603 ms/token | 0/128 + 0/64 |

Candidate gate timing samples were
`[10.272461, 10.480697, 10.148905, 12.806452, 16.017512]`.
Final default timing samples were
`[9.979603, 9.947143, 10.327755, 10.075855, 9.935044]`.
All three positive invocations printed `GATE PASS`; all three controls printed
`CONTROL PASS`.

## Mechanism gate

The corrected pre-graduation trace and default-on confirmation had identical
kernel and dispatch sequence hashes. Complete kernel counts were:

| Kernel | Accepted A | Candidate B |
|---|---:|---:|
| `CV2ISigmoid..._contiguous` (SwiGLU) | 28 | 28 |
| `EV2IBroadcast...Add..._strided_2` (old RoPE) | 56 | 0 |
| `Ff4IBroadcast...117115..._strided_2` (old Q/K norm epilogue) | 56 | 0 |
| `Ff4IBroadcast...274224..._strided_1` (non-Q/K norms) | 57 | 57 |
| `affine_dequantize_bfloat16_t_gs_64_b_8` | 1 | 1 |
| `affine_qmv_fast_bfloat16_t_gs_64_b_8_batch_0` | 169 | 169 |
| `argmax_bfloat16` | 1 | 1 |
| `custom_kernel_omoe_metal_qk_norm_rope_tg256_hd128__bfloat16_t` | 0 | 28 |
| `g1_copybfloat16bfloat16` | 28 | 28 |
| `gather_frontbfloat16_uint32_int_2` | 2 | 2 |
| `gather_frontuint32_uint32_int_1` | 1 | 1 |
| `gg2_copybfloat16bfloat16` | 168 | 56 |
| `gn1_Negativebfloat16bfloat16` | 56 | 0 |
| `row_reduce_looped_1_reduce_sumfloat32` | 113 | 57 |
| `sdpa_vector_bfloat16_t_128_128_nomask_qnt_nc_nosinks` | 28 | 28 |
| `v_Squarefloat32float32` | 113 | 57 |
| `v_copybfloat16float32` | 113 | 57 |
| `vv_Addbfloat16` | 56 | 56 |

| Trace | Arm | Encoder/CB count | Dispatches | Counter ms | Independent CB GPU ms |
|---|---|---:|---:|---:|---:|
| pre-graduation | A | 21/21 | 1046 | 9.130375 | 9.130292 |
| pre-graduation | B | 13/13 | 626 | 8.279249 | 8.279167 |
| confirmation | A | 21/21 | 1046 | 7.000710 | 7.000875 |
| confirmation | B | 13/13 | 626 | 7.838998 | 7.838875 |

Accepted kernel-sequence SHA256:
`a998d05b78165f415568ab17040f6f0b86286858d797de5cae89c0ffe0c54542`;
candidate:
`23268a23017fd379a5f1a830584a5ac726758205606b2098699833d5eefb826e`.
Accepted dispatch-sequence SHA256:
`01eafcde6d25b927144196640d31aca86efdd7c2c8eb1980b64851f6eeed956d`;
candidate:
`49fca5b05798b8a29bc5a5529cce115a54d5fc6e35bc34b6a8bfdf0f1dcbfb59`.

All ten frozen checks passed: exact 1046/626 totals, zero/28 custom calls,
169 W8 QMV, 28 SDPA, 56 candidate KV-copy calls, no old Q/K norm grid, no old
Q/K RoPE grid, and unchanged accepted protected counts. The custom signature
was exactly 28 calls at grid `[6144,1,1]`, threadgroup `[256,1,1]`.

## First false STOP artifact

The first mechanism artifact is intentionally retained. It proved the correct
candidate behavior—626 dispatches, 169 W8 QMV, 28 SDPA, 56 KV copies, absent
old Q/K grids, and runtime kernel
`custom_kernel_omoe_metal_qk_norm_rope_tg256_hd128__bfloat16_t` count 28—but
the evaluator looked for the undecorated source name
`omoe_metal_qk_norm_rope_tg256_hd128`. Consequently only
`candidate_has_exactly_28_custom_calls` was false and
`evidence/mlx-qk-norm-rope-product-ab.json` recorded `STOP_MECHANISM` without
running any product request.

Per the orchestrator evidence correction, this was an instrumentation repair,
not a candidate retry. The evaluator now matches the one exact MLX 0.31.2
runtime-decorated symbol; the test proves the undecorated name cannot qualify.
The candidate kernel, arithmetic, geometry, and routing did not change. The
original false artifacts remain at:

- `evidence/mlx-qk-norm-rope-mechanism.json`, SHA256
  `3cc33221239d4b45bb911c69afc335b0e8fbe2592ccee4e0612da9273cdb828b`;
- `evidence/mlx-qk-norm-rope-product-ab.json`, SHA256
  `07b672fbd697c4de34535d1c9a83de4290834c2a28f8f0ede05a6208d34c15cd`.

The corrected formal campaign did not start until the focused tests passed and
the retained trace reevaluated with all checks true. Several launch-plumbing
attempts failed before tracing or model load because the activated shell did
not expose `flock`, `python`, or `xcrun` to the child. Pinning
`/opt/homebrew/bin/flock`, the venv interpreter, and the Apple toolchain PATH
fixed only process launch. These attempts produced zero mechanism samples,
zero product warmups, and zero product timed requests.

## Pre-graduation product draw — every raw request

Fixed order: warmup `ABBA`, then
`ABBA, BAAB, ABBA, BAAB, ABBA, BAAB`. Each arm loaded once in one clean,
long-lived process. Requests were sent and acknowledged serially.

| Kind | Block | Order/position | Arm | Post-first ms/token | TTFT ms | E2E ms |
|---|---:|---|---|---:|---:|---:|
| warmup | — | ABBA/0 | A | 9.239382 | 766.164083 | 1939.565583 |
| warmup | — | ABBA/1 | B | 7.929623 | 796.929500 | 1803.991583 |
| warmup | — | ABBA/2 | B | 8.054374 | 253.076125 | 1275.981583 |
| warmup | — | ABBA/3 | A | 9.178692 | 726.498917 | 1892.192750 |
| timed | 0 | ABBA/0 | A | 9.379817 | 268.049084 | 1459.285875 |
| timed | 0 | ABBA/1 | B | 8.215259 | 425.230916 | 1468.568791 |
| timed | 0 | ABBA/2 | B | 7.824764 | 263.150958 | 1256.896041 |
| timed | 0 | ABBA/3 | A | 9.324348 | 284.990208 | 1469.182375 |
| timed | 1 | BAAB/0 | B | 7.994822 | 280.462375 | 1295.804750 |
| timed | 1 | BAAB/1 | A | 9.249225 | 276.109834 | 1450.761375 |
| timed | 1 | BAAB/2 | A | 9.282120 | 259.874833 | 1438.704083 |
| timed | 1 | BAAB/3 | B | 8.208005 | 290.314250 | 1332.730834 |
| timed | 2 | ABBA/0 | A | 9.359600 | 280.128500 | 1468.797708 |
| timed | 2 | ABBA/1 | B | 8.702189 | 292.015000 | 1397.192958 |
| timed | 2 | ABBA/2 | B | 8.129629 | 514.431958 | 1546.894875 |
| timed | 2 | ABBA/3 | A | 9.163877 | 689.598250 | 1853.410625 |
| timed | 3 | BAAB/0 | B | 7.911063 | 369.506250 | 1374.211291 |
| timed | 3 | BAAB/1 | A | 9.123013 | 320.705375 | 1479.328084 |
| timed | 3 | BAAB/2 | A | 9.232996 | 256.984666 | 1429.575166 |
| timed | 3 | BAAB/3 | B | 7.925896 | 275.171375 | 1281.760125 |
| timed | 4 | ABBA/0 | A | 9.105471 | 278.280709 | 1434.675500 |
| timed | 4 | ABBA/1 | B | 7.865072 | 280.632750 | 1279.496833 |
| timed | 4 | ABBA/2 | B | 8.035365 | 253.704834 | 1274.196250 |
| timed | 4 | ABBA/3 | A | 9.098273 | 278.939708 | 1434.420375 |
| timed | 5 | BAAB/0 | B | 7.924674 | 281.026750 | 1287.460333 |
| timed | 5 | BAAB/1 | A | 9.093449 | 276.063334 | 1430.931334 |
| timed | 5 | BAAB/2 | A | 9.139724 | 253.220500 | 1413.965417 |
| timed | 5 | BAAB/3 | B | 7.913633 | 274.948709 | 1279.980084 |

### Pre-graduation calculations

| Block | Order | A median | B median | B−A ms/token | B/A |
|---:|---|---:|---:|---:|---:|
| 0 | ABBA | 9.352083 | 8.020012 | -1.332071 | 0.857564252 |
| 1 | BAAB | 9.265672 | 8.101413 | -1.164259 | 0.874347038 |
| 2 | ABBA | 9.261739 | 8.415909 | -0.845830 | 0.908674861 |
| 3 | BAAB | 9.178005 | 7.918479 | -1.259525 | 0.862766985 |
| 4 | ABBA | 9.101872 | 7.950218 | -1.151653 | 0.873470711 |
| 5 | BAAB | 9.116586 | 7.919153 | -1.197433 | 0.868653367 |

Across all 12 samples per arm: post-first A/B
**9.198436516/7.960358760 ms/token**, delta -1.238077756, B/A
**0.865403457**; TTFT medians 277.195272/280.829750 ms, B/A 1.013111618;
request-e2e medians 1444.732729/1291.632542 ms, B/A 0.894028712. Ratio
population CV was 0.018837457. Every frozen product check was true.

## Default-on confirmation — every raw request

| Kind | Block | Order/position | Arm | Post-first ms/token | TTFT ms | E2E ms |
|---|---:|---|---|---:|---:|---:|
| warmup | — | ABBA/0 | A | 8.276556 | 702.557333 | 1753.679916 |
| warmup | — | ABBA/1 | B | 7.316285 | 548.472667 | 1477.640875 |
| warmup | — | ABBA/2 | B | 7.139713 | 235.773333 | 1142.516917 |
| warmup | — | ABBA/3 | A | 8.269026 | 615.999917 | 1666.166250 |
| timed | 0 | ABBA/0 | A | 8.306758 | 235.648125 | 1290.606417 |
| timed | 0 | ABBA/1 | B | 7.150616 | 655.776542 | 1563.904750 |
| timed | 0 | ABBA/2 | B | 7.167485 | 238.007000 | 1148.277625 |
| timed | 0 | ABBA/3 | A | 8.258289 | 353.211292 | 1402.013959 |
| timed | 1 | BAAB/0 | B | 7.262105 | 265.980875 | 1188.268167 |
| timed | 1 | BAAB/1 | A | 8.299878 | 267.489417 | 1321.573959 |
| timed | 1 | BAAB/2 | A | 8.327640 | 246.232416 | 1303.842666 |
| timed | 1 | BAAB/3 | B | 7.157652 | 258.019750 | 1167.041542 |
| timed | 2 | ABBA/0 | A | 8.265817 | 272.745250 | 1322.504042 |
| timed | 2 | ABBA/1 | B | 7.111976 | 268.667625 | 1171.888583 |
| timed | 2 | ABBA/2 | B | 7.225673 | 231.381416 | 1149.041875 |
| timed | 2 | ABBA/3 | A | 8.914659 | 613.980167 | 1746.141833 |
| timed | 3 | BAAB/0 | B | 7.183086 | 377.421209 | 1289.673084 |
| timed | 3 | BAAB/1 | A | 8.210869 | 260.732541 | 1303.512958 |
| timed | 3 | BAAB/2 | A | 8.333575 | 245.582125 | 1303.946125 |
| timed | 3 | BAAB/3 | B | 7.173702 | 258.100292 | 1169.160417 |
| timed | 4 | ABBA/0 | A | 8.712379 | 281.612333 | 1388.084458 |
| timed | 4 | ABBA/1 | B | 7.322636 | 283.535833 | 1213.510666 |
| timed | 4 | ABBA/2 | B | 7.111925 | 233.797666 | 1137.012166 |
| timed | 4 | ABBA/3 | A | 8.314720 | 722.534959 | 1778.504375 |
| timed | 5 | BAAB/0 | B | 7.172716 | 430.738625 | 1341.673584 |
| timed | 5 | BAAB/1 | A | 8.275873 | 465.887417 | 1516.923250 |
| timed | 5 | BAAB/2 | A | 8.269341 | 236.182667 | 1286.388917 |
| timed | 5 | BAAB/3 | B | 7.234819 | 418.939416 | 1337.761458 |

### Confirmation calculations

| Block | Order | A median | B median | B−A ms/token | B/A |
|---:|---|---:|---:|---:|---:|
| 0 | ABBA | 8.282523 | 7.159051 | -1.123473 | 0.864356202 |
| 1 | BAAB | 8.313759 | 7.209878 | -1.103881 | 0.867222428 |
| 2 | ABBA | 8.590238 | 7.168824 | -1.421414 | 0.834531529 |
| 3 | BAAB | 8.272222 | 7.178394 | -1.093828 | 0.867770909 |
| 4 | ABBA | 8.513549 | 7.217281 | -1.296269 | 0.847740528 |
| 5 | BAAB | 8.272607 | 7.203768 | -1.068839 | 0.870797809 |

Across all 12 samples per arm: post-first A/B
**8.303318244/7.173208992 ms/token**, delta -1.130109252, B/A
**0.863896671**; TTFT medians 270.117333/267.324250 ms, B/A 0.989659740;
request-e2e medians 1322.039000/1180.078375 ms, B/A 0.892619941. Ratio
population CV was 0.015312787. Every confirmation check was true.

## Load and memory disclosure

| Draw | Arm | Model loads | Load seconds | Active after load | Peak bytes | Exit/stderr |
|---|---|---:|---:|---:|---:|---|
| pre-graduation | A | 1 | 0.668023 | 1,514,705,448 | 2,457,327,324 | 0 / empty |
| pre-graduation | B | 1 | 1.094490 | 1,514,705,448 | 2,457,327,308 | 0 / empty |
| confirmation | A | 1 | 0.612509 | 1,514,705,448 | 2,457,327,324 | 0 / empty |
| confirmation | B | 1 | 1.032434 | 1,514,705,448 | 2,457,327,308 | 0 / empty |

Both long-lived models coexisted in unified memory. Combined active residency
after load was 3,029,410,896 bytes in each draw. Requests were nevertheless
serialized by JSON request/acknowledgement IPC while the parent held
`/tmp/ane-m1pro-metal.lock`. Startup/load intervals were kept outside request
timing. Each transcript retains all stdout, stderr, exit status, environments,
and process ids.

## Graduation and progress

- Native default: `DEFAULT_MLX_VARIANT = "metal-qk-norm-rope"`.
- External-candidate provenance: absent on the native accepted default.
- Accepted rollback: `OMOE_MLX_METAL_QK_NORM_ROPE=0`, focused-tested along
  with every fallback predicate.
- Final smoke: PASS.
- Final default positive gate/control: PASS / CONTROL PASS.
- Sole post-graduation confirmation: PASS.
- Required `scripts/bench_progress.sh --omoe-only --note
  mlx-metal-qk-norm-rope`: invoked under the Metal lock, but exited before any
  model load or measurement because this repository copy hardcodes Linux conda
  bootstrap `$HOME/miniconda3/etc/profile.d/conda.sh`, which does not
  exist on the prescribed macOS host. No progress row was appended. The exact
  failure is retained in `evidence/mlx-qk-norm-rope-progress.log`. Repairing
  that existing benchmark or writing tracked `docs/PROGRESS.md` was outside
  the worker's allowed paths and delivery boundary; the orchestrator must
  replay the progress-only record after supplying a macOS-compatible runner.

The progress-tool failure occurred before model load and is not a candidate
latency, gate, mechanism, confirmation, or protected-path regression. The
acceptance authority and both paired product draws are green, so the technical
verdict remains WIN.

## Environment and model provenance

- Host: Apple M1 Pro, `applegpu_g13s`, 14 GPU cores, 16 GiB unified memory,
  Metal 4, macOS 26.0 arm64.
- Lease: physical accelerator `CUDA_VISIBLE_DEVICES=0`; no other device was
  inspected or selected.
- Python: 3.11.2 from immutable
  `$HOME/Documents/Infinity/Agent4Kernel/SoundMind/.venv`.
- Packages: MLX 0.31.2, mlx-lm 0.31.3, torch 2.12.1, transformers 5.12.1,
  tokenizers 0.22.2, safetensors 0.8.0, huggingface-hub 1.20.1.
- Model: `Qwen/Qwen3-0.6B`, revision
  `c1899de289a04d12100db370d81485cdf75e47ca`.
- Model manifest: seven files, 1,519,182,365 bytes, SHA256
  `042737e1fdb552bc7cb75b743a1ec5576eaa860eed33d5a25c580ff31734d840`.
- Weights: 311 BF16 safetensors tensors, 751,632,384 elements; runtime reports
  310 BF16 parameters.
- Workload: B=1, greedy `/no_think`, prompt 512, output 128, max context 2048.
- Arm A: `cached-norm-rope-gate-up-compiled-w8-scoped-lmhead`.
- Arm B: exactly `metal-qk-norm-rope`.
- Command-buffer policy, `MLX_MAX_OPS_PER_BUFFER`, and
  `MLX_MAX_MB_PER_BUFFER`: unset in both arms.

No CUDA vendor probe was run because TASK targets Metal, not CUDA. No package
was installed, removed, upgraded, or edited in site-packages.

## Source and evidence hashes

Worker commit: `bc33728edd425149821dee6c40729469496f1411`
(tree `8c49748c2048433a587fde9d37292371b55083d9`), based on
`271effb35b7e8316380f6ba2b35586ac72a1d18a`.

| Worker-owned source | SHA256 |
|---|---|
| `omoe/mlx_candidate_metal_qk_norm_rope.py` | `edc8c7b35991cdb2c4342d2bc053e1d4a6e3993646866e180f6bb4a99ee5c179` |
| `omoe/mlx_runner.py` | `3313d67a0926d865b89c5fe9f31a0a0ce078dd6e49e8978553689b9154cbf322` |
| `scripts/mlx_qk_norm_rope_product_ab.py` | `13a5d185dc2f117f1607e42f8a2cafcb7c945ac6b9e12be4e659ce422293189f` |
| `tests/test_mlx_candidate_metal_qk_norm_rope.py` | `89c4243c8283fdf34a8d487f47036da76c21ea071fef8e0ae6d6e0319032ea8f` |
| `tests/test_mlx_qk_norm_rope_product_ab.py` | `b1c5fb161fd00f4009734046ddae4f4034967229f9fb2c191736e2c62fafb8f8` |
| `vendor/mlx_stage_counter/metal_stage_counter.mm` | `b94f04f7fb011541e77d33943e2a1c56a33b82405a6911c548b6e001498df081` |

| Runtime evidence | SHA256 |
|---|---|
| pre-edit baseline | `efb8c30af73b11302bdef977892e67953548f8e04de2d8117670d9fc4b5a1fcd` |
| pre-edit gate | `727e875c0c6fd5ebebe0752d4e4da1965495ac50110af02972f90417dd385d54` |
| pre-edit control | `2f4acd8ee433523f0eb8b1a7557a797967bfe30036939800674f490120810805` |
| candidate gate | `a5d53c5f9b82c35debf7f8d3926415ccfc561778753b4d5fe824fdf4821b60e7` |
| candidate control | `f6358df7700c2dfccf6d445a1104189fa0cd87c1b18d634e2eefd6554f926a13` |
| corrected mechanism | `0c9822596d207a56d93caf00dfdae67c4cba60d966a8d0a6bdc85492129a9e2d` |
| corrected product | `bbdf1b236695b2eca11dd07d913ecdbbf2904f806d07743831002a62089d0ca8` |
| final default gate | `cea7ac43a6e852c2bb753305c19e7ec10776894c0effb1c0e21071cdb246b51a` |
| final default control | `9472879465648864a90160d44bdc62ad5bd36ab34bbf0bfdac9c13714795cd4b` |
| confirmation mechanism | `9798d5570bf869fa1c725687bbf99c3b018a13167d0e5fd1d0d6e13853dc4bac` |
| confirmation product | `3a4cfdd2fb4bd7b9984f6b45f2e34851418881ccf1d7663d0216cd808f539f1e` |
| progress attempt | `038f96bfd282510c1d71f6c1bef8809a831b7de2d57c7d180a3340a1652a17fc` |

The corrected raw stage-counter JSONL hashes are
`8731d634dac02dad69f83377df596e2bcbe980ff7394630aeeb6879d964246a1`
(A) and
`c43d322b7b061255990137f8801f12aa25da36b3f342c37740c6b2f50f5e7d28`
(B). Confirmation JSONL hashes are
`80fbc91365813fb089e678116efc423b3377d1003352994bdd991098e67d9263`
(A) and
`392679eb913bd31ed83f077df548865237c748de18b53b66ed3ad8c0614eaed3`
(B).

## Recipe outcomes

- `qk-norm-rope-fusion-under-graph=HELD`: the accepted trace exposed the
  per-layer dispatch chains, the one-call fusion removed exactly the predicted
  420 dispatches, and product latency improved 13.46%.
- `cross-backend-norm-rope-cast-parity=HELD`: preserving FP32 normalization,
  explicit BF16 normalized rounding, existing BF16 table rows, and the
  rotate/mul/add order retained 127/128 plus 64/64 quality. The TASK prose's
  FP32-table description was rejected in favor of measured accepted behavior.
- `compile-fusion-of-parity-mandated-seams=HELD`: the already accepted compiled
  parity seams were deepened rather than bypassed; exact cast/order remained
  the correctness contract and the deeper fusion won.
- `residual-add-norm-fusion=NOT_APPLICABLE`: this task froze Q/K
  norm-to-RoPE only and expressly prohibited residual fusion. Its warning
  prevented scope expansion but was not exercised as a candidate.

No new recipe was drafted: the mechanism and transfer lesson are already
captured by the three held recipes, so a new file would duplicate rather than
generalize knowledge.

## Validation and cost

- Initial, after-every-edit, post-graduation, and final
  `python -m omoe.smoke`: PASS.
- Focused tests: **34 passed**.
- `python -m py_compile` for all changed Python source/tests: PASS.
- `python -m orchestrate.task_contract TASK.md --strict`: PASS v2.
- `git diff --check` and staged diff check: PASS.
- Positive candidate gate: GATE PASS.
- Candidate negative control: CONTROL PASS.
- Corrected mechanism: PASS.
- Sole pre-graduation product draw: PASS.
- Default-path positive gate/control: GATE PASS / CONTROL PASS.
- Sole post-graduation confirmation: PASS.
- Worker-owned source committed; `RESULT.md` and every `evidence/**` artifact
  remain ignored/untracked.

Wall time was about 42 minutes from task start through the worker commit, under
the 8-hour budget. Candidate count was one; geometry count was one. Product
draw count was one before graduation plus the one explicitly permitted
confirmation. No measured request was retried, restarted, deleted, reordered,
or redrawn.

TASK-DONE mlx-metal-qk-norm-rope
