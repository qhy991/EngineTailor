---
slug: mlx-metal-megakernel-b4-parity-repair
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: product stability failed one positive block and 11.120% block-ratio CV
metric_name: product_ab_candidate_over_accepted_post_first_ms_per_token_ratio
metric_before: 12.450923724512489
metric_after: 10.800280181075056
metric_direction: lower
sla_target: 0.950
metric_level: L2
cell: 14
gate_module: omoe.gate_mlx
precision: bf16
fp8_baseline_attr:
recipe_outcomes: compile-fusion-of-parity-mandated-seams=HELD;cross-backend-norm-rope-cast-parity=HELD;residual-add-norm-fusion=HELD
stop_reason: UNSTABLE_PRODUCT_AB
summary: Width-specialized TG128 repaired the exact B4 reduction and passed the gate, but the balanced product failed its all-negative-block and CV stability bars.
---

# RESULT — `mlx-metal-megakernel-b4-parity-repair`

## Verdict

**STOP — `UNSTABLE_PRODUCT_AB`.** The exact real B4 failure was captured and
the one-family repair passed the configured correctness gate, but the single
authorized balanced product run did not meet every pre-registered stability
condition. Headline B/A was **0.867428**, yet block 5 was positive at
**1.007641** and the six block ratios had **11.120%** population CV, above the
3% ceiling. The candidate remains registered and default-OFF. No sample was
removed or retried, and no final default promotion/gate was authorized.

## 1. Memory — consulted recipes

- `compile-fusion-of-parity-mandated-seams` — **HELD**. The accepted product
  path already compiles its explicit parity seams. This task attacked the
  measured surviving reduction barrier without reverting to the numerically
  different native fused norm.
- `cross-backend-norm-rope-cast-parity` — **HELD**. The exact B4 capture proved
  that reduction order is part of the parity seam: formula-equivalent sums
  separated by one FP32 ULP on the real activation.
- `residual-add-norm-fusion` — **HELD**. The cited 56 five-launch
  residual/norm boundaries exposed 0.651505 ms/token (5.355%) conservative
  dispatch headroom. Collapsing them produced a strong product median, though
  the frozen stability bar still rejected promotion.

No new recipe was drafted: the transferable lesson is already the mechanism
recorded by `cross-backend-norm-rope-cast-parity` (operation/reduction order is
numerical semantics); the TG128 choice itself is specific to width 1024 on
`applegpu_g13s`.

## 2. Evidence and hypothesis

The reused archive `runs/mlx-metal-megakernel-lite/RESULT.md` measured the
shipping default at 12.165633 ms/token with 962 steady non-view primitives.
Its 56 residual/norm boundaries each used five non-view launches. Four
removable dispatches at 2.908506 us gave:

`56 * 4 * 2.908506 us = 0.651505 ms/token = 5.355% headroom`.

The archived all-TG256 custom family had already shown a favorable
cross-command 12.165633 -> 11.132931 ms/token diagnostic, but sequential B4
fell 64/64 -> 63/64. The focused hypothesis was:

> The retained four-reads-per-thread family is sound, but its width-1024
> TG256 reduction tree differs from accepted MLX `Sum`; specializing only that
> width's threadgroup geometry can restore exact arithmetic while retaining
> one threadgroup per row and the dispatch-removal mechanism.

No census, new kernel family, sidecar, background monitor, or concurrent Metal
measurement was run. Every MLX/Metal command held
`/tmp/ane-m1pro-metal.lock`, used the dispatched venv and pinned model
snapshot, and retained `CUDA_VISIBLE_DEVICES=1`.

## 3. Exact reproduction and first divergence

Untimed B4-only reproduction used the unchanged prompt builder, PyTorch/MPS
reference trajectory, and MLX teacher-forcing helpers. The accepted native
default scored **64/64**. The archived candidate scored **63/64**, differing
only at:

- batch row: zero-based **3** / one-based **4**;
- teacher-forced step: zero-based **4** / one-based **5**;
- reference and accepted token: **12**;
- rejected candidate token: **12165**.

Accepted and candidate captures then observed all **113** residual/RMSNorm
boundaries in that exact model call. The first cross-path and first local
reduction difference were the same boundary:

- layer **2**, boundary **9/113** (zero-based ordinal 8);
- `residual_input_rmsnorm`, width **1024**;
- accepted activation: **0/1024** bitwise differences, first index none;
- BF16 residual: **0/1024** differences, first index none;
- accepted/custom FP32 `Sum`: **1/1** difference, first index **0**;
- accepted/custom RMS factor: **1/1** difference, first index **0**;
- BF16 normalized output at that boundary: **0/1024** differences, first
  index none.

The exact words were accepted `Sum=0x42f5fc93` versus TG256
`Sum=0x42f5fc94`, and accepted factor `0x4038aa8c` versus TG256
`0x4038aa8b`. The residual identity also proves the per-element FP32 squares
were fed from the same BF16 values; the drift arose in their reduction. Across
the failing call, 22 local sum mismatches occurred and all were width 1024;
no local width-128 Q/K reduction mismatch was observed.

Artifacts:

- `evidence/metal-megakernel-b4-reproduction.json`
- `evidence/metal-megakernel-b4-boundary-trace.json`
- `evidence/metal-megakernel-b4-boundary-summary.json`

## 4. Real regression fixture

`omoe/mlx_metal_megakernel_b4_failure_fixture.json` stores the exact row as
lossless base64 little-endian words with dtype and shape metadata. It contains
the real `x`, pending residual delta, FP32 weight, epsilon, accepted MLX
`Sum`, RMS factor, BF16 residual, normalized output, and the rejected TG256
outputs. It replays without loading the model.

The new focused test first replays the accepted seam and checks the committed
accepted bits, then replays the custom Metal kernel including its internal
sum. Before repair it failed solely at the intended custom sum assertion:
`1123417236 != 1123417235`. After repair, the complete focused file reports
**8 passed**, including byte identity for `Sum`, residual, factor, and
normalized output.

## 5. One-family repair

The real-fixture geometry discriminator produced:

| width-1024 schedule | Sum word | accepted Sum | normalized BF16 |
|---|---:|---:|---:|
| TG32 x 4 reads | `0x42f5fc92` | no | exact |
| TG64 x 4 reads | `0x42f5fc94` | no | exact |
| **TG128 x 4 reads** | **`0x42f5fc93`** | **yes** | **exact** |
| TG256 x 4 reads | `0x42f5fc94` | no | exact |

The selected schedule is therefore TG128 for width 1024 and the existing
TG256 for width 128. Both schedules remain runnable in `REDUCTION_VARIANTS`:

- `tg256-reads4` — **REJECTED** by the archived 63/64 B4 result and the real
  fixture's +1-ULP sum;
- `width-specialized-tg` — **KEPT DEFAULT-OFF**, correctness repaired, product
  stability rejected.

The implementation remains one custom Metal family, one threadgroup per row,
with BF16 residual add followed by BF16->FP32 square/sum/RMSNorm and both live
BF16 outputs. W8 qmm, attention, RoPE/cache, and LM head remain separate MLX
kernels. No atomic barrier or cross-threadgroup progress assumption was added.

## 6. Gate and negative control

The sole positive candidate gate, exact target/workload:

| stage | observed | required | result |
|---|---:|---:|---:|
| main teacher-forced | **127/128** | >=127/128 | PASS |
| sequential B4 | **64/64** | 64/64 | PASS |
| split-prefill | **2/2** | 2/2 | PASS |
| Paris | `Paris` | `Paris` | PASS |

The command printed **`GATE PASS`**. Timing samples were
`[14.457791, 14.294893, 14.501682, 14.816235, 14.338754]` ms/token, median
**14.457791 ms/token**, and candidate gate peak memory was
**2,415,689,836 bytes**.

The sole negative control convicted **0/128 + 0/64** and printed
**`CONTROL PASS`**.

## 7. Balanced product A/B and judgment

The exact schema-v2 command ran once: 3x ABBA + 3x BAAB, 12 samples per arm,
with no removal or retry. Artifact:
`evidence/metal-megakernel-b4-parity-product-ab.json`.

| metric (median) | accepted A | candidate B | B/A | delta |
|---|---:|---:|---:|---:|
| post-first ms/token | 12.450924 | 10.800280 | **0.867428** | **-13.257%** |
| TTFT ms | 809.146604 | 768.568813 | 0.949851 | -5.015% |
| request e2e ms | 2407.057250 | 2175.674375 | 0.903873 | -9.613% |

Peak memory is reported from the configured candidate gate above; the product
schema records the 16-GiB device capacity but does not expose a paired process
peak counter.

The six product block ratios were:

`[0.856929, 0.883053, 0.692802, 0.875275, 1.007641, 0.798968]`.

Their population CV was **11.1196%** (sample CV 12.1810%). For completeness,
raw-sample post-first CV was 13.8464% for A and 8.5240% for B. Therefore:

- headline B/A <=0.950: **PASS**;
- all six block ratios <1.000: **FAIL** (block 5 = 1.007641);
- CV <=3%: **FAIL**;
- TTFT regression <=3%: **PASS** (candidate improved 5.015%);
- request-e2e regression <=3%: **PASS** (candidate improved 9.613%).

The frozen product sign/CV conditions decide `STOP UNSTABLE_PRODUCT_AB`.
The strong median does not override them.

## 8. Verification and delivery

- strict task-contract validation: **PASS**;
- focused Metal tests: **8 passed**;
- final `python -m omoe.smoke`: **SMOKE PASS**;
- `git diff --check`: **PASS**;
- default remains
  `cached-norm-rope-gate-up-compiled-w8-scoped-lmhead`;
- no oracle, gate, harness, benchmark, profiler, or threshold was edited;
- root `RESULT.md` and `evidence/**` remain uncommitted for the orchestrator.

TASK-DONE mlx-metal-megakernel-b4-parity-repair
