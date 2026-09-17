---
slug: qwen35-postcombo-pending-delta-add-rmsnorm-v1
verdict: STOP
gate: n/a
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: aggregate_decode_tokens_per_s
metric_before: 1118.093460934
metric_after: n/a
metric_direction: higher
sla_target: 1.03
metric_level: L2
cell: qwen35-122b-a10b-postcombo-b16-b32-32k-decode
gate_module: omoe.gate_qwen35_moe
precision: fp8
fp8_baseline_attr: checkpoint_native_block_fp8
recipe_outcomes: residual-add-norm-fusion=HELD;walloss-b200-pointwise-portfolio=DID_NOT_HOLD;cross-backend-norm-rope-cast-parity=HELD;zeros-like-preserve-format-keeps-stride-permutation=NOT_APPLICABLE;closure-inventory-reachability-probe=HELD;native-fragment-reachability-gates-fuse=HELD;attn-backend-gputime-under-graph=HELD;fixed-contract-vla-megagraph-ladder=HELD;single-launch-bytes-set-the-bandwidth-roofline=HELD;ceiling-estimates-expire-when-the-tip-moves=HELD
direction_id: postcombo-pending-delta-add-rmsnorm
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: The first integrated 96-site CUDA-graph attempt reached exact warm/capture counts but failed stable self-replay because a mutated residual input was not proven overwritten before the next replay; the pre-registered first-capture-failure rule ends the direction without retry.
direction_evidence: RESULT.md,runs/qwen35-postcombo-pending-delta-add-rmsnorm-v1/source-inventory.json,runs/qwen35-postcombo-pending-delta-add-rmsnorm-v1/flashinfer-source.md,runs/qwen35-postcombo-pending-delta-add-rmsnorm-v1/probe.json,runs/qwen35-postcombo-pending-delta-add-rmsnorm-v1/capture-failure.md,runs/qwen35-postcombo-pending-delta-add-rmsnorm-v1/rejected-source.diff,runs/qwen35-postcombo-pending-delta-add-rmsnorm-v1/final-checks.md
direction_reopen_trigger: A newly dispatched contract that explicitly authorizes a fresh implementation attempt after proving the production embedding overwrites the first mutable residual buffer on every graph replay.
summary: The exact-shape FlashInfer probe projected above the 3% bar, but the first integrated capture failed stable self-replay; rejected source was removed and immutable A remains the only runtime path.
accepted_a_aggregate_decode_tokens_per_s: 1118.093460934
model_loaded: false
candidate_metrics_available: false
paired_e2e: n/a
TESTED_STOP: true
MEASURED_STOP: true
---

# RESULT — pending-delta residual-add/RMSNorm

## Verdict

**STOP / TESTED_STOP / MEASURED_STOP.** The model-load-free production-shape
screen admitted the direction, but the first implementation-level CUDA-graph
test failed the required stable self-replay contract after reaching exactly 96
warm calls and 96 capture calls. TASK.md pre-registers that first capture
failure as terminal without retry. No 122B model load, paired e2e benchmark,
configured benchmark, or full gate was performed after it.

The rejected implementation is preserved exactly in
`runs/qwen35-postcombo-pending-delta-add-rmsnorm-v1/rejected-source.diff`
(SHA-256 `a6a89ff2d0b48bea69b226bbce85535c4acbd63811796714172fadb885e00421`).
It was removed from the live tree. Source at worker commit `5559b9156` is
identical to immutable dispatch A `77c88f4e7002eb660d2b03e59eedb345eb156a72`;
the commit is source-neutral and exists only to satisfy the candidate-worker
handoff protocol. No rejected runtime selector, helper, test, or alternate loop
is retained.

## Distilled contract

- Outcome: replace exactly the 96 dependency-closed BF16 residual-add to
  zero-centered-RMSNorm boundaries with installed FlashInfer
  `gemma_fused_add_rmsnorm`, only if the full path clears 3% and the unchanged
  gate passes.
- Non-goals: layer-0 input norm, Q/K norms, GDN gated norms, attention, MoE,
  activation quantization, reference/negative-control/layer-logit semantics,
  package mutation, another direction, or another GPU.
- Authorities: `.task-contract.json` owns workload/gate/bar; commit
  `77c88f4e7` owns A; `.gpu-lease` owns physical GPU2; the exact captured probe
  owns admission; the unchanged gate would own final correctness.
- Invariants: distinct contiguous BF16 residual and delta, byte-exact residual
  addition, one residual authority, overwrite-before-read on every replay,
  zero Python replay entry, stable graph-local storage, and exact selector-off A.
- Failure semantics: any capture/reset/determinism red ends this bounded task.

## Five-step decision protocol

### 1. Memory

I read the repository philosophy/worker rules, `recipes/INDEX.md`, relevant
`EXPERIENCE.md` entries, the campaign objective/plan/evidence, the CUDA and OMoE
profiling skills, and all ten declared recipes. The relevant memory predicts
that dependency-closed byte removal can win, while launch cuts alone are often
sub-linear under graph replay; exact reachability, BF16 cast order, owned
buffers, size-specific timing, and paired product evidence remain mandatory.

Dispatch identity was re-established before using inherited evidence:

| Authority | Observed SHA-256 / identity | Required | Result |
| --- | --- | --- | --- |
| `HEAD`, `.task-base` before work | `77c88f4e7002eb660d2b03e59eedb345eb156a72` | same | PASS |
| dispatch tree | `d252d8a5c8c4dae5fd73406cdb634954d26051cd` | same | PASS |
| predecessor profile RESULT | `cbc40a93667bd8d0d7e240772cedd18d690fa3dcca05d6f4c5dd903eb5da4b17` | same | PASS |
| predecessor vendor env | `194ede85e45bc5fe0e261999a46f73e8341621fa2bc99751af07f447b0de7ba3` | same | PASS |
| predecessor profile summary | `a36deddc6e6c57cca394614e2f3cf1f913f646279b22221e85dcc7e1f474f27b` | same | PASS |
| predecessor capture reachability | `994edb0943386376ad3471163545918f175efa6298a7148073628a180e0bfbfb` | same | PASS |
| predecessor norm RESULT | `d555cc9a60deb8842b9cc221bf51c128397508343762c476823aebb65a936e72` | same | PASS |
| optimization intake | `b3f5eb1ddfd713ab5087f61fd95526e08f8b1cc4a3cf7d1812ff3ad503093b43` | same | PASS |

The five predecessor files are excluded from the worker projection, so their
committed bytes were read from `main:<path>`; dirty-main source was never used.
Archived standalone norm/MoE candidate source was absent from dispatch A.

### 2. Evidence

The inherited exact accepted-tip B16 graph profile names the broad exposure:
ordinary mean-based norms cost `1.019916 ms/step` (`4.81%`) and the float
pointwise multiply/add family costs `0.670944 ms/step` (`3.16%`). The graph is
GPU-busy (`2466.337 ms` CUDA versus `2466.425 ms` wall over 128 steps), so this
is device-work/traffic fusion, not a host-gap claim. Those families cover more
than the nominated seams and overlap; they were not added together. The fresh
96-site captured screen below replaced them as the admission evidence.

The required vendor probe recorded Python 3.12.3, PyTorch 2.11.0+cu130,
FlashInfer 0.6.14, DeepGEMM 0.1.4.post1, Triton 3.6.0, and sgl-kernel 0.4.4.
No package or installed source was changed.

### 3. Hypothesis

At exact B16/B32 `H=3072`, carrying one owned `(residual, pending_delta)` pair
and consuming it with installed Gemma fused-add/RMSNorm at all 96 reached seams
should remove 960 captured child launches plus one BF16 tensor round trip per
seam. If the exact captured saving exceeds the `1.250404 ms` combined-step
requirement, the same production graph should improve aggregate decode
throughput by at least 3% while retaining byte-exact residual state.

Falsifiers were any alias/layout/ownership error, residual mismatch, excessive
ULP drift, missing reachability, capture/reset/determinism failure, projection
below bar, paired row regression, or red full gate.

### 4. Try

#### Exact 96-site source and ownership inventory

The accepted single Qwen loop yields this complete partition:

| Role | Count | Producer -> consumer | Mutation disposition |
| --- | ---: | --- | --- |
| attention delta -> post-attention norm | 48 | `_gdn`/`_full_attention` projection -> same-layer post-attention norm | Safe only after runtime nonalias/contiguity proof; delta has one consumer. |
| prior MoE delta -> next input norm | 47 | layer 0..46 `_moe` -> next layer input norm | Safe only on candidate path; layer-logit capture must retain accepted materialized `h`. |
| final MoE delta -> final norm | 1 | layer-47 `_moe` -> final zero-centered norm -> last-token/lm-head | Safe only after runtime ownership proof; delta has one consumer. |
| **eligible total** | **96** | `48 + 47 + 1` | Candidate closure. |
| layer-0 input norm | 1 | embedding -> layer-0 input norm | **Excluded:** no pending delta; remains standalone. |
| full-attention Q/K norms | 24 | 12 Q + 12 K norms | **Excluded:** no residual-add predecessor; Q shares live Q/gate storage. |
| GDN gated norms | 36 | one per linear-attention layer | **Excluded:** gated one-centered semantics, no residual-add predecessor. |
| **excluded total** | **61** | `1 + 24 + 36` | Unchanged. |

Production tensors are contiguous BF16 with logical shapes/strides
`B16=[16,1,3072]/[3072,3072,1]` and
`B32=[32,1,3072]/[3072,3072,1]`; the helper views are
`[B,3072]/[3072,1]`. Each tensor is 98,304 bytes at B16 and 196,608 bytes at
B32. All selectively loaded zero-centered norm weights are contiguous BF16
`[3072]/[1]`. The B16/B32 `empty_like` and `zeros_like` audit produced owned,
contiguous, nonaliasing allocations. Candidate pending buffers require no
`*_like` allocation: ownership transfers from the attention/MoE producer.

Reference, negative control, and layer-logit capture must execute the unchanged
loop with zero fused calls. KV/GDN state (`k`, `v`, `conv`, `recurrent`,
`length`), graph inputs, routing, attention, quantization, and logits do not
alias or observe the proposed pending buffers. The exact machine-readable
inventory is `source-inventory.json`.

#### Installed FlashInfer audit

FlashInfer 0.6.14 exposes
`gemma_fused_add_rmsnorm(input, residual, weight, eps=1e-6,
enable_pdl=None) -> None`, registered with both `input` and `residual` mutated.
The public wrapper supplies `weight_bias=1.0`, matching Qwen's zero-centered
`(1 + weight)` multiplier. The installed path has `_USE_CUDA_NORM=False` and
uses the CuTe implementation. Explicit PDL false and true reach separate
cached kernels; the SM100 PDL body uses grid dependency wait/signal.

The CuTe kernel forms the add in FP32, stores the BF16-rounded sum to residual,
but normalizes the unrounded FP32 sum. The accepted path normalizes the
BF16-rounded residual. This predicts small output ULP differences even when
residual bytes are exact; only the full gate could accept them. Exact installed
paths, signatures, dispatch facts, and four source hashes are in
`flashinfer-source.md`.

#### Model-load-free exact-shape correctness

All 96 exact checkpoint norm weights were selectively read from shard 39; the
122B model was not loaded. PDL false and true produced identical results.

| Batch | Elements across 96 sites | Residual byte equality | Output ULP histogram vs BF16-rounded-residual oracle | Max ULP | Nonalias/deterministic/input+residual mutated/weight unchanged |
| --- | ---: | --- | --- | ---: | --- |
| B16 | 4,718,592 | 96/96 PASS | `0: 3,648,746; 1: 1,069,845; 2: 1` | 2 | PASS for both PDL arms |
| B32 | 9,437,184 | 96/96 PASS | `0: 7,300,629; 1: 2,136,555` | 1 | PASS for both PDL arms |

The generated fused symbol was the SM100 FlashInfer/CuTe
`...fused_add_rmsnormFusedAddRMSNormKernel...3072...` kernel. Capture/replay,
synthetic reset, and self-replay passed in the source-free screen. Every raw
sample, output/residual hash, pointer/stride audit, per-site histogram, and
kernel symbol is retained in `probe.json`.

#### Cold-L2 and captured-chain timing

Resets and 256 MiB cache thrashing were outside every cold-L2 timed span. The
captured chain used 30 alternating-order raw samples per batch/PDL arm. Median
CUDA-event results were:

| Batch | PDL | Cold single seam A -> B (ms) | Captured 96-site A -> B (ms) | Captured saving (ms) | Launches A -> B |
| --- | --- | ---: | ---: | ---: | ---: |
| B16 | false | 0.180160 -> 0.034336 | 2.426208 -> 0.267360 | 2.158848 | 1056 -> 96 |
| B16 | true | 0.148496 -> 0.030352 | 2.795536 -> 0.295648 | 2.499888 | 1056 -> 96 |
| B32 | false | 0.146208 -> 0.029712 | 2.827840 -> 0.310800 | 2.517040 | 1056 -> 96 |
| B32 | true | 0.152352 -> 0.030288 | 2.812256 -> 0.295120 | 2.517136 | 1056 -> 96 |

Logical boundary-minimum activation traffic, explicitly **not** a DRAM
counter, was B16 `47,185,920 -> 37,748,736` bytes and B32
`94,371,840 -> 75,497,472` bytes across 96 seams. That removes exactly one
tensor per seam: 9,437,184 B at B16 and 18,874,368 B at B32. Measured DRAM
traffic is `null`; no datasheet-bandwidth claim is made.

Using `aggregate_tokens_per_s = 48,000 / (B16_ms + B32_ms)`, accepted A's
combined denominator is `42.930529 ms/step`; a 3% win requires `1.250404 ms`.

| PDL | Projected B16 B/A | Projected B32 B/A | Projected aggregate B/A | Projected aggregate tok/s | Admission |
| --- | ---: | ---: | ---: | ---: | --- |
| false | 1.126098 | 1.119097 | **1.122223** | 1254.749729 | PASS |
| true | 1.148986 | 1.119102 | **1.132320** | 1266.039647 | PASS |

The projection includes the captured graph effect, the one remaining first
norm, zero production copies, and zero replay selector cost. It is an admission
screen, not an e2e result.

#### First integrated capture attempt

The one authorized implementation reused the accepted loop through temporary
capture-only producer/norm bindings and chose explicit PDL false. The focused
test command was:

```bash
python -m unittest -v tests.test_qwen35_moe_add_rmsnorm
```

The selector, binding-flow, and exception-restoration tests passed. The
48-layer graph test reached `{"warm": 96, "capture": 96}`, restored the Python
bindings, then failed on its second replay at
`torch.equal(first, captured_output)`. The fused primitive had mutated the
static first residual input, and this discriminator did not regenerate that
buffer inside the graph before the next replay. Production embedding is
intended to overwrite it, but changing the fixture or advancing to the full
model would be a second attempt. The task expressly forbids that retry.

The exact failure, hashes, and bounded mechanism are in `capture-failure.md`.
The exact failing source is in `rejected-source.diff`; a later unexecuted
fixture adjustment was discarded and is not evidence.

### 5. Judge

The microkernel and projection hypotheses remain promising, but the complete
candidate did not establish the mandatory overwrite-before-read/self-replay
invariant. The registered direction therefore ends `TESTED_STOP / MEASURED_STOP`.
No candidate performance or correctness claim exists, no selector is retained,
and accepted A remains the only default and rollback.

Reopen only under a new dispatch that authorizes a fresh implementation attempt
and first proves that the captured embedding producer overwrites the exact
first residual allocation on every replay. That evidence would reopen the
experiment; it would not itself establish a win.

## Acceptance authorities

The task's terminal stop rule made all post-integration model authorities
inapplicable:

| Authority | Status | Reason |
| --- | --- | --- |
| one-load paired B16/B32 A/B | n/a | stopped at first integrated capture failure |
| configured benchmark | n/a | no qualified/default-on candidate |
| configured FP8 gate | n/a | no proposed source default; no model load after terminal failure |
| negative control / Paris / global >=98% | n/a for candidate | would have been owned by the unchanged gate |

The archived accepted A remains `1118.093461` aggregate tok/s, B16
`829.910300`, B32 `1352.989070`, with the predecessor full FP8 gate PASS. Those
are pinned Phase-0 facts, not a fresh candidate gate or paired result.

## Final verification

After removing all rejected source:

- compiled task contract: **PASS (v2)**;
- focused accepted-source tests: **12/12 PASS**;
- `python -m omoe.smoke`: **SMOKE PASS**;
- warnings-as-errors oracle guard: **PASS**;
- `git diff --check`: **PASS**;
- live source diff versus dispatch base: **none**.

The exact commands are in `final-checks.md`. No CUDA or model command was run
during finalization.

## Recipe outcomes

- `residual-add-norm-fusion=HELD`: exact captured fusion removed 960 child
  launches and meaningful device time, but the conditional recipe correctly
  leaves product acceptance to capture/e2e evidence.
- `walloss-b200-pointwise-portfolio=DID_NOT_HOLD`: its graph-static
  overwrite/ownership precondition failed in the first integrated
  discriminator, so the Wall-OSS end-to-end win did not transfer here.
- `cross-backend-norm-rope-cast-parity=HELD`: FlashInfer's unrounded-FP32 norm
  order changed about 22.6% of BF16 outputs by 1 ULP (one B16 value by 2 ULP),
  proving that cast/order parity must remain a gate falsifier.
- `zeros-like-preserve-format-keeps-stride-permutation=NOT_APPLICABLE`: no
  candidate buffer was allocated via `*_like`; the mandated widest-row audit
  nevertheless proved all inspected B16/B32 like allocations contiguous and
  nonaliasing.
- `closure-inventory-reachability-probe=HELD`: the static partition established
  all 96 eligible and 61 excluded roles before runtime integration.
- `native-fragment-reachability-gates-fuse=HELD`: call counts, not selector
  state, proved exactly 96 warm and 96 capture invocations; replay did not
  re-enter Python.
- `attn-backend-gputime-under-graph=HELD`: CUDA-event captured-chain time, not
  eager wall advantage, owned the admission projection.
- `fixed-contract-vla-megagraph-ladder=HELD`: stable graph ownership was an
  explicit rung, and the first red replay invariant stopped further coarsening.
- `single-launch-bytes-set-the-bandwidth-roofline=HELD`: the probe measured a
  cold-L2 control and back-to-back graph chain, separated logical from DRAM
  traffic, and made no datasheet roofline claim.
- `ceiling-estimates-expire-when-the-tip-moves=HELD`: a fresh exact-tip 96-site
  projection replaced the broad inherited profile envelope before source
  integration.

## Evidence manifest and delivery state

| Artifact | SHA-256 | Purpose |
| --- | --- | --- |
| `vendor-env.md` | `89a1fc6729636200b312264ca3712c85c570ab57c5ea14547ef2959ccc9fa426` | pinned package inventory |
| `source-inventory.json` | `8d187979ba3645d081fcc1f5d371a6f21c7f92ac448c8f50643d6617d3a6bb1b` | exact 96/61 source and ownership partition |
| `flashinfer-source.md` | `ce98af931cd958a87970d2fe3e1d431bc0a082355407ed0b2d11600b7c90546e` | installed API/source audit |
| `probe.json` | `89247bb2e168864261b8a005e6f74ed46d58b6c7f4fa6d1189ee42e2fd19d2fa` | all B16/B32 PDL raw samples, numerics, capture, traffic, symbols, projection |
| `capture-failure.md` | `5962db72fab472edafd91f4a7c809e94fc051ed14b9af05857f9da8a105e91e2` | terminal implementation failure |
| `rejected-source.diff` | `a6a89ff2d0b48bea69b226bbce85535c4acbd63811796714172fadb885e00421` | exact rejected source delta |

- worker-owned source commit: `5559b9156` (empty/source-neutral STOP commit)
- runtime/source diff versus dispatch base: none
- RESULT and `runs/**`: present and uncommitted for supervisor archive
- model load / paired benchmark / configured benchmark / gate: not performed
- external trace over 50 MiB: none

TASK-DONE qwen35-postcombo-pending-delta-add-rmsnorm-v1
