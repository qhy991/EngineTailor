---
slug: qwen35-postcombo-redelivery-profile-v2
verdict: WIN
gate: PASS
default_on: true
win_bar_met: true
strategic_merge: false
regressions: none
metric_name: aggregate_decode_tokens_per_s
metric_before: 763.1209907894175
metric_after: 1118.093460933543
metric_direction: higher
sla_target: 1084.868486
metric_level: L2
cell: qwen35-122b-a10b-postcombo-b16-b32-32k-decode
gate_module: omoe.gate_qwen35_moe
precision: fp8
fp8_baseline_attr: checkpoint_native_block_fp8
recipe_outcomes: attention-decode-kernel-swap=HELD;attn-backend-gputime-under-graph=HELD;decode-attention-context-bucket-graph=NOT_APPLICABLE;sdpa-layout-dispatch=HELD;native-fragment-reachability-gates-fuse=HELD;bitexact-triton-needs-scalar-lowering-sm100=HELD;ceiling-estimates-expire-when-the-tip-moves=HELD;decode-body-fp8-layer-mask=HELD
direction_id: qualified-attention-quant-composition-redelivery
direction_outcome: TESTED_WIN
direction_reason_code: MEASURED_WIN
direction_reason: Exact guard-clean attention plus activation-quant redelivery on literal leased GPU2 preserved the frozen qualification hashes, passed the configured FP8 gate at 0.9825 agreement, and reproduced 1118.093461 aggregate tok/s with both B16 and B32 above their owner floors.
direction_evidence: RESULT.md,runs/qwen35-postcombo-redelivery-profile-v2/gate.json,runs/qwen35-postcombo-redelivery-profile-v2/paired-reproduction.json,runs/qwen35-postcombo-redelivery-profile-v2/benchmark.json,runs/qwen35-postcombo-redelivery-profile-v2/profile-summary.json,runs/qwen35-postcombo-redelivery-profile-v2/capture-reachability.json,runs/qwen35-postcombo-redelivery-profile-v2/profile-graph-b16.external.json
direction_reopen_trigger:
summary: Exact default-on attention-plus-activation-quant composition passes the full GPU2 FP8 gate, reproduces 763.121 to 1118.093 aggregate tok/s, clears both row floors, and leaves a bounded fresh post-32K profile.
aggregate_decode_tokens_per_s: 1118.093460933543
baseline_aggregate_decode_tokens_per_s: 763.1209907894175
b16_decode_tokens_per_s: 829.910300401203
baseline_b16_decode_tokens_per_s: 576.2632736003856
b32_decode_tokens_per_s: 1352.9890697761439
baseline_b32_decode_tokens_per_s: 910.7818747565914
configured_benchmark_aggregate_decode_tokens_per_s: 1117.7794489263472
global_teacher_forced_agreement: 0.9825
negative_control_agreement: 0.5
negative_control_convicted: true
paris_probe_contains_paris: true
norm_core_recoverable_gpu_busy_share: 0.06915775709945693
TESTED_WIN: true
MEASURED_WIN: true
---

# RESULT — exact Qwen3.5 post-composition redelivery and profile

## Verdict

**WIN / TESTED_WIN / MEASURED_WIN.** The exact guard-clean paged-attention
commit `11d85b7b7698ecdf4e06dfecac6a9cdcff346154` followed by the exact
activation-quant commit `e0844c2c0dd51c9acceb58cca797546d477050fc` is now
default-on at worker tip `d780692397c284126dd4267814f55224d2a6598e`. The
configured FP8 gate printed **`GATE PASS`** on the literal GPU2 lease. The
one-model-load paired reproduction cleared the aggregate and both row floors,
the unchanged configured benchmark independently cleared them again, and the
fresh accepted-composition profile is bounded and archived.

## Distilled contract

- Outcome: place exactly the two already-qualified components on the current
  campaign substrate and re-establish their correctness, throughput, capacity,
  and post-composition profile boundary.
- Non-goals: no norm implementation, third mechanism, package/site-package
  mutation, alternate GPU, oracle/judge/harness edit, or relaxed acceptance.
- Authorities: `.task-contract.json` owns gate/workload/floors; `.gpu-lease`
  owns the device; the two named commits own source; the configured gate owns
  correctness; paired and configured benchmark artifacts own performance.
- Invariants: only the five task-owned source/test paths change; stock and
  composed arms share one model load and exact state; all five alternating
  samples, hashes, CUDA totals, wall totals, and capacity rows are retained.
- Failure semantics: any guard, focused test, gate, frozen-hash, row-floor,
  capacity, or bounded-profile failure would make this STOP/FAIL with no
  partial composition retained.

## Five-step decision protocol

### 1. Memory

I read `PHILOSOPHY.md`, `.task-contract.json`, `TASK.md`, the campaign
`OBJECTIVE.md`, relevant `EXPERIENCE.md` entries, both accepted component
RESULTs, the predecessor v1 RESULT, `recipes/INDEX.md`, and all eight declared
recipes. The original composition artifact at
`$HOME/ane-qwen35-attention-quant-composition-v1/runs/qwen35-attention-quant-composition-v1/paired-composition.json`
matched the required SHA-256
`f467d5587baeab2b41ce55c56f8a6457ca0e7901eab44aa220ced8aec60068ba`.

The initial smoke passed. The required vendor probe matched the campaign-start
package inventory: Python 3.12.3, PyTorch 2.11.0+cu130, FlashInfer 0.6.14,
DeepGEMM 0.1.4.post1, Triton 3.6.0, sgl-kernel 0.4.4, and flash-attn Cute
0.0.0. The only report differences were timestamp/worktree-local asset paths
and absence of the optional derived `vendor/deep_gemm_omoe` cache in this
minimal worktree. No dependency was installed, upgraded, or edited.

### 2. Evidence

The two independently accepted components established the exact lever:

- guard-clean paged attention: `763.465479 -> 885.123553 tok/s`, B16 role
  saving `2.902348 ms/step`, full gate agreement `0.9825`;
- guard-clean exact activation quantization: `762.970259 -> 929.487985 tok/s`,
  byte-identical quant/scales and downstream public FP8 GEMM, full gate PASS.

The frozen composition measured `763.295789 -> 1118.421119 tok/s` (+46.525%),
B16 `830.099433`, and B32 `1353.518138`. The predecessor source-exact replay
reached `1120.847699 tok/s`; its only terminal defect was protected admission
on a GPU1 lease, before model load. These facts fund exact redelivery, not a
new search direction.

### 3. Hypothesis

Because every in-scope dispatch-base blob exactly matched the original pair's
parent, applying the two commits in order should reproduce the qualified
composition with no substrate adapter. Falsifiers were any cherry-pick
conflict, source/blob mismatch, AST warning, component-test failure, frozen
qualification-hash drift, throughput floor miss, capacity failure, profile
archive overflow, or anything other than the configured terminal `GATE PASS`.

### 4. Try

The commits replayed without conflict as worker commits `4ce88e5cf` and
`d78069239`. The final tree is
`d252d8a5c8c4dae5fd73406cdb634954d26051cd`, byte-for-byte identical to the
prior exact replay. The dispatch-base binary diff SHA-256 is
`67ab73c440da9c473633d6401c6707df3c8d2f9f0514b50a2ca8c9945d258cd9`.
It changes exactly:

- `omoe/backends/attention.py`
- `omoe/backends/qwen35_moe.py`
- `omoe/backends/qwen35_quant.py`
- `tests/test_qwen35_moe_attention.py`
- `tests/test_qwen35_moe_quantize.py`

Smoke passed after each component and at final tip. Before model load, the
compiled task contract and dispatch-base warnings-as-errors AST guard passed.
All 13 focused tests passed: eight attention page/layout/GQA/reset/local-seam
checks and five activation-quant byte-identity/rollback/unsupported-input/
downstream-GEMM checks.

### 5. Judge

Every configured authority is green, so the hypothesis is accepted as a WIN.

## Correctness authority

Exact command:

```bash
ANE_PREFILL_GEMM=fp8 python -m omoe.gate_qwen35_moe \
  --fp8-baseline-attr=checkpoint_native_block_fp8
```

The command ran unchanged with `.gpu-lease == CUDA_VISIBLE_DEVICES == "2"` and
printed **`GATE PASS`**:

- global teacher-forced agreement: **393/400 = 0.9825**;
- B1/B16/B32 agreement: 15/16, 125/128, 253/256;
- Paris probe: PASS;
- negative control: convicted at 4/8 = 0.5 agreement;
- B16/B32 tokens, state, snapshot/restore, reset, and capacity: PASS;
- composed long-graph hashes: B16 `d99b02f9...`, B32 `4140feaf...`.

Gate artifact SHA-256:
`2cddcd32be1d9d1b3ec430ec7973969e637febad8a56a2f4159f1d790b3617ee`.

## One-model-load paired reproduction

The reused/adapted v1 runner enforced literal GPU2, source/original-artifact
identity, pairwise graphs, five alternating samples per arm, and all four
frozen qualification hashes. Every sample/order and both CUDA and wall totals
are retained.

| Row | Stock | Composed | Required floor | Result |
|---|---:|---:|---:|---|
| B16 decode tok/s | 576.263274 | **829.910300** | 813.497444 | PASS |
| B32 decode tok/s | 910.781875 | **1352.989070** | 1326.447775 | PASS |
| Aggregate tok/s | 763.120991 | **1118.093461** | 1084.868486 | PASS |

The aggregate gain is **+46.5159%**. Capacity passed with estimator safety
margins of 39.556 GB (B16) and 23.451 GB (B32); observed peak reserved memory
was 149.508 GB and 176.295 GB. Artifact SHA-256:
`cb93770adf3abf42ad439848aefecb52dee5f1c5eaeb07e4cf8e3534c7b8a44e`.

## Exact configured benchmark

Exact unchanged command:

```bash
python -m omoe.bench_qwen35_moe --context 32768 \
  --batch-sizes 16 32 --decode-steps 128 --repeats 5
```

No attention/quant override was present, proving source-default behavior.

| Row | Median CUDA ms/batch-step | CUDA tok/s |
|---|---:|---:|
| B16 | 19.268261 | **830.381114** |
| B32 | 23.673647 | **1351.714001** |
| Aggregate median-five | — | **1117.779449** |

Aggregate p10/p90 were `1117.674102 / 1117.792338 tok/s`. Artifact SHA-256:
`47d2d9558ac11c7d5a1c84f0c0ea64010f57a0161992dac786216a46ac98cff2`.

## Fresh post-composition profile

The exact configured benchmark collected Kineto on a real post-32768 B16
state with the accepted source-default composition. One profile replay covered
all 128 graph steps. Throughput and latency use CUDA events and benchmark wall
time, never eager per-op wall time.

Top kernel families by summed GPU self-time:

| Family | Launches / 128 steps | GPU ms | GPU-busy share |
|---|---:|---:|---:|
| CUTLASS block-FP8 dense GEMM | 38,400 | 438.284 | 16.14% |
| FP8/FP8 expert BMM | 6,144 | 393.342 | 14.49% |
| FlashInfer paged attention | 1,536 | 252.935 | 9.32% |
| BF16/FP8 expert BMM | 6,144 | 222.151 | 8.18% |
| direct-copy/cast kernel | 49,408 | 163.208 | 6.01% |
| RMS mean reduction | 20,096 | 130.549 | 4.81% |
| float pointwise multiply | 41,728 | 85.881 | 3.16% |
| exact `rcp.rn` activation quantizer | 44,544 | 68.708 | 2.53% |

The complete mutually exclusive device-self-time buckets were: cast/copy
`32.228%` over 208,641 launches, reduction `10.588%` over 60,160, pointwise
`10.156%` over 167,936, and other `47.028%` over 109,312. Total summed device
self-time was `2714.925 ms` across 546,049 launches. B16 benchmark elapsed was
`2466.337 ms` CUDA versus `2466.425 ms` wall (`1.000036x`; `0.088 ms` gap).
Summed Kineto self-time is `1.10079x` CUDA elapsed because independent kernels
overlap; it is an attribution denominator, not a wall-time claim.

Direct instrumentation of the actual graph capture observed exactly:

| Role | Calls/forward | Calls/captured 128-step body |
|---|---:|---:|
| ordinary decoder RMSNorm | 96 | 12,288 |
| Q/K per-head RMSNorm | 24 | 3,072 |
| GDN gated RMSNorm | 36 | 4,608 |
| final RMSNorm | 1 | 128 |
| paged full attention | 12 | 1,536 |
| activation quant candidate | 348 | 44,544 |
| activation quant fallback | 0 | 0 |

Warmup and capture counts matched independently; replay did not re-enter any
Python seam, and the replay hash matched frozen B16 qualification. Thus flag
state is not being mistaken for reachability.

The conservative norm core—157 mean reductions, 157 squares, and 157 reciprocal
square roots per step—used `187.758 ms` over 128 steps, or **1.466860 ms/step
and 6.9158% of profiled GPU-busy time**. This excludes casts and remaining norm
pointwise work. B32 cleared its exact row floor and the paired composition
scaled in the same direction, so no ranking-change signal justified a second
large trace.

The raw B16 graph trace is 566,167,686 bytes, so it was externalized to
`$HOME/ane-data/external-evidence/qwen35-postcombo-redelivery-profile-v2/profile-graph-b16.json`
with SHA-256
`f49c617dec53f70cee0bb1f6dfbda44fe75a024e2addcc8236b0a622b5b0cbb4`.
Only its URI/hash/size manifest remains under the task run; the bounded eager
trace and collectable summary remain local. `profile-summary.json` SHA-256 is
`a36deddc6e6c57cca394614e2f3cf1f913f646279b22221e85dcc7e1f474f27b`.

## Recipe outcomes

- `attention-decode-kernel-swap=HELD`: the original short-B1 ANTI preconditions
  are flipped by B16/B32, real 32K paged KV, and graph-compatible fixed lengths;
  the exact composed A/B reproduced the accepted attention gain.
- `attn-backend-gputime-under-graph=HELD`: all ranking and latency evidence uses
  captured-graph CUDA/Kineto time; eager wall is not used as a graph claim.
- `decode-attention-context-bucket-graph=NOT_APPLICABLE`: live context is truly
  32768..32895, not a short prefix hidden inside a much larger maximum buffer.
- `sdpa-layout-dispatch=HELD`: explicit NHD BF16 pages reached the intended
  FlashInfer paged kernel exactly 12 times/step rather than a silent fallback.
- `native-fragment-reachability-gates-fuse=HELD`: capture-time counters proved
  12 attention and 348 fast quant calls/step, zero quant fallbacks, and no
  Python re-entry during replay.
- `bitexact-triton-needs-scalar-lowering-sm100=HELD`: the exact `rcp.rn.f32`
  quantizer retained every frozen qualification hash and downstream byte
  contract; no approximate reciprocal was substituted.
- `ceiling-estimates-expire-when-the-tip-moves=HELD`: the norm ceiling was
  remeasured at the accepted composition tip rather than copied from the stale
  pre-composition profile; the conservative fresh value is 6.9158%.
- `decode-body-fp8-layer-mask=HELD`: its non-monotonic composition warning was
  honored—component success was not inferred to compose. The exact combined
  path was independently full-gated; no new layer mask was introduced.

No new recipe is drafted: this task source-exactly re-verifies already-curated
mechanisms and adds no new transferable implementation mechanism.

## Final verification and delivery boundary

- Initial, post-attention, post-quant, and final CPU smoke: PASS.
- Strict compiled v2 task contract: PASS.
- Dispatch-base warnings-as-errors AST guard before model load and at final
  source tip: PASS.
- Focused attention/quant tests: 13/13 PASS.
- Exact full FP8 gate on leased GPU2: **GATE PASS**.
- Frozen paired reproduction hashes and all three floors: PASS.
- Exact unchanged configured benchmark and all three floors: PASS.
- Bounded fresh production-shape profile and capture reachability: PASS.
- `git diff --check`: PASS; final source matches named composition byte-for-byte.
- Only the five permitted source/test paths are committed. `RESULT.md` and all
  `runs/**` artifacts remain uncommitted for supervisor archival.

TASK-DONE qwen35-postcombo-redelivery-profile-v2
