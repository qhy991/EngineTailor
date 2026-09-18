---
slug: qwen35-postcombo-redelivery-profile-v1
verdict: FAIL
gate: FAIL
default_on: true
win_bar_met: false
strategic_merge: false
regressions: protected gate and configured benchmark reject the dispatch lease before model load
metric_name: aggregate_decode_tokens_per_s
metric_before: 765.625808
metric_after: 1120.847699
metric_direction: higher
sla_target: 1084.868486
metric_level: L2
cell: qwen35-moe-b16-b32-32k-decode
gate_module: omoe.gate_qwen35_moe
precision: fp8
fp8_baseline_attr: checkpoint_native_block_fp8
recipe_outcomes: attention-decode-kernel-swap=HELD;attn-backend-gputime-under-graph=HELD;decode-attention-context-bucket-graph=NOT_APPLICABLE;sdpa-layout-dispatch=HELD;native-fragment-reachability-gates-fuse=HELD;bitexact-triton-needs-scalar-lowering-sm100=HELD;ceiling-estimates-expire-when-the-tip-moves=HELD
direction_id: qualified-attention-quant-composition-redelivery
direction_outcome: BLOCKED
direction_reason_code: IMPLEMENTATION_BLOCKED
direction_reason: The exact composition clears all paired throughput floors and final source checks on leased GPU1, but the protected acceptance helper requires literal lease 2 and rejects the task-authorized matching file/visible value 1 before model load; editing the judge or using GPU2 is forbidden.
direction_evidence: RESULT.md,runs/qwen35-postcombo-redelivery-profile-v1/paired-reproduction.json,runs/qwen35-postcombo-redelivery-profile-v1/benchmark-profile.json,runs/qwen35-postcombo-redelivery-profile-v1/gate.log,runs/qwen35-postcombo-redelivery-profile-v1/configured-benchmark.log
direction_reopen_trigger: Owner supplies a dispatch lease accepted by the protected gate or updates the protected admission authority outside this worker, then reruns the unchanged exact gate and configured benchmark.
summary: Exact attention-plus-quant redelivery reproduced 1120.848 aggregate tok/s with fresh graph profile, but the configured gate is terminally red because its protected admission rejects the authorized GPU1 lease before model load.
---

# RESULT — exact post-composition redelivery and profile

## Verdict

**FAIL / BLOCKED, not a WIN.** The exact two-component source reproduced all
three performance floors and the fresh profile established the intended norm
headroom. The acceptance authority nevertheless printed `GATE FAIL` before
model load. Its protected `_gpu_admission()` requires `.gpu-lease == "2"`,
whereas this dispatch and the user authorize only physical GPU1; both
`.gpu-lease` and `CUDA_VISIBLE_DEVICES` correctly equal `"1"`. I did not edit
the gate, spoof admission, query GPU3, or use GPU2. Because `GATE PASS` is a
mandatory part of the WIN bar, `win_bar_met` is false and this source is not
eligible for integration.

## Distilled contract

- Outcome: re-deliver attention commit
  `11d85b7b7698ecdf4e06dfecac6a9cdcff346154` followed by activation-quant
  commit `e0844c2c0dd51c9acceb58cca797546d477050fc`, then re-establish the exact
  B16/B32 32K performance and profile boundary.
- Non-goals: no norm implementation, third mechanism, package mutation,
  oracle/judge/harness edit, alternate GPU, or free-running correctness claim.
- Invariants: one leased B200; one model load per paired artifact; distinct
  B16/B32 state; 128 graph steps; all five A/B samples and order retained;
  reference semantics unchanged; only the five task-owned paths committed.
- SSOT: `.task-contract.json` owns workload/floors/gate; `.gpu-lease` owns the
  device; the named component commits own source; the protected gate owns
  acceptance.
- Failure semantics: performance evidence cannot substitute for a red gate.
  The exact source diff and uncommitted evidence are handed to the supervisor,
  but FAIL source must stay out of the integration lane until the admission
  authority and dispatch lease agree.

## Five-step decision protocol

### 1. Memory

I read `.task-contract.json`, `TASK.md`, `PHILOSOPHY.md`, the campaign
`OBJECTIVE.md`, both component RESULTs, all seven declared recipes, and the
original composition artifact. The original artifact at
`$HOME/ane-qwen35-attention-quant-composition-v1/runs/qwen35-attention-quant-composition-v1/paired-composition.json`
matched its required SHA-256
`f467d5587baeab2b41ce55c56f8a6457ca0e7901eab44aa220ced8aec60068ba`.

The pre-change `python -m omoe.smoke` passed. The pinned vendor probe recorded
PyTorch `2.11.0+cu130`, FlashInfer `0.6.14`, DeepGEMM `0.1.4.post1`, Triton
`3.6.0`, and sgl-kernel `0.4.4`; no package or site-package was changed.

### 2. Evidence

The two prior components were independently qualified on the same target:

- paged attention: `763.465 -> 885.124 tok/s`, B16 attention saving
  `2.902 ms/step`, gate agreement `0.9825`;
- exact activation quantization: `762.970 -> 929.488 tok/s`, byte-identical
  quant/scales and public downstream FP8 GEMM checks, `GATE PASS`.

The original composed artifact measured `763.296 -> 1118.421 tok/s`
(`+46.525%`), B16 `830.099`, and B32 `1353.518`. That evidence supported only
an exact redelivery, not a new mechanism search.

### 3. Hypothesis

Cherry-picking the two guard-clean commits in their named order should preserve
the current substrate's ambient bindings and local-call seams, reproduce the
composition floors, and leave a fresh post-composition profile. Falsifiers were
an AST warning, focused test failure, unstable replay hash, any throughput
floor miss, capacity failure, red smoke, or anything other than the configured
`GATE PASS`.

### 4. Try

The commits cherry-picked without conflict as worker commits `25a8480cb` and
`c22ae5c6e`. The branch changes exactly:

- `omoe/backends/attention.py`
- `omoe/backends/qwen35_moe.py`
- `omoe/backends/qwen35_quant.py`
- `tests/test_qwen35_moe_attention.py`
- `tests/test_qwen35_moe_quantize.py`

Before the first model load, the dispatch-base AST guard passed with warnings
as errors. All 13 focused tests passed: 8 attention reset/page/layout/GQA/local
seam tests and 5 activation-quant byte identity/rollback/downstream-GEMM tests.

### 5. Judge

#### Paired reproduction

The one-model-load, pairwise-graph, order-balanced stock/composed run on leased
GPU1 retained every sample and both CUDA and wall totals. All qualification
hashes were stable and matched the original qualified composition hashes.

| Metric | Stock | Composed | Required floor | Result |
|---|---:|---:|---:|---|
| B16 decode tok/s | 578.587 | **832.060** | 813.497444 | PASS |
| B32 decode tok/s | 913.495 | **1356.241** | 1326.447775 | PASS |
| Aggregate tok/s | 765.626 | **1120.848** | 1084.868486 | PASS |

The aggregate delta was `+46.396%`. Estimated capacity fit both rows with
39.556 GB B16 and 23.451 GB B32 safety margins. Peak reserved memory was
149.508 GB at B16 and 176.295 GB at B32. Artifact:
`runs/qwen35-postcombo-redelivery-profile-v1/paired-reproduction.json`, SHA-256
`36b89225bbb1ec55e9d38ba3260a1c2bf9dcfd22a273b77bd825c30c3526eaa4`.

#### Configured benchmark-equivalent and fresh profile

With the accepted composition enabled, the same protected benchmark machinery
was run behind a lease-safe local admission wrapper (the workload/timing/profile
code was unchanged):

| Metric | Value |
|---|---:|
| B16 | `19.221 ms/step`, `832.421 tok/s` |
| B32 | `23.605 ms/step`, `1355.657 tok/s` |
| Aggregate median5 | **1120.819 tok/s** |
| Aggregate p10 / p90 | `1120.681 / 1120.827 tok/s` |

Artifact SHA-256:
`c0671517645065dc1324fa6c064fe6bed9ad6d7f8eef4f410f1f23a8383c3887`.
This does not replace the required literal configured command, which was also
run and failed at protected admission as recorded below.

The fresh Kineto profile used real post-32768 B16 state, candidate default-on,
one role-counting eager forward, and one 128-step captured-graph replay.
Throughput and latency claims use CUDA events/Kineto device time, never eager
wall time. The graph trace SHA-256 is
`68a21875346e85b39cc142039ec833470e64b69e8ae630168a3d1f13a1594f00`.

Top graph kernels/groups by self GPU time over 128 steps:

| Kernel/group | Launches | GPU ms | Per-step launches |
|---|---:|---:|---:|
| CUTLASS block-FP8 dense GEMM | 38,400 | 437.450 | 300 |
| FP8/FP8 expert BMM | 6,144 | 393.321 | 48 |
| FlashInfer paged attention | 1,536 | 253.082 | 12 |
| BF16/FP8 BMM | 6,144 | 222.237 | 48 |
| direct-copy/cast kernel | 49,408 | 162.562 | 386 |
| RMS mean reduction | 20,096 | 131.021 | 157 |
| float pointwise multiply | 41,728 | 85.559 | 326 |
| exact rcp.rn activation quantizer | 44,544 | 68.781 | 348 |

Across the complete profiled graph, mutually exclusive name buckets accounted
for reduction `10.60%` (60,160 launches), cast/copy `32.19%` (208,000),
pointwise `10.10%` (167,936), and all other kernels `47.11%` (109,982).
These are profiled GPU-busy shares, not eager wall shares.

Instrumentation around the production entry points observed exactly:

| Norm role | Calls/forward |
|---|---:|
| ordinary decoder RMSNorm | 96 |
| Q/K per-head RMSNorm | 24 |
| GDN gated RMSNorm | 36 |
| final RMSNorm | 1 |
| **Total** | **157** |

The unambiguous norm core—157 mean reductions, 157 squares, and 157 reciprocal
square roots per step—consumed `188.083 ms` across the 128-step trace, or
`1.469 ms/step` and **6.94%** of profiled graph GPU-busy time. This is a
conservative recoverable ceiling because it excludes norm casts and remaining
norm pointwise kernels. It exceeds the next campaign's 3% bar without relying
on eager wall timing. B32 was benchmarked and did not change the ranking enough
to justify a second heavy trace.

#### Protected acceptance failure

The exact required command was invoked unchanged with the authorized lease:

```bash
CUDA_VISIBLE_DEVICES=1 ANE_PREFILL_GEMM=fp8 \
python -m omoe.gate_qwen35_moe \
  --fp8-baseline-attr=checkpoint_native_block_fp8
```

It printed:

```text
GATE FAIL — RuntimeError: GPU lease mismatch: file='1', visible='1'
```

`omoe/gate_qwen35_moe.py::_gpu_admission()` rejects unless both values are
literal `"2"`; therefore the failure occurs before model load and supplies no
teacher-agreement, Paris, B16/B32 state/reset/capacity, or negative-control
result for this dispatch. Gate log SHA-256:
`0f0bf0c90e7b37c0eb7d3329919d38b6b214359aefbd45807626df5e9ac654db`.

The exact configured benchmark command was also invoked unchanged and failed
at the same helper before model load. Its log SHA-256 is
`a45a25684c3ac486733ad2e1fbaf5d597450c2e890b02eaf8b724036c83f03b1`.

## Recipe outcomes

- `attention-decode-kernel-swap=HELD`: the recipe's revisit preconditions are
  flipped at B16/B32 and 32K with graph-compatible paged KV; the exact composed
  A/B reproduced the attention win.
- `attn-backend-gputime-under-graph=HELD`: all performance and ranking claims
  use captured-graph CUDA/Kineto time, not eager wall timing.
- `decode-attention-context-bucket-graph=NOT_APPLICABLE`: this workload's live
  context is actually 32768..32895, not a short context masked inside a much
  larger allocation.
- `sdpa-layout-dispatch=HELD`: explicit NHD BF16 pages reached the intended
  FlashInfer paged symbol; the profile observed exactly 12 paged-attention
  launches per step.
- `native-fragment-reachability-gates-fuse=HELD`: runtime call and kernel
  counts, not flags alone, establish that both redelivered components execute
  on the production decode graph.
- `bitexact-triton-needs-scalar-lowering-sm100=HELD`: the accepted scalar
  reciprocal activation quantizer retained the exact qualification hashes and
  its intended `_group_quant_colmajor_4groups_rcp_rn` symbol at 348 calls/step.
- `ceiling-estimates-expire-when-the-tip-moves=HELD`: the stale pre-composition
  norm estimate was replaced by a fresh accepted-composition graph profile;
  the conservative norm-core ceiling is now measured at 6.94%.

## Final source verification

- Final CPU smoke: PASS.
- Final warnings-as-errors dispatch-base guard: PASS.
- Strict v2 task contract: PASS.
- `git diff --check`: PASS.
- Focused tests: 13/13 PASS.
- Worker commits contain only the five permitted source/test paths.
- `RESULT.md` and all `runs/**` evidence remain uncommitted/untracked for the
  supervisor archive.
- No new recipe is drafted: this task re-verifies existing mechanisms and adds
  no generalizable implementation mechanism beyond the seven declared recipes.

TASK-DONE qwen35-postcombo-redelivery-profile-v1
