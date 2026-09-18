---
slug: walloss05-b200-graphbreak-materialization-census-p9
verdict: FAIL
gate: FAIL
default_on: false
win_bar_met: false
strategic_merge: false
regressions: accepted P8 path cannot initialize under the dispatched P9 attestation
metric_name: e2e_action_chunk_ms
metric_before:
metric_after:
metric_direction: lower
fresh_median_ms: n/a
fresh_five_percent_bar_ms: n/a
sla_target:
metric_level: L2
cell: walloss05-b200-layer-boundary-megakernel
gate_module: omoe.gate_walloss
precision: bf16
fp8_baseline_attr:
recipe_outcomes: fixed-contract-vla-megagraph-ladder=HELD;torch-compile-fusion-reopens-graph-replay-stop=NOT_APPLICABLE;native-fragment-reachability-gates-fuse=HELD;walloss-b200-layout-glue-tiny-grid=NOT_APPLICABLE;walloss-b200-pointwise-portfolio=NOT_APPLICABLE;walloss-native-gqa-fixed-attention=NOT_APPLICABLE
direction_id: l0-p9-graphbreak-materialization-census
direction_outcome: TESTED_FAIL
direction_reason_code: CORRECTNESS_FAIL
direction_reason: The literal faithful gate and identical-env negative control both fail before candidate execution because the accepted prepared-input executor pins the archived P8 TASK hash while the immutable P9 dispatch has a different hash.
direction_evidence: RESULT.md,runs/walloss05-b200-graphbreak-materialization-census-p9/requalification-failure.md,runs/walloss05-b200-graphbreak-materialization-census-p9/evidence/gate-faithful.log,runs/walloss05-b200-graphbreak-materialization-census-p9/evidence/gate-negative-control.log
direction_reopen_trigger: Dispatch a contract whose accepted provenance can be attested without a forbidden product edit, or explicitly authorize the prepared-input attestation surface in source_change_paths.
summary: P9 fails closed before measurement because the accepted P8 executor rejects the immutable P9 task hash.
---

# P9 graph-break and materialization census

## Outcome

**FAIL / TESTED_FAIL.** The accepted P8 path could not be requalified. The
literal faithful gate and its identical-environment negative control both
stopped before candidate execution on the same prepared-input source
attestation:

```text
observed P9 TASK.md
  cb9004d2cf7e74f0ad7c88ad687b781bb9e273f406e22a369f34ab04c9a2c55a
accepted executor expects archived P8 TASK.md
  87ba3eb86763952de4996a4d1ff70b93b0e533ecc49b4bf61bcf1d241d12902d
```

TASK.md explicitly requires FAIL when the accepted path cannot be requalified
and forbids resolving that condition by editing product source, source
attestations, the gate, or other measurement semantics. Consequently no fresh
benchmark, two-graph trace, boundary census, implementation candidate, or NCU
run is claimed.

## Five-step decision record

### 1. Memory

The required campaign context, P2/P3-r2/P4/P5/P6/P7/P8 results, all six
declared recipes, CUDA/PTX/SASS evidence contracts, and the local SM100 primer
were read before GPU work.

That history ruled out repeating whole-call graph aggregation, ordinary M=32
Triton GEMM, standalone attention substitution, and isolated tiny-grid copy or
pointwise tuning. P9 was measurement-only: first requalify P8, then admit a
follow-on only from a fresh source-reachable dependency-closed ceiling.

### 2. Evidence

The exact accepted environment was printed before every GPU command:

```text
CUDA_VISIBLE_DEVICES=0
ANE_MODEL_DIR=$HOME/walloss/models/wall-oss-0.5
ANE_WALLOSS_VARIANT=fixed_index_flat_outer_vision_graph_prepared
ANE_WALLX_PATCH_COMMIT=334c872832e3a10332054b6044b8a7127194f68e
ANE_WALLX_PATCH_ROOT=$HOME/walloss/wall-x-prepared-padding-r11
ANE_WALLOSS_NATIVE_GQA=1
ANE_WALLOSS_LAYOUT_GLUE=1
ANE_WALLOSS_POINTWISE_PORTFOLIO=1
ANE_WALLOSS_M32_GEMM=0
ANE_WALLOSS_POSTFIX_COMPILE=1
ANE_WALLOSS_FULL_STEP_COMPILE=1
ANE_WALLOSS_VISION_COMPILE=1
```

Provenance:

- task base and HEAD:
  `36fa0eae5e08f9efdf7728c8eb14ff4c8c946324`;
- checkpoint revision:
  `b7dc23a82dbf70a65859c9fdd596703234597028`;
- Wall-X commit:
  `334c872832e3a10332054b6044b8a7127194f68e`;
- Python `3.10.20`, Torch `2.10.0+cu128`, CUDA runtime `12.8`,
  Triton `3.6.0`;
- NVIDIA B200, UUID
  `sha256:890ef1fed11af01dd1de49ecdd317702924af4a6e14de76c43e735e4a3a90ea6`, 148 SMs, driver
  `610.43.02`;
- initial and final smoke: PASS;
- faithful gate: FAIL before candidate execution;
- negative control: FAIL before candidate execution and therefore unconvicted.

The exact fail-closed source surface is
`vendor/walloss_prepared_inputs/executor.py:154`, in
`_PINNED_SOURCE_HASHES`. The file SHA-256 is
`71be555ee0377f2aad26c625dc12a2abdee6e329b359930ad9ce50bab79557d2`.
It pins the P8 task and contract hashes, while the P9 task and contract hashes
are respectively
`cb9004d2cf7e74f0ad7c88ad687b781bb9e273f406e22a369f34ab04c9a2c55a`
and
`9ece8217f774039f478b4ac5d059f88307d0d590c0ad462629e852900ea0504b`.

### 3. Hypothesis

The bounded Phase-0 hypothesis was:

> The accepted P8 source and exact seven-switch environment will pass the
> faithful gate under the immutable P9 dispatch, allowing a fresh median and
> exact two-graph census.

The falsifier was any gate or control failure before measurement. That
falsifier fired on the immutable task hash before the accepted candidate ran.

### 4. Try

One faithful gate and one identical-environment negative control were run, as
budgeted. No retry was made because this was a deterministic source-attestation
failure, not profiler or infrastructure noise.

No product candidate was legal or attempted. In particular, the worker did
not:

- rebind or bypass `_PINNED_SOURCE_HASHES`;
- substitute the archived P8 `TASK.md` during the P9 gate;
- monkeypatch the prepared-input guard;
- edit product, vendor, external Wall-X, checkpoint, oracle, gate, benchmark,
  harness, profile semantics, or stock packages.

### 5. Judge

The task is **FAIL**, not STOP:

| Required Phase-0 evidence | Result |
|---|---|
| vendor probe | completed; Torch/Triton present, optional tip packages missing |
| initial smoke | PASS |
| faithful configured gate | FAIL before candidate execution |
| identical-env negative control | FAIL before candidate execution; not convicted |
| fresh five-sample median and bar | not run after fail-fast |
| exact two-graph trace and >=95% census | not run after fail-fast |
| L1-L6 dependency-closed GO/STOP table | not issued without fresh evidence |
| final smoke | PASS |
| product/source changes | none |

This preserves the reference and the accepted source guard. It does not use
inherited P8 timings as if they were a fresh P9 measurement.

## Recipe outcomes

- `fixed-contract-vla-megagraph-ladder`: **HELD**. The fixed-contract
  attestation failed closed instead of silently running an unbound dispatch.
- `torch-compile-fusion-reopens-graph-replay-stop`: **NOT_APPLICABLE**. The
  gate failed before the accepted compiled vision/action bodies executed.
- `native-fragment-reachability-gates-fuse`: **HELD**. Environment flags did
  not count as execution; reachability was denied before the hot path.
- `walloss-b200-layout-glue-tiny-grid`: **NOT_APPLICABLE**. No accepted graph
  replay was reached, so remaining layout work was not remeasured.
- `walloss-b200-pointwise-portfolio`: **NOT_APPLICABLE**. No accepted graph
  replay was reached, so the merged pointwise body was not remeasured.
- `walloss-native-gqa-fixed-attention`: **NOT_APPLICABLE**. The manifest
  reported the expected attention backend, but candidate execution never
  reached native-GQA replay.

## Preserved evidence

- `runs/walloss05-b200-graphbreak-materialization-census-p9/vendor-env.md`
- `runs/walloss05-b200-graphbreak-materialization-census-p9/requalification-failure.md`
- `runs/walloss05-b200-graphbreak-materialization-census-p9/evidence/provenance-and-packages.log`
- `runs/walloss05-b200-graphbreak-materialization-census-p9/evidence/gpu-provenance-retry.log`
- `runs/walloss05-b200-graphbreak-materialization-census-p9/evidence/smoke-initial.log`
- `runs/walloss05-b200-graphbreak-materialization-census-p9/evidence/gate-faithful.log`
- `runs/walloss05-b200-graphbreak-materialization-census-p9/evidence/gate-negative-control.log`
- `runs/walloss05-b200-graphbreak-materialization-census-p9/evidence/smoke-final.log`

TASK-DONE walloss05-b200-graphbreak-materialization-census-p9
