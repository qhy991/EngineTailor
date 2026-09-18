---
slug: walloss05-b200-graphbreak-materialization-census-p9-r2
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: e2e_action_chunk_ms
metric_before: 43.79798285663128
metric_after: 43.79798285663128
metric_direction: lower
sla_target:
metric_level: L2
cell: walloss05-b200-layer-boundary-megakernel
gate_module: omoe.gate_walloss
precision: bf16
fp8_baseline_attr:
recipe_outcomes: fixed-contract-vla-megagraph-ladder=HELD;torch-compile-fusion-reopens-graph-replay-stop=HELD;native-fragment-reachability-gates-fuse=HELD;walloss-b200-layout-glue-tiny-grid=HELD;walloss-b200-pointwise-portfolio=HELD;walloss-native-gqa-fixed-attention=HELD
direction_id: l0-p9-graphbreak-materialization-census
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: The fresh accepted trace classified 100% of graph-child busy, but no faithful source-reachable dependency-closed boundary had a conservative removable ceiling of at least 2.189899 ms.
direction_evidence: RESULT.md,runs/walloss05-b200-graphbreak-materialization-census-p9-r2/evidence/accepted-p9-r2-census.json,runs/walloss05-b200-graphbreak-materialization-census-p9-r2/evidence/reachability-census.json,runs/walloss05-b200-graphbreak-materialization-census-p9-r2/evidence/boundary-decisions.json
direction_reopen_trigger: A pinned source-controlled producer/consumer ABI plus a fresh exact trace must isolate at least 2.189899 ms of non-overlapping removable work while preserving two-graph topology and the faithful gate.
summary: Measurement-only P9-r2 classified the accepted path completely and all six dependency-closed admission groups stopped below the fresh bar or at a required opaque ABI.
---

# P9-r2 attestation-aware graph-break/materialization census

## Verdict

`STOP`, archive-only. The accepted P8 path requalified, the trace census
classified 100% of graph-child busy, and none of L1–L6 satisfied both halves of
the admission rule: a faithful source seam and a conservative removable ceiling
of at least the fresh 5% bar, 2.189899 ms. No optimization candidate, product
default, oracle, gate, harness, benchmark, profiler, checkpoint, external
Wall-X source, package, or stock environment was changed.

The only tracked change is the exact two-literal immutable-attestation
rollover. `metric_before == metric_after` because this task made no semantic
performance change. The inherited P8 median, 41.471683 ms, is retained only as
campaign history; the fresh exact median is the acceptance authority for this
run.

## Five-step execution

1. **Memory.** Read the full campaign state, first P9 failure, P1–P8 results,
   commits `3765fd60` and `7a4b01ce`, all manager evidence, all six declared
   recipes, CUDA/PTX/SASS evidence-contract references, and the SM100 primer.
   This ruled out repeating whole-call graph coarsening, ordinary M32 Triton,
   standalone FA2 replacement, and isolated tiny-grid tuning.
2. **Evidence.** Requalified the accepted path with smoke, faithful gate,
   negative control, synchronized median-of-5 benchmark, a one-vision/one-action
   trace, compiler artifacts, and source/binary hashes.
3. **Hypothesis.** A downstream direction is admissible only if an exact
   producer/consumer boundary is hot-replay reachable, dependency closed,
   source controllable, semantically faithful, and conservatively worth at
   least 2.189899 ms without summing overlapping raw buckets.
4. **Try.** This measurement-only task used the trace/source discriminator:
   enumerate compiler and ABI boundaries, bind producers and every consumer,
   assign all device work once, then over-credit perfect deletion at each
   potential seam. No implementation was permitted.
5. **Judge.** All six groups are `STOP`. The largest clean removable-looking
   family is prefix/suffix K/V cat at 1.859118 ms (84.90% of the bar), and its
   FA2 consumer has no pinned split-prefix/suffix ABI. No downstream boundary is
   admitted, so the direction outcome is `TESTED_STOP`.

## Provenance and immutable rollover

- Task base and initial HEAD:
  `10a8f9a52157b3e4fe0e05539eea212ecaba9990`.
- Immutable task SHA256:
  `6730658ba0f2aa0371eb3e42aac101918a9cfe51d873ea771b29cd72321c05c6`.
- Compiled contract SHA256:
  `d5855ce812175081a596f3ab1b013c4385b9e333a219d74960cec73652f88939`.
- Checkpoint:
  `x-square-robot/wall-oss-0.5@b7dc23a82dbf70a65859c9fdd596703234597028`.
- Wall-X:
  `$HOME/walloss/wall-x-prepared-padding-r11@334c872832e3a10332054b6044b8a7127194f68e`.
- Leased target:
  NVIDIA B200, sm_100, 148 SMs, UUID
  `sha256:890ef1fed11af01dd1de49ecdd317702924af4a6e14de76c43e735e4a3a90ea6`, driver 610.43.02.
- Runtime:
  Python 3.10.20, PyTorch 2.10.0+cu128, Triton 3.6.0, CUDA runtime
  12.8. The task gate set matmul and cuDNN TF32 false.
- Package inventory:
  `pip-freeze.txt` plus `conda-meta-packages.txt`. The prefix has no `conda`
  executable, so attempted conda-list/explicit files are empty. No package
  mutation occurred.
- Vendor probe ran exactly once. Torch and Triton were present; FlashInfer,
  DeepGEMM and sgl-kernel were absent, and `flash_attn.cute` was unavailable
  because `cutlass` was missing. This did not block the already accepted FA2
  binary path and no install was attempted.

`vendor/walloss_prepared_inputs/executor.py` changed from SHA256
`71be555ee0377f2aad26c625dc12a2abdee6e329b359930ad9ce50bab79557d2`
to
`3b6d2142159a496e6d8b3b8638bfd0bccf30e20862bbb29d07782b68c8d68d7b`.
The diff is exactly one file, two insertions and two deletions: the old task
literal `87ba3e…` became `673065…`, and compiled-contract literal `0af668…`
became `d5855c…`. There are zero semantic-line changes. Machine proof is in
`evidence/attestation-rollover.json` and `evidence/attestation-diff-proof.log`.

## Correctness and control

- Initial smoke: `PASS`.
- Immediate post-rollover smoke: `PASS`.
- Final smoke: `PASS`.
- Strict v2 task contract: `PASS`.
- Faithful `omoe.gate_walloss`: `GATE PASS`.
  - Official eager oracle self-consistency was exact for normalized and
    physical action tensors, both `(1,32,26)`.
  - Candidate versus oracle:
    rel-L2 `2.785692e-03` (bar `<=8e-3`), cosine `0.999996126`
    (bar `>=0.999`), max absolute error `6.961942e-03`, finite output.
- Identical-environment negative control: `CONTROL PASS`.
  - The skipped-flow-update fault was correctly rejected:
    rel-L2 `2.172630e-01`, cosine `0.978209972`, max absolute error
    `3.763169e-01`.

The task-authoritative Wall-OSS gate is a continuous-action gate; it emits
oracle self-consistency, shape/finiteness, rel-L2, cosine and max error rather
than discrete-token top-1 or the text “Paris” probe. Fixed prefix/native-GQA
semantics are guarded in source and the exact two-graph topology is proven by
the trace. No substitute judge was introduced.

## Fresh metric and exact topology

The literal synchronized benchmark used two warmups and five retained samples:

```text
[45.458116102963686,
 43.79798285663128,
 43.97048195824027,
 43.52515400387347,
 43.503968976438046]
```

Median `e2e_action_chunk_ms = 43.79798285663128`. The fresh 5% bar is
`2.189899142831564 ms`, stricter than the inherited `2.073584 ms` floor.
The single profiled scope was 42.871457 ms, 0.926526 ms / 2.115% below the
median; it is classification evidence, not a performance replacement.

The trace has exactly two top-level graph correlations in order:

| Scope | Children | Summed busy | Union busy | Timeline hole |
|---|---:|---:|---:|---:|
| Vision graph | 552 | 4.068889 ms | 4.035469 ms | 0.009249 ms |
| Action graph | 7,205 | 26.055444 ms | 25.656949 ms | 0.154679 ms |
| Outside both graphs | 40 | 0.130014 ms | — | — |

All 7,757 graph children / 30.124275 ms are classified: 100.000%, above
the required 95%. Step 0 is 950 children / 6.517411 ms. Each postfix step is
an identical 695-child name sequence; steps 1–9 total 6,255 children /
19.537975 ms. The largest complete postfix step is 2.182189 ms, already
0.3521% below the fresh bar even under impossible perfect deletion.

Action classification:

| Family | Busy |
|---|---:|
| QKV GEMMs | 1.903512 ms |
| O projection GEMMs | 2.290424 ms |
| Gate/up GEMMs | 3.244567 ms |
| Down projection GEMMs | 3.035350 ms |
| Native-GQA FA2 split + combine | 4.200269 ms |
| qk-norm/mRoPE/KV | 1.025271 ms |
| Layout/cat/copy/gather/fill | 6.485967 ms |
| SwiGLU | 0.844507 ms |
| Residual/RMSNorm | 2.344914 ms |
| Action preprocessor GEMM | 0.380287 ms |
| Euler/final action | 0.300318 ms |

Vision is exactly patch/reorder, 28 window-attention blocks
(476 children / 3.387358 ms), four full-attention blocks at indices
7/15/23/31 (68 / 0.616859 ms), merger (4 / 0.045312 ms), and reverse gather
(1 / 0.002688 ms). The largest entire block is only 0.155134 ms.

## Compiler and reachability evidence

The compiler archive contains 1,517 files / 35,506,445 bytes, including
99 PTX and 99 cubins. Its manifest SHA256 is
`beea6ce2dbd17bf3a8f1aa0439de208d7bc4f539d8f7cc49aa4af123f2bc4f4c`.
There are 44 emitted debug-trace records, 44 debug model directories and
34 readable FX graphs. The accepted census SHA256 is
`71a6a91553d35450c8a49a0faf62cadf416ccf277b7b91e6de3be8a84710172b`;
the raw trace SHA256 is
`dfee2351112f1fb8c6c6a04dc1d907186282c48900b1efbc664e8145625a6eeb`.

The source census covers both outer graph wrappers, vision/full/postfix
`torch.compile`, cold `posix.stat`, Wall-X mRoPE pybind, pointwise pybind,
`attention.layer_idx` specialization, FA2 native GQA, action QKV/output
materialization, prefix/suffix K/V cat, higher-order Triton vision rotary/layout,
and outside-graph request/solver/output work. Every admitted record binds its
phase, exact source line and hash, producer, all consumers, descriptor,
lifetime, bytes, device work, compiler artifact/reason, and removal effect in
`evidence/reachability-census.json`.

Important causes:

- Dynamo cannot trace cold `posix.stat`; it has zero replay work.
- Dynamo cannot trace the Wall-X `m_rope` pybind. Its whole hot family is
  1.025271 ms and the binary exports no pinned fusion ABI.
- Dynamo cannot trace `fused_residual_rmsnorm_`; P3 already fused the material
  round trip, and the remaining 2.344914 ms is required residual/norm math.
- `attention.layer_idx == 7` reached `recompile_limit(8)` during setup; there is
  no hot recompilation.
- The higher-order rotary artifact records a functional-to-mutation wrapper
  with `tensors_to_clone=['OUT']`; even every vision layout/rotary-labelled
  child totals only 0.764161 ms.

The post-capture serializer failed after exporting the trace because
`WallOSSOutput` has no `.shape`; it had already asserted replay deltas
vision=1/action=1. The runtime Dynamo counter object was therefore not
serialized. The retry budget prohibited a redraw. The exact warning text,
debug counts, hashed artifacts, graph correlations and 100% event census are
preserved. The initial path-import failure consumed the one documented retry.
Full bounded deviations are recorded in `evidence/execution-notes.md`.

## Conservative L1–L6 judgment

Rows never add overlapping raw families. Each ceiling over-credits perfect
deletion; required producer/consumer math is stated separately in
`evidence/boundary-decisions.json`.

| Group | Conservative removable ceiling | Required deletion of ceiling | Dependency result | Decision |
|---|---:|---:|---|---|
| L1 projection/epilogue/materialization | 1.572176 ms | 139.29% | No GEMM→mRoPE/FA2/residual epilogue ABI | STOP |
| L2 QKV→mRoPE→native-GQA→O preparation | 1.859118 ms | 117.79% | Dense K/V cat is clean but FA2 exposes no split-prefix/suffix ABI | STOP |
| L3 gate/up→SwiGLU→down→residual/norm | 0.829980 ms | 263.85% | GEMMs/norm are required; residual seam already fused | STOP |
| L4 real vision dependency group | 0.764161 ms | 286.58% | Includes required rotary; crosses Triton/FA2/GEMM | STOP |
| L5 scheduling/persistent-kernel tail | 0.163928 ms | 1335.89% | Exactly two outer replays already coarsen the path | STOP |
| L6 nonduplicate outside/solver tail | 0.972790 ms | 225.12% | Includes required I/O, projection and Euler math | STOP |

No `GO` row exists. Nsight Compute was not run: the exact trace and
source/compiler artifacts classified every leading boundary, and
microarchitectural counters cannot make a conservative arithmetic ceiling
exceed the bar or create a missing cross-library ABI.

## Recipe outcomes

- `fixed-contract-vla-megagraph-ladder=HELD`: kept the fixed descriptor and
  exact two-graph topology; prior whole-call coarsening was not repeated.
- `torch-compile-fusion-reopens-graph-replay-stop=HELD`: inspected generated FX
  and break causes, but treated graph-hidden launch reduction as insufficient
  without removable e2e work.
- `native-fragment-reachability-gates-fuse=HELD`: required source reachability,
  dependency closure and a bar-sized ceiling before admitting any native work.
- `walloss-b200-layout-glue-tiny-grid=HELD`: isolated layout-labelled work
  remained far below the e2e floor; tiny-grid tuning was not repeated.
- `walloss-b200-pointwise-portfolio=HELD`: preserved the accepted fused
  residual/RMSNorm path and recognized that its remainder is mandatory math.
- `walloss-native-gqa-fixed-attention=HELD`: preserved Hq=16/Hkv=2 BF16
  bottom-right causal semantics and treated FA2's dense ABI as the dependency
  boundary.

This run re-verifies existing lessons; it introduces no new variant and no new
recipe draft. No worker self-dispatch is made.

## Evidence index

- `runs/walloss05-b200-graphbreak-materialization-census-p9-r2/bench-p9-r2-baseline.json`
- `runs/walloss05-b200-graphbreak-materialization-census-p9-r2/evidence/gate-faithful.log`
- `runs/walloss05-b200-graphbreak-materialization-census-p9-r2/evidence/gate-negative-control.log`
- `runs/walloss05-b200-graphbreak-materialization-census-p9-r2/evidence/accepted-p9-r2-census.json`
- `runs/walloss05-b200-graphbreak-materialization-census-p9-r2/evidence/accepted-p9-r2-children.jsonl`
- `runs/walloss05-b200-graphbreak-materialization-census-p9-r2/evidence/reachability-census.json`
- `runs/walloss05-b200-graphbreak-materialization-census-p9-r2/evidence/boundary-decisions.json`
- `runs/walloss05-b200-graphbreak-materialization-census-p9-r2/evidence/compiler-artifact-manifest.jsonl`
- `runs/walloss05-b200-graphbreak-materialization-census-p9-r2/evidence/attestation-rollover.json`
- `runs/walloss05-b200-graphbreak-materialization-census-p9-r2/evidence/smoke-final.log`
- `runs/walloss05-b200-graphbreak-materialization-census-p9-r2/evidence/execution-notes.md`

TASK-DONE walloss05-b200-graphbreak-materialization-census-p9-r2
