---
slug: walloss05-b200-r11-arithmetic-attribution-d1-r2
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: e2e_action_chunk_ms
metric_before: 88.36409286595881
metric_after: 81.85763005167246
metric_direction: lower
sla_target:
metric_level: L2
cell: walloss05-kernel-megakernel-continuation
gate_module: omoe.gate_walloss
precision: bf16
fp8_baseline_attr:
recipe_outcomes: fixed-contract-vla-megagraph-ladder=HELD
direction_id: r11-arithmetic-attribution
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: Current-epoch R11 passed its faithful gate and negative control, measured 79.894490 ms on the canonical benchmark, and exposed 99.668377% of 71.656678 ms graph-child busy; the measurement-only direction is complete with no performance candidate or source change.
direction_evidence: RESULT.md,runs/walloss05-b200-r11-arithmetic-attribution-d1-r2/bench-r11.json,runs/walloss05-b200-r11-arithmetic-attribution-d1-r2/evidence/paired-r9-r11.json,runs/walloss05-b200-r11-arithmetic-attribution-d1-r2/evidence/r11-causal-census.json
direction_reopen_trigger:
summary: Qualified current R11 at 79.894490 ms and attributed 99.668377% of graph-child busy without changing source.
---

# Wall-OSS-0.5/B200 D1-r2 current-epoch R11 arithmetic attribution

## Outcome

**STOP, as a successfully completed measurement-only direction.** This task
pre-registered zero performance candidates and explicitly prohibited a
performance WIN claim. The repaired current R11 state passed its faithful gate
and negative control, produced the canonical median-of-five, reproduced the
R9/R11 relationship in one order-balanced resident process, and yielded a
causal census covering `99.668377%` of graph-child GPU time.

No product/default/vendor/external Wall-X/checkpoint/oracle/judge/benchmark/
profiler/gate/control/test/recipe/task source changed. No performance variant
was added or attempted.

## Five-step decision record

### 1. Memory

The archived D1-r1 result was an admission/provenance BLOCKED run, not an
arithmetic STOP: its literal gate selected `fused_rmsnorm`, its benchmark
omitted R11/Wall-X environment state, and its R11 localization failed old
TASK/contract pins before warmup. It produced no current timing or ceiling.

The pinned recipe `fixed-contract-vla-megagraph-ladder` says to retain the last
accepted graph boundary, certify its exact provenance, stop coarsening after
the R12 whole-call graph regression, and only then profile device arithmetic.
That recommendation directly selected this task's fail-closed gate/control
before timing and is classified **HELD**.

### 2. Evidence

The current task and contract hashes are:

```text
b32f6d0bc4419c64db80e60dca2f0b415babe63ff3c0086bff4405a7eb0ace67  TASK.md
9339a8ed48fafa95da70c3c8fbea0cd2b3ee620f0382a4c2a91273a24cad1d56  .task-contract.json
```

The manager-owned R11 executor pins exactly those identities. Benchmark,
guardrail and acceptance maps all contain the same model directory, R11
selector, prepared Wall-X commit and prepared Wall-X root. Full source,
checkpoint, software and leased-GPU hashes are in
`runs/walloss05-b200-r11-arithmetic-attribution-d1-r2/evidence/provenance.md`.

Initial smoke: **SMOKE PASS**.

Faithful gate:

```text
oracle_path=official_public_eager
candidate_path=fixed_index_flat_outer_vision_graph_prepared
GATE PASS — rel_l2=7.173054e-04 cosine=0.999999762 shape=(1, 32, 26)
```

Mechanically derived same-selector control:

```text
faithful criterion: correctly rejected
CONTROL PASS — broken_rel_l2=2.172822e-01 broken_cosine=0.978198886
```

The raw qualification receipt is
`runs/walloss05-b200-r11-arithmetic-attribution-d1-r2/evidence/qualification.md`.

### 3. Hypothesis

The falsifiable D1 hypothesis was:

> The repaired integrated R11 can admit this exact dispatch, pass the faithful
> gate and skipped-update control on
> `fixed_index_flat_outer_vision_graph_prepared`, reproduce a synchronized
> current median, and expose at least 95% of graph-child time with measured
> ceilings for D2-D5.

A wrong candidate path, red gate/control, missing median-of-five, non-isolated
R9/R11 arms, or less than 95% child-time attribution would falsify it.

### 4. Try

The task allowed no performance candidate. I ran only the pre-registered
qualification, exact benchmark, evidence-only paired timing and one Kineto
census. The Kineto trace resolved the role-level discriminator, so the optional
single NCU pass was not consumed. No dependency was installed or changed.

### 5. Judge

The D1 evidence hypothesis held. The direction terminates as
`TESTED_STOP / MEASURED_STOP` because its measurement deliverable is complete
and the contract forbids calling it a performance WIN. The downstream
directions now have explicit current-epoch ceilings; none was self-dispatched
or integrated here.

## Canonical R11 benchmark

Exact contract command:

```text
ANE_MODEL_DIR=$HOME/walloss/models/wall-oss-0.5 \
ANE_WALLOSS_VARIANT=fixed_index_flat_outer_vision_graph_prepared \
ANE_WALLX_PATCH_COMMIT=334c872832e3a10332054b6044b8a7127194f68e \
ANE_WALLX_PATCH_ROOT=$HOME/walloss/wall-x-prepared-padding-r11 \
python -m omoe.bench_walloss --candidate \
  --variant fixed_index_flat_outer_vision_graph_prepared \
  --out runs/walloss05-b200-r11-arithmetic-attribution-d1-r2/bench-r11.json
```

| item | current R11 |
|---|---:|
| warmups | 2 |
| synchronized samples (ms) | `80.337218, 80.017507, 79.330425, 78.949916, 79.894490` |
| median | **79.894490 ms** |
| min / max | `78.949916 / 80.337218 ms` |
| output | `(1,32,26)`, FP32, finite |
| reported path | `fixed_index_flat_outer_vision_graph_prepared` |

This is the task's headline current-epoch R11 value. The historical
`80.212460 ms` was not substituted for it.

## Same-process order-balanced R9/R11 timing

Two isolated models were loaded in one process, with disjoint parameter/input
storage and distinct graph objects. GC was collected once and disabled across
two warmups per arm and all samples. Warmup order was AB then BA; measurement
order was AB, BA, AB, BA, AB. Each arm replayed exactly one vision graph and
one action graph per call. All normalized/final outputs were bitwise exact
across both arms and all calls.

| arm | samples (ms) | median | range |
|---|---|---:|---:|
| R9 `fixed_index_flat_outer_vision_graph` | `88.438484, 88.000741, 88.364093, 88.873354, 88.069802` | **88.364093** | `88.000741–88.873354` |
| R11 `fixed_index_flat_outer_vision_graph_prepared` | `83.172662, 81.749700, 81.430225, 81.857630, 82.520662` | **81.857630** | `81.430225–83.172662` |

The descriptive same-process delta is `6.506463 ms / 7.363243%`. It
requalifies the accepted R9→R11 boundary; it is not a new optimization WIN.
The paired process keeps two complete isolated models resident, so its R11
median is reported separately from the exact one-model canonical benchmark.

Raw samples, order, hashes, graph counters and object-isolation proof:
`runs/walloss05-b200-r11-arithmetic-attribution-d1-r2/evidence/paired-r9-r11.json`.

## Explicit R9/R11 topology

| profile item | R9 | R11 |
|---|---:|---:|
| graph order | vision → action | vision → action |
| vision children / busy | `1,071 / 7.866619 ms` | `1,071 / 7.868873 ms` |
| action children / busy | `18,719 / 63.726674 ms` | `18,719 / 63.787805 ms` |
| all graph children | `19,790` | `19,790` |
| total kernel busy | `71.836081 ms` | `71.775397 ms` |
| outside-graph kernels | `78` | `40` |
| pre-action D2H / stream sync / scalar / equality | `28 / 34 / 10 / 14` | **`0 / 0 / 0 / 0`** |

R11 remains a graph-level two-sibling-graph topology, not a kernel-level
megakernel. Current GPU busy is essentially unchanged from R9
(`-0.060684 ms` in this profile); the prepared boundary removes host/device
admission work. The profiler perturbed wall/timeline spans, so the canonical
benchmark remains the wall authority and child-duration sums—not profiler wall
time—drive the arithmetic ceilings.

Raw R9/R11 traces and topology:

- `runs/walloss05-b200-r11-arithmetic-attribution-d1-r2/evidence/profile-r9-r11.json`
- `runs/walloss05-b200-r11-arithmetic-attribution-d1-r2/evidence/profile_final_r9_trace.json`
- `runs/walloss05-b200-r11-arithmetic-attribution-d1-r2/evidence/profile_final_r11_trace.json`

## Current R11 causal census

The R11 trace contains `19,790` graph children totaling
`71.656678 ms`. Exact-name and deterministic source-order classification
attributes `99.668377%`; the unresolved bucket is precisely `159` children /
`0.237630 ms`, with every exact name retained in the census. It consists of
FP32 in-place adds (`138 / 0.195040 ms`), ten cosine kernels
(`0.019422 ms`), ten sine kernels (`0.018464 ms`) and one GELU kernel
(`0.004704 ms`).

### Stage split

| stage | children | child busy | canonical e2e share |
|---|---:|---:|---:|
| vision graph | 1,071 | 7.868873 ms | 9.85% |
| step 0: 638-token prefix/KV + first Euler update | 2,843 | 14.047185 ms | 17.58% |
| steps 1–9: nine 32-token postfix/Euler updates | 15,876 | 49.740620 ms | 62.26% |
| total graph children | 19,790 | 71.656678 ms | 89.69% |

Steps 1–9 are nine name-identical `1,764`-child sequences. Their measured
busy times are:

```text
5.574750, 5.515216, 5.526250, 5.514566, 5.527275,
5.516022, 5.528010, 5.514343, 5.524188 ms
```

### Role split

| role | all-graph children | child busy |
|---|---:|---:|
| fixed-index / KV / layout copy, gather, fill and cat | 13,504 | 31.521634 ms |
| BF16/FP32 GEMM | 1,770 | 13.174268 ms |
| attention | 392 | 12.639647 ms |
| SiLU / multiply | 1,161 | 6.445442 ms |
| normalization / reduction | 1,144 | 3.746037 ms |
| residual add / gating | 1,144 | 2.318141 ms |
| RoPE | 424 | 1.158424 ms |
| source-ordered action projection / velocity / Euler tails | 92 | 0.415455 ms |
| exact-name unresolved bucket | 159 | 0.237630 ms |

Action-only attention is `360 / 12.133923 ms`; action normalization is
`949 / 3.058233 ms`; action activation/multiply is `967 / 4.141533 ms`;
action fixed-index/KV glue is `13,179 / 29.879682 ms`.

Outside the graphs are `40` kernels / `0.118719 ms`:

- pre-vision request refresh: `2 / 0.006368 ms`;
- prepared boundary between graphs: `26 / 0.092383 ms`;
- full-width unnormalization after action: `12 / 0.019968 ms`.

There are fourteen outside-graph D2D memcopies totaling `0.022978 ms` and no
R11 pre-action D2H or stream synchronization. The canonical wall minus this
profile's all-kernel busy is `8.119093 ms`; this is a wall-side envelope, not
an additive graph-launch saving. Host graph API durations from Kineto are
retained but excluded from candidate projections because the profiled wall and
action span were perturbed.

Machine-readable summary, compact per-child labels, exact name dictionary and
raw trace:

- `runs/walloss05-b200-r11-arithmetic-attribution-d1-r2/evidence/r11-causal-census.json`
- `runs/walloss05-b200-r11-arithmetic-attribution-d1-r2/evidence/r11-child-classification.jsonl`
- `runs/walloss05-b200-r11-arithmetic-attribution-d1-r2/evidence/r11-kernel-names.json`
- `runs/walloss05-b200-r11-arithmetic-attribution-d1-r2/evidence/profile_final_r11_trace.json`

## D2-D5 measured ceilings

The current five-percent bar is `3.994725 ms` from the canonical
`79.894490 ms` median. These are perfect-deletion or stated-speedup
projections, not candidate results.

| direction | current measured ceiling | admission consequence |
|---|---:|---|
| D2 native GQA | action attention alone `12.133923 ms` / `15.187%` e2e, 360 calls | entry ceiling clears 4.1 ms; an assembly must reduce attention by at least `32.922%` to save 5%, with KV-layout savings conservatively excluded |
| D3 bounded persistence | smallest dependency-closed postfix step `5.514343 ms` / `6.902%` | one-step ceiling clears 5%, but a candidate must remove `72.442%` of that region; no persistent candidate was measured |
| D4 SwiGLU/gate-up epilogue | action `3.433885 ms` plus vision `1.064383 ms` = `4.498268 ms` / `5.630%` | action-only is below 5%; a cross-stage portfolio has only `0.503543 ms` residual cost budget and must remove `88.806%` of current pointwise time |
| D5 exact M=32 BF16 GEMMs | combined `7.485706 ms` / `9.369%` | a blanket `1.20x` saves only `1.247618 ms` / `1.562%`; combined weighted speedup must reach `2.1443x` to project to 5% |

Exact M=32 roles:

| role and shape | calls | current busy | saving at 1.20x |
|---|---:|---:|---:|
| QKV `(32x1024)x(1024x2560)` | 360 | 1.528119 ms | 0.254687 ms |
| O + down `(32x2048)x(2048x1024)` | 720 | 4.295916 ms | 0.715986 ms |
| gate/up `(32x1024)x(1024x4096)` | 360 | 1.661671 ms | 0.276945 ms |

Source-fixed logical traffic remains `1,794.375 MiB` of KV head repeat,
`201.867 MiB` of postfix prefix/current cat, `162.773 MiB` of Q/K/V staging,
`1,006.102 MiB` of gate-up output and `503.051 MiB` of SwiGLU output per
request. These are logical payloads, not NCU DRAM counters. The role census
resolved the D1 decisions without spending the optional NCU discriminator.

## Recipe and environment disposition

`fixed-contract-vla-megagraph-ladder=HELD`. R11's exact prepared boundary
qualified, R12's whole-call coarsening remains a STOP, and the next legal
work—if the manager dispatches it—must be justified by the arithmetic ceilings
above rather than graph-count reduction.

The required vendor probe found Torch `2.10.0+cu128` and Triton `3.6.0`, but
FlashInfer, DeepGEMM, sgl-kernel and FA4/CuTe are absent. No package was
installed or modified. A later prototype that depends on one of those packages
is blocked until manager-owned shared-environment repair; this current
torch-only R11 measurement is gate/control green.

No new recipe was drafted: the run re-verifies the existing ladder on the same
target and produces target-specific role ceilings, not a new transferable
mechanism.

## Source, variant and delivery disposition

- Zero performance candidates and zero source changes.
- Existing R9/R11 variants and all `VERDICT` docstrings remain unchanged.
- Root `RESULT.md` and all `runs/**` evidence remain uncommitted.
- The worker commit is intentionally empty because
  `source_change_paths=[]` and `integration_policy=archive_only`.

TASK-DONE walloss05-b200-r11-arithmetic-attribution-d1-r2
