---
slug: walloss05-b200-postfix-compile-fusion-p6
verdict: WIN
gate: PASS
default_on: true
win_bar_met: true
strategic_merge: false
regressions: none
metric_name: e2e_action_chunk_ms
metric_before: 52.438213024288416
metric_after: 47.158295987173915
metric_direction: lower
sla_target:
cell: walloss05-b200-ptx-sass-operator-optimization
metric_level: L2
gate_stage1: n/a
gate_module: omoe.gate_walloss
precision: bf16
fp8_baseline_attr:
recipe_outcomes: iterative-denoise-graph-replay=DID_NOT_HOLD;prefill-bucket-graph-capture=NOT_APPLICABLE;native-fragment-reachability-gates-fuse=HELD;standalone-native-operator-c-abi-seam=NOT_APPLICABLE;torch-compile-fusion-reopens-graph-replay-stop=HELD;fixed-contract-vla-megagraph-ladder=HELD;walloss-b200-pointwise-portfolio=HELD
direction_id: p6-bounded-action-megakernel
direction_outcome: TESTED_WIN
direction_reason_code: MEASURED_WIN
direction_reason: Single-step Inductor fusion reused inside the accepted action graph removed 1,503 graph-child launches and improved the exact paired e2e median by 5.279917 ms (10.068835%) with the gate, control, smoke, guard, and two-graph topology green.
direction_evidence: RESULT.md,runs/walloss05-b200-postfix-compile-fusion-p6/paired-postfix-compile-ab.json,runs/walloss05-b200-postfix-compile-fusion-p6/postfix-compile-discriminator.json,runs/walloss05-b200-postfix-compile-fusion-p6/ncu-profile/REPORT.md,runs/walloss05-b200-postfix-compile-fusion-p6/bench-postfix-compile.json
direction_reopen_trigger:
summary: Default-on single-postfix-step Inductor fusion cuts Wall-OSS-0.5 B200 action latency from 52.438213 to 47.158296 ms while retaining an exact env rollback.
---

# P6 result — default-on single-step Inductor fusion

VERDICT: WIN / TESTED_WIN. `ANE_WALLOSS_POSTFIX_COMPILE=1` is now the default
for the fixed B200 contract; `ANE_WALLOSS_POSTFIX_COMPILE=0` selects the
byte-unchanged P3 accepted postfix body.

## Fixed target and provenance

- Model: `x-square-robot/wall-oss-0.5`, checkpoint
  `b7dc23a82dbf70a65859c9fdd596703234597028`.
- Hardware: the dispatch-leased `CUDA_VISIBLE_DEVICES=0`, NVIDIA B200,
  148 SMs, compute capability 10.0.
- Workload: B=1, two 448×448 cameras, H=32, D=26, ten flow steps, native BF16,
  TF32 off, native GQA, accepted layout glue and P3 pointwise portfolio.
- Candidate: `fixed_index_flat_outer_vision_graph_prepared`.
- Wall-X source:
  `$HOME/walloss/wall-x-prepared-padding-r11` at
  `334c872832e3a10332054b6044b8a7127194f68e`.
- Worker base: `8021377080105aa2a36de9c085e06af1ecddec99`.
- No package install, upgrade, stock-package edit, checkpoint edit, or Wall-X
  edit was performed.

The exact accepted switches were present for every judged GPU run:

```text
ANE_WALLOSS_NATIVE_GQA=1
ANE_WALLOSS_LAYOUT_GLUE=1
ANE_WALLOSS_POINTWISE_PORTFOLIO=1
ANE_WALLOSS_M32_GEMM=0
ANE_WALLOSS_POSTFIX_COMPILE=1
```

## Memory and current-tip evidence

The current candidate-off path was requalified before editing:

- smoke: PASS;
- faithful gate: PASS, rel_l2 `2.235043e-03`, cosine `0.999997497`,
  max_abs `5.852163e-03`;
- negative control: PASS, deliberately broken rel_l2 `2.172822e-01`,
  cosine `0.978198886`;
- five candidate-off samples:
  `[56.552199, 54.727242, 54.560025, 54.632291, 54.846621]` ms;
- fresh median: `54.72724209539592` ms;
- fresh five-percent admission bar: `2.736362104769796` ms.

The exact current-tip profile measured `52.609045` ms wall and
`43.349340` ms graph-child busy at 99.648620% action-child coverage. It found
exactly two top-level graphs (one vision, one action), no nested graphs, and:

| Region | Children | GPU busy (ms) |
|---|---:|---:|
| vision graph | 1,071 | 7.911555 |
| action graph | 9,377 | 35.437785 |
| first flow step | 1,619 | 9.443774 |
| postfix steps 1–9 | 7,758 | 25.994011 |

Across all nine postfix steps, the profile classified:

| Role | GPU busy (ms) |
|---|---:|
| layout/copy/glue | 10.501417 |
| GEMM | 6.949474 |
| attention | 3.321134 |
| activation/multiply | 2.159261 |
| already-owned P3 pointwise work | 1.715092 |
| RoPE | 0.885904 |
| solver | 0.397504 |
| normalization | 0.027390 |
| unresolved | 0.036835 |

Source reachability covered all nine postfix calls and 5,846 events. After
excluding opaque FA2, GEMMs, P3-owned work, and unresolved launches, the
compile-reachable zero-cost ceiling was `13.971922` ms, above the fresh bar.
Evidence is in `profile-p6-current-tip.json`,
`p6-current-tip-causal-census.json`, and
`source-reachability-capture.json` under the run directory.

## Falsifiable hypothesis and discriminator

Hypothesis: compiling exactly one fixed-shape postfix body with Inductor fusion,
then reusing that callable nine times inside the existing outer action graph,
would save more than the fresh e2e bar without creating a nested graph or
changing persistent state. The falsifiers were a silent eager fallback,
incorrect output/state, a nine-call projection at or below `2.736362` ms, or a
red integrated gate/topology.

Only the accepted P3 configuration was needed; the permitted second
pure-Torch residual/norm probe was not used. The real-tensor discriminator
recorded:

- `torch.compile` backend `inductor`, `fullgraph=False`, `dynamic=False`,
  `triton.cudagraphs=False`;
- `13.182551` s compilation;
- 34 generated kernels, 18 unique compiled graphs, 17 graph breaks, and 580
  hashed cache artifacts, proving compilation did not silently fall back;
- graph breaks at the Wall-X `m_rope` pybind seam, capture-state query,
  mask `aten.equal`, and P3 residual/RMSNorm pybind seam; integer
  `layer_idx` recompilation reached the limit after eight specializations;
- accepted-step median `2.726448059` ms over 100 repeats;
- compiled-step median `2.036239982` ms over 100 repeats;
- empty-graph median `0.008608` ms;
- single-step saving `0.690208077` ms and exact nine-call projection
  `6.211872697` ms, above the admission bar;
- max output absolute difference `0.000427723`; every persistent input,
  prefix cache, mask, time embedding, and `dt` remained bitwise unchanged.

This admitted one source integration. The full counters, break reasons, raw
samples, guards, generated paths, and hashes are in
`postfix-compile-discriminator.json`.

## Implementation

The accepted adapter:

- constructs one compiled callable before outer CUDA-graph capture;
- calls it through the existing ordinary nine-iteration loop;
- disables Inductor cudagraphs and never compiles the nine-step unroll;
- preserves exactly one action graph plus the existing vision graph;
- fails closed on SM version, capture state, shape, dtype, device, contiguity,
  inference/grad state, and output metadata;
- retains named `accepted` and `inductor_single_step` variants with complete
  `VERDICT` docstrings;
- pins both changed fixed-index source hashes in prepared-input provenance.

Worker-owned files:

- `vendor/walloss_fixed_index/postfix_compile.py` (new);
- `vendor/walloss_fixed_index/flat_outer.py`;
- `vendor/walloss_prepared_inputs/executor.py`;
- `tests/test_walloss_postfix_compile.py` (new);
- `recipes/torch-compile-fusion-reopens-graph-replay-stop.md`.

Final source hashes:

- `postfix_compile.py`:
  `35f0ae78b062575cbae9512f76ba90a9297e892e36641c405f7c1d8e743342fa`;
- `flat_outer.py`:
  `69914149c4ecb7b39422fae5cfe014bc7eafd981f959da229395cba6ba4df22f`.

## Acceptance and paired e2e

Final faithful gate:

```text
GATE PASS — rel_l2=2.167594e-03 cosine=0.999997675 shape=(1, 32, 26)
max_abs=5.601406e-03
```

Final negative control:

```text
CONTROL PASS — broken_rel_l2=2.172822e-01 broken_cosine=0.978198886
```

The single accepted paired draw used separately constructed and captured
candidate-off/on executors, two warmups per arm, and the balanced order
`off,on,on,off,on,off,off,on,off,on`.

| Arm | Raw samples (ms) | Median (ms) | Range (ms) |
|---|---|---:|---:|
| candidate-off | 52.550164, 52.676630, 52.438213, 52.355713, 52.127389 | 52.438213 | 52.127389–52.676630 |
| candidate-on | 47.158296, 46.950393, 46.872861, 47.932356, 47.509939 | 47.158296 | 46.872861–47.932356 |

Measured saving: `5.279917037` ms, or `10.068834792%`. The paired five-percent
bar was `2.621910651` ms, so the result clears both required thresholds:
`>=5%` and `>2 ms`.

The paired topology attributes the movement to graph children:

| Arm | Top graphs | Graph children | Child busy (ms) | Outside kernels | Outside busy (ms) |
|---|---:|---:|---:|---:|---:|
| off | 2 | 10,448 | 43.356141 | 40 | 0.129058 |
| on | 2 | 8,945 | 36.847785 | 40 | 0.129888 |

The candidate removes 1,503 graph children and `6.508356` ms child busy while
outside-graph work stays flat. Direct-copy launches fall from 3,367 /
`10.162820` ms to 964 / `3.749680` ms. There is no nested graph and no new
outside-graph device work.

The separately required exact benchmark command produced
`[47.361147, 46.480438, 46.147166, 46.081045, 46.103889]` ms, median
`46.147166053` ms. This is supporting contract evidence; the paired draw above
is the acceptance comparison and was not redrawn.

## Bounded NCU diagnosis

After the paired win, exactly one full/source NCU pair was collected for the
hottest newly generated family,
`triton_poi_fused__to_copy_clone_slice_2` (648 launches, `0.843635` ms
aggregate in the paired candidate trace).

The representative launch is 24 CTAs × 128 threads on 148 SMs. NCU reports
16 allocated registers/thread, zero local-memory traffic/spills, zero
static/dynamic shared allocation, 100% theoretical but 5.39% achieved active
warps, 0.0502% SM throughput, 2.43% memory throughput, fully coalesced global
transactions, and no tensor instructions. Sparse source samples land on the
single global load's long-scoreboard wait. PTX/SASS show
`LDG.E.U16` → BF16-to-FP32 conversion → `STG.E` with no spill path.

Verdict: this microkernel is tiny-grid latency/launch limited, not bandwidth,
compute, resource-occupancy, or transaction-efficiency limited. Further
kernel-local tuning is rejected for this task; the measured win comes from
fusing/removing repeated launches. The report and both `.ncu-rep` files are in
`runs/walloss05-b200-postfix-compile-fusion-p6/ncu-profile/`.

## Verification

- `python -m omoe.smoke`: PASS after every source/recipe edit and final state.
- Focused tests:
  `18 passed, 2 skipped` for `test_walloss_postfix_compile.py` plus
  `test_walloss_flat_outer_contract.py`.
- Oracle guard with warnings as errors:
  `guard: PASS — judges and oracle untouched by this branch.`
- Faithful gate: PASS.
- Negative control: PASS.
- Exact two-graph topology: PASS.
- Regressions: none.

The first paired script invocation failed before model construction because the
run-local script lacked the repository on `sys.path`. This was the single
allowed infrastructure retry: the path was fixed, smoke passed, and the retry
produced the preserved paired artifact. No favorable performance redraw was
performed.

## Variants and rejects

- `accepted`: **KEPT ROLLBACK**. Exact P3 eager body selected by
  `ANE_WALLOSS_POSTFIX_COMPILE=0`; paired median `52.438213` ms.
- `inductor_single_step`: **MERGED P6-C1**. Default-on; paired median
  `47.158296` ms, `10.068835%` faster, gate PASS.
- Second isolated configuration: not run because the first legal P3 path
  compiled genuinely, passed the projection razor, and cleared e2e.
- Per-kernel rewrite of the generated copy/slice family: rejected after NCU
  showed a coalesced, spill-free, tiny-grid ~1.30 us launch with no credible
  task-local kernel lever.

## Recipe findings

- `iterative-denoise-graph-replay`: **DID_NOT_HOLD** as the optimization
  direction. The path already had one accepted action graph; replay did not
  remove the repeated materialization work, while compiler fusion did.
- `prefill-bucket-graph-capture`: **NOT_APPLICABLE**. This is fixed-shape
  continuous action, not variable-length prefill.
- `native-fragment-reachability-gates-fuse`: **HELD**. Source reachability and
  a dependency-closed compile bucket were required before integration.
- `standalone-native-operator-c-abi-seam`: **NOT_APPLICABLE**. The task forbade
  a greenfield megakernel, and the existing Inductor stack supplied the fuse.
- `torch-compile-fusion-reopens-graph-replay-stop`: **HELD**. Single-step
  compiler fusion removed work that the already-captured replay retained. Its
  `transfer:` line now records this sm_100 result.
- `fixed-contract-vla-megagraph-ladder`: **HELD**. The implementation kept the
  fixed contract, exactly two top-level graphs, and no nested/unrolled graph.
- `walloss-b200-pointwise-portfolio`: **HELD**. P3 remained enabled and
  byte-unchanged; Dynamo segmented around its pybind seam while other
  postfix fragments still fused.

No duplicate recipe was drafted; this run re-verifies and extends the existing
torch-compile recipe.

## Environment and cost

```text
Python 3.10.20
torch 2.10.0+cu128
CUDA runtime 12.8
Triton 3.6.0
GPU NVIDIA B200, sm_100, 191490555904 bytes
Wall-X 334c872832e3a10332054b6044b8a7127194f68e
checkpoint b7dc23a82dbf70a65859c9fdd596703234597028
```

Worker interval: `2026-07-29T20:31:40Z` to `2026-07-29T21:31:57Z`.
One isolated Inductor configuration and one integrated candidate were tried.
Three faithful gates and three negative-control gates were run, including the
final source state. One NCU full/source pair was collected.

The generic `scripts/bench_progress.sh` targets the Qwen gate rather than this
Wall-OSS workload, so it was not run against the wrong model. The supervisor
should record the independently verified Wall-OSS latency win in the shared
progress ledger during archive/merge.

TASK-DONE walloss05-b200-postfix-compile-fusion-p6
