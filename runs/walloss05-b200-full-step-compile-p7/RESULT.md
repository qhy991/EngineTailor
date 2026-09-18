---
slug: walloss05-b200-full-step-compile-p7
verdict: WIN
gate: PASS
default_on: true
win_bar_met: true
strategic_merge: false
regressions: none
metric_name: e2e_action_chunk_ms
metric_before: 46.699336962774396
metric_after: 43.75063790939748
metric_direction: lower
sla_target:
cell: walloss05-b200-ptx-sass-operator-optimization
metric_level: L2
gate_stage1: n/a
gate_module: omoe.gate_walloss
precision: bf16
fp8_baseline_attr:
recipe_outcomes: torch-compile-fusion-reopens-graph-replay-stop=HELD;native-fragment-reachability-gates-fuse=HELD;fixed-contract-vla-megagraph-ladder=HELD;walloss-b200-pointwise-portfolio=HELD;walloss-native-gqa-fixed-attention=HELD
direction_id: p7-autonomous-profile-discoveries
direction_outcome: TESTED_WIN
direction_reason_code: MEASURED_WIN
direction_reason: Compiling exactly the first fixed full transformer step plus Euler update removed 669 graph children and improved the exact paired e2e median by 2.948699 ms or 6.314220% with faithful gate, control, smoke, rollback, cache-address, and two-graph contracts green.
direction_evidence: RESULT.md,runs/walloss05-b200-full-step-compile-p7/evidence/paired-full-step-compile-ab.json,runs/walloss05-b200-full-step-compile-p7/evidence/full-step-compile-discriminator.json,runs/walloss05-b200-full-step-compile-p7/bench-full-step-compile.json
direction_reopen_trigger:
summary: Default-on single-full-step Inductor fusion cuts paired Wall-OSS-0.5 B200 action latency from 46.699337 to 43.750638 ms while retaining an exact environment rollback.
---

# P7 result — default-on first-full-step Inductor fusion

VERDICT: **WIN / TESTED_WIN**. `ANE_WALLOSS_FULL_STEP_COMPILE=1` is
default-on for the fixed B200 contract. `ANE_WALLOSS_FULL_STEP_COMPILE=0`
selects the accepted P6 first step without compiling it.

## Five-step decision record

### 1. Memory and target

The task contract and P6 record admitted one real full-step compiler
discriminator, not a portfolio. The fixed target was:

- model `x-square-robot/wall-oss-0.5`, checkpoint revision
  `b7dc23a82dbf70a65859c9fdd596703234597028`;
- one dispatch-leased `CUDA_VISIBLE_DEVICES=0`, NVIDIA B200, 148 SMs,
  compute capability 10.0;
- B=1, two 448×448 cameras, H=32, D=26, ten flow steps, native BF16, TF32 off;
- candidate `fixed_index_flat_outer_vision_graph_prepared`;
- Wall-X root `$HOME/walloss/wall-x-prepared-padding-r11` at
  `334c872832e3a10332054b6044b8a7127194f68e`;
- Python 3.10.20, torch 2.10.0+cu128, CUDA runtime 12.8, Triton 3.6.0;
- worker base `8d50497c2bde917bd15b854a9948ad81c2d9a350`.

Every judged run fixed native GQA, layout glue, the P3 pointwise portfolio,
and P6 postfix compile on, while fixing the rejected P4 M32 switch off:

```text
ANE_WALLOSS_NATIVE_GQA=1
ANE_WALLOSS_LAYOUT_GLUE=1
ANE_WALLOSS_POINTWISE_PORTFOLIO=1
ANE_WALLOSS_M32_GEMM=0
ANE_WALLOSS_POSTFIX_COMPILE=1
```

No package, stock site-package, checkpoint, Wall-X source, oracle, judge,
harness, benchmark, or profile semantics were changed.

### 2. Requalified current tip and named the bottleneck

The accepted P6 path with `FULL_STEP_COMPILE=0` passed smoke, the faithful
gate at rel-L2 `2.167594e-03` / cosine `0.999997675`, and the negative control
at broken rel-L2 `2.172822e-01` / cosine `0.978198886`.

Its fresh five-sample benchmark was:

```text
47.722426, 46.653751, 46.249259, 46.369453, 44.704988 ms
median 46.369452961 ms
fresh five-percent bar 2.318472648 ms
```

A fresh trace preserved exactly two top-level graphs. The first flow step was
one dependency-closed region from `_fixed_full_transformer_hidden` through
`_first_euler_from_hidden`: 1,619 graph children and `9.436656` ms GPU busy,
well above the fresh bar. That measured region—not the inherited ratio—named
the only legal optimization target. The trace analyzer's inherited P6 global
role threshold did not classify new compiled-postfix names (90.6% versus its
95% threshold), so a narrower run-local first-step analyzer was used; it
passed the task's source-boundary and two-graph checks.

### 3. Falsifiable optimization card

Hypothesis: Inductor can fuse materialization/copy work across exactly the
first fixed transformer step and first Euler update, saving strictly more than
`2.318472648` ms without taking outer-graph ownership or changing persistent
input/cache contracts.

The candidate was rejected if compilation silently fell back, the isolated
saving was at or below the fresh bar, any persistent mutation was unaccounted,
the faithful gate or deliberate-fault control failed, a graph was added, or
the paired e2e result missed either `>=5%` or `>2 ms`.

The implementation was constrained to `backend=inductor`,
`fullgraph=False`, `dynamic=False`, and `triton.cudagraphs=False`; it excluded
vision, all nine postfix calls, the ten-step unroll, and the outer graph.

### 4. Real-tensor discriminator

The one actual real-weight compiler probe passed:

- compile time `9.534684` s;
- 23 generated kernels, 12 unique Dynamo graphs, 11 graph breaks, and 797
  hashed Inductor/Triton cache artifacts, proving non-eager execution;
- breaks were attributable to the Wall-X `m_rope` pybind seam, the native-GQA
  capture-state query, mask `aten.equal`, and the P3 pointwise pybind seam;
- accepted first-step median `9.056191921` ms over 100 CUDA-event repeats;
- compiled first-step median `6.246415854` ms over 100 repeats;
- empty-graph median `0.008576` ms;
- isolated saving `2.809776068` ms, strictly above the fresh
  `2.318472648` ms bar.

Accepted and compiled steps were separately captured after 20 warmups with
identical reset state. Every one of the eight fixed non-cache inputs remained
bitwise unchanged, accepted and compiled prefix-cache pointers were unchanged,
all 36 K/V layers were mutated in both paths, and `v_padding` was bitwise
equal. Fusion changed floating-point association, so state/cache values were
not bitwise identical: captured state max absolute drift was `0.0007340312`
and the largest K/V absolute drift was `2.078125`. Those differences were
accounted rather than hidden; the end-to-end BF16 gate below remained the
acceptance authority.

The isolated profiles reduced the first step from 1,619 children /
`9.398962` ms to 950 children / `6.469` ms. Run-local wrapper mistakes in the
fresh-bar literal check and scalar-byte hashing failed before `torch.compile`
was called; they produced no candidate compile or performance draw. After
those harness corrections, the single actual candidate probe above ran once.

### 5. Integration and terminal decision

The smallest adapter was integrated:

- one compiled callable is prepared before outer CUDA-graph capture;
- it is invoked exactly once in `_flat_body`;
- the unchanged accepted P6 postfix callable still runs nine times;
- Inductor cudagraph ownership stays disabled;
- guards fail closed on SM, capture state, shape, dtype, device, contiguity,
  grad/inference state, output structure, and output metadata;
- the prepared-input executor pins the final source hashes.

Worker-owned files:

- `vendor/walloss_fixed_index/full_step_compile.py` (new);
- `vendor/walloss_fixed_index/flat_outer.py`;
- `vendor/walloss_prepared_inputs/executor.py`;
- `tests/test_walloss_full_step_compile.py` (new).

Final source hashes:

```text
full_step_compile.py  5f48262301d72ba7b13fe17024ad533119aa64306a13041d35186b0ff0cebeb8
flat_outer.py         3c2a7b7dae6762ffa8cc6bda1391f7ff4db71682927818c8f8b6c5cf2c763f34
executor.py           71ef6033092dc1a8c4a757d3039f5653ed2984f553ad3c6100f387d7c0d94005
test module           2f88b916123aff37554a3dd00403543744791912bbae4681c6b7c75e4794cfe6
```

The paired artifact records the executable candidate before its required
post-measurement `VERDICT — MERGED` docstring and final executor source-hash
pin. `flat_outer.py` is identical; the only candidate-module delta is that
non-executable verdict text. The faithful gate and literal benchmark were
rerun from the final hashes above.

## Acceptance gates

Final default-on faithful gate:

```text
GATE PASS — rel_l2=3.876074e-03 cosine=0.999992490 shape=(1, 32, 26)
max_abs=8.026719e-03
```

Final default-on negative control:

```text
CONTROL PASS — broken_rel_l2=2.172822e-01 broken_cosine=0.978198886
```

Final rollback (`FULL_STEP_COMPILE=0`) faithful gate:

```text
GATE PASS — rel_l2=2.167594e-03 cosine=0.999997675 shape=(1, 32, 26)
max_abs=5.601406e-03
```

Smoke passed after every source edit and on the final state. The focused suite
for the full-step adapter, postfix adapter, and flat-outer contract reports
`24 passed, 2 skipped`. The strict v2 task-contract compiler passes.

## Paired e2e acceptance

The single accepted paired draw used separately constructed and captured
candidate-off/on executors, two warmups per arm, and the pre-registered order
`off,on,on,off,on,off,off,on,off,on`.

| Arm | Raw samples (ms) | Median (ms) | Range (ms) |
|---|---|---:|---:|
| off | 46.699337, 46.876843, 46.538582, 46.728742, 46.620163 | 46.699337 | 46.538582–46.876843 |
| on | 43.774817, 43.903639, 43.652672, 43.750638, 43.706699 | 43.750638 | 43.652672–43.903639 |

The measured saving is `2.948699053` ms or `6.314220383%`. The paired
five-percent bar is `2.334966848` ms, so the default-on candidate clears both
required thresholds.

| Arm | Top graphs | Graph children | Child busy (ms) | Outside kernels | Outside busy (ms) |
|---|---:|---:|---:|---:|---:|
| off | 2 | 8,945 | 36.875473 | 40 | 0.131170 |
| on | 2 | 8,276 | 33.912405 | 40 | 0.132256 |

The candidate removes 669 graph children and `2.963068` ms child busy while
outside work stays flat. Direct-copy launches fall from 964 / `3.738854` ms
to 456 / `2.105789` ms, fills from 433 / `0.588279` ms to 252 /
`0.319940` ms, and long-index gathers from 149 / `0.318524` ms to 4 /
`0.010433` ms. BF16 cat remains flat at 504 launches and about 1.86 ms.
Exactly one vision graph and one action graph remain, with no nested graph or
new outside-graph work.

The separately required literal benchmark command produced:

```text
47.630972, 46.219920, 46.158279, 46.129229, 46.225778 ms
median 46.219920041 ms
```

This standalone-process number is supporting contract evidence. The
same-process, order-balanced paired draw above is the task's acceptance
comparison and was not redrawn.

## Variants

- `accepted`: **KEPT ROLLBACK**. Exact accepted P6 inline first step selected
  by `ANE_WALLOSS_FULL_STEP_COMPILE=0`; paired median `46.699337` ms.
- `inductor_first_step`: **MERGED P7-C1**. Default-on; paired median
  `43.750638` ms, `6.314220%` faster, final faithful gate PASS.

Both named entries remain in `FULL_STEP_COMPILE_VARIANTS` with complete
`VERDICT` docstrings. No second compiler configuration or integrated
candidate was tried.

## Recipe outcomes

- `torch-compile-fusion-reopens-graph-replay-stop`: **HELD**. The existing
  outer action graph retained 1,619 first-step children; single-step Inductor
  fusion deleted 669 of them and produced the measured e2e win.
- `native-fragment-reachability-gates-fuse`: **HELD**. Fresh source-boundary
  evidence isolated the dependency-closed full-step region before compilation,
  and generated kernels/counters proved the selected fragments were reached.
- `fixed-contract-vla-megagraph-ladder`: **HELD**. Fixed guards remained
  fail-closed, and integration retained exactly two top-level graphs with no
  nested or unrolled graph.
- `walloss-b200-pointwise-portfolio`: **HELD**. P3 stayed enabled and
  unchanged; Dynamo segmented around its native pybind seam while fusing other
  first-step materializations.
- `walloss-native-gqa-fixed-attention`: **HELD**. Native GQA and its
  bottom-right causal mask remained enabled; its capture-state and mask checks
  were explicit graph breaks, not bypasses, and both gate arms passed.

No duplicate recipe was drafted: this run re-verifies the existing
compile-fusion, reachability, fixed-graph, pointwise, and native-GQA mechanisms
on the same fixed target. The orchestrator can append transfer evidence during
curation.

## NCU disposition and verification boundary

The optional post-win NCU pair was not collected. The causal evidence already
identifies a graph-level mechanism—669 deleted children, with direct-copy,
fill, and gather reductions—rather than a newly generated kernel-local
bottleneck. NCU would not change the e2e decision and was optional under the
task's one-pair cap.

The worker ran smoke, focused tests, strict task-contract validation, faithful
gate, negative control, exact benchmark, rollback gate, and source/diff checks.
The supervisor still owns the independent oracle guard, smoke, gate, control,
merge decision, archive, and shared progress recording.

Worker interval began `2026-07-29T21:48:15Z`. One isolated compiler candidate
and one integrated candidate were evaluated.

TASK-DONE walloss05-b200-full-step-compile-p7
