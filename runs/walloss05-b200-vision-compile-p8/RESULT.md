---
slug: walloss05-b200-vision-compile-p8
verdict: WIN
gate: PASS
default_on: true
win_bar_met: true
strategic_merge: false
regressions: none
metric_name: e2e_action_chunk_ms
metric_before: 44.5784660987556
metric_after: 41.47168295457959
metric_direction: lower
sla_target:
metric_level: L2
cell: walloss05-b200-ptx-sass-operator-optimization
gate_module: omoe.gate_walloss
precision: bf16
fp8_baseline_attr:
recipe_outcomes: torch-compile-fusion-reopens-graph-replay-stop=HELD;native-fragment-reachability-gates-fuse=HELD;fixed-contract-vla-megagraph-ladder=HELD;attn-backend-gputime-under-graph=HELD
direction_id: p8-vision-inductor-fusion
direction_outcome: TESTED_WIN
direction_reason_code: MEASURED_WIN
direction_reason: Compiling exactly the fixed real vision body removed 519 vision-graph children and improved the same-process paired e2e median by 3.106783 ms or 6.969246% with faithful gate, control, smoke, rollback, static-state, and exact two-graph contracts green.
direction_evidence: RESULT.md,runs/walloss05-b200-vision-compile-p8/evidence/paired-vision-compile-ab.json,runs/walloss05-b200-vision-compile-p8/evidence/vision-compile-discriminator.json,runs/walloss05-b200-vision-compile-p8/bench-vision-compile.json
direction_reopen_trigger:
summary: Default-on fixed-shape vision-body Inductor fusion cuts paired Wall-OSS-0.5 B200 action latency from 44.578466 to 41.471683 ms while preserving an exact environment rollback.
---

# P8 result — default-on vision-body Inductor fusion

VERDICT: **WIN / TESTED_WIN**. `ANE_WALLOSS_VISION_COMPILE=1` is
default-on for the fixed B200 workload. `ANE_WALLOSS_VISION_COMPILE=0`
selects the accepted R9 `_vision_body` without compiling it.

## Target and provenance

The run used:

- model `x-square-robot/wall-oss-0.5` at checkpoint
  `b7dc23a82dbf70a65859c9fdd596703234597028`;
- prepared Wall-X at
  `$HOME/walloss/wall-x-prepared-padding-r11`, commit
  `334c872832e3a10332054b6044b8a7127194f68e`;
- one leased `CUDA_VISIBLE_DEVICES=0`, NVIDIA B200, 148 SMs, compute
  capability 10.0;
- Python 3.10.20, torch 2.10.0+cu128, CUDA 12.8, Triton 3.6.0;
- native BF16 with TF32 off, B=1, two 448×448 cameras, H=32, D=26, and ten
  flow steps;
- accepted native-GQA, layout-glue, pointwise-portfolio, postfix-compile, and
  full-step-compile switches on, with rejected M32 GEMM fixed off;
- worker base `959f9748940b90746c297b081f1f23df517acca7`.

No package, stock site-package, external Wall-X source, checkpoint, oracle,
gate, benchmark, or acceptance semantics were changed.

## Accepted-path requalification and bottleneck

With `ANE_WALLOSS_VISION_COMPILE=0`, the accepted P7 path passed:

```text
GATE PASS — rel_l2=3.876074e-03 cosine=0.999992490
CONTROL PASS — broken_rel_l2=2.172822e-01 broken_cosine=0.978198886
```

The fresh accepted benchmark retained these five samples:

```text
48.012350, 46.515193, 46.684020, 46.209553, 46.509656 ms
median 46.515193069 ms
fresh five-percent bar 2.325759653 ms
```

A fresh trace confirmed exactly one vision graph plus one action graph. The
vision graph remained a dependency-closed `_vision_body` region with 1,071
children and `7.916252` ms busy. It covered real `(2048,1176)` BF16 pixels,
patch embedding, window-index reorder, 32 official visual blocks, merger, and
reverse-index output `(512,2048)`. The schedule retained 28 window-attention
blocks and four full-attention blocks at indices 7, 15, 23, and 31.

Two run-local analysis-wrapper failures occurred before candidate compilation:
the first omitted the repository root from `sys.path`, and the second reused
stale P6 analyzer globals after successfully writing the fresh trace. The
preserved trace was analyzed offline; neither failure invoked the compiler or
consumed a candidate.

## Real vision-body discriminator

The single real-weight compiler probe used only:

```text
backend=inductor
fullgraph=False
dynamic=False
triton.cudagraphs=False
```

It compiled exactly `_vision_body` under `torch.no_grad()` with ordinary
persistent tensors. The probe recorded:

- compile time `3.961397` s;
- 13 generated kernels, 16 unique Dynamo graphs, 15 graph breaks, 99 calls
  captured, and 371 new cache/debug artifacts;
- accepted median `7.574944019` ms over 100 CUDA-event samples;
- compiled median `3.946848035` ms over 100 CUDA-event samples;
- empty-graph median `0.008352` ms;
- isolated saving `3.628095984` ms, strictly above the fresh
  `2.325759653` ms admission bar;
- accepted profile 1,071 children / `7.911111` ms versus compiled 552
  children / `4.073810` ms.

Pixels, metadata values and descriptors, official module identities,
parameters, buffers, strides, devices, pointers, and versions were unchanged.
The compiled output was not bitwise identical because fusion changed
floating-point association: rel-L2 `0.037933737`, cosine `0.999280334`,
max-absolute drift `3.15625`. That drift was recorded rather than hidden; the
faithful end-to-end BF16 gate remained the acceptance authority.

## Integration

The admitted implementation adds one env-gated adapter:

- the compiled callable is constructed and warmed before R9 capture;
- exactly one selected vision-body call occurs inside the unchanged capture;
- Inductor cudagraphs are disabled, leaving R9 as the sole vision-graph owner;
- `VISION_COMPILE=0` selects the accepted `_vision_body`;
- shape, stride, storage offset, dtype, device, contiguity, grad/inference
  state, SM capability, capture state, and output metadata fail closed;
- exactly one vision graph and one action graph remain;
- the P3/P6/P7 action path is unchanged;
- the prepared-input executor pins the final vision source hashes.

Named variants retained in `VISION_COMPILE_VARIANTS`:

- `accepted`: **KEPT ROLLBACK P8-C1**, paired median `44.578466` ms;
- `inductor_vision_body`: **MERGED P8-C1**, paired median `41.471683` ms.

No second compiler configuration or second integrated candidate was tried.

Final worker-owned source hashes:

```text
vision_compile.py                 b7a097ad793e1890ce909447ad6ad83dcb4b8fe8c3416949d250e1c0db7cbd68
walloss_vision_graph/executor.py  534d3a29e2e06c28b587c69f62581ca53f5542830e0542126ba864ba5d0b809e
prepared_inputs/executor.py       71be555ee0377f2aad26c625dc12a2abdee6e329b359930ad9ce50bab79557d2
test_walloss_vision_compile.py    3e22a794e48e4cda21eb98c09f07fb070b7106ec504fde1f23baf043f9ae88f1
```

The paired artifact hashes the executable candidate before the required
post-measurement `VERDICT — MERGED` text and corresponding source-attestation
update. Those edits do not change execution; the faithful gate and literal
benchmark were rerun from the final hashes above.

## Acceptance gates

Final default-on gate:

```text
GATE PASS — rel_l2=2.785692e-03 cosine=0.999996126 shape=(1, 32, 26)
max_abs=6.961942e-03
```

Final default-on negative control:

```text
CONTROL PASS — broken_rel_l2=2.172630e-01 broken_cosine=0.978209972
```

Final rollback gate with `ANE_WALLOSS_VISION_COMPILE=0`:

```text
GATE PASS — rel_l2=3.876074e-03 cosine=0.999992490 shape=(1, 32, 26)
max_abs=8.026719e-03
```

CPU smoke passed on the final source, the strict v2 task contract passed, the
oracle guard passed with warnings treated as errors, and the focused suite
reported `17 passed`.

## Same-process paired acceptance

The accepted paired draw constructed and captured separate off/on executors,
used two warmups per arm, and retained five synchronized samples per arm in
the pre-registered order
`off,on,on,off,on,off,off,on,off,on`.

| Arm | Raw samples (ms) | Median (ms) | Range (ms) |
|---|---|---:|---:|
| off | 44.578466, 44.612003, 44.472485, 44.493345, 44.943582 | 44.578466 | 44.472485–44.943582 |
| on | 41.312674, 41.471683, 41.800780, 41.587894, 41.343467 | 41.471683 | 41.312674–41.800780 |

The saving is `3.106783144` ms or `6.969246401%`. The paired five-percent bar
is `2.228923305` ms, so this clears both required conditions: at least 5% and
strictly more than 2 ms.

| Arm | Vision children / busy | Action children / busy | Outside kernels / busy |
|---|---:|---:|---:|
| off | 1,071 / 7.908668 ms | 7,205 / 26.006905 ms | 40 / 0.129694 ms |
| on | 552 / 4.066619 ms | 7,205 / 25.972847 ms | 40 / 0.131039 ms |

Both arms launched exactly two top-level graphs. Both retained one non-nested
vision graph, unchanged static pointers, bitwise-equal pixels and all six
metadata tensors, equal parameter signatures, and equal measurement deltas of
eight refreshes and eight replays. The executors and graph objects were
separately constructed. Candidate/off normalized outputs differed by rel-L2
`0.002021027` and cosine `0.999997973`, consistent with the accounted
association drift and well inside the faithful gate.

The first paired harness run completed GPU timing but failed before writing a
result because a `torch.dtype` in the parameter signature was not JSON
serializable. The evidence serializer was changed to stable text, smoke and
syntax checks passed, and the task's one allowed infrastructure retry produced
the sole accepted paired artifact reported above.

The required standalone benchmark produced:

```text
42.495374, 39.771220, 40.112853, 39.516240, 39.927793 ms
median 39.927792968 ms
```

That separate-process artifact is supporting contract evidence. The
same-process balanced pair above is the acceptance comparison and was not
redrawn.

## Recipe outcomes

- `torch-compile-fusion-reopens-graph-replay-stop`: **HELD**. The existing
  vision graph exposed 1,071 replay children; compiling its dependency-closed
  body removed 519 and produced the end-to-end win without changing graph
  ownership.
- `native-fragment-reachability-gates-fuse`: **HELD**. Fresh source-boundary
  evidence selected the real body before compilation, while generated kernels,
  compiler counters, and the 552-child compiled profile proved the selected
  fragments executed.
- `fixed-contract-vla-megagraph-ladder`: **HELD**. Fixed-contract guards
  remained fail-closed, and integration retained exactly one vision graph and
  one action graph with no nested graph.
- `attn-backend-gputime-under-graph`: **HELD**. CUDA-event and graph-child GPU
  time, not host labels, quantified the vision saving; FlashAttention-2 stayed
  enabled and unchanged in both arms.

These four existing recipes fully explain the mechanism, so no duplicate
recipe was drafted.

## Evidence

- `runs/walloss05-b200-vision-compile-p8/evidence/vision-compile-discriminator.json`
- `runs/walloss05-b200-vision-compile-p8/evidence/paired-vision-compile-ab.json`
- `runs/walloss05-b200-vision-compile-p8/evidence/paired-vision-compile-profile-trace.json`
- `runs/walloss05-b200-vision-compile-p8/bench-vision-compile.json`
- final gate, negative-control, rollback, smoke, focused-test, guard, and
  task-contract logs under the run-local evidence directory.

TASK-DONE walloss05-b200-vision-compile-p8
