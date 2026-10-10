---
slug: clef-gdn-geometry-explore-r2
verdict: STOP
gate: n/a
default_on: false
win_bar_met: false
strategic_merge: false
regressions: Both isolated geometries failed the fixed timing filter; final runtime restored
metric_name: screen6_geomean_request_ms
metric_direction: lower
metric_level: L1
cell: clef-flash9b-m1pro-text-b1-4k
gate_module: enginetailor.models.clef_flash.explore_gate
precision: mlx_affine_q4_g64
recipe_outcomes: gdn-prefill-flashinfer-conventions=HELD;hybrid-shared-register-state-residency=NOT_APPLICABLE
direction_id: clef-continuation-gdn-scheduling
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: Neither scalar launch geometry met at least four positive pairs and a positive median paired gain at every fixed length
direction_evidence: RESULT.md,runs/clef-gdn-geometry-explore-r2/PLAN.md,runs/clef-gdn-geometry-explore-r2/filter-results.json,runs/clef-gdn-geometry-explore-r2/filter-process.json
direction_reopen_trigger: A separately registered task with new mechanism evidence or a prospectively justified protocol that resolves the observed order sensitivity; no redraw of these samples
summary: Both geometries rejected by the fixed isolated timing rule despite exact full output and state comparisons; zero complete-model calls
---

STOP. Neither `(32,2,1)` nor `(32,8,1)` passed the preregistered isolated
recurrence filter. This is TESTED_STOP for these two launch geometries, not
closure of the GDN direction. All tested outputs and final states matched the
installed VLM scalar reference exactly. No timing sample was dropped or redrawn.

The request metric `screen6_geomean_request_ms` is N/A before and after.
The configured `python -m enginetailor.models.clef_flash.explore_gate` is
NOT_RUN, as required by this task's zero-complete-model-call restriction.
Full-model numerical checks, semantic review, corruption controls, six-case
performance, independent anchor, retained-memory checks and final qualification
are all NOT_RUN. There is no GATE PASS, accepted source or model speedup claim.

Dispatch base is `ef0b4421f2ffef73dc40dda7a6384415fa799e39`.
The final source tree equals that dispatch base. The rejected helper was
removed after retaining its exact measured bytes in
`runs/clef-gdn-geometry-explore-r2/engine-filtered.py` and its patch in
`filtered-candidate.diff`. Its SHA256 is
`615629096252c11882a3fe81e7ab6e8c00293d98c91fbb2539f3847d29076127`.
No default-on or opt-in rejected runtime remains. The final terminal commit is
recorded in `terminal-source.json`; it is an empty commit documenting the STOP,
required by the candidate handoff's ahead-of-base check. RESULT.md and runs/**
remain uncommitted. The inherited 1GiB cache setting and per-call dense MLP
remain unchanged and finally unqualified.

Memory and evidence

Read the canonical ten-hour OBJECTIVE/PLAN, TASK-INTENTS, the old GDN scheduling
review, the packed-reuse STOP, recipes/INDEX.md, EXPERIENCE.md, both registered
recipes, and the owner Metal KernelWiki skill, README, optimization workflow,
measurement, msl-programming and msl-optimization pages. The profiling skill
confirmed that the existing target evidence, rather than a CUDA/Qwen3 probe,
is the appropriate starting point.

- `gdn-prefill-flashinfer-conventions` is HELD for preserving the recurrence
  boundary. It caused this trial to retain VLM Q/K normalization, positive decay,
  beta, BF16 output and FP32 state conventions. This does not transfer its CUDA
  implementation or published speedup.
- `hybrid-shared-register-state-residency` is NOT_APPLICABLE. The scalar source
  loads state before the token loop and stores it afterward. Neither repeated
  state traffic nor spills were established. No CUDA shared/register partition
  was imported.

The stock profile's 24 complete GDN diagnostics total
868.905540 / 3828.296456 / 7849.426123 ms at T405 / T1873 / T3514. These include
projections, convolution, normalization and recurrence. They identify the
consumer, not recurrence-only share or recoverable request latency. The
previous packed candidate failed its T405 filter and was not repeated.

Hypothesis and source contract

Changing independent SIMD rows per group may change scheduling costs without
changing each row's arithmetic. The candidate set was fixed in PLAN.md before
provider execution: two rows, then eight rows, against four rows. Grid remained
`(32,128,32)`. Source implies 2048 / 512 groups versus baseline 1024; this is
not an occupancy measurement. Each SIMD keeps its original reductions and
four source-level state floats per lane. No shared scratch or cross-SIMD barrier
appears in the reused source. Physical register residency was not measured.

The helper imports the actual installed
`mlx_vlm.models.qwen3_5.gated_delta._gated_delta_kernel` object. It changes only
the threadgroup tuple, with strict checks for the fixed shapes and dtypes.
It is never called by `load()`. Its VERDICT docstring identifies unqualified
isolated exploration and the unchanged default. The installed reference wrapper
is arm A. Both use the original contiguous-input handling, including the split
V view. No global monkeypatch, new MSL arithmetic, MLX-LM route, package change,
download, model load, or gate modification occurred.

Installed sources matched expected hashes and wheel RECORD before execution:

| Source | SHA256 |
| --- | --- |
| VLM gated_delta.py | c3eca0ae56026626a3302a08b8ce8a69f7fe7fdb08b41d94f27ad012d6c3270c |
| VLM language.py | bdeb2cb3e01338b9cfdb2a5fac7f021265dda62d81d75b952136d38839d4b953 |

Their archived copies and MIT notice are in the run folder. Metal device
inspection returned M1 Pro and maxThreadsPerThreadgroup `[1024,1024,1024]`.
Both launches have complete 32-lane rows, divide Dv128, and use only 64 or 256
threads. Every launch executed without a launch error. A per-pipeline resource
or occupancy query was not performed.

Try and fixed draw

PCG64 inputs use seed `2026101002 + 10*T + family`, B1/Hk16/Hv32/Dk128/Dv128,
and T405/1873/3514. Three families at each length use zero/nonzero/nonzero FP32
state and changed QKV/gate values. QKV is BF16, with a split V view; Q/K use the
installed scaling expressions and RMSNorm epsilon. The installed
`_compute_g_beta` produces FP32 decay and BF16 beta. State layout is
`[B,Hv,Dv,Dk]`. No real activations were captured.

All 18 candidate/length/family cases passed exact full Y/state comparison,
including shape, dtype and finite values, covering 151,781,376 compared elements.
Same-shape input changes changed output hashes. Every first call, warmup and
measured call retained both output hashes; every timed output also matched.
The independent CPU audit checked all 70 unique raw NPZ files and all 324 array
references against hashes and shapes. Values are stored as lossless FP32
representations, including BF16 values, not claimed as native BF16 storage bytes.

At every length and geometry, first calls were recorded separately, followed by
one warmup per arm and five pairs in fixed AB/BA/AB/BA/AB order. First calls
are the first geometry/shape calls in this process; the eight-row baseline is
already warmed by the two-row sweep, so these are not independent cold-start
or compiler-only measurements. Inputs are evaluated before timing. Each sample
builds fresh output graphs and evaluates Y plus state, then synchronizes before
stopping the wall clock. CPU comparison, conversion and archive writing are
outside timing. Timed outputs remain alive until the five pairs finish.

| SIMD rows | T | A median [min,max] ms | B median [min,max] ms | Positive pairs | Median paired gain |
| --- | --- | --- | --- | --- | --- |
| 2 | 405 | 4.926000 [3.466792,5.045667] | 3.567000 [3.513417,5.049417] | 3/5 | 27.9157% |
| 2 | 1873 | 18.994250 [18.674708,20.969375] | 19.659958 [18.563375,20.161792] | 2/5 | -2.5253% |
| 2 | 3514 | 62.132292 [60.044917,70.190959] | 57.984208 [48.051875,63.018125] | 4/5 | 6.8160% |
| 8 | 405 | 3.336750 [3.293000,5.101666] | 4.490709 [3.332917,5.229625] | 2/5 | -36.3714% |
| 8 | 1873 | 17.685291 [16.340042,18.879625] | 18.616875 [18.388834,20.746750] | 1/5 | -13.1625% |
| 8 | 3514 | 66.712750 [58.113167,81.987750] | 76.613542 [67.864333,86.869208] | 1/5 | -14.8409% |

Both fail the requirement of at least four positive pairs and strictly positive
median paired gain at every T. All 30 pairs, first-call and warmup samples are
in filter-results.json; TIMINGS.md lists every pair. T405 results are strongly
order-sensitive: two-row gains are positive in all AB pairs and negative in both
BA pairs; eight-row gains have the reverse sign pattern. The result rejects the
fixed candidates under this protocol. It does not identify a causal resource
limiter or prove either geometry universally slower. No profiler, instruction,
bandwidth, spill or occupancy evidence was collected.

Released active memory was 1,036 bytes at all six checkpoints. Cumulative process
peak was 574,931,980 bytes, including both arms and retained diagnostic outputs;
it is not a per-arm peak. The configured allocator cache limit remained exactly
1GiB, but observed cache bytes reached 1,099,727,116, so this is not a verified
hard retained-memory bound. No full-target memory claim follows.

Host was Apple M1 Pro, 16GiB, `applegpu_g13s`, macOS26.0, MLX0.32.3,
MLX-VLM0.7.4, MLX-LM0.32.0 and NumPy2.4.6 in the pinned provider. Load averages
before the filter were 6.61/5.65/8.53 on eight CPU cores. WindowServer and user
desktop processes remained active. Alternating pairs preserve the observations;
they do not remove all host-order, thermal or allocation effects.

Judge and handoff

The filter exited0 after 144.52 seconds. This means the diagnostic completed,
not that either candidate passed. `filter-process.json` records the 600-second
child timeout, started after lock acquisition. `execution-command.txt` records
the exact outer `orchestrate.lock_run --lock /tmp/enginetailor-metal.lock`
command and observed live PID chain. Provider smoke used the same lock policy.
Dispatch visibility remained `CUDA_VISIBLE_DEVICES=0`; no CUDA job was run.
The 45-minute task deadline is 2026-10-10T16:35:40Z.

Complete-model requests are worker0/verifier0/total0. The round ledger does not
exist because no model request or gate was started. The original corpus, old
deadline/ledger binding, oracle and judges remain untouched. No geometry
survived, so complete-GDN module testing and adapter construction were not
eligible under the staged plan. No new transferable recipe is justified.

Generic smoke passed before editing, after the helper edit and after restoring
the original source. Clef CPU smoke passed. Final guard and worker_handoff
receipts are kept in guard.log and handoff.log. The exact final tree and
commit are bound by terminal-source.json. A new evaluation would require a
new authorized contract and owner repair of protected deadline/ledger binding;
this worker did not self-dispatch.

Attention, reviewed by gpt-6-astra

The independent CPU reviewer confirmed the source and array hashes, all paired
summary calculations and the absence of full-model calls in the executed script.
The order sensitivity, cumulative memory and first-use limits above incorporate
its findings. Raw arrays total 432,910,852 bytes, exceeding the supervisor's
128MiB Git archive cap. A verified external copy is bound by EXTERNAL-ARRAYS.json
at `/Users/haiyan/Documents/Infinity/Agent4Kernel/experiment-artifacts/clef-gdn-geometry-explore-r2/raw`.
The worker's no-move/no-delete rule requires retaining the original runs/**
files. The supervisor must use that external copy and manifest when relocating
duplicate raw tensors for its compact archive. No archive or cleanup success is
claimed here. Neither copy is committed.

TASK-DONE clef-gdn-geometry-explore-r2
