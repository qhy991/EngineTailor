---
slug: minicpm-prefill-parity-diagnosis
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: equal_category_geomean_request_latency_ms
metric_before: 1544.4481404234627
metric_after: 1544.4481404234627
metric_direction: lower
metric_level: L2
cell: minicpm5-m4-agent-v1
gate_module: enginetailor.models.minicpm.gate
precision: bf16
fp8_baseline_attr:
recipe_outcomes: prefill-bucket-graph-capture=DID_NOT_HOLD;native-fragment-reachability-gates-fuse=HELD
direction_id: minicpm-prefill-parity-diagnosis
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: Retained df295dd passes complete quality; untouched archived 8d23 reproduces Chinese167/171 failure; all16 instrumented first differences localize to norm boundaries but no uninstrumented production repair is established.
direction_evidence: RESULT.md,runs/minicpm-prefill-parity-diagnosis/evidence/worker-completion-audit.json,runs/minicpm-prefill-parity-diagnosis/evidence/archived-red-gate-once-measurement.json,runs/minicpm-prefill-parity-diagnosis/evidence/all16-boundary-confirmation/localization.json
direction_reopen_trigger: New source-bound registered task with an uninstrumented causal norm-boundary intervention, unchanged complete gate/control/original-answer review/native EOS and both independent40-arm gain sets before any source admission.
integration_policy: archive_only
successful_source_qualification: false
production_causal_root: UNKNOWN
source_candidates: 0
summary: Complete read-only STOP; current source remains green, archived prefill red reproduced once, bounded full16 norm localization retained without source or environment changes.
---

# Read-only outcome and immutable populations

This task admits no candidate source, environment update, optimization gain,
successful source qualification, saturation or target delivery. HEAD remains
`df295dd7f4c309fb0e30315f81ece536c746c76e`, exactly `.task-base`, with an empty
tracked/index diff and zero worker commits. All replay programs are uncommitted
run evidence. The accepted runtime selection remains as dispatched; `default_on:
false` describes this diagnostic's lack of a new enabled implementation.

The current and archived sources are distinct populations. Current df295dd
includes the admitted final-position head and packed residual ownership path;
archived `8d23d636907d31f96b8b4007aa826e0e243b9f26` is the rejected whole-prefill
candidate based on `1603e11fcf97136636ef53419e07f9d60e56dfac`. Their numerical
counts are not an A/B gain comparison. The original teacher corpus remains
source-bound to `c8b0de5e`; semantic originals remain the immutable
`92b318dcfb524b3bd05d8cbe58c8834c4dd57363/public` collection. Neither original
was regenerated or overwritten.

The compiled v2 contract has no legacy warnings or unknown benchmark fields.
The dispatch-pinned worker window is 20:00:28–22:00:28 UTC on 2026-10-05,
including setup, lock waits, report and handoff. Optional work cutoff is
21:45:28 UTC; the last model diagnostic ended at 20:23:06 UTC. The later campaign
hard deadline in TASK prose does not extend this worker clock.

# Exact retained-source acceptance evidence

| Check | Exact result |
|---|---|
| Registered gate | GATE PASS; 430/433 = 99.307159%; EN262/262, ZH168/171 = 98.245614% |
| Separate corrupt gate | CONTROL PASS; corrupt0/433, both language populations rejected |
| Complete semantic review | All16 original/candidate pairs read; 16 identical full text/raw text/token IDs/EOS; trusted --check-review accepted |
| Registered benchmark | One complete repeats5 draw, all80 raw samples; 1544.448140423463 ms absolute |
| Unobserved native-EOS wall | One full16 warmup + one full16 final pass; 1540.817530048244 ms geometric mean completion |
| Native final answer identity | All16 complete text/raw/token/prompt/EOS outputs equal the reviewed exact-source candidate |
| Supplementary return observer | All32 warmup/final outputs equal canonical; timing overhead excluded from admission |
| Structural checks | CPU smoke and source guard PASS before and after; all9 runtime bytes equal exact dispatch Git blobs |

The registered commands, under the old pinned Python, were exactly:

```sh
python -m enginetailor.models.minicpm.gate --candidate-variant=candidate
python -m enginetailor.models.minicpm.gate --candidate-variant=candidate --negative-control
python -m enginetailor.models.minicpm.bench --candidate-variant=candidate --repeats=5
```

Raw logs, `*-measurement.json`, `*-process.json`, and reconstructed all433
per-position scorer outcomes are under `runs/minicpm-prefill-parity-diagnosis/evidence/`.
The position artifacts retain each frozen teacher token and exact match/mismatch
outcome from the scorer's mismatch-step lists; they do not invent wrong predicted
token IDs, which the registered gate does not print. The current mismatches are
code-zh-fix14, retrieve-zh-exception22 and history-zh-plan27 (zero-based).

The one absolute draw is deliberately reported as before = after; there was no
paired measurement or gain decision. Category latencies are tool_use
1453.349108610, coding
1780.990425941, retrieval
2230.987183320, conversation
985.291444414 ms. Per-case-median TTFT geometric
mean is 287.651318665176 ms and decode ms/token geometric mean is
53.243851457021 ms. These logical wall measurements identify a prefill-containing
request regime; physical removable share, top shader time and attainable gain
remain UNKNOWN. No eager-module or graph-cut timing is assigned to the selected
compiler's recoverable cost. The clean benchmark and unobserved wall each record
peak 5837574252 bytes.

The trusted wall helper's SHA256 is
`bee2534b5b90bc4ab0b869c5df71e01563f40bdb5f596b6b4d66ee107e65c580`.
`complete-answer-wall.json` preserves its original unobserved timing and full
answers: input preparation 4998.428417020 ms, model
preparation 869.738749985 ms, whole-suite warmup
30347.107790993 ms. Observer timings are separate in
`observed-native-wall.json`; its all32 raw returns are retained and never replace
the unobserved wall or primary80 samples. Native observer teardown is 8 active /
0 cached bytes, with model and seams released.

# Full real-answer review

I read all16 complete messages/tools/rubrics, both full forty-entry retrieval
logs, and every full original/candidate answer, including XML function and param
tags, JSON fields and booleans, Python, path constraints, claims and native EOS.
Reviewer identity, complete excerpts and individual reasoning are in
`semantic/review.json`; the immutable pairs, candidate, original, receipt and
trusted review-check log are retained. All16 outputs are identical, which is a
regression verdict, not factual correctness.

Original errors remain explicit: dry_run=false despite preview-only intent;
the false claim that `x is None` equals `not x`; missing owners in `["B","C"]`;
relative/missing project roots; the Chinese correction still returning docs;
and the English plan including finalization/commit despite proposal-before-edit.
The English summary already omits the no-deletion fact, and the mutable-default
explanation is imprecise. No candidate error, omission, refusal, unreadability or
truncation was introduced. The complete XML tool selections and exact paths,
valid routing JSON, corrected list functions, interval assertions and exception
owner/checksum/prohibition meaning remain unchanged.

# Archived red reproduced once

A supported task-owned detached checkout of 8d23 ran its original gate, imports,
protected files and frozen inputs with no tracked or untracked source changes.
One fresh locked process returned exit1 and GATE FAIL: 429/433 overall,
EN262/262 and ZH167/171 = 97.660819%, below98%. Every case, all433 positional
outcomes, raw stdout, source/environment/helper/argv/PID/deadline bindings and
red exit are preserved in `archived-red-gate-once*`. The mismatches are
code-zh-fix14, code-zh-review17, retrieve-zh-table2, history-zh-plan27. Its built-in
corrupt-output control was rejected. This red counterfactual was not redrawn and
does not qualify the current source.

The CPU source audit confirms the other seven protected/runtime files are
byte-identical across old base, red source and current source; public norm/RoPE
and accepted local seams have unchanged ASTs. Frozen suite SHA is
`9d7c0174608a8f4263beedf2ed842e12149c8e9fe8840331d5b850aa2e2d6842`, teacher
corpus SHA is `622b5c1e496bcde47ee562366ba53db63777663690c6abb3b9933a0320e7cdd8`.
The current fresh-prefill head and Session schedule match their independent
admission. Previously rejected contiguous-view/output-root, native KV-write,
explicit-weight and native norm/RoPE ideas were not retried as repairs.

# Bounded localization and full16 confirmation

The prospective ranked hypotheses were layout-sensitive SDPA, projection /
residual / MLP rounding, and earlier norm/Q drift. The fixed uncropped real
geometry set was code-zh-fixP76, tool-zh-searchP342, retrieve-en-exceptionP2029.
Every probe used original hidden arrays, original BF16 weights, positions
0..P-1, offset0, full causal prompt and native capacity256 rounding. Q is
included with K/V. Q shape is `(1,16,P,128)`, K/V `(1,2,P,128)`, hidden
`(1,P,2048)`. Actual byte strides, masks, dtypes, primitive DOTs, full elementwise
counts/max/hash/first indices and bounded typed raw excerpts are preserved.
There are no context crops, public precision changes, copied weights, question
workarounds, new kernels or tile sweeps.

The fixed set's first hidden differences are zero-based layers7/1/0. On identical
original inputs, native decompositions equal the actual native layer outputs.
Q/K/V matmul, head views, both NeoX rotations, live-prefix causal SDPA, output
projection and rounded attention residual all match. First BF16 drift is
post_norm: 23/17/44 elements; same-input one-block outputs differ46/465/700
elements. These observations narrow the first hidden-to-KV propagation before
the previously observed KV drift at layers8/2/1. First top1 identity alone is
not substituted for the teacher gate.

One full16 boundary confirmation retained every outcome:

| Case | P | Layer (0-based) | First BF16 seam | Different elements | Max abs |
|---|---:|---:|---|---:|---:|
| tool-zh-search | 342 | 1 | post_norm | 17 | 0.00390625 |
| tool-en-read | 338 | 1 | post_norm | 17 | 0.00390625 |
| tool-zh-json | 89 | 1 | post_norm | 29 | 0.00390625 |
| tool-en-route | 89 | 7 | post_norm | 23 | 0.0009765625 |
| code-zh-fix | 76 | 7 | post_norm | 23 | 0.0009765625 |
| code-en-fix | 83 | 1 | post_norm | 16 | 0.00390625 |
| code-zh-review | 77 | 7 | post_norm | 23 | 0.0009765625 |
| code-en-test | 91 | 2 | input_norm | 12 | 0.015625 |
| retrieve-en-exception | 2029 | 0 | post_norm | 44 | 0.001953125 |
| retrieve-zh-exception | 2032 | 0 | post_norm | 47 | 0.001953125 |
| retrieve-en-summary | 126 | 0 | post_norm | 22 | 0.001953125 |
| retrieve-zh-table | 100 | 0 | post_norm | 15 | 0.001953125 |
| history-zh-plan | 181 | 1 | post_norm | 17 | 0.00390625 |
| history-zh-correction | 183 | 1 | post_norm | 17 | 0.00390625 |
| history-en-plan | 168 | 1 | input_norm | 14 | 0.03125 |
| history-en-correction | 169 | 1 | input_norm | 14 | 0.03125 |

Thirteen equal-input post-norm boundaries are reproduced exactly by changing
only the diagnostic runtime normalizer from FP32`0x3a000000` (1/2048 =
0.00048828125) to FP32`0x39fffffe` (0.0004882812 after seven-significant-digit
printing). The eager exact-factor norm matches native in all16; the static mean
matches the printed-factor mean in all16. In the three input_norm cases, actual
native and compiled norm outputs match the complete expanded norm-output hashes
respectively. Their later post-attention inputs already differ, so the
post-norm-only prediction has1950/8511/8402 mismatches; these counterexamples are
retained, not counted as equal-input post-norm confirmations.

The exact official old MLX Git blobs explain why this is a concrete hypothesis:
[`print_float_constant`](https://github.com/ml-explore/mlx/blob/68cf2fddd8de5edd8ab3d926391772b2e2cedad8/mlx/backend/common/compiled.h)
uses float digits10+1 (seven significant digits);
[`mean` / `number_of_elements`](https://github.com/ml-explore/mlx/blob/68cf2fddd8de5edd8ab3d926391772b2e2cedad8/mlx/ops.cpp)
returns a scalar inverse count for static tracing but a NumberOfElements node
for dynamic tracing. Accepted local norms are shapeless; the archived outer
prefill is shape-specific. These source facts and the observed mean/literal
replays support a normalizer-serialization mechanism for instrumented drift.
All fetched files match the previously pinned complete official Git tree;
receipt URLs, Git blob SHA, SHA256 and source text are retained. No library
source was installed or patched.

**Production causal root remains UNKNOWN.** Additional return roots, per-layer
isolation and diagnostic materialization can alter compiler fusion/layout.
Pre-simplification DOTs contain Matmul/Add/Sum primitives but do not identify the
executed shader. No uninstrumented whole-source intervention, repaired gate,
source nomination or gain follows from these matches. The one permitted
full16 confirmation is complete; no further model probes or repair sweep were
launched. Reopening requires a separately registered source-specific task,
uncut causal evidence and the full unchanged acceptance protocol.

Probe peaks are 6,586,125,774 and 6,609,702,506 bytes, separate from clean
measurements. Both processes release model/seams to8 active/0 cached bytes.
The trace audit hashes81 files totaling24,571,047 bytes, below the24 MiB limit
(25,165,824 bytes); no full weights or huge tensor dumps are retained.

# Memory, environment, ownership and handoff

Recipes/INDEX and relevant EXPERIENCE were read before probing, along with the
complete copied comparison report, PREFILL-MINIMIZATION-PREPARATION and
PACKED-PREFILL-DIAGNOSIS-INPUTS/current auditor. The profiling skill selected the
real MiniCPM/Metal rung; no unrelated Qwen/CUDA profiler or vendor probe was run.

`prefill-bucket-graph-capture=DID_NOT_HOLD`: its already-correct-prefill
precondition fails on the archived red implementation, so its historic CUDA
replay gain cannot justify admission here. `native-fragment-reachability-gates-fuse=HELD`:
selected regimes and source-bound consumers were proven before interpreting
cuts; no flag state, native M1 fragment or local norm fusion was assigned a
whole-prefill physical ceiling. No recipe was edited/drafted under this
zero-source contract; production causality is unresolved.

The immutable old environment remains MLX/Metal0.31.2 + MLX-LM0.31.3, the pinned
old venv Python and original MiniCPM snapshotf97400052a43d642bbc6e9975e2397e3ae6a6b52.
SDKROOT remains MacOSX15.4.sdk, HF/Transformers offline, and the dispatch lease
CUDA_VISIBLE_DEVICES=0 was never changed or used to select another accelerator.
Before/after inventory, all41 RECORD hashes, package metadata and seven LM
source/AST bindings equal the frozen originals. Only the five reviewed additive
WHEEL probe keys are accepted; their original binding is independently checked.
No install, uninstall, upgrade, stock-site patch or model download occurred.

Every model command ran once under the common Metal lock. Gate/control/bench/
wall/probes used trusted lock_run; trusted MAIN semantic_compare owned its lock
and was never wrapped. The semantic parent queued while the control held the
lock: parent intervals include wait, whereas the candidate.log creation
20:04:15.966215Z is a conservative model-child launch lower bound after control
termination20:04:11.419425Z. Trusted lock ownership and non-overlapping execution
bounds are audited; no overlapping resident model or idle service was retained.
Exact source/env/helper/argv/PID/start/end/return/deadline receipts are retained.

The owned archived checkout was clean and removed normally after source,
Git/hash and teardown evidence were preserved. A verified2278-byte Git bundle
and portable base64 JSON retain8d23, requiring immutable base1603; no task/main
ref was changed and no forced cleanup was used. Three dispatch-existing,
untracked manager helpers would fail strict handoff. Each exactly matched its
trusted main copy; it was preserved byte-for-byte in `dispatch-helper-sidecars/`
and only the redundant task copy removed. Main originals and target source are
untouched; handoff source preflight now passes.

CPU-only receipt-script failures and their corrected versions are retained in
`cpu-audit-attempts.json` / `cpu-audit-v2-interval-limit.json`; no failed model run,
red gate or timing draw was discarded/repeated. Final worker audit PASS proves
the registered sets, bindings, raw summaries, original-answer identity, frozen
environment, bounded diagnosis and source preservation. Root RESULT and all
runs evidence remain uncommitted and untracked/ignored for supervisor archive.
Independent supervisor verification/binding remains the integration authority.

Report prepared 2026-10-05T20:37:47.009943+00:00.
Trusted MAIN worker_handoff follows this report, after final marker. No human
permission, next-task choice or worker self-dispatch is needed.

TASK-DONE minicpm-prefill-parity-diagnosis
