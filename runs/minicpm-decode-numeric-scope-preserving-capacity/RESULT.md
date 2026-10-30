---
slug: minicpm-decode-numeric-scope-preserving-capacity
candidate_commit: 6264780bc443b53ef8e5de9241a0a3e14cfa93f5
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: TPOT regression guard fails on both 8K cells; no new answer regression
metric_name: equal_cell_tpot_ms_sum
metric_before: 310.75773310231585
metric_after: 313.79678296855667
metric_direction: lower
metric_level: L2
cell: minicpm5-m4-agent-v1
gate_module: enginetailor.models.minicpm.gate_ane
precision: bf16
fp8_baseline_attr:
recipe_outcomes: compile-fusion-of-parity-mandated-seams=DID_NOT_HOLD;parity-seam-table-memoization=DID_NOT_HOLD
direction_id: minicpm-decode-numeric-scope-preserving-capacity
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: Separate BF16 whole-step coverage preserves all768 parent tokens and final quality, but the complete registered draw has TPOT HL gain -0.899284percent with p_faster1.0 and both8K cells failing the TPOT regression guard; no source integration.
direction_evidence: RESULT.md,runs/minicpm-decode-numeric-scope-preserving-capacity/bench/bench-longctx.json,runs/minicpm-decode-numeric-scope-preserving-capacity/final-gate.log,runs/minicpm-decode-numeric-scope-preserving-capacity/final-control.log,runs/minicpm-decode-numeric-scope-preserving-capacity/longctx-review.json,runs/minicpm-decode-numeric-scope-preserving-capacity/long-diagnostic.json,runs/minicpm-decode-numeric-scope-preserving-capacity/semantic/receipt.json,runs/minicpm-decode-numeric-scope-preserving-capacity/semantic-validation.log
direction_reopen_trigger: A separately authorized distinct source design must expose recoverable cost in the uninstrumented long consumer and address the measured8K regression while retaining old offset-and-capacity precision selection and the complete fixed acceptance set; do not redraw these unchanged bytes.
summary: STOP at6264780b after one complete10-valid-block/3-MLX-block draw; TPOT medians sum310.757733->313.796783ms and both8K guards regress despite final gate/control and all answer reviews passing; accepted source remainsc354c14a.
---

# Scoped long BF16 whole-step trial — STOP

**Do not integrate candidate `6264780bc443b53ef8e5de9241a0a3e14cfa93f5`.**
The unchanged registered command printed **BENCH REJECT**. The sum of six TPOT
medians worsens **310.757733 → 313.796783 ms** (**0.977948% slower**).
Paired Hodges–Lehmann gain is **−0.899284%**, exact one-sided
**p_faster=1.0**, **p_slower=0.0009765625**. Both8K TPOT cells fail the
registered regression guard. Final **GATE PASS**, **CONTROL PASS**, fresh
six-cell review PASS and **SEMANTIC REVIEW ACCEPTED** do not override that loss.

The independently accepted parent remains
`c354c14a779ee2a0f767674799a45d7fd284a5bd`. This is a worker-measured STOP;
independent supervisor verification/archive is separate. No campaign merge,
source promotion, remote publication, saturation or target delivery is claimed.
`default_on: false` denotes no admitted tip change; the archived trial branch
selects the measured new candidate by default.

## Authority, environment and reuse

Read the compiled contract first, then TASK/AGENTS and the repository contribution,
philosophy and architecture rules. Read all four archived decode RESULTs, the
controller's SCOPED-GRAPH-REOPEN.md/CPU ABI/plan, both current recipe warnings,
actual candidate.py/engine.py and installed MLX compile/stream/native-KV APIs.
Applied engine-design, hillclimb, measurement-design including Metal, profiling
and acceptance skills. No LATEST or prior local handoff existed. Full preparation,
commands and corrections are retained in `runs/minicpm-decode-numeric-scope-preserving-capacity/report-preparation.md`,
`design.md`, `trusted-best.json`, `controller-status.json` and `host.json`.

Trusted controller status, the independently green pipeline receipt and its
verified hash/merge identifyc354 as accepted best; HEAD alone was not trusted.
Submission preflight is not_configured: this package has no external evaluator
best/preflight action. The absolute trusted guard ran from worker permissions
and passed before device work and after commit. An initial guard redirection
used controller cwd and failed before execution; the corrected worker invocation
passed without permission widening. An early gate overlapped the source-edit
window; `exact-parent-gate.log` from the clean integration checkout is the
canonical unchanged-parent gate. Git commit succeeded despite a packed-refs.lock
housekeeping EPERM warning. No access restriction was bypassed.

TASK/controller TRACKING.md explicitly permit local tracking and forbid remote
work, so no issue/PR/Project operation was attempted. Role is WORKER on the exact
task branch. The v2 contract has no legacy warnings or unknown metric/repeat/gate.
Its six-cell longctx workload governs over the older agent-v1 intake metadata.

Target is MiniCPM5-2B BF16 snapshotf97400052a43d642bbc6e9975e2397e3ae6a6b52,
Apple M4/16GiB, B1/fresh native KV/128 fixed greedy outputs per cell, no EOS stop.
The immutable absolute ANE-venv interpreter is Python3.13, MLX0.31.2/MLX-LM0.31.3;
actual host is macOS27.0.1, current boot10-25. All runtime commands use that Python
explicitly despite PATH's Homebrew ordering. No install, download, snapshot,
stock-site-packages, oracle, gate, benchmark, corpus, prompt or generation change.
No CUDA vendor probe or alternate GPU selection. Every device stage holds BOTH
canonical Metal locks through lock_run, with one resident model at a time.

Recipes `compile-fusion-of-parity-mandated-seams` and
`parity-seam-table-memoization` selected ordered compiler/table reuse rather than
new kernels or rejected precision expansion. Both are **DID_NOT_HOLD for this
composition's prospective workload-gain claim**. Table/policy correctness holds
locally; no separate memoization speedup or universal compiler failure is inferred.
Historical43b0e9af/cc8dd128/a3f4ea3d rejects remain immutable and were not imported
as runtime diffs or redrawn.

## Evidence, hypothesis and two designs

Before editing, this worker measured the immutable parent's complete six requests
(`diag/baseline.json`). Each long cell had128 offset-bound whole-step fallbacks
and0compiled calls; single-request TPOT was53.630/56.808/53.962/57.375ms.
Those are unpaired readiness measurements, not admission medians.
The accepted parent's earlier paired stock ratios1.03658..1.05161 identify
residual complete-consumer cost, **not a recoverable ceiling**.

Prior source-bound c354 barrier attribution's largest long sections are BF16 MLP
projections65.45..67.97ms, attention projections47.45..51.79ms and RoPE22.39..26.80ms.
Its barriers expand53..57ms production to219..250ms. These altered-boundary wall
intervals cannot be added or interpreted as physical GPU-busy/idle shares.
No new capture/replay/profiler was authorized or run; xctrace is unavailable.
Physical kernel clocks, GPU-busy share and causal attribution of added cost
remain unknown. The selected lever is complete long-offset graph coverage.

Compared **A**, reuse the accepted full-step body with explicit BF16/None inputs
and an independent execution/table envelope, with **B**, a separate stable long
BF16 callable/native ordering that avoids argument-tree polymorphism but can
require a trace for each changing live length. B adds another closure/trace and
state/compile costs. SelectedA for direct reuse and capacity-specialized traces;
B was not built. One implementation version, no repair or unrelated lever.

Prospective falsifier: any API/state/resource/registered quality failure or the
one complete BENCH REJECT stops this candidate. The conditional suite forecast
[−1,3]% included a loss, with no claimed recoverable ceiling. Observed HL−0.899284%
is within that forecast but falsifies the useful-gain prediction for this exact
composition. No threshold was relaxed after the result.

## Source, precision policy and state

Only `enginetailor/models/minicpm/candidate.py` changes (+34/−7), committed before
timing. The accepted full-step arithmetic and native library calls are reused.
Execution capacity8448 is separate from old local/block/precision capacity4096;
a longer table does not expand local/block/prefill scope. Newly eligible calls
pass42None projection leaves: every projection remains BF16. Old eligibility
checks BOTH logical offset and allocated native capacity and keeps all36 int8
gate projections. No new Q/K/K12/up/down/head quantized role or weight copy.

| Selection | Graph/projection policy |
|---|---|
| public, any flags | original public path |
| candidate tapped, any long-step flag | original4096 tapped scope; existing INT8 flag semantics |
| candidate untapped, INT8=0 | original4096 BF16 graph and native long fallback |
| candidate untapped, INT8=1, LONG_STEP=0 | originalc354 bounds and gate36 selection |
| candidate untapped, INT8=1, LONG_STEP=1 | graph through8448; old offset+capacity calls gate36, newly covered calls BF16 |

Flags are `ENGINETAILOR_MINICPM_INT8` and
`ENGINETAILOR_MINICPM_LONG_STEP`; both0 values select the documented rollbacks.
Existing PIPELINE=0 retains its synchronous schedule independently. Native
growth, unsupported geometry/dtype/cache/embeddings and allocation retain the
original fallback. All combinations preserve original public/tapped behavior.

Engine/LocalSeams own immutable weights, tables and compiled closures; Session
owns42 BF16 native KV pairs[1,2,capacity,128] and one unused pipeline row. Token,
position and all KV arrays are explicit graph inputs. Successful pure construction
precedes publication of all42 layer states. Engine.py's logical offsets,
changed-continuation/pending-capacity rollback, donation eligibility and release
schedule are unchanged. No old KV handle, activation or answer is memoized.
Close clears owned closures/tables and restores private bindings.

Clean prebench and fresh post-benchmark collections have the following identical
selection counts.127 public decode calls submit128 forward calls because of the
existing unused final lookahead row; these are model-call counts, not GPU launches.

| cell | compiled calls | old int8 / long BF16 | native growth fallback | new CPU traces |
|---|---:|---:|---:|---:|
|documents1024|127|127 /0|1|1|
|documents2048|127|127 /0|1|1|
|documents4096|127|0 /127|1|1|
|documents8192|127|0 /127|1|1|
|agent4096|127|0 /127|1|0|
|agent8192|127|0 /127|1|0|

Total762compiled/768forward calls,508new long BF16 calls,254old int8 calls;
4CPU trace callbacks at capacities1280/2304/4352/8448. Agent requests reuse traces.
Offset-bound fallbacks disappear; native growth still prevents literally every
step from compiling. CPU trace reuse does not prove physical replay cost.
Fresh preparation186.587ms and first short-step construction6.058ms are retained
in `diag/final-candidate.json`; long GPU compile cost is not isolated and stays
inside consumer collection. No setup-speed claim is made from unpaired values.

All4096 old BF16 cos/sin rows match the exact parent table builder.16head/boundary
checks,4095→4096 native growth/pending publication, changed continuation,
trim4097→4095 with retained capacity4352 (BF16, no int8), repeat trim/resume,
8447graph/8448native growth, embeddings fallback and ordinary release pass.
Tapped three-row logits/hidden taps and trim replay pass bit-exactly.
Both INT8=0 and LONG_STEP=0 match **all768 full vocabulary rows bitwise** against
the exact parent Git blob. See `diag/state*.json`, `diag/table-prefix.json` and
`diag/rollback-{bf16,graph-off}.json`. Expanded new-path logit identity was never
assumed; these off-path controls deliberately use the old qualified bounds.

## One complete registered draw

Exact command (absolute pinned Python substituted for `python` at execution), repeats1:

```sh
python -m enginetailor.models.minicpm.bench_longctx run --out runs/minicpm-decode-numeric-scope-preserving-capacity/bench --primary tpot --baseline-ref c354c14a779ee2a0f767674799a45d7fd284a5bd
```

Raw `bench/bench-longctx.json` and `bench.log` bind cleancandidate6264780b and
parentc354. All10/10 admission and3/3 MLX comparison blocks are valid, zero
contaminated, tokens_ok=true and all12 native-Session checks true. No optional
stopping, new calibration, --twin, redraw or shortened cell/floor set.
Elapsed5363.715s (89.395min), within100min including the negligible lock wait.

Historical r2 A/A is **TTFT-only** (HL−0.0768%, SD0.3196%, two-sided sign-p0.7539,
10blocks); it establishes no TPOT noise floor/power. N10's minimum exact p=1/1024
is not a sensitivity guarantee. Admission uses the bench's unchanged Wilcoxon/HL
rule and both guards, with no positive effect-size floor.

Below, parent/candidate medians use the10-block admission cohort, MLX uses its
separate3-block floor cohort, and floor ratios are the harness's paired estimates.
CVs come from the corresponding rank-stat cells. Do not form mixed-cohort ratios.

### TTFT medians

| cell | parent ms | candidate ms | MLX ms | parent/candidate CV % | candidate/MLX paired ratio |
|---|---:|---:|---:|---:|---:|
|documents-1024|1269.207834|1265.540729|1285.512229|0.268/0.256|0.988537|
|documents-2048|2668.510604|2655.869250|2614.126312|0.280/0.331|1.018282|
|documents-4096|5930.661500|5932.896437|5846.985583|0.279/0.277|1.017118|
|documents-8192|14098.686291|14079.242958|13470.600749|0.225/0.206|1.044307|
|agent-4096|5986.734416|5977.013583|5817.315229|0.271/0.196|1.030026|
|agent-8192|14127.110291|14116.791813|13511.834104|0.151/0.136|1.044425|

### TPOT medians

| cell | parent ms | candidate ms | MLX ms | parent/candidate CV % | candidate/MLX paired ratio |
|---|---:|---:|---:|---:|---:|
|documents-1024|45.477788|45.534884|48.914976|0.568/0.386|0.930882|
|documents-2048|46.773409|46.717706|49.637141|0.477/0.313|0.947060|
|documents-4096|53.221491|53.665063|51.128138|0.240/0.226|1.049064|
|documents-8192|56.185352|57.352964|53.651459|0.274/0.199|1.077074|
|agent-4096|52.945196|53.190015|51.013907|0.412/0.238|1.043102|
|agent-8192|56.154498|57.336152|53.649071|0.303/0.422|1.070169|


**TPOT:** HL−0.899284%, p_faster1.0, p_slower0.0009765625,
no_cell_regression=false, admitted=false.8K document/agent paired median losses
are1.855250%/2.077134%, each p_slower0.0009765625, exceeding the unchanged1%
margin and corrected alpha0.05/6.4K losses remain below that margin. The aggregate
median-sum loss0.977948% is descriptive and differs from the paired HL estimator.

**TTFT:** HL+0.197142%, p_faster0.0185546875, p_slower0.986328125,
no_cell_regression=true, admitted=true for that auxiliary statistic. Its median
sum44080.910937→44027.354771ms does not admit this TPOT task or justify a partial
merge. The failed TPOT primary and its8K guard remain decisive.

## Final numerical and complete-answer evidence

Smoke before/after source and script edits passes; relevant trusted CPU tests:
**45passed**. Exact final commit's registered `gate_ane --variant=candidate`
prints **GATE PASS**, and the same command with `--negative-control` prints
**CONTROL PASS** (`final-gate.log`, `final-control.log`). Clean parent and final
confident agreement remain1.0 on103/89 positions. RMS remains
0.021166676717740182/0.019844648415486745 against budgets
0.021558138164575476/0.021161104612505248; worst remains
0.056196421816700516/0.04173214645315714. Public anchors pass and gross plus
realistic degradations are rejected. This FP32 gate covers only documents1K/2K.

Fresh `long-diagnostic.json` streams the same frozen public trajectory through
unchanged public MLX BF16 and the final candidate, one vocabulary row at a time.
It creates no long FP32 oracle, all-position vocabulary-logit tensor or new bar.
Large reference rows stay in authorized TMPDIR, outside runs, with path/hash
manifests. One model is resident at a time.

| long cell | relative-RMSE RMS | worst position | top1 matched /128 |
|---|---:|---:|---:|
|documents-4096|0.007170623|0.027689320|128|
|documents-8192|0.000000000|0.000000000|128|
|agent-4096|0.010334786|0.025834320|128|
|agent-8192|0.000000000|0.000000000|128|

The4K graph can change logit rounding despite unchanged projection precision;
all512 long top1 choices match. These are BF16-reference diagnostics, not FP32
scores or an admission substitute.

Read every complete fresh six-cell original/parent/candidate triple, including
all128 outputs and post-EOS continuation. All768 candidate tokens equal the
accepted parent. Four cases are identical to frozen originals; documents1K/2K
are equivalent with inherited int8 wording and the same fixed-length cutoffs.
1K drops a repeated“独立”;2K retains no-auto-enable/no-source-modification and
uses the formal comparison-plan wording. Both agent answers keep the exact
amounts and expressions. Original invalid JSON arithmetic, mixed units and
forced-EOS noise are inherited, not factual gold. Full pairs and each reason:
`longctx-pairs.json/md`, `longctx-review.json`, fresh `diag/final-candidate.json`.
Reviewer: Codex worker /root (agent). The frozen original SHA remains
73e1153079942be7a6d3d9eec62bd6f2301c7c96bc1787bff50c72d27e36b374;
it was never regenerated or progressively replaced.

Fresh trusted absolute semantic_compare.py collected the16-agent suite from
final6264780b, originalpublic661ca2b5 and the pinned campaign original-output.
Both canonical locks remained held; inherited descriptor aliases prevent
collector lock reopening. No receipt was copied from another candidate.
All16 complete pairs/prompts were read: **13identical,3equivalent**, all EOS,
no new garbling or damaging truncation. Full evidence is under `semantic/`.

Changed-answer judgments (full assessments/excerpts in `semantic/review.json`):

- code-zh-fix:“This returns a new sorted list”→“This function returns a new sorted
  list”; identical return sorted(items) code and complete immutability explanation.
- retrieve-zh-exception:“无法进行文档分区的重建”→“无法进行任何重建操作，直到该异常解除”;
  Mira, restored snapshot and checksum stay. The source itself forbids rebuilding
  while the exception is open, so the full alternate sentence preserves it.
- history-en-plan:“Finalize and commit”→“Update docs if needed”; both earlier
  steps, offline validation and /workspace/atlas/docs/cache.md remain. The
  unsolicited commit is removed; the existing missing explicit proposal is not
  worsened. These are future plan sentences, with no actual file operation.

Unchanged wrong dry_run=false, None-equivalence claim, missing Chinese owners
and ignored Chinese directory correction are recorded as inherited defects.
The CPU trusted validator prints **SEMANTIC REVIEW ACCEPTED** in
`semantic-validation.log`. It validates provenance and structured review;
semantic judgment remains this agent's responsibility, not an independent oracle.

## Resources, conclusion and handoff

Logical table storage2,097,152→4,325,376bytes (+2.125MiB) is separate from actual
residency; construction can transiently overlap old/new tables. Fresh six-cell
peak physical footprint7,577,588,896bytes, observed MLX active+cached7,146,291,212;
long diagnostic peak observed footprint7,411,290,768. These are observed process
figures, not an isolated causal delta. The benchmark's timed-arm whole-run
physical peak is not retained; ready-process memory is retained separately.
No12GiB/4GiB-swap-growth/8GiB-disk guard fires.

All benchmark block thermals are0, swap stays1136.38MiB, swap-outs stay11400370,
max one-minute load2.460938, minimum free disk48,866,926,592bytes,
contended=false. Largest retained run file is below1MB; bulky streamed references
remain in authorized TMPDIR. Every model process exits after its bounded job.

The scope-separation mechanism is supported for API/state/selection/quality,
but its predicted useful TPOT gain fails for this exact source/workload.
Added masks, packed arithmetic and compilation/native-capacity effects remain
unisolated; neither a GPU ceiling nor universal graph impossibility is proved.
Long graph/native-growth and physical attribution coverage remain incomplete.

Reopen only through a separately authorized, distinct source-bound design with
recoverable uninstrumented-consumer evidence addressing the8K loss, preserving
the old offset-and-capacity precision policy and every registered check. A
positive point estimate, TTFT improvement or another draw of these bytes cannot
reopen this rejected trial. The run-local CONDITIONAL recipe draft
`recipes/graph-coverage-and-native-capacity-precision-policy.md` preserves the
transferable control mechanism with this negative performance evidence;
root recipes/INDEX/EXPERIENCE remain manager-owned and unchanged.

Original deadline21:28:53Z is unchanged. One runtime version nominated19:15:04Z,
within30min; one complete draw89.395min; final collection20:44:38→20:50:20Z and
review/report/handoff remain inside the20min final reserve, with ample time for
at least one supervisor poll. Exact times are retained in `stage-budget.json`
and `final-stages.json`. No clock extension, new experiment or retry.

Only worker-owned candidate.py is committed. RESULT.md and every runs artifact
remain ignored/untracked, present for supervisor verification/archive, never
force-added, committed, moved or deleted. The source-only rejected diff is on
this task branch; accepted source staysc354. The required round-progress record
cites this result and verified parent; worker_handoff's actual output is retained
in `handoff.log`. Independent verification/archive and safe cleanup belong to
the manager/supervisor, with no source integration recommendation.

TASK-DONE minicpm-decode-numeric-scope-preserving-capacity
