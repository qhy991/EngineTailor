---
slug: minicpm-dspark-norm-padding-layout
verdict: STOP
gate: n/a
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: equal_category_geomean_request_latency_ms
metric_direction: lower
metric_level: L2
cell: minicpm5-m4-agent-v1
gate_module: enginetailor.models.minicpm.gate_dspark_gain
precision: bf16
recipe_outcomes: minicpm-packed-residual-ownership=HELD;mlx-padded-batch-retains-m1-projection-reduction=HELD;compile-fusion-of-parity-mandated-seams=NOT_APPLICABLE
direction_id: minicpm-dspark-projection-fusion-lowering
direction_outcome: PARKED
direction_reason_code: IMPLEMENTATION_BLOCKED
direction_reason: The required pre-edit real-weight full-consumer feasibility intervention has no repeatable norm-to-owned-pad recovery; keep the accepted runtime and do not nominate source.
direction_evidence: RESULT.md;runs/minicpm-dspark-norm-padding-layout/evidence/preedit-consumer.json;runs/minicpm-dspark-norm-padding-layout/evidence/preedit-boundary-ablation.json;runs/minicpm-dspark-norm-padding-layout/evidence/feasibility-decision.json;runs/minicpm-dspark-norm-padding-layout/evidence/ownership-check.json
direction_reopen_trigger: A new bounded task with a different justified producer/layout mechanism and actual consumed-boundary cost evidence, or a changed installed compiler/backend showing repeatable recoverable cost under the complete consumer.
summary: Mandatory first10-minute feasibility STOP; all86 width8 outputs exact but4of12 positive diagnostic pairs and median paired gain negative0.140280percent; no target-source write or acceptance claim.
---

The worker takes TASK's explicit pre-edit STOP path. The tested normalization
padding intervention does not establish repeatable recovery in the actual
compiled42-layer consumer. No runtime candidate is nominated, integrated or
qualified. The accepted dispatch source, default OFF, oracle, frozen answers,
weights, official drafter selection, environment and full acceptance definitions
remain unchanged. This does not declare the optimization frontier saturated.

## Contract and source binding

Read .task-contract.json first, then TASK.md, philosophy/architecture, the
profiling skill, INDEX/EXPERIENCE, all three recipes in full, MAIN OBJECTIVE and
OWNER-PERFORMANCE-AMENDMENT-20261006. The compiled v2 contract has no warnings;
no benchmark/gate/target ambiguity or amendment was introduced.

- Branch: task/minicpm-dspark-norm-padding-layout.
- Immutable dispatch base: a84f8e94aa2bf44733c1806be13b4b55ca7c8dd5.
- Terminal bookkeeping commit: d1bc0e979490594c8ee7b45d2aa23366d517fbd9.
  This is an **empty commit**, required because worker_handoff rejects this
  candidate-class task at its dispatch commit even when the first-stage rule
  requires STOP before coding. Its tree equals the dispatch tree exactly.
  Zero runtime candidate versions and zero source/test/recipe changes were made.
- Fixed target: MiniCPM5-2B f97400052a43d642bbc6e9975e2397e3ae6a6b52,
  Apple M4/16GiB, BF16, agent-v1 B1 ctx4096 o256, sixteen bilingual requests,
  four equal-weight categories, native template, greedy non-thinking, fresh KV.
- Registered benchmark: python /Users/haiyan-mini/Agent4Kernel/EngineTailor/orchestrate/acceptance_runner.py .
- Registered separate control: the same command with --negative-control.
- Authority: enginetailor.models.minicpm.gate_dspark_gain; five full alternating
  source pairs, lower equal_category_geomean_request_latency_ms, every pair
  positive and every case median ratio<=1.03, plus a separate independent draw.
  The numerical, semantic, content/state and resource guards are unchanged.
- Dispatch start: 2026-10-06T22:32:06Z. Worker deadline:
  2026-10-06T23:57:05Z. Failed feasibility disposition recorded22:37Z, within
  the mandatory first10-minute window. No extension or sample redraw.

Full file and immutable environment bindings are in
`runs/minicpm-dspark-norm-padding-layout/evidence/source-environment-binding.json`.
TASK SHA256 e0fbdb4061b8499c6dc78a4efe888c1a3f46042a99489354d8a20ce8f7126772;
contract SHA256 5970483fea0cf116f85f5e8827cd5de3f4cdcd840362a0c20a0252ebab277f98;
unchanged candidate.py SHA256 d484caa5ddabd95a267d655eecdb6654435b4b12d80c7f6688feb4d4faf93ee2.

## Memory, reuse and hypothesis

The exact admitted a84/b98 profile exposes approximately45.5percent inclusive
request verification wall. That is neither norm/pad-only time nor removable
physical time. The archived consumed GEMV295/stride2049/matrix-stride0 evidence
was read, but does not identify padding cost. The independently rejected Markov
draw was not rerun or adopted. Previous norm/capture failures do not prove this
layout impossible, and no previously rejected native norm was substituted.

The installed MLX0.31.2 public compile, pad, as_strided and export_to_dot APIs
were inspected. The as_strided documentation explicitly treats its input as
row contiguous, so an arbitrary noncontiguous logical norm view cannot safely
stand in for an owned padded carrier. Existing public concatenation and the
existing TG256 single-output packed norm were reused instead. MLX-LM0.31.3,
torch2.12.1, transformers5.4.0 and the shared venv were not modified.

Falsifiable diagnostic: make the existing per-row TG256 producer store its
unchanged normalized BF16 values plus one initialized zero into its single
owned4097-element output. Residual occupies2048 elements, normalized carrier
2049. Concatenate only independently owned carriers, then let the same vendor
projection consume shape(rows,1,2048), strides(2049,2048,1). This moves pad
preparation into the producer without changing either BF16 round, epsilon,
per-row reductions, weight multiplication, residual/tap/KV logical width2048,
first norm, row1, attention, SwiGLU, RoPE, head or generation schedule.

The diagnostic exists only as uncommitted evidence in
`evidence/diagnostic-candidate.py.txt` and `evidence/diagnostic.patch`.
It is loaded into a separate Python module; candidate.py was never written.
The single-row final read4095 is below its4097-element owned allocation, and
eight concatenated carriers have final projection read16390 below16392.
No unsafe borrowed storage, copied weights, per-case shortcut, new profiler,
dylib, GPU capture or package mutation was used.

Recipe outcomes: packed-residual ownership HELD for the bounded single-output
layout and ordinary close; padded-batch geometry HELD in all86 exact consumed
arrays of this width8 diagnostic, with no new physical pipeline proof or full
support claim; compile-fusion recipe NOT_APPLICABLE as an optimization transfer
because no new compiler fusion is implemented. Its distinction between graph
presence and measured recovery informed the STOP. There is no sufficiently
established causal mechanism for a new generalizable recipe; no recipe is added.

## Pre-edit measurements and judgment

All actual Metal model commands used the pinned venv interpreter, target
snapshot, SDKROOT=/Library/Developer/CommandLineTools/SDKs/MacOSX15.4.sdk,
PYTHONSAFEPATH=1, official draft environment binding and MAIN lock_run.py with
/Users/haiyan-mini/.cache/enginetailor/metal-measure.lock. CUDA probes were not
run, and the dispatch GPU lease0 was not overridden. Commands and executable
producer files are retained alongside their logs.

The real input was frozen `tool-en-read`, prompt offset338/native KV capacity512,
with its actual first8 original answer tokens. All84 native KV arrays were
materialized into independently owned host copies and reconstructed before
measurement. The complete graph includes all42 layers, logits, full retained
five-layer taps, all84 KV outputs, norm/pad/project consumers, publication,
evaluation and synchronization. The same fixed original states drive each
exploratory repeat; these are not free-running requests or registered timings.

| Exploratory complete consumer | Unchanged base | Diagnostic producer layout |
|---|---:|---:|
| Width8 arm median, ms |62.720729009015486|62.658082984853536|
| All86 output arrays |reference|86/86 exactly equal|
| Alternating pairs |12 complete|4 positive /8 nonpositive|
| Median paired gain | |**-0.14027984056229625percent**|

All12 samples, including the negative14.809332percent pair, are preserved in
`evidence/preedit-boundary-ablation.json` and its log. No trimming, redraw or
optional stopping occurred. A difference between arm medians is not evidence
of paired stability. The repeatability result does not establish recovery;
the mandatory pre-edit feasibility rule therefore prevents source nomination.
This is a feasibility STOP, not a registered-gate rejection or an E2E gain.

The separate unchanged-source characterization retained12 complete evaluated
repeats each at widths1/8, all86 arrays exact on every repeat; inclusive medians
48.91199996927753/60.889104002853855ms, cold engine2270.894750021398ms.
See `evidence/preedit-consumer.json` and its log.
The compiled logical width8 graph has169 Pad,169 AsStrided,712 CustomKernel,
257 Concatenate and379 Matmul labels. Width1 has0 Pad/AsStrided and89 CustomKernel.
The graph already shares pad inputs across Q/K/V and gate/up at the logical
level. **These counts do not prove physical dispatch, traffic or per-pad cost.**
The DOT files are retained; no physical ceiling or broader graph closure follows.

## Ownership, validation and incomplete acceptance

CPU smoke passed first before diagnostic work and again at closeout; the final
full log is `evidence/smoke-final.log`. No target source edit required a new smoke
cycle. Git tree/source binding proves all runtime/oracle bytes unchanged.

The first two diagnostic producers retain their last loop variables k/v and
therefore report524296active bytes with zero cache at process close. Those raw
observations are preserved and are **not** called clean release evidence.
A separate ordinary A/B/B ownership check, without timing samples, drops all
session/output references and closes engines normally. Every cycle returns
8active/0cached bytes, all supported engine/model/owner/kernel weakrefs dead;
compiled-callable weakrefs are unsupported and reported. Base peak5336461188
bytes; diagnostic peaks5338558340bytes. This is MLX allocator evidence, not RSS
or whole-system footprint. See `evidence/ownership-check.json` and its log.

No source candidate passed the mandatory first-stage feasibility requirement.
Accordingly the full widths1..8/all42-layer/moving-offset/growth/near4096 and
pending-hidden nomination screens, registered numerical/control/five-pair gate,
fresh16-answer semantic collection, all960 worker occurrence reviews and the
supervisor's separate320 independent occurrences were **not run or claimed
passed**. Gate is n/a. The registered complete sets are preserved unchanged;
none was launched with fewer repeats/cases or presented as completed.
The early STOP permission in TASK governs; acceptance would require every one
of those original stages, a fresh independently verified draw and full reviews.
No old answer review or quality receipt is relabeled for this diagnostic.

No E2E metric_before/metric_after is asserted. No runtime implementation is
accepted, no default changes, and no deployment qualification is asserted.
The source-gain and separate default-ON rules remain authoritative. Broader
producer fusion, graph and state directions remain incomplete, with the reopen
trigger recorded above. The manager owns subsequent planning and dispatch.

## Handoff

RESULT.md and all runs/** stay present and untracked; the empty terminal commit
contains no artifacts or source delta. The handoff check initially required a
post-dispatch commit; its log is retained, and the empty commit resolves that
structural requirement without weakening the early STOP or touching runtime.
Final worker_handoff and supervisor observation are retained under evidence.
No refs outside the task branch, files, measurements or frozen corpora were
removed, moved or overwritten. No remote publication or worker dispatch.

TASK-DONE minicpm-dspark-norm-padding-layout
