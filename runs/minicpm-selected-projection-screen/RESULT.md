---
slug: minicpm-selected-projection-screen
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: equal_category_geomean_request_latency_ms
metric_before: 1573.6952517717464
metric_after: 1573.6952517717464
metric_direction: lower
metric_level: L2
cell: minicpm5-m4-agent-v1
gate_module: enginetailor.models.minicpm.gate
precision: bf16
fp8_baseline_attr:
recipe_outcomes: projection-weight-fusion=DID_NOT_HOLD;vendor-gemm-reshape-problem-not-substitute-kernel=DID_NOT_HOLD;native-fragment-reachability-gates-fuse=HELD
direction_id: minicpm-selected-projection-screen
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: The complete-body prototype preserves teacher/state parity, but measured arm cost cannot fit the20-arm screen plus mandatory unchanged-source qualification in30min; the incomplete set cannot nominate source.
direction_evidence: RESULT.md,runs/minicpm-selected-projection-screen/screen-summary.json,runs/minicpm-selected-projection-screen/prototype-binding.json,runs/minicpm-selected-projection-screen/prototype-teacher.json,runs/minicpm-selected-projection-screen/screen-budget-stop.json
direction_reopen_trigger: A separately bounded prospectively fixed complete20-arm screen with enough time for measured53-to57-second arms, unchanged quality/report reserve and honest retained-weight/closure memory accounting.
summary: Incomplete non-admitting headroom screen; preserve all partial data and unchanged1603e11f, no source adoption or gain claim.
---

This is the task-authorized bounded STOP, not an accepted optimization or final
qualification. HEAD remains `1603e11fcf97136636ef53419e07f9d60e56dfac`; no source,
oracle, gate, helper, recipe, suite, corpus, package or campaign edits/commits.
All evidence and this report remain uncommitted. Measurement contracts expressly
require unchanged HEAD, so no worker-owned source commit is applicable.

The machine contract has no legacy warnings. The prose-only semantic collector
path typo was resolved by the manager's committed PATH-CLARIFICATION: trusted
MAIN `orchestrate/semantic_compare.py`, which owns the Metal lock. No immutable
contract, scope, threshold, clock or budget was amended. Start23:32:16Z, hard
worker end00:02:16Z; original campaign clocks remain unchanged.

MEMORY: consulted recipes/INDEX.md, EXPERIENCE.md and all three declared recipes,
plus trusted MAIN OBJECTIVE/PLAN and NATIVE-CONSUMER-REVIEW/RAW-AUDIT. The earlier
Qwen3/M4 projection losses are warnings, not MiniCPM impossibility evidence.
The conditional projection recipe made teacher/state checks mandatory because
widening N can change BF16 reduction. The vendor reshape recipe selected the
existing MLX matmul rather than a custom shader; its CUDA instruction/roofline
numbers do not transfer to Metal. Reachability required the complete selected
model caller, not eager M1 module interception or a set flag.

EVIDENCE: read skills/enginetailor-profiling/SKILL.md before preparation. This is
M4/MLX, not Qwen/CUDA; no CUDA vendor probe, nsys/ncu or new dependency. Prior
actual native gate/up–SwiGLU–down/residual scopes measured8.66..8.68ms atM342 and
42.81..44.16ms atM2029. These barriered scopes are non-additive, and eager M1
costs are not selected compiled device attribution. The attacked consumer is
42 sibling gate/up pairs in the selected full decode step. Its removable
GPU-busy share was UNKNOWN before this screen and remains unresolved; neither
datasheet roofline nor logical matmul counts supply a physical recovery claim.
Evidence-source paths/hashes and installed immutable environment are in
`runs/minicpm-selected-projection-screen/evidence-sources.json`.

HYPOTHESIS: one BF16 N12288 vendor gate/up GEMM followed by gate-first/up-second
split inside each of42 complete compiled decoder layers lowers the protected
whole-request score while preserving >=98% teacher agreement overall and per
language. Only this lever was tried. No QKV packing, precision change, custom
shader, prefill/head/sampling/batching/prefix change or second prototype.

TRY / SOURCE AND SCHEDULE PROOF: `screen.py` constructs the current complete
step body by AST extraction. It changes exactly the gate/up matmul/SwiGLU site;
reversing that site yields identical normalized AST. Separate original/prototype
body texts, helper hashes and the exact diff are preserved. Each evaluated
BF16 packed weight is `[12288,2048]`, gate rows0:6144 and up rows6144:12288,
with both halves checked against original weights for all42 layers. The actual
prototype closure's wg inputs are those packed arrays, not stale original
closures. Every other immutable weight/configuration/epsilon/scale is shared.
Complete embedding, all ordered norms, separate QKV, RoPE, native KV updates,
SDPA, output/residual, down projection and full vocabulary head remain intact;
the function returns logits and all84 native state arrays.

Only the instance's `local_seams.step` changes. The selected model-call wrapper
and protected Session prefill/decode/top1/eval/readback/synchronize remain
untouched. Tokens/index are moving int32 array inputs; full-capacity KV and
moving position table rows are explicit. No captured Python offset, trimmed
state/head roots or global/class/site-package mutation was introduced. The
accepted step is restored in `finally` after every arm and on interruption.

Separate complete teacher passes cover all16 original trajectories and433
predictions for each implementation. A and B both432/433 (99.7691%); Chinese
170/171 (99.4152%), English262/262. Both retain only the original-source mismatch
at retrieve-zh-exception step22. Every predicted top1 is identical between A/B;
all1344 final full-capacity K/V comparisons (84 per request) have zero maximum
absolute difference and relative L2. All433 per-step all42 publication records
match offsets/shapes/dtypes. Each pass reaches415 selected full steps,16 native
prefills and2 native growth fallbacks (2048->2304); compiler traces4 native
capacity buckets256/512/2048/2304. CPU invariant checks recompute eligible hits,
growth and every publication; see teacher-audit.json. This qualifies a diagnostic
filter only, never a registered committed-prototype gate or semantic verdict.

PREPARATION / MEMORY: input/model preparation4692.539ms, local seams8.623ms;
packing630.187ms adds2113929216B; compile-wrapper creation0.027833ms. First-use
complete validation collection A32686.401ms/B49404.484ms includes execution and
state proofs, not an isolated compiler/GPU-time measurement. Four traces per
implementation occur before timed arms. Whole-suite warmup once each,
A39656.687ms/B54682.263ms, uses all433 steps with fresh sessions. Preparation,
first use and warmup are outside the measured arms.

Original weights and old compiled closures are retained, as permitted only for
this single-Engine diagnostic. OS sampling observed physical footprint/peak
11.7G during collection; release reported active7171821680B and allocator
cache4904815428B before close. After explicit close/GC/synchronize/clear_cache,
active6112759868B still remained and cache0B; full release required process exit,
which was verified before any registered model command. No asynchronous rollback
or production portfolio memory feasibility is claimed. The interrupted driver
did not persist its final MLX timing peak, another explicit diagnostic limit.
High footprint and slower arm costs are observed together; no causal attribution
to memory pressure, swapping, compiler or thermal behavior is established.

FIXED SCREEN LIMIT: intended ABBA,BAAB,ABBA,BAAB,ABBA, exactly20 arms. Only the
first complete ABBA quartet fits while preserving the mandatory quality/report
reserve. Its four scores are2538.213379,2580.211823,2531.491494,2362.155564ms;
raw64 request rows retain TTFT/decode/tokens/order/timestamps/counters. Each full
arm consumes433 frozen teacher steps,415 selected hits and no new compiler
trace, with unchanged protected measure_case. Timing algebra is checked.
Arm walls53.135,57.474,51.550,50.385 seconds; projected
remaining16 arms plus an eight-minute qualification/report reserve exceed the
00:02:16Z deadline. This budget test is independent of the direction of results.
After the first quartet, the trusted lock wrapper was signaled SIGINT; the next
arm was interrupted at protected mx.eval without a completed arm record.
Exit130/restoration/release and raw traceback are preserved. No redraw, trimming,
scope change, pooling or second screen.

The lone descriptive quartet ratio1.043752682 cannot be a five-quartet ratio or
df4 one-sided95% interval. Those values and timing_nomination_pass are null in
screen-summary.json. No gain, stability, positive recovery or whole-direction
impossibility can be inferred from this incomplete fixed set. Four nominal
scores cannot be pooled with the separate unchanged-source absolute benchmark.

UNCHANGED QUALITY AND ABSOLUTE TIMING: trusted MAIN guard PASS; CPU smoke PASS
before and after preparation. After process exit/restoration and clean source
confirmation, the exact registered commands were each run once under the trusted
MAIN lock wrapper:

```
python -m enginetailor.models.minicpm.gate --candidate-variant=candidate
python -m enginetailor.models.minicpm.gate --candidate-variant=candidate --negative-control
python -m enginetailor.models.minicpm.bench --candidate-variant=candidate --repeats=5
```

All exit0. GATE PASS432/433, Chinese170/171 and English262/262; CONTROL PASS
convicts0/433. The separate absolute primary is1573.6952517717464ms BEFORE =
AFTER, not a speedup comparison. Exactly80 raw samples/five alternating16-case
passes, original433-step lengths, request/TTFT/decode algebra, case medians and
four equal-category score were checked; all9 runtime bytes equal dispatch Git
blobs. Peak6318714980B. Full gate/control/bench logs and parsed JSON remain under
the evidence directory. No admission timing helper was invoked.

Trusted MAIN canonical semantic collection exits0, reusing unchanged frozen
original outputs at92b318dcfb524b3bd05d8cbe58c8834c4dd57363/public versus exact
1603e11f/candidate. Original corpus SHA c8b0de5e0b4e99d3cb28b11a12b2a8544f5ccd510c142148e277fe4057490673;
pairs SHA956bff6a58957ff7baf00ac48ca6227438afbbf3a553ab6e608833c51b6c762a.
Reviewer: Codex worker /root, minicpm-selected-projection-screen. I read every
complete answer, rubric, token/finish record; all16 finishEOS and candidate435
tokens. Fourteen pairs are identical, two equivalent. review.json has a
content-specific assessment for every case, full excerpts, introduced-change
reasoning and reviewer identity. Trusted --check-review exits0 and prints
SEMANTIC REVIEW ACCEPTED while the exact worktree exists. This is unchanged-source
review only; no prototype free-running semantic collection is claimed.

The changed code-zh-fix pair has identical `return sorted(items)` code:
original “This returns a new sorted list without modifying the original.” versus
candidate “This function returns a new sorted list without modifying the original.”
Adding the noun function preserves input immutability and the complete fix.
history-zh-plan changes “3. 输出路径：docs/cache.md。” to
“3. 输出完整路径：docs/cache.md。”; the identical first two steps and unchanged
destination preserve the proposal. The existing omission of an absolute root
is unchanged. Both are equivalent, without newly omitted content or truncation.

I also reviewed the14 identical pairs against their rubrics: native search/read
XML preserve tool names/query/directories; JSON preserves organize/path/boolean
and create_reminder/Asia/Shanghai/integer9; append_item preserves fresh default
list and supplied-list behavior; three clamp assertions preserve all interval
cases; extraction preserves R19A/Mira/30days/checksum and the Chinese rebuild
prohibition; the incident's complete three bullets and unfinished-task array
are unchanged. Both history corrections and English full plan/path are unchanged.
Original dry_run=false, the incorrect None-equivalence claim, absent task owners,
older Chinese docs directory, missing roots and plan/commit wording are original
model limitations, not newly introduced errors. No uncertainty, new contradiction,
refusal, unreadable output or damaging truncation was found. Generated XML/Python
was read as data and never executed.

The pinned trusted complete-answer helper SHA
bee2534b5b90bc4ab0b869c5df71e01563f40bdb5f596b6b4d66ee107e65c580 ran once under
the lock, exact source/snapshot and original04:54:24Z campaign deadline, exit0.
It performs a whole16-case native free-running warmup then one absolute EOS/o256
pass. Equal-category complete-answer wall1623.024706ms, TTFT315.023273ms and
decode55.137497ms/token are separate absolute diagnostics, never a gain claim.
Input preparation4389.036ms/model989.448ms/warmup32889.559ms are separate;
peak6318714980B. All16 full decoded outputs/token IDs/prompts/finish reasons were
read and checked against canonical candidate collection: exact matches,435 tokens,
allEOS, with the same14 identical/two equivalent comparisons to frozen originals.
See complete-answer-wall.json and complete-answer-checks.json.

Inline CPU record-check commands were rejected before execution by a KerSor
hook rule for direct hook execution, although these were record checks. The
ordinary untracked CPU-only check_records.py subsequently ran successfully;
no hook script, package, runtime, judge or permission policy was changed.

JUDGE: STOP/default_on=false/strategic_merge=false/direction_outcome=TESTED_STOP.
Projection-weight-fusion and vendor-gemm-reshape DID_NOT_HOLD mean their claimed
performance transfer was not established within this bound, not proven impossible.
Shared-input/small-M/row geometry and numerical preconditions held; removable
physical cost and complete statistical recovery did not become established.
Native-fragment-reachability HELD as a method: actual selected415 hits and full
state publication prove reachability despite bypassed eager module seams.
The recipe's historical native-op absence is not imported as a MiniCPM veto.
No new recipe is authored (forbidden by scope; no completed transferable gain).

No source composition is nominated. Reopen only with a separately identified,
prospectively bounded complete screen that budgets the observed arm costs and
quality/report reserve. The retained-copy/closure footprint needs explicit
accounting; production source would need one-copy lifetime design without
breaking native fallback. Recoverable share/noise are UNKNOWN, not zero. Any
later source trial still requires fresh committed-candidate teacher/16-answer
review and BOTH full ten-quartet40-arm independent v2 admission sets. This
STOP neither closes projection coverage nor declares scientific saturation.

Final completion audit: unchanged branch/HEAD and all9 exact runtime Git blobs;
trusted guard PASS and final CPU SMOKE PASS; registered gate/control PASS;
exactly one separate repeats5 absolute benchmark; all16 fresh frozen-original
semantic reviews validated; one separate complete-answer collection with every
full output reviewed; prototype AST/caller/weight/state proof and all retained
raw screen records preserved. The20-arm screen and final prototype MLX timing
peak remain explicitly incomplete under TASK's budget-stop exception, with no
nomination or qualification claim. No worker source commit is permitted or
needed. RESULT.md is ignored and runs/** is untracked; both remain in place for
the supervisor's independent verification/archive. All model processes have
terminated before handoff, using the sole prescribed Metal lock and lease0.

TASK-DONE minicpm-selected-projection-screen
