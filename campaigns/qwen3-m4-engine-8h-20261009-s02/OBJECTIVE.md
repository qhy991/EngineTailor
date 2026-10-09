# Qwen3 / M4 engine-design stage 02 — owner-authorized eight hours

## Authority and fixed clock

The owner explicitly requested: “请继续启动一个engine 优化任务吧，执行8h”.
Prior scope remains local Metal only, at most three workers, Codex Astra/xhigh.
This new stage starts 2026-10-09T15:16:22Z, stops source search at21:16:22Z,
and has a hard end23:16:22Z (China23:16:22 October9 to07:16:22 October10).
Preparation, queueing, verification and delivery count within those eight hours.
Reserve the final two hours for exact-tip qualification, archival and delivery.
No automatic renewal. Earlier stages, clocks, counters and failed draws remain
immutable. This dated authority supersedes older documents' instruction to wait
for added budget only for this new stage; it does not reopen stage01.

Use a new existing-target lifecycle campaign named
`qwen3-m4-engine-8h-20261009-s02`, stable target `qwen3-06b-m4-bf16-realqa-v1`.
Trusted-main seed is d77067686dc74e8a7481c1455f15aabdab9e5021. It includes the
accepted async-prefix implementation promoted at6639f523 and the reviewed
planning/feedback infrastructure. Check exact runtime identity in the CPU
adoption receipt; this source provenance is not fresh hardware qualification.
Keep the old campaign `qwen3-m4-extreme-20261009-s01` stopped_incomplete.

Maximum16 total dispatch attempts, including diagnostics/recovery/qualification;
this is a ceiling, not a target. Reserve at least one slot for final source
qualification. Stop speculative dispatch early enough to fit worker and complete
independent verification before21:16:22Z. Worker hard ceiling90minutes, normally
45–60minutes including waits, with the last10minutes reserved for handoff.
Source trials require an additional full independent draw/review/archive budget.
Three STOPs require an evidence-backed replan; a renamed stage does not erase
previous failures. Record all prior exclusions before any source nomination.

## Fixed engine and original answers

Qwen/Qwen3-0.6B revision c1899de289a04d12100db370d81485cdf75e47ca,
Apple M4 with16GiB unified memory, BF16, MLX0.31.2/MLX-LM0.31.3,
macOS27.0.1/build26A434. Workload: realqa-v1-b1-ctx2048-o160; batch/concurrency1;
the unchanged16 bilingual questions in four equal-weight categories; exact
no-thinking greedy template; natural checkpoint EOS; fresh KV per request.

Continue the same experiment's frozen original corpus at
`campaigns/qwen3-m4-realqa-12h-20261007/original-output`, original digest
2965375d2082ef7727b677ab1cfe7a35e45c2d9ed6a3b2f4d0038ede9a179144,
suite502afb1145299cc6d5f263b5615338ff32da633bdb1ae8aefc8a48b11bc6654a.
Rehash originals, input/template/settings, checkpoint and package provenance.
Keep original df22 answers; do not substitute accepted84ab or targetf09 answers.
The chain through final independent source qualification and publicf09
qualification proves preserved answers, not a new factual-gold corpus.
Every new candidate needs its own collected and fully reviewed answer pairs.

## First experiment and engine-design policy

Use the new `enginetailor-engine-design` and `enginetailor-hillclimb` skills,
plus backend-appropriate Metal KernelWiki and repository recipes. Before each
dispatch record an immutable `record-experiment-plan`; after each terminal event
read `experiment-feedback` and write `record-experiment-review`. Include source,
measurement/state protocol, hypothesis, gain interval (null for diagnosis),
costs, alternatives and falsifier. Keep worker claims, controller outcomes and
manager interpretation separate. Missing independent numeric fields stay null.

First task is one read-only calibration and bounded consumer attribution at
the new accepted seed. The old green A/A used df22, before the accepted async
schedule. Later qualification at84ab was mode=qualify, not calibration, and
absolute latency drift remains unexplained. The changed accepted runtime is
the prospective new calibration condition; no same-source failed study is
redrawn. Use registered mode=calibrate unchanged, one worker full40 and one
independent full40. On failure preserve all outputs; switch to a distinct
diagnostic only when it resolves a cause. Never lower thresholds or repeat until
noise passes. Zero source changes in this task. Refresh complete-consumer
profile within a ten-minute bounded diagnostic, identifying instrumentation bias.

Record current source-bound local-subgraph, decoder-block and full-step graph
coverage separately. Source changes must name removable work and a falsifier.
For ownership, lifetime, schedule or graph changes compare at least two
structurally distinct designs. Prefer elimination of measured work before
another custom kernel. No universal backend framework or unrelated refactor.
Preserve cast/reduction order and full KV/history/offset semantics.

Carry stage01's unresolved full-step, compiled-state geometry, host feedback,
state storage, local seams, pointwise and attention directions with exact reopen
conditions. Single-pass prefill, fully lazy prefill, KV128/64, fresh-prefix block
compile, exact-key preparation cache, and TM8/BM4 head rejects are exclusions
unless the manager records a genuinely changed mechanism or precondition.
API walls, logical call counts and theoretical bandwidth are not device
headroom. Missing GPU busy/copy/traffic attribution remains explicitly unknown.

## Acceptance and comparison

Primary: equal-category geometric mean complete-answer HTTP client latency.
Keep ten counterbalanced ABBA/BAAB quartets=40 full arms,16 warm and16 measured
HTTP questions plus16 native outputs per arm. For source gain require ratio<1,
one-sided95% Student-t upper<1 (df9), every case median ratio<=1.03, and
available aggregate TTFT/TPOT ratios<=1.03, in both worker and independent
draws on the identical source pair. Any stable positive gain can ENABLE;5%
is only a major-WIN label. No trimming, pooling, optional stopping or redraw.

Retain >=98% teacher-forced agreement overall and per language on the reference
trajectory, corrupt-output negative control, complete semantic review, all
1920 output joins per draw, actual16GiB allocator limit, telemetry and cleanup.
Frozen oracle, gate, harness, producer and thresholds are protected. Faster
but incorrect, uncertain or unreviewed output cannot be accepted.

Prior same-host peer data nominate Qwen:217.11 versus198.34ms completion in
stage01's descriptive study. Software versions and answer differences prevent a
superiority claim. Reuse same-day peer evidence for initial target selection
after provenance review; do not spend the first source window repeating a known
comparator. Reserve a bounded same-contract comparison after an accepted gain
if claiming a lead, using existing installed environments only. No package
upgrade, new checkpoint, precision or workload change. Native timings are not
HTTP timings. Retain resource and semantic confounds.

## Persistent operation and final delivery

Root bootstraps; after `START.sh` the tracked-Goal Codex manager is sole dispatcher.
Use `campaign start`, not a standalone supervisor. Maintain real active Goal,
task/measurement PIDs, compact events and new evidence; tmux alone is insufficient.
Manager and workers use gpt-6-astra/xhigh/fast0. Three logical agent lease IDs
0,1,2 correspond to one physical M4. All model loads, services, correctness,
benchmarks, profiles and heavy compilation share
`/Users/haiyan-mini/.cache/enginetailor/metal-measure.lock`; light CPU preparation
can overlap. Never remove another task's lease or interrupt a healthy long draw.
During timed draws also stop sibling CPU test suites, large searches, package or
checkpoint hashing and builds; stage01 retained evidence of CPU interference.
Light reading/editing may continue only without contaminating the timed job.

Use the pinned `/Users/haiyan-mini/Agent4Kernel/enginetailor-mac-venv` and SDK15.4,
PYTHONNOUSERSITE=1 and task-local import paths. No shared-environment installation,
unrelated process termination or overlapping Metal campaign. Retain authentication
and infrastructure failures; recover only missing components after process audit.

Every terminal task must be independently verified/archived; curate transferable
lessons into recipes/transfer/INDEX without manufacturing recipes for routine
outcomes. Update PLAN, coverage, performance gap and actual costs. Finalize source
search at or before21:16:22Z, then exact-tip read-only qualification, supported
promotion and strict local target publication/public qualification. Runtime
source enters main only through that qualified lifecycle. No remote push implied.
If no new source qualifies, retain the already qualified delivery and report
incomplete search honestly. At23:16:22Z end model work, clean up, archive and
report unresolved directions; no new campaign or validation beyond the deadline.

Read stage01 report and coverage, EXPERIENCE.md, BACKLOG.md, CAMPAIGNS.md,
recipes/INDEX.md and docs/METAL-OPTIMIZATION-PROGRAM.md with this new clock.
Preserve all unrelated tracked and untracked work; stage owned artifacts only.
