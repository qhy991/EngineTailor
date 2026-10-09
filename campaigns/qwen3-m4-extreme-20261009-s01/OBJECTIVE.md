# Qwen3-0.6B / M4 BF16 realQA — continuous optimization stage 01

**Current owner amendment:** [OWNER-PARALLEL-20261009.md](OWNER-PARALLEL-20261009.md)
confirms12hours total at the unchanged original deadline, allows three concurrent
task workers with serialized Metal measurements, and forbids automatic budget
renewal. It supersedes the one-worker and renewal wording retained below for
provenance. The original committed clock authorization remains unchanged.

## Authority, role and clock

The owner's October9 request authorizes continued local Metal optimization,
prioritizing models behind SGLang and keeping recipes managed. The explicit
scope reply is “只优化本机 Metal”. Follow
docs/METAL-OPTIMIZATION-PROGRAM.md for ranking and evidence-based completion.
This is a NEW bounded stage; no old TASK, clock, failed calibration, STOP counter
or archived result is rewritten. Root bootstraps; after campaign start, the
tracked-Goal Codex manager is the sole dispatcher. All managers/workers retain
gpt-6-astra, xhigh, fast0 from the prior authorized launch selection.

The agent-selected stage budget is12 hours from initialization, maximum12 tasks,
one worker. CLOCK.json records exact start, source cutoff at+10h and hard end
at+12h. Reserve the final two hours for full exact-tip qualification, independent
review, archive and delivery. Bind the committed owner-window spec through the
supported CLI before dispatch. A source trial must fit its worker, complete
independent draw, full-answer review and integration before the cutoff. Normal
source worker budget90min, hard maximum120min; use actual verification cost.

The manager remains active until this stage has a legitimate terminal state.
After every terminal result, update the plan and immediately dispatch the next
legal, measured direction. Three STOPs require evidence-backed resume-replan.
At hard end preserve stopped_incomplete when coverage remains; the coordinator
can create a separately documented next stage under the owner's standing
continuous-work authority. The manager must not extend this clock itself.

## Fixed target and original answers

Target qwen3-06b-m4-bf16-realqa-v1; official Qwen/Qwen3-0.6B revision
c1899de289a04d12100db370d81485cdf75e47ca; Apple M4,16GiB; BF16;
MLX0.31.2/MLX-LM0.31.3; current macOS27.0.1 build26A434. Batch/concurrency1,
ctx2048/output160, natural checkpoint EOS, exact no-thinking greedy template,
fresh KV for each of the16 bilingual questions in four equal-weight categories.
Source seed is trusted-main df22b0b8cf10bd820643a0b5325a33b53b99b32b, selected
enginetailor/models/mlx/m4/engine.py fusion path. It contains the accepted source;
this seed's historical qualification does not qualify a new environment or tip.

Reuse the immutable original corpus in
campaigns/qwen3-m4-realqa-12h-20261007/original-output. Before dispatch rehash the
source, suite, original artifacts, actual checkpoint, tokenizer/protocol and
package bindings using the prior CPU adoption method; write new evidence.
Do not regenerate or replace original answers. Original SHA256
2965375d2082ef7727b677ab1cfe7a35e45c2d9ed6a3b2f4d0038ede9a179144;
suite502afb1145299cc6d5f263b5615338ff32da633bdb1ae8aefc8a48b11bc6654a.
Old factual errors are not optimization regressions; all changed answers need
complete meaning review. Source-changing candidates need their own exact-commit
semantic evidence, never inherited reviews.

## First task and lawful replan

Read preparation/ENVIRONMENT-EPOCH.md and JSON. The old worker A/A passed, but
its independent full40 on macOS27.0 failed: ratio0.995171218 with interval
[0.991475344,0.998880868] on IDENTICAL df22 source. Preserve that FAIL. Offline
reconstruction found no arithmetic bug. An unchanged redraw is not permitted.
Current macOS27.0.1 is a verified environment change; it justifies ONE separately
registered environment calibration, not a claim that OS change fixed the cause.

FIRST dispatch tasks/qwen-extreme-os2701-calibration.md: source unchanged,
worker55min plus independent35min planning envelope, full40 worker and full40
supervisor, unchanged thresholds, complete quality/control/semantic evidence,
and bounded actual-consumer profile. Do not transfer MiniCPM calibration as
Qwen validation. The existing gate_realqa --mode=calibrate is the authority;
no oracle/statistics/producer modifications are needed for this first task.

If it fails, preserve the draw and its cause. Do CPU causal analysis or a
different bounded diagnostic that collects new information; do not re-run the
same calibration, waive its prerequisite or loosen the confidence criterion.
If no legal local progress exists, surface the blocker promptly. A new manager
or renamed stage is never a new measurement condition.

After independent PASS and real-question review, record floor0 evidence and
advance through legal phase prerequisites. Carry relevant source-bound profiles
and exclusions only after hash/relevance review. Do not waste a new GPU run
repeating information already known, or fake an incompatible SKIP to jump phases.

## Source optimization and acceptance

Primary is equal-category geometric mean complete-answer loopback HTTP client
latency. Keep ten counterbalanced ABBA/BAAB quartets=40 full arms, each with
full16 warmup and16 measured questions and the native diagnostic boundary.
Candidate/base ratio<1 AND one-sided95% Student-t upper<1, df9; every per-case
median ratio<=1.03; available aggregate TTFT/TPOT<=1.03. Independently repeat
the full40 on the SAME immutable source pair. No trimming, favorable redraw,
minimum effect-size floor, changed precision or shortened answers.5% is only
the optional major-WIN label; stable smaller gains remain eligible as ENABLE.

Keep teacher-forced>=98% overall AND English AND Chinese on the same reference
trajectory, corrupt-output control, all complete frozen-original/candidate
reviews and joins for every measured/warm/native occurrence. Every uncertain,
unreviewed or regressed answer blocks admission. Actual allocator cap16GiB,
OOM/timeout/nonzero exits and cleanup guards remain mandatory. Whole-host swap
changes are telemetry, not an arbitrary zero-swap veto.

Rank source-distinct hypotheses by current measured recoverable time. Prior
head[151936,1024] complete-consumer~3.979ms is an envelope, not removable time.
TM8/BM4/TN4 MSL is distinct from the rejected one-row/SIMD prototype, but needs
native/compiled full-consumer filters on real states, layout/preparation costs,
correctness and the entire model acceptance chain. Same-expression compiler
head diagnostic was inconclusive; no previous candidate is promoted here.
Other live directions include full-step graph boundary, host scheduling,
state/KV geometry, weight preparation and selected attention/projection paths.
Read recent rejects before trying anything. Use retained upstream sources and
Metal KernelWiki; reuse first, custom MSL only where measured headroom warrants.

Maintain separate local-subgraph, block and full-step graph coverage. Every
common optimization mechanism needs a measured disposition. Local fusion does
not finish graph work; lack of CUDA is irrelevant to Metal graph coverage.
Write bounds and reopen triggers. Unresolved/inconclusive coverage stays
incomplete and may not be described as scientific saturation.

## Peer comparison and knowledge

Latest validly scoped observations nominate Qwen first:220.41ms versus SGLang
208.40ms completion, but two peer answers are uncertain and software differs.
The new owner request authorizes a bounded fresh SGLang comparison using the
retained installed environment and the same inputs/precision/timing boundary.
This supersedes old-stage “do not rerun peers” scope for NEW work only. Schedule
it after calibration/profile and before declaring a lead; do not turn it into
an environment upgrade project. Reuse reports/qwen3-m4-framework-20261007 runner
into a new evidence directory; keep old raw records immutable. Explain version
and answer-length differences. Never compare internal DSpark with HTTP timings.

Ecosystem intake: campaigns/qwen3-m4-extreme-20261009-s01/ecosystem/intake.json,
SHA2568c19d091af33a39c20986e4f662cb6b008256ed1faa0315e6cb5bf83ea7dd534.
Broad retrieval is fresh and partial; mlx/mlx-lm admitted, SGLang comparator
deferred for implementation replacement, F16 llama replacement out of contract.
Refresh focused discovery if it can change the measured candidate set.

Read reports/metal-optimization-20261009/RECIPE-AUDIT.md and transfer recipe
scope through public classify-memory commands after hash checks. New/changed
recipes require fresh assessment; old reasons cannot silently bind changed
bytes. Relevance does not close a direction. Every terminal task is archived;
curate mechanisms into existing recipe transfer notes where possible, including
mechanistic rejects, and record routine outcomes in RESULT/EXPERIENCE. Run the
recipe browser check at stage closeout and update the audit.

## Operational liveness and custody

Use START.sh and the mandatory campaign start loop. Keep tracked Goal state,
actual manager/worker model/effort/PID and measurement progression observable.
No live tmux-only status claims. The coordinator heartbeat may repair a missing
manager after reconciling existing workers; no duplicate managers or workers.
On an authentication403, record the error and try only supported session
recovery; if persistent, report it rather than silently consuming the stage.

One shared Metal lock: /Users/haiyan-mini/.cache/enginetailor/metal-measure.lock.
No overlapping local model services/heavy builds. Use the pinned venv
/Users/haiyan-mini/Agent4Kernel/enginetailor-mac-venv, PYTHONNOUSERSITE=1,
PYTHONSAFEPATH=1 for absolute controller scripts; compiler caches/TMPDIR outside
Git and run archives. No package upgrades, checkpoint downloads or unrelated
application termination. Keep service start/check/stop inside one bounded job.

Workers edit only isolated task branches; supervisor verifies/archives and
integrates eligible source into campaign. Main remains protected. Final exact-tip
read-only qualification precedes promotion and manifest-bound target publication;
public hardware qualification is required before claiming completed delivery.
Preserve all24 unrelated tracked modifications inventoried in
preparation/TRACKED-WORK-PRESERVATION.json and unrelated untracked files. No
bulk stage/stash/reset/delete. Stage only owned evidence/documents.
