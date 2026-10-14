# Local Metal optimization audit — 2026-10-09

Owner scope: local Metal only. Program and completion standard:
[METAL-OPTIMIZATION-PROGRAM](../../docs/METAL-OPTIMIZATION-PROGRAM.md).

| Priority | Target | Latest ET / SGLang completion | Other exposed gap | Decision |
|---|---|---|---|---|
|1|Qwen3-0.6B M4 BF16 realQA|217.11 /198.34ms, October9 descriptive study|Two peer answers uncertain; allocator peaks unavailable; versions differ|Async-prefill ENABLE integrated; independent214.813->213.283ms; later native screens archived without admission; final source independently qualified; main6639f523/local target356799762765 published; public delivery blocked by arm30 service cleanup|
|2|MiniCPM5-2B M4 BF16 agent|1569.00 /1585.58ms, ET-1.05%|TPOT54.30 /53.36ms, ET+1.76%|Hold while Qwen owns Metal; reevaluate after Qwen stage|

These are descriptive point estimates, not superiority tests. Current Qwen is
October9; MiniCPM remains October5. The previous October7 Qwen observation was
220.41/208.40ms. Retained versions differ and peer answers include uncertainty.
See [exact comparison boundaries](../../docs/FRAMEWORK-COMPARISON.md) and the
current worker audit linked below.
No NVIDIA target is selected. DSpark internal measurements are not mixed into
this HTTP table. Async-prefix scheduling is now admitted to the campaign with
an independently verified0.712241% complete-answer gain. The peer table retains
its separate descriptive scope.

New stage: [qwen3-m4-extreme-20261009-s01](../../campaigns/qwen3-m4-extreme-20261009-s01/OBJECTIVE.md).
Exact source seed df22b0b8cf10bd820643a0b5325a33b53b99b32b. The old Qwen A/A
independent FAIL remains a FAIL; the observed macOS27.0→27.0.1 change permits
one newly registered environment calibration with unchanged judge/thresholds.
Stage clock, launch and actual progress receipts are recorded in that directory.

At the initial audit no local campaign tmux server was running. Three expired
campaign state files still said running: qwen3-m4-realqa-12h-20261007,
qwen3-m4-astra-10h-20261007 and minicpm5-m4-performance-12h-20261007.
Their tasks and exact state hashes are retained in STALE-CAMPAIGNS.json.
All three are now terminal `escalated` through supported reconciliation after checking quiescence;
this is administrative incomplete closeout, not scientific closure or a win.

[Recipe audit](RECIPE-AUDIT.md) and its inventory record curation scope and
evidence. Recipe catalog structural check at audit start:107 entries,0 errors,
0 warnings. Preserve all experiment archives, including rejected source diffs;
maintain reusable lessons separately without keeping rejected runtime variants.

The campaign reached its task-budget stop at09:10:28 UTC; its manager and workers
have exited. The coordinator owns the prepared delivery handoff and final records.
Search remains **incomplete**, independently of delivery qualification.

Coordinator heartbeat: automation `metal`; terminal-stage monitoring must not
restart optimization or redraw the failed public target.

## Stage01 launch and owner amendment — 2026-10-09 01:00UTC

The calibration task was dispatched at00:50:54Z from exactdf22. Both manager and
worker have active tracked Goals and observed live processes; worker selection
is Codex/Astra/xhigh/fast0. The [launch receipt](../../campaigns/qwen3-m4-extreme-20261009-s01/LAUNCH-RECEIPT.json)
binds the immutable TASK/contract and distinguishes preparation artifacts from
actual measurement. No new calibration PASS or source gain is claimed.

The owner now permits up to3 concurrent worker agents within the original total
12hours, on ONE physical M4. Agent-session lease slots0,1,2 do not represent
three GPUs; all model/heavy work uses the same Metal lock. The active contract,
source cutoff18:43:22 China and hard end20:43:22 China remain unchanged. After
closeout, wait for added owner budget; automatic stage renewal is superseded.
See [the prospective amendment](../../campaigns/qwen3-m4-extreme-20261009-s01/OWNER-PARALLEL-20261009.md).

A semantic child import failed before model output or any timing arm. The manager
preserved all six failed precollection artifacts with matching hashes and freed
the canonical output path. The worker may resume with inherited safe-path
settings; no package/source/gate change, acceptance redraw or deadline extension
was made. [Controller custody receipt](../../campaigns/qwen3-m4-extreme-20261009-s01/preparation/CONTROLLER-SEMANTIC-RECOVERY.json).

At01:07:47Z (09:07:47 China), the resumed semantic collection had produced the
canonical16-answer candidate file (mtime01:06:15Z). The registered calibration
process PID87137 and lock wrapper PID87136 were live and held the common Metal
lock. No completed primary arm JSON existed at that observation. The
[first actual output receipt](../../campaigns/qwen3-m4-extreme-20261009-s01/FIRST-MEASUREMENT-RECEIPT.json)
preserves file hash, count, time and process evidence. Model-output collection
has begun; worker full40 and independent full40 remain unverified. No latency
claim, calibration PASS or source admission follows from this liveness record.

The first completed primary arm appeared at01:08:25Z. A subsequent
[primary-arm receipt](../../campaigns/qwen3-m4-extreme-20261009-s01/FIRST-PRIMARY-ARMS-RECEIPT.json)
records the growing `armNN.json` inventory and live calibrationPID87137. It
checks artifact presence/hashes only and makes no partial-draw timing judgment.

At01:27:10Z the worker reported calibration PASS, STOP/archive-only, with no
source changes:216.28933→216.23757ms, A/A ratio0.99976070 and interval
[0.99280212,1.00676806]. Identical-source variation is not an optimization gain.
Teacher-forced agreement is220/222 overall,108/109 Chinese and112/113 English;
the corrupt control fails as intended. Manager read all16 complete pairs and
independently matched1920 primary plus33 profile outputs to them, and checked
43 receipt-artifact hashes and280 runtime files. See the
[manager audit](../../campaigns/qwen3-m4-extreme-20261009-s01/preparation/CALIBRATION-WORKER-AUDIT.json).

Supervisor independent full40 began01:27:10Z and is pending. No phase advance,
source admission, fresh SGLang superiority or target qualification is claimed.
Fresh bounded profile evidence is available for the next decision; full-step
graph and other unresolved mechanisms remain incomplete.

At01:42:09Z independent verification passed; archive d8d67051 completed01:42:14Z.
Independent full40:218.30380→217.45700ms, ratio0.99612102, interval
[0.98876672,1.00353002]. Quality/control and all1920 answer joins passed. The
[post-archive audit](../../campaigns/qwen3-m4-extreme-20261009-s01/preparation/CALIBRATION-INDEPENDENT-AUDIT.json)
also rehashed the installed packages, checkpoint, originals and exact source.
The new-environment calibration prerequisite is satisfied, with no source
change or accepted speedup. Current-day SGLang anchor0.4 is the next bounded
task; whole phase0 and source optimization remain pending that evidence.

At01:46:33Z `qwen-extreme-competitive-anchor` was dispatched on df22 with a live
Astra/xhigh/fast0 Goal. [Launch receipt](../../campaigns/qwen3-m4-extreme-20261009-s01/preparation/PEER-LAUNCH-RECEIPT.json).
It will collect one bounded current-OS comparison and the registered read-only
qualification evidence. A separate APXInf Qwen3.5-2B job currently holds the
same Metal lock; the worker keeps serialization and its unchanged02:40:38Z
handoff deadline. Other jobs are not interrupted. Two additional agent slots
remain available, but later-floor source tasks still require phase0 completion.

The peer semantic collector refused that occupied lock before model preflight
at01:48:23Z. Controller preserved its sole275-byte failed receipt with matching
hash and released the canonical path; [custody receipt](../../campaigns/qwen3-m4-extreme-20261009-s01/preparation/CONTROLLER-PEER-SEMANTIC-RECOVERY.json).
CPU preparation continues while the worker waits for actual lock release.
No model draw, gate change or deadline extension occurred.

At02:00:26Z the actual lock remained occupied and canonical semantic collection
had not started. Worker CPU preflight is complete. It bounds primary start at
02:12Z and prioritizes full qualification/control before the unchanged02:40:38Z
handoff; a peer study that cannot fit its full20-minute cap and report reserve
will remain explicitly unstarted/incomplete. Prospective host-scheduling source
work is being prepared on CPU, with no phase advance or source dispatch.

At02:12:18Z the latest primary-start bound passed with the actual lock still
occupied and no canonical semantic output. Manager directed the live worker to
preserve the unstarted qualification/control/peer outcome and finish its report
within02:40:38Z. [Cutoff receipt](../../campaigns/qwen3-m4-extreme-20261009-s01/preparation/PEER-LATEST-START-CUTOFF.json).
Terminal verification/archive is pending. Phase0 remains incomplete; no later
source task or repeated blocked collection has been dispatched.

The peer task is now archived at `cd9a3271` (02:15:24Z), with unchanged df22 and
zero model draws. Independent verification passed guard/smoke, then rejected
the missing semantic receipt before any numerical gate. Thus quality and peer
performance remain unmeasured. [Archive custody audit](../../campaigns/qwen3-m4-extreme-20261009-s01/preparation/PEER-ARCHIVE-AUDIT.json)
checks all63 archived files, preserved failure and source/package/checkpoint
bindings. The direction is explicitly blocked on resource availability; phase0
is incomplete. No new worker will be dispatched into the same occupied lock.

At02:24:38Z the actual lock was available and both previous APXInf PIDs were
absent. Manager is reopening the untested anchor under a new bounded task;
[availability and window receipt](../../campaigns/qwen3-m4-extreme-20261009-s01/preparation/PEER-AVAILABLE-DISPATCH-WINDOW.json).
Handoff03:19:38Z and independent/archive envelope03:54:38Z fit the unchanged
owner clock. Previous failure stays archived; no measurement result is implied.

`qwen-extreme-competitive-available` dispatched02:25:39Z at unchanged df22.
Its Astra/xhigh/fast0 Codex process and active Goal with nonzero activity are
verified in the [launch receipt](../../campaigns/qwen3-m4-extreme-20261009-s01/preparation/PEER-AVAILABLE-LAUNCH-RECEIPT.json).
One worker is active. Latest canonical start02:32:38Z and manager handoff03:19:38Z
remain binding; this is launch evidence, not a model-measurement receipt.

Actual model output appeared02:28:13Z: the canonical candidate file contains16
answers bound to df22 and Session selection, before the latest-start cutoff.
[First-output receipt](../../campaigns/qwen3-m4-extreme-20261009-s01/preparation/PEER-AVAILABLE-FIRST-MEASUREMENT-RECEIPT.json).
Full qualification/control, peer collection and independent review are pending;
artifact presence does not establish quality or performance PASS.

At02:37:43Z,27 primary arms were present and qualification PID16568 remained
live. No partial timing result is used for a decision. Coordinator confirmed
that the old APXInf service ended without root/manager termination or human
stop approval. That resolved contention grants no future termination authority.
The current task and original12-hour deadline remain unchanged.

The latest [collection progress receipt](../../campaigns/qwen3-m4-extreme-20261009-s01/preparation/PEER-AVAILABLE-COLLECTION-PROGRESS.json)
binds all40 primary-arm files and the present peer output/review artifacts.
Worker PID5529 is live; the terminal report and independent verdict remain
pending. File presence is not a quality, cleanup or performance PASS.

The next prospective step is a queued read-only host-boundary diagnostic,
dependent on the current anchor and phase0 completion. Its strict v2 draft
measures observer bias before source scheduling is considered; no source trial
has been dispatched or gain accepted.

At02:50:41Z the worker reported STOP/archive-only with gate/control PASS and
unchanged df22. The [manager worker audit](../../campaigns/qwen3-m4-extreme-20261009-s01/preparation/PEER-AVAILABLE-WORKER-AUDIT.json)
rechecks all1920 primary and256 peer occurrences, complete answer reviews,
eight serialized clean services, timing reduction and runtime/package/checkpoint
bindings. Current descriptive ET/SGLang completion is217.11146/198.33620ms.
SGLang retains two uncertain station answers, and actual peer allocator peaks
are unavailable. No quality/resource parity or superiority is established.

Worker identical-source qualification216.47585→215.25755ms has interval
[0.98904262,0.99973035], which excludes1. This is retained as qualification
telemetry, not a calibration PASS or source speedup. Supervisor independent
full40/control and archive remain pending; phase0 is not advanced yet.

At03:04:15Z independent verification passed and archive0296869e completed
03:04:21Z. The [archive audit](../../campaigns/qwen3-m4-extreme-20261009-s01/preparation/PEER-AVAILABLE-INDEPENDENT-AUDIT.json)
checks463 files, the full40 independent draw and1920 complete answer joins.
Independent primary214.44450→214.43835ms; quality220/222 and corrupt control0/222.
No source changed. Peer uncertainty, version/length differences and unavailable
allocator peaks remain; no superiority or resource-parity claim.

The three-STOP pause is handled by the [evidence-backed replan](../../campaigns/qwen3-m4-extreme-20261009-s01/REPLAN-AFTER-ANCHOR.md):
calibration, zero-draw contention and a completed descriptive study are distinct
outcomes. Phase0 evidence now permits path-bringup after supported recording;
the next task measures host-observer bias.13 directions/38 memory items remain
unresolved. Original12h budget and three-agent/one-M4 amendment are unchanged.

Phase0 recorded complete and path-bringup activated03:10:33Z. The read-only
`qwen-extreme-host-boundary-diagnostic` dispatched03:12:50Z at unchanged df22.
The [launch receipt](../../campaigns/qwen3-m4-extreme-20261009-s01/preparation/HOST-DIAGNOSTIC-LAUNCH-RECEIPT.json)
verifies Astra/xhigh/fast0, live PID93252 and an active tracked Goal with nonzero
activity. Handoff03:57:07Z; full independent/archive envelope04:32:07Z. One
worker is active; two agent slots remain, and all Metal work stays serialized.
No model-result or source-gain claim follows from launch.

The diagnostic task produced its canonical16-answer file at03:14:37Z,
before the03:22:07Z admission bound. [First actual output receipt](../../campaigns/qwen3-m4-extreme-20261009-s01/preparation/HOST-DIAGNOSTIC-FIRST-MEASUREMENT-RECEIPT.json)
binds its exact hash, source and selected Session API. Worker remains live.
Full qualification, the fixed lightweight observation and independent review
are pending; no source change or measured improvement is claimed.

At03:21:58Z the host diagnostic qualification is live with14 of40 arm files
observed. [Progress receipt](../../campaigns/qwen3-m4-extreme-20261009-s01/preparation/HOST-DIAGNOSTIC-ARM-PROGRESS.json).
This is collection progress only. A later single-pass prefill candidate draft
is prepared and strictly compiles, but awaits the host result and exact-source
review. No second model task is dispatched.

All40 host-task primary arms are now present; the last appeared03:29:46Z.
[Full arm inventory](../../campaigns/qwen3-m4-extreme-20261009-s01/preparation/HOST-DIAGNOSTIC-FULL-ARM-INVENTORY.json).
The bounded observer process also ran and exited. Worker93252 remains live;
these process/file observations do not establish a quality or diagnostic PASS.
Terminal report, manager review and independent verification remain pending.

## Host diagnostic worker result — 2026-10-09 03:44 UTC

Worker STOP/archive-only at unchanged df22: complete-answer latency
215.64924 -> 216.06662 ms, quality 220/222, corrupt control PASS. No source change
or speedup. The [manager CPU audit](../../campaigns/qwen3-m4-extreme-20261009-s01/preparation/HOST-DIAGNOSTIC-WORKER-AUDIT.json)
checks all 1,920 primary and 160 observer payloads against the 16 complete
reviewed answers, plus source/package/checkpoint/original hashes.

Observer timing follows suite order, so pooled near-parity cannot calibrate
its overhead or quantify removable GPU idle. The diagnostic nomination is
inconclusive. Host-feedback dispatch remains withheld under its draft prerequisite.
The next proposed source experiment is distinct single-pass prefill, subject
to independent host verification/archive and exact source/window preflight.
The supervisor is still verifying; no independent PASS or scientific closure
is claimed here. All original deadlines and acceptance rules remain unchanged.

At 03:50:13 UTC independent host verification passed; archive dcff03de completed
03:50:17 UTC. The [archive audit](../../campaigns/qwen3-m4-extreme-20261009-s01/preparation/HOST-DIAGNOSTIC-INDEPENDENT-AUDIT.json)
verifies all 165 files and 1,920 independent outputs. Independent latency
214.96654 -> 215.16469 ms, quality 220/222, corrupt control PASS. No source gain.
Host scheduling remains blocked by inconclusive attribution; single-pass prefill
is now the next eligible bounded source trial. Original deadline and reserve
remain unchanged; unresolved coverage is incomplete.

Single-pass prefill dispatched at 03:53:42 UTC (11:53:42 China), exact df22,
Codex/Astra/xhigh/fast0. The [launch receipt](../../campaigns/qwen3-m4-extreme-20261009-s01/preparation/SINGLE-PASS-PREFILL-LAUNCH-RECEIPT.json)
checks an active tracked Goal and live worker process, immutable task hashes,
and all 24 unrelated tracked edits. One agent slot is occupied on one physical
M4; all model work remains serialized. Worker handoff is 05:22:23 UTC,
independent/archive envelope 05:57:23 UTC. No source gain or task PASS is claimed.

At 04:00 UTC (12:00 China), exploratory prefill result artifacts appeared while
worker 66531 and its Goal remained active. The
[first exploratory receipt](../../campaigns/qwen3-m4-extreme-20261009-s01/preparation/SINGLE-PASS-PREFILL-FIRST-EXPLORATORY-RECEIPT.json)
records metadata and hashes only. Canonical semantic/acceptance collection had
not begun; no screen PASS or speedup is inferred from file presence.

At 04:01:19 UTC (12:01:19 China), canonical candidate answers appeared: 16 records
bound to candidate 0c27c59c and the expected Session API. The
[first canonical receipt](../../campaigns/qwen3-m4-extreme-20261009-s01/preparation/SINGLE-PASS-PREFILL-FIRST-CANONICAL-RECEIPT.json)
records hash, timestamp and source identity. Review, numerical/control checks,
full paired timing and independent source admission remain pending.

Canonical worker timing has started. At 04:03 UTC benchmark PID 93277 was live
and the first `realqa/worker/armNN.json` files were present. The
[first primary receipt](../../campaigns/qwen3-m4-extreme-20261009-s01/preparation/SINGLE-PASS-PREFILL-FIRST-PRIMARY-RECEIPT.json)
preserves metadata; complete worker and independent confirmation remain pending.

All 40 worker benchmark arm files were observed by 04:15:24 UTC. The benchmark
process exited, and the registered control process later ran under the common
lock. The worker remains active without a terminal report. The
[full arm inventory](../../campaigns/qwen3-m4-extreme-20261009-s01/preparation/SINGLE-PASS-PREFILL-WORKER-FULL-ARM-INVENTORY.json)
preserves hashes only; gate/control verdict and source acceptance are pending.

Coordinator audit reports the candidate is unaccepted: aggregate ratio
0.94613386, but voldemort-en ratio 1.03155356 exceeds the fixed 1.03 case guard.
The registered gain gate refused confirmation. Quality/control cannot override
this failed guard; no unchanged redraw or source integration is permitted.
Manager terminal review and supervisor archive reconciliation remain pending.

At 04:30 UTC the manager completed the [terminal archive audit](../../campaigns/qwen3-m4-extreme-20261009-s01/preparation/SINGLE-PASS-PREFILL-TERMINAL-AUDIT.json):
144 files, full40 recomputation, all 1,920 answer joins, source/package/checkpoint
bindings and all 16 complete meanings checked. Worker metric 215.88628 ->
204.25732 ms remains rejected because one case ratio is 1.03155356 > 1.03.
Independent verification refused before a model draw; archive 2a24f82b retained
the candidate and no source merged. Campaign tip remains df22. A separate
native-shape prefill barrier trial is being prepared; host-feedback remains
blocked and the original 12-hour clock is unchanged.

The separate native-shape prefill-boundary trial dispatched at 04:35:14 UTC
(12:35:14 China) from unchanged df22. The [launch receipt](../../campaigns/qwen3-m4-extreme-20261009-s01/preparation/LAZY-PREFILL-LAUNCH-RECEIPT.json)
verifies live worker PID 40263 and an active Goal with nonzero activity. Worker
handoff is 06:04:31 UTC; independent/archive reserve ends 06:39:31 UTC. All
model work remains serialized on one M4. No new measurement or source gain
is claimed; final source cutoff 10:43:22 UTC and hard end 12:43:22 UTC remain.

At 04:39 UTC (12:39 China), the prefill-boundary worker produced exploratory
model-output rows; the worker and its Goal remain live. The
[first measurement receipt](../../campaigns/qwen3-m4-extreme-20261009-s01/preparation/LAZY-PREFILL-FIRST-EXPLORATORY-RECEIPT.json)
preserves metadata and source hashes. Canonical acceptance remains unstarted;
no speedup or PASS is inferred from the artifact.

At 04:45 UTC (12:45 China), canonical answers appeared for candidate 8d4fdb20:
16 records bound to the selected Session API. The [canonical receipt](../../campaigns/qwen3-m4-extreme-20261009-s01/preparation/LAZY-PREFILL-FIRST-CANONICAL-RECEIPT.json)
preserves its hash/source/timestamp and live worker Goal. Complete review,
quality/control, full timing and independent source admission remain pending.

At 04:47 UTC canonical worker timing is live under benchmark PID74343, with
initial full40 arm files present. The [first primary receipt](../../campaigns/qwen3-m4-extreme-20261009-s01/preparation/LAZY-PREFILL-FIRST-PRIMARY-RECEIPT.json)
records only hashes, counts and timestamps. The immutable candidate is8d4fdb20;
full worker and independent acceptance remain pending.

All40 canonical worker arms and the completed draw receipt were observed by
04:58:30 UTC. The [full arm inventory](../../campaigns/qwen3-m4-extreme-20261009-s01/preparation/LAZY-PREFILL-WORKER-FULL-ARM-INVENTORY.json)
checks sealed artifact hashes. The benchmark process exited; the worker remains
active. Collection integrity does not establish quality, gain or independent
admission; the terminal report and required verification remain pending.

At 05:00 UTC the registered worker gain gate is live under the common lock
and has begun its required full40 confirmation on the same source pair.
[Confirmation phase receipt](../../campaigns/qwen3-m4-extreme-20261009-s01/preparation/LAZY-PREFILL-WORKER-CONFIRMATION-START.json).
This is the pre-registered second worker draw; supervisor verification and
source admission remain pending.

At 05:12 UTC (13:12 China), all 40 worker confirmation arms are complete.
The [confirmation inventory](../../campaigns/qwen3-m4-extreme-20261009-s01/preparation/LAZY-PREFILL-WORKER-CONFIRMATION-INVENTORY.json)
preserves the completed receipt and verifies all 43 sealed artifact hashes.
The gate process has exited and the worker remains live. Final worker reporting,
complete answer review and supervisor independent verification are still pending;
this receipt makes no source-admission claim.

At 05:15:39 UTC the worker recommended ENABLE for async-prefix candidate
8d4fdb20. Its two full40 draws are 215.507919 -> 212.990700 ms and
215.979863 -> 213.861481 ms (1.168040% and 0.980824% lower completion latency).
Both fixed stability and case guards pass. TPOT increases 1.3191% and 1.5114%,
within the 3% cap; TTFT decreases. Quality is 220/222 on both selected paths,
and the corrupt control is 0/222. All 16 complete answers remain unchanged.
The [manager worker audit](../../campaigns/qwen3-m4-extreme-20261009-s01/preparation/LAZY-PREFILL-WORKER-AUDIT.json)
recomputes both draws and rejoins all 3840 primary outputs plus 384 exploratory
outputs. The fully lazy alternative remains rejected by its case cap.

Supervisor independent verification started at 05:15:40 UTC. Source admission,
final target qualification and delivery remain pending. The current accepted
source is still df22; the historical peer table is not replaced by worker data.

At05:29UTC independent verification passed and integrated source at84ab19d7;
archive7e43c913 preserves the experiment. Independent full40 is214.813089438
->213.283102580ms, ratio0.992877590178, one-sided95% upper0.998215703916.
Worst case1.011657472486 passes. TTFT falls7.6501%; TPOT rises1.8101%, within
the3% cap. All16 answers remain unchanged; quality/control and all5760 primary
output joins across three draws pass.
The [terminal audit](../../campaigns/qwen3-m4-extreme-20261009-s01/preparation/LAZY-PREFILL-TERMINAL-AUDIT.json)
verifies279 archive files, runtime/package/checkpoint bindings,42 raw state files
and exact integration bytes. Next is native-KV allocation on the admitted source.
Final source qualification, public delivery and search coverage remain incomplete;
this source-pair result is not a new SGLang comparison.

At05:41:57UTC the manager dispatched the bounded native-KV allocation trial
from84ab19d7. Its [launch receipt](../../campaigns/qwen3-m4-extreme-20261009-s01/preparation/KV-QUANTUM-LAUNCH-RECEIPT.json)
records a live Goal with nonzero activity and exact task/source hashes. No new
candidate measurement was present at that observation. Semantic comparisons
retain the original df22 corpus; performance pairs use the accepted84ab19d7
base. Worker handoff remains07:05:56UTC /15:05:56China; campaign source cutoff
18:43:22China and hard end20:43:22China remain unchanged.

At05:52UTC live worker-owned PID8194 runs the allocation64 state diagnostic
under shared-lock wrapper6887. Goal activity has increased; canonical semantic
candidate and primary arms are still absent at this observation. This is
[actual diagnostic execution](../../campaigns/qwen3-m4-extreme-20261009-s01/preparation/KV-QUANTUM-FIRST-DIAGNOSTIC-RECEIPT.json),
not a quality or performance verdict. The next fresh-prefix compiler draft is
prepared and strictly validated, with an explicit dependency on this KV trial.

At05:57:26UTC both exact semantic collections are present: accepted base84ab19d7
and candidatecf4aac46, each with16 answers and originaldf22 provenance. The
[collection receipt](../../campaigns/qwen3-m4-extreme-20261009-s01/preparation/KV-QUANTUM-COLLECTION-RECEIPT.json)
preserves file hashes and source/API bindings; it does not certify meaning or
acceptance. Zero primary arms were present at that observation. The existing
gate's separate realqa/base-semantic requirement was clarified to the worker
without editing its active contract, judges or deadlines.


## KV terminal audit and next source task — 06:15 UTC

[qwen-extreme-kv-allocation-quantum](../../runs/qwen-extreme-kv-allocation-quantum/RESULT.md)
is archived STOP427873fa: native128/64 aggregate ratios0.990505/0.996803, but
worst cases1.062027/1.034598 exceed1.03. No HTTP acceptance draw or runtime
admission. Supervisor source guard/smoke/semantic validation passed; gain
verification failed on the missing required HTTP receipt before a model draw.
[Manager audit](../../campaigns/qwen3-m4-extreme-20261009-s01/preparation/KV-QUANTUM-TERMINAL-AUDIT.json)
checks448 native outputs, full raw state/logit differences and source/environment
custody. Accepted source remains84ab19d7 with async-prefill ENABLE and native256.

The fresh-prefix decoder-block task is selected after strict v2 and exact-source
preflight. Worker handoff07:44:57UTC; independent/archive reserve08:19:57UTC.
One final qualification slot remains reserved. The owner-authorized three agent
slots share ONE M4 lock; source cutoff18:43:22 China and hard end20:43:22 remain
unchanged. No scientific closure or completed target delivery is claimed.

Dispatch event142 at06:16:41UTC launched the fresh-prefix task from84ab19d7.
[Launch receipt](../../campaigns/qwen3-m4-extreme-20261009-s01/preparation/PREFIX-BLOCK-LAUNCH-RECEIPT.json)
confirms the live worker and active Goal with nonzero activity, exact source and
TASK/contract hashes. At06:17:15UTC no primary HTTP arms were present. The fixed
earlier handoff07:44:57UTC still binds; no new result or source gain is claimed.

At06:23:46UTC the live prefix worker had written its completed64-row native
baseline metadata on accepted84ab. The
[first baseline receipt](../../campaigns/qwen3-m4-extreme-20261009-s01/preparation/PREFIX-BLOCK-FIRST-BASELINE-RECEIPT.json)
binds that observation. No canonical candidate, primary HTTP request or acceptance
arm was present. Native timings remain unreviewed until terminal handoff; no new
gain or qualification is claimed. CPU planning identified a separate position
preparation hypothesis, queued behind this task and requiring fresh attribution.


At06:45UTC prefix compilation is archived STOP with no merge. Native complete
ratio1.001364946 and two case regressions fail the fixed screen. The
[manager audit](../../campaigns/qwen3-m4-extreme-20261009-s01/preparation/PREFIX-BLOCK-TERMINAL-AUDIT.json)
verifies130 archive files,256 plain answers and15,561 raw state arrays; no HTTP
admission draw occurred. Accepted84ab and its async-prefix improvement remain.
The next bounded position-preparation task requires actual cost attribution
before any source edit, with handoff08:14:54UTC and unchanged original clock.
Up to3 agents remain authorized; the single physical M4 stays serialized.


Event146 at06:46:50UTC dispatched position preparation from84ab. The
[launch receipt](../../campaigns/qwen3-m4-extreme-20261009-s01/preparation/DECODE-PREPARATION-LAUNCH-RECEIPT.json)
binds exact TASK/contract, live process and active tracked Goal with nonzero
activity. No completed model measurement or source gain is inferred from launch.


At06:56UTC the position-preparation worker is live with a completed64-row native
baseline on84ab. The [first baseline receipt](../../campaigns/qwen3-m4-extreme-20261009-s01/preparation/DECODE-PREPARATION-FIRST-BASELINE-RECEIPT.json)
records collection metadata only; no canonical candidate or HTTP arm was present.
The active experiment has not been adjudicated.


At07:09:52UTC both candidatec31578e5 and base84ab canonical16-answer files are
present. The committed diff is test-only, with no primary HTTP request/arm.
The [collection receipt](../../campaigns/qwen3-m4-extreme-20261009-s01/preparation/DECODE-PREPARATION-CANONICAL-RECEIPT.json)
records metadata; terminal performance/meaning adjudication is still pending.


At07:23UTC preparation is archived STOP3067d6ff. Its native complete-request
ratio1.016307707 and four case regressions fail the fixed screen; no HTTP draw
or runtime admission. [Manager audit](../../campaigns/qwen3-m4-extreme-20261009-s01/preparation/DECODE-PREPARATION-TERMINAL-AUDIT.json)
checks139 archive files,288 outputs and full source/state/environment custody.
CPU interference and observer bias remain explicit limitations; no redraw.
The [required replan](../../campaigns/qwen3-m4-extreme-20261009-s01/REPLAN-AFTER-PREPARATION.md)
selects a distinct head-lowering trial subject to final preflight. Accepted84ab
remains unchanged. Ten directions remain unresolved; this is not saturation.
Original18:43:22China source cutoff and20:43:22 hard end, three agent slots and
one physical M4 lock remain fixed. Final qualification and delivery are pending.

At07:25UTC supported resume acknowledged the committed replan. Head preflight and
strict contract pass at84ab; worker handoff08:54:40Z, independent/archive09:29:40Z.
Final qualification retains one task slot. No tests, large searches or compilation
may overlap timed collection. Recipe INDEX is hash-bound and unchanged because
this terminal result supplies no new general lesson. Dispatch is next.


At07:37UTC the head launch is infrastructure-blocked, event152. No worker Goal,
RESULT, source change or model draw exists. A controller snapshot preserves all
launch files, original failed state/event and the unchanged84ab worktree. The
only retained session was an audited idle lock wrapper/bash; the manager closed
that own failed session and verified slot0 released, without touching other jobs.
Pinned Codex startup-only probes fail account/read workspace routing discovery
(code-32603), including system-proxy and explicit existing-proxy options. Doctor
shows HTTP timeouts; proxy WebSocket handshake succeeds. No auth, package or
configuration changes, duplicate worker or dispatch retry occurred.

The supported dispatcher truncated original stderr to a worktree-progress prefix;
HEAD-LAUNCH-RECOVERY-STATUS.json distinguishes that retained prefix from the
separate exact startup error. Complete original launch stderr was not exposed.
Two dispatch slots remain; reserve one for final qualification. Same-TASK retry
must first demonstrate startup recovery and retain handoff08:54:40Z, source
cutoff10:43:22Z and hard end12:43:22Z. All failed evidence/counters remain.
Head performance is untested, not rejected. Accepted84ab remains unchanged.


At07:40UTC a fresh startup-only probe on the original pinned Codex configuration
reached the Astra/xhigh ready prompt; its empty session exited normally. No config,
auth or package change was needed. HEAD-LAUNCH-RECOVERY-PREFLIGHT.json revalidates
identical TASK/contract, unchanged84ab, absent model evidence and the preserved
failed launch. One supported same-slug retry is now justified by actual startup
recovery. The failed attempt counter remains, leaving exactly one final dispatch
slot after retry. Absolute expansion07:59:40Z/canonical08:09:40Z/handoff08:54:40Z
and original campaign deadlines remain unchanged; no acceptance redraw exists.


Event153 at07:41:11UTC confirms the supported same-slug launch recovered.
HEAD-NOMINATION-LAUNCH-RECEIPT.json verifies live Codex35138 and active Goal
01a11f9b-b791-7e22-8fa1-1476b8071c5e with nonzero activity. TASKecdf6a5c and
contractc857332e are byte-identical to the preserved failed attempt. No primary
arm or canonical candidate was present at07:41:49UTC. Launch is not acceptance.

The mechanical retry deadline09:10:55Z is later than the unchanged TASK handoff
08:54:40Z; the earlier TASK expansion07:59:40Z/canonical08:09:40Z/collection
08:44:40Z limits still bind. Eleven dispatch attempts are counted. Exactly one
slot remains and is reserved for final read-only source qualification after this
worker's terminal reconciliation; no more source tasks can consume that slot.
The original source cutoff/hard end remain unchanged, with Metal timing isolation.

At 07:45:05 UTC the recovered head worker had completed its 64-row native
baseline on accepted 84ab19d7. The
[baseline receipt](../../campaigns/qwen3-m4-extreme-20261009-s01/preparation/HEAD-NOMINATION-FIRST-BASELINE-RECEIPT.json)
records collection metadata only. No canonical candidate or primary HTTP arm
was present at that observation; no trial verdict or source admission is claimed.

The [closeout review](../../campaigns/qwen3-m4-extreme-20261009-s01/preparation/TASK-BUDGET-CLOSEOUT-REVIEW.md)
identifies that the supervisor can stop the manager when the final task exhausts
the task budget. A delivery handoff is being prepared before that final dispatch.
After actual manager shutdown, the existing coordinator can finish authorized
promotion, publication and public qualification within the same 12:43:22 UTC
hard end. The source search remains incomplete, with no new stage or budget.

At 08:00:45 UTC the live head worker has canonical metadata for16 answers at
candidate017b1635. The [collection receipt](../../campaigns/qwen3-m4-extreme-20261009-s01/preparation/HEAD-NOMINATION-CANONICAL-RECEIPT.json)
records source and hashes only. No primary HTTP request or arm was present;
terminal assessment and independent verification remain pending. Accepted source
is still84ab, and the earlier task/campaign deadlines remain unchanged.

At 08:12 UTC the head trial is archived STOP0011a94b. Its candidate/compiler
ratio1.005567067774 and nine state guards against each reference fail the fixed
consumer screen; no production install or HTTP gain draw. The
[terminal audit](../../campaigns/qwen3-m4-extreme-20261009-s01/preparation/HEAD-NOMINATION-TERMINAL-AUDIT.json)
checks81 archive files,771 samples, full tensors and80 native answers. Accepted
runtime stays84ab, retaining the independently verified async-prefill ENABLE.

The oversized raw NPZ caused the first archive failure. Supported retention now
preserves both hash-identical copies; cleanup is blocked intentionally. The
[recovery receipt](../../campaigns/qwen3-m4-extreme-20261009-s01/preparation/HEAD-ARCHIVE-RECOVERY-RECEIPT.json)
proves unchanged source, task, net counters and clock. The loop/supervisor is live
again with the original manager. Final qualification now owns the sole remaining
task slot. Search coverage remains incomplete; final source and public hardware
qualification are still pending within the original12:43:22 UTC hard end.

At 08:20 UTC the final read-only qualification task passes strict compilation
and exact-source preflight at84ab. Handoff09:00:41Z and independent/archive
09:35:41Z retain ample public-delivery reserve. The
[bound delivery handoff](../../campaigns/qwen3-m4-extreme-20261009-s01/preparation/POST-TERMINAL-DELIVERY-HANDOFF.md)
records source/spec/task hashes and mandatory checks for continuity after the
supervisor's task-budget shutdown. It grants no parallel control or premature
qualification. Dispatch is next; the original clock remains unchanged.

At08:22:34UTC the final read-only qualification is live, event160, at exact
accepted source84ab19d7. The [launch receipt](../../campaigns/qwen3-m4-extreme-20261009-s01/preparation/FINAL-SOURCE-QUALIFICATION-LAUNCH-RECEIPT.json)
binds composed TASK/contract hashes, Codex477 and its active tracked Goal.
No canonical candidate or primary arm existed at that observation. All12 task
attempts are counted; no new source dispatch is available. The earlier TASK
handoff09:00:41Z binds despite the launcher deadline09:06:01Z. Final independent
qualification, promotion and exact public-target qualification remain pending;
the original12:43:22Z hard end and incomplete search status are unchanged.

At08:27:15UTC all16 canonical final-task answers are present at unchanged84ab.
The [collection receipt](../../campaigns/qwen3-m4-extreme-20261009-s01/preparation/FINAL-SOURCE-QUALIFICATION-CANONICAL-RECEIPT.json)
binds the exact candidate hash and selected Session API. No primary HTTP request
or arm existed then. This confirms collection progress; worker and independent
qualification remain pending.

At08:49:26UTC the [completed worker evidence audit](../../campaigns/qwen3-m4-extreme-20261009-s01/preparation/FINAL-SOURCE-WORKER-AUDIT.json)
passes for final source84ab: full40, all1920 output joins, complete16-answer
review,220/222 teacher-forced agreement, both language floors and corrupt
control0/222. Source/checkpoint/package/original bindings match. Same-source
252.73->253.22ms is descriptive and establishes no new speedup. Worker handoff,
independent verification and exact archive are still pending; public delivery
has not occurred.

Event161 at08:50:27UTC records final worker handoff, STOP/archive-only with
successful_source_qualification:true for its completed checks. Supervisor
independent qualification is pending. Gain/calibration flags stay false;
Chinese Voldemort ratio1.043470656301 exceeds the source-gain guard. The fixed
same-source qualify contract applies no gain admission test, and this draw
is not another optimization win. Accepted source and original clock are unchanged.

## Coordinator delivery handoff — 2026-10-09 09:29 UTC

Final source qualification is independently green and archived at790269fc. The
coordinator rechecked141 archive files and all3,840 complete benchmark output
occurrences against the reviewed original/candidate pairs. Supported promotion
created main6639f523; strict local publication created target356799762765. The
exact target public check, numerical gate and corrupt control passed. Public
full40 benchmark and identified answer review are pending under the original
12:43:22Z hard end. No new source trial or campaign restart is permitted.

See [the stage report](QWEN-STAGE01.md) for the independent0.712241% source gain,
descriptive SGLang gap, unsuccessful trials and remaining search obligations.

## Public delivery failure preserved — 2026-10-09 09:42 UTC

The sole public benchmark stopped at09:36:36Z after30 completed arms. Arm30
finished its32 HTTP and16 native outputs, then server cleanup returned-9. All103
sealed artifacts and1,488 output occurrences are retained and audited. Check,
numerical gate and corrupt control passed, but full40/public inference and
hardware qualification did not complete. Public status is unverified_here.

The unchanged adapter's0.4-second grace can produce the same-9 exit in a
CPU-only delayed-cleanup probe; this is not a proved actual MLX cause. No model
process remains and the Metal lock is free. The public-delivery direction is
blocked through the supported CLI with an evidence-backed repair/reopen condition.
The source-qualified main promotion and accepted0.712241% gain remain recorded
separately. Do not restart the terminal campaign, retry this target, or treat the
remaining clock as permission to alter the judge. See [the stage report](QWEN-STAGE01.md).


## Reviewed lifecycle repair and distinct publication — 2026-10-09 10:10 UTC

The [reviewed replan](../../campaigns/qwen3-m4-extreme-20261009-s01/preparation/PUBLIC-RETIREMENT-REPAIR-REPLAN.md)
addresses the missing normal retirement transition. Infrastructure repair97a57d0d
passed independent source/authority review,40 adapter tests,107 delivery tests,
10 lease tests and smoke. All21 runtime/overlay paths remain byte-identical.
New local targetf09c886f4fc9e208b05ccc639ea389e0f349cbe9 uses toolpinf93d4fcd;
its single full qualification is active under the unchanged12:43:22Z hard end.
Old target356799 and all failed artifacts remain failed and retained. No manager
restart, source optimization, runtime promotion or task-counter change occurred.
Hardware qualification is pending collection and identified full-answer review.


## Qualified public delivery and stage closeout — 2026-10-09 10:20:44UTC

Exact local targetf09c886f4fc9e208b05ccc639ea389e0f349cbe9 is hardware_qualified.
The repaired adapter passed one full40 collection, all1,920 output joins and
identified review of all16 complete unchanged original/public answer pairs.
Numerical gate220/222 and corrupt control0/222 pass; source/manifest, resources,
Git note and public run.py status agree. Coordinator audit:
campaigns/qwen3-m4-extreme-20261009-s01/preparation/PUBLIC-REPAIRED-DELIVERY-AUDIT.json. Old target356799 and its failed
collection remain immutable. Public214.420196ms is same-source descriptive
measurement, not an additional speed gain or SGLang comparison.

Only delivery closes:11/18 directions and83/107 memory associations closed,
seven source directions and24 associations unresolved. The12-task source budget
is exhausted and search remains stopped_incomplete, not scientific saturation.
All model work has ended before the unchanged12:43:22Z hard end. No automatic
next stage or manager restart; wait for new user authority. Existing107 recipes
and archives remain managed; the padded-M1 transfer/INDEX now record this exact
qualified delivery while preserving its limited native-arithmetic scope.

## New owner-authorized eight-hour stage — 2026-10-09 15:16:22UTC

The owner requested another8hours of engine optimization. New campaign
`qwen3-m4-engine-8h-20261009-s02` pins trusted main d7706768, including qualified
async-prefix runtime and the new engine-design/hillclimb planning feedback.
Hard end23:16:22Z, source cutoff21:16:22Z, maximum3 workers/16 attempts, one Metal
measurement lock. Stage01 and its results remain terminal and unchanged.
The stage02 OBJECTIVE, CLOCK and preparation/BOOTSTRAP.json record this new
authority and CPU source/corpus/checkpoint/environment verification. Initial
direction is current-seed calibration and causal consumer/observer diagnosis;
no new gain or saturation is claimed. Live launch evidence follows there.
