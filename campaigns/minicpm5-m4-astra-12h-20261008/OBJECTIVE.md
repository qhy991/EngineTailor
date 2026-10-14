# MiniCPM5 + DSpark / M4 / Astra xhigh / twelve-hour performance campaign

## Owner authority, execution and time

The human explicitly instructed: “继续启动优化吧，都使用astra进行优化，先继续优化MiniCPM+Dspark”,
then selected “12 小时” for this round including acceptance. Manager, bounded
workers and any independent review agents all use gpt-6-astra, xhigh. Fast tier
remains disabled. Deterministic supervisor has no model. Performance is FIRST.
Qwen and all previous campaigns stay held; only this lane owns M4 work.

This is a new bounded campaign of the identical MiniCPM experiment, preserving
all old clocks, immutable tasks, failures and raw measurements. Fixed UTC window:
start 2026-10-08T00:51:03Z, source cutoff 2026-10-08T10:51:03Z, hard end 2026-10-08T12:51:03Z.
Twelve elapsed hours INCLUDE preparation, resource waits, all tests and cleanup;
last two hours reserved for independent qualification and final archive/delivery.
Use supported bind-original-window, never reset the clock. At most24 tasks,
one active worker, normally120–150min for a full source trial,180min hard cap,
always clipped to the remaining window. Prior20min timeout must not be repeated.
Budget independent40 (~37min observed) and real semantic/control/review overhead.

## Exact unchanged target

Target minicpm5-2b-m4-bf16-agent-v1. openbmb/MiniCPM5-2B revision
f97400052a43d642bbc6e9975e2397e3ae6a6b52 and official BF16 drafter
114a20fdbf53220712c7fbdd7dccddbf1dedebb4. Apple M4/16GiB, MLX0.31.2,
MLX-LM0.31.3, pinned existing venv; BF16, batch1, ctx4096/output256,
agent-suite.json16 bilingual real requests, native greedy nonthinking template,
normal EOS and fresh KV. Seed trusted-main df22b0b8cf10bd820643a0b5325a33b53b99b32b.
Primary manual DSpark ON; keep default OFF and both OFF/ON regression checks.
This owner request does not change default-ON admission or model precision.

## Start from actual completed work

Read prior campaign campaigns/minicpm5-m4-performance-12h-20261007 and
runs/minicpm-perf-msl-query-norm-rope/RESULT.md. Its exact candidate
025aa56a345c4211582236448d848a57a711f55a (parent df22) changes only dspark.py:
query RMSNorm128 plus native-order RoPE in one MSL kernel. Primitive checks were
exact; local native196.0835→176.854us and compiled173.6665→161.3125us are
exploratory ONLY. Full source numerical/control and worker/independent40 were
not run before timeout. Neither an E2E rejection nor a qualified gain occurred.

FIRST priority: audit the archived candidate/diff/semantic/source hashes,
restore that exact implementation ONLY into a newly registered bounded task
from this campaign's immutable integration tip, then run complete source-bound
numerical/control/semantic and worker40 plus independent40. Do not integrate it
straight into campaign/main, silently relabel old FAIL, or rewrite old contracts.
The user-authorized fresh budget satisfies the archived reopen trigger. Use a
new slug and record the causal reopen; avoid designing another kernel before
finishing the promising existing candidate's evidence unless a concrete defect
is found. A new source commit requires new source-bound output review.

The previous worker40 and separate independent40 v2 A/A both passed, source df22,
1280 occurrences each. Independent evidence:
calibration/telemetry-v2-independent-20261007/ROOT-INDEPENDENT-REVIEW.json and aa.json
inside prior campaign; receipt ce25a749960f8976e919d12371ec4300c3a906a1ff96279c27e08ed9d6072736.
Revalidate exact producer/source/hardware/environment/frozen-suite bindings;
record lawful measured floor transfer with supported record-floor/advance-phase.
Do NOT rerun those complete calibrations solely because a new manager/campaign
was created. If an actual material mismatch invalidates reuse, cite it and run
one prospectively bounded replacement. Prior Qwen A/A failure is unrelated.

Preserve existing frozen OFF originals and ON outputs. Validate adoption for
this same source/model/workload with complete provenance; never overwrite or
progressively replace original answers. Existing qualified source is not fresh
candidate qualification. Reuse the generic reviewed ecosystem intake by exact
hash after target/version review; focused online updates only when relevant.
Transfer exact-source recipe dispositions and headroom through supported APIs,
not repeated whole-library reading. Every unresolved common direction remains
open; do not pretend the portfolio is saturated.

## Performance acceptance and next directions

Use registered gate_performance_gain --selection=on through trusted runner,
which injects runtime-worktree; do not add unregistered flags to TASK gate_command.
One canonical worker gate draw includes quality; avoid duplicating it with a
second benchmark. Primary equal-category geometric mean full-request INTERNAL
latency, ten alternating ABBA/BAAB quartets,40 complete arms, all16 warm and16
measured requests per arm. Candidate/base ratio<1 AND one-sided95% t upper<1,
df9; every case median<=1.03; aggregate available internalTTFT/proxyTPOT<=1.03.
Separate full independent40 on the SAME immutable source pair is mandatory.
No effect-size floor;5% is only the optional major-WIN label. No trimming,
favorable unchanged redraw, shortened answers, changed precision or cached output.
Keep teacher forcing>=98% overall/EN/ZH for OFF/T1/block, all22 DSpark state edges,
corrupt control, full32 canonical OFF/ON answers and all1280 actual occurrence
reviews with exact candidate and raw evidence binding. Uncertain/regressed or
unreviewed output blocks admission. Primitive gain is never model gain.

After a terminal verified result, immediately replan and dispatch the next
measured legal direction while budget remains. Prioritize bottlenecks actually
remaining in proposal/verification: graph/host scheduling, sibling projections,
native dispatch, and state/KV ownership; use MSL where measurement warrants.
Inspect local, block and full-step compilation separately. Do not repeat
unchanged row-grid, norm-padding, tap-reuse or whole-drafter compilation rejects.
Do not wait on the human for ordinary implementation or next-task choices.
If a direction or measurement fails, preserve the failure, diagnose within a
bounded task or move to another legal measured direction; three STOPs require
supported evidence-backed replan. Never claim a failed gate is PASS.

## Operational constraints and closeout

Use exactly one common Metal lock:
/Users/haiyan-mini/.cache/enginetailor/metal-measure.lock.
Confirm current processes/lock once before heavy work, not a zero-swap quiet test.
No overlapping M4 models/services/heavy builds; no model resident between jobs.
Whole-host paging increases are telemetry only; retain valid monotonic counters,
actual16GiB allocator cap and OOM/timeout cleanup. No arbitrary pressure veto.

Use pinned /Users/haiyan-mini/Agent4Kernel/enginetailor-mac-venv Python,
PYTHONNOUSERSITE=1 and PYTHONSAFEPATH=1 or -P for absolute controller scripts;
prior local profile.py shadowing caused a false AutoTokenizer import failure.
No package upgrades/installations, checkpoint downloads or unrelated app closure.
Use local retained upstream MSL sources and Metal KernelWiki as appropriate;
network reads are bounded, not multi-minute unattended curl without timeout.

Manager plans, isolated task workers implement, supervisor independently verifies,
archives and integrates; no runtime changes on main. Small necessary controller
repairs are authorized through separate author/reviewer and regression tests,
not oracle/statistical changes or optional architecture projects. Maintain native
tracked Goals and durable campaign start loop; supervisor alone is not progress.
Write compact checkpoints with actual running task, completed work and blockers.
If an approval is truly necessary, surface exact evidence promptly rather than
silently abandoning the entire remaining budget.

Do not rerun SGLang/llama suites. Refresh EngineTailor only after accepted changes
and label internal versus HTTP metrics distinctly; keep historical comparison
precision/date boundaries explicit. Final exact-tip read-only qualification is
mandatory before promotion and target delivery; unqualified/incomplete work
stays archived and reported honestly. Stop by the fixed hard end without extension.
