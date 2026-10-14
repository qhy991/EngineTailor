---
slug: qwen-engine-decode-only-schedule
verdict: STOP
gate: FAIL
default_on: false
win_bar_met: false
strategic_merge: false
regressions: native TPOT ratio 1.065095120015 exceeds registered 1.03 guard
metric_name: equal_category_geomean_complete_answer_e2e_ms
metric_direction: lower
metric_level: L2
cell: qwen3-06b-m4-bf16-realqa-v1
gate_module: enginetailor.models.mlx.gate_realqa
precision: bf16
recipe_outcomes: decode-retirement-overlap-device-feedback=DID_NOT_HOLD;prestage-across-the-guard-drain=DID_NOT_HOLD;native-fragment-reachability-gates-fuse=HELD
direction_id: qwen-engine-device-feedback
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: The sole frozen decode-only form passes complete state and output checks but its native40 TPOT ratio1.065095120015 fails the fixed1.03 guard, so production expansion is forbidden.
direction_evidence: RESULT.md,runs/qwen-engine-decode-only-schedule/native-audit.json,runs/qwen-engine-decode-only-schedule/study-decode_only/receipt.json
direction_reopen_trigger: A separately authorized changed schedule with measured token-arrival attribution and its own complete prospectively registered guard-passing screen; no unchanged redraw or relaxed guard.
summary: STOP after complete native40; completion improves1.029151percent but TPOT regresses6.509512percent; production remains at dispatch base and gain admission is absent.
---

The sole frozen prototype is rejected. HEAD remains the exact dispatch base
`d77067686dc74e8a7481c1455f15aabdab9e5021`. No runtime, tests, recipes, oracle,
gate, installed package, original corpus, task contract or environment was
changed. No source commit was manufactured. All new evidence is under
`runs/qwen-engine-decode-only-schedule/`, untracked; this report is uncommitted.

The full native screen completed before 18:00Z, before the first 20-minute
cutoff and dispatch-pinned deadline 2026-10-09T19:00:46Z. The prototype freeze
used `.task-started` 17:45:50Z to state 18:05:50Z. The controller's worker_budget
starts 17:45:46Z, making the stricter cutoff 18:05:46Z. The completed draw
satisfies both. No deadline or acceptance set was extended or shortened.

The machine contract is v2 with no legacy warnings. Its primary metric is
complete-answer HTTP E2E, lower is better, ten paired quartets. The measurements
below are the required native nomination screen. No registered HTTP gain or
metric_before/metric_after is claimed in front matter.

## Evidence and hypothesis

I read PHILOSOPHY, ARCHITECTURE, the compiled contract, TASK, the three declared
recipes, relevant EXPERIENCE entries, the profiling/design/acceptance skills,
both manager selected-schedule audits and DECODE-ONLY-SCHEDULE-OPTIONS.md.
The prior graph-only native result 212.539195 to 210.788888 ms had TTFT ratio
1.194176643 and remained rejected. Prior execution had completion ratio
1.038813918 and also failed. Neither study was pooled or reused as samples.
The archived observer's 211 calls and 583.549 ms construction bypassed the
selected consumer and gives no removable-cost estimate.

The suspected bottleneck is host graph construction around scalar retirement
on the actual selected LazyPrefillSession path. Physical GPU busy/idle, kernel
shares, copies and traffic remain unknown. CUDA Qwen3-4B profilers and vendor
probes do not describe this Apple M4 lane. The falsifiable claim was that native
prefill_top1 plus first yield before any successor would preserve TTFT while
later graph construction overlap retained stable completion gain and every
guard. TPOT falsifies that full claim.

`DESIGN.md` compares the chosen form with first-token-protected execution
lookahead, which retains terminal execution/drain cost, and synchronous device
feedback, which preserves waits without measured conversion-only headroom.
Only the authorized graph-only later-decode form was implemented, in the
uncommitted `diagnostic.py`. It reuses installed MLX 0.31.2/MLX-LM 0.31.3 and
the actual selected session/model/cache. Its exact frozen source hash is
`8a21141cb1d01d4548aa8031cb5970cf8e92f514910974970503803cfc44197d`.
The prototype VERDICT records diagnostic-only status. No frozen bytes changed
after correctness or measurement. The final rejection is bound by this report
and `native-audit.json`.

## Correctness and ownership

- All 16 real reference trajectories and 222 consumed positions compared actual
  predicted IDs, full 151936 logits, all 56 full-capacity and populated K/V
  arrays, shapes, dtypes, offsets and positions against separate selected
  sessions. All 12,654 array comparisons were exact.
- The auxiliary 160-step teacher trajectory added 9,120 exact full-array
  comparisons. Supplied teacher IDs were inputs only, never returned outputs.
- Trusted reference agreement stayed 220/222 overall, 108/109 Chinese and
  112/113 English, all above 98%.
- All 16 complete natural base/prototype answers, raw IDs/text and EOS matched
  the frozen originals. `prototype-answer-review.json` records my named review
  and case-specific reasons. Original wrong houses, names, stations,
  false-premise answers and unsupported English breakfast claims remain
  original errors, without introduced regression.
- Ten probes covered normal EOS, first-token EOS, max1, one-token prefix,
  max160, first/later early close, first/later consumer exceptions and
  construction failure after current work submission. Fresh independent
  sessions were checked throughout. Every finalizer drained before release.
- Logical events assert one original prefill_top1 call, native prefix-root
  release and no successor before first yield. First-token EOS, max1 and first
  early close have no decode successor. These are API observations, not GPU tracing.

Full state hashes/equality records are in `correctness-decode_only/state.jsonl`
and `max160-state.jsonl`. Correctness peak was 1,351,750,888 bytes. No failed
form was repaired or retried.

## Complete fixed native40

All 40 arms completed in ten alternating ABBA/BAAB quartets. Each retained 16
ordered warm and 16 ordered measured requests, one model lifetime and fresh KV.
A consumed trusted bench_realqa.selected_stream; B consumed the frozen
prototype. Primary timing had no state hashes or enabled observer/event hooks.
Token arrivals, TTFT, TPOT, completion, close tails, natural EOS, allocator
peaks, preparation and host swap telemetry are retained. No trimming, pooling,
optional stopping, retuning or redraw occurred.

| Observation | Result | Registered decision |
|---|---:|---|
| Native equal-category completion, A to B | 212.507206082816 to 210.320186076866 ms | Descriptive native gain 1.029151% |
| Paired candidate/base ratio | 0.989708490144 | Pass <1 |
| One-sided95% Student-t upper, df9 | 0.992749579953 | Pass <1 |
| Worst case median quartet ratio | 1.001841845735 | Pass <=1.03 |
| Aggregate TTFT ratio | 0.995148304009 | Pass <=1.03 |
| Aggregate TPOT ratio | 1.065095120015 | FAIL <=1.03 |
| Full output joins | 1280/1280 | All match frozen originals |
| Maximum allocator peak | 1,351,636,200 bytes | Pass <=16GiB |

`study-decode_only/receipt.json` binds every raw arm and summary.
`native-audit.json` separately recomputes category/quartet ratios and case
medians, rehashes the receipt, joins all 1280 outputs, verifies all 21,774 array
comparisons, validates first-boundary/cleanup events and checks provenance.
Token-arrival boundaries differ with successor placement; physical causality
for TPOT is unproven. It cannot be subtracted from E2E or excused by the positive
completion estimate.

## Remaining registered authorities

The pinned environment used the shared venv, SDK15.4, provided snapshot,
PYTHONSAFEPATH=1, PYTHONNOUSERSITE=1 and task-root CPU imports. Every model job
held metal-measure.lock exactly once. No model service remains between jobs.
Before/after checks retained source, trusted producers, selected installed
package sources/versions, every checkpoint file, suite and original artifacts.
No install, uninstall, upgrade or site-packages mutation occurred.

Both `semantic/` and `realqa/base-semantic/` were freshly collected through the
trusted semantic tool against original `df22b0b8cf10bd820643a0b5325a33b53b99b32b`,
fusion/fusion and the same original-output directory. The latter used supported
baseline_worktree. I read every complete pair in both, recording case-specific
judgments. Both trusted --check-review checks print SEMANTIC REVIEW ACCEPTED.
These bind unchanged dispatch source; the separate prototype review binds the
rejected diagnostic.

The exact canonical self-locking worker benchmark and registered gain gate
were each invoked once. Both exit 1 before collection with
`gain needs a distinct committed descendant of exact task-base`. Failed
nomination forbids source expansion. No qualify mode was substituted, green
gate invented or no-op commit made. The exact registered negative-control
command ran once and printed CONTROL PASS; corrupted Session and
selected_stream predictions both scored 0/222 with resource/cleanup evidence.
Exact commands and statuses are in `terminal-checks.json`, with complete logs
in `canonical.log`, `registered-gate.log` and `negative-control.log`.

The source-pair worker40, registered confirmation40 and supervisor independent40,
including all required 1920 output joins per draw, are absent. Native40 cannot
replace them. There is no GATE PASS, source admission, ENABLE or WIN. Production
helper, default selection, rollback wiring and focused production tests were
not created after nomination failed.

Smoke passed before work, after prototype preparation, before timing and after
timing. Oracle guard passed before and after; no tracked diff exists. The
handoff command and supervisor observation are retained separately in this
run. Handoff readiness must not be inferred from this report marker.

The supported command `python -m orchestrate.campaign.worker_handoff --slug
qwen-engine-decode-only-schedule` exited 1 with `HANDOFF BLOCKED: worker branch
has no commit after .task-base`. This is a terminal STOP protocol conflict:
TASK forbids production edits after this failed screen and forbids a no-op
commit, while the unchanged handoff implementation requires a commit for every
candidate task before considering its verdict. The worker's declared source
scope excludes handoff infrastructure. I preserved the source and reported the
block instead of manufacturing a commit or changing the judge/contract. A
supported controller-side unchanged-source STOP handoff is needed. No TUI
completion marker or HANDOFF READY claim has been issued.

## Recipe outcomes and reopening

`decode-retirement-overlap-device-feedback=DID_NOT_HOLD`: device feedback
informed the sole form, but its complete native guards failed. CUDA/B16/GIL and
physical idle-gap premises do not transfer here.

`prestage-across-the-guard-drain=DID_NOT_HOLD`: moving later construction before
retirement preserved state and reduced completion but failed TPOT. Its original
numeric saving and occupied-GPU premise remain unproven on this target.

`native-fragment-reachability-gates-fuse=HELD`: actual selected consumer,
class/MRO, native first-token method and consumed state boundaries were verified.
An unselected fragment was not treated as authority.

No new recipe is committed. This result establishes the frozen form's rejection
without a new proven physical mechanism. Reopening needs a separately identified
changed schedule, measured attribution and a newly registered complete screen.
This task cannot redraw or relax TPOT.

TASK-DONE qwen-engine-decode-only-schedule
