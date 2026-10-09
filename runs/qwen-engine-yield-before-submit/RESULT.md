---
slug: qwen-engine-yield-before-submit
verdict: STOP
gate: FAIL
default_on: false
win_bar_met: false
strategic_merge: false
regressions: production verification incomplete after observer assertion failure; no established runtime regression
metric_name: equal_category_geomean_complete_answer_e2e_ms
metric_direction: lower
metric_level: L2
cell: qwen3-06b-m4-bf16-realqa-v1
gate_module: enginetailor.models.mlx.gate_realqa
precision: bf16
recipe_outcomes: decode-retirement-overlap-device-feedback=NOT_APPLICABLE;prestage-across-the-guard-drain=NOT_APPLICABLE;native-fragment-reachability-gates-fuse=HELD
direction_id: qwen-engine-device-feedback
direction_outcome: PARKED
direction_reason_code: IMPLEMENTATION_BLOCKED
direction_reason: Native40 nominates the sole form, but the production full-state observer fails an invalid historical-object-ID ownership assertion; complete production correctness and all source gain draws remain unverified, so source is restored without repair or recollection.
direction_evidence: RESULT.md,runs/qwen-engine-yield-before-submit/native-audit.json,runs/qwen-engine-yield-before-submit/source-stop.json,runs/qwen-engine-yield-before-submit/production-check.log,runs/qwen-engine-yield-before-submit/FINAL-AUDIT.json
direction_reopen_trigger: A separately authorized task with a prospectively reviewed ownership observer using live identity or scoped submission events, a fresh complete production verification and all registered source draws; no retry or acceptance claim in this task.
summary: STOP after native nomination and incomplete production validation; native completion improves1.857884percent with all guards passing, but source gain authority is absent and HEAD remains the exact dispatch base.
---

The task ends STOP, without source admission. HEAD is still dispatch base
`d77067686dc74e8a7481c1455f15aabdab9e5021`. The sole prototype passed its full
correctness and native40 nomination. Its one production translation reached an
ownership assertion failure in the new production observer. I preserved that
failure and the complete attempted source, restored only my three source
changes, and did not repair or recollect the form. No source commit or no-op
commit was made. RESULT.md and every runs/** artifact remain uncommitted.

The compiled v2 contract has no legacy ambiguity. Its primary metric is
complete-answer HTTP E2E, lower is better, with ten alternating paired quartets
per full40 draw. The native results below are nomination evidence only; there
is no registered HTTP metric_before/metric_after or GATE PASS.

The controller starts the65-minute budget at18:18:38Z and pins the deadline to
2026-10-09T19:23:38Z. The shell marker is five seconds later; I used the earlier
controller time. Native40 completed before18:28Z, and its complete audit was
recorded18:33:33Z, both before the20-minute cutoff18:38:38Z. No clock or
acceptance set was extended or shortened. The supported handoff command and
supervisor observation are retained separately; readiness is established only
by actual HANDOFF READY output.

## Evidence and sole hypothesis

I read the compiled contract, TASK, PHILOSOPHY, ARCHITECTURE, the registered
recipes and relevant EXPERIENCE, the profiling/acceptance guidance, the manager
REPLAN-AFTER-DECODE-ONLY.md and DECODE-ONLY-TERMINAL-AUDIT.json, and the prior
archived prototype, checker, analysis and failures.

The suspected bottleneck is host construction/submission around scalar
retirement on the actual selected LazyPrefillSession path. The prior form had
completion ratio0.989708490 and upper0.992749580, TTFT0.995148304, but failing
TPOT1.065095120. Its first decode arrival gaps grew from15.18-16.65ms to
23.76-24.83ms while EOS gaps fell from15.04-15.79ms to6.66-6.79ms. These are
delivery intervals, not physical GPU busy time, kernel shares, traffic, or
additive removable latency. CUDA profiling and vendor probes do not apply to
this pinned Apple M4 lane.

The falsifiable claim was that yielding the already-retired current integer
before submitting its retained successor on consumer resume would preserve
stable native completion gain and satisfy every TTFT/TPOT/case guard. The
complete native screen supports that bounded claim. HTTP benefit remains
unmeasured; delayed submission can lose overlap with detokenization and flush.

DESIGN.md compares this form with the rejected submit-before-yield form,
first-token-protected execution lookahead with unnecessary terminal execution,
and synchronous device feedback without measured conversion-only headroom.
Only the authorized new form was implemented. Prior samples were not pooled.
All prior prototype bytes remain beside the new diagnostic. Its frozen SHA256
is `ad140a2aa3da70c00a87fd8ec8c8cd5c6f895b630e141233835e5547b3d2d01e`.

## Prototype correctness and ownership

The actual selected Session, installed model and cache implementation were
reused. No copied forward, alternative state class, precision change, smaller
KV, batching, content/position selector or installed-package mutation was used.
Native prefill_top1 and its root-release boundary precede the first yield.
Later current/successor logits, predictions and full cache roots stay separate;
current delivery precedes successor submission. Every exit drains submitted
work and discards unsubmitted successors.

- All16 real reference trajectories and222 consumed positions compare actual
  predicted IDs, full151936 logits, all56 full-capacity/populated K/V arrays,
  shapes, dtypes, offsets and positions. All12,654 array comparisons are exact.
- The auxiliary160-step teacher trajectory adds9,120 exact array comparisons.
  Teacher IDs drive inputs only; actual predictions remain the outputs.
- Trusted-reference agreement is220/222 overall,108/109 Chinese and112/113
  English, each above98percent and unchanged from the selected base.
- All16 complete natural original/base/prototype answer sets preserve text,
  raw IDs and EOS. I read every complete answer and recorded case-specific
  decisions in prototype-answer-review.json. Existing wrong houses, stations,
  names, false-premise compliance and unsupported breakfast claims remain
  original errors, with no introduced regression.
- Ten probes cover normal EOS, clearly auxiliary first-token EOS, max1,
  max160, one-token prefix, independent fresh sessions, first/later early
  close, first/later consumer exception and failure after current submission.
- FINAL-AUDIT.json rechecks527 later submissions following their exact yield
  and resume, and two unresumed later yields with no successor submission.
  These are logical API observations, not GPU tracing.

Full equality/hash records remain in correctness-yield_before_submit/state.jsonl
and max160-state.jsonl. Correctness peak allocation was1,351,767,272bytes.

## Complete fixed native40

The one frozen study has40 arms in ten alternating ABBA/BAAB quartets, with
16 ordered warm requests then16 measured requests per arm, one model lifetime
and fresh KV per request. A consumes trusted bench_realqa.selected_stream;
B consumes the frozen prototype. Primary timing contains no state hashing or
enabled observer/event hooks. All1280 outputs, arrival times, complete request
latencies including EOS/close, TTFT, TPOT, close tails, allocator peaks,
preparation and host swap telemetry are retained. No trimming, redraw,
retuning, early effect decision or post-data source tuning occurred.

| Observation | Result | Fixed rule |
|---|---:|---|
| Native equal-category completion, A to B | 214.162856072885 to210.183958971468ms | Diagnostic gain1.857884percent |
| Paired candidate/base ratio | 0.981421161567 | Pass <1 |
| One-sided95percent Student-t upper, df9 | 0.985013750552 | Pass <1 |
| Worst case median quartet ratio | 0.994218995347 | Pass <=1.03 |
| Aggregate TTFT ratio | 0.990893704020 | Pass <=1.03 |
| Aggregate TPOT ratio | 0.973466605209 | Pass <=1.03 |
| Full output joins | 1280/1280 | All match frozen originals |
| Maximum allocator peak | 1,351,636,200bytes | Pass <=16GiB |

study-yield_before_submit/receipt.json binds the full draw. native-audit.json
recomputes category/quartet ratios, Student-t upper and case medians, checks
every output, all21,774 array comparisons and provenance. Native nomination
does not admit source.

## Production attempt and stopping reason

After nomination, I translated the schedule into the three allowed files.
The translation removes only diagnostic observers, event recording and
injected-failure hooks, retaining the compute, root ownership, yield/resume and
drain order. It selected the stream for fusion with an explicit native Session
rollback. The helper and rollback have VERDICT docstrings. Smoke and13 focused
decode/prefill lifecycle tests passed.

The production checker then stopped in its first real trajectory at its
historical-ID assertion, after228 exact array comparisons covering four
positions. It stored only integers from id(array) in an accumulating submission
history, then tested a new successor's integer ID against that entire history.
Released objects can have their IDs reused. A separate CPU-only demonstration
in source-stop.json proves this observer method is invalid; it does not prove
which historical object caused this particular failure. No runtime corruption
is established, and no complete production verification exists.

I did not reinterpret the partial check as a pass, repair the observer, rerun
the candidate, or begin acceptance timing. The requested complete production
trajectories, production160-step/state/probe checks and additional runner/
rollback lifetimes remain unverified. The13 CPU checks do not replace them.
The production script and partial data remain unchanged.

rejected-engine.py, rejected-decode_schedule.py and
rejected-test_m4_decode_schedule.py retain all attempted source bytes.
complete-rejected-source.patch is reconstructible against the exact base;
source-stop.json and production-freeze.json record the hashes. The latter was
written after the partial check, not prospectively before it. None of this is
an accepted candidate commit. Runtime source is exactly restored.

## Registered authorities and remaining requirements

Both fresh semantic collections use the exact trusted gate_semantic_realqa.py
adapter, worker hash
`b667f01dffec1d089149b4cb9769ca4924b1f99ec5e86b49813d7b64392d870e`,
runtime mlx-m4, fusion/fusion, frozen originaldf22b0b8cf10bd820643a0b5325a33b53b99b32b,
and the unchanged original-output directory. Accepted-base collection uses
supported baseline_worktree. I read all16 complete pairs in each collection;
both registered --check-review invocations print SEMANTIC REVIEW ACCEPTED.
These bind the restored unchanged source. They do not certify the abandoned
production translation; the prototype has its separate complete review.

The canonical self-locking worker benchmark ran exactly once without an outer
lock. The compiled benchmark_command ran exactly once under its registered
lock wrapper. Both exit1 before collection with
`gain needs a distinct committed descendant of exact task-base`. The exact
guardrail_command ran once, exited0 and printed CONTROL PASS. Corrupted Session
and selected_stream predictions both score0/222, with resource/cleanup
evidence. Exact argv, environment overrides, UTC times and exit codes are in
terminal-checks.json. No qualify-mode substitution or invented gate was used.

The canonical worker40, registered confirmation40 and supervisor independent40
are absent, including their required1920 complete output joins per draw.
Their fixed numerical, stability, case, TTFT/TPOT, semantic,16GiB, provenance
and cleanup requirements remain intact and unsatisfied for production. There
is no GATE PASS, ENABLE, WIN, source gain or source admission.

The pinned shared venv, MLX0.31.2/MLX-LM0.31.3, SDK15.4, model snapshot,
PYTHONSAFEPATH=1, PYTHONNOUSERSITE=1 and task-root CPU imports were retained.
All model jobs held metal-measure.lock exactly once; semantic and canonical
commands used their own supported locks. The CUDA lease variable stayed0 and
no CUDA work or vendor probe ran. Before/after provenance verifies runtime,
trusted producers, package versions and selected package sources, all checkpoint
files, suite, inputs/settings and original artifact identities. No install,
upgrade, uninstall or site-packages edit occurred. All owned model jobs have
ended. Oracle guard and smoke pass after restoration. FINAL-AUDIT.json binds
150 artifacts and verifies the exact compiled contract/deadline and clean base.

## Recipe outcomes and reopening

decode-retirement-overlap-device-feedback and prestage-across-the-guard-drain
are NOT_APPLICABLE as direct transfer claims: their CUDA/B16/GIL or occupied-GPU
premises and numeric savings were not established here. They informed the
device-feedback and relative-placement hypothesis, whose native result is
reported separately. native-fragment-reachability-gates-fuse HELD as selected
consumer discipline: actual LazyPrefillSession class/MRO and source bindings
were checked rather than assigning an unselected fragment's cost to the target.

No runtime recipe is committed. The stopping cause is incomplete verification,
not a measured physical ceiling or an established new cross-target mechanism.
Reopening requires a separately authorized task with a prospectively reviewed
ownership observer and the full original source acceptance sets. This task
does not redraw, weaken a guard, or claim the optimization frontier is closed.

TASK-DONE qwen-engine-yield-before-submit
