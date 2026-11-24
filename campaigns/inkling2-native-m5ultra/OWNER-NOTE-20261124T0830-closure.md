# OWNER NOTE — close the campaign properly before 10:31Z; the closure is the manager's

**Owner direction (chat, 2026-11-24 ~08:30Z):** *"同意"* — to the observer's proposal that the manager run the
closure itself instead of idling to the wall. Same authority as the earlier owner notes: decide and act, do not park on
an escalation, except for the one item marked "not delegated" below.

## Why this note

The 08:20Z closure decision (no further optimization dispatch, end `stopped_incomplete`, MTP stage 2 left eligible) is
correct and stands. But it leaves the result **unpromotable**: `promote-target` requires a read-only `measurement` task
with `integration_policy: archive_only`, full pinned workload coverage, started from the exact current integration tip,
independently verified green and archived (`orchestrate/campaign/promotion.py:_qualification_task`). After the campaign
turns terminal no task can be dispatched, so this must happen inside the window, which has about 2 h left.

## Delegated — do now

1. **Final exact-tip qualification.** Dispatch one read-only measurement task at the tip `7a64f9e3` (`change_class:
   measurement`, `integration_policy: archive_only`, full workload coverage = one full native-judge trial). Set
   `worker_wall_minutes` so that the worker, the independent verify, the archive and one supervisor poll all fit before
   10:31:29Z. It also serves as a repeat of trial 17 and should say whether trial 18's +1.8..+3.5% TTFT on a
   byte-identical prefill was host drift. If it cannot fit, record why in PLAN.md rather than starting it.
2. **Promotion dry-run only.** If the qualification is green and archived, run
   `campaign promote-target --name inkling2-native-m5ultra --qualification-task <slug> --dry-run` and record its output.
3. **Successor draft.** Draft (do not apply, do not run `campaign continue`) the continuation spec for the next stage
   from the qualified tip: `native-mtp-stage2` first; then the fewer-costlier-primitive cuts and decode capture/replay
   from `evidence/FRONTIER-SYNTHESIS.md`. Include a closure reserve (final qualification + delivery) in its budget.
4. **Closure report** in PLAN.md: qualification verdict, dry-run result, the successor draft's path, and anything the
   owner must decide.

## Not delegated

- The real `promote-target` / `publish-target` / `qualify-target` (promotion of target source to `main`). Stop at the
  dry-run; the owner decides after reading the closure report.
- No change to oracle or gate acceptance semantics, no edit to an immutable dispatched contract (unchanged).
