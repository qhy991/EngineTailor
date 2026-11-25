# OWNER AUTHORIZATION — 24 h Stage 3 of inkling2-native-m5ultra (MTP on, from the Stage-2 tip)

**Owner direction (chat, 2026-11-25 ~08:40Z):** *"stage2已经结束了，现在通过profiling分析还有很大的优化空间，请你结束现在的任务，重新启动一个新的，现在manager也关闭，重新按流程启动，基于现在的最优结果，mtp开启的情况下继续优化"*

That is: Stage 2 is over, and profiling shows large headroom left. End the current task, close the manager, and start a
new stage through the normal process. It starts from the current best result and keeps optimizing with MTP on.

## Authorized

- **Continuation.** One owner-authorized continuation stage `stage3-mtp-decode` through `campaign continue`, with
  **`additional_wall_hours: 24`** and at least 120 min of final reserve.
- **Starting source.** Stage-2 tip `e02a1307`, qualified by `native-final-qualification-s2d`: judge trial 40 ADMITTED at
  432.18 s, −39.85% vs oMLX MTP-on 718.53 s, verify green, archived.
- **Scope.** MTP on (DSpark depth 2 default), decode-verify GPU kernel efficiency, in the priced order of
  `successor-draft/SUCCESSOR-PLAN.md`:
  1. a named-kernel capture first;
  2. the verify expert path, fused per visit;
  3. dense multirow gemv;
  4. pipelining the `build` window;
  5. e100k verify attention;
  6. an MTP depth re-sweep.

  The exclusions listed there carry forward.
- **Workers.** Exactly one Metal worker. Worker flows follow `OWNER-NOTE-20261124T0940-stage2-worker-flows.md`.
- **Infrastructure.** Under the 0716 delegation, item 4, the manager may fix:
  - the judge arm sequencing that voided trials 37 and 39;
  - the hmz worker cleanup race;
  - xctrace access for workers.

  Each fix gets tests and is recorded in PLAN.md.
- **Closure.** The manager owns this stage's closure, without waiting for the owner:
  - exact-tip final qualification inside the reserve;
  - `promote-target --dry-run`;
  - frontier synthesis;
  - `stop-early` when nothing more fits;
  - a successor draft.

## Counter correction (owner-reopen before continuation)

Stage 2 ended with `consecutive_stops = 3`. That streak is `native-final-qualification-s2c`,
`native-final-qualification-s2d` and `native-stage2-timeline-a`. All three are read-only `measurement` /
`archive_only` tasks, and none is a scientific STOP of an optimization attempt. The last source change before them,
`native-verify-attention-exact-confirm`, merged as ENABLE.

`continuation.validate_plan` refuses any streak at the cap. So the owner corrects `consecutive_stops` from 3 to 0 through
the audited `owner-reopen`, and then ends Stage 2 again with `stop-early`. The task counters
(dispatched 30, wins 3, enables 7, stops 13) and the cumulative `max_tasks = 40` are not changed. Stage 3 has at most 10
dispatches; plan for them.

## Not authorized

- A real `promote-target` / `publish-target` / `qualify-target` to `main`.
- Changes to oracle or gate acceptance semantics.
- Edits to immutable dispatched contracts.
