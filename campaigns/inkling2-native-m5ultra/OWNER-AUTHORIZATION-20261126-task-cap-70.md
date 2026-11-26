# OWNER AUTHORIZATION — raise `max_tasks` 60 → 70 inside Stage 4 of inkling2-native-m5ultra

**Owner direction (chat, 2026-11-26 ≈ 14:40Z), verbatim:**

> 。 【owner 授权 · 抬 max_tasks 60 → 70】 我批准把 `campaign_state.json` 的 `budget.max_tasks` 从 60 抬到 70；其余 budget 字段一律不变
> （max_wall_hours 24、max_parallel_workers 1、min_e2e_gain 0.05、max_consecutive_stops 3、auto_merge true），所有计数器保持不动
> （dispatched 56 / wins 6 / enables 14 / stops 26 / consecutive_stops 2）。请你在自己的锁下改这个字段，并照 stage4 那次的做法把这次授权
> 留在案上（新建 OWNER-AUTHORIZATION-20261126-task-cap-70.md，写清：谁授权、改了哪个字段、为什么、以及改后谁是约束）。理由：现在
> 56/60，按 Stage-4 实测速率 28.2 次/天，约 3.4 h 后（~18:02Z）就撞顶，比源码截止 23:02Z 早 5 小时；抬到 70 后任务数不再是约束，
> **约束变回窗口与源码截止**（源码截止前约 8.4 h，按现速率约还能跑 10 次）。我不改你定的顺序：T11（还剩约 1h45m，16:26Z 硬停）→ 盒子
> 空闲时两个 g17d 探针 → replan → 一个单元 → 储备里最终资格 + promote dry-run + closure。我只加预算，不指挥方向。一句提醒、不必回应：
> Stage-4 是 16 次派发换 4 次 ENABLE、−5.1%，之后连续三个空手，所以多出来的格子优先花在 attainable 表点名的类上，别再花在已被判 STOP
> 的缝上。改完请在回复里确认新的 budget.max_tasks 数值和有效剩余额度。

## Who, what, why, and what binds afterwards

- **Who authorized:** the campaign owner, in chat, 2026-11-26 ≈ 14:40Z (text above).
- **What changed:** exactly one field, `campaign_state.json` → `budget.max_tasks`, **60 → 70**. Applied by the campaign
  manager under the campaign's own state lock (`orchestrate.campaign.state.campaign_lock` + atomic `state.save`, the same
  lock the supervisor and dispatch use), with no worker or supervisor mutation in between.
- **Unchanged (verified before and after the write):**
  - other budget fields: `max_parallel_workers` 1, `max_wall_hours` 24.0, `min_e2e_gain` 0.05,
    `max_consecutive_stops` 3, `auto_merge` true;
  - counters: `dispatched` 56, `wins` 6, `enables` 14, `stops` 26, `consecutive_stops` 2;
  - the Stage-4 window (2026-11-26T01:02:00Z → 2026-11-27T01:02:00Z), the source cutoff (23:02:00Z), the 120 min final
    reserve, and the hash-bound `continuation-stage4/{spec,budget}.json` (neither file carries `max_tasks`; neither is
    touched).
- **Why:** at 56 of 60 and the Stage-4 measured rate of ≈ 28.2 dispatches per day, the cap would be hit ≈ 18:02Z, about
  5 h before the source cutoff — the task count, not the window, would end the stage. Stage 3 ended exactly that way
  (event 366 `budget_hit`, 10 h early).
- **What binds afterwards:** the **window and the source cutoff** (≈ 8.3 h of source time at the change; ≈ 10 dispatches at
  the current rate). 70 − 56 = **14** dispatches of headroom, of which one is reserved for the exact-tip final
  qualification. The cap is a ceiling, not a spend.
- **Not changed by this authorization:** the manager's sequence (T11 → the two g17d barrier probes when the box is idle →
  replan → one unit → final qualification + `promote-target --dry-run` + closure in the reserve), any acceptance rule, any
  dispatched contract. Promotion to `main` remains the owner's step.
- **Owner reminder, recorded:** Stage 4 so far is 16 dispatches for 4 integrated ENABLEs and −5.1%, followed by three
  empty-handed units; the extra slots go first to classes the attainable-roofline table names, not to seams already
  judged STOP.

## Before / after

Applied 2026-11-26T14:42:45Z by the campaign manager (one `state.campaign_lock` section: load → assert the expected budget
and counters → set `budget.max_tasks` = 70 → atomic `state.save`), while `native-s4-attainable-roofline-a` was running.

| | `campaign_state.json` sha256 | `budget.max_tasks` | counters |
|---|---|---|---|
| before | `00607c9c8f98ee0172d905b456d9ac93ad19d93f494928283acc97769e6e5161` | 60 | 56 / 6 / 14 / 26, consecutive 2 |
| after | `821f00ca385c471baea6144b53f7fb80f274e85bdc4cae0142ee4b0184404827` | **70** | 56 / 6 / 14 / 26, consecutive 2 |

A recursive before/after diff of the whole state document shows exactly one changed path: `.budget.max_tasks` 60 → 70.
`status --manager-json` afterwards reports `task_slots` 14. Effective headroom: **14 dispatches**, one of them reserved for
the exact-tip final qualification.
