# OWNER NOTE 2026-11-27 — the manager decides; spend like it is your own money

Recorded by the owner session from the owner's instruction of 2026-11-27 ("能够满足测试要求的都能算合法优化，其他的你来替我决定，manager都具有全部的自主性 … 充分考虑到经济性").

## 1. Decisions already made by the owner

- **Judge budgets.** `fast` ≤ 20 min: `s1-establish` + `s3-intervene` + `s4-water`, 2 pairs each. `full` ≤ 30 min: all six shots, 2 pairs each. `milestone` ≤ 25 min: `m4-water-107` (s4 at 1344×768×107, ~575 s a run), 1 pair. They are set in `orchestrate/minimax_h3_judge.py` `TIERS`. A trial that runs over its budget is flagged `over_budget`. If two consecutive trials of a tier are over budget, cut pairs before cells and record the change.
- **Admissibility.** **Anything that passes the judge is a legitimate optimization.** That includes offline preparation of derived weights (for example pre-quantized int8 blocks), precompiled shader libraries, and changes to the build recipe, under these conditions:
  - The artifact is derived **deterministically** from the pinned checkpoint and the candidate's committed sources. A committed tool produces it, and another run of that tool reproduces it byte for byte.
  - Its one-time cost (wall time, disk) is measured and reported in the task's `RESULT.md`. It is never hidden inside the judge's warm-up.
  - The judge still sees byte-identical frames and PCM on every run, inside the budgets above.
  - If the judge cannot yet build or locate such an artifact, the manager may extend the judge (for example a `prepare` step that runs once per trial, timed and recorded in the receipt). Rules for that change are in §2.
- **Schedule knobs stay off.** `--layers`, `--reuse`, `--core-reuse` and `--token-reduction` compute less of the model. They still cannot pass Layer E, so this is a fact, not a new rule.
- **The manager has full autonomy** over direction choice, ordering, task wording, flows, models per task, task count, and when to stop. The owner wants a report, not a request for permission.

## 2. Infrastructure the manager may change

- The judge, the gate module and the campaign docs can change only through an **owner-delegated infra commit**. That commit is reviewed by a fresh `opus` reviewer that did not write it, and its review is saved next to the commit under `campaigns/minimax-h3-native-m5ultra/infra/`.
- An infra change never touches `testdata/`, the frozen capture, the reference store, or the baseline build. It must keep every past ledger row interpretable. After it, re-pin `JUDGE_CONFIG_SHA256` and run one A/A `fast` trial before any candidate trial.
- Layer T (a teacher-forced per-step numeric gate, which would open non-exact kernels) is the manager's call to build and calibrate. It needs positive and negative controls in the style of `docs/CALIBRATION.md`. It becomes admissible only after its calibration report is committed and a fresh `opus` reviewer agrees with the bars.

## 3. Economics: who does what

Pool: `~/.config/enginetailor/agent-pool-minimax-h3.json`. Default roles: manager `opus`, worker `flash`.

| member | model | use it for |
|---|---|---|
| `opus` | Claude Opus 5.5, xhigh | the manager; plans, hypotheses and falsifiers; final reviews of anything that claims a WIN |
| `opus-high` | Claude Opus 5.5, high | in-flow reviewer (`rlar` reviewer); the `opus` subagent the cheap actors can call for guidance |
| `flash` | DeepSeek V4.1 Flash | **default actor**: profiling runs, trace parsing, mechanical C/Metal edits from a precise plan, census scripts, RESULT drafts |
| `kimi` | Kimi K3 | actor when a flash attempt failed twice on reasoning, not tooling |
| `agy-neon` | Gemini 4 Neon via magpie (`magpie/gemini-2/gemini-4-neon`, high) | second-opinion actor for a fresh read; an independent reviewer from another family; bakeoffs against `flash`. agy needs `~/.config/enginetailor/agy-magpie` first on PATH (the launch env does this) |
| `naive-flash`, `naive-lite` | naive | subagent fodder: greps, file lists, formatting |

Rules:

1. **Pick the cheapest member that can do the task, and buy judgment only where it pays.** Measurement and attribution tasks (T0-style) go to `flash` under `ralph_loop`. Their output is numbers that the judge and the manager check anyway.
2. **Candidate tasks use `rlar`.** The actor is `flash` (or `agy-neon`), and the reviewer is `opus-high`. The reviewer is the guidance. It reads the diff and the evidence every round and tells the actor what to do next. Put the plan in the task file, written by the manager, so the actor executes instead of designing.
3. **Escalate on evidence, not on fear.** Move up one step (flash → kimi → opus-high actor) only after a recorded failure on reasoning: two rounds whose reviews name the same misunderstanding. Record each escalation in the PLAN's ledger of spend.
4. **Cap every task.** Set `hmz_max_cost` on every task. Starting caps: measurement 15, flash-actor candidate 30, opus-actor candidate 80. Raise a cap only with a line in the PLAN saying why.
5. **GPU time is the scarce resource, not tokens.** One judge `full` is ~23 min of the only GPU. A cheap actor that submits a careless full trial costs more than an expensive one that does not. So the task file says when a full trial is allowed: after a SCREENED fast trial that shows a gain, and no later than the pre-registered deadline.
6. **Track spend.** The PLAN keeps a table with one row per task: members, flow, cap, actual cost from the hmz receipt, GPU minutes, outcome. Review it at every milestone. If a tier of model never produces an admitted candidate, stop using it for that kind of work.
7. **Bakeoffs are allowed when the design space is wide.** Example: two actors from different families on the same exact-kernel task in separate worktrees. They go one after the other on the GPU, never in parallel. Use them sparingly, and only where one attempt would lock in the wrong shape.
