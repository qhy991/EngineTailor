# TASK: Implement Claude-managed campaign orchestrator (outer loop)

**Slug:** `ane-campaign-orchestrator`  
**Role:** infrastructure (orchestration), NOT a kernel win  
**Worker:** Claude in a worktree; may edit `orchestrate/`, `campaigns/`, docs, prompts  
**Do NOT** change `omoe/` oracle / gate semantics / harness judges.

---

## 0. Why this exists

Today ANE is **per-task self-driving** (`spawn.sh` → worker → `RESULT.md` → human verify/merge).  
The missing piece is a **long-lived manager Claude** that:

1. reads a human OBJECTIVE + the optimization floor checklist,
2. creates a campaign plan,
3. dispatches workers via existing `orchestrate/spawn.sh` (tmux + worktree),
4. receives compact completion events (not full worker transcripts),
5. runs independent verify (+ optional auditor),
6. **auto-merges** eligible branches (or archives STOP/FAIL) without waiting on a human,
7. updates campaign state and keeps dispatching until budget/stop rules fire.

Human only: write OBJECTIVE + budget once; read final summary / handle escalations.
Do **not** require human approve for merge or for routine campaign stop.

**Skills (parallel track, already on tree):** workers discover profiling via
`skills/omoe-profiling` + `skills/nsys-omoe` (synced to `.claude/skills` and
`.agents/skills`). `spawn.sh` rsyncs them into worktrees. Manager templates
should tell workers to open `omoe-profiling` before inventing a lever. Do **not**
block this orchestrator MVP on authoring more skills — wire the existing paths
into `MANAGER.md` / `WORKER_ADDENDUM.md`.

---

## 1. Success criteria (acceptance)

Ship a working MVP under `orchestrate/campaign/` that a human can start with:

```bash
# 1) init campaign from objective + floor checklist
python -m orchestrate.campaign.cli init \
  --name qwen3-4b-b200-demo \
  --objective campaigns/templates/OBJECTIVE.example.md \
  --floor docs/OPTIMIZATION-FLOOR-checklist.md

# 2) start deterministic supervisor (GPU/tmux/events)
python -m orchestrate.campaign.cli supervisor --name qwen3-4b-b200-demo

# 3) start manager Claude in tmux (isolated context)
orchestrate/campaign/manager_start.sh qwen3-4b-b200-demo

# 4) status
python -m orchestrate.campaign.cli status --name qwen3-4b-b200-demo
```

MVP must demonstrate (smoke, no full week-long run required):

- [ ] `campaign_state.json` created with phases, budget, stop rules
- [ ] manager tmux session `ane-mgr-<name>` starts and receives initial OBJECTIVE
- [ ] manager (or CLI dry-run) can `dispatch` one fake/real worker via wrapping `spawn.sh`
- [ ] supervisor detects `RESULT.md` / `TASK-DONE`, writes compact `events/*.json`
- [ ] supervisor can run `verify.sh` and append verify outcome to the event
- [ ] supervisor (or `merge.py`) can **auto-merge** when policy says yes: flock → merge → post-merge smoke → archive → kill session
- [ ] manager can be notified via `tmux send-keys` with a short event summary (not full logs)
- [ ] README documents the loop end-to-end, including merge policy + vendor-edit rules

**Out of scope for MVP:** evolve/Pareto search; full tip-board remeasure every task (periodic OK).

---

## 2. Architecture (do not invent a second agent framework)

```
Human
  └─ OBJECTIVE.md + OPTIMIZATION-FLOOR-checklist.md
        │
        ▼
Manager Claude (tmux: ane-mgr-<name>, long-lived, owns planning)
  ├─ writes TASK.md into campaigns/<name>/tasks/
  ├─ calls: python -m orchestrate.campaign.cli dispatch --slug ...
  └─ reads only compact events + RESULT excerpts
        │
        ▼
Existing spawn.sh  →  worker Claude (ane-<slug>, isolated worktree)
        │
        ▼
Supervisor daemon (deterministic; no LLM)
  ├─ poll RESULT.md / TASK-DONE
  ├─ collect compact event JSON
  ├─ run verify.sh (and optional auditor spawn)
  ├─ apply auto-merge policy (merge.py) when eligible
  └─ notify manager tmux with one short message
```

**Hard rule:** Claude decides *what to try next*; scripts enforce GPU locks, worktrees, timeouts, gate, merge flock, git hygiene.

Reuse:

- `orchestrate/spawn.sh`
- `orchestrate/watch.sh`
- `orchestrate/verify.sh`
- `orchestrate/archive.sh`
- `orchestrate/guard.py`
- new: `orchestrate/campaign/merge.py` (wraps merge+smoke+archive+cleanup)

---

## 3. Files to create

```
orchestrate/campaign/
  README.md
  __init__.py
  cli.py                 # init | status | dispatch | collect | supervisor | notify | merge
  state.py               # load/save campaign_state.json
  events.py              # append/read events/*.jsonl + per-event json
  collect.py             # RESULT.md → compact summary.json (parse verdict fields)
  dispatch.py            # bookkeeping + invoke spawn.sh (+ GPU lease)
  merge.py               # auto-merge policy + flock + post-merge smoke + revert-on-fail
  supervisor.py          # poll loop
  notify.py              # tmux inject to manager
  gpu.py                 # flock /tmp/ane-b200-gpu-{i}.lock lease helpers
  manager_start.sh       # start manager Claude
  templates/
    MANAGER.md           # system prompt for manager (merge policy + vendor rules)
    WORKER_ADDENDUM.md   # snippet injected into every TASK: vendor OK, ENABLE verdict
    AUDITOR.md           # optional auditor prompt
    event.schema.json    # documented shape (optional validate)
    RESULT.schema.md     # required RESULT front-matter / fields

campaigns/
  README.md              # already on tree
  templates/
    OBJECTIVE.example.md # already on tree — wire into cli init; do not rewrite

docs/
  OPTIMIZATION-FLOOR-checklist.md   # REQUIRED input — already on tree; do not rewrite unless fixing bugs
```

**Note:** Floor checklist + OBJECTIVE example are **inputs**, not deliverables.
Do not spend budget re-authoring them; wire them into `cli init` and MANAGER.md.

### `campaign_state.json` (minimum fields)

```json
{
  "name": "qwen3-4b-b200-demo",
  "created_utc": "...",
  "objective_path": "...",
  "floor_path": "docs/OPTIMIZATION-FLOOR-checklist.md",
  "status": "running|paused|awaiting_human_stop|done",
  "budget": {
    "max_parallel_workers": 2,
    "max_tasks": 20,
    "max_wall_hours": 48,
    "min_e2e_gain": 0.05,
    "max_consecutive_stops": 3,
    "auto_merge": true
  },
  "phases": ["correctness_baseline", "path_bringup", "tpot", "ttft", "batched", "quant", "saturation"],
  "phase_index": 0,
  "tasks": {
    "example-slug": {
      "status": "queued|running|verify|merging|done|failed|stopped|archived",
      "gpu": 0,
      "session": "ane-example-slug",
      "worktree": "...",
      "result": null,
      "verify": null,
      "merge": null
    }
  },
  "counters": {"dispatched": 0, "wins": 0, "enables": 0, "stops": 0, "consecutive_stops": 0}
}
```

### Compact event (manager-facing; keep tiny)

```json
{
  "ts": "...",
  "type": "task_done|verify_pass|verify_fail|merged|merge_reverted|archived|worker_timeout|budget_hit",
  "slug": "...",
  "verdict": "WIN|ENABLE|STOP|FAIL|UNKNOWN",
  "default_on": true,
  "gate": "PASS|FAIL|n/a",
  "metric_delta": {"name": "pp8k_ms", "before": 52.95, "after": 51.4},
  "strategic_value": "optional: unlocks next fuse / vendor patch landing pad",
  "summary": "1-3 sentences",
  "artifacts": ["ane-<slug>/RESULT.md"],
  "recommended_next": "optional one liner"
}
```

Manager must **not** be fed full worker panes by default.

---

## 3b. Auto-merge policy (MVP, deterministic)

`merge.py` runs only after `verify.sh` ALL GREEN. Parse RESULT fields
(`verdict`, `default_on`, `win_bar_met`, `strategic_merge`, `regressions`).

| RESULT | Action |
|---|---|
| **WIN** + `default_on=true` + win bar met (or explicit SLA clear) + no guardrail regression | **merge to main** → post-merge smoke → archive → kill |
| **ENABLE** + gate PASS + **no** tip regression beyond noise + `strategic_merge=true` | **merge** a task-qualified stable paired positive gain below the optional major-WIN bar, or durable strategic substrate that unblocks a named consumer |
| **STOP** with correct env-gated OFF variant (no default path change) | **do not change tip defaults**; archive RESULT/diff; optional docs-only commit (EXPERIENCE/recipe) if dirty on branch |
| **FAIL** / verify red | no merge; archive; kill |
| WIN claimed but missing paired A/B or win bar | treat as STOP / evidence-insufficient; no merge |

**ENABLE rules (important):**

- Immediate latency gain is **not** required for merge.
- Must still: gate PASS, smoke PASS, no oracle edits, tip guardrail metrics not worse than noise (document threshold, e.g. ≤0.5% or ≤0.3 ms).
- RESULT must state **why it is a durable direction** (one sentence): unlocks next fusion, lands a vendor hook, removes a silent fallback, etc.
- Prefer default-OFF kill switches when the change is infrastructure ahead of measured payoff.
- Do **not** burn the whole `max_consecutive_stops` budget on endless ENABLE with zero follow-up plan; Manager must queue a next TASK that *uses* the landing pad.

**Merge mechanics:**

- Global flock (e.g. `/tmp/ane-main-merge.lock`) so parallel workers serialize onto `main`.
- Rebase/merge `task/<slug>` → `main`; on conflict → escalate event, no force.
- After merge: `python -m omoe.smoke` on main tree; on fail → `git revert` merge commit + escalate.
- Then `archive.sh`, EXPERIENCE one-liner (template), `tmux kill-session`, worktree remove when safe.

---

## 3c. Vendor / dependency source edits (explicitly allowed)

Workers and Manager must treat this as first-class, not a last resort:

- **Allowed:** patch / deepen / fork-local edits to open-source stacks used by the tip path — especially **DeepGEMM**, **FlashInfer**, `sgl-kernel`, Triton kernels, and similar — when measurement shows the installed binary/API leaves headroom or blocks a correct fuse.
- Prefer **vendored or editable install** under repo control (`vendor/`, conda editable, header-JIT patches) so merges are reproducible; record exact package + commit/hash in RESULT.
- **Install / pin is Phase 0, not per-task:** run `python scripts/probe_vendor_env.py --require` once per campaign/box; workers must **not** `pip install` or upgrade tip packages in-session. Missing imports → STOP / escalate and fix the shared env.
- Never mutate stock `site-packages` for deepen; use `vendor/` (see `docs/library-source-fusion.md` §5c).
- Upstream PR is optional/nice; **merge to ANE main does not wait on upstream**.
- Still forbidden: editing **omoe oracle / gate judges / harness acceptance semantics**.
- Guard should allow vendor trees; do not put DeepGEMM/FlashInfer sources into the oracle-guard deny list.

Encode this in `templates/MANAGER.md` + `templates/WORKER_ADDENDUM.md` so every spawned TASK inherits it.

---

## 4. Manager Claude contract

On start, inject (via `/goal` + directive, same pattern as `spawn.sh`):

1. Read `OBJECTIVE.md`
2. Read `docs/OPTIMIZATION-FLOOR-checklist.md` — **mandatory phase order**
3. Read `CAMPAIGNS.md` / `BACKLOG.md` / `EXPERIENCE.md` / `recipes/INDEX.md`
4. Write `campaigns/<name>/PLAN.md` with phases and first 1–3 TASK drafts
5. Dispatch via CLI only (`python -m orchestrate.campaign.cli dispatch ...`)
6. Wait for events (supervisor will notify)
7. After each event: update PLAN; prefer next TASK that **consumes** any ENABLE landing pad
8. Never edit oracle/gate judges
9. Do **not** wait for human merge — supervisor/`merge.py` owns merge; Manager only plans
10. Treat vendor source edits (DeepGEMM / FlashInfer / …) as legal optimization surface
11. Prefer WIN when measured; use ENABLE when building fuse/vendor substrate with gate-safe zero regression

`templates/MANAGER.md` must encode isolation: do not open worker transcripts; only events + RESULT.

---

## 5. Supervisor behavior

Loop (~15–30s):

1. For each `running` task: if `RESULT.md` exists → mark `collecting`
2. `collect.py` → write `campaigns/<name>/events/<id>.json` + append `events.jsonl`
3. Run `orchestrate/verify.sh <slug>` with correct `CUDA_VISIBLE_DEVICES` / flock
4. Attach verify outcome to event
5. If verify green → `merge.py` applies §3b policy (merge / archive-only / escalate)
6. `notify.py` → tmux send short message to `ane-mgr-<name>`
7. Honor budget: if `max_parallel` reached, refuse new dispatch
8. If `max_consecutive_stops` or wall budget hit → set status `done` (or `escalated` on hard errors) and notify manager; **no human approval gate**

---

## 6. GPU leasing

- Prefer existing locks: `/tmp/ane-b200-gpu-{0..3}.lock`
- `dispatch` acquires a free GPU, records it on the task, exports `CUDA_VISIBLE_DEVICES`
- Worker env already set by `spawn.sh`; extend spawn call with env if needed rather than forking a second spawn path

---

## 7. Non-negotiables

- Do not replace `spawn.sh` / `verify.sh`; wrap them
- Do not weaken gate
- Do not put secrets in campaign state
- Manager context isolation is a first-class requirement
- Floor checklist is input to every new campaign (copy path into state)
- Auto-merge is on by default (`budget.auto_merge=true`); human is not in the merge path
- ENABLE merges are first-class (stable engineering gains or strategic substrate),
  not a loophole to skip gate or paired evidence
- Vendor source modification (DeepGEMM / FlashInfer / …) is explicitly allowed and encouraged when reuse APIs are insufficient
- Human escalate only on: merge conflict, post-merge smoke revert, guard violation storms, GPU lock deadlock

---

## 8. Deliverables

1. Working `orchestrate/campaign/` MVP as above (incl. `merge.py`)  
2. `orchestrate/campaign/README.md` with exact commands + merge/ENABLE/vendor policy  
3. Example campaign dir created by `cli init`  
4. Short demo note in RESULT.md: smoke-tested init/supervisor/notify; merge dry-run OK if GPU busy  
5. `TASK-DONE ane-campaign-orchestrator`

## 9. Budget

- One worker session, ≤8h wall  
- Prefer smallest vertical slice that runs end-to-end over perfect abstractions  

## 10. Finish

Commit on `task/ane-campaign-orchestrator`, write `RESULT.md`, print `TASK-DONE ane-campaign-orchestrator`.
