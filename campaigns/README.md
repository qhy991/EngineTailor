# campaigns/

State + artifacts for **campaign runs** driven by the campaign orchestrator
(`orchestrate/campaign/`). One subdirectory per campaign:

```
campaigns/
  README.md                     # this file
  templates/
    OBJECTIVE.example.md        # copy → fill → pass to `cli init --objective`
  <name>/                       # created by `cli init --name <name>`
    campaign_state.json         # single source of truth (state.py)
    OBJECTIVE.md                # copied from --objective at init
    PLAN.md                     # manager Claude authors this
    tasks/<slug>.md             # TASK drafts (task + WORKER_ADDENDUM)
    events/<id>.json            # one compact event per file
    events.jsonl                # append-only event log
```

## The one human input

A campaign needs exactly two things from a human:

1. an **OBJECTIVE.md** (copy `templates/OBJECTIVE.example.md`), and
2. a **budget** (defaults are fine; override at `cli init`).

Everything else — planning, dispatching, verifying, merging — is automatic.

## Start a campaign

```bash
python -m orchestrate.campaign.cli init \
  --name qwen3-4b-b200-demo \
  --objective campaigns/templates/OBJECTIVE.example.md \
  --floor docs/OPTIMIZATION-FLOOR-checklist.md

python -m orchestrate.campaign.cli supervisor --name qwen3-4b-b200-demo   # daemon
orchestrate/campaign/manager_start.sh qwen3-4b-b200-demo                  # manager Claude
python -m orchestrate.campaign.cli status --name qwen3-4b-b200-demo
```

See `orchestrate/campaign/README.md` for the full loop, merge policy, and
vendor-edit rules.

> Nothing secret goes in `campaign_state.json` — only slugs, paths, verdicts,
> counters, and metric deltas.
