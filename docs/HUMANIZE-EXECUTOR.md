# Native Humanize task packages

Issue: #32

The optional executor runs one Humanize Goal flow directly in a prepared workspace.
It does not start the legacy manager, loop or worker launcher. Existing campaigns
continue using their existing execution path. Do not run both on one target at once.

A package contains `AGENTS.md`, `TASK.md`, `tests/`, candidate source and references
to trusted EngineTailor evaluation services. Task instructions define the model,
hardware, benchmark protocol, per-round request cap and submission interface.
The agent edits candidate code; the trusted service owns correctness, performance
acceptance, counters, immutable baseline and publication. A returned Humanize run
is never a gate PASS or a source promotion.

Use Python 3.12 and install the reviewed upstream revision in an isolated environment:

```sh
uv venv --python 3.12 /path/to/hmz-env
uv pip install --python /path/to/hmz-env/bin/python \
  'hmz @ git+https://github.com/humanfia/humanize@e70fdb1242ffc4ed6bf049644456e5b6712287c9'
python -m orchestrate.campaign.hmz_executor prepare \
  --workspace /path/to/package --python /path/to/hmz-env/bin/python \
  --agent codex/gpt-6-astra:xhigh --hours 12
python -m orchestrate.campaign.hmz_executor start --workspace /path/to/package
```

Preparation hashes instructions and tests and fingerprints the installed Humanize
source. It does not start the budget. The first start fixes an absolute deadline.
The host runs detached and saves logs, execution receipts and its exact Humanize
epic under `.enginetailor-hmz/`. An execution lock prevents concurrent hosts.

```sh
python -m orchestrate.campaign.hmz_executor status --workspace /path/to/package
python -m orchestrate.campaign.hmz_executor stop --workspace /path/to/package
python -m orchestrate.campaign.hmz_executor resume --workspace /path/to/package
```

Resume checks the original package and environment, uses the exact prior epic,
and retains the original deadline. Humanize resumes flow state in a fresh agent
conversation; it does not recover the old conversation. Existing request ledgers
belong to the evaluation service and must not be reset. Authentication failures
remain visible in receipts and are not retried indefinitely.

The custom flow requires Codex's Goal capability. Health requires observation of
a durable Goal record as well as a live host. Scripted SDK tests prove flow wiring
and exact resume only; authenticated lifecycle and target runs remain separate
validation evidence. The default EngineTailor execution path is unchanged.

## Recipe retention and publication

This is a custom resumable Goal flow, not the upstream Ralph loop. It retains
execution state; it does not automatically curate or publish recipes.

Every completed round must retain its candidate diff, source hash, evaluation
receipts and RESULT.md under `runs/<round>/`. When a result explains a transferable
mechanism, write a draft under `runs/<round>/recipes/` using `recipes/SCHEMA.md`.
Include the evidence paths, target, workload, measured outcome and conditions
under which the mechanism should transfer. Keep mechanistic failures as well as
wins; do not manufacture a recipe for every attempt.

The owner reviews drafts before moving them to `recipes/` and updating its index.
Recipe publication never admits candidate runtime code or replaces target
qualification. Preserve these files before cleaning a workspace. This retention
policy belongs in each prepared package's instructions; updating this document
does not mutate an already frozen, running package.

The Clef adapter is optional and target-specific. It requires separately supplied
trusted source and baseline paths, frozen inputs, and a persistent request ledger.
Its inclusion does not publish or qualify a Clef engine. CPU tests use isolated
fixtures; authenticated smoke proves the agent connection only, not Metal
correctness, performance or final target qualification.
