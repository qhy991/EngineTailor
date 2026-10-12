# Native Humanize task packages

Issue: #32

The optional executor runs one pinned Humanize flow in a prepared workspace.
Select `--flow ralph_loop` for the upstream built-in Ralph loop; `--flow goal`
retains the earlier custom Codex Goal flow.
It does not start the legacy manager, loop or worker launcher. Existing campaigns
continue using their existing execution path. Do not run both on one target at once.

A package contains `AGENTS.md`, `TASK.md`, `tests/`, candidate source and references
to trusted EngineTailor evaluation services. Task instructions define the model,
hardware, benchmark protocol, per-round request cap and submission interface.
The agent edits candidate code; the trusted service owns correctness, performance
acceptance, counters, immutable baseline and publication. A returned Humanize run
is never a gate PASS or a source promotion.

When authoring a new package, use the
[instruction ownership and handoff conventions](AGENT-OPTIMIZATION.md#instruction-ownership).
Keep target-specific commands, allowed evidence stages, counters and confirmation
reserve in `TASK.md`; keep `AGENTS.md` short and point it to the effective contract,
applicable skills and trusted current status. An optional lowercase `agent.md`
must be explicitly referenced; it is not an automatic instruction entry.
Provide decision-critical pinned source/API inputs through the existing allowed
access path before implementation. Do not encode current PIDs, progress or copies
of old handoffs into frozen instructions.

`hmz_executor` consumes caller-authored instructions; it does not regenerate them
from `tasks/TEMPLATE.md`. Likewise, the native flame runtime appends its turn
contract to the supplied task. Repository template improvements apply to future
packages, not to the hashes, permissions or clocks of existing packages. These
documentation conventions add no GPU action or automatic confirmation run.

Use Python 3.12 and install the reviewed upstream revision in an isolated environment:

```sh
uv venv --python 3.12 /path/to/hmz-env
uv pip install --python /path/to/hmz-env/bin/python \
  'hmz @ git+https://github.com/humanfia/humanize@e70fdb1242ffc4ed6bf049644456e5b6712287c9'
python -m orchestrate.campaign.hmz_executor prepare \
  --workspace /path/to/package --python /path/to/hmz-env/bin/python \
  --agent codex/gpt-6-astra:xhigh --hours 12 --flow ralph_loop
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

The custom Goal flow requires Codex's Goal capability and an observed durable
Goal record. Ralph health requires a live host and observed agent activity; it
does not require a Codex Goal record. Neither health check proves useful progress
or correct experimental results. Scripted SDK tests prove flow wiring
and exact resume only; authenticated lifecycle and target runs remain separate
validation evidence. The default EngineTailor execution path is unchanged.

## Explicit flow migration

For an existing package, stop and archive its old execution through the controlled
switch command, then resume:

```sh
python -m orchestrate.campaign.hmz_executor switch-flow --workspace /path/to/package --flow ralph_loop
python -m orchestrate.campaign.hmz_executor resume --workspace /path/to/package
```

Switching preserves the original start time, absolute deadline, frozen inputs and
request ledgers. It archives prior control records and starts a new Ralph epic;
it cannot resume the Goal epic as a different flow. Subsequent Ralph resumes use
that exact Ralph epic. A flow migration neither adds optimization time nor resets
model-call allowances. Do not manually edit fingerprints or ledgers to migrate.

## Recipe retention and publication

Both flow choices retain execution state. Neither automatically curates or
publishes recipes.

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

## Local isolation on Apple Silicon

Run candidates in a dedicated worktree with a pinned Python environment and keep
the evaluator and immutable baseline outside the candidate allowlist. This is
process and filesystem organization, not a Docker container or an adversarial
security sandbox. The local worker can use Metal; a GPU-less Linux container from
a CUDA workflow cannot provide the same Apple Metal execution path. Do not treat
source hashes or file allowlists as an operating-system permission boundary.

## Evidence-driven iteration

Use [the recursive improvement contract](EVIDENCE-DRIVEN-EVOLUTION.md) for
verified-best inheritance, structured handoffs, repeated-blocker detection and
recipe curation. A live Ralph process is not evidence of useful progress.
