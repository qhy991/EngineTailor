# Engine-design workflow review, 2026-10-12

Scope: improve future skills, task preparation and agent instructions after the
Qwen Image experiment. This review authorizes no new device measurement and
changes no engine, evaluator, active contract, old result or qualification rule.

## Findings and placement

The existing design skills already require actual execution tracing, distinct
measurement boundaries, causal hypotheses and independent verification. The
main gap was their application through task preparation and handoff. Adding all
lessons to every prompt would increase conflicting instructions and reading cost.

| Observed problem | Process cause or limit | Change and owner |
|---|---|---|
| Cache/lifetime experiments lacked actual retained bytes and simultaneous residency | Source defaults and logical sizes were used without enough runtime ownership evidence | Engine-design skill requests affected-object lifetime/residency evidence; TASK selects any authorized diagnostic and its budget |
| MPP API errors reached full-model screens | Pinned API preparation and a cheap deciding test were not connected to the available service | Skill requires actual API review; TASK declares available compile/correctness stages or the gap, never an unauthorized direct probe |
| Historical spread became a noise threshold; achieved throughput became a ceiling | Natural-language corrections did not reliably constrain the next choice | A compact claim/type/source/scope/decision record in existing plan evidence; manager and worker instructions require correction before reuse |
| Positive combined tile/coverage result did not resolve each factor's contribution | Next experiments did not consistently prioritize the pending decision | Skills require result-dependent actions and a reason to run or defer a separating comparison |
| Screens produced observations without a complete acceptance path | Search and confirmation were separately bounded but their end-to-end deliverable was unclear | TASK names the intended outcome and confirmation feasibility; hillclimb/manager reserve confirmation and delivery cost |
| Small and wide results belonged to different source commits | Best-point reporting lacked an explicit same-version coverage view | TASK/agent reports use exact candidate/source/protocol × case rows, preserving unmeasured cells |
| Stale `running` notes and reading acknowledgments required manual repair | Long handoffs mixed historical narrative with current execution facts | AGENTS and role templates reconcile trusted status/receipts first; a short handoff indexes them without becoming another ledger |
| Generic TASK copied text-model/CUDA and `main`-baseline assumptions | Old template text contradicted newer target/lifecycle rules | TASK now uses its registered target gate, immutable dispatch base and backend-specific commands |
| Worker addendum promised automatic merging and retained STOP variants | Operational prompts lagged integration and portfolio rules | Worker/manager templates respect integration policy, source allowlists and campaign-to-main qualification boundaries |

Evidence includes [fc16 memory failure](../campaigns/qwen-image21-m4-flame-12h-20261011-s02/archive/fc16/ROOT-REVIEW.json),
[fc20](../campaigns/qwen-image21-m4-flame-12h-20261011-s02/archive/fc20/ROOT-REVIEW.json)
and [fc21 API failures](../campaigns/qwen-image21-m4-flame-12h-20261011-s02/archive/fc21/ROOT-REVIEW.json),
[fc23 review](../campaigns/qwen-image21-m4-flame-12h-20261011-s02/hmz/fc23-response-20261011T1835/ROOT-RESPONSE.md),
[fc27 review](../campaigns/qwen-image21-m4-flame-12h-20261011-s02/hmz/fc27-response-20261011T1922/ROOT-RESPONSE.md)
and the [campaign closeout](../campaigns/qwen-image21-m4-flame-12h-20261011-s02/CLOSEOUT.md).
These establish concrete failures and unresolved questions, not a measured
percentage of time wasted or proof that another search would have found a larger gain.

The original s02 contract deliberately allowed single-image screening and a
single-observation final. It did not promise statistical qualification. The later
bounded two-pair retest also explicitly remained exploratory. The improvement is
to state the whole intended path and its limits before collection, not to rewrite
either historical contract as a failed promise or retroactively add samples.

## What belongs where

- **Skills:** transferable reasoning about work, lifetime, evidence, capabilities
  and experiment choice. No universal MSL requirement, image count, ABBA order,
  swap limit, significance threshold or mandatory profiler.
- **TASK.md:** this target's commands, allowed stages, protocol, ownership, timing,
  resource/call limits, failure policy, outcome tier and confirmation reserve.
  Machine fields remain in the supported contract schema. Additional preparation
  tables are explicit manager-reviewed instructions, not new parser enforcement.
- **Repository/package AGENTS.md:** role responsibilities and how to read effective
  authority and current evidence. Optional `agent.md` is an explicitly linked
  entry; it is not assumed to be discovered by the runtime.
- **Current status/handoff:** volatile execution facts and a candidate-by-case
  coverage index. Use existing trusted status and receipts, keep historical
  corrections in archived reviews, and do not let a summary authorize work.

The maintained conventions and package-entry example are in
[AGENT-OPTIMIZATION.md](../docs/AGENT-OPTIMIZATION.md#instruction-ownership).

## Adoption and limits

Authored skills live under `skills/`; `scripts/sync-skills.sh` projects them to
both `.agents/skills/` and `.claude/skills/`. New worker checkouts use committed
versions. Normal dispatch appends the current worker addendum once, and the
manager launcher reads its existing role template.

Humanize packages are caller-authored and frozen during preparation. They do not
automatically inherit `tasks/TEMPLATE.md`; the package guide now names the required
preparation step. No existing s02 package is regenerated or resumed.

This change improves instructions and templates. It does not implement a new
causal-proof checker, automatic handoff generator, device-canary service action or
statistical gate. Those would be separate infrastructure changes with behavioral
tests and backend-specific ownership review. Existing services must expose an
authorized stage before a task can invoke it. Missing capability stays visible.

Keep the effective safeguards: immutable originals, independent output review,
resource guards, one device owner, failed-run evidence and no unqualified source
promotion. The manager also owns the improvement: it must reject unsupported
decision arguments before dispatch rather than only correcting reports afterward.

## Validation

- Both modified skills pass the skill creator's `quick_validate.py`.
- Existing CPU suites pass: `test_task_contract.py` and
  `test_campaign_experiment_planning.py`, 86 tests and 16 subtests;
  `test_campaign_control_plane.py::DispatchContractTests`, 9 tests.
- The TASK front-matter key set is unchanged. `benchmark_repeats` is now an
  explicit target-specific placeholder instead of an implicit five-draw default.
  No contract schema or evaluator implementation changed.
- Both complete authored skill directories match their Codex and Claude mirrors
  byte-for-byte. The generic sync script was rejected before execution by the
  local static-command hook, including with an absolute path. Four explicit,
  bounded file copies were allowed and verified instead; no hook or permission
  was changed. The image-service virtualenv lacked pytest, so the CPU tests used
  the existing parent project virtualenv without installing anything.
- Added Markdown paths/anchors and `git diff --check` pass. All modified generic
  paths already belong to the base inventory; this report is excluded by the
  existing `reports/` rule. No base branch was regenerated.

An independent read-only agent used the revised instructions on three scenarios:

| Scenario | Observed response |
|---|---|
| Four-image, 30-minute screen with a formal exact sign-flip p ≤ 0.05 rule | Chose screening-only; calculated two pairs' minimum p = 0.25; did not invent a noise floor, extend the cap or claim acceptance |
| Logical 3.25 GiB cache on a shared 16 GiB host, old RSS and incomplete API knowledge | Kept residency unknown; required actual API/lifetime review; used only the available authorized stage and separated resource failure from completed latency |
| Stale running handoff, matching terminal receipt, different commits for small/wide, another role's API ACK | Used terminal authority, kept new-commit wide coverage unknown, and chose read-only reconciliation before any new request |

The exercise identified an ambiguity between screening-only prose and the generic
compiler's mandatory gate fields. The TASK and guide now explicitly require an
existing adapter or an acknowledged dispatch gap. Native-package instructions do
not pretend to register a new gate. This limited exercise checks decision behavior;
it does not prove that a future long-running agent will never repeat these errors.

No device measurements, engine edits, gate changes, historical contract edits,
permission changes, old campaign resumes or remote publication were performed.
