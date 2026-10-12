# Engine design: decisions, experiments and feedback

EngineTailor separates manager planning, bounded workers and deterministic
acceptance. This layer makes predictions inspectable and connects them to outcomes.
It is neither a scheduler nor an acceptance authority. A prospective experiment
plan records a research decision; it is not a qualified runtime selection.

```text
target + production protocol + profile + recipe applicability
                         |
             manager compares hypotheses
                         |
          prospective experiment plan
                         |
      existing TASK -> worker -> independent verification -> integration/archive
                         |                  |
                   worker claim     controller-recorded outcome
                         \                  /
                     attributed feedback
                             |
            manager interpretation + recipe disposition
                             |
             revised hypothesis / bounded next experiment
```

## Instruction ownership

Use this division for new tasks and reviewed future template revisions. Frozen
TASKs, compiled contracts, launch manifests and historical results remain intact.

| Location | Owns | Does not own |
|---|---|---|
| `skills/enginetailor-engine-design/` | Execution/state analysis, evidence reasoning, alternative designs and deciding experiments | Device permissions, a universal kernel language, sample counts or acceptance thresholds |
| `skills/enginetailor-hillclimb/` | Experiment selection, learning from outcomes and confirmation-budget feasibility | New authorization or a second scheduler |
| `TASK.md` and compiled contract | Exact target, immutable baseline, commands, protocol, allowed stages, budgets, guardrails and intended outcome | Live PID/progress or changing best-candidate summaries |
| Repository `AGENTS.md` and role templates | Authority, role responsibilities, reading/verification and handoff behavior | Repeated task parameters or performance facts |
| Package `AGENTS.md`, optional `agent.md` | Entry pointers, applicable skills, role-specific actions and where to read current evidence | Another contract or a copy of the entire campaign history |
| Trusted status/receipts plus manager review | Current execution facts, candidate coverage, interpretation and next decision | Permission to change the frozen contract |

The task's implementation method stays open unless the user or a concrete target
constraint restricts it. Record such restrictions in that task. Do not make an
experimental MSL/CUDA/MLX preference a universal design requirement.

The following records are manager-authored Markdown conventions. They are not
new compiled-contract fields, registered JSON schemas, automatic causal
validators, evaluator actions or substitutes for the compiled contract.
The manager checks them before dispatch and interpretation. Put detailed records
in a cited evidence file only when needed; keep routine local edits small.

## Decision evidence

For claims that change the experiment choice, acceptance interpretation or
direction disposition, keep a compact table in the plan or its cited evidence:

| Claim | Kind | Source and scope | Decision and missing evidence |
|---|---|---|---|
| The concrete statement being used | `observed`, `inferred`, `conditional` or `unknown` | Artifact, exact source/case/protocol, timing boundary and observed quantity; assumptions for an inference or forecast | What it permits deciding, what it cannot establish, and the next observation that would change the choice |

`observed` means observed at the cited boundary, not independently accepted.
Mark the producer of a claim separately from its verifier. Preserve unknowns
instead of inventing a gain estimate or labeling them zero cost. Source inspection
can establish a type or ownership rule; execution, residency, traffic and timing
need evidence at their respective boundaries.

For a lifetime change, record the affected object, owner, creation, last use,
release, reuse condition, logical size and observed simultaneous residency.
Differentiate unknown last-use timing from a source-level release rule. For a
new API selection, bind the actual installed source/version and the relevant
types, geometry, precision and synchronization rules before choosing a canary.

Map plausible results to next actions alongside the hypothesis, falsifier and
alternatives in the plan or its evidence file. A combined tile/coverage change may be
useful, but needs a separating measurement before attributing gain to either
factor. A compile failure tests reachability at that boundary; a resource abort
rejects that implementation under the guard; neither measures completed-workload
latency. Unpaired results cannot establish a calibrated noise floor, and achieved
throughput cannot by itself close a direction as hardware-limited.

When a review rejects a claim, preserve the original and cite the correction in
the next plan that uses it. Correcting a sentence is insufficient if the next
experiment still relies on the rejected threshold or causal explanation.

## Evidence stages and confirmation reserve

At task preparation, identify the intended outcome: exploratory screening,
mechanism diagnosis, acceptance confirmation or final qualification. Use the
task integration policy and state the intended outcome explicitly in prose.
A screening-only contract can be useful and finish without stable acceptance.
State what remains unqualified and whether confirmation is authorized separately.
This does not remove the compiled TASK's required gate/command fields. Use a
registered gate compatible with the intended task, or identify the dispatch gap. Caller-authored native packages
use their own already-authorized pinned service contract; borrowing a table from
this guide does not make that service a registered generic gate.

Fill the stage table in `tasks/TEMPLATE.md` with the actual authorized interfaces.
CPU/source checks, device compile/correctness canaries, screening, paired
confirmation and final qualification answer different questions. An unavailable
stage is `not available`; a deliberately omitted stage has a reason and resulting
uncertainty. Do not invent a service action or bypass its owner/lock to fill a row.
Device compilation and canaries consume the task's declared budget even if they
do not produce a model output. Specify how the service accounts for them before
dispatch; a skill cannot change an active service's counter semantics.

Before implementation, check necessary source/API/recipe access and the existing
toolchain through the permitted preparation path. Record unavailable capabilities
and their effect on the plan. Do not install, widen permissions or launch device
probes merely to satisfy a checklist.

Reserve time and attempts for the declared confirmation and final protocol, not
just a request named `final`. Check the planned sample count can meet the selected
decision rule; where relevant, compute the exact test's attainable resolution.
This does not guarantee statistical power. Pin order, completion/reset boundaries,
warmup/cache policy, failure handling and optional stopping before collection.
Retesting is legal only within that declared protocol or new authorization.

Record the host-load observations available for this target, their sampling cost
and the policy for contamination. RSS/swap guards alone do not establish an idle
accelerator or stable clocks. Shared-owner exclusion does not exclude unrelated
applications. Unknown temperature, frequency or competing load stays unknown;
do not infer reboot causality from historical timing changes. Broad hashing,
builds and review work should respect the task's measurement-isolation policy.

## Current state and handoff

Use existing compact campaign/service status and terminal events first. The
manager's handoff is a concise index to authoritative artifacts, not another
ledger. Include only current decision inputs:

- Effective contract and dated amendment references, including hashes/version.
- Exact request, candidate/source identity, case and protocol identity.
- Trusted running/terminal state and artifact paths, with observation time;
  partial output and absent receipts remain explicit.
- Spent budget, remaining reserve and consumed one-time permissions, taken from
  their existing authorities. A new request name does not renew permission.
- Best observed and accepted candidates, missing coverage, unresolved claims and
  one next decision with its authorized scope.
- Decision-critical inputs the current role has read or still lacks. Cite own
  prior reading of unchanged versions where allowed; another role's ACK is not
  a substitute. Changed API/contract inputs require review of the relevant change.

Track coverage with one row per exact candidate and workload case:

| Candidate/source + protocol | Case/shape and selected path | Completion, quality, resources | Performance evidence and pairing | Admission and missing evidence |
|---|---|---|---|---|
| Exact identities | Exact input/settings identity, actual selection or unknown | Separate statuses and raw receipt references | Raw draws, named timing boundary, paired/unpaired; no number for an incomplete draw | Observed candidate vs independently accepted version; unmeasured cells stay unknown |

Do not combine the best small-case result from one commit with a wide-case result
from another as a single version's performance. Preserve the reproduction entry
and commands from initial baseline preparation, then bind results to the version
actually run. Source equivalence does not silently inherit qualification.

At a new turn, reconcile the handoff against current trusted status before acting.
If a narrative says `running` but a matching terminal receipt exists, use the
terminal receipt. If evidence binding conflicts, resolve it before another request.
Keep history in append-only events/reviews rather than copying it into each prompt.
The existing backend supplies status/receipts; this convention adds no automatic
handoff generator and does not imply every backend implements the same status API.

For a caller-authored package, use a short entry such as the following in its
`AGENTS.md`, substituting actual existing paths before freezing the package:

```markdown
Read TASK.md, its compiled contract if present, and the registered effective
amendment references. Use the named trusted status/receipt interface for current
execution facts; read the manager's current handoff for interpretation and the
next decision. Reconcile conflicts before acting. Follow the TASK's allowed
commands, ownership, isolation, counters and cutoffs.

Read the applicable design/measurement skills and relevant recipes/source for
this decision. Record the input versions and any access gap. End the bounded
action with candidate-by-case results and a concise evidence-linked handoff.
Do not treat this entry, a proposal, an ACK or a prior run as new authorization.
```

A lowercase `agent.md` is only useful when the runtime or `AGENTS.md` explicitly
points to it. It is not assumed to be automatically discovered. Native package
authors must apply these conventions during new preparation; editing a generic
repository template does not update an already frozen Humanize workspace.

## Preparing and reviewing records

The available campaign interfaces remain the authority for execution. Inspect
current state before making a decision:

```bash
python -m enginetailor campaign status --name <campaign> --manager-json
```

This command reports current obligations, legal dispatches, blockers and recent
events. It does not collect forecasts or interpret mechanisms. Read the exact
TASK, terminal evidence and verification receipt when their details affect the
next choice. Use `status --json` for the full campaign state when necessary.
For a separately authorized native service, use its pinned status interface.

Write plans and reviews as ordinary versioned Markdown evidence, for example
`campaigns/<name>/planning/<task-slug>-PLAN.md` and
`campaigns/<name>/planning/<task-slug>-REVIEW.md`. These filenames are a convention,
not files generated, parsed or validated by a dedicated planning service. Keep
new plans separate from frozen TASKs and direction contracts. Preserve the
original record in Git and add dated corrections rather than silently rewriting
a forecast after results arrive. Follow the task's evidence archival rules;
workers do not bypass them by committing manager-owned records.

### Prospective plan

Before dispatch, record only the details needed for this decision:

| Item | Required content |
|---|---|
| Identity and scope | Proposed task slug and TASK path; exact current integration base; registered direction; intended outcome |
| Hypothesis | Consumer, work that may disappear, measured bottleneck and unresolved cause |
| Measurement | Metric, timing boundary, workload cases, state/reset and completion protocol, pairing status |
| Forecast | Expected absolute saving or gain range with assumptions, or explicitly unknown; no invented number for information value |
| Alternatives and falsifier | Why this option was chosen and how each plausible result changes the next action |
| Cost and authority | Worker, device and independent-verification cost; permitted stages and reserved confirmation/qualification budget |
| Evidence | Exact source and input versions, artifact paths and relevant hashes; applicable recipe IDs and transfer conditions |

Separate exploratory, diagnostic, confirmation, qualification and recovery costs
in the report. These labels do not create task types or exemptions from existing
counters. A forecast is an estimate at its named boundary, not a merge threshold.
An interval may cross zero. Unknown expected gain is not zero headroom.

Register or update the direction through the existing lifecycle and prepare the
compiled TASK under [the task contract](TASK-CONTRACT.md). The current
`set-direction` interface accepts a hypothesis, falsifier, headroom citation,
evaluated commit and evidence paths; consult its `--help` for the exact required
arguments. Those inputs govern the direction, while the separate plan explains
the choice. Do not change an active direction contract merely to update a forecast.

A plan document grants no dispatch permission. Existing floor, intake, dependency,
lease, integration-policy and budget checks still govern `campaign dispatch`.
If the integration base, protocol or decision-critical inputs change before
execution, preserve the old plan and write a revised prospective record that
names the change. Do not claim an old prediction covered a different experiment.

### Phase and fusion decisions

Apply [engine design](../skills/enginetailor-engine-design/SKILL.md) for structural
changes. Include the affected phase and shapes, producer/consumer boundary,
state and layout ownership, removable work, added resource/synchronization costs,
and alternatives. Distinguish phase diagnostics, handoff costs and full-workload
timing. A smaller launch count alone does not establish recoverable latency.

At review, compare phase and whole-workload results with the original forecast.
Explain whether handoff or fusion costs consumed the expected saving. Keep
measurement uncertainty, implementation faults and falsified mechanisms separate;
none permits weakening a guardrail or redrawing until a favorable result appears.
Capture transferable phase/shape/boundary conditions using
[the recipe schema](../recipes/SCHEMA.md), not a recipe for every outcome.

### Terminal review

Reconcile the trusted terminal event and artifacts before recording interpretation:

| Record | What to preserve |
|---|---|
| Prediction binding | Original plan path/version, dispatched TASK and exact base/candidate/protocol; identify any mismatch |
| Worker claim | The worker's stated metric and verdict, explicitly attributed |
| Independent verification | Actual verifier and receipt; raw measurements, settings and output/resource checks; missing results remain unknown |
| Integration disposition | What the controller actually archived, verified or integrated; a favorable measured number does not override a failed gate |
| Manager interpretation | Supported, falsified, inconclusive or not tested; evidence, uncertainty, next action and recipe disposition |
| Cost | Worker and post-worker elapsed intervals, receipt duration and separately observed device occupancy when available |

Inspect evidence content as well as its binding. A digest proves which bytes were
reviewed, not the truth of a causal claim. A completed receipt can contain a failed
or aborted measurement. Record an incomplete workload without a completed-latency
number. An early exit is not a cheap full experiment.

Compare predictions and outcomes only at matching source, workload and timing
boundaries. Keep any manager-calculated comparison distinct from the verifier's
record. The current compact status does not extract independent numeric draws or
compare forecasts automatically. Use the registered gate's raw evidence and its
actual acceptance rule; these conventions add no numeric adapter or new gate.

A compile or launch failure can establish a specific implementation fault without
testing the performance hypothesis. Record a null/unknown gain for an untested
mechanism and no candidate identity when no candidate exists. Use the same
supported/falsified/inconclusive/not-tested distinction for the next decision.

Preserve later corrections as dated review additions. Where the reviewed evidence
supports a disposition, use existing `record-floor`, `set-direction` or replan
interfaces under their normal contracts. Merely writing a review cannot mark a
floor item complete, reopen a direction or resume a stopped campaign.

## Using the evidence

Use [engine design](../skills/enginetailor-engine-design/SKILL.md) for structural
alternatives and state protocols. Use [hillclimb](../skills/enginetailor-hillclimb/SKILL.md)
for sustained iteration. Both use the existing skill distribution mechanism.

Select useful expected gain or discriminating information relative to worker,
accelerator and verification cost. Explain the choice and alternatives. Do not
convert unknown headroom into an invented ranking score. Assess the optimizer
separately from the engine: accepted outcomes, all failed/invalid attempts,
prediction misses, elapsed costs and recipe transfers. Best-so-far alone hides
failures. Do not compose unpaired speedups, mix workloads or sum concurrent times.
Transfer requires a separately identified workload experiment.

Budget exhaustion remains `stopped_incomplete`. Scientific closure still requires
measured coverage/headroom and final delivery. A plan or review cannot satisfy
those requirements. Historical stages provide evidence, never authorization to
restart them.

## Adapted sources

- [pstack hillclimb](https://github.com/michael-denyer/pstack-claude/blob/bb5501ba40068aadcf3062b70376d576ef660e3f/plugins/pstack/skills/poteto-mode/playbooks/hillclimb.md): prospective hypotheses, measured keep/revert and plateau handling.
- [pstack architect](https://github.com/michael-denyer/pstack-claude/blob/bb5501ba40068aadcf3062b70376d576ef660e3f/plugins/pstack/skills/architect/SKILL.md): compare structurally different designs while keeping small changes lightweight.
- [KDA task design guide](https://github.com/qhy991/KDA-Internal/blob/e99a6ce1f0ea69101bb03904b00d39ade988e708/docs/kda-task-design-guide.md): production data/protocol ABI, distinct measurement levels and complete outcome history.
- [KDA ownership](https://github.com/qhy991/KDA-Internal/blob/e99a6ce1f0ea69101bb03904b00d39ade988e708/docs/running-experiments.md): judge/planner separation. Its flows live in Humanize2. This work does not evaluate that planner.

These are original adaptations, not a vendored plugin. No upstream model defaults,
external posting permissions, CUDA thresholds or judge behavior are imported.
