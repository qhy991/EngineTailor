# Design a bounded operator or layer optimization task

Start with one measured bottleneck, then qualify its effect on the complete
target. Attention is a possible starting point, not a presumed dominant cost.
This guide adapts the KDA task-design method to EngineTailor's existing
campaign, compiled task and independent verification authorities.

Use [tasks/TEMPLATE.md](../tasks/TEMPLATE.md), especially sections 1d and 1e.
This is a preparation and review standard, **not a new task schema, service API
or automatic enforcement implementation**. No command called `profile`,
`canary` or `confirm` becomes available merely because it appears below.
Map each stage to an existing reviewed command; a missing adapter is a separate
infrastructure prerequisite. Do not retrofit frozen tasks or their results.

## 1. Fix the target and the observation boundary

Pin model/weight revision, hardware/topology, backend and dependency versions,
precision, batch/concurrency, shapes, input assets, generation/rollout settings,
selected runtime path, immutable dispatch commit and original output corpus.
Bind the campaign target, intake, direction and floor item through the existing
[task contract](TASK-CONTRACT.md). Use real representative inputs for model
correctness; synthetic operator cases supplement them, never replace them.

Choose and name one boundary:

| Boundary | Required evidence | What it can establish |
|---|---|---|
| Operator, e.g. SDPA after RoPE and before output projection | Actual call site, shapes/layouts, numerical oracle, complete callable timing | Local correctness and a screening gain |
| Layer/module | Producers, consumers, state changes, preparation and materialization costs | A candidate integration boundary |
| Complete target workload | Registered gate, frozen real-output comparison, primary metric and guardrails | Eligibility for independent source admission |

Record the native complete-request profile before prioritizing a local change.
Separate dispatch work, overlapping GPU spans, host gaps and request wall time.
A sampled kernel share is not automatically recoverable critical-path time.
If attribution is missing, prepare a bounded diagnostic instead of inventing
headroom. Include model loading and diagnosis in the campaign resource budget,
even when the declared steady-state timing boundary excludes them.

## 2. Make the production ABI reproducible

Describe each input/output/state object: shape and supported range, dtype,
device, element/byte stride units, alignment, storage/export offset, aliasing,
mutation rights, owner, preparation, reset, reuse condition and last use.
Record scalar parameters, masks, cache lengths, stream/completion semantics,
graph mode and any output lifetime beyond the next call.

Capture this evidence at the actual selected call site. Saving/loading tensors
can normalize their layout. Either retain the real live tensors or prove that
reconstruction preserves the required layout and storage semantics; matching
values and shapes alone is insufficient. A zero-copy export must fail rather
than silently copy when unsupported. Distinguish an exported byte offset from
an original allocation offset; label unavailable metadata unknown and explain
whether that blocks the proposed change.

Declare unsupported shapes/masks/state modes explicitly. Exercise applicable
tail lengths, mask types, strided inputs, changing values, input immutability,
retained outputs and numerical extremes within the declared envelope. Check a
known corrupt output is rejected. Do not broaden the implementation contract
to every attention variant just to fill a checklist.

Pin preparation/JIT/cache lifetime. Any conversion, packing, copy, allocation
or reset required on the production call must be included at its true frequency.
Candidate source can span the contract's exact allowed paths; EngineTailor does
not impose the CLEF prototype's single-file submission restriction.

## 3. Prove skill and tool readiness in the worker checkout

Use the repository's canonical skills and their committed discovery projections:

| Need | Source or requirement |
|---|---|
| Boundary, ownership and hypothesis | `skills/enginetailor-engine-design/SKILL.md` |
| Evidence altitude and available target tools | `skills/enginetailor-profiling/SKILL.md` |
| Iteration and confirmation reserve | `skills/enginetailor-hillclimb/SKILL.md` |
| Registered acceptance authority | `skills/enginetailor-acceptance/SKILL.md` |
| CUDA timeline/kernel diagnostics | Applicable repository Nsight skills, actual installed tools and broker lease |
| Metal diagnostics | A pinned installed `metal-profile-report` skill or reviewed equivalent collector; explicitly record missing availability |
| Mechanism and failed-transfer retrieval | `recipes/INDEX.md`; optionally pinned Metal KernelWiki / engine-optimization-recipes installations |

Run `bash scripts/sync-skills.sh --check` in the actual dispatch checkout.
Authored skills live under `skills/`; update projections through the sync script,
not by editing their copies. Host-global installations are not proof that a
remote worker, sandbox, generated `base` or native executor can access them.
External skills need resolved paths, versions/source hashes, dependency closure,
access verification and a CPU-only command smoke receipt in that environment.
Do not commit a maintainer's absolute home-directory symlink as a portable skill.

Record three separate facts: installed, discoverable/readable by this worker,
and read/used for this decision. Startup smoke proves the first two only.
Cite consulted recipe IDs, ANTI/CONDITIONAL preconditions and corrections in
the hypothesis. Skill text and historical wins grant neither device authority
nor a new threshold. Missing optional retrieval is explicit; missing a tool
required for the declared diagnostic blocks that stage.

## 4. Put profiling under the existing owner

Before collection, fill the stage table with the exact registered command or
request schema, collector source/version, candidate commit/digest, case/input
hash, diagnostic question, owner, device lease, queue/run deadline, attempts,
memory/trace-size cap and cleanup policy. Capture **and replay** serialize with
timing on the same physical accelerator; worker slots are not device capacity.
On broker-managed CUDA hosts use `gpu-run`; on Metal use the campaign's existing
trusted executor and shared Metal lock. A missing API is not permission to
launch a profiler beside the worker or add a second scheduler.

For Metal, CPU-only doctor/help checks establish CLI availability. A supported
MLX capture can bracket a representative warmed full request or a selected
operator; label which. Preserve lazy evaluation and compilation boundaries:
adding an `mx.eval` after every operation changes the workload. `gpudebug` may
replay a `.gputrace`, so apparently read-only inspection still needs the lease.
NCU counters and IKET's CUDA instrumentation are not portable Metal APIs.

Keep raw trace/export, exact argv/environment/version/exit status, source and
input bindings, export schema/units/clock/row scope, normalized events and the
interpretation together. Report `tool_starts`, `capture_valid`, `export_parsed`
and `bottleneck_attributed` separately. Missing names, empty tables or absent
counters are unknown/failed evidence, never zero GPU cost. Preserve failed
captures. After uncertain timeout cleanup, stop device reuse until the owner
checks that job's processes/replayer; do not kill unrelated jobs.

Profiled latency cannot establish an optimization win. Re-run the original
unprofiled measurement and registered correctness protocol for acceptance.

## 5. Calibrate the apparatus before comparing candidates

Freeze native/native controls on the same inputs, state, graph and device.
Predeclare warmup, sample count, balanced/randomized pairing, aggregation,
dispersion reporting, drift rejection, directional statistic and stopping rule.
Keep raw absolute native/candidate times, pair order, medians, spread/CV and
paired outcomes per workload case. Reject invalid apparatus rather than turning
noisy data into a win or a negative mechanism result.

Bracket candidate measurement with native controls and check both control-pair
noise and shifts in native latency. Keep thermal/resource/runtime conditions
comparable. Reserve a feasible independent paired confirmation at the exact
candidate, baseline, workload and protocol before spending the search budget.
Do not add repeats until a result happens to pass; any sequential sampling must
be prospectively defined. Recalibration requires an explicit new protocol version
and fresh comparable evidence, not silent replacement of the old control.

**No universal effect-size floor.** EngineTailor permits a stable positive
`ENABLE`, including sub-1% gains, under its prospective paired rule and guardrails.
An apparatus drift tolerance is not a minimum required speedup. Do not import
CLEF's 1% floor, 5% CV cap, five pairs, or KDA's task-specific tolerances as
defaults. An optional major `WIN` bar remains distinct from source admission.

## 6. Keep iteration inside the campaign lifecycle

The manager owns direction selection and repeated task dispatch. A worker runs
its bounded contract; the supervisor independently verifies and integrates.
A task may permit several local candidates within its cap, but cannot spawn
the next task or renew the campaign. Native/Humanize packages use their pinned
external service contract; this guide does not convert them into compiled tasks
or imply that either executor implements the other's endpoints.

For each trial retain: stable request ID, hypothesis/falsifier, exact parent and
candidate commit, input/oracle/protocol hashes, stage, raw artifact paths,
terminal status, consumed attempts and remaining budget. Preserve failures and
aborts. Bind confirmation to the successful exact-source screening receipt;
changing source or cases invalidates that chain. Reconcile authoritative receipts
on resume, reuse completed work and investigate incomplete attempts before retry.
Changing agent/model/session cannot reset counters, source cutoff or hard end.

The manager's evidence table distinguishes invalid, incorrect, inconclusive,
locally promising, independently qualified, dominated and conditional candidates.
A per-case Pareto set can guide selection, but is an advisory record, not a new
compiler verdict or an automatic runtime switch. Preserve the qualified incumbent
and required rollback; local winners remain pending full-target acceptance.
Compare the proposed result against the incumbent while retaining the immutable
original correctness corpus and dispatch-time comparison contract.

Use the registered complete-workload gate and real-output semantic review before
independent integration. Final target qualification and publication follow the
[target lifecycle](TARGET-LIFECYCLE.md). Archive rejected diffs/evidence and
transferable recipe lessons; do not accumulate every trial as maintained runtime
source. Exhausted budget means incomplete/STOP, not scientific saturation.

## 7. Review before dispatch

- [ ] Boundary, actual call site, original corpus and recoverable-cost evidence pinned.
- [ ] Live layout/state/lifetime evidence and correctness/negative controls specified.
- [ ] Required skills visible in the worker; tool smoke and limitations recorded.
- [ ] Every diagnostic stage maps to a real authorized API, lease, cap and cleanup rule.
- [ ] Native/native calibration, drift rule and feasible independent confirmation fixed.
- [ ] Trial IDs, failure accounting, incumbent/rollback and resume behavior explicit.
- [ ] Full-target numerical/semantic/performance authority remains unchanged.
- [ ] Strict task compilation passes; no new prose field is claimed to be enforced.

KDA source: [task design guide at e99a6ce1](https://github.com/qhy991/KDA-Internal/blob/e99a6ce1f0ea69101bb03904b00d39ade988e708/docs/kda-task-design-guide.md).
The transferable parts are production ABI, evidence stages, noise controls and
source-bound iteration. EngineTailor's E2E authority, stable-gain policy, campaign
roles and backend-specific execution remain authoritative.
