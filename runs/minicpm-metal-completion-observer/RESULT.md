---
slug: minicpm-metal-completion-observer
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: validated_production_observer_cases
metric_before: 0
metric_after: 0
metric_direction: higher
sla_target: 6
metric_level: L1
cell: minicpm5-m4-agent-v1
gate_module: enginetailor.models.minicpm.gate_ane
precision: mixed
fp8_baseline_attr:
recipe_outcomes:
candidate_commit: 705aa2a639c2903e4fa2becb5fdd6475c8214ac3
observer_readiness_sla_met: false
direction_id: minicpm-metal-completion-observer
direction_outcome: PARKED
direction_reason_code: IMPLEMENTATION_BLOCKED
direction_reason: The one complete observer collection preserves all production outputs/state and passes disturbance screens but observed gate/control contain264 event-only encoded-zero callbacks rejected by the frozen validity rule.
direction_evidence: RESULT.md,runs/minicpm-metal-completion-observer/observer/result.json,runs/minicpm-metal-completion-observer/observer-independent-audit.json,runs/minicpm-metal-completion-observer/invalid-callback-rows.json,runs/minicpm-metal-completion-observer/semantic/receipt.json,runs/minicpm-metal-completion-observer/resource-cleanup.json
direction_reopen_trigger: Only a separately manager-reviewed and registered observer design with prospective event-only clock accounting and complete tiny/gate/control/six-cell validation may reopen this instrumentation block; no repair/relabel/retry of this consumed task.
summary: Read-only STOP at unchanged705aa; readiness0/6 due180gate+84control encoded-zero callbacks despite valid production traces all24answers/state and six disturbance screens; incumbent quality/control/fresh16 review pass.
---

The single immutable observer diagnostic finished, but **observer readiness failed**:
`ready=false`, `validated_cases=0`, against the required six. This is a completed
negative readiness result, not an interrupted draw. All required tiny, observed
quality/control and fresh A1/B1/B2/A2 arms ran exactly once. The retained-source
numerical and semantic checks pass. No source/default change, speed admission,
empty/report-only commit, root tracking/test/recipe change or remote action was made.
STOP/archive_only, default_on:false and strategic_merge:false remain mandatory.

## Contract, trusted incumbent and clock

Read .task-contract.json first, TASK.md, AGENTS.md, CONTRIBUTING.md, philosophy,
target organization, the five requested skills and Metal collection/analysis
references. This is a WORKER measurement task on task/minicpm-metal-completion-observer.
The v2 contract has no legacy warnings or unknown benchmark fields. Its target
is MiniCPM5-2B / Apple M4 / longctx-v1-b1-ctx8320-o128, higher validated cases,
one repeat, mixed selected precision. Historical agent-v1 labels in intake/cell
metadata do not replace the six-cell longctx workload. The separate agent suite
retains its own frozen protocol.

The original dispatch deadline is2026-10-29T06:38:09Z, including lock waits,
collection, review/report and supervisor-observed handoff. Diagnostic cap1200s
was unchanged; actual diagnostic elapsed739.074707s, started05:42:01.347610Z,
last arm ended05:54:19.452994Z. Setup began after dispatch05:38:09Z. Quality
then ran sequentially under both locks. Reporting leaves over30minutes for
handoff and supervisor polling; no clock/count reset or shortened acceptance set.
Actual argv/PIDs/start/end are in observer/*.process.json, observer-resource.json,
quality-stages.json and resource-cleanup.json.

Trusted submission_preflight was invoked from this worker's permissions and
returned not_configured: trusted-judge.json is absent. Therefore an external
best action is unavailable, rather than an invented evaluator PASS. Worker HEAD
and dispatch base705aa2a639c2903e4fa2becb5fdd6475c8214ac3 were reconciled with
campaign integration_head and the green exact-source independent compose receipt;
its raw stdout/stderr hashes and sizes were checked. See verified-incumbent.json.
`runs/LATEST.md` and prior local handoffs were absent. Controller TRACKING.md
explicitly permits local tracking and prohibits remote work; it was reused.

## Reuse, evidence and falsifiable hypothesis

Skimmed recipes/INDEX.md and relevant MiniCPM/Metal EXPERIENCE history. Consulted
metal-shader-registration-history (CONDITIONAL): registration/capture data and
command-buffer spans cannot establish a physical ceiling. No new capture was
run. Consulted decode-retirement-overlap-device-feedback (WIN): preserve the
accepted one-cache device-feedback Session, logical offsets, pending lookahead
and untimed final drain; no retained old KV handles or per-op barriers were added.
The TASK recipe_ids set is none, so machine recipe_outcomes is empty.

Read the manager's design review, acknowledged CPU-build job/result/handoff,
actual native source and Python consumer. Old NSProxy/launcher/descriptor failures
and the older >1.03 observer disturbance remain failed evidence, not current-tip
measurements. No old route was retried. The source, binary and consumer bindings
were checked before/after execution and preserved with CPU build streams/exports
in preparation/ and preparation-manifest.json. Exact native SHA is
2fc65e358ade2cc4562dc77615eae1a58cedbc503daca5ee8b50457386dc8911,
binary SHA171d78b607add4fc5874584631ceef8de0a36c28a78b03d5462d1ae94f99cfff,
consumer SHA0fe2ffe92dcacf9a74dc0c5b7c03b9253794ccd7b9616c191aa62585bc968357.
No input was edited, recompiled, replaced or retried. Supplied CPU host evidence
is nominal thermal0 and the pinned Python3.13.3/MLX0.31.2/MLX-LM0.31.3 environment;
model SDKROOT26.5 and snapshotf974000 remain selected. Compilation used the already
reviewed helper-only SDK27, not a model/global SDK change. No install/download,
package mutation, CUDA vendor probe, injection or permission change occurred.

Hypothesis (saved prospectively in hypothesis.md): actual-object public-method
forwarding plus scalar-only callbacks preserve full answers and all42-layer
scalar metadata, produce complete valid host-contained clocks, release within64KiB
and cache0, and pass geometric B/A<=1.03 in every cell. The full-set timestamp
validity falsifier fired. Top shader kernels, physical wall/busy share, traffic
and removable model cost remain **unknown**. No speedup was coded; no unrelated
Qwen/CUDA profiler, benchmark progress script, new longctx performance draw or
frozen FP32/reference collection was run.

## One fixed collection and observed failure

The exact registered command, under orchestrate.lock_run holding BOTH
/tmp/enginetailor-metal.lock and ~/.cache/enginetailor/metal-measure.lock, was:

```sh
python /Users/haiyan-mini/Agent4Kernel/et-minicpm5-ane-ctx/EngineTailor/campaigns/minicpm5-m4-decode-20261029/preparation/completion_clock_observe.py --binary /var/folders/nz/_d30_pdj29d06hr6fmkv3_sw0000gn/T/minicpm5-completion-cpu-bishn3y6/completion_clock.dylib --binary-sha256 171d78b607add4fc5874584631ceef8de0a36c28a78b03d5462d1ae94f99cfff --expected-commit 705aa2a639c2903e4fa2becb5fdd6475c8214ac3 --out runs/minicpm-metal-completion-observer/observer
```

ENGINETAILOR_PYTHON was the pinned absolute venv interpreter. The archived resource
monitor was reused with this slug/deadline/command and a stdlib-only import check.
The observer parent remained CPU/stdlib-only; the private library loaded only in
its selected disposable children. No nested locks or second resident model.

Tiny A/B outputs match all1024 values; two callbacks complete with valid positive
clocks and zero release memory. Observed trusted gate prints GATE PASS and observed
negative control prints CONTROL PASS. All four six-cell arms then finish normally,
each warming every production shape and generating full128 greedy tokens with EOS
ignored. Each request consumes127 native Session.decode_top1 calls; the ordinary
pending lookahead drain remains outside TPOT. Metadata reads are scalar and outside
the timed interval. No failed arm was replaced.

All selected callback counters reconcile submitted=completed=raw rows, unique IDs,
pending=0, dropped=0 and uncommitted_count=0, on observed concrete class
AGXG16GFamilyCommandBuffer. Raw counts classify as follows:

| Child | Completed rows | Positive | Empty-zero | Strict-invalid |
|---|---:|---:|---:|---:|
| tiny-B | 2 | 2 | 0 | 0 |
| observed-gate | 53117 | 43211 | 9726 | 180 |
| observed-control | 36240 | 28761 | 7395 | 84 |
| B1 | 60916 | 48047 | 12869 | 0 |
| B2 | 60916 | 45418 | 15498 | 0 |

The180 observed-gate and84 observed-control strict-invalid rows are ALL
compute_factory_calls=0, blit_factory_calls=0, event_api_calls=1, status4, with
finite ordered host-contained GPUStartTime=GPUEndTime>0. Their only rejection
reason is encoded_zero. The current rule explicitly rejects a zero span with an
observed event call, so these are not relabeled empty and cannot be removed.
Signal versus wait is not distinguished by this counter; hardware causality is
unknown. Completed status and balanced callbacks do not override this condition.
Every invalid row is retained in the original trace and invalid-callback-rows.json.
The separate worker raw-row audit agrees exactly with the immutable reducer.
This is instrumentation validity failure, not a numerical model failure.

Both production traces themselves have zero invalid rows and positive records in
all six phases. Their spans/unions/intersections remain command-buffer quantities,
limited to observed objects. Even their apparently large host-window coverage
establishes neither shader work, GPU busy, physical traffic, host idle nor removable
cost. No posthoc clipping, offset fitting, raw deletion or data relabeling was used.

## Full outputs, scalar state and diagnostic disturbance

All24 measured answers, all24 warmup token streams and every42-layer before/after
metadata record agree across A1/B1/B2/A2 and with exact705aa accepted qualification.
Each measured answer contains128 tokens. Before logical offsets are the input
lengths; after offsets are input+127, with the selected pending-state semantics.
All key/value shapes, dtypes, layer offsets and pending flags are retained, without
holding model arrays. Full pairs are in production-answer-pairs.json and each arm.
I read the complete accepted/A1 texts; complete token/text identity binds every
other fresh arm to those read answers. Existing document truncation, financial
arithmetic expressions and post-EOS fragments are inherited unchanged.

TPOT milliseconds per consumed token (diagnostic only):

| Cell | A1 | B1 observed | B2 observed | A2 | Geometric B/A | <=1.03 |
|---|---:|---:|---:|---:|---:|---|
| documents-1024 | 45.411442 | 45.227877 | 46.030103 | 45.495165 | 1.003826831 | PASS |
| documents-2048 | 46.931012 | 46.622301 | 47.015519 | 47.250457 | 0.994224600 | PASS |
| documents-4096 | 49.156394 | 49.233783 | 49.312447 | 49.464721 | 0.999245247 | PASS |
| documents-8192 | 53.540036 | 53.466117 | 53.869812 | 53.824844 | 0.999726792 | PASS |
| agent-4096 | 49.150927 | 49.861190 | 51.684388 | 49.647527 | 1.027652639 | PASS |
| agent-8192 | 53.371931 | 54.004596 | 54.766267 | 53.491297 | 1.017826864 | PASS |

Every fixed disturbance screen passes, including max1.027652639. This is neither
calibrated noise nor stable source gain; no performance acceptance claim follows.
Validated readiness remains0->0 because the full registered set fails. Every
production arm releases to8 active bytes and0 cached bytes, within the fixed64KiB
bound.

## Retained-source quality and semantic review

Initial/final trusted guard and CPU smoke PASS. Separate unobserved incumbent
`python -m enginetailor.models.minicpm.gate_ane --variant=candidate` prints GATE PASS;
the exact --negative-control command prints CONTROL PASS. Confident agreement is
1.0 overall and per covered language, before(observed)->after(unobserved)1.0->1.0.
RMS errors are unchanged: documents1024 0.021166676718 against0.021558138165 budget;
documents2048 0.019844648415 against0.021161104613 budget. Public known answers,
corruption and realistic degradation controls pass their unchanged checks. This
gate's frozen FP32 scope remains the two short cells; no long numerical bar is
invented.

Fresh16-agent outputs were collected through the absolute trusted semantic_compare
entry against frozenbc6f948b/public, with candidate705aa and identical suite,
inputs/settings/snapshot. Every complete original/candidate pair was read with
its request. Review records13identical,3equivalent,0uncertain,0regression and
0pending. Changed cases:

- code-zh-fix: `This returns` -> `This function returns`; exact sorted(items)
  code and input-immutability meaning remain.
- retrieve-zh-exception: `无法进行文档分区的重建` -> `无法进行任何重建操作，直到该异常解除`;
  same local-index blocker, Mira, restored snapshot/checksum condition and temporary
  rebuild prohibition. It does not introduce a claim about unrelated services.
- history-en-plan: `Finalize and commit` -> `Update docs if needed`; the requested
  brief three-step plan, offline validation and full destination remain. Commit was
  not required, and neither answer performs an action. Prior proposal omission is
  inherited rather than a newly executed write.

Inherited original defects (preview dry_run=false, incorrect None equivalence,
missing owners and ignored Chinese path correction) remain explicit in review.json.
The trusted check prints SEMANTIC REVIEW ACCEPTED and binds this exact source,
frozen corpus and fresh outputs. See semantic/receipt.json, pairs.json, review.json
and semantic-validation.log; no old receipt was copied or corpus re-frozen.

Prior independently green exact705aa six-cell/512-position qualification is cited
via qualification-reference-manifest.json and verified-incumbent.json. Its four
long BF16-reference cases contain511/512 top1 matches and finite per-position
errors with external-array bindings. Those prior metrics are provenance for the
unchanged version, not a new collection or this observer's numerical PASS.
Independent supervisor verification/archive of this task is still separate.

## Resources, disposition and handoff

Both lock sets were held throughout their stages and are now released/reacquirable.
All owned children exited; final weight-file holder check finds no resident model.
No resource/deadline stop occurred. Peak observed charged process footprint over
both collections is9157645424bytes (<12GiB); diagnostic peak8269043256bytes.
Diagnostic swap growth0MiB; overall final swap change-8MiB; diagnostic minimum free
disk45603827712bytes (>8GiB), nominal thermal0 throughout. All samples, actual
argv/PIDs/times and cleanup are retained. No service, capture/replayer or observer
child remains resident. The shared venv, protected tools and tracked source are
unchanged, with HEAD exactly at dispatch and zero worker source commits.

The finite hypothesis is rejected for this immutable observer/full acceptance set.
Park this instrumentation direction for its event-only clock-validity block;
public-clock API capability and broader model optimization remain open questions.
Only the manager may review/register a distinct bounded observer design and
prospective event-only accounting, then require the complete tiny/quality/control/
six-cell protocol again. This task grants no repeat, alternative observer, changed
rule or optimization. Broader donation-safe physical/kernel attribution and common
coverage remain incomplete, not saturated or abandoned.

A transferable worker-local mechanism draft is retained only under
runs/minicpm-metal-completion-observer/recipes/event-only-zero-completion-spans.md.
It distinguishes hypotheses, local measurement and pending independent acceptance.
No root recipe/INDEX change is owned by this measurement task. All raw files are
below the unchanged50MiB/file cap (largest about15MiB); raw evidence is retained
inside ignored runs rather than moved/deleted. RESULT.md and all evidence remain
uncommitted for supervisor archival. The requested round_progress handoff and
worker_handoff readiness check follow report completion.

TASK-DONE minicpm-metal-completion-observer
