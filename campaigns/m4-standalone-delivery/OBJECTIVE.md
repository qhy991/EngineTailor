# Bounded M4 standalone delivery campaign

Status: preparation draft; not a qualification receipt. The parent adopts the
numeric packaging SLA and paired tolerance below under the user's authorized
minimal-deployment goal. Read PACKAGING-PLAN.md and resolve every pending source
or evidence binding before dispatch; no additional human approval is required.

## Fixed target and purpose

Target id: `qwen3-06b-m4-bf16-p512-o128`.
Model: Qwen/Qwen3-0.6B revision
`c1899de289a04d12100db370d81485cdf75e47ca`.
Hardware: Apple M4 GPU, 16 GiB unified memory, macOS arm64.
Workload: BF16, B=1, P=512, O=128, maximum context 2048, greedy non-thinking;
127 synchronized decode calls per timed sample, two warmups, five repeats.

Produce the same accepted engine as a standalone deployment closure, removing
the historical variant registry and unrelated research/backend dependencies.
Retain the accepted decoder-block compilation and numerical behavior. This
campaign claims packaging improvement only; it does not claim new inference
speedup or completion of a new optimization search.

## Source and authority boundary

Seed from exact reviewed main commit `7713698bbaa160353a7a47e6daec5d288ec0ad59`.
Before initialization, trusted support/reference/gate/benchmark/semantic
adapters land separately with parity evidence. The seed's
`enginetailor/models/mlx/m4/engine.py` is a reviewed baseline bridge re-exporting
the previously qualified legacy `MlxRunner`. Both baseline and candidate use
the same gate_m4/bench_m4 commands; the candidate changes only engine.py,
kernels.py; m4/__init__.py prelands unchanged. No silent fallback to the bridge is accepted in
the resulting deployment. The candidate must not change the reference, judge,
gate registry, benchmark, semantic collector, suites or generation protocol.

## Packaging acceptance policy

This is the parent's prospectively adopted packaging-only acceptance amendment
for the user's minimal-deployment objective. It does not relax any optimization
speedup criterion. Its numeric size SLA is carried in the compiled TASK's
policy.win_bar; timing remains a separate measured guardrail.

- Delivered closure contains at most 32 regular Git files and 300,000 total
  uncompressed Git blob bytes, including generated launcher/manifests/docs,
  dependency pins and license. Existing delivery is reported as 41 files and
  384,711 bytes; bind and independently recount its exact commit before use.
- There are zero transitive runtime imports of the legacy variant registry,
  rejected alternatives, CUDA model code, other models or campaign/agent
  machinery. Required trusted reference and verification tools are retained.
  Count external dependencies separately; do not claim downloaded model
  weights or installed third-party packages are included in Git blob size.
- Registered numerical gate and corrupt-output control pass. Every complete
  answer in the frozen original suite must match its original token ids and
  decoded output for this extraction-only task. Record agent review of all
  complete pairs. A mismatch is STOP pending investigation, never a rewritten
  original or a relaxed judge. This is an additional extraction invariant,
  not a change to the general semantic equivalence policy.
- Packaging latency tolerance: two independently collected fixed sets of five
  AB/BA alternating blocks. For each set, median(candidate_ms / baseline_ms)
  <= 1.01 and every pair ratio <= 1.03. These declared engineering tolerances
  permit up to 1% median and 3% individual measured slowdown; they do not prove
  a positive gain or statistical equality. Freeze these bounds before dispatch;
  do not revise them after viewing results.
- Both paths retain BF16 weights, source-bound snapshot, cache lifecycle,
  synchronization, prompt and stopping semantics. Record peak memory and
  setup cost; an unexplained material change blocks acceptance.

Use verdict ENABLE only under the reviewed packaging policy, with
strategic_merge=true and complete evidence. Report closure-size success and
latency tolerance separately. Do not report a speedup WIN or repurpose the
latency `sla_target` field to encode a byte-count requirement.

## Budget and dispatch ownership

At most two registered worker tasks, one active worker at a time, four hours
campaign wall time, 90 minutes per worker. First task is one packaging source
candidate; second is final read-only qualification from the independently
verified and merged exact integration tip. No third task, source pivot,
self-dispatch, hidden redraw, model download or optimization search.

The durable campaign manager is the sole dispatcher. The parent prepares
intake/evidence/bindings and starts the normal loop, then observes. Before any
dispatch or redispatch, the manager reads current campaign state and looks up
the two fixed slugs. Already registered tasks are followed through verification
and archive; they are never duplicated. It may not substitute a different task
or alter compiled contracts. If prerequisites are missing, report the exact
missing artifact and do not consume a worker slot.

Keep both tasks in correctness_baseline (floor 0.2); this campaign verifies an
existing engine's delivery, not a repeat of all optimization phases. On two
completed task slots the normal supervisor budget rule can produce
stopped_incomplete. Retain unresolved search coverage honestly. An exact-tip
green final qualification permits normal source promotion and deployment;
stopped_incomplete does not mean the engine failed correctness or the frontier
was scientifically closed. If Task 1 fails, do not spend Task 2 qualifying a
different implementation; report failure within budget.

Only after source promotion: publish the reviewed minimal schema-3 closure,
qualify its public entry on the exact M4, compare the frozen originals again,
then replace the remote target. Keep the previous qualified remote version
until all these checks pass.

## Concrete launch instructions

The baseline source pin is7713698bbaa160353a7a47e6daec5d288ec0ad59.
Use the two existing TASK drafts. Candidate TASK is ready after strict validation;
bind only the final TASK's verified-integration/result placeholders after Task1.
Apply the exact archived candidate.patch in the dispatched task worktree with
git apply; the two runtime files and extraction test are the only source edits.
Run its34 CPU tests plus smoke. Prepared source is input, never accepted evidence.

Semantic collector runtime ismlx-m4, baseline variant public and candidate fusion.
Reference is the absolute main-checkout original-public-output directory via
ENGINETAILOR_SEMANTIC_REFERENCE. Both public and accepted fusion originals were
collected before any candidate dispatch and all16 match previous immutable
originals exactly (baseline-answer-parity.json). Never regenerate either corpus.

Run scripts/check_m4_packaging.py directly (it owns the Metal lock), one fixed
set per invocation. Use the immutable preparation worktree as A:
/Users/haiyan-mini/.codex/worktrees/m4-standalone-delivery/EngineTailor
It remains clean at7713698bbaa160353a7a47e6daec5d288ec0ad59 throughout qualification.
Worker collects its set; manager independently collects confirmation on the
exact committed worker source before final promotion. Each reports PASS only
under the declared thresholds. Automatic gate verification alone does not
establish these extra packaging criteria. Do not promote without both sets.

The trusted closure command ispython -m scripts.audit_m4_closure --source-root
<candidate-worktree> --spec <main-root>/campaigns/m4-standalone-delivery/target-spec.json
--output <fresh-path>. It rejects the legacy bridge and historical imports.
Its size bound is conservative; published files must be recounted exactly.

After independently accepted Task1, bind the final read-only TASK to its exact
integration SHA and archived RESULT. Use the same immutable A for timing; no
new source change. Let the supervisor archive final qualification. Stop at the
two-task budget; preserve incomplete optimization-floor coverage honestly.
The parent chat owns final source promotion/publication/push and branch cleanup
after independently checking evidence. Manager must not push or invent a new
campaign/task after this bounded delivery check.
