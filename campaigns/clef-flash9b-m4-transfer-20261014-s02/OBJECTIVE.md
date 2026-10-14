# CLEF M4 renewed bounded attempt — 2026-10-14

User asked to inspect baseline/results and continue feasible optimization on this
M4 mini using existing local weights. The prior s01 window expired. This is a
new two-hour attempt, not a clock reset, source acceptance, or retry of a tested
candidate. Preserve both prior escalations and failed preparation as history.

## Fixed target and resources

Target ID clef-flash9b-4bit-m4-text-b1-4k-v1. Model
mlx-community/clef-flash-4bit revision b5adbe2c3a95200d4bf04a0727c8ec457157d5e1.
Use only /Users/haiyan-mini/Agent4Kernel/models/clef-flash-4bit-b5adbe2;
no download, duplicate, precision downgrade, batch change or input truncation.
M4 Mac16,10/16GiB, serial text-only SystemOne decision classification <=4096
encoded tokens; retain complete joint head, logits, probabilities and ordering.
MLX0.32.3/MLX-LM0.32.0/MLX-VLM0.7.4 in clef-m4-env. Prior environment.lock.txt
and local-weight-verification.json are available in the s01 campaign.

## Scope and budget

At most2 hours, one worker, at most3 formal tasks, at most one optimization
candidate. Reserve30 minutes for independent verification/archival. First
repair the trusted preparation, collect a genuine stock M4 baseline and a
source-bound MLP profile; only then choose whether evidence justifies a candidate.
Source edits use proper campaign/task worktrees. No remote push.

The user's continuation request authorizes necessary routine infrastructure
repairs to make this new M4 experiment executable. The orchestrator may author
and independently review scoped CLEF controller registration, protected paths,
precision mapping, smoke/default entry and immutable evidence/semantic checks.
These are trusted bootstrap work, separate from candidate authoring. Do not
ask for another routine permission merely because the earlier review used
'owner authority'. Do not weaken numerical criteria or modify oracle semantics.
If repair is genuinely impossible within budget, report actual evidence, not
an inferred approval requirement. Keep candidate workers unable to edit judges.

## Exact failed preparation and required corrections

Read s01 manager-preparation/trusted-m4-bootstrap-v1/REVIEW.md and actual source
at eea83fe9. Its PREPARATION-RESULT.md 'IN PROGRESS' is stale: manager killed the
queued command before it acquired Metal. Zero device baseline, zero candidate
experiments, zero measured CLEF speedups. Do not reuse an absent original corpus.
The four meaningful bilingual suite inputs and byte-identical reference.py are
usable research inputs, not trusted outputs or an accepted runtime seed.

Fix and independently test all ten findings before device collection:
1. Use the admitted precision mlx_affine_q4_mixed_bf16 consistently with strict
   task compilation/intake; do not invent a new incompatible spelling.
2. Trusted gate/guard registration must be present in actual controller-root
   code, not only the candidate branch. Review a bounded infrastructure delta.
3. Registered smoke must work with independent verifier's zero-argument call.
4. Candidate vs stock mode and semantic-review requirement must be explicit
   trusted inputs; never inferred from an ambient variable stripped by runner.
5. Bind suite/originals/source/env/model hashes immutably. Candidate collection
   goes to its own evidence directory, never modifies the frozen originals.
6. Check complete SystemOne output semantics and review identity/method.
7. Diagnose the actual32-layer MLP/dequantization region, with perturbation and
   synchronization caveats; coarse backbone time is not MLP headroom.
8. Implement the prospectively fixed paired benchmark and independent repeats.
9. Run global CPU smoke in /Users/haiyan-mini/Agent4Kernel/.venv/bin/python with
   Xcode clang++ and matching SDKROOT; MLX-only env is for target execution.
10. Cover strict compile, default smoke, guard protection, mandatory semantic
    review, original tamper rejection and negative control through real entries.

Use an isolated infrastructure author and an independent review before adoption;
keep exact failed and repaired diffs plus tests. Do not commit unqualified
candidate runtime to main. The upstream stock reference is sacred.

## Experiment plan

Refresh/register the existing exact-target ecosystem intake if still valid;
read relevant sources, recipes and unsuccessful CLEF r01-r06. No redundant
whole-corpus retrieval is needed when unchanged sources are cited properly.
Freeze stock outputs for this new source-bound M4 experiment once, before any
optimization edits. Read complete original/candidate pairs, not keyword probes.

Prospective numerical checks retain finite normalized complete vectors,
maxabs<=1e-3/meanabs<=1e-4 probabilities, exact question/option order and zero
changed top labels on the frozen suite; full SystemOne validation and corrupt
negative control are separate requirements. This small suite is not old542-case
or general model qualification. Any uncertain semantic case blocks acceptance.

Only proposed direction: same-model per-call dense MLP preserving checkpoint
quantization and including all required dequantization/temporary lifetimes in
complete request timing. Read actual343936c1 mechanism and M4 profile before
selecting it; no static BF16-resident substitute. If no credible removable MLP
cost exists, stop after useful baseline evidence. Do not repeat M1 r01-r06,
GDN b/a packing, compile scopes or stream tuning without a distinct causal basis.

Freeze5 randomized paired AB/BA repeats per selected short/long workload before
candidate measurements: every pair and median gain positive, no quality or
memory guardrail failure; independent5-pair confirmation required. No arbitrary
positive effect-size threshold for ENABLE. Preserve every timing, failed control
and uncertainty. Candidate selection after a profile is not source acceptance.

## Execution and completion

All model loads, GPU compilation, correctness, profiling and timing acquire
/Users/haiyan-mini/.cache/enginetailor/metal-measure.lock with finite queue and
inside-lock deadlines. Check current owner. Stop broad CPU work before timing.
No competing schedulers, altered lock policy or system memory-limit workaround.
Manager tracked Goal + supervisor + campaign start remain required. Work through
normal preparation/dispatch/verify/archive interfaces. Give concrete progress
and terminal report; incomplete search is not saturation. Delivery requires
normal exact-source qualification and cannot be invented from an operator pass.

Prior KerSor repair remains in place:329 focused tests passed. Full repository
run had3161 pass/10skip/842subtests pass and one candidate-loader test failure;
this does not qualify or disqualify CLEF. Do not expand this attempt into fixing
that unrelated test unless it demonstrably blocks the required execution path.
