---
slug: clef-whole-forward-explore-r1
verdict: STOP
gate: n/a
default_on: false
win_bar_met: false
strategic_merge: false
regressions: No default runtime change; full-model correctness and performance unrun.
metric_name: screen6_geomean_request_ms
metric_before:
metric_after:
metric_direction: lower
metric_level: L1
cell: clef-flash9b-m1pro-text-b1-4k
gate_module: enginetailor.models.clef_flash.explore_gate
precision: mlx_affine_q4_g64
recipe_outcomes: compile-fusion-of-parity-mandated-seams=NOT_APPLICABLE;torch-compile-fusion-reopens-graph-replay-stop=NOT_APPLICABLE
direction_id: clef-whole-forward-compile-r1
direction_outcome: PARKED
direction_reason_code: IMPLEMENTATION_BLOCKED
direction_reason: An opt-in whole-forward prototype passes reduced-fixture and isolated-head prerequisites, but target graph execution, request fidelity, latency and memory remain unverified under the zero-model-call contract.
direction_evidence: RESULT.md,runs/clef-whole-forward-explore-r1/PLAN.md,runs/clef-whole-forward-explore-r1/samples.jsonl,runs/clef-whole-forward-explore-r1/interface-probe.json,runs/clef-whole-forward-explore-r1/completion-evidence.json
direction_reopen_trigger: Owner repairs the protected campaign binding and dispatches a separate exact-source evaluation with the frozen original corpus and shared20-call budget; first establish actual whole-backbone compilation and bounded memory.
summary: STOP with zero complete-model requests; 48 isolated output pairs exact and seven interface checks passed; retain an opt-in prototype for separate evaluation without changing the accepted default.
---

Completed the bounded source/operator exploration. This is an archive-only STOP,
not a performance rejection or an accepted optimization. The registered gate,
screen6 metric, real-question probability checks, semantic review and model
corrupt-output controls were not run. There is no GATE PASS or end-to-end gain.
The implementation is credible but unqualified, so the direction is PARKED,
not abandoned.

Worker commit `0d6a753ea164a87412e7fa1be4ddd5d42469f1a1` changes only
`enginetailor/models/clef_flash/engine.py`. It adds
`load(snapshot, whole_forward=True)` as an explicit experimental selection.
The ordinary `load(snapshot)` keeps the dispatch-base execution, including the
per-call decoded MLP and 1 GiB cache limit. The CPU audit compares its default
function body with base `ef0b4421f2ffef73dc40dda7a6384415fa799e39` by AST.
No source may integrate from this exploration.

Memory and evidence preceded the hypothesis. I read the declared recipes and
index, EXPERIENCE.md, both historical MLP/block reports, the new ten-hour
campaign OBJECTIVE/PLAN/BASELINE-INHERITANCE, and installed Clef logits,
JointSchemaHead and Qwen3.5 backbone source. The old twelve-hour campaign remains
stopped; the new ten-hour continuation authorizes this task. Its protected
inherited gate still names the old namespace and deadline15:04:30 UTC.
TASK.md independently prohibits all complete-model calls in this exploration.

The inherited profile names MLP, GDN and full attention as the major consumers.
At T405/1873/3514, MLP totals are2220.355957/9722.896874/18506.994458 ms;
GDN totals868.905540/3828.296456/7849.426123 ms; full-attention totals
246.202334/1228.961207/2417.724209 ms. These synchronized interventions rank
consumers. They are not additive GPU shares or whole-request recoverable time.
The profile digest is in `completion-evidence.json`. No new full-model baseline
or profile was collected. The historical block wrapper reduced host construction
but failed completed-time screening and replaced original parameter objects.
Its captured-input wrapper was not repeated.

The one hypothesis was that explicit tensor inputs and weight arguments could
support a persistent backbone-plus-head compiler boundary while preserving
request values and original parameter objects. This trial reuses MLX0.32.3 and
the admitted mlx-vlm source. There is no custom MSL or new dependency.

`_WholeForward` supplies both parameter trees as explicit compiled arguments.
During tracing it binds those arguments to the existing modules, then restores
the original arrays in `finally`. It does not use MLX's captured `inputs` or
`outputs` containers. The interface returns tensors without persistent parameter
changes; internally, tracing temporarily mutates bindings. This is scoped to
serial requests and is not a concurrent inference design. Explicit packed-weight
arguments prevent the proposed per-call decode from depending solely on closed
constants. A changed synthetic Q4 bias produced changed outputs through the
already compiled function, equal to eager evaluation of those arguments.

The boundary calls the unchanged text `_hidden` implementation and a tensor
adapter of the complete joint head. Question and option token indices, token
IDs and question types are arguments. The adapter preserves the head arithmetic
and cast order, uses ordered gathers in place of slices, and derives split sizes
from the current argument structure instead of GPU cumsum followed by `tolist()`.
Encoding and final output evaluation remain outside compilation. Positions and
text embeddings still come from the original `_hidden` path. No record, schema,
span start or token value is captured from a first request. Option counts and
span lengths determine shapes; changes retrace.

One compiler object is retained for the last argument signature. This bounds the
Python selection cache and favors repeated shapes. Variable schemas can incur
repeated compilation. The complete target graph, compiler memory and scheduling
of all32 layers' temporary decoded weights remain untested. Neither the tiny
fixture nor the isolated head establishes a model-scale memory bound.

The preregistered `PLAN.md` fixes shapes, seeds, orders, six pairs per condition,
checks and stop rules. `filter.py` first executes a reduced fake model with a
64-wide Q4 embedding, one per-call decoded projection and a32-wide joint head.
It is not the Clef backbone. Six conditions vary token count, question/option
structure and tensor values. All36 comparisons were byte-exact, including the
uncompiled gather adapter. Five traces cover the shape transitions; same-shape
changed values reuse the trace. All92 original parameter arrays kept identity.
Every saved changed-input output differed from the others.

The second filter loads only the actual243,538,016-byte checkpoint head. It uses
synthetic BF16 hidden states and a seeded synthetic Q4 lexical table, without
loading or executing the target backbone. All12 pairs at T33/T65 were byte-exact,
with zero probability error, preserved parameter identities and two traces.
The full raw logits and probabilities remain in `samples.jsonl`.

These are isolated completed-work milliseconds. Each steady column is the
median of five alternating pairs. First use includes tracing, kernel setup and
execution and is not pure compilation time. A is eager; B is compiled.

| Fixture | T | Options | First A/B ms | Steady A/B ms |
|---|---:|---|---:|---:|
| Fake, condition0 |32|2,3|1025.247 /3156.577|3.088 /2.003|
| Fake, changed values |32|2,3|2.955 /2.106|3.588 /3.137|
| Fake, longer |48|2,3|6.792 /8.474|5.052 /4.498|
| Fake, changed counts |48|3,2|3.350 /7.942|2.699 /2.285|
| Fake, one question |48|2|44.219 /537.774|2.323 /2.830|
| Fake, return to first shape |32|2,3|2.383 /4.347|3.579 /2.050|
| Isolated checkpoint head |33|2,3|24.285 /251.339|7.558 /7.049|
| Isolated checkpoint head |65|2,3|10.549 /10.466|8.204 /6.700|

Timing ranges and host-return times are in `timing-summary.json`; every raw sample,
including slower compiled samples, is retained. For the real head at T33 the
steady ranges were6.194–7.749 ms eager and5.849–7.216 ms compiled; at T65 they
were7.778–9.208 ms and6.429–8.885 ms. These overlapping, small-shape diagnostics
do not meet a model performance acceptance rule. Whole-request recoverable
overhead remains unknown. No pipeline census or speedup attribution was made.

Outputs were evaluated and the default stream synchronized before completed
timing stopped. Input preparation was outside timing. The eight-core host load
averages were3.42/6.05/16.65 at filter start. Shared Metal exclusion does not
eliminate desktop or thermal noise. Released active bytes ranged124222–124226
in the fake fixture and stayed243691584 in the isolated-head filter. Peak active
bytes were370688 and257192556 respectively. Those are small-fixture allocator
observations, not the campaign's complete-request2MiB growth check. Cache values
and first-use peaks are preserved per sample.

Seven additional untimed checks passed in `interface-probe.json`: explicit weight
dependence, retained outputs across changed values/shapes, three public-logits
cases using a fake tokenizer/backbone, overlength refusal, and exception-safe
parameter restoration on CPU. The interface cases cover question reordering,
sorted option IDs, boolean/choice/score questions and forwarding
`max_length=4096, truncate=False`. They retain exact encoded-record/output parity.
The initial exception fixture used the default Metal device despite the plan's
CPU wording. The preregistered supplement corrects that coverage with an explicit
CPU run; no timed sample was redrawn.

Provider work used the supplied `clef-flash-env/bin/python`, the exact supplied
snapshot and inherited `CUDA_VISIBLE_DEVICES=0`. Recorded hardware is Apple M1 Pro,
16GiB, and versions are MLX0.32.3, MLX-LM0.32.0, MLX-VLM0.7.4. Each process ran
through `orchestrate.lock_run --lock /tmp/enginetailor-metal.lock`, then the
evidence-local `run_bounded.py` with a300-second child timeout after acquisition.
Both provider experiments exited0. The old expired campaign timeout helper was
not used. No package, checkpoint, oracle, protocol, prediction entry or request
ledger was edited. There is no CUDA broker job on this local Metal lane.

Full-model requests were worker0/16, verifier0/4, total0/20. There was no target
backbone load and one isolated checkpoint-head load. Both old and new namespace
round ledgers and head files are absent. The original manifest hash remains
`fdc9b01dcc413703664a1ab795ef2bbd5144dda8e04d37f179c6813ccf482a96`.
No originals were recollected. All model numerical/semantic checks, the configured
gate, negative control, screen6 latency and independent anchor remain NOT_RUN.

Both declared recipes are NOT_APPLICABLE as direct performance transfers.
`compile-fusion-of-parity-mandated-seams` requires a measured dispatch-bound,
parity-expanded seam that is not established here. It prompted explicit inputs,
cast preservation and identity/liveness checks. `torch-compile-fusion-reopens-graph-replay-stop`
describes Inductor/CUDA mechanisms absent from this MLX target; it prompted the
separation of compiler scope from replay. The bounded identity observation is
drafted in `recipe-transfer.md` for manager curation of the existing recipe.
No new standalone recipe or source outside engine.py was added.

KernelWiki skill, README/workflow, `measurement` and `mlx-execution` were read at
8e3f14dbc198a9379e55dee5a31938dde085101f. They informed output synchronization,
shape-specialized compilation and the separation of first-use from steady work.
Their M4 results are not M1 Pro performance evidence. Local, block and whole
backbone-plus-head compiler scopes remain distinct; this exploration does not
close the whole-request optimization row.

Generic smoke passed before the source edit, on the prototype and after its
opt-in selection change using `qwen-tts-env/reference-venv/bin/python`. Clef's
CPU contract smoke, strict TASK parsing and the exact-base source guard passed.
The gate's corrupt-output control was not run; CPU contract smoke is separate.
`audit.py` rereads all48 saved pairs, checks source/default-path ASTs, verifies
consumed head/reference asset identities and binds evidence to the committed
source. Its first attempt incorrectly expected SHA256 values for metadata
registered by Git blob ID. `audit-initial.py` and `audit.log` retain that failure;
the corrected audit uses the same SHA256/Git-blob distinction as the protected
loader and passes. This was an audit-code correction, not a model rerun.

`tested-engine.py` preserves initial measured source hash
`2b389610ff7aeba29f2a2c8c9e7511346341de6c8f122279a948b225de35a97c`.
The final opt-in source hash is
`89c8401cea55257410c06392322d6c15ac70a0ab783c22ffd7d5189428cd70ec`.
The compiled helpers' executable AST is unchanged between them. The seven
interface checks bind directly to the final source. `candidate.patch` and
`candidate-engine.py` preserve its exact diff and bytes. RESULT.md and all
runs evidence remain uncommitted; only engine.py is in the worker commit.

TASK-DONE clef-whole-forward-explore-r1
