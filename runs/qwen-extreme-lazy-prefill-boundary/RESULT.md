---
slug: qwen-extreme-lazy-prefill-boundary
verdict: ENABLE
gate: PASS
default_on: true
win_bar_met: false
strategic_merge: true
regressions: none
metric_name: equal_category_geomean_complete_answer_e2e_ms
metric_before: 215.9798634357275
metric_after: 213.86148060204414
metric_direction: lower
metric_level: L2
cell: qwen3-06b-m4-bf16-realqa-v1
gate_module: enginetailor.models.mlx.gate_realqa
precision: bf16
fp8_baseline_attr:
recipe_outcomes: mlx-padded-batch-retains-m1-projection-reduction=NOT_APPLICABLE;minicpm-prefill-last-position-head=DID_NOT_HOLD;prestage-across-the-guard-drain=NOT_APPLICABLE
direction_id: qwen-extreme-lazy-prefill-boundary
direction_outcome: TESTED_WIN
direction_reason_code: MEASURED_WIN
direction_reason: Both complete full40 worker draws pass stable positive gain and all case/TTFT/TPOT guards on the same frozen source with unchanged quality and meanings.
direction_evidence: RESULT.md,runs/qwen-extreme-lazy-prefill-boundary/evidence/worker-final-summary.json,runs/qwen-extreme-lazy-prefill-boundary/evidence/worker-draw-audit.json,runs/qwen-extreme-lazy-prefill-boundary/evidence/confirmation-draw-audit.json
direction_reopen_trigger:
summary: Native-shape async prefill preserves answers and state; two full40 worker draws pass with 1.168040percent and 0.980824percent complete-answer gains; supervisor verification pending.
---

ENABLE recommendation for the frozen async-prefix scheduling candidate.
Removing the intermediate prefill completion boundary while preserving native
arithmetic provides a stable complete-answer latency improvement in both
prospectively fixed worker draws. The optional 5% major-WIN label is not met.
This is a worker result; independent supervisor verification remains pending.

Registered performance and quality
----------------------------------

| Registered full40 draw | Base client E2E ms | Candidate client E2E ms | Candidate/base | One-sided 95% upper | Result |
|---|---:|---:|---:|---:|---|
| Canonical worker | 215.507919423 | 212.990699888 | 0.988319596136 | 0.991479616225 | PASS |
| Registered gate confirmation | 215.979863436 | 213.861480602 | 0.990191757695 | 0.995047391496 | GATE PASS |

Each draw retains all ten ABBA/BAAB quartets and all 40 arms: 640 warm HTTP,
640 measured HTTP and 640 native answers. The trusted gate and separate receipt
audits each joined all 1920 occurrences per draw to the exact reviewed complete
answers. Both receipt digests and recomputed summaries are retained in
`evidence/worker-draw-audit.json` and `evidence/confirmation-draw-audit.json`;
neither draw was trimmed, restarted or replaced.

Worker/confirmation maximum per-case ratios were 1.016325861346 and
1.015231689469. TTFT ratios were 0.920000217588 and 0.931294483114;
TPOT ratios were 1.013190716891 and 1.015114099818. Thus TPOT increased
within the fixed 1.03 guard, while complete-answer latency improved.
The paired Student-t criterion uses df=9 and its registered one-sided 95% bound.

Numerical quality passed on both the session and selected-stream paths:
220/222 overall (99.099099%), Chinese 108/109 (99.082569%), and English
112/113 (99.115044%). The exact registered negative-control command printed
CONTROL PASS, with 0/222 agreement on both paths. Full source-bound records
are `evidence/registered-gate.json`, `evidence/registered-quality.json` and
`evidence/registered-control.json`; these are extracted unchanged from the
retained command logs. Numerical quality and the frozen-original meaning
review are separate checks.

Maximum allocator peaks in worker/confirmation arms were
1351636200 and 1351816424 bytes.
The registered quality/diagnostic lifetime peaked at 1798520964
bytes, below 16 GiB. Valid nondecreasing host swap counters and normal bounded
server shutdown are checked by the trusted producer. Whole-host swap remains
telemetry, not a claim about this process's physical memory traffic.

The frozen lifecycle unit suite passed 7 tests and 5 subtests. The final wider
CPU run had 61 passes, 5 passing subtests and the one anticipated unchanged
legacy `new_session` AST identity failure; details are retained in
`evidence/tests-final.log`. Final smoke and exact-base trusted guard passed.
No guard was edited or waived.

The immutable source pair is dispatch base `df22b0b8cf10bd820643a0b5325a33b53b99b32b`
and candidate `8d4fdb205d3dbb77dc1ffacbb768dab8bef902a4`. Only `engine.py`,
`prefill_schedule.py`, and `tests/test_m4_prefill_schedule.py` are committed.
The candidate was frozen before canonical semantic collection at approximately
04:44 UTC; the worker benchmark started at 04:45:46 UTC. No source changed
after canonical collection began. The task's earlier handoff deadline,
06:04:31 UTC, takes precedence over the launcher's 06:05:00 UTC deadline;
collection was bounded to 05:54:31 UTC. No clock was extended.

The registered contract is v2 with no legacy warnings or unknown workload
fields. The exact registered benchmark is the controller's lock-wrapped
`gate_realqa.py --runtime-worktree . --mode=gain`, and its control adds
`--negative-control`. The separate canonical worker `bench_realqa.py` command
owns its own lock and was not nested inside another Metal lock. Full command
logs are retained in `evidence/worker-benchmark.log`, `evidence/registered-gate.log`
and `evidence/registered-control.log`. Every model experiment used the common
`~/.cache/enginetailor/metal-measure.lock`; no unrelated process was killed.

Evidence and hypothesis
-----------------------

Consulted the repository profiling skill, Metal KernelWiki measurement and
MLX execution notes, all three contracted recipes, INDEX and EXPERIENCE.
The supplied source review and installed MLX 0.31.2/MLX-LM 0.31.3 code were
the API authority; no library or environment was changed. No CUDA profile or
CUDA vendor probe was appropriate for this M4 task.

`evidence/baseline-rebinding.json` revalidates the archived dispatch-base
measurement and joins all 32 warm/measured original payloads to the frozen
corpus. Its mean synchronized native prefill was 46.794193 ms of a 308.531768 ms
complete request, a 15.1667% consumer envelope. The removable lower bound was
zero. This is neither GPU-busy attribution nor a physical-idle/overlap claim.

The falsifiable hypothesis was that the known prefix and final token could
retain their native N-1/M1 geometry while deferring only the intermediate
completion boundary. Nomination required a positive paired complete native
request aggregate and every case within 1.03, then the unchanged full HTTP
acceptance protocol. The prefix vocabulary projection was already lazy-dead;
no head-projection saving was proposed.

Bounded forms and state checks
-----------------------------

Exactly two scheduling forms were implemented. Each retained two complete
warm suites per role (64 outputs total), then four alternating paired rounds
over all 16 prompts (128 measured outputs), reversing case order in odd rounds.
Every output, timing and source hash is preserved. Base execution used immutable
Git source copies in a separate package and a separate runner; no monkeypatch
selected a baseline role. Fresh-request prefill was timed through synchronized
top1, and complete native timing included output retirement, final synchronization,
GC and allocator-cache cleanup. These native filters are distinct from the
trusted HTTP client metric.

* Form 1, one lazy graph: equal-category paired complete-native ratio
  0.987654878 (288.835791 -> 285.270078 ms); prefill ratio 0.947784870
  (46.941792 -> 44.490720 ms). Rejected because `voldemort` had a paired-median
  complete-request ratio 1.063197815, above 1.03. The alternative unpaired
  median estimator also failed that case (1.084023141); it was not used to
  rescue the form. All 192 answers matched the originals. Source, all samples
  and rejected-form evidence remain under `evidence/form1/`.
* Form 2, async prefix roots: complete-native ratio 0.999483309
  (285.499563 -> 285.352048 ms); prefill ratio 0.955944364
  (46.661119 -> 44.605434 ms). Every case passed the cap and all 192 outputs
  matched. This tiny positive aggregate nominated the only acceptance candidate;
  no minimum effect-size floor was added. Full samples are in `evidence/form2/`.

The final session owns a snapshot of all 56 populated prefix roots, calls the
installed `mx.async_eval` on the same default stream, and builds the unchanged
final M1 call. It retains submitted roots until inherited top1/materialize
completion, or explicitly drains them on exception/early close. No new stream,
kernel, quantization, padded batching, token-content routing, full-step graph,
cache pruning or vocabulary narrowing was introduced. Ordinary append/decode,
public selection and unsupported chunks retain their native behavior.

Both forms compared first logits/top1 and complete populated key/value arrays
at all 28 layers on all 16 real prompts, plus lengths 1, 512, 513, 514 and
custom chunk size 8. Every observed logit and populated KV numerical difference
was zero. Raw differences, array shapes/dtypes/capacities, offsets, tokens_seen,
and identical native single-token masks are retained in compressed arrays and
JSON under `evidence/form1-state-v3/` and `evidence/form2/`. Both forms also
checked decode after prefill and repeated-prefill rejection. Empty input and
independent fresh state were checked. Native causal-mask and compiled M1-mask
code remained unchanged; no numerical identity was inferred solely from shape.

The first untimed state-check script had an accidental recursive insertion;
two subsequent untimed checks exposed incorrect calls to the installed mask
helper. All failed scripts/logs remain. The corrected state-only run completed
all 21 cases; none of the 192 timing samples was repeated or replaced.

`evidence/lifecycle-form2.json` records four real-model lifetime checks: raw
prefill early close with all 56 submitted roots, an injected final-construction
exception after submission, destruction of an unconsumed raw session, and
selected-stream early close followed by an independent fresh request. All passed.
CPU tests additionally exercise submission failure, unsupported-cache fallback,
scalar-retirement ordering, custom chunk fallback and selection/rollback.

After nomination, only the class verdict docstring and additional tests changed.
The measured form-2 source was reconstructed byte-for-byte against its recorded
SHA256 and compared to frozen source with docstrings removed; computation ASTs
match (`evidence/form2/source-to-frozen-binding.json`). Canonical acceptance
binds the actual frozen commit and all runtime files independently.

Selection, semantics and source integrity
----------------------------------------

Fusion defaults to the new session. `ENGINETAILOR_MLX_LAZY_PREFILL=0` is the
explicit native-session rollback; public selection always uses the native
session. The trusted HTTP and native producers both reach `selected_stream`,
which selects `runner.new_session()` and the inherited prefill/decode API.
Inherited `prefill_top1` calls the selected subclass's prefill/top1 methods.
`evidence/frozen-source.json` records this source reachability and exact hashes;
neither timing producer was edited.

All 16 complete original/candidate answer pairs were read by Codex /root
(GPT-6 Astra). They have identical text, tokens, lengths and EOS finish reasons.
`semantic/review.json` contains named per-case reasoning and full-answer excerpts,
and the trusted `--check-review` command accepted it. The original model's errors
remain baseline observations: for example, Chinese `house` says 魔法部,
`voldemort` says Albus Dumbledore, and English `platform` says London Eye platform 1.
These complete erroneous answers were preserved, not relabeled as factual gold.
No changed, uncertain or unreviewed answer was accepted.

Smoke passed before editing, after each source revision and at freeze. The
trusted guard passed against the exact dispatch base before editing and for
the committed candidate. The legacy AST-equality test for `new_session`
remains red, as anticipated by TASK.md, because selection now returns the
authorized session subclass. That test was not edited or waived. An additional
bare-runner attribute failure found during form 1 was fixed before form 2 by
using a native fallback for uninitialized test objects. The frozen CPU lifecycle
suite passes; the unchanged trusted guard remains the source authority.

`evidence/bindings-audit.json` records the pinned Python 3.14.3 environment,
macOS 27.0.1/M4 identity, 41-package inventory, checkpoint and suite,
oracle/producer hashes and all 647 MLX/MLX-LM/MLX-Metal package-file bindings.
`evidence/final-custody.json` rehashes them after collection, including frozen
original artifacts and all real prompt IDs, and verifies SDK15.4 and the pinned
process environment. The venv, installed packages,
reference oracle, frozen answers and acceptance rules were not changed.

Recipe dispositions
-------------------

* `mlx-padded-batch-retains-m1-projection-reduction=NOT_APPLICABLE`: its
  independent-row padded batching/stride conditions are absent and batching
  is out of scope. Its warning changed the design: preserve the final M1
  arithmetic and compare all state instead of repeating the rejected single-pass
  geometry. Its MiniCPM speedup was not transferred to Qwen.
* `minicpm-prefill-last-position-head=DID_NOT_HOLD`: removable unused head rows
  are a false precondition here because the prefix head is already lazy-dead.
  No output-head optimization was added.
* `prestage-across-the-guard-drain=NOT_APPLICABLE`: the recipe's saturated CUDA
  rollout and guarded scalar predicate are absent. The general dependency
  placement idea motivated the two fixed scheduling trials, while its physical
  overlap, host re-entry costs and measured gain were not imported as M4 evidence.

No new recipe is drafted: the experiment tests an existing dependency-placement
idea under a new exact source/shape protocol, without establishing a new device
mechanism or transferable physical-cost attribution. Rejected form 1 remains
in the evidence archive, not as an extra maintained runtime variant.

Independent verification and final campaign admission remain the supervisor's
responsibility on this exact source pair. The worker does not self-dispatch,
promote main, publish a target, or claim campaign saturation. The supervisor's
third full40 draw, its 1920 answer joins, and its source/quality/control checks
must pass before source integration. This report is the bounded worker handoff.


Orchestrator progress follow-up after independent verification: record the shared-target latency result using scripts/bench_progress.sh --enginetailor-only --note qwen-extreme-lazy-prefill-boundary if supported for this M4 lane, or its registered M4 progress procedure. A CUDA measurement cannot substitute for the MLX contract. This request makes no progress-board or integration claim.

TASK-DONE qwen-extreme-lazy-prefill-boundary
