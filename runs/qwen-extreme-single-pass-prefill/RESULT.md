---
slug: qwen-extreme-single-pass-prefill
verdict: STOP
gate: FAIL
default_on: true
win_bar_met: false
strategic_merge: false
regressions: voldemort-en latency ratio 1.031553562 exceeds the fixed 1.03 per-case cap
metric_name: equal_category_geomean_complete_answer_e2e_ms
metric_before: 215.88628346399315
metric_after: 204.25732278299154
metric_direction: lower
metric_level: L2
cell: qwen3-06b-m4-bf16-realqa-v1
gate_module: enginetailor.models.mlx.gate_realqa
precision: bf16
fp8_baseline_attr:
recipe_outcomes: minicpm-prefill-last-position-head=DID_NOT_HOLD;mlx-padded-batch-retains-m1-projection-reduction=HELD;feedback-rollout-gate-length-must-match-production=NOT_APPLICABLE
direction_id: qwen-extreme-single-pass-prefill
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: One complete immutable-pair draw improves aggregate latency but violates the voldemort-en per-case cap, so this source is ineligible.
direction_evidence: RESULT.md,runs/qwen-extreme-single-pass-prefill/realqa/worker/summary.json,runs/qwen-extreme-single-pass-prefill/evidence/receipt-audit.json
direction_reopen_trigger: A separately registered source-distinct implementation must avoid or offset the extra generated-token cost while preserving quality and passing every unchanged complete-answer guard; never redraw this failed pair.
summary: Archive-only STOP; full40 aggregate 215.886283->204.257323ms cannot override the failed 1.03 case cap; no source admission.
---

STOP, archive only. The full canonical worker draw fails its per-case latency
guard. The registered gain gate exits 1 while validating that receipt, before
quality or a confirmation draw; it never prints GATE PASS. No confirmation or
supervisor gain draw is claimed or forced past this rejection. No sample was
trimmed, answer shortened, threshold changed, source revised after freezing,
acceptance draw restarted, or deadline extended. Supervisor archival and
independent assessment remain its responsibility; this result requests no merge.

Base: df22b0b8cf10bd820643a0b5325a33b53b99b32b.
Candidate: 0c27c59c9da5ad597691391c5a22d0bba7060118.
Only enginetailor/models/mlx/m4/engine.py, the meaningful request schedule in
prefill.py, and tests/test_m4_prefill_lifecycle.py are committed. The trial is
default-on for fusion in this frozen task candidate, explaining default_on=true.
It remains quarantined on the rejected task branch. The task's explicit
no-source-change-after-collection rule prevents switching it off after the
failed draw. Public is the rollback; one-token, >512-token, custom chunk and
unsupported-cache cases preserve native scheduling. No campaign source is
promoted by this worker. The exact diff is evidence/candidate.diff.

All evidence paths below are relative to runs/qwen-extreme-single-pass-prefill/.

Target and environment remain Qwen/Qwen3-0.6B revision
c1899de289a04d12100db370d81485cdf75e47ca; Apple M4/16 GiB/macOS 27.0.1;
BF16 fusion, MLX 0.31.2, MLX-LM 0.31.3, Python 3.14.3 and SDK 15.4.
The workload retains B1/concurrency1, context 2048, native no-thinking template,
greedy decoding, normal checkpoint EOS or 160 new tokens, fresh KV and all
16 bilingual questions/four equal categories. The pinned venv and external
TMPDIR/caches remain unchanged. PYTHONSAFEPATH=1 and PYTHONNOUSERSITE=1 were
inherited. Each model job held the common Metal lock; the canonical self-locking
benchmark was not nested in another lock. No CUDA vendor probe, device
reselection, package mutation or oracle edit occurred.

Consulted the repository profiling skill, Metal KernelWiki measurement guidance,
recipes/INDEX.md, EXPERIENCE.md, all three named recipes, and the manager's
SINGLE-PASS-PREFILL preflight/source rebind. Before coding, the immutable-base
fresh native consumer (evidence/baseline.py, one warm and one measured full
16-question suite) measured mean prefill 46.794193 ms within mean complete
request 308.531768 ms: 15.1667% wall share. Timing includes cache preparation
and final cleanup. All 32 outputs join the frozen originals. The earlier
48.6 ms HTTP TTFT was only a whole-consumer envelope. Prefix logits were
already lazy-dead; no redundant head-computation saving was established.
Device-busy kernel shares, shader counts and physical traffic remain unknown.

The falsifiable hypothesis was that one complete loaded Qwen backbone followed
by its unchanged full-vocabulary head on the last normalized row could remove
the separately evaluated N-1 prefix barrier and final decoder invocation,
enough to pass complete-request stability and every guardrail. Exactly one
runtime form was implemented: fresh native fusion KV and 2..512 tokens within
the requested native chunk bound. It retains all decoder positions, original
norm/casts, every KV update and the actual tied embedding as_linear or untied
lm_head. Append/decode and public/reference behavior are untouched. No custom
kernel, padded projection, graph portfolio, asynchronous decode or per-op wrapper.

The fixed exploratory screen retained 64 warm requests (two full suites per
role) and 128 measured requests (four alternating A/B, B/A, A/B, B/A rounds;
odd rounds reverse case order). Base uses unchanged MlxSession on the same
loaded fusion model; candidate uses its selected session. Each timed request
includes cache preparation, synchronized first top1, complete native generation
through EOS and session release/final synchronization. Every sample and full
output is in evidence/form1/results.json. Geomeans of per-case medians:

| Exploratory consumer | Base ms | Candidate ms |
|---|---:|---:|
| Synchronized prefill | 44.291921 | 31.939205 |
| Complete native request | 287.473554 | 279.445893 |

These unweighted exploratory aggregates are nomination evidence, not the
registered equal-category HTTP estimator or admission. exploratory-audit.json
joins all 192 outputs to canonical full-answer reviews. Only the VERDICT
docstring changed before committing; form1-prefill-source.py reproduces the
recorded exploratory source hash. Runtime source never changed after commit.

State validation retains raw numerical differences and maxima for all 16 real
prompts plus 1/512/513-token structural edges: 19 comparisons, 28 layers each,
1,064 complete populated K/V arrays (896 from real prompts). Capacity, shape,
dtype, populated intervals, tokens_seen, every offset and independent ownership
agree. All 19 first-token top1 predictions match. Maximum absolute logit
difference is 0.5; maximum populated KV difference is 1.0. These finite BF16
differences are recorded, not declared bit identity or waived by a tolerance.
One-token and 513-token fallback logits/KV are exact. Unused capacity bytes
are excluded. Empty/repeated prefill reject, decode advances all layers, and
fresh sessions remain independent. See evidence/form1-state-v2/ and its NPZs.

The untimed evidence/state-schedule.json records actual mask/offset arguments
for every layer on every real prompt, and observes trusted selected_stream
reaching SinglePassSession.prefill_logits. HTTP uses the pinned
serve->selected_stream->new_session path; its measured outputs join the same
canonical selected-stream answers. These are reachability and state checks,
not native shader-count claims.

The timing screen completed before a separate state observer failed: the
initial make_mask call omitted required arguments, and its first recovery
passed offset twice. Both failed scripts/logs remain. state_check_v2.py fixed
only observer keywords and ran state checks without repeating timing samples.
The final CPU process audit initially matched its own parent shell's script
text; v2 restricts executable/owned-task arguments. That failed log remains
too. None was a runtime repair or acceptance redraw.

Canonical semantic evidence is in semantic/, bound to the original controller
campaign corpus and this exact candidate. I read all complete pairs and wrote
named per-case assessments, excerpts, reviewer identity and reasoning.
Fifteen answers are exact; the changed complete pair is:

- Original: "Voldemort's full name is **Harry James Potter**."
- Candidate: "Voldemort's original full name is **Harry James Potter**."

The one added word echoes the question while preserving the same original
wrong name. No entity, substantive identification, refusal or required content
changes; neither output is unreadable or truncated. Candidate length is
14 tokens including EOS versus 13 originally. This is equivalent meaning,
not factual gold. All other original errors, including Chinese house/platform/
name/false-premise/reasoning and English platform/name/false-premise/unknown
answers, remain baseline observations. All answers end normally. The trusted
semantic check and later receipt audit print SEMANTIC REVIEW ACCEPTED.
Frozen answers were never regenerated or replaced.

The canonical self-locking benchmark ran once:

    PYTHONSAFEPATH=1 python /Users/haiyan-mini/Agent4Kernel/EngineTailor/enginetailor/models/mlx/bench_realqa.py --runtime-worktree . --mode=gain

realqa/worker/ retains all 40 arms, ten ABBA/BAAB quartets, 640 warm HTTP,
640 measured HTTP and 640 native complete answers. Receipt SHA256:
26594274bb175fcee1d01849225d1ce70ab09a9633e8ca508b6406c09fed05ac.
evidence/receipt-audit.json rehashes every artifact, recomputes the exact
trusted summary and validates all 1,920 source/review joins.

| Registered worker result | Value |
|---|---:|
| Equal-category complete-answer E2E base | 215.886283464 ms |
| Equal-category complete-answer E2E candidate | 204.257322783 ms |
| Candidate/base ratio | 0.946133860408 |
| One-sided 95% Student-t upper, df9 | 0.953265375309 |
| Aggregate positive stability | PASS |
| Worst case: voldemort-en median quartet ratio | 1.031553562443 |
| Required every-case maximum | 1.030000000000 |
| Aggregate TTFT ratio | 0.708908862020 |
| Aggregate TPOT ratio | 1.027472601702 |
| Overall gain admission | FAIL |

The aggregate is 5.386614% lower, but the failed case cap forbids WIN/ENABLE.
For context only, voldemort-en simple case medians are
224.6316045->231.3520625 ms; these are not the quartet-median guard estimator.
Its TTFT falls 38.7391045->25.545563 ms while its answer gains one token.
This is consistent with longer generation offsetting prefill savings; a unique
physical/compiler cause is not established. Every anomaly remains in the draw.
TTFT/TPOT caps pass. Peak allocator over 40 arms is 1,350,702,388 bytes.
The trusted decider validates nonnegative monotonic host-swap counters and
bounded normal cleanup. Host swap remains telemetry, not process attribution.

The exact registered gate and corrupt control each ran once:

    PYTHONSAFEPATH=1 python /Users/haiyan-mini/Agent4Kernel/EngineTailor/orchestrate/lock_run.py --lock /Users/haiyan-mini/.cache/enginetailor/metal-measure.lock -- python /Users/haiyan-mini/Agent4Kernel/EngineTailor/enginetailor/models/mlx/gate_realqa.py --runtime-worktree . --mode=gain
    PYTHONSAFEPATH=1 python /Users/haiyan-mini/Agent4Kernel/EngineTailor/orchestrate/lock_run.py --lock /Users/haiyan-mini/.cache/enginetailor/metal-measure.lock -- python /Users/haiyan-mini/Agent4Kernel/EngineTailor/enginetailor/models/mlx/gate_realqa.py --runtime-worktree . --mode=gain --negative-control

evidence/gate.log exits 1: "worker full40 did not independently satisfy
prospective gain rule". The authority rejected the completed worker set
before any confirmation arm. It is not an incomplete draw eligible for restart.
No worker-confirmation or supervisor-confirmation metric exists.
evidence/control.log prints CONTROL PASS: 0/222, Chinese 0/109 and English
0/113 for both Session and selected_stream; peak 1,350,702,396 bytes.

To retain numerical information after the performance rejection,
quality_diagnostic.py invokes the unchanged trusted run_quality stage under
the lock, without a performance draw or receipt override. Both Session and
selected_stream pass 221/222 (99.54955%), Chinese 108/109 (99.08257%),
English 113/113 (100%). Peak is 1,830,064,568 bytes. Full trajectories,
source/resource bindings and the unchanged P512/O128 diagnostic are preserved
in evidence/quality-diagnostic.json and its log. This diagnostic is not
GATE PASS and cannot authorize admission.

Recipe dispositions:

- minicpm-prefill-last-position-head: DID_NOT_HOLD for the removable-head
  precondition. Qwen's prefix head was already lazy-dead; neither MiniCPM's
  gain nor exact KV identity transfers. Reused its full-backbone,
  final-normalized-row and whole-consumer validation method.
- mlx-padded-batch-retains-m1-projection-reduction: HELD as the shape/reduction
  warning. Moving the last token from M1 to multi-token arithmetic produces
  BF16 differences and a changed complete answer. No padded batching or
  native-dispatch inference from Python was introduced.
- feedback-rollout-gate-length-must-match-production: NOT_APPLICABLE to its
  shorter-gate precondition; this target already uses the same 160/EOS
  protocol. Its full-trajectory caution was honored without shortened answers.

No new recipe is drafted: this source-specific reject instantiates already
documented geometry, answer-length and full-consumer limits, without a new
transferable kernel mechanism. Reopening needs a separately registered
source-distinct implementation and the unchanged protocol, with a concrete
way to avoid or offset the observed extra-token cost. This does not justify
redrawing this pair, weakening the cap, or abandoning all prefill optimization.
No worker self-dispatch.

Initial, edited, frozen and final smoke pass; committed/final trusted guard
passes. Dedicated lifecycle plus existing protocol tests: 23 passed.
The broader historical extraction suite has 56 passed and one failure:
test_lifecycle_methods_keep_exact_ast[new_session] requires identity with
the historical runner, conflicting with the explicitly authorized selection
change. That test is outside the editable scope and remains untouched.
The failure is disclosed rather than reporting a fully green broad suite.
Dedicated lifecycle tests and real state checks cover the changed behavior;
numerical/gain authorities remain unchanged.

evidence/bindings-audit.json pins the suite/corpus/checkpoint, retokenizes
all 16 prompts/EOS, and verifies 41 package versions and 647 package-file
hashes with applicable RECORD checks. runtime-inventory-base.json binds
280 base runtime blobs; frozen-source.json binds 281 candidate blobs.
final-audit.json proves the frozen source, contract, trusted producers,
originals, checkpoint and all 647 package files remain unchanged, with the
pinned venv/SDK and no surviving owned model process. The successful schedule
observer closes to 616 active bytes/0 cached; full-state validation to 672/0.
The failed observer's traceback-held arrays disappear at its terminal process
exit. No idle service remains.

The earlier TASK handoff limit 05:22:23Z and dispatch limit 05:23:27Z remain
fixed. Collection finished around 04:18Z, before the 05:12:23Z collection
cutoff, preserving report and supervisor-poll time. Only the three permitted
source/test files are committed. RESULT.md and all run artifacts remain
untracked for supervisor archival. The worker_handoff receipt is collected
after this report's final marker; no completion is printed before HANDOFF READY.

TASK-DONE qwen-extreme-single-pass-prefill
