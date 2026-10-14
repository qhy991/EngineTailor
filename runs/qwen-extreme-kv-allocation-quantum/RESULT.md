---
slug: qwen-extreme-kv-allocation-quantum
verdict: STOP
gate: n/a
default_on: false
win_bar_met: false
strategic_merge: false
regressions: step128 house ratio1.062027; step64 house-en ratio1.034598; both exceed1.03 in the native filter
metric_name: equal_category_geomean_complete_answer_e2e_ms
metric_direction: lower
metric_level: L2
cell: qwen3-06b-m4-bf16-realqa-v1
gate_module: enginetailor.models.mlx.gate_realqa
precision: bf16
recipe_outcomes: decode-attention-context-bucket-graph=DID_NOT_HOLD;mlx-shapeless-draft-geometry-partition=HELD
direction_id: qwen-extreme-kv-allocation-quantum
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: Both permitted allocation forms preserved full outputs and populated state but failed the prospective per-case complete-request cap; neither was nominated.
direction_evidence: RESULT.md,runs/qwen-extreme-kv-allocation-quantum/evidence/step128/paired-summary.json,runs/qwen-extreme-kv-allocation-quantum/evidence/step64/paired-summary.json,runs/qwen-extreme-kv-allocation-quantum/evidence/summary.json
direction_reopen_trigger: A separately registered task with new measured source or workload evidence resolving the case regressions; no unchanged-source redraw.
summary: STOP after both complete fixed native filters; runtime restored to84ab, regression tests committed, state and answer evidence retained; no HTTP admission claimed.
---

The bounded128/64 experiment is complete with STOP. Neither form passed nomination. No candidate was frozen for speed admission and no canonical HTTP acceptance draw or gain confirmation was started. The full40/ten-quartet/1920-occurrence acceptance contract remains unchanged and unfulfilled; no subset is treated as passing. Independent supervisor verification/archive remains pending at worker handoff.

Final worker commit: `cf4aac46b6f4487fdf91657410e8d15484cad8a2`. Only `tests/test_m4_kv_capacity.py` is committed. Every runtime byte equals dispatch base `84ab19d76233da2f41e2872c242021b848e657a0`. Default native allocation remains256, with the admitted LazyPrefillSession and its native scheduling rollback. Both rejected implementations remain reconstructible in the evidence, not in the runtime portfolio. No oracle, judge, original, suite, dependency, checkpoint, precision, stopping rule, contract or deadline changed.

Evidence paths below are relative to `runs/qwen-extreme-kv-allocation-quantum/`.

## Memory, measured consumer and hypothesis

Read the machine contract first, TASK, PHILOSOPHY, ARCHITECTURE, accepted-tip/prospective KV reviews, recipes/INDEX and relevant EXPERIENCE entries. Applied `skills/enginetailor-profiling/SKILL.md` and Metal KernelWiki measurement/KV guidance. No CUDA probe or unreviewed dependency was used.

- `decode-attention-context-bucket-graph`: DID_NOT_HOLD as a performance transfer. The masked-capacity consumer and shorter live history hold, but CUDA whole-step replay and measured GPU-bound throughput share do not transfer to this M4/B1 path. Both smaller allocations fail the case cap. No B200 speedup or exactness assumption was imported.
- `mlx-shapeless-draft-geometry-partition`: HELD for the applicable validation caution: check fresh/retained state, geometry transitions, masks, full populated history, warmed callable reachability and complete requests. This is not a drafter or new shapeless compiler, and no MiniCPM speed claim transfers.

Fresh dispatch-base profiling finished before source edits: two warm and two measured complete16 suites, all64 outputs exactly joined to originals (`evidence/baseline.json`, `baseline.log`). Plain measured arithmetic means were setup+prefill43.085789ms, complete request299.711758ms and normal cleanup72.668931ms. Timing includes setup, full prefill, normal-EOS answer, cache release, GC, synchronization and allocator-cache clearing. Model loading is outside each request. These are native boundaries, not HTTP/client metrics.

Untimed post-profile observation found28 native KVCache layers, shape[1,8,256,128], BF16, final offsets35..95,448 initial allocations and zero growth. The selected `_decoder_block_call` consumes full allocated K/V under the live-position mask. This establishes the capacity-dependent attention consumer, not its GPU busy share. Complete-request time is a broad consumer envelope. No physical traffic or positive recoverable-time bound was measured. Logical storage29360128bytes at256 versus14680064 at128 is arithmetic, not measured bandwidth or a speedup.

The falsifiable claim in `evidence/HYPOTHESIS.md`: a smaller instance-local native step, set before the first fusion allocation, reduces complete-request aggregate with all case ratios<=1.03 and unchanged populated K/V, masks, logits and complete answers. Both forms reuse actual native KVCache type/growth and the existing compiled decoder block. Public policy remains256. No cache subclass, class-level monkey patch, custom kernel, content selector or package change was introduced.

## Complete fixed exploratory filters

Both forms use the same immutable84ab implementation, copied and hash-bound in `evidence/dispatch_m4/`. Each runs two full warm suites per role followed by four complete paired rounds AB,BA,AB,BA, reversing case order in odd rounds:64 warm plus128 measured outputs per form. Every sample is retained. Neither draw was trimmed or repeated.

| Form | Native complete base -> candidate, ms | Candidate/base | Native prefill base -> candidate, ms | Failing case median ratio | Decision |
|---|---:|---:|---:|---:|---|
| step128 | 286.654186 -> 283.932299 | 0.990504632 | 45.032406 -> 44.246999 | house1.062026736 | STOP nomination |
| step64 | 284.191798 -> 283.283318 | 0.996803285 | 44.736969 -> 44.336742 | house-en1.034597775 | STOP nomination |

Aggregate is the equal-category geometric mean over all four paired rounds; the case guard is the median of four paired case ratios. Full outputs and every per-case raw ratio are in `evidence/step128/{results.json,paired-summary.json}` and `evidence/step64/{results.json,paired-summary.json}`. The positive aggregate estimates do not override the prospective1.03 case cap. They are not HTTP gains and are not entered as the registered headline metric.

Trial engine SHA256:128=`5f2fff0089fa177df90067fe143fef3a214812b5c7d3012fd3cc4b0cd4db52bd`;64=`2a7f61d31576929d126d50e008d7f0bf36bfe65df8281bcb28b24af3909a1ad9`. Each directory retains `engine-source.py` and `diff.patch`; provisional VERDICT docstrings identify the trial and required public rollback. These uncommitted experiments were restored before the sole worker commit. No source changed after canonical semantic collection began.

## State, lifecycle and complete answers

Each form completed273 full populated state/logit observations across all16 complete original trajectories, an additional custom-chunk8 trajectory, and real-model prefill/decode around1,63/64/65,127/128/129,255/256/257,511/512/513. All28 layers and both arrays are checked at each observation:15288 full populated arrays per form, zero element differences, logits max-absolute difference0, and no top1 differences. Full raw differences remain as compressed NPZ files in `evidence/state128/` and `state64/`. Their `states.json` records every offset, capacity, dtype, mask description and populated-array hash.

Native cache structural checks cover below/at/above64,128,256,512,2048, including2049, with two additional appends. Empty input rejects without state changes; one token, repeated-prefill rejection, independent requests, custom chunks, native growth/fallback, normal/early stream close and asynchronous root retention/drain were checked. All observed sessions released. Maximum state diagnostic allocator peak3093728940bytes, after-close active19864/cache0. Maximum filter peak2556298600bytes, after-close active<=760/cache0. These are allocator observations, not whole-host residency or physical traffic.

Untimed `evidence/step128/reachability.json` and `step64/reachability.json` wrap the actual installed compiled/fallback callables after plain timing. They record12180/12096 compiled entries and1092/1176 fallback entries, respectively, over first/warmed real selected-stream suites and allocation edges. First/warmed real compiled capacities are128/128 and{64,128}/{64,128}. These are callable reachability observations, not physical launches, graph replay, GPU time or compiler trace counts. No HTTP candidate was nominated, so no HTTP-specific reachability or acceptance is claimed.

All448 native timing outputs (64 baseline+192 per form) exactly match originals by full token IDs, text and finish reason. The identified agent reviewed all16 complete answer pairs and recorded per-case reasoning in `evidence/native-answer-review.json`. Pre-existing errors remain unchanged, including Ministry of Magic as the house, London Eye/platform1, Albus Dumbledore or Harry James Potter as Voldemort, and false Slytherin assertions. They are baseline errors, not new regressions.

Canonical final-commit collection uses the controller `gate_semantic_realqa.py`, runtime mlx-m4, fusion/fusion, explicit originaldf22 and the unchanged original-output directory. `semantic/{receipt.json,pairs.md,review.json}` binds16 complete identical outputs tocf4aac46; `semantic-check.log` prints SEMANTIC REVIEW ACCEPTED. The manager's base-semantic reminder was also fulfilled: `realqa/base-semantic/` independently collects/reviews exact84ab from the controller `baseline_worktree` helper against the SAME df22 originals. All16 base pairs are identical; review validation passed before normal temporary-checkout removal. `evidence/base-semantic-lifecycle.json` records this binding. No originals were regenerated.

## Quality, control and acceptance boundary

The final committed runtime's unchanged controller `gate_realqa.run_quality` passed Session and selected_stream:220/222 overall, Chinese108/109, English112/113, each>=98%. `quality-diagnostic.log` and `evidence/quality-diagnostic.json` retain full oracle trajectories, predictions, resources and all five unchanged P512/O128 diagnostic samples (median16.394243433ms/token). This is DIAGNOSTIC QUALITY PASS, not GATE PASS or an HTTP admission substitute.

The exact registered guardrail command ran once and printed CONTROL PASS. Both paths score0/222, Chinese0/109 and English0/113 (`negative-control.log`). Final quality peak1798520964bytes, and swap counters were unchanged through its quality lifetime.

The canonical worker benchmark and registered gain gate were not invoked because TASK stops nomination on a failing complete-request case cap and both allowed forms failed. Therefore no full40 worker/confirmation/supervisor gain sets,1920-per-draw joins, confidence-bound admission or exact registered HTTP before/after numbers exist for this task. These requirements remain mandatory for a future gain; none was waived, shortened or replaced by native timing or quality diagnostics. STOP is the bounded experiment result, not a successful optimization or qualification.

## Custody, reproduction and delivery

Used the prescribed immutable venv, checkpoint c1899de289a04d12100db370d81485cdf75e47ca, SDK15.4, PYTHONSAFEPATH=1, PYTHONNOUSERSITE=1 and isolated task PYTHONPATH. Model work held the common Metal lock once; canonical semantic collectors own that lock. CUDA selection was not inspected or overridden. No package installation, checkpoint download or environment repair occurred.

`evidence/bindings-audit.json` verifies41 package versions,647 actual MLX/MLX-LM/MLX-Metal files and RECORD hashes, all checkpoint files, frozen original artifacts, actual retokenized16 prompts, accepted-tip source and trusted producers before edits. `evidence/final-custody.json` rehashes647 package files,281 runtime Git blobs, checkpoint, originals, protected source and the exact contract after the final commit. Every runtime byte remains identical to84ab.

The evidence directory retains all reproduction scripts: baseline, fixed exploration, state checks, reachability, summaries, reviews, quality diagnostic, custody audits and the exact-base semantic lifecycle. Heavy exploratory scripts run through controller `orchestrate/lock_run.py --lock /Users/haiyan-mini/.cache/enginetailor/metal-measure.lock -- ...`. Reproducing a rejected form requires its archived exact engine source and a separately authorized new evidence destination; never overwrite or redraw this experiment.

Smoke passed before edits, after trials/edits and at frozen source. Trusted source guard passed before/after edits and at frozen source. Final targeted tests:10 passed plus5 subtests. The wider legacy engine test reported43 passed plus5 subtests and one `new_session` AST identity failure during step128. TASK anticipated that conflict; the test was not edited. Dispatch84ab already differs from the historical runner AST because of admitted LazyPrefillSession. The trusted guard stayed green. The task-local contract compiler initially lacked the controller gate registration; the authoritative controller compiler subsequently printed task contract PASS(v2). Initial error logs remain present.

No recipe draft: the evidence confirms existing geometry-validation cautions and a target-specific guard failure without isolating a new transferable performance mechanism. Reopen only in a separately registered task with changed source/workload evidence addressing the per-case regressions. This does not establish a general impossibility or close broader optimization coverage.

The earlier07:05:56Z TASK handoff window and dispatch07:11:42Z deadline remain unchanged. RESULT and all runs evidence remain uncommitted. Only the worker-owned regression test is committed. Handoff validation and supervisor-observation artifacts accompany the final report.

TASK-DONE qwen-extreme-kv-allocation-quantum
