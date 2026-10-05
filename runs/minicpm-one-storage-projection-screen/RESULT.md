---
slug: minicpm-one-storage-projection-screen
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none observed; required repeats5 benchmark unavailable
metric_name: equal_category_geomean_request_latency_ms
metric_before:
metric_after:
metric_direction: lower
metric_level: L2
cell: minicpm5-m4-agent-v1
gate_module: enginetailor.models.minicpm.gate
precision: bf16
fp8_baseline_attr:
recipe_outcomes: projection-weight-fusion=HELD;vendor-gemm-reshape-problem-not-substitute-kernel=NOT_APPLICABLE;native-fragment-reachability-gates-fuse=HELD
direction_id: minicpm-one-storage-projection-screen
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: Single-storage and complete teacher-state filters passed, but only17/20 prescribed fresh-process arms finished; no timing nomination or source gain.
direction_evidence: RESULT.md,runs/minicpm-one-storage-projection-screen/screen-summary.json,runs/minicpm-one-storage-projection-screen/teacher-comparison.json,runs/minicpm-one-storage-projection-screen/screen-raw-audit.json
direction_reopen_trigger: A separately authorized prospective study must allow the measured full20-arm duration plus complete quality/report reserve and separately record compiler first use; only its complete positive timing/state/storage evidence could nominate later source.
summary: Read-only STOP,17/20 screen arms, missing repeats5 benchmark and late full-wall completion; no source adoption or gain.
---

The exact measurement/archive-only contract overrides generic candidate-commit instructions. HEAD remains1603e11fcf97136636ef53419e07f9d60e56dfac, all nine runtime files unchanged. There are no worker-owned source/tests/recipe changes to commit. RESULT and runs evidence stay untracked. No runtime variant was added, default changed, source qualified, or delivery attempted.

Memory → evidence → hypothesis → try → judge

Consulted recipes/INDEX.md, EXPERIENCE.md and all three prescribed recipes before preparation, together with trusted MAIN OBJECTIVE/PLAN, SCREEN-REVIEW/RAW-AUDIT, REPLAN and NATIVE-CONSUMER-REVIEW. Their exact bytes, installed versions, Python, snapshot and environment are bound in runs/minicpm-one-storage-projection-screen/evidence-sources.json. The pinned venv and packages were not changed; no CUDA probe, alternate GPU or new dependency was used.

The profiling skill selects this MiniCPM/Metal lane, rather than Qwen/CUDA tools. Archived stock wall evidence reports median host-construction shares7.42%/8.20% and decode56.727/57.746ms for the two profiled real cases. Separate instrumented prefill decoder/head scopes were462.391/59.301ms and2814.776/340.437ms; these are separate draws, not additive GPU-busy shares. Selected projection recovery and physical shader attribution remain unknown. Prior M4 projection losses were not treated as MiniCPM impossibility proofs. The changed precondition is weight lifetime: eliminate the prior2113929216B duplicate packed storage before constructing weight closures.

Falsifiable hypothesis: loading public, packing gate then up rows once per layer and replacing native weights with separate row views before compiler construction preserves the complete selected consumer/state while avoiding duplicate storage; one N12288 vendor matmul might lower complete request latency. Exactly one untracked prototype/driver was prepared, with a VERDICT/default-OFF docstring. No package, class-wide or oracle change occurred.

projection-weight-fusion HELD for its single-storage row-view mechanism, not for an unproven latency gain. vendor-gemm-reshape-problem-not-substitute-kernel NOT_APPLICABLE to CUDA instruction/roofline claims on Metal; installed MLX matmul was reused and no nominal bandwidth ceiling was manufactured. native-fragment-reachability-gates-fuse HELD: actual selected hits and fallback counts were checked, not inferred from flags. Existing recipes already cover these mechanisms, so no new recipe/source commit is justified or permitted by the unchanged-HEAD contract.

Prototype, state and lifetime evidence

In separate sole processes, A loads accepted candidate; B loads public and packs each42 BF16 pair into[12288,2048]. All42 row-order/content tests pass. B active allocation is5033512968B before and after packing, cache0B, physical delta0B; packing takes3480.169ms and transient peak is75497736B over weights. Packed bytes total2113929216B, replacing the standalone storage. Accepted LocalSeams is created afterwards; its untraced full-step function is dropped before the replacement. The unchanged caller closes over configurations/tables/self/fallback, not a stale weight tuple.

Original and prototype full bodies are retained in original-body.py.txt and prototype-body.py.txt. Reversing precisely the packed projection and loop input restores the original normalized AST. Embedding,42 ordered norms, separate QKV/RoPE, native full K/V updates, SDPA, residual, SwiGLU/down, final norm/full vocabulary and84 returned state arrays remain identical. The instance-only step replacement uses actual packed globals; native prefill/growth and block fallbacks consume the separate native row-view attributes. Session argmax/eval/scalar readback, synchronization and42-layer offset publication are unchanged.

A/B each agree432/433 with frozen teacher tokens: EN262/262 and ZH170/171. Their predictions match each other, all433 per-step42-layer metadata records match, and all1344 final full-capacity array hashes match. Hash conversion is identical evaluated BF16→FP32→NumPy little-endian C-order bytes, one array at a time outside timing. Both have415 selected hits,16 prefill falls,2 growth falls, four capacities256/512/2048/2304 and four traces. teacher-A/B.json, teacher-comparison.json and teacher-geometry-audit.json bind all details. These are prototype filters, never registered prototype qualification or a semantic review of B.

The fixed orders remain ABBA,BAAB,ABBA,BAAB,ABBA. Seventeen unique fresh processes completed whole16-case warmup and one measured full16-case433-step pass:272 raw measured rows plus272 warmup rows. Every arm has415 selected hits and zero measured retraces. All completed arms have active5035610172B, peak6318714980B, and after dropping compiled/model/state references, GC/sync/cache-clear, active8B/cache0B. Compiler/allocator internals are not fully introspectable; process exit is the final isolation boundary. First-use compilation is contained in recorded warmup; pure device compiler time is not isolated and cannot be claimed separately.

Four full quartets and the next A finished. The next B was interrupted, with no returned measured rows; no rows were reconstructed. All raw scores and chronology remain in screen-arms.jsonl/arm JSON and screen-raw-audit.json. Ratio, confidence bound and nomination are null. No old data pooling, redraw, trimming, optional positive-result stop or source gain claim occurred. This incomplete screen does not prove projection consolidation impossible.

Canonical start00:13:58Z gives a40-minute hard end00:53:58Z. Planned screen cutoff00:45:58Z reserved8min; actual owned process-group SIGTERM was00:46:20Z, a22-second observation/termination lag, leaving458 seconds. All owned prototype processes were verified gone. budget-lock-incident.json records this limitation and the unrelated installer/suite/conversion jobs that acquired the same lock. Their processes were not terminated and the lock was never bypassed.

Unchanged quality and handoff

Both source guards and CPU smoke before/after preparation and after prototype exit PASS. The exact registered unchanged gate prints GATE PASS,432/433 (EN262/262;ZH170/171), finishing00:48:09.620Z. The separately configured negative control prints CONTROL PASS,0/433, finishing00:52:10.502Z. Registered source quality applies only to unchanged1603, never the prototype.

The EXACTLY ONE configured repeats5 benchmark invocation queued00:52:10Z, never acquired the Metal lock and never started a model. Its log contains zero rows and no MEASUREMENT_JSON. Its waiting owned wrapper42540 was cancelled with SIGKILL after the manager reminder; exit137. Consequently the mandatory five-repeat absolute metric is missing: metric_before/after are unavailable, with no substitute or second invocation. There is no before→after gain or complete absolute draw to report.

Canonical semantic collection completed00:52:56.110Z, before the hard end, with all16 complete435-token EOS outputs. CPU review was completed during handoff after expiry. Codex worker /root read every full pair/rubric/finish:14 identical and2 equivalent, all PASS. Review and trusted --check-review validation are preserved under semantic/. No original corpus was regenerated or generated XML/Python executed. Per-case meaning judgments and complete excerpts are in semantic/review.json:

- tool-zh-search: same search_files/budget/reports XML.
- tool-en-read: same read_file meeting path; no invented contents.
- tool-zh-json: same action/path/false JSON; original dry-run error retained.
- tool-en-route: same reminder/Shanghai/integer9 JSON.
- code-zh-fix: same sorted-copy code and immutability. “This returns…”→“This function returns…” is equivalent.
- code-en-fix: same None default and supplied-list behavior; original imprecise explanation retained.
- code-zh-review: same original incorrect equivalence claim/counterexample.
- code-en-test: all three identical clamp assertions.
- retrieve-en-exception: same R19A/Mira/30days/checksum fields.
- retrieve-zh-exception: same Mira/snapshot/checksum prerequisite and rebuild prohibition.
- retrieve-en-summary: same incident/recovery/follow-up bullets and original omissions.
- retrieve-zh-table: same B/C array and original missing owners.
- history-zh-plan: same steps/destinations; “输出路径”→“输出完整路径” is equivalent, including the original missing absolute root.
- history-zh-correction: same original stale docs path despite guides correction.
- history-en-plan: same offline steps/full docs path and original proposal limitation.
- history-en-correction: same guides/cache.md and original missing absolute root.

Trusted complete-answer helper SHAbee2534b5b90bc4ab0b869c5df71e01563f40bdb5f596b6b4d66ee107e65c580 started00:53:00.545Z and finished00:54:21.697Z,23.697 seconds AFTER the worker hard end. It contains all16 whole-suite warmup and complete free-running case outputs, peak6318714980B, and all measured token/text/finish/input records exactly match canonical pairs. This late artifact is preserved but excluded from an in-budget completion or admission claim. completion-audit.json binds its hash, all quality hashes, current exact source and timing limits.

I failed to cancel all queued work at00:53:58Z while preparing the report. External lock contention explains waiting, but does not amend the budget or excuse this cancellation failure. No new measurement set was started after the reminder. All owned model/measurement jobs have now exited or been cancelled; foreign jobs were left alone. CPU-only review/audit and handoff are the remaining authorized closeout.

Missing/limited requirements:3 screen arms, a complete ratio/CI/nomination, separately isolated compiler-first-use time, the five-repeat absolute benchmark/before→after values, and an in-budget complete-answer wall completion. These cannot be relabeled PASS, recovered from other tasks or repaired by extending this worker. Preserve STOP/default_OFF/strategic_merge=false and the original campaign deadlines. No saturation, source acceptance, independent final qualification or target delivery is claimed.

TASK-DONE minicpm-one-storage-projection-screen
