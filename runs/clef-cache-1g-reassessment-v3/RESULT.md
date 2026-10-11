---
slug: clef-cache-1g-reassessment-v3
verdict: ENABLE
gate: PASS
default_on: true
win_bar_met: false
strategic_merge: true
regressions: saved inventory-064-zh latency +0.3520105945% within the 3% guardrail; no output regression; later independent anchor passed
metric_name: screen6_geomean_request_ms
metric_before: 6567.117948480863
metric_after: 6096.935947397898
metric_direction: lower
metric_level: L1
cell: clef-flash9b-m1pro-text-b1-4k
gate_module: enginetailor.models.clef_flash.reassess_gate
precision: mlx_affine_q4_g64
recipe_outcomes: prefill-fp8-board-8gb-weightprep-empty-cache-vram-crater=NOT_APPLICABLE;prefill-fp8-board-8gb-weightprep-cpu-stage-defrag=NOT_APPLICABLE;growing-window-ramp-cost-is-first-touch=NOT_APPLICABLE
direction_id: clef-cache-amended-review-v3
direction_outcome: TESTED_WIN
direction_reason_code: MEASURED_WIN
direction_reason: Exact archived source and saved outputs pass the amended CPU screening gate with 5/6 positive pairs and 7.159639963% aggregate reduction; the later supervisor anchor also passed with zero active-memory growth.
direction_evidence: RESULT.md,runs/clef-cache-1g-reassessment-v3/evidence/gate.log,runs/clef-cache-1g-reassessment-v3/request-reassessment/worker.json,runs/clef-cache-1g-reassessment-v3/evidence/semantic-review.json
summary: Amended worker GATE PASS with zero new worker requests; later independent confirmation passed using the four remaining calls; historical FAIL unchanged.
---

The registered CPU worker gate passed for commit
`dfbeb02cb0d92110843dac42770fe35395ebbb5b`. This proposed ENABLE under the
new contract, subject to independent supervisor verification. The supervisor
subsequently produced a passing confirmation receipt; the dated addendum below
records that result. The worker gate alone did not authorize integration.
`default_on: true` describes this task branch. `TESTED_WIN` records the screening
result; `win_bar_met: false` avoids claiming a major WIN.

The following worker audit was completed at 10:14:54 UTC. Statements about
pending confirmation and request counts in that audit describe that point in
time; the final addendum records the later supervisor evidence.

The integration value is the exact previously measured complete MLP and 1 GiB
free-buffer cache policy, whose saved timings now satisfy the amended fraction
rule. No new optimization or timing draw was made. The old task
`clef-mlx-cache-1g-v2` remains FAIL, including its original TASK, compiled
contract, outputs, review and absent old worker PASS seal.

The target is unchanged: `mlx-community/clef-flash-4bit` revision
`b5adbe2c3a95200d4bf04a0727c8ec457157d5e1`, Apple M1 Pro with 16 GiB unified
memory, affine Q4/group64 backbone and BF16 joint head. Requests are text-only,
serial batch 1, at most 4096 input tokens, `truncate=False`, with complete raw
probability distributions. The pinned versions are MLX 0.32.3, MLX-LM 0.32.0
and MLX-VLM 0.7.4. The gate used
`/Users/haiyan/Documents/Infinity/Agent4Kernel/clef-flash-env/bin/python`
and the supplied snapshot at
`/Users/haiyan/Documents/Infinity/Agent4Kernel/models/clef-flash-4bit-b5adbe2`.
The dispatch-owned `CUDA_VISIBLE_DEVICES=0` remained unchanged. No model load,
GPU diagnostic, activation capture, profiler or benchmark inference ran.

Memory: I read the declared recipes, INDEX, the canonical Clef experience
entry, both amendments, the reassessment manifest, the old report and the
independent eligibility audit. The old failure is recorded in canonical
EXPERIENCE.md at 2026-10-10T09:11:32Z. The independent audit's SHA256 is
`90ba8c9ef8bc407620708de6b8ac0ced07f49892bfd3ed0b511260a607e48e11`;
its status remains INDEPENDENT_PENDING. The first dense-MLP candidate stays
ineligible under the amended rule.

Evidence: the bound old report records synchronized 32-MLP diagnostic totals
of 2220.36, 9722.90 and 18506.99 ms at T=405, 1873 and 3514. These intervention
times rank consumers; they are not additive GPU-busy shares or a calibrated
recoverable ceiling. The candidate combines per-call dense MLP evaluation of
the original packed weights with a 1 GiB cache cap. The available evidence
does not isolate the cache cap's causal contribution or prove paging or
fragmentation as the timing mechanism. No new profile is permitted by this
zero-request task. The full old report is preserved in
[prior/result.md](runs/clef-cache-1g-reassessment-v3/evidence/prior/result.md).

Hypothesis: the exact archived implementation and saved outputs satisfy the
new strict >80% performance fraction while all other checks remain unchanged.
The prospective worker statement is in
[HYPOTHESIS.md](runs/clef-cache-1g-reassessment-v3/evidence/HYPOTHESIS.md).
Its separate independent timing and memory conditions remain untested here.

Try: after CPU smoke passed, I copied `engine.py` directly from old candidate
`c508902f46c26d9871311d0fda320bd18b3f23cd`, verified SHA256
`f4e1893c23380279a09f56febb6f4d56c052ddf34c82a643b28c5de857a32fbb`,
ran CPU smoke again and committed only that file. This preserves every byte,
including the experimental VERDICT docstring, all 32 complete MLP replacements,
the original compiled SwiGLU, per-call dequantization and cache value. There
is no new helper, compiler wrapper, dependency edit or oracle change.

The measured old baseline is `a12463d0fb7a303a72cf5329095e8eab570a7488`.
The new dispatch base is `ba4750e22c5233fce8913a252f380b61eeb5476f`.
The protected stock loader remains the rollback. The trusted gate verified
the complete old/new runtime inventories and exact reviewed differences in
`explore_gate.py`, `reassess_gate.py` and `run.py`. Those judge changes were
already in the dispatch base. It also verified unchanged prediction AST and
arm/comparison helper ASTs. Its source-equivalence proof is in
[worker.json](runs/clef-cache-1g-reassessment-v3/request-reassessment/worker.json).

The initial generic smoke invocation in the Clef environment failed because
that MLX environment does not contain PyTorch. Its log is retained as
[smoke-before.log](runs/clef-cache-1g-reassessment-v3/evidence/smoke-before.log).
The dispatch explicitly supplies the supervisor Python at
`qwen-tts-env/reference-venv/bin/python`. Repository-wide
`python -m enginetailor.smoke` passed there before and after the edit.
The registered `enginetailor.models.clef_flash.smoke` passed before and after
in the pinned Clef environment. These are CPU checks; neither environment
was modified. Logs are in
[smoke-before-reference.log](runs/clef-cache-1g-reassessment-v3/evidence/smoke-before-reference.log),
[smoke-after-reference.log](runs/clef-cache-1g-reassessment-v3/evidence/smoke-after-reference.log),
[smoke-before-clef.log](runs/clef-cache-1g-reassessment-v3/evidence/smoke-before-clef.log)
and [smoke-after-clef.log](runs/clef-cache-1g-reassessment-v3/evidence/smoke-after-clef.log).
The actual branch guard passed with `--warnings-as-errors`;
[guard.log](runs/clef-cache-1g-reassessment-v3/evidence/guard.log).

Judge: I invoked `python -m enginetailor.models.clef_flash.reassess_gate`
once with `ENGINETAILOR_REQUEST_ROLE=worker`, after committing. It exited 0
and printed `GATE PASS` at 2026-10-10T10:14:54.813802Z. The same command is
the task's benchmark authority; no separate benchmark ran. See
[gate.log](runs/clef-cache-1g-reassessment-v3/evidence/gate.log) and
[gate-execution.json](runs/clef-cache-1g-reassessment-v3/evidence/gate-execution.json).

| Fixed timed case | Baseline ms | Candidate ms | Reduction |
|---|---:|---:|---:|
| eligibility-01-en | 3194.935708 | 2640.373875 | 17.357527152% |
| incidents-06-zh | 3493.6685 | 3122.595209 | 10.621307975% |
| inventory-008-en | 3365.996375 | 2990.526792 | 11.154782750% |
| inventory-064-zh | 13329.499375 | 13376.420625 | -0.352010595% |
| inventory-128-en | 25051.212875 | 24785.542625 | 1.060508532% |
| inventory-024-zh | 6393.64975 | 6283.514667 | 1.722569851% |

The saved `screen6_geomean_request_ms` is 6567.117948480863 to
6096.935947397898 ms. The reduction 0.0715963996339869 exceeds frozen A/A
noise 0.04074596377288886. Five of six pairs improve, so the strict integer
criterion is `5 * 5 > 4 * 6`. The worst regression 0.003520105945464369 is
below 0.03. These are six distinct fixed cases with one timed observation per
arm, not repeated AB/BA blocks. The warmups, routing/tool correctness cases
and future independent anchor do not increase the denominator. No sample was
added, deleted, duplicated or redrawn.

The gate recomputed fidelity and quality for all 16 observations from the
unchanged frozen corpus. All succeeded and all complete semantic outputs,
including encoded fields and token IDs, equal their originals. The eight
selected cases contain 20 decisions and 52 raw probability entries; maximum
and mean probability errors are zero. The actual-output swap, NaN and missing-ID
controls were rejected for their intended numerical or coverage reasons.
The new receipt retains these controls and validates the original review.

I read every complete original/candidate answer pair, including all logits,
raw probabilities and SystemOne answers. All eight are semantically equivalent.
Refund denial, Chinese incident routing, four inventory decisions and the
unapproved-write classification remain unchanged. The English routing case
retains its stock mistake: severity level 1 has probability
0.47217249870300293 versus level 0 at 0.4576452672481537 even though the
payment system works; score 0.6125 is unchanged. No new omission, contradiction,
refusal, unreadable field or truncation was found. The fresh review of these
saved outputs is bound to this candidate through the equivalence receipt in
[semantic-review.json](runs/clef-cache-1g-reassessment-v3/evidence/semantic-review.json).
The full unchanged pairs and prior review are retained in
[prior/pairs.jsonl](runs/clef-cache-1g-reassessment-v3/evidence/prior/pairs.jsonl)
and [prior/review.json](runs/clef-cache-1g-reassessment-v3/evidence/prior/review.json).
The fresh review does not claim new model collection.

Saved retained active memory is 6194253310 bytes for every request in both
arms. The baseline cache range is 1135390292 to 5352250724 bytes, versus
992404512 to 1073453416 for the candidate. Lifetime peaks are 7137068316 and
7381487218 bytes respectively. These are saved worker observations, not the
required independent repeated-anchor memory check. Peaks were not reset per
case. The cache cap controls free cached buffers, not active allocation, RSS
or swap. See [saved-data-summary.json](runs/clef-cache-1g-reassessment-v3/evidence/saved-data-summary.json).

The new compiled contract SHA256 is
`caed29b0e88541d7e3aa312900c2e050eea80a48f27da21d816c252c43aba350`.
The old compiled contract SHA256 remains
`ee681b731692d220ff5a3b6ae577b6428b4acac5fb8e79e51c26b787cc95243e`.
The new receipt binds the exact amendment, manifest, old/new source and
ledger prefix. The canonical ledger remains
`campaigns/clef-flash9b-m1pro-mlx-12h-20261010/request-budgets/clef-mlx-cache-1g-v2.jsonl`
under the archive-main data root. Before and after the CPU gate its SHA256
is `405fd48eb664e0e3a05359888e2ca78cc4788a18b1fde59de43ee5b495179db2`.
The original request accounting is worker=16, verifier=0. This reassessment
adds worker=0, verifier=0, leaving cumulative total=16/20. No ledger was
initialized or reset. The old PASS seal remains absent; the new CPU audit
seal exists only under this new task's request-reassessment directory.

The old worker claim interval was 2026-10-10T09:02:39.282188Z through
09:05:07.578800Z, with baseline warmup plus six timings followed by candidate
warmup plus six timings and two correctness calls. Independent execution had
not occurred at the CPU worker audit. Its timestamp and elapsed separation were
then pending. The supervisor was required to append exactly the existing B-warm, B-timed,
A-warm, A-timed schedule for `inventory-064-zh` to the same ledger, using the
exact old candidate and baseline. It must confirm unchanged full outputs,
a positive warmed anchor and at most 2 MiB active growth per arm. A failed
confirmation is terminal with no redraw. Even a positive anchor is one later
pair; it does not establish repeated temporal stability. The environment
payload and hardware checks passed; thermal state, paging and other resident
applications are not controlled by this audit.

All three recipe outcomes are NOT_APPLICABLE literally. The empty-cache
recipe motivated attention to retained free buffers, but its CUDA/WSL2/FP8
mechanism is not established on MLX. The CPU-stage-defrag recipe cautioned
against equating cache reduction with fragmentation relief; this task permits
no FP8 staging or weight transformation. The first-touch recipe cautioned
against attributing shape/order effects to the cache policy; this workload
has no growing rollout and the fixed warmup schedule was preserved. No new
recipe or transfer claim is warranted without a demonstrated causal mechanism.

Only `engine.py` is committed. RESULT.md and all runs/** artifacts remain
untracked or ignored. Final 542-case quality qualification, target delivery
and unresolved optimization-floor coverage remain outside this worker result.

The later supervisor receipt is now available in
[verifier.json](runs/clef-cache-1g-reassessment-v3/request-reassessment/verifier.json).
It consumed exactly the four remaining claims in the prescribed order. The
first verifier claim was 2026-10-10T10:17:58.715330Z, which is 4371.13653
seconds after the last old worker claim, or about 72 minutes 51 seconds.
The last verifier claim was 10:18:42.434098Z. The warmed timed anchor was
11755.679917 ms for the old baseline and 9969.0515 ms for the exact old
candidate, a reduction of 15.1980015585%. Both arms retained 6194253310 active
bytes after warmup and timing, so each had zero active-memory growth against
the 2097152-byte limit. All four complete outputs exactly match the frozen
original. I read the complete verifier outputs and checked their receipt
hashes, source/claim bindings and the trusted saved-output comparator;
[independent-receipt-review.json](runs/clef-cache-1g-reassessment-v3/evidence/independent-receipt-review.json).

The final accounting is old worker=16, new worker=0, verifier=4, total=20/20.
The original sixteen-claim prefix is unchanged. The final ledger file SHA256
is `4a43895aee6d5f4739791314c2574a5d55961bc0584c12de86b512a419aadd7e`;
the final claim hash is
`b8654b31d9f4dc87c19054db204d541503a086cde264991dc5a044520e33064a`.
No allowance remains. These independent calls were executed by the supervisor,
not by this worker. No additional inference was used to review them.

This later positive pair satisfies the configured independent confirmation.
It is a different session from the old six-case draw. It does not prove
repeated temporal stability or qualify the full 542-case suite. The receipt
retains `screening_only: true` and `final_quality_qualified: false`; it reports
matching pinned environment payloads and hardware while leaving thermal state,
other applications and paging uncontrolled. The old FAIL and all old data
remain unchanged.

TASK-DONE clef-cache-1g-reassessment-v3
