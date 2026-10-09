# Qwen3 M4 stage01 — delivery pending

Status at 2026-10-09 08:50 UTC: the campaign has admitted one source change,
async native-shape prefill, at `84ab19d76233da2f41e2872c242021b848e657a0`.
Final source qualification is running. Promotion, public target publication and
exact public-entry hardware qualification have not yet completed. Search coverage
remains incomplete; this report does not declare saturation or a deployable target.

## Scope and fixed budget

Qwen/Qwen3-0.6B revision `c1899de289a04d12100db370d81485cdf75e47ca`, Apple M4
with 16 GiB, BF16, macOS 27.0.1, MLX 0.31.2 and MLX-LM 0.31.3. The fixed workload
uses 16 bilingual questions in four equally weighted categories, batch and
concurrency 1, context 2048, maximum 160 output tokens, greedy no-thinking
generation, natural EOS and fresh KV. Original answers remain bound to `df22b0b8`.

The owner authorized 12 hours total and up to three worker agents on one physical
M4. All model work serializes through the common Metal lock. The original source
cutoff is 10:43:22 UTC and hard end is 12:43:22 UTC, October 9. Twelve dispatch
attempts are now counted, including the retained failed launch; no task slot
remains after the active final qualification. No automatic renewal is authorized.

## Accepted source result

The accepted schedule preserves native prefix shapes and the final M1 call. It
submits the N−1 prefix roots asynchronously, retains their lifetime through normal
completion, and leaves other state shapes on the existing fallback. This result
does not demonstrate physical GPU overlap or complete full-step graph coverage.

| Full40 source-pair draw | Base → candidate complete-answer latency | Ratio | One-sided 95% upper ratio |
|---|---:|---:|---:|
|Worker|215.508 → 212.991 ms|0.988320|0.991480|
|Worker confirmation|215.980 → 213.861 ms|0.990192|0.995047|
|Independent supervisor|214.813 → 213.283 ms|0.992878|0.998216|

The independent gain is **0.712241%**, admitted as ENABLE under the prospectively
fixed stable-gain rule. All per-case and TTFT/TPOT guards passed. All 16 complete
answers and 5,760 timing occurrences preserve the frozen original outputs.
Teacher-forced agreement is 220/222 overall, 108/109 Chinese and 112/113 English;
the corrupt-output control detects the corruption. Original factual errors remain
original errors, not evidence of factual correctness.

See the [accepted task report](../../runs/qwen-extreme-lazy-prefill-boundary/RESULT.md)
and [manager source/evidence audit](../../campaigns/qwen3-m4-extreme-20261009-s01/preparation/LAZY-PREFILL-TERMINAL-AUDIT.json).
Source admission to the campaign does not substitute for final delivery checks.

## Retained trials and comparison limits

| Trial | Bounded outcome |
|---|---|
|Current-OS calibration|Worker and independent full40 passed at unchanged seed; earlier OS calibration failure remains preserved.|
|Initial peer attempt|Zero model draws because an unrelated service held the shared lock; incomplete resource block, not a mechanism rejection.|
|Available peer study|Eight peer services and 256 reviewed outputs retained. ET 217.11 ms versus SGLang 198.34 ms is descriptive; two peer answers are uncertain, versions differ and resource limits remain. No parity or superiority claim.|
|Host-boundary observation|Complete qualification and observer joins passed, but order and observer bias prevent attribution of removable host time.|
|Single-pass prefill|Aggregate ratio 0.946134 failed the immutable Voldemort-English case guard at 1.031554. No confirmation or source admission.|
|KV allocation 128/64|Both complete fixed native screens failed case guards; no HTTP gain draw or runtime admission.|
|Fresh-prefix compilation|Native aggregate ratio 1.001365 and two case guards failed.|
|Constant preparation|Native ratio 1.016308 and four case guards failed. CPU interference and observer limitations are retained; no unchanged redraw.|
|Head row mapping|Candidate/compiler ratio 1.005567 and nine state guards against each reference failed, despite exact full logits. No production installation or HTTP gain draw.|

Every terminal trial is archived. The head archive's oversized tensor artifact
remains both in its local worktree and an exact hash-verified external copy;
supported retention resolved the archive failure without discarding evidence.
Its worktree cleanup is intentionally blocked. The launch failure and supported
recovery retain the original task, deadlines and counted failed attempt.

## Qualification and remaining obligations

The last task, `qwen-extreme-final-source-qualification`, is read-only at exact
`84ab19d7`, with worker handoff 09:00:41 UTC. Its canonical 16-answer collection
is present and the manager has read every complete pair. Worker full40, numerical
gate, corrupt control and all1,920 occurrence joins pass the
[manager evidence audit](../../campaigns/qwen3-m4-extreme-20261009-s01/preparation/FINAL-SOURCE-WORKER-AUDIT.json).
The worker same-source timing is252.725612->253.223091ms. Independent full40 and
the final archive are still pending. Same-source timings are descriptive and
cannot add another gain claim; the changed absolute latency from earlier studies
is retained without an unmeasured causal explanation.

Event161 records the worker handoff at08:50:27 UTC with
`successful_source_qualification: true` for the worker checks only. The draw's
gain and calibration flags remain false. Its Chinese Voldemort case ratio is
1.043470656301, above the source-gain guard. The prospectively fixed read-only
qualify mode applies no gain or calibration test; this result neither changes
those flags nor admits another optimization. Independent verification remains
the next authority.

Only an independently green exact-tip archive permits supported promotion.
Publication then requires the reviewed schema-3 closure and qualification through
the exact public `run.py`, followed by recorded complete-answer review and a green
receipt/note for that immutable target. The
[delivery continuity handoff](../../campaigns/qwen3-m4-extreme-20261009-s01/preparation/POST-TERMINAL-DELIVERY-HANDOFF.md)
preserves these obligations if the supervisor stops the manager at task-budget
exhaustion. It does not authorize concurrent controllers or extra budget.

Nine directions and 25 recipe associations remain unresolved before final
qualification. Full-step graph execution, broader block geometry, host feedback,
state ownership, attention dispatch and arithmetic seams retain their separate
evidence gaps and reopen conditions. The
[coverage record](../../campaigns/qwen3-m4-extreme-20261009-s01/OPTIMIZATION-COVERAGE.md)
and [recipe audit](RECIPE-AUDIT.md) preserve those limits. The pre-final recipe
browser check passed: 107 entries, zero errors or warnings. Bounded native rejects
with no isolated general mechanism produced no new recipe or generalized ANTI.

Final delivery receipt, exact target commit and terminal search status must be
added after their actual transitions. If the original hard end prevents delivery,
record the incomplete obligation and wait for new owner budget.
