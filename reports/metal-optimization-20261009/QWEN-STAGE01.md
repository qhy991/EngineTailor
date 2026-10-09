# Qwen3 M4 stage01 — qualified local delivery; search incomplete

Status at2026-10-09 10:20:44UTC: local target
`f09c886f4fc9e208b05ccc639ea389e0f349cbe9` is **hardware-qualified**. Its public
entry completed all40 arms, all1,920 output joins, sixteen full-answer reviews,
numerical gate and corrupt control. Green receipt, Git note and public status agree.
Final source84ab19d7 was independently qualified, archived at790269fc and promoted
to main6639f523. Repair97a57d0d changes only delivery-server retirement; all
runtime bytes remain the accepted source. Old target356799 remains failed and
its evidence is retained. Search is **stopped_incomplete** at12/12 task attempts,
with seven source directions unresolved. No saturation or SGLang superiority
is claimed. The original12:43:22Z hard end was not extended.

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
remains after the completed final qualification. No automatic renewal is authorized.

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

## Final source qualification and delivery

Final read-only task `qwen-extreme-final-source-qualification` retained exact
`84ab19d7`. Event162 records independent ALL GREEN at09:10:19 UTC; event163
records archive `790269fc` at09:10:27. The source/tools/input guard, smoke,
numerical gate and corrupt control passed. The coordinator verified all141
archived files, both complete40 draws and all3,840 benchmark output occurrences,
and read all16 complete original/candidate pairs. Every answer is unchanged,
including the original factual and context mistakes.

| Same-source final qualification | Base → candidate complete-answer latency | Ratio | Upper95 |
|---|---:|---:|---:|
|Worker|252.725612 → 253.223091 ms|1.001968452|1.012349309|
|Independent|252.794841 → 252.400100 ms|0.998438494|1.009145320|

These are descriptive same-source measurements. Both retain false gain,
calibration and case-guard flags; read-only qualify mode prospectively requires
quality, source binding and resources, not gain admission. No new speedup or
successful A/A calibration is inferred. The change in absolute latency from the
earlier source-pair study remains unexplained; no favorable redraw is allowed.
See the [final archive/coordinator audit](../../campaigns/qwen3-m4-extreme-20261009-s01/preparation/FINAL-SOURCE-ARCHIVE-COORDINATOR-AUDIT.json).

After event164 stopped the campaign for max_tasks=12, the manager, supervisor and
workers actually exited. The coordinator then used the prepared delivery handoff.
Supported promotion preserved the exact three-path qualified delta and refreshed
base to `ed7cf54a9402fc890049d20ae860f82da00012bc`. Supported publication created
local orphan target `3567997627651bdd16d9aa30237ef647b51b108c` with28 files and
reviewed delivery tooling `08a8aae00dcf6a6b3fedfb16322ca9b970618e80`. Default fusion
selects the accepted schedule. No remote publication is claimed.

Public qualification used that target's `run.py`, pinned snapshot and common
Metal lock. Check and gate passed (Session and selected stream both220/222;
Chinese108/109, English112/113); corrupt control correctly reached0/222. At
09:36:36 UTC the benchmark failed after30 completed arms: arm30 had32 HTTP and16
native output records but its server exited-9 during cleanup. Full40, public
inference collection and hardware qualification did not complete. The public
`run.py status` correctly reports `unverified_here`; no green Git note exists.

All103 sealed raw artifacts (3,633,451 bytes) and the failure receipt are retained.
The coordinator rehashed them, matched all1,488 observed outputs to frozen
originals and read all16 complete answer pairs. These partial results cannot
supply a full benchmark or substitute for the missing public inference collection.
No partial latency aggregate or new speed claim is reported.

A CPU-only probe of the unchanged lifecycle helper reproduced exit-9 for3/3
synthetic children whose cleanup takes0.60 seconds under its0.4-second grace;
0.05-second cleanup exits0 in3/3. This is a compatible mechanism, not proof of
actual MLX cleanup duration or exclusion of external signals. The model process
and all owned children are gone; the shared Metal lock is free. No tool timeout,
resource rule, oracle, runtime or package was changed, and no benchmark was
redrawn. The source-qualified main promotion remains valid; public delivery is
separately blocked.

See [the failure audit](../../campaigns/qwen3-m4-extreme-20261009-s01/preparation/PUBLIC-DELIVERY-FAILURE-AUDIT.json)
and [CPU probe](../../campaigns/qwen3-m4-extreme-20261009-s01/preparation/public-cleanup-cpu-probe/receipt.json).
The original hard end remains12:43:22 UTC. Reopening requires a separately
reviewed lifecycle diagnosis/repair and a lawful new qualification identity;
repackaging the same failed bytes, dropping the failed arm or weakening cleanup
is not a repair.

## Reviewed normal retirement repair

The [bounded replan](../../campaigns/qwen3-m4-extreme-20261009-s01/preparation/PUBLIC-RETIREMENT-REPAIR-REPLAN.md)
records independent author/reviewer authority and exact before/after adapter
hashes. Normal arm completion now requests source-bound retirement and waits
for exit0 after runner cleanup within the inherited deadline. Emergency grace,
SIGKILL, descendant checks, lease ownership, all numerical/resource validators
and the complete40 protocol remain unchanged. The historical failure cause is
not inferred from the CPU reproduction.

Forty adapter tests,107 delivery tests,10 lease tests and smoke passed. The
existing minimal-closure test omitted an already-required prefill_schedule.py;
its base failure and one-file inventory correction are retained. Publication
review proves all21 runtime/overlay files unchanged, with only actual adapter
bytes and derived metadata differing. Tool pin isf93d4fcd; source pin stays6639.
New targetf09c886f owns one prospectively authorized complete public collection.
This is infrastructure recovery within the original budget, not a thirteenth
optimization task, a redraw of the failed target or a new performance result.

## Completed exact public qualification

At10:20:44UTC the reviewed receipt registered hardware_qualified for targetf09c886f.
[Green receipt](../../campaigns/qwen3-m4-extreme-20261009-s01/delivery-qualification/f09c886f4fc9-1791540446515284000/reviewed-receipt-1791541244286227000.json)
SHA256: `5454e9f0bf980fa29d455040ac1012ca1e322d6836849e9d4328c4f732439b09`.
The [coordinator audit](../../campaigns/qwen3-m4-extreme-20261009-s01/preparation/PUBLIC-REPAIRED-DELIVERY-AUDIT.json)
verifies138 sealed artifacts,5,660,334 bytes, all40 arms and640 warm/640 measured/
640 native output joins. It binds the identified review of every complete
original/public pair; all16 remain unchanged, including original factual errors.
The review-only resume ran no model commands and retained the sealed collection.

Public Session and selected-stream gates are220/222, with108/109 Chinese and
112/113 English; corrupt control is0/222. The public same-source complete-answer
metric is214.420196ms, TTFT44.956279ms and TPOT15.811453ms; peak allocator memory
is1,351,636,200 bytes. These describe this exact delivery. They do not constitute
another source-pair gain, a refreshed SGLang comparison or a resolved explanation
for previous absolute-latency differences. The independently admitted source gain
remains0.712241% from its fixed paired experiment.

Public run.py status matches the qualification note and campaign publication
state. All model/owned service processes exited and the common Metal lock is
free. Source search remains stopped_incomplete: supported direction reconciliation
closes only public delivery, for11/18 closed directions and83/107 closed recipe
associations. Seven directions and24 associations remain unresolved. No task,
manager, clock or budget was restarted; the heartbeat is paused after closeout.

## Remaining search and recipe custody

Seven source directions and24 recipe associations remain unresolved after public
delivery. Full-step graph execution, broader block geometry, host feedback,
state ownership, attention dispatch and arithmetic seams retain separate evidence
gaps. Public delivery closed its delivery direction only; it cannot close
these source mechanisms. The [coverage record](../../campaigns/qwen3-m4-extreme-20261009-s01/OPTIMIZATION-COVERAGE.md)
and [recipe audit](RECIPE-AUDIT.md) retain scope and reopen conditions.

The catalogue has107 recipes. This stage added bounded transfer evidence to the
existing last-position-head and padded-M1 arithmetic recipes; routine negative
screens and unchanged-source qualification remain archived outcomes, not new
recipes. The final browser check after model timing stopped passed:107 recipes, zero
errors and zero warnings. The delivery lifecycle diagnosis/repair and failed draw are retained as infrastructure
evidence. The existing padded-M1 recipe and INDEX record exact Qwen delivery
qualification without claiming a new mechanism or performance transfer.

A future authorized stage should keep Qwen3 as the first target until a valid
current same-contract comparison resolves its observed SGLang gap. First establish
an actual consumed cost for a source-distinct full-step/host/state change; physical
GPU time, copy traffic and removable headroom remain unknown. Do not rerun rejected
bytes or treat API wall time as a recoverable bound. This plan supplies no new
budget, task slot or automatic next stage.
