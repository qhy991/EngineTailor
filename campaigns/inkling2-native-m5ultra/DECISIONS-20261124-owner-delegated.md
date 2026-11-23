# Manager decisions on the owner-delegated items (2026-11-23T23:20Z–23:55Z)

Authority: `OWNER-NOTE-20261124T0716-manager-decides.md`. The owner delegated these five items to the manager ("decide and
act; do not park the campaign on an escalation"). Not delegated, and not done here:
- no promotion to `main` of target source (campaign integration only);
- no change to oracle or gate acceptance *semantics*;
- no edit to an immutable dispatched contract.

The code changes land in one commit with tests. Each item lists the decision, the reason, and how to audit it from outside the
manager.

## 1. Native acceptance authority: register `enginetailor.models.inkling2.gate_native_judge`

**Decision.** A new registered gate. It runs **no model and makes no measurement of its own**. GATE PASS iff the pinned native
judge has already ADMITTED the exact candidate commit at full tier. It is a `trusted_entry` gate: the reviewed module bytes run
from the control checkout, so task bases that predate the module (the campaign tip `e9f833ec`) are judged by the same code.

What it checks:
- `judge.json` matches its hash pin (`7f6c42ef…`), and every input that `judge.json` itself pins still matches: the two judge
  scripts and both stored oMLX baselines.
- Ledger rows for the commit: engine `enginetailor-native`, tier `full`, status `measured`. At least one must exist, and
  **every** one must be ADMITTED. A contrary measured trial fails the gate, so re-submitting until a favourable draw cannot pass.
- For each ADMITTED row, the verdict is re-derived from the judge's own numbers with the judge's config noise:
  - schema;
  - baseline sha = the pinned full baseline;
  - semantic PASS;
  - garbled 0;
  - every cell TTFT change ≤ 2%;
  - suite change ≤ −3%.
- The judge's evaluator digest is recomputed from the candidate worktree with the judge's formula and must equal the recorded one.
- The per-trial `receipt.json` the judge wrote must exist and agree with the ledger row.

`--negative-control` replays the decision on five perturbed copies of the commit's real evidence (unknown commit, verdicts
flipped, evaluator digest changed, a contradicting REJECTED trial, receipt missing). Every copy must be convicted → CONTROL
PASS.

**Why this and not a model-running gate.**
- OBJECTIVE defines acceptance as exactly the judge's ADMITTED verdict, and the teacher-forced arm is recorded only (owner
  decision 2026-11-23).
- A gate that re-runs the model would be a second adjudicator with a different rule, and on this one-GPU box it would add
  ≈ 45 min per verification.
- Restating the judge keeps one authority.

**The self-service hazard the owner flagged.** The manager authored this module and also chooses what to dispatch. The module
cannot create a verdict:
- the ledger and receipts are written only by the judge service;
- the judge is hash-pinned through `judge.json`, and the gate pins `judge.json`;
- the evaluators are checked against the candidate.

The manager can only *request* a judge trial, and the no-contrary-trial rule removes the benefit of requesting repeats.

**Audit from outside the manager:**
- `python enginetailor/models/inkling2/gate_native_judge.py --commit <40-hex>` re-runs the decision on the ledger.
- `tests/test_inkling2_gate_native_judge.py` covers the rule.
- The judge trial itself is re-runnable through `orchestrate/inkling2_judge_service.py --engine native request`.

Live check (23:40Z): `ae0be356` → FAIL (trial 3 NOT_SIGNIFICANT); `f07d39d9` → FAIL (fast tier only); control → PASS.

**Effect on tasks.**
- `tasks/TEMPLATE-native.md` now names the new module.
- Already-dispatched contracts keep `enginetailor.models.inkling2.gate`, which stays registered and unchanged. That includes T5
  `native-decode-dispatch-fusion-a`, so its verification will still fail closed.
- A judge-ADMITTED commit from such a task reaches the integration branch through a bounded confirmation task under the new
  module (fast-forward to the exact commit; the gate binds the exact commit's judge receipt).
- `evidence/VERIFICATION-BLOCKER-native.md` is resolved for new tasks.

## 2. The judge's swap guard: leave the judge unchanged (teacher-forced arm stays recorded only)

**Decision.** No change to `orchestrate/inkling2_native_judge.py`, `inkling2_judge.py` or `judge.json`.

**Why.**
- The judge is the campaign's pinned adjudicator. All 6 trials so far ran on these bytes, and the new gate pins them.
- Editing it mid-campaign would break trial comparability, and the manager would be editing its own adjudicator — the hazard
  in item 1.
- The aborted arm does not decide admission.
- Running the BF16 reference scorer outside the judge would breach the OBJECTIVE's 2 GB-per-trial swap limit (it grew swap by
  3.6 GB in trial 3).

**Compensating fidelity evidence:**
- token identity vs the base on the three gate prompts, which every task requires;
- the judge's semantic arm, which gates admission.

A teacher-forced `ABORTED` is reported as *not measured*. Reopen this item if a full trial is ADMITTED while token identity
fails: then the fidelity alarm matters, and a dedicated owner-reviewed scorer bound is the fix.

## 3. Worker-host error retention

**Decision.** Implemented in `orchestrate/campaign/hmz_runtime.error_detail`, used by `hmz_host` (run and cleanup) and
`hmz_worker` (run). A failed receipt now keeps three things:
- `error_chain`: the exception types along cause/context;
- `error_frames`: the last 8 frames as `file:line:function`, repository- or package-relative;
- `error_message`: only when the raising frame is EngineTailor's own `orchestrate/` code, whose messages are fixed strings and
  local paths.

Foreign exception text (SDK/CLI, which may carry remote error bodies) is still never stored. With this, T2b's 0.08 s
`ValueError` would have named its raise site. One candidate site was found while reading the code:
`hmz_executor.start`/`hmz_host` raise unlabelled `ValueError`s for source, clock and manifest pin mismatches.

## 4. Worker self-validation before the `TASK-DONE` line ends the agent

**Decision.** `hmz_worker` no longer stops the agent on the marker alone.
- When RESULT.md ends with `TASK-DONE <slug>`, the host runs the same `worker_handoff.validate` that `finalize()` uses, at most
  every 10 s.
- It writes the outcome to `runs/<slug>/humanize/handoff-check.json`.
- It stops only when the check passes, or after 30 min of an unfixed marker. In that case `finalize()` decides exactly as
  before.
- The host's turn contract tells the agent to write the marker last, run `worker_handoff`, fix every BLOCKED reason, and read
  `handoff-check.json` first in a new turn.

T2c's report, which failed on a `===` delimiter, would have been fixed in-turn instead of being replaced by the inconclusive
stub. Applies to new dispatches; the running T5 host keeps the code it loaded.

## 5. Supervisor early-release patch `7d30b454`: keep, amended with the resume guard

**Decision.** Keep the early release. It returned T2c's slot at 22:30Z instead of 02:24Z: ≈ 3.9 h of the 24 h window.
Amend it with the guard from the manager's review: a `finalization.json` whose mtime is not later than `launch.json`
`started_at` is stale. `hmz_executor start --resume` rewrites `launch.json` and never re-runs `finalize()`. An unreadable
`launch.json` does not release.

The placement point (review finding 1: the probe runs before the supervisor's own completion check) is kept as is. Every task in
this campaign declares `recipe_ids`, so the two validators agree here. The divergence for `recipe_ids: none` tasks is recorded
for a later owner review, not changed.

**Restart.** The supervisor holds the old code in memory. It is restarted at the first quiet window: no verification running,
and before the next dispatch.

## Verification of the change set

- New: `tests/test_inkling2_gate_native_judge.py` 18/18; 6 new `tests/test_hmz_worker.py` cases; 3 new
  `tests/test_campaign_finalized_release.py` cases.
- Regression set (campaign continuation, control plane, deadline, memory hook, task budget, hmz dispatch/worker/host, spawn
  launch, finalized release, acceptance runner, task contract, gate source contract): **427 passed**.
- Pre-existing and unrelated: `test_hmz_executor.py::BoundedAgentTests::test_settlement_cannot_widen_permissions_or_enable_fast_tier`
  fails on the unmodified tree too. Under the manager shell's `ENGINETAILOR_*` worker exports, 20 executor tests and 1 host test
  fail identically with and without this change.
