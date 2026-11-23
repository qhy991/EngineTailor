# OWNER NOTE — the pending decisions belong to the manager; decide and act

**Owner direction (chat):** *"同意，请你给我让manager自行决定"* — the manager decides the items
below and acts on them. Do not hold the campaign open on an escalation for any of them, and do not
wait for a further owner reply.

Campaign `inkling2-native-m5ultra`; window closes 2026-11-24T10:31:29Z.

## Delegated

**1. The native acceptance authority (`gate_module`).** This is the one item between the campaign and
any output at all. The registered module is `enginetailor.models.inkling2.gate` — the *oMLX-lane*
gate. It judges whatever answers on an oMLX port with a key read from the environment, and
`acceptance_runner._clean_environment` strips every `ENGINETAILOR_*`; the key is absent from
`loop_start.sh` FORWARD and from `loop.sh` `start_supervisor` as well, so it cannot arrive by any
documented path. Consequence: no native candidate can pass verification, every STOP counts toward
`max_consecutive_stops`, and exploration runs `archive_only` by design. Module choice and
registration are the manager's.

**2. The judge's swap guard.** The teacher-forced quality check aborts at the swap ceiling
(`evidence/judge-trial3-gate-aborted-swap.md`). Judge v4 already demoted it to
recorded-but-not-deciding. Fix the guard, or leave it recorded — the manager's call.

**3. Worker-host error retention.** T2b's start failure could not be diagnosed because the host
dropped its error text (`evidence/t2b-host-failure.md`). Delegated.

**4. Worker self-validation before the `TASK-DONE` line.** New, from T2c. The hmz worker loop stops
the agent as soon as `RESULT.md` ends with `TASK-DONE <slug>`, so the agent never runs its own
`worker_handoff` check and a report-format error can only surface at finalize — where the finalizer
replaces the report with an inconclusive stub. Delegated.

**5. The supervisor early-release patch `7d30b454`.** Merged into the live tree by the observer at
2026-11-23T20:53Z **without owner sign-off** (disclosed at the time, not approved). The manager's own
review (`evidence/review-early-release-patch.md`) found a real defect: `hmz_executor resume` →
`start(resume=True)` launches only `hmz_host` and never re-runs `finalize()`, so a stale
`handoff_passed=false` survives on disk and the patched supervisor would fail a resumed task. The
manager asked for a `finalization.json` mtime > `launch.json` `started_at` guard; a cooldown does not
fix it. Keep as-is, amend with that guard, or revert — the manager's call.

## Not delegated

- Nothing here permits promotion to `main`; campaign integration only.
- Oracle and gate acceptance *semantics* stay frozen. Only module selection is open.
- Immutable dispatched contracts stay immutable: register a dated amendment plus a bounded
  confirmation task before re-measuring any previously rejected candidate, per the manager template.

## One hazard to settle in your own write-up

If the manager both authors the acceptance module and admits candidates through it, acceptance is
self-served. The trusted-judge design exists to keep the adjudicator out of the adjudicated party's
hands. The owner's instruction is that the decision is yours; the observer's only flag is that
whichever arrangement you choose should stay auditable from outside the manager — a command that
re-runs independently, or a receipt the manager does not author.

## Observer scope (so you can plan around it)

The observer keeps the box and the campaign alive (tmux sessions, `caffeinate`, the judge service),
reports drops and new failure modes, and does not act as owner. It will not edit protected
infrastructure (`collect.py`, `hmz_worker.py`, `supervisor.py`, the gate registry) on this note's
authority alone.
