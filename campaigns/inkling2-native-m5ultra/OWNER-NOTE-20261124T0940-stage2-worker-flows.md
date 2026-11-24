# OWNER NOTE — Stage 2 worker flows: stop defaulting every task to `ralph_loop`

**Owner direction (chat, 2026-11-24 ~09:40Z):** *"同意"* — to the observer's analysis of the hmz flows used in stage 1.
The manager keeps the authority to choose flow, roles and models per task; this note sets the defaults it should apply
in the Stage 2 continuation and asks it to record any deviation with its reason in `PLAN.md`.

## What stage 1 actually ran

All 15 tasks used builtin `ralph_loop`:
- one `agent` role, with a fresh session every round and state carried only in files;
- no `hmz_agents` and no `hmz_max_cost` (every manifest has `max_cost: null`);
- no review inside the flow; acceptance came only after the fact, from the judge and the independent verify.

Observed costs:
- graph-scope-c shipped an unnoticed e10k TTFT regression (2.855 → 3.656 s);
- the 7200 s turn cap killed T1 and prefill-full-attention-a outright;
- every round re-read the code from scratch.

## Defaults for Stage 2

1. **Source-changing tasks** (the MTP/DSpark port and any decode or prefill change) use builtin **`rlar`**:
   - the actor is opus;
   - the reviewer is a different pool model, such as kimi, run in a fresh session;
   - the reviewer must check, before `done`, for per-cell regressions (TTFT and TPOT in all six cells), token identity or
     the semantic arm, reward hacking against the judge, and RESULT front-matter validity.
2. **Read-only measurement and qualification tasks** stay on `ralph_loop`.
3. **Set `hmz_max_cost` on every task.** Size it from the stage-1 usage of comparable tasks and record the figure in the
   task contract.
4. **Respect the 7200 s turn cap by design.**
   - Split the MTP port into bounded units, each ending in a judged or token-checked state, such as draft head load and
     parity, then verify-cycle integration, then acceptance tuning.
   - Alternatively, use `stateful_ralph` where one long context clearly pays.
   - Do not let a single turn carry the whole port.
5. If an hmz flow cannot express what a task needs, the manager may author a workspace flow `.py` (hashed at prepare).
   It must declare every role it uses.

## Unchanged

Acceptance authority (`gate_native_judge`, pinned judge), oracle and gate semantics, immutable dispatched contracts,
and the not-delegated promotion to `main`.
