# OWNER DECISION — integration rule v2 for future units of inkling2-native-m5ultra (2026-11-27)

**Owner (chat, 2026-11-27), verbatim:** 「同意修改」 — in reply to the manager's proposal (same chat): change rule 3, the
campaign's pre-registered integration rule; hold rule 1 (judge engine environment / MLX commit policy) until a read-only
sweep shows a gain; leave rule 2 (content allowance for non-bit-exact changes) unchanged.

## What changes

The integration rule that every source unit pre-registers in its contract (Stage 3/4 text: "for each prompt length the
sum of the two cells' TTFT ≤ 1.02 × R's sum, and every cell TPOT ≤ R, R = the latest same-tree trial") becomes:

1. **Reference R′:** a full-tier judge trial of the unit's base tree, submitted immediately before the candidate's
   full-tier trial (adjacent, same host state), named in the contract before the candidate is judged. Cost ≈ one extra
   full trial (median 1202 s since trial 59).
2. **TTFT guard (unchanged):** for each prompt length the sum of the two cells' TTFT ≤ 1.02 × R′'s sum.
3. **TPOT guard:** every cell TPOT ≤ **1.010 × R′** (was ≤ R).
4. **Gain**, one of:
   - route 1: suite ≤ 0.995 × R′;
   - route 2: suite < R′, plus a pre-registered paired in-process A/B (AB BA AB BA AB) on the cells the change targets,
     ≥ 4 of 5 pairs positive and median gain > 0.
5. WIN / ENABLE keep their form (WIN = rule + suite ≤ 0.95 × R′; ENABLE = rule + gain route). Several pre-registered
   exact levers may be bundled in one unit, each behind its own `RUNTIME_*` kill switch and with its own paired A/B.

## Why (evidence: `evidence/integration-rule-aa-20261127/`)

Replayed on same-tree trial pairs since trial 54: an unchanged tree fails the old rule 64% of the time and a tree that
is truly 0.5% faster fails it 29% of the time; under v2 the guards fail an unchanged tree 7% of the time and a 0.5%-faster
tree 0% of the time. The old rule's "every cell ≤ R" against one non-adjacent trial is a coin flip, not a guard (Stage 3/4
STOPs T4, T3, T7b, T8 by this rule; T4, T3 and T7b later integrated through a pre-registered same-host re-measure of R; T8 was a real regression).

## What does not change

- The judge's admission rule (`orchestrate/inkling2_judge.py` `decide`), the judge, the gate, the evaluators, the
  baselines and every threshold in them — no harness file is touched.
- Rule 1 (the judge's engine environment) and rule 2 (content allowance) — see the owner's choice above.
- Stage 1–4 outcomes: v2 is not retroactive. It applies from the first unit dispatched after this decision (Stage 5).
- Re-check trigger: if R′ and the previous same-tree trial differ by > 0.5% suite, re-measure R′ before judging the
  candidate; re-run `aa_rule_sim.py` when the host regime changes.

## Follow-up decision on rule 1 (owner, chat, 2026-11-27, verbatim)

> 那就先不改了，就这样吧，因为之后要在64g的机器上测试

After the read-only sweep (`evidence/commit-policy-sweep-20261127/`: e100k `MLX_MAX_MB_PER_BUFFER=400` −1.95% cycle,
≈ 1.9 suite s, peak +4.2 GB; e1k no gain), the judge's engine environment stays **unchanged**. Reason: later testing is
on a 64 GB machine, where the extra peak memory matters. Not to be reopened without the owner.
