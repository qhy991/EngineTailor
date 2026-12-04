# Clef native hmz worker

Use TASK.md and task-contract.json. This package is a draft until the owner fills
and validates external evaluator commands and launch timestamps. Never invent a
passing command or treat this draft as authorization to launch.

Native hmz owns execution. Do not start legacy loop/supervisor, register campaign
cells/floors/directions, or edit existing campaign state. Iterate in this isolated
candidate workspace. Only engine.py is mutable initially; additional candidate
operator paths require an explicit allowlist update before edits. All loader,
reference, gate, scorer, frozen outputs and evaluator source remain immutable
outside candidate ownership. Never modify the judge to accept a candidate.

Keep one durable request ledger per round; at most20 complete-model calls including
worker and independent judge, warmups, baseline, correctness and failed attempts.
Submit only if remaining ledger allowance covers the independent schedule. Changing
process, hypothesis name or submission does not reset spent calls. Cheap local
operator checks filter candidates but cannot certify end-to-end gains. Record all
rejects and exact source hashes. Do not silently resume historical spent prefixes.

Use Astra xhigh and owner metal-kernelwiki. Serialize Metal through the shared
lock; timeout inside lock. No new model download or stock542collection. Preserve
original model precision, input schema, complete joint head and all probabilities.

Retain every round's RESULT.md, exact candidate diff, source hash and evaluation
receipts under runs/<round>/. For transferable mechanisms, draft recipes under
runs/<round>/recipes/ using the repository recipes/SCHEMA.md and cite the measured
evidence and applicability conditions. Preserve useful failures too. The owner
curates drafts into recipes/ and its index; a recipe never promotes runtime code.
Do not delete round evidence before archival.

## Cross-round inheritance

Query the trusted submit service `best` action before selecting a parent. Preserve
the previous best on rejection; only independent acceptance advances it. At the
end of each turn use the controller round_progress command from the flow prompt
to record candidate, evidence, parent best and next action. Repeated status audits
are not experiments. Use a stable blocker identity for unchanged access failures.
Keep recipe drafts evidence-bound and distinguish local observations from accepted
model gains. See docs/EVIDENCE-DRIVEN-EVOLUTION.md in the controller repository.
