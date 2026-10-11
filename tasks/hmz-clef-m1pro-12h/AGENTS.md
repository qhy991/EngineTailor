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
