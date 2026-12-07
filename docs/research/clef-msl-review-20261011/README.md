# Clef MSL independent screening review

Issue: #25

Original candidate: 74fe9d468187dd360015017c08ba7425d3d5a97e.
Baseline: a6685349d5c8c2997672d7a463d5e2ace45f1ce6.
Published engine bytes match the original reviewed candidate exactly.

The original worker draw consumed16requests. All six timed cases improved;
geometric request latency7107.752 ->4735.202ms (33.38% reduction). Eight saved
input/output pairs were exactly equal. Independent semantic review found no
new regression and documented the shared pre-existing routing-quality issue.

The initial review launcher resolved the virtual-environment interpreter to a
base interpreter without hmz. Recovery preserved original files and the failed
receipt, used the lexical interpreter path, and rechecked the saved source,
request claims, outputs, performance, corruption controls and independent review.
No original request was repeated. The recovered worker seal is a new explicit
recovery artifact and does not erase the earlier failure.

Four independent verifier requests completed2026-10-11. The warmed anchor was
10098.778 ->9996.247ms (1.02% reduction), with zero active-memory growth on both
sides. This passes the predeclared positive-anchor rule. Total claims:20.
The anchor does not independently establish the33.38% aggregate reduction;
its gain is below the historical4.07% A/A noise scale. Do not claim stable33%
acceleration. Full542-case and portable deployment qualification remain NOT_RUN.
This is a screened research candidate, not a qualified main/target implementation.

The worker and verifier receipts, request ledgers, review recovery scripts and
their manifest stay in the owner's local research archive, not in Git.
