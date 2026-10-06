---
id: minicpm-prefill-last-position-head
op: gemm.projection
technique: scheduling
bottleneck: compute-bound
hardware: applegpu_g16g (Apple M4), 16 GiB unified memory
regime: prefill, BF16 B1, real prompt lengths76..2032, untied full130560 vocabulary
verdict: CONDITIONAL
effect: Independent complete worker40 request1976.221446->1615.893266ms (18.233188%); manager40 request1967.256589->1584.141178ms (19.474603%); both fixed stability/case rules PASS, source admitted as WIN. Separate incremental pairs, no cumulative or physical-cause claim.
evidence: runs/minicpm-prefill-last-position-head; campaigns/minicpm5-m4-agent-18h/measurement-review/HEAD-ADMISSION-REVIEW.md, HEAD-WORKER-AUDIT.json and HEAD-MANAGER-AUDIT.json; gate432/433 EN262/ZH170, corrupt0/433,16 complete answer meanings PASS; final public1dc682fc qualified with430/433 and16 identical originals.
source: runs/minicpm-prefill-last-position-head
date: 2026-10-05
preconditions: actual session consumes only final logits row, full decoder/KV still required, unchanged head dtype and full vocabulary, complete fresh-session consumer synchronization, full quality and paired E2E verification
model-scope: dense-transformer, gqa
failure-modes: lazy backend may already prune unused head rows; slicing earlier decoder positions corrupts KV history; changing GEMM row count can change BF16 rounding; isolated barrier head timing overstates removable consumer cost; free-running length changes cannot prove speedup
---

Keep the full prompt decoder and cache publication, then restrict the output
projection to the row its generation consumer uses. Reuse the upstream decoder,
final normalization and Linear directly; no weight copy or operator wrapper is
needed. The final norm remains in its original position and cast ordering.

Prove that unused rows cost time in the composed native consumer first. A
barrier-separated full-sequence head is only a nomination: barriers force
materialization, and lazy slicing can already remove unused work. On the pinned
M4 stack, the synchronized Session.prefill_top1 filter retained all42 key/value
pairs bit-for-bit while lowering all16 three-repeat medians. Large old-path
timing spikes remain in the raw data; the filter does not establish stable E2E
gain, causal shader attribution or physical bandwidth.

Select the narrowed head only for a fresh B1 native cache with matching token
dtype and no external embeddings. Keep complete-step decode, native growth
fallback and public rollback. Compare every first token and complete cache
array, then require the unchanged numerical/per-language gate, all frozen real
answer reviews, corrupt control and both complete counterbalanced timing sets.
ROOT curated the source-bound result after qualified source promotion and base
recovery on2026-10-06. Both independently complete40-arm sets passed the fixed
ratio<1, one-sided95% upper bound<1 and every-case median ratio<=1.03 rules.
All source-associated timing spikes remain in the raw data. Allocation pressure,
host interference and physical shader attribution are unresolved; the exploratory
filter's head-cost fraction does not explain the larger request gain. The
conditional verdict describes transfer preconditions, not pending admission on
this pinned target. Re-establish the full consumer and independent quality and
timing protocol on any new backend or workload.
