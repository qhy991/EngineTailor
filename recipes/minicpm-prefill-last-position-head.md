---
id: minicpm-prefill-last-position-head
op: gemm.projection
technique: scheduling
bottleneck: compute-bound
hardware: applegpu_g16g (Apple M4), 16 GiB unified memory
regime: prefill, BF16 B1, real prompt lengths76..2032, untied full130560 vocabulary
verdict: CONDITIONAL
effect: Exploratory synchronized native fresh prefill P342 552.928->501.743ms, P2029 3379.909->2870.441ms; all16 median pairs favor final-row projection, with large retained timing spikes and no E2E admission from this filter.
evidence: runs/minicpm-prefill-last-position-head/native-filter.json (48 full comparisons, first top1 and all84 state arrays bit-identical); exact committed gate and full40-arm disposition live in RESULT.md, not this exploratory evidence.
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
The schema verdict remains CONDITIONAL until the manager curates the exact
source-bound end-to-end result; the immutable candidate recipe makes no claim
about acceptance that depends on later collection.
