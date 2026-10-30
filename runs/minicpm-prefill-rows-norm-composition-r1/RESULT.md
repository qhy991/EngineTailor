---
slug: minicpm-prefill-rows-norm-composition-r1
verdict: FAIL
gate: FAIL
default_on: false
win_bar_met: false
strategic_merge: false
regressions: prefill logits exceed the gate v2 aggregate RMSE budget on 3/16 cases (no confident top-1 flips); semantic review also finds one dropped follow-up bullet
metric_name: equal_category_geomean_request_latency_ms
metric_before:
metric_after:
metric_direction: lower
sla_target:
metric_level: L2
cell: minicpm5-m4-agent-v1
gate_module: enginetailor.models.minicpm.gate_v2_final
precision: bf16
fp8_baseline_attr:
recipe_outcomes: minicpm-prefill-last-position-head=HELD;mlx-row-pruning-shape-fidelity=HELD;rmsnorm-fused-kernel-substitution=DID_NOT_HOLD;cross-backend-norm-rope-cast-parity=HELD
direction_id: minicpm-prefill-rows-norm-composition
direction_outcome: TESTED_FAIL
direction_reason_code: CORRECTNESS_FAIL
direction_reason: On MiniCPM5-2B/M4 BF16 fresh prefill the stock multirow mx.fast.rms_norm+mx.fast.rope half alone pushes gate v2 per-case aggregate relative RMSE to 1.023x, 1.030x and 1.049x of budget on tool-en-route, retrieve-en-summary and history-en-correction (no confident flips), while last-layer row pruning alone passes at max 0.953x of budget with bit-exact K/V; the composed candidate therefore fails gate v2 numerics.
direction_evidence: RESULT.md,runs/minicpm-prefill-rows-norm-composition-r1/evidence-summary.json,runs/minicpm-prefill-rows-norm-composition-r1/screen-gate-v2.log
direction_reopen_trigger: Reopen only if the manager re-freezes gate v2 anchors against a newly accepted implementation, or separately dispatches a single-primitive variant (stock RMSNorm only or stock RoPE only) with its own numerics screen; do not redraw or re-run this composition.
summary: Composed last-layer row pruning plus stock multirow norm/RoPE was committed and measured; the pruning half is K/V-exact and numerics-admissible, but the stock-primitive half alone fails the gate v2 numerics budget on 3/16 cases, so the candidate is FAIL and no timing or registered gain gate was run.
---

# RESULT — composed fresh-prefill: final-row last layer + stock multirow norm/RoPE

Task slug: `minicpm-prefill-rows-norm-composition-r1`
Candidate commit: `e8ffbc565955e8f7694819a9fec52a24fb6f7992`
Immutable dispatch base (`.task-base`): `206ec958faf76750c183b90ba3dfad38ae36ba69`
Precision/stack: BF16, mlx 0.31.2 / mlx-lm 0.31.3, one Apple M4, macOS 27.0,
`openbmb/MiniCPM5-2B` revision `f97400052a43d642bbc6e9975e2397e3ae6a6b52`.

## Verdict

**FAIL — CORRECTNESS_FAIL.** The cheap gate v2 numerics screen (TASK §1c step 3b,
the numerics authority inside `gate_v2_final`) is red: 3 of 16 cases exceed the
frozen aggregate relative-RMSE budget. Per TASK §1c, steps 4–6 (registered paired
gain gate and negative control) were **not** run, and no timing was collected.
The separately required complete-answer review was still collected and reviewed
(see below) because `ENGINETAILOR_SEMANTIC_REVIEW_REQUIRED=1`; it also fails, on
one dropped follow-up bullet. This is the honest stop for this direction, not an
implementation block.

## What was implemented and committed

The preserved draft patch
(`<trusted>/runs/minicpm-prefill-rows-norm-composition/evidence/evidence/candidate-composition.patch`)
was applied with `git apply`, reviewed line by line against TASK §1b/§1b-2, and
fixed before commit:

- Reviewed against the installed `mlx_lm` sources: `KVCache` has no `bits`
  attribute (so the `cache=` argument reaches plain `mx.fast` SDPA), the model
  config has `rope_traditional=None` (so `bool(instance.traditional) is False`,
  matching the required `traditional=False`), and `nn.RMSNorm`/`nn.RoPE` call
  `mx.fast.rms_norm(x, weight, eps)` / `mx.fast.rope(..., traditional, base,
  scale, offset)` exactly as the candidate does. No behavioral defect was found
  in the draft.
- Fixed a stale `step_call` docstring that still claimed the complete native
  decoder was kept, and wrapped the new long lines to the file's style.
- Only `enginetailor/models/minicpm/candidate.py` changed (contract
  `source_change_paths`). `engine.py`, gates, oracle, harness, fixtures,
  recipes and the frozen corpus were not touched.

Mechanism (a): fresh untapped B1 prefill runs layers 0..40 completely; in layer
41 the input norm and K/V projection + RoPE + `update_and_fetch` still cover all
N rows, while Q/RoPE, one-query SDPA over all N keys, o_proj, residual,
post-attention norm, MLP and residual run for the final row only. Mechanism (b):
multirow (`x.shape[-2] > 1`) fresh-prefill norm/RoPE calls select
`mx.fast.rms_norm` / `mx.fast.rope`; one-row, decode, block, full-step and
tapped-verification paths keep the reference-order seams.

## Commit-path proof (required before screens)

- `git commit` on `task/minicpm-prefill-rows-norm-composition-r1`: **succeeded**
  (`e8ffbc56`). A harmless `packed-refs.lock` warning is printed by git while
  refreshing packed refs but does not block the commit.
- `git worktree add --detach "$TMPDIR/kvbase-r1" 206ec958`: **succeeded**, and
  `git worktree remove --force`: **succeeded**. The same worktree capability was
  used by `semantic_compare.py`'s detached checkout.
- No fence denial occurred, so the earlier dispatch's PARKED reason no longer
  applies.

## Evidence

The task supplies the bottleneck evidence; no new profile was run because the
numerics screen stopped admission. Stock profile
(`runs/minicpm-flow21-v3-calibration-r2/evidence/stock-profile.json`): request
prefill is 2944.2 ms of 5572 ms decoder+prefill at P2029 and 1071.5 ms at P342;
per-layer prefill cost is MLP 8.68/43.16 ms and attention 3.40/17.10 ms at
P342/P2029 (TASK headroom citation). MLP GEMMs dominate prefill; the removed
layer-41 per-row GEMM work is ~2.3% of prefill FLOPs, which is why the effect
was expected to be small and power-limited at n=10.

### Reachability (all 16 frozen prompts, identical counts)

| counter | hits per fresh prefill |
|---|---|
| `prefill_head_hits` | 1 |
| `prefill_last_layer_hits` (new pruning branch) | 1 |
| `prefill_norm_hits` (stock multirow RMSNorm) | 83 |
| `prefill_rope_hits` (stock multirow RoPE) | 83 |

83 = 2 norm calls x 41 full layers + layer-41 input norm; 83 = 2 RoPE calls x
41 full layers + layer-41 K RoPE. Every prompt produced the same tuple
`(1, 1, 83, 83)`.

### KV diagnostic (TASK §1b-2 replaces the old equality screen)

`runs/minicpm-prefill-rows-norm-composition-r1/kvdiag/` compares the dispatch
base worktree (206ec958, candidate semantics) against the candidate for all 16
prompts, on the valid offset range of all 84 K/V arrays per prompt.

- **Pruning half alone (reference seams, pruning on): 0 differing arrays of
  1344 at all layers, max abs diff 0.0 — bit-exact** (`compare-scratch.json`,
  `scratch/` dump with hit tuple `(1,1,0,0)`). This is the required exactness
  check for the final-layer-rows half and it holds.
- Full composition (norm/RoPE substitution active): every layer moves, max abs
  diff 11.28 (L29) across 1328/1344 arrays. This is the expected diagnostic
  result of mechanism (b), not itself an admission rule; gate v2 decides.

### Gate v2 numerics screens (`gate_v2 run`, FP32 oracle)

Composition (committed HEAD e8ffbc56, `screen-gate-v2.log`): **GATE FAIL**.
Public passes its frozen anchors; both realistic degradations and the +1-token
corrupt control are rejected, so this is a candidate verdict, not a harness
error. No confident top-1 flips on any case. Failing cases:

| case | rms | budget | ratio | worst | worst budget | flips |
|---|---|---|---|---|---|---|
| tool-en-route | 0.0265590 | 0.0257789 | 1.0303 | 0.05406 | 0.08554 | none |
| retrieve-zh-table | 0.0355672 | 0.0347816 | 1.0226 | 0.06250 | 0.10549 | none |
| history-en-correction | 0.0189164 | 0.0181732 | 1.0409 | 0.02336 | 0.04258 | none |

v1 continuity only (not a gate): EN 261/262 = 0.99618, ZH 168/171 = 0.98246.

Per-mechanism diagnostics (TASK §1b-2 allows these when budget permits):

- **pruning-only** (`screen-gate-v2-pruning-only.log`): **GATE PASS**, max rms
  ratio 0.9534, zero confident flips. Row pruning alone stays inside the v2
  numerics budget.
- **seams-only** (`screen-gate-v2-seams-only.log`): **GATE FAIL**, identical
  three cases and nearly identical numbers (ratios 1.0305, 1.0226, 1.0485,
  zero confident flips). The stock multirow norm/RoPE substitution alone causes
  the failure; the pruning half contributes only the small residual difference
  between the composed and seams-only rows.

Attribution is therefore mechanical: (a) is numerics-admissible on this target;
(b) is not.

## Semantic review (complete-answer, committed HEAD)

Collected with the trusted `orchestrate/semantic_compare.py --runtime
minicpm-mlx` against the frozen original corpus
(`campaigns/minicpm5-m4-flowtest-20261021/original-output`); evidence in
`runs/minicpm-prefill-rows-norm-composition-r1/semantic/` (`pairs.md`,
`pairs.json`, `receipt.json`, `review.json`). 12/16 answers are identical.
The four changed answers were read in full and judged:

- `code-zh-fix` — **equivalent**. Same `sorted(items)` fix; "This returns" ->
  "This function returns". No semantic change.
- `retrieve-zh-exception` — **equivalent**. Names Mira, checksum validation and
  the rebuild prohibition; only the blocked-work sentence is paraphrased
  ("无法进行任何重建操作" vs "无法进行文档分区的重建"), consistent with the source.
- `retrieve-zh-table` — **equivalent** (improvement). Original `["B", "C"]`
  omits the owners the request asked for; candidate
  `["B=检查缓存，负责人陈", "C=修复路径，负责人周"]` keeps only unfinished tasks and
  adds the correct owners.
- `retrieve-en-summary` — **regression**. Candidate bullet 3 is
  "Restored backup at 10:12, search resumed at 10:15." The original ended with
  "search resumed, and validation is next"; the candidate drops the required
  follow-up (validate the index count before switching configurations). No new
  contradiction, but required content is lost.

`--check-review` result (`semantic-check.log`):
`SEMANTIC EVIDENCE REJECTED: retrieve-en-summary: unresolved or regressed
semantic review (regression)` (exit 1). This independently blocks acceptance and
is consistent with the numeric verdict.

## Not run, and why

Per TASK §1c, a 3b numerics failure stops the task before steps 4–6:

- registered gain gate `gate_v2_final --mode=gain`: **not run** (no redraw, no
  additional draw, and the numerics authority already fails);
- negative control through `acceptance_runner.py --negative-control`: **not run**
  (the gate v2 corrupt/degradation controls ran inside every screen);
- paired v3 collection, request latency/TTFT/decode ms, peak memory: **not
  measured**, so no before->after latency claim is made and no metric values are
  reported above. No semantic or timing number here should be read as an
  independent supervisor measurement.

## CPU checks

- `python -m enginetailor.smoke`: PASS (before and after the final edit).
- `python -m enginetailor.models.minicpm.smoke`: PASS (scorer CPU rehearsal,
  not target qualification).
- MiniCPM CPU tests: 65 passed, 1 failed —
  `tests/test_minicpm_gate_v2_final.py::test_lock_proof_accepts_caller_lock_run_and_rejects_free_or_foreign_lock`.
  The failure is environmental and independent of `candidate.py`: the fence
  denies `/bin/ps` inside the probe (`PermissionError: [Errno 1] Operation not
  permitted: '/bin/ps'`), so the foreign-lock probe exits before printing. The
  test passes on the two earlier probes; no candidate code is on that path.

## Recipe outcomes

- `minicpm-prefill-last-position-head` — **HELD**. The consumer precondition
  (only the final logits row is consumed, full decoder and all 84 K/V
  publications preserved) held, and the pruning-only screen is
  numerics-admissible with bit-exact K/V.
- `mlx-row-pruning-shape-fidelity` — **HELD**. The recipe's warning was right:
  algebraic row independence does not prove bit equality. Verified directly:
  pruning alone leaves every K/V array bit-exact on all 16 prompts, but the
  final row still moves from M=N to M=1 kernels, which is why only the gate can
  admit it. The pruning half did pass gate v2 at max 0.953x of budget.
- `rmsnorm-fused-kernel-substitution` — **DID_NOT_HOLD** on this target. The
  recipe is a launch-bound CUDA decode result; here the substitution was applied
  to multirow BF16 prefill and, as the seams-only screen shows, it alone moves
  3/16 cases past the frozen v2 RMSE budget. Its own e2e authority (the gate)
  rejects it here.
- `cross-backend-norm-rope-cast-parity` — **HELD** as guidance. The recipe's
  MiniCPM transfer note says MiniCPM must retain its original
  cast-before-BF16-weight-multiply norm boundary and the explicit RoPE order;
  this trial confirms that replacing them with stock arithmetic fails the
  target's numerics budget.

## VERDICT docstrings and rollback

The committed module docstring carries the new composed VERDICT paragraph, and
`fresh_prefill`, `norm_call`, `rope_call` and `step_call` each carry their own
VERDICT text stating that only the registered gate and complete review could
admit them. Rollback: `public` is the original engine selection; the immutable
dispatch base `206ec958faf76750c183b90ba3dfad38ae36ba69` is the rollback for
the composed candidate. The candidate commit stays on the task branch for
archival; it must not be merged.

## Honest closing note

This is a measured correctness failure, not an inconclusive measurement: the
gate's own public anchors and both realistic negative controls behaved correctly,
the failure reproduces exactly in the mechanism-isolated seams-only screen, and
no confident top-1 flip occurred. What would reopen it: a legitimately re-frozen
v2 anchor set against a newly accepted implementation, or a separately
dispatched single-primitive variant with its own numerics screen. The pruning
half alone is the salvageable mechanism; the stock norm/RoPE half is falsified
on this target.

TASK-DONE minicpm-prefill-rows-norm-composition-r1
