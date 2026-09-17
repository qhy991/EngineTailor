---
slug: qwen35-postcombo-public-storage-add-rmsnorm-v4
verdict: STOP
gate: n/a
default_on: false
win_bar_met: false
strategic_merge: false
regressions: n/a
metric_name: aggregate_decode_tokens_per_s
metric_direction: higher
metric_level: L2
gate_module: omoe.gate_qwen35_moe
precision: fp8
fp8_baseline_attr: checkpoint_native_block_fp8
recipe_outcomes: inference-mode-view-metadata-not-storage-authority=HELD;residual-add-norm-fusion=HELD;walloss-b200-pointwise-portfolio=HELD;cross-backend-norm-rope-cast-parity=HELD;closure-inventory-reachability-probe=DID_NOT_HOLD;native-fragment-reachability-gates-fuse=DID_NOT_HOLD;attn-backend-gputime-under-graph=DID_NOT_HOLD;fixed-contract-vla-megagraph-ladder=DID_NOT_HOLD;single-launch-bytes-set-the-bandwidth-roofline=HELD;ceiling-estimates-expire-when-the-tip-moves=HELD;captured-body-hoist-armed-slot-value-keyed=DID_NOT_HOLD
direction_id: postcombo-pending-delta-add-rmsnorm-public-storage
direction_outcome: PARKED
direction_reason_code: IMPLEMENTATION_BLOCKED
direction_reason: The public-storage preflight established the v4 alias premise, but the sole product process terminated abruptly after one full-model load and B16 prefill while the first separately captured graph had not produced a durable report; no product latency or gate conclusion exists.
direction_evidence: RESULT.md,runs/qwen35-postcombo-public-storage-add-rmsnorm-v4/evidence/identity-preflight.md,runs/qwen35-postcombo-public-storage-add-rmsnorm-v4/evidence/public-storage-inference-preflight.json,runs/qwen35-postcombo-public-storage-add-rmsnorm-v4/evidence/inherited-v3-admission.json,runs/qwen35-postcombo-public-storage-add-rmsnorm-v4/evidence/candidate-pre-product.md,runs/qwen35-postcombo-public-storage-add-rmsnorm-v4/evidence/run_paired_ab.py,runs/qwen35-postcombo-public-storage-add-rmsnorm-v4/evidence/paired-ab.json
direction_reopen_trigger: Reopen only with fresh owner authority after the missing source-A recipe contract is fixed before dispatch and process-level evidence identifies or makes durable the abrupt graph-capture exit; any new product run requires a new explicit attempt budget.
summary: STOP — the mandatory public-storage proof passed, but the only product attempt ended abruptly during B16 graph capture before any capture report, A/B sample, metric, or gate; no retry was run and the default stayed exact A.
---

# Qwen3.5 122B public-storage add/RMSNorm v4

## Outcome

The v4 public-storage premise is established, but the product direction is not
qualified. The sole product process crossed the registered one-load boundary,
completed B16 32K prefill and snapshot creation, and then terminated abruptly
before the first graph capture returned a durable report. The frozen contract
makes a capture failure after the green inference-mode preflight a terminal
STOP without repair or retry.

There are no paired performance samples and no gate result. The candidate
remained default-OFF, so the campaign integration tip retains exact A. Commit
`2c03a3cd45622f815e3849ec27cb46092f693839` preserves the rejected three-file
candidate only so the run archive can reconstruct the attempt; it is not
eligible for integration.

## Identity and bootstrap

- Dispatch source A was
  `77c88f4e7002eb660d2b03e59eedb345eb156a72`, tree
  `d252d8a5c8c4dae5fd73406cdb634954d26051cd`.
- TASK SHA-256 was
  `7c36e1d34d5871129eb74b18cc64f08bb0b8278336c8a1ab265e0cba5b469c5f`;
  compiled-contract SHA-256 was
  `754cb47e79e95c26e5ddb05ca42e99666ff6fe5949581a5fd5a947073be6ca90`.
- The archived v3 commit, all five objective hashes, source A, pinned model,
  Python environment, and installed FlashInfer 0.6.14 source identities were
  revalidated. `inherited-v3-admission.json` reports every admission requirement
  true.
- CPU smoke, the warnings-as-errors oracle guard, and the vendor probe passed.
- Strict compiled-contract identity remained red because recipe
  `inference-mode-view-metadata-not-storage-authority` exists at the canonical
  campaign/main authority but is absent from immutable source A. The TASK and
  compiled contract were not changed, and the recipe was not copied into an
  undeclared worker source path. This is a lifecycle/bootstrap closure defect,
  not a model-performance result. It should have prevented the later GPU rung
  and is preserved here explicitly.

## Mandatory inference-mode public-storage preflight

`public-storage-inference-preflight.json` is green for both B16 and B32:

- `all_requirements_met=true`, `full_model_loaded=false`, and
  `runtime_source_edited=false`;
- exactly one `torch.inference_mode()` context owned the complete proof;
- public data/storage pointers, offset, byte span, layout, dtype/device,
  pre-mutation bytes, and mutation observed through both tensor objects proved
  the metadata-only alias contract;
- `_base is None` and `_is_view() is false` were retained as diagnostics only;
- allocator, profiler, and CUDA-event evidence found no alias allocation, copy,
  adapter, or kernel;
- residual and delta remained distinct storage, the updated residual was
  byte-exact, and normalized outputs were finite with combined maximum ULP 2;
- all 96 exact checkpoint weights were exercised for each batch; and
- the captured representative `A,A,B,B,C,C` replay proved stable addresses,
  current bytes, exact overwrite order, and zero stale bytes.

This establishes the intended v4 precondition flip. It is not product latency
evidence.

## Archived projection admission

The hash-revalidated v3 projection was admitted without rerunning it. It
retained the exact 48 attention/post-norm + 47 prior-MoE/next-input-norm + one
final seam partition, both PDL arms, a projected `4.780400 ms` combined saving,
and projected `1.125297x` aggregate throughput. These figures are historical
admission evidence only; they are not counted as a v4 product sample.

## Default-OFF candidate before the product run

- Selector `ANE_QWEN35_ADD_RMSNORM` defaulted to literal `0`; installed
  `flashinfer.norm.gemma_fused_add_rmsnorm(enable_pdl=True)` was the only
  candidate kernel.
- The model/oracle file stayed byte-identical to A. The rejected candidate
  touched only `omoe/backends/qwen35_add_rmsnorm.py`,
  `omoe/graph_decode_qwen35_moe.py`, and
  `tests/test_qwen35_moe_add_rmsnorm.py`.
- Six focused tests passed in `38.411s`, including public-storage shared
  mutation, exact 96-site and 36/12/48 plumbing, zero-call controls, exception
  restoration, and captured `A,A,B,B,C,C` replay.
- Post-edit smoke, oracle guard, and `git diff --check` passed.

These are implementation filters, not acceptance evidence.

## Sole one-load product attempt

The immutable runner SHA-256 is
`aa9df8e151e46cf691c84ac274049b03175c50f25e83c25dae360c6f0a5c2b62`.
Its durable report records:

- start `2026-08-11T20:32:57Z`, holder PID `2701483`, literal GPU2 lease and
  visibility, and no foreign GPU2 process before allocation;
- `model_load_count=1` after the single checkpoint load;
- capacity admission green for B16 and B32;
- B16 32K prefill completed, state length was checked, the first token was
  derived, and snapshot SHA-256
  `f3674e7508f35806955942efce63b856a9763375053df53fb013f6d222a6bbb3`
  was persisted;
- the final durable row state is `capturing_graphs` with empty
  `capture_reports`, `capture_validations`, `capture_memory`, `qualification`,
  order, and both sample arrays.

The runner persists a per-arm report only after `decoder.capture(first)`
returns. It also catches `BaseException` and would persist `status=FAIL`, an
error, finish time, and final inventory on an ordinary Python exception. The
artifact instead remains `status=running` without those terminal fields. The
provable exit interval is therefore after the B16 snapshot persistence and
before the first A capture report persistence; it may be inside the first A
capture, but the exact cause or instruction cannot be inferred from the
available evidence.

No product rerun, favorable retry, candidate sample, projection sample, B32
row, candidate-on gate, rollback gate, or default benchmark was performed.
Physical GPU3 was never queried, enumerated, selected, or used.

## Acceptance accounting

| Required evidence | Result |
|---|---|
| Public-storage inference preflight | PASS |
| Exact warm/capture `12,288` fused calls per phase | Not produced |
| 36/12/48 production producer partition | Not produced |
| Five paired A/B samples at B16 and B32 | 0 / 0 |
| A floors and B/A ratios | Undefined |
| Candidate-on full FP8 gate | Not run |
| Default flip and rollback/default qualification | Not admitted |

The WIN bar was not evaluated and cannot be inferred from the inherited
projection. `gate: n/a` is deliberate; no acceptance gate ran.

## Recipe outcomes

- `inference-mode-view-metadata-not-storage-authority`: HELD. Public
  storage/offset/span/bytes/shared mutation proved alias truth while private
  view diagnostics were false.
- `residual-add-norm-fusion`, `walloss-b200-pointwise-portfolio`, and
  `cross-backend-norm-rope-cast-parity`: HELD at the selective and focused
  implementation rungs; exact product capture/performance remained unjudged.
- `single-launch-bytes-set-the-bandwidth-roofline`: HELD as the rule that kept
  the inherited projection separate from product evidence.
- `ceiling-estimates-expire-when-the-tip-moves`: HELD because source A,
  archive, model, and vendor identities were revalidated before admission.
- `closure-inventory-reachability-probe`,
  `native-fragment-reachability-gates-fuse`,
  `attn-backend-gputime-under-graph`,
  `fixed-contract-vla-megagraph-ladder`, and
  `captured-body-hoist-armed-slot-value-keyed`: DID_NOT_HOLD as product
  evidence because the abrupt exit preceded the first durable graph report,
  qualification, and timing sample.

## Direction conclusion

The mechanism remains plausible, but this implementation/product attempt is
incomplete and cannot establish either a win or a mechanism-level rejection.
Per the direction lifecycle it is PARKED, not abandoned. Reopening requires a
new owner-authorized attempt only after the source-A recipe/strict-contract
closure is fixed before dispatch and the graph-capture process exit is made
diagnosable or its root cause is identified. No next direction is nominated by
this run.

TASK-DONE qwen35-postcombo-public-storage-add-rmsnorm-v4
