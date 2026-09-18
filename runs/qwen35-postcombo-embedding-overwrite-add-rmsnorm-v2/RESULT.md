---
slug: qwen35-postcombo-embedding-overwrite-add-rmsnorm-v2
verdict: STOP
gate: n/a
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_level: L2
cell: qwen35-122b-a10b-postcombo-b16-b32-32k-decode
gate_module: omoe.gate_qwen35_moe
precision: fp8
fp8_baseline_attr: checkpoint_native_block_fp8
recipe_outcomes: "residual-add-norm-fusion=DID_NOT_HOLD;walloss-b200-pointwise-portfolio=DID_NOT_HOLD;cross-backend-norm-rope-cast-parity=NOT_APPLICABLE;zeros-like-preserve-format-keeps-stride-permutation=NOT_APPLICABLE;closure-inventory-reachability-probe=HELD;native-fragment-reachability-gates-fuse=HELD;attn-backend-gputime-under-graph=NOT_APPLICABLE;fixed-contract-vla-megagraph-ladder=HELD;single-launch-bytes-set-the-bandwidth-roofline=NOT_APPLICABLE;ceiling-estimates-expire-when-the-tip-moves=HELD;captured-body-hoist-armed-slot-value-keyed=HELD"
direction_id: postcombo-pending-delta-add-rmsnorm
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: "FlashInfer 0.6.14 rejects the exact checkpoint-backed production [B,1,3072] embedding/residual at B16 and B32 because its CuTe FFI consumer requires rank 2."
direction_evidence: "RESULT.md,runs/qwen35-postcombo-embedding-overwrite-add-rmsnorm-v2/evidence/production-embedding-gate.json,runs/qwen35-postcombo-embedding-overwrite-add-rmsnorm-v2/evidence/embedding-gate-failure.md"
direction_reopen_trigger: "An owner-approved contract or installed primitive that accepts the same exact [B,1,3072] tensor object directly, without a view, reshape, squeeze, clone, or copy."
summary: "The exact production embedding bytes and residual alias were green, but the mandatory direct fused consumer rejected rank 3 before capture; exact A remains unchanged."
---

# Result: production embedding gate STOP

The task stopped at its pre-registered first gate.  The exact checkpoint-backed
production embedding operation was correct at B16 and B32, but the installed
Gemma fused-add/RMSNorm consumer rejected its required `[B,1,3072]` residual
operand before a CUDA graph could be formed.  No runtime source was edited and
the 122B model was not loaded.

## Five-step decision protocol

### 1. Memory

I read the repository philosophy and worker contract, all eleven declared
recipes, the campaign OBJECTIVE/PLAN, and the manager's embedding-reopen
evidence.  I rechecked the eight inherited evidence hashes, dispatch source and
tree, task/compiled contract, intake, source-A files, checkpoint config/index,
package inventory, and absence of archived candidate source.

The relevant memory set one strict ordering rule: production overwrite and
direct consumer ownership must be proved before a 96-site projection or source
integration.  Importability and a prior 2-D microkernel win are not execution
reachability for the production rank.

### 2. Evidence

Inherited A remains aggregate `1118.093460934 tok/s`, B16 `829.910300`, and
B32 `1352.989070`; the latest clean reproduction is
`1117.429094 / 830.197441 / 1351.163816` with its full FP8 gate PASS.  These are
baseline authorities only, not a fresh candidate metric.

The inherited profile exposes ordinary norms at `1.019916 ms/step` and float
pointwise multiply/add at `0.670944 ms/step`, but TASK.md correctly treats that
as a broad non-additive envelope.  The exact production result is rank 3,
whereas the installed FlashInfer CuTe FFI signature declares two rank-2 mutable
operands.

### 3. Hypothesis

If `F.embedding(static_input_ids, exact_checkpoint_weight)` returned a stable
contiguous BF16 allocation and FlashInfer accepted that same exact object as
its residual operand, then an A,A,B,B,C,C replay could prove that embedding
overwrites every byte before the first in-place mutation.  The cheapest
falsifier was direct acceptance of the exact object and exact production shape.

The decision rule was binary: rejection of either B16 or B32 before capture is
a terminal Step-2 red.  A storage-sharing 2-D view or rank-changing metadata
adapter is outside the pre-registered object/shape invariant and was forbidden.

### 4. Try

Command:

```bash
CUDA_VISIBLE_DEVICES=2 \
ANE_MODEL_DIR=$HOME/.cache/huggingface/hub/models--Qwen--Qwen3.5-122B-A10B-FP8/snapshots/a099dee70ccfcd8d5dda56aaa0b60cb8ecadabc9 \
$HOME/.venvs/sglang-qwen35-122b/bin/python \
  runs/qwen35-postcombo-embedding-overwrite-add-rmsnorm-v2/evidence/probe_production_embedding.py
```

The probe exited `2`, its intentional gate-red status.  It queried only
physical GPU2, selectively loaded only `model.language_model.embed_tokens.weight`
through `omoe.loader_qwen35_moe.iter_tensors`, and did not instantiate the
model.

Checkpoint identity:

| Fact | Observed | Required | Result |
| --- | --- | --- | --- |
| shard | `model.safetensors-00037-of-00039.safetensors` | same | PASS |
| resolved blob / full shard SHA-256 | `861c78ce0ccd71ac7951bd450328b3433deba263eb7742184854646ba41ab6c1` | same | PASS |
| shard size | `4,725,099,344` bytes | same | PASS |
| tensor dtype / shape | BF16 `[248320,3072]` | same | PASS |
| relative offsets | `[1525678080,3051356160]` | same | PASS |
| tensor raw bytes | `1,525,678,080` | same | PASS |
| raw tensor SHA-256 | `366a63681a4e7b3b9bc5bc3230848dbcba291d06e5ad0a3982bd00b5f03907a2` | same | PASS |

Exact production operand results:

| Clause | B16 | B32 |
| --- | --- | --- |
| input | int64 `[B,1]` | int64 `[B,1]` |
| embedding output | contiguous BF16 `[B,1,3072]`, stride `[3072,3072,1]` | same |
| exact bytes vs checkpoint rows | PASS, SHA-256 `6e3f0045a9d8ad594f0e4e32c0bc888d4001890422e6f508d5b73f2b4761f3d6` | PASS, SHA-256 `58188f40e6645d338d5dbeb3dfbaad98492d0e745a0f3cb1b92aca6e1bf46032` |
| `h is residual` and all pointer/storage/layout fields equal | PASS | PASS |
| distinct contiguous exact-shape BF16 delta | PASS | PASS |
| direct installed consumer | **FAIL: `ValueError`, expected ndim=2** | **FAIL: `ValueError`, expected ndim=2** |
| buffers unchanged after rejection | PASS | PASS |

The exact attempted call was:

```python
flashinfer.norm.gemma_fused_add_rmsnorm(
    delta, residual, norm_weight, 1e-6, enable_pdl=False
)
```

`rank_adapter` is recorded as `none`; the `forbidden_adapters_tried` list is
empty.  No consumer kernel launched.

### 5. Judge

The embedding allocation itself satisfies the static identity, bytes, alias,
storage, shape, stride, dtype, contiguity, and distinct-delta clauses.  The
complete production overwrite gate nevertheless fails because the required
installed consumer cannot accept that exact object at the exact production
rank.  Consequently no legal graph exists from which to prove same/changed
replay hashes, stale-byte elimination, or embedding-to-consumer kernel order.

TASK.md says any missing or red B16/B32 clause is a terminal STOP before runtime
source edits or a full-model load.  The direction is therefore
`TESTED_STOP / MEASURED_STOP`; exact A remains the only implementation
and rollback.

## Later stages intentionally not admitted

| Authority | Status | Reason |
| --- | --- | --- |
| fresh 96-site partition/probe/projection | not run | Step 2 red |
| runtime candidate / 12,288 warm-capture counts | not implemented | Step 2 red |
| one-load paired B16/B32 A/B | n/a | no candidate |
| configured benchmark | n/a | no default candidate |
| candidate-on full FP8 gate | n/a | no candidate |
| default-on re-benchmark and unchanged gate | n/a | exact A unchanged |

This is not a sub-bar ENABLE and does not nominate another direction.

## Recipe outcomes

- `residual-add-norm-fusion=DID_NOT_HOLD`: the conditional recipe requires a
  usable fused primitive at the reached seam; the installed primitive rejects
  the production rank directly.
- `walloss-b200-pointwise-portfolio=DID_NOT_HOLD`: its exact graph-static
  private-buffer precondition does not transfer when the consumer requires a
  rank adapter forbidden by this target contract.
- `cross-backend-norm-rope-cast-parity=NOT_APPLICABLE`: no fused numerical
  output was produced, so ULP/cast-order parity could not be evaluated.
- `zeros-like-preserve-format-keeps-stride-permutation=NOT_APPLICABLE`: no
  `*_like` persistent allocation or layout-changing copy elision was proposed.
- `closure-inventory-reachability-probe=HELD`: package presence was not treated
  as sufficient; exact callable reachability was checked and failed.
- `native-fragment-reachability-gates-fuse=HELD`: the exact call, rather than a
  selector/import, established that this consumer is unreachable at the metric
  seam under the fixed shape contract.
- `attn-backend-gputime-under-graph=NOT_APPLICABLE`: the mandatory graph could
  not be formed, so no captured GPU-time claim exists.
- `fixed-contract-vla-megagraph-ladder=HELD`: the first graph-ownership rung was
  red and stopped all coarser integration and timing work.
- `single-launch-bytes-set-the-bandwidth-roofline=NOT_APPLICABLE`: no legal
  captured consumer or traffic measurement existed.
- `ceiling-estimates-expire-when-the-tip-moves=HELD`: fresh exact-tip evidence
  replaced the inherited broad ceiling and invalidated admission before source
  integration.
- `captured-body-hoist-armed-slot-value-keyed=HELD`: fixed-address capture
  ownership requires the real producer and exact consumer operand; a
  storage-sharing rank adapter was not accepted as equivalent ownership.

## Final verification

- focused checkpoint manifest tests: **4/4 PASS**;
- production embedding evidence validator: **PASS**;
- `python -m omoe.smoke`: **SMOKE PASS**;
- warnings-as-errors oracle guard: **PASS**;
- compiled task contract: **PASS (v2)**;
- `git diff --check`: **PASS**;
- runtime/source diff versus dispatch base: **none**;
- full model loaded: **false**;
- package/site-package mutation: **none**;
- external artifact over 50 MiB: **none**.

## Evidence manifest

| Artifact | SHA-256 | Purpose |
| --- | --- | --- |
| `evidence/vendor-env.md` | `10dbe96c7d092a75819f135f2bf53b1719a0bcd98645bfc425810cb500a56a5b` | pinned package inventory |
| `evidence/design-note.md` | `02cffc10fd1abba59b4379d29b4d70a9ee8701c13dd8fb46cb74ce115a792c57` | distilled gate and failure semantics |
| `evidence/preflight.md` | `b999504456a041246cdcbada16ca7409cac6b1cbd257a22ce1c64193c4013ea3` | source/contract/hash preflight |
| `evidence/probe_production_embedding.py` | `d9d838c1b0ee320990f108f13661d36b58231944fd352e19fa5e16fc1835e658` | reproducible exact-checkpoint probe |
| `evidence/production-embedding-gate.json` | `aaa05277544c8edaefbfcc3ee16a7c7729cee32e8129c1b94d850f4c0beb0432` | complete B16/B32 raw gate result |
| `evidence/embedding-gate-failure.md` | `18251a69ea6a244821e223ad49cbd8f30e20764c5b78f1a4e860bc6ceb4909ef` | terminal falsifier summary |

Worker-owned runtime source is unchanged.  RESULT.md and `runs/**` remain
uncommitted for supervisor archive.

TASK-DONE qwen35-postcombo-embedding-overwrite-add-rmsnorm-v2
