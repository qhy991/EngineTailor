---
slug: qwen35-postcombo-zero-copy-embedding-add-rmsnorm-v3
verdict: STOP
gate: n/a
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: aggregate_decode_tokens_per_s
metric_before: 1118.093460934
metric_after: n/a
metric_direction: higher
sla_target: 1.03
metric_level: L2
cell: qwen35-122b-a10b-postcombo-b16-b32-32k-decode
gate_module: omoe.gate_qwen35_moe
precision: fp8
fp8_baseline_attr: checkpoint_native_block_fp8
recipe_outcomes: "residual-add-norm-fusion=HELD;walloss-b200-pointwise-portfolio=HELD;cross-backend-norm-rope-cast-parity=HELD;zeros-like-preserve-format-keeps-stride-permutation=NOT_APPLICABLE;closure-inventory-reachability-probe=HELD;native-fragment-reachability-gates-fuse=HELD;attn-backend-gputime-under-graph=HELD;fixed-contract-vla-megagraph-ladder=HELD;single-launch-bytes-set-the-bandwidth-roofline=HELD;ceiling-estimates-expire-when-the-tip-moves=HELD;captured-body-hoist-armed-slot-value-keyed=HELD"
direction_id: postcombo-pending-delta-add-rmsnorm-zero-copy-view
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: "The first real-model B16 candidate warm failed before any fused call because its zero-copy alias guard treated inference-mode _base metadata as storage authority; the pre-registered no-retry rule leaves exact A as the only runtime path."
direction_evidence: "RESULT.md,runs/qwen35-postcombo-zero-copy-embedding-add-rmsnorm-v3/evidence/production-embedding-gate.json,runs/qwen35-postcombo-zero-copy-embedding-add-rmsnorm-v3/evidence/fresh-96-site-probe.json,runs/qwen35-postcombo-zero-copy-embedding-add-rmsnorm-v3/evidence/paired-ab.json,runs/qwen35-postcombo-zero-copy-embedding-add-rmsnorm-v3/evidence/rejected-source-manifest.json,runs/qwen35-postcombo-zero-copy-embedding-add-rmsnorm-v3/evidence/rejected-source.diff,runs/qwen35-postcombo-zero-copy-embedding-add-rmsnorm-v3/evidence/inference-mode-view-alias-adjudication.md"
direction_reopen_trigger: "A fresh owner-dispatched task that explicitly permits a storage-identity alias proof under torch.inference_mode and authorizes a new implementation attempt after this terminal no-retry stop."
summary: "The production zero-copy gate and fresh 96-site projection passed, but the first real-model candidate warm hit an inference-mode alias-guard failure; rejected source was archived and exact A remains unchanged."
accepted_a_aggregate_decode_tokens_per_s: 1118.093460934
model_loaded: true
model_load_count: 1
candidate_metrics_available: false
paired_e2e: n/a
TESTED_STOP: true
MEASURED_STOP: true
---

# RESULT — zero-copy embedding plus pending-delta add/RMSNorm

## Verdict

**STOP / TESTED_STOP / MEASURED_STOP.** The exact-checkpoint production
embedding overwrite/view proof passed at B16 and B32, and the fresh captured
96-site FlashInfer screen projected well above the 3% bar. The first real-model
candidate warm then failed before its first fused call because a candidate
assertion required PyTorch `_base` view-tracking metadata that inference mode
does not retain. TASK.md makes that first later implementation/capture failure
terminal without retry.

The exact rejected implementation is preserved in
`runs/qwen35-postcombo-zero-copy-embedding-add-rmsnorm-v3/evidence/rejected-source.diff`
(SHA-256 `3b5f5241903f2bfe7680815eab5e50961d19da0d3f01a0258f4e0a4ef2be5fc9`).
It was removed from the live tree. Worker commit `9ca0140b1` is source-neutral;
the three live Qwen source files are byte-identical to immutable dispatch A.
There is no retained selector, helper, alternate loop, test, or default-path
change.

## Distilled contract

- Outcome: prove exact production embedding overwrite through a storage-sharing
  rank-2 view, then consume exactly 96 pending-delta/add/RMSNorm seams only if
  the complete candidate clears the paired 3% bar and unchanged FP8 gate.
- Authorities: `.task-contract.json` owns workload, metric, repeats, budget and
  gate; commit `77c88f4e7` owns A; `.gpu-lease` owns physical GPU2; production
  replay owns overwrite truth; fresh exact-shape capture owns admission; paired
  A/B and the unchanged gate would own acceptance.
- Invariants: one rank-3 residual storage authority, metadata-only rank-2 views,
  a distinct producer-owned delta, embedding overwrite before fused mutation,
  byte-exact BF16 residual update, unchanged state/routing/logits/judges, and
  selector-off exact A.
- Failure semantics: the first missing production clause or later terminal
  implementation/capture failure is STOP without retry. No op-level or
  projected speedup is a product win.

## Five-step decision protocol

### 1. Memory

I read `.task-contract.json` before TASK.md, PHILOSOPHY/worker instructions,
`recipes/INDEX.md`, relevant `EXPERIENCE.md` entries, all eleven declared
recipes, the campaign objective/plan/manager evidence, and the OMoE plus CUDA
profiling skills. The memory prescribed the sequence used here: prove actual
producer/consumer reachability and storage ownership, replace inherited
ceilings with fresh captured measurements, preserve BF16 seam semantics, and
stop at the first failed rung rather than interpreting a microkernel win as an
end-to-end result.

Dispatch and environment identity passed before CUDA:

| Authority | Observed | Result |
| --- | --- | --- |
| dispatch HEAD / `.task-base` | `77c88f4e7002eb660d2b03e59eedb345eb156a72` | PASS |
| dispatch tree | `d252d8a5c8c4dae5fd73406cdb634954d26051cd` | PASS |
| TASK / compiled contract SHA-256 | `45e7aa28…` / `3dfd39f9…` | PASS |
| optimization intake SHA-256 | `b3f5eb1ddfd713ab5087f61fd95526e08f8b1cc4a3cf7d1812ff3ad503093b43` | PASS |
| lease / inherited visibility | literal `2` / literal `2` | PASS |
| required Python | `$HOME/.venvs/sglang-qwen35-122b/bin/python` | PASS |
| package inventory | Torch 2.11.0+cu130, FlashInfer 0.6.14, Triton 3.6.0, safetensors 0.8.0 | PASS |

No package was installed, upgraded, or edited. The optional `sglang` Python
module remains absent but is not a pinned dependency of this native OMoE path.

### 2. Evidence

The inherited exact-tip profile names the broad opportunity: ordinary
mean-based norms are `1.019916 ms/step` (`4.81%`) and float pointwise
multiply/add is `0.670944 ms/step` (`3.16%`). Those overlapping families were
not summed. Their reached kernels include the native `MeanOps` reduction plus
elementwise add, multiply, rsqrt, pow, BF16 copy, and cast kernels. The fresh
96-site screen below replaces that broad ceiling with exact-shape captured
evidence: source A launches 1,056 children versus 96 fused
`FusedAddRMSNormKernel` children.

#### Production embedding overwrite and zero-copy gate

Only `model.language_model.embed_tokens.weight` was selectively loaded; the
122B model was not instantiated for this gate. Identity was exact:

| Checkpoint fact | Observed | Result |
| --- | --- | --- |
| shard | `model.safetensors-00037-of-00039.safetensors` | PASS |
| resolved shard SHA-256 / size | `861c78ce0ccd71ac7951bd450328b3433deba263eb7742184854646ba41ab6c1` / `4,725,099,344` B | PASS |
| tensor | BF16 `[248320,3072]`, `1,525,678,080` B | PASS |
| relative offsets | `[1525678080,3051356160]` | PASS |
| raw tensor SHA-256 | `366a63681a4e7b3b9bc5bc3230848dbcba291d06e5ad0a3982bd00b5f03907a2` | PASS |

For both batches, the exact source-A `F.embedding` output remained the
contiguous BF16 `[B,1,3072]` residual allocation. Its `[B,3072]` consumer view,
and the analogous delta view, retained the same data/storage pointer, offset,
nbytes, bytes and compact stride; residual and delta storages stayed distinct.
Constructing the two views created two host Tensor metadata objects, zero CUDA
device events, zero allocated/reserved delta, no allocator-history entry, no
copy, and no device adapter. The installed public FlashInfer API accepted both
views, mutated both original rank-3 storages, and wrote the expected BF16
residual bytes.

| Batch | Authority/view bytes | Replay | Producer family | Complete result |
| --- | ---: | --- | --- | --- |
| B16 | `98,304` | `A,A,B,B,C,C` | `indexSelectSmallIndex` | PASS |
| B32 | `196,608` | `A,A,B,B,C,C` | `vectorized_gather_kernel` | PASS |

Every replay had stable addresses/layouts, exact current-checkpoint pre-bytes,
zero mismatch and stale bytes, repeat-identical A/A, B/B and C/C hashes,
distinct A/B/C hashes, byte-exact residual mutation, and raw graph-local order
`embedding gather -> non-writing observation -> fused mutation`. The only
external device write was the allowed static input-ID update; there was no
external output reset/copy/restore.

The immutable raw report initially marked B32 red because its derived symbol
matcher recognized `indexSelect`/`embedding` but omitted PyTorch's reached
`vectorized_gather_kernel<16,long>`. A CPU-only adjudicator classified the six
record-function-delimited graph bodies, confirmed the exact same required
topology in each, and emitted canonical `gate: PASS`. It did not modify raw
evidence or rerun CUDA. This is an instrumentation-classifier correction, not
a waived production clause.

The owner-reported external physical-GPU2 PID `2006391` used about 1,762 MiB
around 18:10Z and then exited. It was neither killed nor reused. The successful
v3 raw proof admitted only after its physical-GPU2 compute-app inventory was
empty and memory read `0 MiB`. The later final one-load proof recorded an empty
inventory immediately before allocation and, immediately after, only its own
PID `2216444` with no foreign compute app. No retained proof overlapped the
external PID, so no proof was invalidated or favorably retried.

#### Fresh exact 96-site admission

The current source census found exactly 48 attention-delta/post-norm seams, 47
prior-MoE-delta/next-input-norm seams, and one final-MoE-delta/final-norm seam.
It excluded the layer-0 input norm, 24 Q/K norms, and 36 GDN gated norms. State,
routing, logits, attention, activation quantization, reference, negative
control and layer-logit paths remained outside the candidate.

All 96 exact checkpoint norm weights were selectively loaded from shard 39;
their combined tensor SHA-256 is
`46293acd34cab81a4bb951cf56c20f5c95c7c7f35f0370c468756d7f17d61f93`.
Both PDL arms were reachable. At all 96 sites and both batches they produced
byte-exact updated residuals, deterministic/nonaliasing mutations, unchanged
weights, and identical PDL-false/true bytes. Normalized-output ULP evidence was:

| Batch | Elements | ULP histogram | Maximum |
| --- | ---: | --- | ---: |
| B16 | `4,718,592` | `0:3,648,746; 1:1,069,845; 2:1` | 2 |
| B32 | `9,437,184` | `0:7,300,629; 1:2,136,555` | 1 |

Captured 96-site CUDA-event medians were:

| Batch | PDL | A -> fused B (ms) | Saving (ms) | Launches |
| --- | --- | ---: | ---: | ---: |
| B16 | false | `2.422416 -> 0.264848` | `2.157568` | `1056 -> 96` |
| B32 | false | `2.666320 -> 0.293808` | `2.372512` | `1056 -> 96` |
| B16 | true | `2.667120 -> 0.280304` | `2.386816` | `1056 -> 96` |
| B32 | true | `2.672224 -> 0.278640` | `2.393584` | `1056 -> 96` |

The accepted A denominator is `42.930528646 ms/step`; 3% requires a
`1.250403747 ms` combined saving. PDL false projected `4.530080 ms` saving,
`1249.985398 tok/s`, and `1.117961x` aggregate. PDL true projected
`4.780400 ms`, `1258.187108 tok/s`, and `1.125297x`; it was therefore the one
admitted constant candidate. B16/B32 projected ratios were respectively
`1.141295x` and `1.112598x`.

Logical boundary-minimum activation traffic removed was `9,437,184` B at B16
and `18,874,368` B at B32. Measured DRAM traffic is `null`; logical traffic was
not relabeled as a hardware counter. Cold-L2 single-seam medians also favored
the fused path (`0.154096 -> 0.029072 ms` at B16 and
`0.142272 -> 0.026848 ms` at B32 for PDL false).

### 3. Hypothesis

Carrying the existing producer-owned pending delta to the next ordinary norm,
then consuming storage-sharing rank-2 residual/delta views with installed
`flashinfer.norm.gemma_fused_add_rmsnorm(enable_pdl=True)`, should delete 960
captured child launches and one BF16 tensor round trip per seam. If the same
storage and call-count invariants held in the real graph, the candidate should
clear 3% aggregate without changing state, routing, logits, or the FP8 oracle.

Falsifiers were a production overwrite/view red, a projection below
`1.250404 ms`, any ownership/layout/capture/call-count failure, paired aggregate
below 1.03, either row below 0.98, unstable graph/state/producer hashes, or a
red unchanged FP8 gate.

### 4. Try

The one candidate used a new default-OFF backend and capture-only temporary
bindings in `Qwen35GraphDecoder`, restored in `finally`. `ANE_QWEN35_ADD_RMSNORM=0`
was exact A. Reference, negative-control, and layer-logit paths were designed
to retain the original loop with zero fused calls. `omoe/model_qwen35_moe.py`
and the accepted backend remained byte-identical.

Its archived preliminary VERDICT docstring states that the candidate was only
**ADMITTED, default-OFF**, with the `1.1253x` projection and exact-A rollback;
product qualification still owned the default. Six focused tests passed,
including selector/rollback, binding restoration, CPU controls, and a tiny
48-layer CUDA graph with exactly 96 eligible calls and `A,A,B,B,C,C` embedding
overwrite. Physical GPU2 compute-app inventories immediately before and after
that focused proof contained no foreign process.

The evidence harness first had a repository-import bootstrap error. It failed
before importing Torch, touching CUDA, loading weights, or sampling either arm;
the evidence-only path bootstrap was fixed before the single scientific
candidate attempt. This was not a candidate retry.

The only real-model paired attempt used the mandated Python, loaded the exact
checkpoint once (`74,763` tensors; about `115.210 GiB`), formed one post-32K B16
snapshot, and captured exact A. During the first B warm `_body`, before any
candidate fused call or timing sample, `_rank2_alias(delta, "pending delta")`
raised:

```text
RuntimeError: pending delta view did not retain a PyTorch base relation
```

The terminal report spans `2026-08-11T19:02:07Z` to `19:04:48Z`. Its physical
GPU2 inventory was empty immediately before allocation; immediately afterward
it contained only the worker PID, with `foreign_compute_apps: []`. No B graph,
B32 row, qualification record, or paired sample exists.

A CPU-only discriminator after the stop explained the failure without changing
or rerunning the candidate. Under normal execution, `view._base is original`
and `view._is_view()` were true. Under `torch.inference_mode()`, `_base` was
`None` and `_is_view()` false even though data pointer, untyped-storage pointer,
offset, nbytes, shape/stride and bytes still proved the same storage. The guard
mistook suppressed autograd/view-tracking metadata for a failed storage alias.
That transferable mechanism is retained in
`inference-mode-view-alias-adjudication.md` for orchestrator recipe curation.

### 5. Judge

The production storage contract and exact 96-site performance hypothesis were
green, but the sole integrated implementation did not pass its first real-model
warm/capture boundary. TASK.md explicitly forbids correcting that terminal
failure and rerunning. Therefore there is no candidate e2e number, no gate
claim, no default flip, and no mergeable runtime source.

Reopen only through a fresh owner dispatch that recognizes inference-mode
storage identity as the alias authority and permits a new implementation
attempt. That would reopen implementation; the same one-load paired bars and
unchanged FP8 gate would still own acceptance.

## Acceptance authorities

| Authority | Result | Consequence |
| --- | --- | --- |
| production embedding overwrite/view gate | **PASS**, B16 and B32 | admitted fresh projection |
| exact 96-site captured projection | **PASS**, `1.125297x` best arm | admitted one candidate |
| focused candidate tests | **6/6 PASS** | admitted real-model proof |
| one-load paired A/B | **FAIL during first B16 B warm** | terminal STOP; no paired metric |
| candidate-on full FP8 gate | n/a | paired evidence was not green |
| configured five-repeat benchmark | n/a | candidate never became default-on |
| final unchanged gate | n/a | exact A remained default |

The op-level/projection result is not promoted as a WIN or sub-bar ENABLE.

## Recipe outcomes

- `residual-add-norm-fusion=HELD`: the exact 96-site captured probe confirmed
  byte-exact BF16 residual mutation and substantial launch/traffic removal;
  it remained admission evidence only after integration failed.
- `walloss-b200-pointwise-portfolio=HELD`: its B200 dependency-closed
  add-plus-norm mechanism transferred to the exact B16/B32 seam and motivated
  carrying one producer-owned delta rather than adding a parallel residual.
- `cross-backend-norm-rope-cast-parity=HELD`: the source-order audit predicted
  the observed 1–2 ULP normalized-output drift despite byte-exact residuals,
  preserving the unchanged full gate as authority.
- `zeros-like-preserve-format-keeps-stride-permutation=NOT_APPLICABLE`: the
  candidate pending buffers were producer outputs, not persistent `*_like`
  allocations; a widest-shape audit nevertheless confirmed dense contiguous
  controls at B16/B32.
- `closure-inventory-reachability-probe=HELD`: exact checkpoint/API/call
  reachability and mutation were proved before full-model integration; package
  presence alone was never treated as evidence.
- `native-fragment-reachability-gates-fuse=HELD`: the exact source census and
  48+47+1 partition replaced flag/import reasoning and excluded all 61
  non-reached norms.
- `attn-backend-gputime-under-graph=HELD`: timing used captured CUDA events plus
  retained wall samples, not eager dispatch or host launch time.
- `fixed-contract-vla-megagraph-ladder=HELD`: the task advanced through
  production ownership, exact-shape projection, focused capture, then stopped
  at the first real-model rung that failed.
- `single-launch-bytes-set-the-bandwidth-roofline=HELD`: cold-L2 seam timing,
  child-launch counts and logical bytes were reported separately; absent DRAM
  counters were left `null`.
- `ceiling-estimates-expire-when-the-tip-moves=HELD`: fresh v3 captured B16/B32
  measurements replaced inherited v1/v2 motivation and the broad profile
  envelope for admission.
- `captured-body-hoist-armed-slot-value-keyed=HELD`: capture-only binding,
  literal selector state and exact-A rollback were used; the recipe did not
  waive the failed real-model ownership assertion.

## Final verification and source disposition

- `python -m omoe.smoke`: **SMOKE PASS** before work, after each source edit,
  after rejected-source removal, and at finalization.
- `python -m orchestrate.task_contract TASK.md --strict`: **PASS (v2)**.
- warnings-as-errors oracle/judge guard: **PASS**.
- `git diff --check`: **PASS**.
- live diff from `.task-base` through commit `9ca0140b1`: **empty**.
- source hashes: graph `fb81683…`, model/oracle `508ace17…`, accepted backend
  `2d4cb4c…`; all exact dispatch values.
- model/oracle/gate/benchmark/profile semantics: unchanged.
- shared venv and stock site-packages: unchanged.
- all runtime evidence and RESULT.md: present and untracked/ignored.
- largest retained artifact: below 1 MiB; no externalization was required.

## Evidence manifest

| Artifact | SHA-256 | Purpose |
| --- | --- | --- |
| `evidence/preflight.md` | `060d6b6f4b1245eaee9f06b5edd0fb7d02ef4cd2ac6afad93a2abae53f28d587` | dispatch, intake, checkpoint and environment identity |
| `evidence/production-embedding-gate-v3.json` | `f388a8c76b084264312b5730fac9a5ffec468727ad74078942592abb55096517` | immutable raw B16/B32 production proof |
| `evidence/production-embedding-gate.json` | `63181ded69f58e5c04f11e02e747a6834640c560410616a91d612ab12394010a` | CPU-only topology adjudication and canonical PASS |
| `evidence/production-replay-b16.json` | `deff1422d9a15ba485f3b187d34c7b037e95484d095ac6a17b7733b7ba65a00c` | raw B16 replay trace |
| `evidence/production-replay-b32.json` | `6d8eb4580cd4b56b0b1e4f01efab98f8fab5e400765a5c99fe5ca7de71e49095` | raw B32 replay trace |
| `evidence/view-construction-b16.json` | `20d1f8d7d45a17568d4fe598f58d0f1a7b580c4b7fa3f29b25fd386bea252b35` | zero-device-work B16 view trace |
| `evidence/view-construction-b32.json` | `22c7dcfde3519c8123a601a79fd3b62d13d89254c8b249cc1d7fd165b3f95328` | zero-device-work B32 view trace |
| `evidence/source-inventory.json` | `62510011253e1c205f7827b82f4c6c8b1c82f4ff60bfb5426bd31c9939769259` | exact 96-site partition and ownership |
| `evidence/fresh-96-site-probe.json` | `1f89d8966ba5c2185d8fcd7310b57acfba9b39945c0389655e6f34e0fc2917ab` | exact weights, correctness, raw timing and projection |
| `evidence/paired-ab.json` | `1ec212e0e9396269b24e57f1a27057804edb5d90e7c14471aa790524170eb1eb` | one-load terminal real-model failure and GPU inventories |
| `evidence/rejected-source.diff` | `3b5f5241903f2bfe7680815eab5e50961d19da0d3f01a0258f4e0a4ef2be5fc9` | exact rejected candidate source/tests |
| `evidence/rejected-source-manifest.json` | `e0ef3821fb58af8f98361422b82e82f1bcb3319ff90cc358e212ae4eb0c64bdf` | rejected diff/protected-source binding |
| `evidence/inference-mode-view-alias-adjudication.md` | `436241e347c377586a200257b8820ef376c2597765b3e2d709ede0541d1266a7` | transferable failure mechanism and reopen evidence |
| `evidence/vendor-env.md` | `3b3e445047d96ecb8e785cd1f4046553762f832b247bad840928d21d826e96c8` | pinned package inventory |

Worker-owned runtime source is unchanged. RESULT.md and `runs/**` remain
uncommitted for supervisor archive.

TASK-DONE qwen35-postcombo-zero-copy-embedding-add-rmsnorm-v3
