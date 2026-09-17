---
slug: walloss05-b200-native-gqa-attention-d2
verdict: WIN
gate: PASS
default_on: true
win_bar_met: true
strategic_merge: false
regressions: none
metric_name: e2e_action_chunk_ms
metric_before: 80.83424810320139
metric_after: 66.44192500971258
metric_direction: lower
sla_target:
metric_level: L2
cell: walloss05-kernel-megakernel-continuation
gate_module: omoe.gate_walloss
precision: bf16
fp8_baseline_attr:
recipe_outcomes: qk-norm-rope-fusion-under-graph=NOT_APPLICABLE;attn-backend-gputime-under-graph=HELD;sdpa-relerr-acceptance-bar-vla=HELD;qknorm-per-head-standalone-c-abi=NOT_APPLICABLE
direction_id: native-gqa-attention
direction_outcome: TESTED_WIN
direction_reason_code: MEASURED_WIN
direction_reason: FlashAttention-2 native GQA preserves the exact Wall-OSS full/postfix causal masks, passes the faithful gate, and saves 14.392323 ms / 17.804734% e2e versus the ANE_WALLOSS_NATIVE_GQA=0 rollback in final same-process AB/BA.
direction_evidence: RESULT.md,runs/walloss05-b200-native-gqa-attention-d2/evidence/paired-native-gqa-ab.json,runs/walloss05-b200-native-gqa-attention-d2/bench-native-gqa.json,runs/walloss05-b200-native-gqa-attention-d2/evidence/profile-native-gqa-candidate.json,runs/walloss05-b200-native-gqa-attention-d2/evidence/native-gqa-microbench.json
direction_reopen_trigger:
summary: Native-GQA FA2 attention is default-on for the explicit R11 selector with ANE_WALLOSS_NATIVE_GQA=0 as exact rollback.
---

# D2 exact-shape native-GQA attention

## Outcome

**WIN.** The final source state makes the native-GQA path default-on for
`fixed_index_flat_outer_vision_graph_prepared`; `ANE_WALLOSS_NATIVE_GQA=0`
remains the rollback to the qualified expanded-SDPA R11 path.

Final same-process AB/BA, two isolated models and graphs:

| arm | median e2e_action_chunk_ms | samples |
|---|---:|---|
| native off (`ANE_WALLOSS_NATIVE_GQA=0`) | 80.834248 | `81.840415, 80.834248, 80.813259, 81.500358, 79.853751` |
| native on (`ANE_WALLOSS_NATIVE_GQA=1`) | 66.441925 | `65.575127, 67.335107, 66.464719, 66.081947, 66.441925` |

Saved `14.392323 ms / 17.804734%`, above both the 5% and 2 ms bars. Native
output versus rollback in that AB run: rel-L2 `2.672157e-03`, cosine
`0.999996424`, max abs `6.992817e-03`.

Exact contract benchmark after the final gate/control:

```text
samples_ms = 66.431019, 65.640523, 65.669768, 65.633544, 65.386404
median = 65.640523 ms
```

## Five-step decision record

### 1. Memory

Task/contract/base provenance:

```text
TASK.md              d44ee35714c0a3852b04fa7dd0219b5c4532ab1f7b953a064c3cfbe0f9c3f44e
.task-contract.json  5ce254daa09c66dfcdfaa5ae70b2d091c7111e6168f7469e94d3de04c8a5754b
.task-base           928b33f6ed803a9eeee9e2fad5c838a205f4442f
GPU lease            CUDA_VISIBLE_DEVICES=1, NVIDIA B200 sm_100
```

D1-r2 qualified R11 at `79.894490 ms`, with action attention `12.133923 ms`
and `19,790` graph children totaling `71.656678 ms`. Its D2 admission bar was
at least `4.1 ms` projected e2e savings before integration.

Consulted recipes:

| recipe | outcome | effect on this task |
|---|---|---|
| `qk-norm-rope-fusion-under-graph` | NOT_APPLICABLE | This task did not touch q/k norm or RoPE. |
| `attn-backend-gputime-under-graph` | HELD | Forced CUDA-event graph microbenching; PyTorch `enable_gqa` was rejected despite correct numerics because it dispatched to math and lost GPU time. |
| `sdpa-relerr-acceptance-bar-vla` | HELD | Continuous-output acceptance had to be decided by the full `gate_walloss`, not op max error alone. |
| `qknorm-per-head-standalone-c-abi` | NOT_APPLICABLE | This task used installed FA2, not a standalone q/k norm C ABI. |

No package was installed or upgraded. Vendor inventory recorded Torch
`2.10.0+cu128`, FlashAttention `2.8.3`, Triton `3.6.0`; `flash_attn.cute`
was blocked by missing `cutlass`.

### 2. Evidence

Initial/final structural checks:

```text
smoke initial: PASS
smoke final:   PASS
pytest tests/test_walloss_native_gqa.py: 3 passed
guard final:   PASS
```

Rollback final gate/control:

```text
ANE_WALLOSS_NATIVE_GQA=0 gate PASS
  rel_l2=7.173054e-04 cosine=0.999999762 max_abs=1.307845e-03
ANE_WALLOSS_NATIVE_GQA=0 control PASS
  broken_rel_l2=2.172822e-01 broken_cosine=0.978198886
```

Native final gate/control:

```text
ANE_WALLOSS_NATIVE_GQA=1 gate PASS
  rel_l2=2.646992e-03 cosine=0.999996543 max_abs=6.350160e-03
ANE_WALLOSS_NATIVE_GQA=1 control PASS
  broken_rel_l2=2.172822e-01 broken_cosine=0.978198886
```

Real captured exact shapes:

| shape | Q | native K/V | expanded K/V | mask rows |
|---|---|---|---|---|
| full | `(1,16,638,128)` | `(1,2,638,128)` | `(1,16,638,128)` | allowed `1, 320, 638` at rows `0,319,637` |
| postfix | `(1,16,32,128)` | `(1,2,638,128)` | `(1,16,638,128)` | allowed `607, 623, 638` at rows `0,16,31` |

Both masks are exactly FlashAttention bottom-right causal. Expanded K/V payload
is `5,226,496` bytes per call versus native `653,312`; the repeated-K/V
payload removed is `4,573,184` bytes per attention call, or `1570.078 MiB`
over 360 action attention calls.

### 3. Hypothesis

The fixed hypothesis held: removing K/V expansion and using a graph-capturable
native-GQA attention backend should recover more than `4.1 ms` e2e, but only if
the real masks are exactly preserved and the backend does not silently fall back.

### 4. Try

Exact-shape CUDA-event microbench medians:

| route | full ms | postfix ms | decision |
|---|---:|---:|---|
| expanded materialized SDPA | 0.072096 | 0.053568 | incumbent |
| PyTorch SDPA `enable_gqa=True` | 0.201600 | 0.076768 | REJECTED: correct but math SDPA fallback/slower |
| FlashAttention-2 causal GQA | 0.030112 | 0.016320 | ADOPTED |

FA2 numerics versus expanded SDPA:

| shape | max abs | mean abs | rel-L2 |
|---|---:|---:|---:|
| full | 0.0078125 | 1.252938e-05 | 4.663502e-04 |
| postfix | 0.00390625 | 1.671331e-05 | 1.535934e-04 |

Per-call savings projected to `13.579777 ms` over `36` full and `36*9`
postfix attention calls, clearing the pre-integration razor. I did not spend a
custom Triton/CUDA implementation because the installed FA2 route already met
the projection, graph-capture, mask and numerics requirements.

### 5. Judge

Final candidate profile:

| item | D1 R11 rollback | native GQA |
|---|---:|---:|
| graph-child kernels | 19,790 | 17,234 |
| graph-child GPU busy | 71.656678 ms | 56.332766 ms |
| outside-graph kernels | 40 | 40 |
| outside-graph GPU busy | 0.118719 ms | 0.119105 ms |

The native profile's total kernel launches were `17,274` and total summed GPU
busy was `56.451871 ms`. The top native attention kernel was
`flash_fwd_splitkv_kernel`, `360` launches / `2.316577 ms`; the companion
combine kernel is in the raw trace.

Final source hashes recorded by the prepared-input attestation:

```text
vendor/walloss_fixed_index/flat_outer.py  bf4b90b08081fbf7b517fa517231c0bf1a9c7ba429c2b325d7978813c77cacea
vendor/walloss_fixed_index/__init__.py    a8ad8c7c8b60affb91ab3970280ce6449e682214cee93b533ed2816dc98c4438
vendor/walloss_fixed_index/native_gqa.py  6de595efabacd1278514b17992b8fc825bc92b02887eb67fe2feceaa44c54e29
```

Variant verdicts:

```text
torch_enable_gqa — VERDICT REJECTED: exact output class, but PyTorch dispatched
to math SDPA and regressed both full and postfix CUDA-event graph medians.

flash_attn_causal — VERDICT MERGED/WIN: exact bottom-right causal masks,
graph-capturable FA2 native GQA, gate PASS, final AB 80.834248 -> 66.441925 ms.

flash_attn_cute — VERDICT BLOCKED: import failed with ModuleNotFoundError:
No module named 'cutlass'; ordinary FA2 was sufficient.
```

Raw evidence is under `runs/walloss05-b200-native-gqa-attention-d2/` and remains
untracked as required.

TASK-DONE walloss05-b200-native-gqa-attention-d2
