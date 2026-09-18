---
slug: qwen35-moe-v3-p1-batched-attention-paged-dispatch
title: Qwen3.5 v3 batched attention (worker WIN only; supervisor verification failed)
verdict: WORKER_WIN / SUPERVISOR_VERIFY_FAIL
gate: PASS
default_on: true
win_bar_met: true
strategic_merge: false
regressions: none
metric_name: aggregate_decode_tokens_per_s
metric_before: 763.4654791721363
metric_after: 886.0612222378628
metric_direction: higher
sla_target: 785.203666
metric_level: L2
cell: qwen35-moe-b16-b32-32k-decode
gate_module: omoe.gate_qwen35_moe
precision: fp8
fp8_baseline_attr: checkpoint_native_block_fp8
recipe_outcomes: attention-decode-kernel-swap=HELD;attn-backend-gputime-under-graph=HELD;decode-attention-context-bucket-graph=NOT_APPLICABLE;sdpa-layout-dispatch=HELD;native-fragment-reachability-gates-fuse=HELD
direction_id: qwen35-moe-v3-p1-batched-attention-paged-dispatch
direction_outcome: TESTED_WIN
direction_reason_code: MEASURED_WIN
direction_reason: Public FlashInfer page-64 batched paged attention removes the B16/B32 per-row split/merge boundary and clears both the 0.832955 ms/step role threshold and the 785.203666 tok/s E2E SLA.
direction_evidence: RESULT.md,runs/qwen35-moe-v3-p1-batched-attention-paged-dispatch/evidence/role-ab.json,runs/qwen35-moe-v3-p1-batched-attention-paged-dispatch/evidence/paired-ab.json,runs/qwen35-122b-a10b-fp8-b200-native-bringup/evidence/gate.json,runs/qwen35-122b-a10b-fp8-b200-native-bringup/evidence/benchmark.json
summary: Worker measured 763.465 to 886.061 tok/s and a local gate PASS, but supervisor verification failed the oracle guard; the candidate was not merged and its task checkout was cleaned.
---

# Result

> **Delivery status:** this is a preserved worker `WIN`, not a released OMoE
> result. Independent supervisor verification failed the frozen oracle guard, so
> the candidate was **not merged**. Its task checkout has been cleaned after the
> commit and evidence were archived. Start with
> [`evidence/INDEPENDENT_VERIFICATION.md`](evidence/INDEPENDENT_VERIFICATION.md)
> for the final delivery decision.

## Contract and provenance

- Dispatch base and starting HEAD: `e7d0cc29c54d7710445056cd88401cd861e8bbbe` on `task/qwen35-moe-v3-p1-batched-attention-paged-dispatch`.
- Physical lease: `.gpu-lease` literal `2`; every CUDA command used `CUDA_VISIBLE_DEVICES=2`. Admission observed NVIDIA B200 UUID `sha256:d0a89d1d2fd60765346f5e7292a0e2fed591703fb9ff324ffe7c1b40df95fda7` with zero compute applications before allocation. GPU3 was never queried or used.
- Task contract SHA-256: `f43ab06e5bf8da29870dd3f183f6eb5ca18b720732000004c7cd271efd5444db`.
- TASK.md SHA-256: `7b61183bdc96e395123750eb2cb45d8ad9aaabc0b8720688ce43d1a00dc25194`.
- Registered intake SHA-256: `b3f5eb1ddfd713ab5087f61fd95526e08f8b1cc4a3cf7d1812ff3ad503093b43`.
- FlashInfer `0.6.14` origin: `$HOME/.venvs/sglang-qwen35-122b/lib/python3.12/site-packages/flashinfer/__init__.py`; `__init__.py` SHA-256 `e2ba0e7b65b53e9956aee5493aedf5dbe5aaa28f5b32fc194a2e361a20f3d4d5`, `decode.py` SHA-256 `31c9f8fbbfdc931f3c9f8f1171a4f7d9178eb2911616213905f7a6422d961dea`. Site-packages and dependencies were not mutated.
- Paired artifact SHA-256: `f825a9b5cbc5643db7240cda7a94c78763edb0bd8353bb638d73c909bd4a596e`.
- Attention-role artifact SHA-256: `b254ee48400a94ec36bcc4269b0e04025b61c574e606f97c8eb6bb478bfaff02`.
- Final gate artifact SHA-256: `b266ecc381f5473374b159afb76f694a4ca4e392b9b748f6cdf3c9406e161962`.
- Exact default benchmark artifact SHA-256: `c765bb16bc2e220b92468c4bafcf85f26abf976491ce8ec8e81d6e7855d802dc`.

## Five-step decision protocol

### 1. Memory

The five declared recipes were read before source changes. The old short-context B1 attention-swap ANTI explicitly reopens for long context, large batch, or paged KV; all three preconditions flipped here (B16/B32, 32K, public paged API). The under-graph timing recipe required CUDA events rather than eager wall time. Context bucketing was not applicable because live context approaches the allocated 32896-token state. The layout recipe predicted the decisive dispatch fork, and the reachability recipe required proving that full attention actually executes on the graph metric.

### 2. Evidence

Ingested Phase-0 evidence ranked full-attention KV stream/merge second at `635.175472 ms/128` overlap-resolved (`17.872%` of B16), with raw `SinglePrefillWithKVCache + MergeStates` exposure `638.005748 ms/128`. The task required at least `0.832955 ms` saving per B16 batch step.

The reached B16 torch-profiler leaf confirms the mechanism:

| Captured B16 step, 12 layers | Current per-row | Candidate batched |
| --- | ---: | ---: |
| `Single/BatchPrefill` launches | 192 | 12 |
| merge launches | 192 | 12 |
| all measured CUDA launches (including retained-output copies) | 408 | 36 |
| role GPU time | 5.013873 ms | 2.036178 ms |

### 3. Hypothesis

A public FlashInfer batched paged-decode plan can consume the existing static NHD state without packing, share one 128 MiB workspace/plan across all 12 full-attention layers, replace B independent single-request split/merge boundaries with one batched split/merge per layer, and save at least `0.832955 ms/step` at B16 without breaking Qwen GQA merge parity, Blackwell head-dim-256 dispatch, capture, reset, or capacity.

### 4. Try

The implementation is in `omoe/backends/qwen35_moe.py`:

- `flashinfer.BatchDecodeWithPagedKVCacheWrapper`, `backend="fa2"`, `use_tensor_cores=True`, `kv_layout="NHD"`;
- zero-copy `as_strided` recovery of the full native `[B,max_context,Hkv,D]` backing allocation, then a zero-copy page-64 view;
- one 128 MiB workspace/plan per `(device,batch,max_context,dtype)`, shared across layers and positions;
- three small page-table metadata copies once per decode position, not once per layer;
- default ON, with `ANE_QWEN35_BATCHED_ATTENTION=0` retaining the exact previous per-row path as rollback;
- B16/B32 decode only; prefill and other batches remain on the previous path.

The first one-page (`page_size=32896`) public composition was correct but falsified on performance: captured B16 leaf `0.417088 -> 0.921872 ms/layer`. Page 64 changed the reached public configuration and won: `0.417360 -> 0.178048 ms/layer` at B16. No rejected source variant remains live.

### 5. Judge

Inside the worker task, the page-64 candidate cleared the role threshold, exact gate, both bucket guardrails, and absolute E2E SLA, so the worker verdict was WIN and its proposed selector was default ON. This did not override the later supervisor `VERIFY_FAIL`, and the selector was not merged into the product tip.

## Exact-shape captured attention A/B

All five samples per arm were retained. The graph contains all 128 positions `32768..32895` and 12 full-attention layer calls per position.

| Batch | Current median ms/step | Candidate median ms/step | Saving | Required | Result |
| --- | ---: | ---: | ---: | ---: | --- |
| B16 | 4.946854 | 2.042293 | 2.904561 | 0.832955 | PASS |
| B32 | 9.862338 | 3.852797 | 6.009541 | 0.832955 | PASS |

Raw order and CUDA-event samples are in `runs/qwen35-moe-v3-p1-batched-attention-paged-dispatch/evidence/role-ab.json`.

## Required correctness hazards

- **Qwen GQA merge parity (`pr-flashinfer-1614`)**: at exact B16 and B32 `Hq=32, Hkv=2, D=256, L=32769`, candidate-vs-current and candidate-vs-independent grouped FP32-softmax fixture each had max absolute error `0.000244140625`; outputs were finite. Torch profiler proved the candidate reached `PersistentVariableLengthMergeStatesKernel`, so this was not a dead configuration check.
- **Blackwell head-dim 256 / block size 16 (`pr-vllm-27994`)**: production reaches page size 64. `_known_bad_hd256_block16` rejects page 16 on SM10+ and `_safe_page_size` skips it. The final gate's short B16 `max_context=22` uses safe zero-copy page size 2. Page/block size 16 was never reached.
- The first exact gate attempt exposed the short-context divisibility assumption (`max_context=22 is not divisible by page_size=64`) and failed. After adding the safe-divisor selector, a focused CUDA probe was bit-exact at that shape and the complete exact gate passed.

## Same-model-load paired E2E A/B

One model load was used. Within each batch, baseline and candidate graphs shared the same model, post-32768 snapshot, first token, state addresses, and CUDA graph pool. Five samples per arm were order-balanced and interleaved; none were removed.

| Metric | Current | Candidate | Delta |
| --- | ---: | ---: | ---: |
| B16 ms/batch-step | 27.764669 | 24.792562 | -2.972107 ms |
| B16 aggregate tok/s | 576.271943 | 645.354832 | +11.9879% |
| B32 ms/batch-step | 35.106716 | 29.379711 | -5.727005 ms |
| B32 aggregate tok/s | 911.506501 | 1089.187019 | +19.4931% |
| Combined `aggregate_decode_tokens_per_s` | 763.465479 | 886.061222 | +16.0578% |

Candidate combined p10/p90 are `886.051720 / 886.079361 tok/s`. The candidate exceeds the `785.203666 tok/s` SLA by `100.857556 tok/s`; neither bucket regresses. B32 paired peak memory was `179313719296` allocated / `179587514368` reserved bytes and did not OOM. Qualification and every repeat were hash-stable within each arm. Complete orders, samples, snapshot/prompt/token hashes, percentiles, and peaks are in `runs/qwen35-moe-v3-p1-batched-attention-paged-dispatch/evidence/paired-ab.json`.

## Acceptance gate

Final exact command:

```bash
ANE_PREFILL_GEMM=fp8 ANE_QWEN35_BATCHED_ATTENTION=1 python -m omoe.gate_qwen35_moe --fp8-baseline-attr=checkpoint_native_block_fp8
```

Terminal result: `GATE PASS`.

- global teacher-forced top-1: `393/400 = 98.25%`;
- B1 `15/16`, B16 `125/128`, B32 `253/256`;
- Paris probe: PASS;
- B16/B32 eager-vs-graph tokens and state: equal;
- B16/B32 snapshot restore/reset: equal;
- B16/B32 capacity: fit.

## Exact proposed-default benchmark

Exact front-matter command, with no explicit candidate selector:

```bash
python -m omoe.bench_qwen35_moe --context 32768 --batch-sizes 16 32 --decode-steps 128 --repeats 5
```

- B16: `24.800169 ms/step`, `645.156894 tok/s`;
- B32: `29.435926 ms/step`, `1087.106943 tok/s`;
- aggregate median5: `885.019462 tok/s`, p10 `884.580371`, p90 `885.130539`.

This independently clears the absolute SLA on the default path.

## Tests and hygiene

- `python -m omoe.smoke`: PASS before edits and after every source-edit round; final PASS.
- `python -m unittest discover -s tests -p 'test_qwen35_moe_attention.py' -v`: 4/4 PASS.
- `python -m py_compile omoe/backends/qwen35_moe.py tests/test_qwen35_moe_attention.py`: PASS.
- `jq empty` on both task evidence JSON files: PASS.
- `git diff --check`: PASS.
- The worker did not intentionally edit the named gate, benchmark, profiler, harness, dependency, or site-package files. Nevertheless, the supervisor's frozen-contract guard classified the resulting `qwen35_moe.py` runtime-file shape (bindings and `__init__`) as touching the protected judge/oracle surface; that final classification is recorded in [`evidence/INDEPENDENT_VERIFICATION.md`](evidence/INDEPENDENT_VERIFICATION.md).

## Recipe outcomes

- `attention-decode-kernel-swap=HELD`: its documented reopen condition (long context / large batch / paged KV) flipped, and the public batched paged path won.
- `attn-backend-gputime-under-graph=HELD`: CUDA-event graph timing, not eager wall time, selected page 64 and rejected the oversized-page composition.
- `decode-attention-context-bucket-graph=NOT_APPLICABLE`: the workload's live context is approximately its 32896-token allocation, so context bucketing has no removable masked tail.
- `sdpa-layout-dispatch=HELD`: NHD zero-copy layout plus supported page geometry determined the reached fast path; the oversized page was slower despite using the same public wrapper.
- `native-fragment-reachability-gates-fuse=HELD`: graph-path call counts and Phase-0 role exposure established nonzero ceiling before implementation.

No new recipe was drafted: the transferable decisions are direct confirmations/extensions of the five declared recipes, while the exact Qwen3.5 page-64 policy remains target-specific runtime evidence.

TASK-DONE qwen35-moe-v3-p1-batched-attention-paged-dispatch
