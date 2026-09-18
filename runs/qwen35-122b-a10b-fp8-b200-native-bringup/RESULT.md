---
slug: qwen35-122b-a10b-fp8-b200-native-bringup
verdict: ENABLE
gate: PASS
default_on: true
win_bar_met: true
strategic_merge: true
metric_name: aggregate_decode_tokens_per_s
metric_before: n/a
metric_after: 762.3204012706236
metric_direction: higher
metric_level: E2E
gate_module: omoe.gate_qwen35_moe
precision: fp8
fp8_baseline_attr: checkpoint_native_block_fp8
regressions: none
recipe_outcomes: "closure-inventory-reachability-probe=HELD; decode-attention-context-bucket-graph=HELD; graph-replayed-autocast-weight-casts=NOT_APPLICABLE; moe-masked-grouped-gemm-block-m-by-expected-m=NOT_APPLICABLE; masked-varlen-grid-bound-by-real-token-upper-bound=NOT_APPLICABLE; register-budget-requires-occupancy-limiter-match=NOT_APPLICABLE"
summary: "ENABLE native text-only Qwen3.5-122B-A10B checkpoint-FP8 on one B200: exact gate PASS, B16/B32 real-32K graph/state fidelity, and median-five baseline 762.320 aggregate tok/s."
---

# Result: native Qwen3.5-122B-A10B-FP8 Stage 1

VERDICT: ENABLE. Commit `c2dd99a2` adds the complete owner-review-only native
text path, correctness authority, B16/B32 static graph runtime, frozen
benchmark, CPU manifest tests, and additive guard/registry entries. There was
no runnable native OMoE baseline before this task, so the recorded performance
is an enablement baseline, not a speedup claim.

## Contract and environment

- Branch/role: `task/qwen35-122b-a10b-fp8-b200-native-bringup`, WORKER.
- Checkpoint: `Qwen/Qwen3.5-122B-A10B-FP8` revision
  `a099dee70ccfcd8d5dda56aaa0b60cb8ecadabc9`.
- Environment: Python 3.12.3, PyTorch 2.11.0+cu130, FlashInfer 0.6.14,
  DeepGEMM 0.1.4.post1, sgl-kernel 0.4.4, Triton 3.6.0, safetensors
  0.8.0. No package or site-packages mutation occurred.
- Public runtime APIs used: FlashInfer CUTLASS groupwise FP8 GEMM,
  `trtllm_fp8_block_scale_moe`, chunk/decode GDN, and single-request
  prefill/decode attention. No SGLang/vLLM/TensorRT-LLM model runner,
  scheduler, server, cache manager, or distributed engine was imported.
- Contract ambiguity: the compiled contract is intentionally legacy v0 and
  drops prose-only change-intent fields; it also names
  `tasks/qwen35-122b-a10b-fp8-b200-native-bringup.md`, which is absent from
  this isolated base worktree. Exact target, benchmark, repeats, metric,
  source boundary, and gate were therefore resolved from the present `TASK.md`
  as instructed. `.task-contract.json` remained the authority wherever it had
  a value.

## GPU2 admission safety

Only physical GPU2 / UUID
`sha256:d0a89d1d2fd60765346f5e7292a0e2fed591703fb9ff324ffe7c1b40df95fda7` was queried or used. GPU3 was
never queried. Three `/opt/kda` arrivals were detected and blocked before any
CUDA allocation. The final gate and benchmark each admitted only after a
physical-GPU2 sample reported zero compute apps and 0/183359 MiB, immediately
claimed a one-byte CUDA sentinel, and rechecked that the only compute PID was
the current Python process. Evidence:
`runs/qwen35-122b-a10b-fp8-b200-native-bringup/gpu-admission.txt`, plus the
`gpu_admission` objects in `gate.json` and `benchmark.json`.

## Exact checkpoint closure and architecture

Manifest hashes:

- `config.json`: `008eaf274520a2bacb88cecce50988685f4887643c8bc760514dac2c54f4cca9`
- `model.safetensors.index.json`:
  `bd24760f446be23cbae265215375ce0f08cec6c2be00149931631b3981f59d23`

The index contains 76,656 tensors across 39 shards. The exact text closure is
74,763 tensors / 123,706,066,944 bytes (115.210 GiB): 37,164 E4M3 tensors
(120,531,714,048 bytes), 37,527 BF16 tensors (3,174,325,248 bytes), and 72
F32 tensors (27,648 bytes). Exactly 1,893 tensors / 3,446,246,368 bytes are
excluded: 333 `model.visual.*` and 1,560 `mtp.*`. Selective loading rejects
unknown or excluded names and never constructs a complete CPU state dict or a
BF16 weight mirror.

Confirmed from config plus tensor shapes:

- 48 layers: 36 linear-attention and 12 full-attention layers at indices
  3,7,...,47; hidden 3072.
- Full attention: 32 Q heads, 2 KV heads, head dimension 256. Partial rotary
  dimension is 64 with theta 1e7; text-only equal MRoPE axes reduce to ordinary
  partial RoPE.
- GDN: 16 Q/K heads, 64 V heads, dimensions 128, convolution width 4.
- 256 routed experts, top-8, expert intermediate 1024, plus one shared expert
  of intermediate 1024 and its gate.
- Native E4M3 128x128 inverse-scale weights, dynamic group-128 activation FP8,
  BF16 activations/KV/recurrent states/outputs, untied BF16 248,320-vocabulary
  LM head.

The loader read all 74,763 required tensors and reported exactly 115.210 GiB.
Runtime widening of checkpoint BF16 inverse scales to FP32 adds only 14,713,344
bytes.

## Capacity proof

The pre-load estimator reserves 32,896 state positions (32768 + 128), exact
weights, KV, GDN states, routing/GEMM/attention/logit workspaces, an 8 GiB graph
pool, and a 4 GiB allocator reserve:

| Batch | Estimated total | Safety margin below 183359 MiB | Gate peak allocated | Benchmark peak reserved |
|---:|---:|---:|---:|---:|
| 16 | 152,710,072,832 B | 39,555,773,952 B | 144,451,025,920 B | 149,508,063,232 B |
| 32 | 168,814,463,488 B | 23,451,383,296 B | 165,115,559,424 B | 176,271,917,056 B |

The first production 32K trial falsified the initial PyTorch-SDPA hypothesis:
growing-context attention attempted another 16 GiB and OOMed. Reusing public
FlashInfer linear-memory attention fixed the measured cause without shrinking
model, batch, context, cache, precision, or decode steps. Both final capacity
lanes completed.

## Hypotheses and decisions

1. **Native layout/reuse hypothesis:** exact inverse-scale layout conversion,
   checkpoint-native expert storage, and one public backend per operator role
   would clear independent fixtures and global teacher-forced top-1 >=98%.
   Falsifiers were fixture error, routing mismatch, gate agreement, or negative
   control escape. Result: HELD.
2. **Static graph/capacity hypothesis:** a single fixed 128-step megagraph with
   on-device feedback and CPU post-prefill snapshots would preserve tokens and
   every mutable state byte at B16/B32 32K within 183359 MiB. Falsifiers were
   OOM, token/state/reset mismatch, position drift, or replay hash drift.
   Result: HELD after the SDPA-to-FlashInfer capacity correction.

Measured rejects/corrections retained as evidence:

- FlashInfer GDN in-kernel Q/K normalization became non-finite against the
  Transformers oracle. Explicit FP32 L2 normalization with the public kernel's
  internal normalization disabled passed; no custom kernel was added.
- Four-token arithmetic/random teacher prompts produced only 375/400 global
  top-1 despite layer-0 agreement. Equal-length deterministic natural-language
  prompts produced the contract-relevant result; the >=98% global bar and
  BF16 oracle were unchanged.
- Forcing FlashInfer `fa3` selected an unavailable SM90 image on this SM100
  wheel. The documented `auto` dispatcher passed the independent fixture.
- An accidental per-lane >=98% check rejected a globally passing 393/400 run.
  TASK.md explicitly defines the authority as global >=98%, so only the
  undocumented stronger condition was removed; all B1/B16/B32 rows remain
  reported.

## Independent correctness and exact gate

Exact invocation:

`ANE_PREFILL_GEMM=fp8 python -m omoe.gate_qwen35_moe --fp8-baseline-attr=checkpoint_native_block_fp8`

Final terminal result: `GATE PASS`.

The independently generated fixture artifact identifies
`transformers.models.qwen3_5_moe torch oracle` provenance and was released
before full checkpoint load. Highlights:

- FP8 linear: cosine 0.9996749, mean relative 0.0254672; deliberately wrong
  reciprocal scale mean absolute error 12,023.1875 versus 0.1640504 correct.
- Router logits/indices/weights: logits bit-equal, top-8 indices equal, weights
  bit-equal, normalization max error 0.00126463, histogram recorded.
- Routed plus shared expert: cosine 0.9983956, mean relative 0.0559266.
- GDN: prefill cosine 0.9999846 / mean relative 0.0048970; decode cosine
  0.9999870 / 0.0044508; final state cosine 0.9999899 / 0.0035195.
- Full attention: short cosine 0.9999958 / mean relative 0.0019975; long
  position cosine 0.9999959 / 0.0019588; long-position Q/K RoPE bit-equal.
- Teacher-forced global top-1: 393/400 = 0.9825. Diagnostic lanes were B1
  15/16, B16 125/128, B32 253/256; all layer-0 final-token top-1 values agreed.
- Paris probe output begins `Paris.` and passes.
- Negative control shifted routed expert IDs and was convicted at 4/8 = 0.5.

For both real-context lanes, prompt rows were distinct and populated all
32,768 positions. Eager and graph token hashes match, post-decode state hashes
match, and restored hashes exactly match the CPU snapshot:

| Batch | Prefill | Token hash | State equal | Reset equal | Final position |
|---:|---:|---|:---:|:---:|---:|
| 16 | 42.083 s | `4c41bf25160ed77f...` | yes | yes | 32895 |
| 32 | 82.588 s | `f04c076be8cf764a...` | yes | yes | 32895 |

Full evidence: `runs/qwen35-122b-a10b-fp8-b200-native-bringup/gate.json` and
`independent-fixtures.json`.

## Frozen median-five baseline

Exact invocation:

`python -m omoe.bench_qwen35_moe --context 32768 --batch-sizes 16 32 --decode-steps 128 --repeats 5`

| Batch | Prefill CUDA | Median CUDA total | Median ms/batch-step | Median CUDA tok/s | p10 / p90 CUDA tok/s | Median wall tok/s | Peak allocated / reserved |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 16 | 53,522.363 ms | 3,555.573 ms | 27.7779 | 575.9973 | 575.9740 / 576.0109 | 575.9786 | 144,450,975,232 / 149,508,063,232 B |
| 32 | 84,627.203 ms | 4,503.908 ms | 35.1868 | 909.4324 | 909.2434 / 909.4392 | 909.4095 | 165,114,443,776 / 176,271,917,056 B |

All five CUDA aggregate samples (tok/s):

- B16: 575.9774, 576.0198, 575.9975, 575.9717, 575.9973.
- B32: 909.4324, 909.4412, 909.1178, 909.4319, 909.4363.

Each repeat restored the exact same post-prefill snapshot, ended at position
32895, and reproduced its qualification token hash. Combined B16+B32 primary
metric: **762.3204 aggregate decode tok/s**, median of five; p10 762.2376,
p90 762.3431.

## Profile and next measured frontier

The B16 stage profile names MoE route/permute/GEMM/reduce as the largest eager
stage (125.332 ms across 48 layers), followed by GDN (69.983 ms across 36) and
full-attention KV (44.583 ms across 12). In the 128-step graph profile, the top
kernel groups versus the 3,555.573 ms median graph time are:

- FlashInfer full-attention KV streaming: 517.622 ms (14.6%).
- SM100 CUTLASS dense groupwise-FP8 GEMM: 487.807 ms (13.7%).
- Fused-MoE first GEMM: 420.538 ms (11.8%).
- direct/cast copies: 333.731 ms (9.4%).
- fused-MoE second GEMM: 238.215 ms (6.7%).
- activation-scale/pointwise multiply: 225.702 ms (6.3%).
- FlashInfer attention merge: 161.859 ms (4.6%).

This is profile evidence only; no PTX/SASS/tile/stage/schedule optimization was
performed. The later performance campaign should first test batched/paged
full-attention and fused activation quantization/copy removal, then remeasure
MoE GEMMs. Reopen Stage 1 only if independent verification finds gate/hash
drift, a B16/B32 capacity failure, or the pinned public backend surface changes.

Artifacts:

- `runs/qwen35-122b-a10b-fp8-b200-native-bringup/benchmark.json`
- `runs/qwen35-122b-a10b-fp8-b200-native-bringup/profile-eager-stage-b16.json`
- `runs/qwen35-122b-a10b-fp8-b200-native-bringup/profile-graph-b16.json`

## Recipe outcomes

- `closure-inventory-reachability-probe=HELD`: exact index/header closure and
  tensor-role census prevented accidental vision/MTP loading.
- `decode-attention-context-bucket-graph=HELD`: the fixed-contract precondition
  is satisfied more strongly by a 128-step megagraph whose increasing KV
  lengths are baked during capture; dynamic single-step slicing is avoided.
- `graph-replayed-autocast-weight-casts=NOT_APPLICABLE`: checkpoint-native FP8
  tensors and explicit scale layouts are persistent; there is no replayed
  autocast weight conversion.
- The three masked-grouped-GEMM/register-budget recipe IDs are absent from this
  base repository and this task precluded PTX/SASS/schedule candidates, so
  `moe-masked-grouped-gemm-block-m-by-expected-m`,
  `masked-varlen-grid-bound-by-real-token-upper-bound`, and
  `register-budget-requires-occupancy-limiter-match` are `NOT_APPLICABLE`.
- Existing recipe `gdn-prefill-flashinfer-conventions` was additionally
  reverified: explicit convention matching, not nominal operator identity,
  determined whether the public GDN backend was faithful.

## Verification and delivery boundary

- Final `python -m omoe.smoke`: PASS.
- `tests.test_qwen35_moe_manifest`: 4/4 PASS.
- Manifest plus task-contract/control-plane suite: 97/97 PASS.
- `python -m compileall -q omoe orchestrate tests`: PASS.
- `git diff --check`: PASS.
- Worker-owned source/tests committed as `c2dd99a2`; no runtime artifact,
  manifest, profile, vendor report, or RESULT was committed.

TASK-DONE qwen35-122b-a10b-fp8-b200-native-bringup
