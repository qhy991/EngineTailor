---
slug: qwen35-moe-v2-p0-baseline-profile-freeze
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: aggregate_decode_tokens_per_s
metric_before: 762.3336563817749
metric_after: 762.3336563817749
metric_direction: higher
sla_target:
metric_level: L2
cell: qwen35-moe-b16-b32-32k-decode
gate_module: omoe.gate_qwen35_moe
precision: fp8
fp8_baseline_attr: checkpoint_native_block_fp8
recipe_outcomes: attention-decode-kernel-swap=DID_NOT_HOLD;attn-backend-gputime-under-graph=HELD;ceiling-estimates-expire-when-the-tip-moves=HELD
direction_id: qwen35-moe-v2-p0-baseline-profile-freeze
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: The unchanged checkpoint-native baseline passed its exact gate and measured 762.333656 aggregate decode tok/s; this measurement-only direction forbade candidates and source changes.
direction_evidence: RESULT.md,runs/qwen35-moe-v2-p0-baseline-profile-freeze/gate.json,runs/qwen35-moe-v2-p0-baseline-profile-freeze/benchmark.json,runs/qwen35-moe-v2-p0-baseline-profile-freeze/profile-ledger.json
direction_reopen_trigger:
summary: Exact B16/B32 post-32K checkpoint-native FP8 baseline froze green with no source or default-path change.
---

# RESULT — frozen native Qwen3.5-MoE baseline

## Verdict

`STOP / TESTED_STOP / MEASURED_STOP`. This was the contract's read-only Phase-0
measurement, so `WIN` and `ENABLE` were forbidden. No candidate was implemented
or timed, no default changed, and the before/after metric is intentionally
identical. The exact FP8 gate and both CPU smoke runs passed.

## 1. Immutable provenance and admission

- Role/branch: WORKER on `task/qwen35-moe-v2-p0-baseline-profile-freeze`.
- `.task-base`: `97b5ea8e54d2710987dea323095f88684ec45f79`.
- HEAD before and after: `97b5ea8e54d2710987dea323095f88684ec45f79`.
- `TASK.md` SHA-256: `f4d7e5de7e9a80a59f82a7c24904cc48d1533c9dc627e30ad15876bd2253d37a`.
- `.task-contract.json` SHA-256: `5fbf7ec8950940cd58a075cf436bf4f44388654d89f8f1776cf6e91e045dabaf`.
- Model: `Qwen/Qwen3.5-122B-A10B-FP8`, snapshot revision
  `a099dee70ccfcd8d5dda56aaa0b60cb8ecadabc9`, native text backbone only.
- Text architecture from the pinned `config.json`: 48 layers (36 GDN/linear
  attention, 12 full attention), hidden 3072, 32 query heads, 2 KV heads,
  head-dim 256, 256 experts, top-8, routed/shared intermediate 1024, vocabulary
  248320.
- Lease: `.gpu-lease` and `CUDA_VISIBLE_DEVICES` were both exactly `2`.
  The benchmark admission observed physical index 2,
  `sha256:d0a89d1d2fd60765346f5e7292a0e2fed591703fb9ff324ffe7c1b40df95fda7`, 0 MiB used and no compute
  applications before allocation; only holder PID 1876594 appeared after the
  sentinel allocation. GPU3 was never queried or used.
- Source state was clean before measurement and after the final smoke:
  `git diff --exit-code` and `git diff --cached --exit-code` both passed;
  `HEAD == .task-base`. Only dispatch metadata plus untracked `RESULT.md` and
  `runs/**` evidence are present.

The required vendor probe exited zero. Package origins are frozen in
`vendor-env.md`: Python 3.12.3; torch 2.11.0+cu130; FlashInfer 0.6.14;
DeepGEMM 0.1.4.post1; Triton 3.6.0; sgl-kernel 0.4.4; and flash-attn Cute
0.0.0, all from `$HOME/.venvs/sglang-qwen35-122b/lib/python3.12/site-packages`.
`sglang` itself is absent but is an anchor, not a `--require` tip-critical
package. No dependency or site-package mutation occurred.

## 2. Five-step decision protocol

1. **Memory.** Consulted `recipes/INDEX.md`, `EXPERIENCE.md`, and all three
   declared recipes before CUDA work.
   - `attention-decode-kernel-swap=DID_NOT_HOLD`: its short-context B1
     conclusion does not transfer; this workload is B16/B32 at real 32K and its
     documented long-context/large-batch reopen condition has flipped. The
     fixed 128-step graph also bakes each KV length, removing that recipe's
     dynamic-length capture objection.
   - `attn-backend-gputime-under-graph=HELD`: only graph device exposure is
     decision-grade here; eager wall timing cannot justify a backend claim.
   - `ceiling-estimates-expire-when-the-tip-moves=HELD`: this fresh current-tip
     profile supersedes the Stage-1 exposure snapshot and is not promoted into
     a recoverable-ceiling claim.
2. **Evidence.** Followed `omoe-profiling`: the target-native benchmark's eager
   stage profile supplies source reachability, while its production graph trace
   supplies device exposure. The generic Qwen3-4B profiler, nsys, NCU, PTX,
   SASS, schedule, tile, and stage analysis were not run.
3. **Hypothesis.** The next legal operator-level hypothesis is the full-attention
   KV stream/merge boundary. Its two exact graph symbols expose 638.005748 ms,
   so a 3% B16 candidate must save at least 106.618176 ms per 128-step replay
   (0.832955 ms/batch-step), or 16.71% of that raw attention exposure, on the
   captured path.
4. **Try.** Intentionally not performed: the task contract explicitly allows
   zero candidates and forbids source/default changes or candidate benchmarks.
5. **Judge.** Measurement direction STOP. A later attention candidate is
   falsified if paired captured-graph device timing saves less than 106.618176
   ms, if merge/layout/copy costs erase the saving, or if the unchanged FP8 gate,
   B32 capacity, reset/replay hashes, or finite/routing checks fail. The broad
   quant/copy aggregate does not itself constitute one source-bounded candidate.

## 3. Acceptance gate

Exact command (run once):

```bash
ANE_PREFILL_GEMM=fp8 python -m omoe.gate_qwen35_moe --fp8-baseline-attr=checkpoint_native_block_fp8
```

Terminal authority: **`GATE PASS`**.

| Check | Fresh result |
|---|---:|
| Global teacher-forced top-1 | 393/400 = 98.25% |
| B1, 16 steps | 15/16 = 93.75% |
| B16, 8 steps | 125/128 = 97.65625% |
| B32, 8 steps | 253/256 = 98.828125% |
| Paris probe | PASS; answer contains `Paris` |
| Negative control | CONVICTS; 4/8 = 50% agreement |
| B16/B32 real 32K graph | token, eager/graph state, restore, and reset hashes equal |
| Capacity estimate | B16 fits with 39,555,773,952 bytes margin; B32 fits with 23,451,383,296 bytes margin |

The checkpoint load completed all 74,763 tensors (115.210 GiB source). Gate
JSON SHA-256 is `55bc8a52eaf9cd23cc673d9f5d91adccb78b05a4ef172f4dd616019f597b84fe`;
the independent-fixture artifact SHA-256 is
`ddbe6a9b88a9281ee3d5668f6a8335945f48d74c341c8992386b201fa79c7e36`.

## 4. Exact median-five benchmark

Exact command (run once):

```bash
python -m omoe.bench_qwen35_moe --context 32768 --batch-sizes 16 32 --decode-steps 128 --repeats 5
```

The harness ran B16 qualification plus repeats 0–4, profiled B16, then ran B32
qualification plus repeats 0–4. Every sample was retained and every replay
reproduced its qualification token hash.

| Repeat | B16 CUDA ms / tok/s | B32 CUDA ms / tok/s | Aggregate tok/s |
|---:|---:|---:|---:|
| 0 | 3554.083740 / 576.238533 | 4505.472656 / 909.116604 | 762.324835 |
| 1 | 3553.770508 / 576.289323 | 4505.421387 / 909.126949 | 762.359313 |
| 2 | 3553.860840 / 576.274675 | 4505.303223 / 909.150794 | 762.361946 |
| 3 | 3553.939209 / 576.261967 | 4505.523926 / 909.106259 | 762.333656 |
| 4 | 3554.005127 / 576.251279 | 4505.547852 / 909.101431 | 762.325158 |

| Row | Median | p10 | p90 | max-min span |
|---|---:|---:|---:|---:|
| B16 aggregate tok/s | 576.261967 | 576.243631 | 576.283464 | 0.050790 |
| B32 aggregate tok/s | 909.116604 | 909.103362 | 909.141256 | 0.049362 |
| Combined primary tok/s | **762.333656** | 762.324964 | 762.360893 | 0.037111 |

- B16 prefill: 53,096.957 ms CUDA / 53,096.916 ms wall; peak allocated
  134.530 GiB, peak reserved 139.240 GiB; token SHA-256
  `4c41bf25160ed77f5f93bd2fa7d433852528b5a9a9832e62597b1ba359427663`.
- B32 prefill: 78,560.125 ms CUDA / 78,560.013 ms wall; peak allocated
  153.775 GiB, peak reserved 164.166 GiB; token SHA-256
  `f04c076be8cf764ab11a0d9d00d08f28f9a0944c8a07020452f2aa73772ede7a`.
- Benchmark JSON SHA-256:
  `085ff8287a325191a8f7d77a0b6f29b20f9906b1eeaed6f1251d00d191852187`.

All wall samples, positions 32768–32895, run order, qualification hashes,
capacity estimates, prefill values, and peak-memory values remain in
`benchmark.json`; literal stdout remains in `benchmark.stdout.txt`.

## 5. Non-overlapping B16 graph ledger

The graph trace has 949,504 kernel launches. Its raw summed kernel exposure is
3,880.018698 ms, **109.175157%** of the fresh unprofiled B16 median
(3,553.939209 ms). That excess is real profiler/concurrent-stream overlap, not
recoverable headroom. Kernel intervals union to 3,684.179716 ms; the profiled
union itself is 3.665% slower than the unprofiled median.

To prevent double-counting, every physical kernel occurrence was assigned to
exactly one source role using the eager `qwen35.*` annotations, External-id
operator/shape data, and the repeated graph occurrence. Concurrent intervals
were then split equally across active kernels. The mapping covered all 128
steps with zero count/name mismatches. Both raw and overlap-resolved numbers
below are **exposure only**; none is a defensible recoverable ceiling without a
paired in-graph candidate.

| Rank | Mutually exclusive role | Launches | Raw exposure ms (% B16) | Overlap-resolved ms (% B16) | Source/backend reachability | Classification |
|---:|---|---:|---:|---:|---|---|
| 1 | Routed MoE grouped core: first/second GEMM + activation/finalize/routing | 30,720 | 770.404841 (21.677%) | 649.886732 (18.286%) | `Qwen35Moe._moe` → `be.fused_moe_fp8` → public FlashInfer `trtllm_fp8_block_scale_moe` | exposure only |
| 2 | Full-attention KV stream + merge | 49,152 | 638.005748 (17.952%) | 635.175472 (17.872%) | `_full_attention` → `be.full_attention` → public FlashInfer `single_prefill_with_kv_cache` in the fixed graph | exposure only; legal next ≥3% operator boundary |
| 3 | Direct/cast copies | 227,840 | 551.641115 (15.522%) | 539.665393 (15.185%) | PyTorch `copy_`/layout/state/FP8-cast sites across all stages | exposure only; not one candidate |
| 4 | Dense projections + LM head | 69,248 | 564.756003 (15.891%) | 536.808170 (15.105%) | `dense_fp8_linear` → FlashInfer CUTLASS plus BF16 `F.linear` → nvjet/cuBLASLt | residual comparator; exposure only |
| 5 | Activation quantization/scales (copies excluded) | 267,264 | 542.401491 (15.262%) | 530.511716 (14.927%) | `be.quantize_activation`, 348 calls/step, transparent PyTorch expression | exposure only; not one candidate |
| 6 | GDN residual core/support (dense/quant/copy/mul excluded) | 69,120 | 206.888389 (5.821%) | 203.867246 (5.736%) | `_gdn` → FlashInfer `gated_delta_rule_decode_pretranspose` plus torch conv/support | residual comparator; exposure only |
| 7 | Pointwise multiply (quant multiply excluded) | 70,912 | 162.682845 (4.578%) | 159.577809 (4.490%) | PyTorch `aten::mul` across attention/GDN/shared MoE | exposure only; not one candidate |
| 8 | PyTorch route support (router MM/top-k/sort/softmax) | 30,720 | 132.602911 (3.731%) | 124.023259 (3.490%) | `be.route_top8`; shape-linked `[16,3072]×[3072,256]` plus top-k | exposure only |

The remaining mutually exclusive buckets are norm/residual/sampling other
192.495989 ms raw, attention support 75.165321 ms, and shared-MoE support
42.974045 ms. Together with the table they exactly cover the raw graph kernel
sum without assigning any kernel to two semantic rows.

### Exact hot symbols

The complete unmangled strings, per-symbol counts/exposures, eager stages,
operator names, and input dimensions are in `profile-ledger.json`. The decisive
trace symbols are:

- Attention: `void flashinfer::SinglePrefillWithKVCacheKernel<flashinfer::KernelTraits<(flashinfer::MaskMode)0, 16u, 1u, 1u, 16u, 16u, 1u, 4u, (flashinfer::PosEncodingMode)0, __nv_bfloat16, __nv_bfloat16, __nv_bfloat16, float, int, flashinfer::DefaultAttention<false, false, false, false> >, Params>(Params)` — 24,576 launches, 485.216055 ms; and `void flashinfer::MergeStatesLargeNumIndexSetsKernel<8u, 32u, 4u, 4u, __nv_bfloat16, __nv_bfloat16>(__nv_bfloat16*, float*, __nv_bfloat16*, float*, unsigned int, unsigned int)` — 24,576 launches, 152.789693 ms.
- MoE first GEMM: `bmm_E4m3_E4m3E4m3_Fp32_t128x8x128u2_s8_et64x8_m64x8x32_c1x1x1_rM_TN_transOut_noShfl_dsFp8_schPd4x2x2x3_bN_tma_tmaSf_rgTma_clmp_lbW2_dynB_sm100f` — 6,144 launches, 396.404985 ms.
- MoE second GEMM: `bmm_Bfloat16_E4m3E4m3_Fp32_t128x8x128u2_s8_et64x8_m64x8x32_c1x1x1_rM_TN_transOut_noShfl_dsFp8_schPd4x2x2x3_bN_rgTma_clmp_dynB_sm100f` — 6,144 launches, 223.396374 ms.
- MoE glue: `activationDeepSeekKernel` 55.636005 ms,
  `finalizeKernel` 55.403359 ms, and
  `routingIndicesDynBlockKernel` 39.564118 ms, each at 6,144 launches; their
  exact template instantiations are retained in `profile-ledger.json`.
- Quant/scales: the shape-linked `AbsFunctor<c10::BFloat16>` (63.415455 ms),
  `MaxNanFunctor<float>` amax reduction (104.178522 ms),
  `launch_clamp_scalar` (64.341171 ms), `BUnaryFunctor<...,MulFunctor<float>>`
  division (56.571953 ms), `reciprocal_kernel_cuda` (62.636566 ms), and the
  quant-data `BinaryFunctor<float,...,MulFunctor<float>>` (191.257824 ms), each
  at 44,544 launches.
- Copies/casts: `direct_copy_kernel_cuda` unrolled (317.259767 ms),
  `float8_copy_kernel_cuda` (80.953005 ms), FP32 no-cast direct copy
  (68.373658 ms), and `bfloat16_copy_kernel_cuda` (49.245133 ms).
- Dense comparator: the SM100 CUTLASS `GemmUniversal` blockwise-scaling symbol
  is 438.722236 ms/38,400 launches; BF16 nvjet/cuBLASLt and the exact full
  CUTLASS mangled name are retained without abbreviation in the ledger JSON.
- GDN comparator: `kernel_cutlass_gdn_wide_vec_kernel_t1_tensorptrbf16gmemalign32o641281281048576163841281_tensorptrbf16gmemalign32o1111281048576163841281_tensorptrf32gmemalign32o641_tensorptrbf16gmemalign3_0`
  is 51.701287 ms/4,608 launches; the depthwise-convolution symbol is
  28.265069 ms/4,608 launches.

Trace hashes: eager-stage
`a488f8abb7e8ec274c5f149cee2877f2853735fa32ff0ff8f0a06b8e1d745182`;
graph `166fc53a8073cf6b21c2a36f4878ee5ad083ba2267bdfbbec37cc0539eea3b34`;
derived ledger `6e806974050fd2a7fe3ecf39772b3eb5697f8d2d0478830058e0a1d17a5ae23a`.

## 6. Final verification and evidence inventory

- `python -m omoe.smoke`: PASS before measurement and PASS after analysis;
  both stdout files hash to
  `0ae1ba36f9fd31b265ee86aa42f628c07f213ffb71524af445c95f927278a81c`.
- No source, test, recipe, index, campaign, ledger, dependency, or default was
  changed. Therefore there is no worker-owned source commit to create.
- Evidence is retained under
  `runs/qwen35-moe-v2-p0-baseline-profile-freeze/`: vendor report, gate JSON and
  stdout, independent fixtures, benchmark JSON and stdout, both Chrome traces,
  both smoke logs, and the reproducible trace ledger plus its ignored analyzer.

TASK-DONE qwen35-moe-v2-p0-baseline-profile-freeze
