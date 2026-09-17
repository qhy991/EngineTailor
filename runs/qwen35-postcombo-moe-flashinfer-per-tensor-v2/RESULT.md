---
slug: qwen35-postcombo-moe-flashinfer-per-tensor-v2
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
recipe_outcomes: single-launch-bytes-set-the-bandwidth-roofline=NOT_APPLICABLE;ceiling-estimates-expire-when-the-tip-moves=HELD;native-fragment-reachability-gates-fuse=HELD;register-budget-requires-occupancy-limiter-match=NOT_APPLICABLE;walloss-b200-m32-gemm-portfolio=HELD
direction_id: postcombo-moe-mixed-input-down-bmm
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: Installed FlashInfer 0.6.14 exposes the API but has zero SM100 mixed E4M3-weight and BF16-activation descriptors, while faithful rollback-safe derived weights also exceed memory.
direction_evidence: RESULT.md,runs/qwen35-postcombo-moe-flashinfer-per-tensor-v2/evidence/manifest.json,runs/qwen35-postcombo-moe-flashinfer-per-tensor-v2/evidence/configs.json,runs/qwen35-postcombo-moe-flashinfer-per-tensor-v2/evidence/invoke-t16.json,runs/qwen35-postcombo-moe-flashinfer-per-tensor-v2/evidence/invoke-t32.json,runs/qwen35-postcombo-moe-flashinfer-per-tensor-v2/evidence/checkpoint-fidelity.json,runs/qwen35-postcombo-moe-flashinfer-per-tensor-v2/evidence/flashinfer-registry-audit.json,runs/qwen35-postcombo-moe-flashinfer-per-tensor-v2/evidence/memory-projection.json,runs/qwen35-postcombo-moe-flashinfer-per-tensor-v2/evidence/final-validation.json
direction_reopen_trigger: A pinned FlashInfer build with an exact E4m3-Bfloat16-Bfloat16 SM100 descriptor plus a faithful rollback-safe representation that fits accepted B32 memory would reopen this direction.
summary: The exact admitted FlashInfer per-tensor MoE candidate is unavailable, non-faithful under checkpoint scales, non-capturable, and rollback-memory-infeasible at both fixed rows.
---

# Result: source-neutral measured stop

The installed `trtllm_fp8_per_tensor_scale_moe` surface exists, but the exact
production candidate cannot execute. Both T16 and T32 reach routing and then
throw before GEMM1 because the installed SM100 registry contains no
`(A=E4m3 weight, B=Bfloat16 activation, C=Bfloat16 output)` descriptor. The
real checkpoint also cannot be mapped to three per-expert scalars faithfully:
keeping its FP8 bytes produces 12.0–20.0% projection relative-L2 error, while
per-tensor requantization changes 8.9–15.7% of the bytes. A rollback-safe second
weight copy needs 115,964,264,448 bytes and does not fit with exact A.

No model was loaded, no runtime source was retained, no installed package was
changed, and exact A remains the default. This is the pre-registered outcome
when the interface, fidelity, graph, memory, or complete-projection screen is
falsified before the one-model-load admission point.

## Distilled contract and five-step decision record

**Outcome and invariants.** Determine whether one pinned FlashInfer 0.6.14 API
can carry BF16 hidden state through fused SwiGLU/down GEMM2 using the original
E4M3 expert weights, exact routing, fresh BF16 output, stable graph ownership,
and rollback to A. The fixed rows are T16/T32 with H3072, I1024, E256, top-k 8.
The non-goals in TASK.md—custom kernels, dependency mutation, tactic work,
scheduling, norm, token buckets, and unrelated pivots—were not entered.

1. **Memory.** Consulted the five declared recipes, the additional
   `blockscaled-fp8-scope-by-M` recipe, the superseded prior run, campaign plan,
   owner correction, and accepted-A evidence. The prior STOP was not reused as
   authority; the omitted per-tensor callable was audited directly.
2. **Evidence.** Exact A is dispatch commit
   `77c88f4e7002eb660d2b03e59eedb345eb156a72`, tree
   `d252d8a5c8c4dae5fd73406cdb634954d26051cd`. The accepted measurement source
   `d780692397c284126dd4267814f55224d2a6598e` has that identical tree. Its
   measured aggregate/B16/B32 rates are 1118.093461/829.910300/1352.989070
   tok/s, above the frozen floors 1084.868486/813.497444/1326.447775. The named
   headroom before this try was expert BMM: FP8/FP8 3.072985 ms/step (14.488%)
   and reached BF16/FP8 1.735553 ms/step (8.183%), with activation/finalize
   0.429320/0.428508 ms and quantizer 0.536777 ms. Those shares overlap and are
   not added as a projected win.
3. **Hypothesis.** If the installed per-tensor MoE owns a production-shape
   mixed-input SM100 runner, then three exact expert scalars plus shuffled
   checkpoint bytes can eliminate activation quantization/materialization,
   execute GEMM1→SwiGLU→GEMM2 directly in BF16, replay at static addresses, fit
   beside rollback A, and fund at least 3% aggregate throughput.
4. **Try.** Audited the public wrapper, raw TVM-FFI symbols, launcher, runner,
   config path, and exact cubin registry; queried both quant enum choices at
   both rows; invoked runtime selection and an explicitly validated public
   metadata tactic; profiled executed symbols; attempted capture; inspected two
   distant real checkpoint experts on CPU; and computed exact residency plus a
   complete-component admission screen. No target source edit was necessary.
5. **Judge.** The hypothesis is falsified independently by executable
   reachability, scalar fidelity, graph replay, and rollback residency. A
   routing-only trace is not candidate timing, so no latency is claimed and the
   model-load/paired/gate stages are not reached.

## Environment and immutable identity

| Item | Observed |
|---|---|
| GPU lease | `.gpu-lease=2`, `CUDA_VISIBLE_DEVICES=2`, logical CUDA device 0 = NVIDIA B200 |
| Python / torch | 3.12.3 / 2.11.0+cu130 |
| FlashInfer | 0.6.14 |
| Other pinned packages | DeepGEMM 0.1.4.post1, Triton 3.6.0, sgl-kernel 0.4.4 |
| Model revision | `a099dee70ccfcd8d5dda56aaa0b60cb8ecadabc9` |
| Model contract | 48 layers, H3072, I1024, E256, top-k 8, checkpoint block size 128×128 |
| `core.py` SHA256 | `65ebcdff6a2b5bd99abe942eb6680486c9d59f8ba081bee6818709125136bc4c` |
| launcher SHA256 | `49866b3ff7310ce4c874902ebd1c7732df75e5d9310a9530e6c3c23bb035185e` |
| runner SHA256 | `db4d26e1d2a4ecb33fad35fdb3b334b259a1e371f9d73b6910d6e622ff392fba` |
| installed MoE `.so` SHA256 | `7d04be686840b435ceaf534e42a8366569a4344ae971dcbb0697f1e1ffc8133b` |

The initial and final `python -m omoe.smoke` runs passed. Environment details
are in `runs/qwen35-postcombo-moe-flashinfer-per-tensor-v2/evidence/vendor-env.md`;
the final command outputs are in `evidence/final-validation.json`.

## Public wrapper, raw callable, and installed registry

The public function is `flashinfer.trtllm_fp8_per_tensor_scale_moe`
(`core.py:3189-3340`). Its custom-op body hardcodes autotuner metadata as
E4m3/E4m3 with `NoneFp8` (`core.py:1867-1882`), but passes the actual hidden
tensor to the raw op (`core.py:1925-1951`). The launcher infers the real BF16
hidden dtype and validates BF16/FP16/E4M3 hidden states, E4M3 weights, and three
FP32 `[256]` scale tensors. Both raw symbols are exported:

- `__tvm_ffi_trtllm_get_valid_moe_configs`
- `__tvm_ffi_trtllm_fp8_per_tensor_scale_moe`

Exact enum values were Bfloat16 `1052672`, E4m3 `1050629`, NoneFp8 `0`, the
C++ per-tensor enum `3`, SwiGLU `3`, and MajorK `0`.

The source-level acceptance is not executable reachability. The installed
`flashinferMetaInfo.h` declares and the audit parses exactly 2,200 descriptors.
It has 176 E4m3/E4m3/BF16 descriptors and 180 BF16/BF16/BF16 descriptors, but
zero E4m3/BF16/BF16, zero reversed BF16/E4m3/BF16, and zero E4m3/BF16 mixed
A/B descriptors with any C. `trtllm_batched_gemm_runner.cu:86-147` requires an
exact A/B/C and flag match; lines 152-168 throw when the set is empty. The
registry header SHA256 is
`0127620ce05b33ca76497041cb9864cbf6a0af1883796a58ff324951ae10f3c7`.
The complete tuple inventory and all installed source hashes are in
`evidence/flashinfer-registry-audit.json`.

## Exact config and invocation probes

For T16 and T32, raw truthful-BF16 config queries using both `NoneFp8=0` and
`PerTensorFp8=3` throw before returning any tactic. The error requests
E4m3/Bfloat16/Bfloat16 with `mUsePerTokenScaling=1`. The public wrapper's false
E4m3/E4m3 metadata returns 48 configurations at each row: tiles `{8,16,32}` ×
tactics `{0..15}`. Runtime uses no per-token scale and therefore requests
`mUsePerTokenScaling=0`; the registry lacks the mixed descriptor in either
case. The exact 48-entry lists and exceptions are in `evidence/configs.json`.

The synthetic calls use exact production shapes, BF16 hidden state, E4M3
MajorK shuffled W13/W2, SwiGLU, method-4 routing, caller BF16 output, and routing
replay. W13/W2 permutation hashes are respectively
`d539cd67e81411620496806ba11cb475ff289a68ee447e8f038fd6def82acd92`
and `a4d7eb743b268470f14ebcbb0c53e65c4e24ce1fc1425172a58491b58522b336`.

| Row | Config | Result | Output / replay | CUDA symbols |
|---|---|---|---|---|
| T16 | runtime `[-1,-1]` | exception before GEMM1, missing E4m3/BF16/BF16 tile 8 | caller BF16 `[16,3072]` stayed all-NaN; replay covered 0–127 | one routing kernel, 5.152 µs |
| T16 | borrowed public tactic `[8,0]` | same exception | same nonalias caller output stayed all-NaN; replay covered 0–127 | routing only |
| T32 | runtime `[-1,-1]` | exception before GEMM1, missing E4m3/BF16/BF16 tile 8 | caller BF16 `[32,3072]` stayed all-NaN; replay covered 0–255 | two routing kernels, 7.296 µs total |
| T32 | borrowed public tactic `[8,0]` | same exception | same nonalias caller output stayed all-NaN; replay covered 0–255 | routing only |

There is no silent GEMM fallback: the profiler records routing and no GEMM1,
SwiGLU, GEMM2, or finalize symbol. The first runtime-selection wall time
includes module/runner failure setup and is not candidate timing; the explicit
failures are also not timing samples.

## Actual GEMM2 dtype semantics

The runner source constructs both GEMMs using actual `dtypeAct`. For BF16
hidden state, with neither DeepSeek FP8 nor explicit per-token NVFP4 scaling,
the intended GEMM1/SwiGLU output is BF16 and its pointer remains
`workspace.gemm1_output`, which GEMM2 consumes directly
(`trtllm_fused_moe_runner.cu:607-624,779-837`). The `uint8` allocations are raw
storage and were not treated as dtype evidence. In the installed artifact this
intended dataflow never becomes actual behavior: exact runner construction
fails, and the symbol trace proves that no GEMM1 or GEMM2 executes. Thus no
activation quantization/materialization is observed, but neither is a direct
BF16 GEMM2 path; the runtime requirement is falsified by absence, not by dtype
conflation.

## Checkpoint packing and scalar fidelity

The pinned checkpoint declares `weight_per_tensor=false` and block size
`[128,128]`. Each sampled gate/up tensor is E4M3 `[1024,3072]` and each down
tensor is E4M3 `[3072,1024]`; each weight is 3,145,728 bytes and every scale is
BF16 with 192 entries (384 bytes). `loader_qwen35_moe.py:433-438` owns canonical
W13 order `[up|gate]`. FlashInfer's executed equation maps
`output1_scales_scalar=up`, `output1_scales_gate_scalar=gate`, and
`output2_scales_scalar=down`. W13 is transformed
`[up|gate] → [up0,gate0,up1,gate1,…] → tile-128 MMA shuffle`, while W2 receives
only the tile-128 shuffle; both remain MajorK.

For original codes `q` and expanded block scales `s_b`, the byte-preserving
test uses the optimal least-squares scalar
`sum(q²*s_b)/sum(q²)`. Requantization uses
`s=max(abs(q*s_b))/448`, then clamps and casts to E4M3. All metrics below are
against exact block-dequantized weights.

| Sample / projection | Active unique scales | Byte-preserving scalar | changed | max / mean / rel-L2 / cosine | Requant scalar | changed | max / mean / rel-L2 / cosine |
|---|---:|---:|---:|---|---:|---:|---|
| L0/E0 gate | 73 | 4.00921e-5 | 0% | .007887 / 3.412e-5 / .12294 / .99241 | 5.76973e-5 | 8.9219% | .000923 / 7.540e-6 / .02630 / .999654 |
| L0/E0 up | 67 | 4.03505e-5 | 0% | .010335 / 3.119e-5 / .12236 / .99249 | 6.34193e-5 | 8.9437% | .001007 / 7.513e-6 / .02634 / .999654 |
| L0/E0 down | 78 | 4.82068e-5 | 0% | .014719 / 4.060e-5 / .12023 / .99275 | 8.10623e-5 | 9.0412% | .001297 / 9.563e-6 / .02643 / .999651 |
| L47/E255 gate | 86 | 8.82247e-5 | 0% | .074977 / 1.474e-4 / .18394 / .98294 | 2.55585e-4 | 15.7224% | .003784 / 2.649e-5 / .02657 / .999647 |
| L47/E255 up | 72 | 1.31040e-4 | 0% | .050242 / 1.715e-4 / .12515 / .99214 | 2.43187e-4 | 15.7224% | .003876 / 3.974e-5 / .02660 / .999646 |
| L47/E255 down | 97 | 1.15918e-4 | 0% | .171946 / 1.979e-4 / .20035 / .97972 | 4.99725e-4 | 15.7387% | .003967 / 3.414e-5 / .02640 / .999652 |

The deterministic M=4 expert comparison uses float32 GEMMs with BF16
boundaries after gate/up, SwiGLU, and down:

| Sample / candidate | gate rel-L2 | up rel-L2 | SwiGLU rel-L2 | final down max / mean / rel-L2 / cosine |
|---|---:|---:|---:|---|
| L0/E0 bytes preserved | .11748 | .12048 | .18933 | .002395 / 4.479e-4 / .24843 / .96871 |
| L0/E0 requantized | .02702 | .02745 | .04547 | .000671 / 9.249e-5 / .05362 / .99861 |
| L47/E255 bytes preserved | .19289 | .13487 | .23895 | .28418 / .007554 / .32548 / .94625 |
| L47/E255 requantized | .02868 | .02746 | .03476 | .007080 / .001128 / .04378 / .99904 |

The byte-preserving option changes no codes but changes their represented
values substantially. The requantized option is materially better but is a new
lossy FP8 implementation and violates the fixed checkpoint-weight invariant.
Raw weight/scale hashes, distributions, full packing hashes, algorithms, and
all metrics are in `evidence/checkpoint-fidelity.json`.

## Ownership, allocations, graph, and rollback memory

The raw API permits a caller-owned output and routing replay; the public wrapper
allocates output when none is supplied. All nine caller tensors in each probe
are pairwise nonaliasing. Caller inventory is 2,416,127,232 bytes at T16 and
2,416,332,288 bytes at T32, dominated by the single-layer W13/W2 pair
(2,415,919,104 bytes).

| Class | T16 actual | T32 actual | Ownership / conclusion |
|---|---:|---:|---|
| Caller inputs, weights, scales, output, replay | 2,416,127,232 B | 2,416,332,288 B | caller-owned, pairwise nonaliasing |
| Routing/framework allocations before failure | 9,480 B in 10 allocations | 15,880 B in 10 allocations | internally allocated and freed per call; the same allocator addresses were reused on the second failed call |
| Peak allocated above pre-call | 10,752 B | 16,896 B | routing/failure path only |
| GEMM1, activation, scale, GEMM2, finalize | 0 B materialized | 0 B materialized | missing mixed runner stops before these stages |
| BMM workspaces and tuning state | 0 B materialized | 0 B materialized | no valid BF16 config/runner; no caller workspace seam |
| Source-modeled fixed compute buffers if a tile-8 runner existed | 10,346,496 B | 19,881,984 B | excludes BMM/routing/public allocations and was not counted as actual memory |
| Graph replay | 0 | 0 | capture throws on missing runner; replay-address stability is therefore false/unproven |

Sequential address reuse after free is not CUDA-graph ownership. The launcher
allocates routing, BMM workspace, and GEMM/activation/scale tensors internally;
the raw surface exposes no complete caller workspace to prewarm and pin.

Across all 48 layers, a shuffled/converted B needs:

- W13: 1,610,612,736 bytes/layer;
- W2: 805,306,368 bytes/layer;
- expert weights: 2,415,919,104 bytes/layer × 48 = 115,964,116,992 bytes
  (108 GiB);
- three FP32 `[256]` scalar vectors/layer: 147,456 bytes total;
- exact resident B lower bound: **115,964,264,448 bytes**.

Accepted A owns 123,720,780,288 runtime text-tensor bytes. A+B therefore needs
239,685,044,736 bytes before KV, graph pools, routing, or workspaces—
47,419,197,952 bytes above the archived device capacity 192,265,846,784. At
B16, accepted peak allocated/reserved was 144,606,806,528/149,508,063,232 and
free margin was 39,555,773,952; at B32 it was
165,283,300,352/176,294,985,728 with 23,451,383,296 free. Adding B yields
allocated lower bounds 260,571,070,976 and 281,247,564,800 bytes. Direct
construction can avoid a transient third copy, but it cannot remove the second
copy required for rollback; destructive in-place conversion is forbidden.

## Complete projection and admission

| Component | Complete candidate accounting |
|---|---|
| Conversion residency | +115,964,264,448 B; cannot coexist with A |
| Routing | executes, 5.152/7.296 µs in the probes; only a fragment |
| Quant/materialization removed | source-intended for BF16 direct flow, but no executable runner validates removal |
| GEMM1 / activation / GEMM2 / finalize | no candidate kernel launches |
| Workspace initialization | only per-call routing allocations occur before failure |
| Capture and static replay | capture fails at both rows; zero replays |
| Launch/overlap composition | no complete launch sequence exists |
| Actual complete B16/B32 timing | unavailable because the candidate does not execute |
| Aggregate projection | no finite production candidate; does not reach the required 3% |

No profiler self-time buckets were added. Routing-only time cannot be divided
into accepted A or presented as an optimistic whole-path latency. The complete
screen is therefore falsified, not deferred: the interface has no executable
implementation, the representation is not faithful, capture fails, and the
required rollback residency cannot fit. `evidence/memory-projection.json`
contains the full per-row allocations, accepted-A provenance, exact arithmetic,
and admission decision.

## Required closure matrix

| # | Required gate | Verdict | Reason | Artifact |
|---:|---|---|---|---|
| 1 | Public/raw callable | **PASS** | Public wrapper and both raw symbols exist; launcher type validation accepts BF16 hidden, E4M3 weights, and three FP32 expert scalars. Executability is judged separately below. | `evidence/flashinfer-registry-audit.json`, `evidence/configs.json` |
| 2 | T16 configs | **FALSIFIED** | Truthful BF16/E4M3 queries with qtype 0 and 3 both throw; no tactic is returned. | `evidence/configs.json` |
| 3 | T32 configs | **FALSIFIED** | Same empty exact-match failure at T32 for both qtypes. | `evidence/configs.json` |
| 4 | T16 invoke | **FALSIFIED** | Runtime `[-1,-1]` and explicit `[8,0]` fail before GEMM1; output remains NaN and profiler sees routing only. | `evidence/invoke-t16.json` |
| 5 | T32 invoke | **FALSIFIED** | Runtime `[-1,-1]` and explicit `[8,0]` fail before GEMM1; output remains NaN and profiler sees routing only. | `evidence/invoke-t32.json` |
| 6 | Autotuner/runtime tactic consistency | **FALSIFIED** | Public false E4m3/E4m3 metadata returns 48 tactics; truthful BF16 has none and borrowed tactic 8/0 fails at runtime. Query also hardcodes per-token=true while runtime is false. | `evidence/configs.json`, `evidence/invoke-t16.json`, `evidence/invoke-t32.json` |
| 7 | Checkpoint scalar representability | **FALSIFIED** | Every sampled projection has 67–97 distinct active block scales; one expert scalar cannot exactly represent original bytes plus scales. | `evidence/checkpoint-fidelity.json` |
| 8 | Derived-weight fidelity | **FALSIFIED** | Optimal byte-preserving collapse gives 12.0–20.0% weight rel-L2 and 24.8–32.5% expert-output rel-L2; requantization changes 8.9–15.7% of bytes. | `evidence/checkpoint-fidelity.json` |
| 9 | GEMM2 activation dtype and actual quantization | **FALSIFIED** | Source intends direct BF16 GEMM1/SwiGLU output into GEMM2 with no quant branch, but no mixed runner/GEMM symbol executes, so required actual behavior is absent. | `evidence/flashinfer-registry-audit.json`, `evidence/invoke-t16.json`, `evidence/invoke-t32.json` |
| 10 | Output ownership/nonaliasing | **FALSIFIED** | Caller-owned BF16 outputs are pairwise nonaliasing but stay all-NaN; no fresh production output is produced. | `evidence/invoke-t16.json`, `evidence/invoke-t32.json` |
| 11 | Workspace allocations/addresses | **FALSIFIED** | Only routing scratch is allocated/freed per call; GEMM/BMM workspace never materializes and the API has no caller-owned complete workspace seam. Address reuse after free is not stable ownership. | `evidence/invoke-t16.json`, `evidence/invoke-t32.json`, `evidence/memory-projection.json` |
| 12 | T16 graph replay | **FALSIFIED** | Capture throws on missing mixed runner; zero replays and no replay hash/address proof. | `evidence/invoke-t16.json` |
| 13 | T32 graph replay | **FALSIFIED** | Capture throws on missing mixed runner; zero replays and no replay hash/address proof. | `evidence/invoke-t32.json` |
| 14 | Exact A+B memory | **FALSIFIED** | A runtime text tensors plus rollback-safe B are 239,685,044,736 B, 47,419,197,952 B over capacity before KV/graphs/workspace. | `evidence/memory-projection.json` |
| 15 | Complete projection | **FALSIFIED** | No complete candidate timing/launch sequence exists, capture fails, and residency is impossible; routing-only time is not a projection and the 3% bar is not reached. | `evidence/memory-projection.json` |
| 16 | Model-load admission | **FALSIFIED** | TASK.md requires every prior gate viable and projection ≥3%; neither condition holds. | `evidence/memory-projection.json` |
| 17 | Paired metric | **NOT-REACHED** | The one permitted 122B load is forbidden by the pre-registered admission rule. No B throughput or latency is claimed. | `evidence/memory-projection.json` |
| 18 | Full gate | **NOT-REACHED** | No candidate source/selector exists and model load was not admitted; the configured FP8 dual gate was intentionally not run. | `evidence/memory-projection.json` |

All source/no-model rows are closed with PASS or FALSIFIED; none was hidden
behind an earlier failure.

## Recipes, validation, and retained state

- `single-launch-bytes-set-the-bandwidth-roofline` — **NOT_APPLICABLE** to a
  latency roofline because no complete candidate launch exists. Its byte
  discipline was still followed: routing-only time was not extrapolated and
  exact 108 GiB conversion residency was accounted.
- `ceiling-estimates-expire-when-the-tip-moves` — **HELD**. The superseded prior
  closure was replaced by current wrapper, raw FFI, source, registry, and
  T16/T32 evidence.
- `native-fragment-reachability-gates-fuse` — **HELD**. Exported symbols and a
  permissive launcher did not establish native reachability; the exact cubin
  set and executed symbol trace did.
- `register-budget-requires-occupancy-limiter-match` — **NOT_APPLICABLE**. No
  candidate kernel exists to profile for occupancy/register pressure, and
  custom/tactic work was outside the contract.
- `walloss-b200-m32-gemm-portfolio` — **HELD** as reuse-first portfolio
  discipline: the pinned vendor candidate was exhausted before any custom
  implementation, and no unsupported pivot was taken.
- Additional `blockscaled-fp8-scope-by-M` — its condition **HELD** in prose.
  Fixed M=16/32 does not collapse 128×128 weight-scale variation; both distant
  samples have all 192 blocks active and many distinct scales.

Final validation at HEAD
`d8443f9586504b5e8d43a308966e0652fca87584`:

| Check | Result |
|---|---|
| Compiled task contract integrity | PASS |
| Focused manifest tests | 4/4 PASS |
| Focused CPU quantization contract test | 1/1 PASS |
| Final CPU smoke | PASS |
| Oracle guard with warnings as errors | PASS |
| `git diff --check` working tree and base→HEAD | PASS |
| Base→HEAD changed paths | none; empty lifecycle commit only |

The branch contains no runtime/source diff and exact A remains unchanged.
`RESULT.md` and all `runs/**` artifacts remain untracked/ignored. The evidence
manifest hashes 14 bounded files; the largest is 33,538 bytes, so no artifact
requires externalization.

TASK-DONE qwen35-postcombo-moe-flashinfer-per-tensor-v2
