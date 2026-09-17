# RESULT: qwen3-4b-b200-opt-survey

## Executive Verdict

1. **Best next move: port SGLang's Qwen3 QK-norm + JIT RoPE/store path, not a generic megakernel.** The measured bf16 gap is 2.1 ms for qk-norm+RoPE plus 1.3 ms for KV write, and SGLang 0.5.15 exposes source-level APIs that match omoe's tensors closely enough to try directly.
2. **Second move: reopen merged-QKV only behind the QK port.** SGLang gets about 2.4 ms from packed `QKVParallelLinear`, but omoe previously split Q/K/V to avoid strided Q/K norm copies; the sign flips unless the SGLang QK path accepts the packed layout cleanly.
3. **Third move: transfer the accepted fp8 epilogue state onto the same SGLang tail ports.** After `fp8-epilogue-numerics`, omoe B16x512 fp8 is about 41.9 ms vs SGLang 39.5 ms, so the remaining best-of gap is likely the QK/KV tail rather than another fp8 GEMM backend.

This is a survey result, not a latency-win claim. No engine code or oracle code was edited in this branch.

## Memory And Evidence

Recipes consulted: `projection-weight-fusion`, `qk-norm-rope-fusion-under-graph`, `kv-write-fusion-combined-buffer`, `sdpa-layout-dispatch`, `selective-lm-head-fp8-decode`. EXPERIENCE lines for qwen3-4b/b200 say split-QKV won batched prefill by avoiding strided norm copies, fused qk/rope and combined KV won decode at batch, fp8 widening was partial, fp8 GEMM backend swaps stopped, and the tip profile named four SGLang kernel-choice gaps.

Primary measured evidence is `runs/profile/qwen3-4b-b200/tip-20260718/BOTTLENECK-REPORT.md`: B16x512 bf16 omoe 55.72 ms vs SGLang 49.02 ms; B16x512 fp8 omoe 43.12 ms vs SGLang 39.48 ms before the accepted epilogue fix. Section 5 attributes the bf16 delta to GEMM layout -2.4 ms, qk-norm+RoPE -2.1 ms, KV write -1.3 ms, and act_and_mul -0.9 ms. Accepted `task/qwen3-4b-b200-fp8-epilogue-numerics:RESULT.md` then moves B16x512 fp8 44.709 -> 41.913 ms with `GATE PASS`, leaving about 2.4 ms best-of gap to SGLang fp8.

GPU use for this survey was limited to validation: 0 optional profile/bench sessions and 1 final gate session. `python -m omoe.smoke` passed before edits in env `sglang` with `ANE_MODEL_DIR=/mnt/OS-oKqEXySb/models/Qwen3-4B` and `TMPDIR=/mnt/OS-oKqEXySb<repo>/tmp`. `python -m omoe.gate` passed on GPU 2 with top-1 127/128 = 99.2%, distinct-B16 508/512 = 99.2%, distinct-B64 2035/2048 = 99.4%, batched-prefill-B16-T128 507/512 = 99.0%, and graph decode 2.69 ms/tok.

## Analysis Answers

1. Remaining best-of gap after `fp8-epilogue-numerics`: B16x512 fp8 is about 41.913 ms vs SGLang fp8 39.48 ms, so the residual is about 2.4 ms. The most likely owners are the same tail ports as bf16: qk norm/RoPE, KV store, and possibly packed-QKV layout after the QK consumer is fixed. A fresh SGLang fp8 profile is an optional hole, but the bf16 homology is enough to rank the next dispatch because the accepted epilogue branch already removed the largest independent fp8 quant hole.
2. bf16 shopping list status: QK norm + RoPE/store is still open and source-grounded; standalone KV store is open as fallback; merged-QKV is `WAIT` because prior split-QKV avoided a strided norm-copy penalty; act_and_mul is `WAIT`/`RECHECK` because prior local SGL activation probing conflicted with the SGLang trace; the in-flight `task/qwen3-4b-b200-bf16-nongemm-megakernel` has no `RESULT.md` yet and should be treated as unfinished. If all four measured SGLang choices land, the residual should be near zero against the 55.72 -> 49.02 ms fair-board gap.
3. Outside-shopping-list levers: no source-grounded >=2 ms parity lever is stronger than the SGLang ports. Decode fair board, B=1 PP@4k/8k, attention layout, lm_head, and graph capture are already either handled, not the B16x512 parity bottleneck, or smaller than the named kernel-choice gaps. The separate GEMM-epilogue probe is beyond-parity only.
4. STOP for the next week: fp8 GEMM backend swaps, FlashInfer ragged prefill attention, the old all-in-one `sgl_kernel.fused_qk_norm_rope` as primary prefill path, KV side-stream overlap, and blind CUTLASS/megakernel epilogue work as a parity explanation.
5. Proposed next tasks are the three drafts listed below: QK/RoPE/KV store port, packed-QKV retile after QK, and fp8 tail transfer after the accepted epilogue path.

## SGLang Source-Grounded Transfer Table

| rank | measured gap | SGLang call site and source | kernel owner | tensor/layout contract | direct reuse in omoe | adapter work | numeric/build risk | expected ms | suggest |
|---:|---|---|---|---|---|---|---|---:|---|
| 1 | qk norm, part of 4.94 -> 2.83 ms qk+rope delta | `sglang/srt/models/qwen3.py:173` calls `apply_qk_norm`; `sglang/srt/models/utils.py:443` chooses `fused_inplace_qknorm`; `sglang/jit_kernel/norm.py:113` loads `elementwise/qknorm.cuh` | SGLang JIT, not `sgl_kernel` | `q` and `k` are packed-QKV split views shaped `[N, q_size]` / `[N, kv_size]`; JIT receives views as `[batch_size, -1, head_dim]`, mutates in place, requires CUDA, equal eps, non-deterministic inference, head_dim in `[64,128,256,512,1024]` | Yes | Import `sglang.jit_kernel.norm.fused_inplace_qknorm`; pass omoe `q.view(N, n_heads, 128)`, `k.view(N, n_kv, 128)`, q/k weights, eps. Keep env-gated variant. | Faithful class but not bit-exact; gate is authority. JIT compiles at runtime via `tvm_ffi`; depends on SGLang 0.5.15 JIT source and CUDA toolchain. Apache-2.0. | up to 1.0-1.2 ms of the 2.1 ms qk+rope gap | DISPATCH |
| 2 | RoPE and KV store, remaining qk+rope plus 1.3 ms KV write | `sglang/srt/layers/rotary_embedding/base.py:362` calls CUDA `apply_rope_with_cos_sin_cache_inplace`; `sglang/jit_kernel/rope.py:112` `apply_rope_inplace`; `sglang/jit_kernel/rope.py:140` `apply_rope_inplace_with_kvcache`; `sglang/jit_kernel/rope.py:178` wrapper selects store when `FusedSetKVBufferArg` is provided | SGLang JIT, not `sgl_kernel` | q `[N, n_q, head_dim]`, k/v `[N, n_kv, head_dim]`; cos_sin_cache `[max_pos, rope_dim]` float32 with `[cos..., sin...]`; positions `[N]`; optional k/v cache flattened as `[cache_size, n_kv*head_dim]`, out_loc `[N]` | Yes, best direct port | Build SGLang-format cos/sin cache once; flatten omoe batched KV cache to `[B*max_len, n_kv*D]`; compute `out_loc = batch_id*max_len + pos`; use `FusedSetKVBufferArg` or direct `apply_rope_inplace_with_kvcache`. | RoPE convention must match NeoX and float32 cache; current omoe FlashInfer RoPE may differ by ULP. Store path mutates q/k/k_cache/v_cache, so buffer aliasing must be audited. Runtime JIT compile. Apache-2.0. | 1.0-2.2 ms combined with qknorm; KV part trace delta -1.3 ms | DISPATCH |
| 3 | standalone KV write 1.74 -> 0.44 ms | `sglang/jit_kernel/kvcache.py:50` `store_cache` loads `elementwise/kvcache.cuh` | SGLang JIT | k/v flattened `[N, H*D]`; k_cache/v_cache `[slots, H*D]`; indices `[N]`; row_bytes defaults to `k.shape[-1]*element_size`; auto `num_split` by row bytes | Yes, if fused RoPE+store is too risky | Use after omoe RoPE: flatten `k`, `v`, flatten caches, pass out_loc. Compare against direct `copy_` baseline. | Less numeric risk than fused RoPE+store; still mutates cache and needs slot bounds correct. Runtime JIT. Apache-2.0. | up to 1.3 ms | DISPATCH as fallback |
| 4 | merged-QKV GEMM tiling, SGLang 36.15 ms vs omoe 38.57 ms | `sglang/srt/models/qwen3.py:121` constructs `QKVParallelLinear`; `qwen3.py:174` runs one qkv projection; `sglang/srt/layers/linear.py:893` defines `QKVParallelLinear`; `qwen3.py:597` loads q/k/v into `qkv_proj` | SGLang model/layer code adapted from vLLM, but installed vLLM package is absent | Output is one packed `[N, q_size + kv_size + kv_size]`; Qwen3 splits by `[q_size, kv_size, kv_size]`, then q/k norm works on split views. Single-GPU TP size 1 is compatible. | Not as a drop-in layer, but the layout is reproducible | Re-enable omoe packed qkv only after QK norm path handles split views without copies; A/B qkv+qknorm block. | Prior omoe split-QKV was a win because FlashInfer norm forced a copy from strided split views. Reopening before QK port repeats a known loser. | up to 2.4 ms if QK consumer fixed | WAIT-ON-QK |
| 5 | act_and_mul 4.59 -> 3.71 ms in trace | `sglang/srt/models/qwen2.py:92` uses `SiluAndMul`; `sglang/srt/layers/activation.py:102` calls CUDA `sglang.jit_kernel.activation.silu_and_mul`; `sgl_kernel/elementwise.py:258` also wraps `torch.ops.sgl_kernel.silu_and_mul` | In Qwen3 SGLang path: SGLang JIT activation. `sgl_kernel` wrapper exists separately. | input last dim is `2*intermediate`, output last dim is `intermediate`; pointers must be 16-byte aligned for `sgl_kernel` wrapper; SGLang JIT path allocates output | Maybe, but low priority | Directly import SGLang JIT activation or `sgl_kernel.silu_and_mul`; compare exact B16x512 layer shape under e2e. | Prior `prefill-nongemm-fuse` measured local SGL `silu_and_mul` slower than FlashInfer at isolated shape, so trace win may be full-stack/context. | 0 to 0.9 ms | WAIT / RECHECK ONLY |
| 6 | remaining fp8 gap after epilogue fusion | `sglang/srt/layers/quantization/fp8_kernel.py:57` imports `sgl_kernel.sgl_per_token_quant_fp8`; `fp8_utils.py` routes W8A8 backends. KernelWiki also surfaced SM100 epilogue/fp8 PRs, but local accepted branch already fused the named quant hole. | SGLang plus `sgl_kernel` and optional FlashInfer/DeepGEMM backends | SGLang fp8 path is framework-wide W8A8 quantization; omoe fp8 path is local rowwise activation + channel weight scale for selected GEMMs | Do not port wholesale | Compose accepted omoe fp8 epilogue with qk/rope/KV transfers; avoid backend swap unless the scale contract changes. | `fp8-gemm-backend` proved direct backend swap gate-red or scale-incompatible. | about 2.4 ms remaining, owned by tail ports | DISPATCH after QK/KV |

## Ranked Plan

| rank | lever | board | expected ms | risk | decision |
|---:|---|---|---:|---|---|
| 1 | SGLang Qwen3 `apply_qk_norm` + JIT RoPE, with optional fused RoPE+KV store | fair bf16, then best-of fp8 | 2.1-3.4 ms | moderate numeric/cache risk | DISPATCH |
| 2 | JIT standalone `store_cache` fallback | fair bf16, then fp8 | up to 1.3 ms | low numeric, medium layout risk | DISPATCH as fallback lane |
| 3 | Packed QKV retile after QK consumer fixed | fair bf16 | up to 2.4 ms | high regression if strided copy returns | WAIT |
| 4 | fp8 tail transfer after accepted epilogue | best-of fp8 | about 2.4 ms | must keep board hygiene | DISPATCH after qk/KV |
| 5 | SGLang/vLLM-style act_and_mul | both | <=0.9 ms | prior local conflict | WAIT |
| 6 | fp8 GEMM backend swap, ragged prefill attention, blind CUTLASS megakernel | both | 0 accepted | known losers | STOP |

Task-required evidence-form table:

| rank | lever | board | expected ms | evidence | risk | suggest |
|---:|---|---|---:|---|---|---|
| 1 | SGLang QK norm + JIT RoPE/store | fair bf16, then fp8 | 2.1-3.4 | `BOTTLENECK-REPORT.md` section 5: qk+rope 4.94 -> 2.83 ms and KV write 1.74 -> 0.44 ms; installed SGLang call sites in `qwen3.py`, `norm.py`, `rope.py`, `kvcache.py` | RoPE cache convention, in-place mutation, runtime JIT | DISPATCH |
| 2 | standalone SGLang JIT `store_cache` fallback | fair bf16 then fp8 | up to 1.3 | `BOTTLENECK-REPORT.md` section 5 KV write delta; `sglang/jit_kernel/kvcache.py:50` exact source | slot layout and bounds | DISPATCH |
| 3 | packed QKV retile | fair bf16 | up to 2.4 | `BOTTLENECK-REPORT.md` section 5 GEMM layout 38.57 -> 36.15 ms; SGLang `QKVParallelLinear` in `qwen3.py`/`linear.py` | repeats prior strided norm-copy loser unless QK consumer changes | WAIT-ON-QK |
| 4 | fp8 tail transfer after epilogue | best-of fp8 | about 2.4 | accepted epilogue branch 44.709 -> 41.913 ms with GATE PASS; SGLang fp8 anchor 39.48 ms | board mixing and fp8 scale-contract drift | DISPATCH after qk/KV |
| 5 | SGLang/vLLM-style act_and_mul | both | 0-0.9 | `BOTTLENECK-REPORT.md` section 5 act_and_mul 4.59 -> 3.71 ms; prior `prefill-nongemm-fuse` conflict | isolated local SGL path was slower | WAIT / RECHECK |
| 6 | backend swaps / ragged attention / blind megakernel | both | 0 accepted | STOP archives: `fp8-gemm-backend`, `fair-bf16-prefill`, `fp8-epilogue-fuse`; attention parity 2.80 vs 2.78 ms | known losers or wrong board | STOP |

## Beyond-Parity Probe Track

The parity shopping list above remains `DISPATCH` / `WAIT`: it is the source-grounded path for closing the measured 6.8 ms kernel-choice gap to SGLang. Those items are QK norm, RoPE/KV store, packed-QKV retile after the QK consumer is fixed, fp8 tail transfer after the accepted epilogue branch, and a guarded act_and_mul recheck.

The orchestrator has separately spawned `task/qwen3-4b-b200-gemm-epilogue-probe` as a feasibility-only probe. Treat that work as a **PROBE** track for beating SGLang after parity, not as evidence for explaining or closing the current 6.8 ms SGLang gap. In particular, a megakernel / fused GEMM epilogue may become a beyond-parity lever if it proves correct and measurable, but it should not replace the SGLang implementation ports listed above.

## Proposed Tasks

Draft task files written:

- `tasks/qwen3-4b-b200-sglang-qk-rope-store-port.md`
- `tasks/qwen3-4b-b200-sglang-qkv-retile.md`
- `tasks/qwen3-4b-b200-sglang-fp8-tail-port.md`

## Evidence Holes Filled

None by new profiling. The optional SGLang fp8 profile was skipped because the accepted epilogue branch and bf16 SGLang kernel diff already explain the post-epilogue residual well enough to rank source-grounded transfers. The only fresh GPU command was the validation gate recorded below.

## STOP List

- Do not dispatch another fp8 GEMM backend swap: `runs/qwen3-4b-b200-fp8-gemm-backend/RESULT.md` already found default `torch._scaled_mm` the only gate-green local drop-in.
- Do not dispatch FlashInfer ragged prefill attention: tip trace shows attention parity, 2.80 ms vs 2.78 ms.
- Do not dispatch the old `sgl_kernel.fused_qk_norm_rope` all-in-one port as the primary path: previous prefill-k precision evidence rejected it; source path is `sgl_kernel/moe.py:254`, not the Qwen3 call site.
- Do not dispatch KV side-stream overlap; dispatch only SGLang JIT store kernels.
- Do not dispatch a blind CUTLASS fused-epilogue megakernel; SGLang's measured advantage is explained by source-grounded kernel choices.

## Cost And Validation

- GPU sessions used: 0 optional profile/bench sessions; 1 final gate session.
- Gate validation: `python -m omoe.gate` PASS on GPU 2, top-1 127/128 = 99.2%, distinct-B16 508/512 = 99.2%, distinct-B64 2035/2048 = 99.4%, batched-prefill-B16-T128 507/512 = 99.0%, graph decode 2.69 ms/tok.
- Source inspected: installed `sglang==0.5.15`, installed `sgl_kernel`, no installed `vllm` package in the `sglang` env.
- Version/license/build: SGLang package metadata reports Apache License 2.0. `sgl_kernel` has no package metadata entry in this env but is imported from the SGLang env and exposes compiled `sm100/common_ops.abi3.so` plus JIT Python wrappers. JIT ports require SGLang's `tvm_ffi` JIT loader and CUDA compilation availability at runtime.
