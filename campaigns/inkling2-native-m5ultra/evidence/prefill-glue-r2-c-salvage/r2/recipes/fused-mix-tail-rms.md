# Recipe: Fused loop-mix tail + RMSNorm with split FP contraction (`prefill_mix_tail_rms`)

- **Target:** `inkling2-native-m5ultra-v1` (Apple M5 Ultra, Metal 4, MLX 0.32.4), looped prefill visits (`T > 16`, `verify` false, `RUNTIME_P_FUSED_MIX` and `RUNTIME_P_FUSED_EPI` on).
- **Status:** Local pre-registered paired A/B PASS (pending final full judge qualification).

## Problem
On looped visits (`messages is not None`: 24 visits/chunk = 1000 sliding `_pre`, 200 full `_pre`, 1200 `_post` calls per `e100k` prefill), stock prefill ran:
1. `kernels.prefill_mix_tail(gates, x, message)` writing a contiguous `[N, B, L, H]` FP32 intermediate (`56.6 MB` for `N=3` or `18.9 MB` for `N=1` at `L=2048, H=2304`), followed by
2. `kernels.rms_norm_fused` (1 call for sliding `_pre` / `_post`, 3 calls for full `_pre` with `q/k/v_input_norm`) reading the FP32 intermediate back from memory and writing BF16.

## Mechanism
`kernels.prefill_mix_tail_rms` fuses both passes into one Metal kernel (`ensure_row_contiguous=False`, `NR=4` elements/thread matching MLX `rms_single_row`):
- **Split FP contraction for bit-exactness (`array_equal`):**
  - Helper `et_mix_elem_no_fma(g, f, xv, mv)` carries `#pragma clang fp contract(off)` to match `prefill_mix_tail`'s separately rounded `tanh`, `1 - forget`, multiplies, and add.
  - The main kernel body runs in default FP contraction so `acc += xi * xi`, `simd_sum`, `local_sums[32]`, and `metal::precise::rsqrt(acc / D + eps[0])` match `_RMS_SOURCE` / MLX `rms_single_row` bit-for-bit.
- **Coalesced `float4` loads** when `D % 4 == 0`, innermost strides are 1, and outer strides are multiples of 4, with an exact scalar fallback for non-aligned/non-multiple-of-4 shapes.
- **`MULTI_W` template** selects `w0`/`w1`/`w2` per `n in 0..2` so full-attention's 3 separate norms (`q/k/v_input_norm`) also fuse into a single launch, and the output slices use zero-copy views (`mixed3[i:i+1].squeeze(0)` / `y.squeeze(0)`).

## Evidence (`runs/native-prefill-glue-r2-c/r2/r2_results.json`)
- **Hypothesis / R0 isolated pricing:** `+0.2218 s/e100k` (`+0.1413 s` sliding `_pre`, `+0.0168 s` full `_pre`, `+0.0637 s` `_post`).
- **Local exactness (`array_equal`):** 48/48 synthetic (`D=2304` vec4 and `D=2306` scalar fallback, rows 17/64/1023/2048, bf16/fp16, `N=3` shared/multi & `N=1` strided); 140/140 `mix_pre_sw` + 28/28 `mix_pre_fu` + 168/168 `mix_post` real prefill calls (`e1k c0`, `e10k c0/c2/c4`, `e100k c0/c24/c49`); `e1k`/`e10k`/`e100k` whole-prefill logits, last-64 KV, and 576 conv arrays all `array_equal`; 0 calls during decode + exact verify.
- **Local paired `AB BA AB BA AB` (MTP on, 1 process under `/tmp/enginetailor-metal.lock`, 0 swapouts):**
  - `e100k` TTFT: `24.8686 -> 24.6881 s` (`+0.1864 s`, `+0.75%` median, 5/5 positive, peak `39.66 -> 39.63 GB`, -35 MB).
  - `e10k` TTFT: `1.9670 -> 1.9464 s` (`+0.0223 s`, `+1.14%` median, 5/5 positive, peak `22.79 -> 22.76 GB`).
  - `e1k` TTFT: `0.2443 -> 0.2418 s` (`+0.0019 s`, `+0.79%` median, peak `20.92 -> 20.95 GB`).
  - `e1k` TPOT/256: `8.595 -> 8.591 ms` (`-0.041%`).
  - Tokens: 100% identical across all 30 generations.
- **Independent acceptance:** Not yet submitted; awaits remaining Stage-4 rungs and final `fast` + `full` judge trial.
