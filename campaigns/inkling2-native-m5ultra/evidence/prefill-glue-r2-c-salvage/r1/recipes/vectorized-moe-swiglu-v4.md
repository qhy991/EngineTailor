# Recipe: Vectorized 4-pair Metal SwiGLU + optional NVFP4 post-scale (`prefill_moe_swiglu_v4`)

- **Target:** `inkling2-native-m5ultra-v1` (Apple M5 Ultra, Metal 4, MLX 0.32.4), sorted prefill MoE path (`T > 16`, `inds.size >= 64`, `verify` false).
- **Status:** Local pre-registered paired A/B PASS (pending final full judge qualification).

## Problem
In Inkling-2-Mini prefill chunks (`T = 2048`, `top_k = 8`, `pairs = 16384`, `2*I = 2304`), sorted MoE `w13` emits interleaved `[gate0, up0, gate1, up1, ...]` BF16 tensors (`75.5 MB` per call). Stock sorted prefill ran:
1. On NVFP4 layers (44 visits/chunk, 2203 calls/e100k): `s13 = gs[idx] * _NVFP4_INV`, `y = y * s13[..., None, None].astype(y.dtype)` (full-tensor BF16 memory round trip), followed by strided `y[..., 0::2]` / `y[..., 1::2]` `_softcapped_swiglu` (7–8 elementwise dispatches).
2. On MXFP8 layers (4 visits/chunk, 200 calls/e100k): strided `0::2`/`1::2` `_softcapped_swiglu`.

## Mechanism
`kernels.prefill_moe_swiglu_v4` fuses optional per-row NVFP4 scale lookup (`gs[idx[p]] * c[0]`, cast to `T`) and `_softcapped_swiglu` into one Metal kernel:
- 16-byte coalesced `uint4` load of 8 contiguous 16-bit elements (= 4 interleaved `(gate, up)` pairs per thread).
- Explicit `ushort` bit-shift unpacking + `as_type<T>` (avoids strict-aliasing UB on `thread T*`).
- `#pragma clang fp contract(off)` and exact per-element reduction/rounding order matching stock (`y * sb` in `T`, then FP32 `tanh(g/gc)*gc*sigmoid(g)*(tanh(u/uc)*uc)` with `metal::precise::tanh` / `exp` and `1/(1+exp(|g|))` sigmoid formulation, cast back to `T`).
- 8-byte coalesced `uint2` store of 4 output elements (`tg_x = 144` dividing `gx = 288` for `I = 1152`).

## Evidence (`runs/native-prefill-glue-r2-c/r1/r1_results.json`)
- **Hypothesis / R0 isolated pricing:** `+0.3132 s/e100k` (`+0.3118 s` NVFP4 + `+0.0014 s` MXFP8).
- **Local exactness (`array_equal`):** 20/20 synthetic (rows 17/64/1023/2047/2048, bf16/fp16, `HAS_S` True/False); 308/308 NVFP4 + 28/28 MXFP8 real prefill calls (`e1k c0`, `e10k c0/c2/c4`, `e100k c0/c24/c49`); `e1k`/`e10k`/`e100k` whole-prefill logits, last-64 KV, and 576 conv arrays all `array_equal`; 0 calls during decode + exact verify.
- **Local paired `AB BA AB BA AB` (MTP on, 1 process under `/tmp/enginetailor-metal.lock`, 0 swapouts):**
  - `e100k` TTFT: `25.2553 -> 24.9957 s` (`+0.2413 s`, `+0.96%` median, 5/5 positive, peak `39.66 -> 39.66 GB`).
  - `e10k` TTFT: `2.0096 -> 1.9819 s` (`+0.0287 s`, `+1.43%` median, 5/5 positive, peak `22.79 -> 22.79 GB`).
  - `e1k` TTFT: `0.2495 -> 0.2478 s` (`+0.0026 s`, `+1.03%` median, peak `20.92 -> 20.92 GB`).
  - `e1k` TPOT/256: `8.685 -> 8.683 ms` (`-0.013%`).
  - Tokens: 100% identical across all 30 generations.
- **Independent acceptance:** Not yet submitted; awaits remaining Stage-4 rungs and final `fast` + `full` judge trial.
