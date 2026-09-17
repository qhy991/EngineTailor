# RESULT — Llama-3.1-8B / B200 c16 decode SwiGLU fusion (pi05 transfer)

Date: 2026-07-26  
Task: `llama31-b200-serve-decode-swiglu-fuse`  
Motivation: transfer the pi05/Orin **"graph-internal kernel-count floor"** recipe
(`recipes/fused-expert-glue-kernel-count-floor-sm87`) — pi05's decisive beat-PhyAI
lever was collapsing per-layer pointwise glue into single kernels inside the
N×-replayed graph. On the Llama c16 decode graph the analogous unfused glue is
`F.silu(gate) * up` (two pointwise launches × 32 layers/step) + the separate
residual add; LS10 kernel-aligned attribution named unfused SwiGLU+residual as a
~**+0.122 ms/step** non-GEMM delta vs SGLang's `silu_and_mul`.

## Change

Env-gated, guard-safe fused `silu_and_mul` in `Llama.forward_static_batched`
(the captured c16 decode graph), mirroring the accepted batched-RoPE hook:
- `omoe/backends/mlp.py`: `llama_decode_swiglu` + kill switch
  `ANE_LLAMA_DECODE_SWIGLU_FUSED` (default **OFF**) + `set_llama_decode_swiglu_fused`
  A/B toggle + availability probe + byte-identical `F.silu(gate)*up` fallback.
- `omoe/model_llama.py`: function-local import, kill switch read once (baked into
  graph); fused branch only when enabled, else exact pre-fusion tip.

## Correctness (faithful-fusion class)

| check | result |
|---|---|
| `omoe.smoke` | PASS |
| `omoe.gate_llama 128` (fused ON) | **GATE PASS** — top-1 127/128 = 99.2%, B=4 64/64 = 100%, prefix-KV reuse PASS, Paris PASS |
| HTTP accuracy_checker (fused server :18141) | PASS — sentinel 6/6, known 7/8 (88%), determinism 4/4, 0 transport errors |
| HTTP accuracy_checker (tip OFF :18140) | PASS — identical scores |

Serve-path authority (G13) is the HTTP accuracy_checker, since the fusion lives
on `forward_static_batched` (not the B=1 `forward_fast` gate path); both arms
score identically, so the fusion is accuracy-neutral.

## Performance — same-session interleaved c16 A/B (2×B200, GPU2 OFF / GPU3 ON)

Client: VibeSys `benchmark.py --concurrency 16 --duration 20 --max-tokens 128
--temperature 0`; 1 warmup/arm + 6 interleaved pairs (alternating lead arm);
median of aggregate_throughput; no outlier removal.

| arm | 6 runs (tok/s) | median | TPOT p50 |
|---|---|---:|---:|
| OFF (tip, `F.silu*up`) | 2571.8, 2851.5, 2899.8, 2900.3, 2944.2, 2967.6 | **2900.06** | 4.764 ms |
| ON (fused `silu_and_mul`) | 2599.0, 2790.4, 2965.6, 2957.8, 2932.0, 2895.5 | **2913.75** | 4.781 ms |

- Δ median = **+13.69 tok/s = +0.47%**
- per-pair (ON−OFF): +27.2, −61.1, +65.8, +57.4, −12.2, −72.1 → median **+7.5**, straddles zero (±~60 noise)

## Verdict: STOP-on-metric (kept ENABLE, default-OFF)

+0.47% is **below the ≥5% c16 WIN bar and inside run-to-run noise**. The pi05
kernel-count-floor lever does **not** transfer to B200 Llama c16:
- B200 decode is GEMM/HBM-bound (GEMM ~67% of the 4.26 ms/step union); the two
  silu/mul pointwise launches are cheap.
- retirement-overlap (the accepted WIN) already closed the per-step launch gap,
  so removing launches is envelope-absorbed — matching the LS12 ~0.19×
  focused→c16 translation caveat.
- `silu_and_mul` addresses only the activation half of the +0.122 ms/step glue
  delta; the residual add is still separate.

Kept as faithful, reversible, default-OFF substrate for re-scoring only if paired
with `fused_add_rmsnorm` (residual half) or if the serve envelope changes.

## Transferability summary (pi05/Orin → Llama c16/B200)

| pi05 lesson | transfers? | why |
|---|---|---|
| Graph-internal kernel-count fusion of pointwise glue | **Tested — NO net c16 here** | B200 decode GEMM/HBM-bound + launch gap already closed |
| "isolated/focused win ≠ e2e"; measure real translation | **YES (methodology)** | +0.47% c16 despite a real kernel-count cut confirms it |
| Reproduce opponent full stack before attributing | **YES** | gap vs SGLang is paged-KV + multiprocess serve, not this glue |
| bf16 roofline → escalate to quant | **YES** | remaining lever is FP8 decode (fp8-decode-impl), not bf16 glue |
| Large-K NT cuBLAS fallback / hd256 flash / INT8 | **NO** | sm_87-specific; B200 GEMM already == SGLang (same nvjet) |

Servers: OFF GPU2 `:18140`, ON GPU3 `:18141` (both killed after run).
