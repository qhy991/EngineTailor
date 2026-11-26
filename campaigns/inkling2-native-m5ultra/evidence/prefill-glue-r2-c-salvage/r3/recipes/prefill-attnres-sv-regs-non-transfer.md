# Recipe note: Prefill `attn_res` `sv`-only register caching fails to convert isolated microbench delta to e2e e100k TTFT

- **Task:** `native-prefill-glue-r2-c` (Rung 3, `RUNTIME_P_ATTNRES_SV`, **REJECTED / NOT COMMITTED**)
- **Host / Engine:** Apple M5 Ultra (80 GPU cores, 96 GB), MLX 0.32.4, Inkling-2-Mini (base `6ae0af7a`, parent R1+R2 `4c0a96ca`)
- **Evidence:** `runs/native-prefill-glue-r2-c/r3/r3_results.json`, `runs/native-prefill-glue-r2-c/r3/run_r3.log`, `runs/native-prefill-glue-r2-c/r3/r3_rejected.diff`

## Mechanism tested

`kernels._attn_res_kernel(sv=True)` cached the `NS = blocks + 1` FP32 source slices `sv[NS][HI]` (`HI = 2304 / 256 = 9` floats per source, 18–45 floats/thread) in registers between phase 1 (dot products) and phase 2 (weighted sum), while leaving `query` reads in L1 (avoiding the `qq[Q][HI]` register bloat that regressed `Q=3` in R0). Unlike `RUNTIME_V_ATTNRES_REGS` (which won +1.46% TPOT on decode/verify `L <= 8`), this targeted prefill rows (`L > 16`, 6009 calls/e100k).

## Measured result

- **Exactness:** 38/38 synthetic cases `array_equal` (all 9 `(B, Q)` shapes × `L in {17, 64, 1023, 2048}` + `H=2306` / `B=5` fallbacks); 840/840 real prefill calls `array_equal` across `e1k c0`, `e10k c0/c2/c4`, `e100k c0/c24/c49`; whole-prefill logits, last-64 KV and all 576 conv states `array_equal`; 0 calls during decode + exact verify; tokens identical across all 30 paired generations.
- **Paired e2e prefill (`AB BA AB BA AB`, same process under `/tmp/enginetailor-metal.lock`, 0 swapouts):**
  - `e100k` TTFT: `24.6824 -> 24.6948 s` (median paired delta `+0.0065 s` / `+0.03%`, **3/5 positive**: `-0.0201`, `+0.0434`, `+0.0065`, `+0.0461`, `-0.0236 s`). Failed the pre-registered 5/5 positive falsifier.
  - `e10k` TTFT: `1.9489 -> 1.9470 s` (`+0.0020 s` / `+0.10%`, 4/5 positive).
  - `e1k` TTFT: `0.2419 -> 0.2421 s` (`-0.0001 s` / `-0.02%`); `e1k` TPOT/256: `8.604 -> 8.594 ms` (`-0.118%`).
  - Peak memory: unchanged (`20.95 / 22.76 / 39.63 GB`).

## Transferable lesson

1. **Decode register-reuse wins do not automatically transfer to large-grid prefill.** At `L = 1..8` (decode/verify), only 1–8 threadgroups run, so `attn_res` is latency-bound and caching `sv`+`qq` removes a full serialized DRAM round-trip. At `L = 2048` (prefill), 2048 threadgroups saturate all 80 GPU cores; holding 18–45 FP32 `sv` registers live across the `threadgroup_barrier` lowers occupancy, while the base kernel's phase-2 reloads of live `blocks`/`partial_n` tensors are already well hidden by threadgroup concurrency and M5 Ultra's large SLC/L2.
2. **Watch for single-run baseline spikes in microbenchmark pricing.** In R0, `C3a_attn_res_3_1_regs` reported `+65.6 us` against a `128.9 us` stock reading, whereas `C3b_attn_res_3_1_sv` measured the identical stock kernel at `76.0 us` (`+14.8 us` delta), overstating the `attn_res` opportunity by ~0.08 s.
3. **Prioritize levers that delete whole intermediate tensor allocations/copies** (like R1 `y * s13` + SwiGLU and R2 `mix_tail` + `rms_norm`, which both landed ~75–85% of their R0 prices at 5/5 positive), rather than in-kernel register caching on already-coalesced 2048-row prefill kernels.
