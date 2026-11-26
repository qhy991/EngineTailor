# Recipe: Eliminate Prefill Stack Copy + Vectorized/Deduplicated Loop-Mix Head (`RUNTIME_P_MIX_HEAD_OPT`)

- **Task / Rung:** `native-prefill-glue-r2-c`, R4 (2026-11-26, Apple M5 Ultra, MLX 0.32.4, Metal 4)
- **Files:** `enginetailor/models/inkling2/vendor/kernels.py` (`prefill_mix_head_opt`), `enginetailor/models/inkling2/vendor/model_impl.py` (`RUNTIME_P_MIX_HEAD_OPT`, `_mix_messages`, `Inkling2Layer._pre`)
- **Evidence:** `runs/native-prefill-glue-r2-c/r4/r4_results.json`, `runs/native-prefill-glue-r2-c/r4/run_r4.log`

## Mechanism

1. **Zero-copy `x_in` view on prefill (`Inkling2Layer._pre`):**
   Decode and exact verify already avoided materializing `[3, B, L, H]` FP32 via `RUNTIME_G_XSTACK`, but prefill (`L > _COMPILED_MAX_TOKENS`) still executed `mx.stack([xq, xk, xv])`, copying 56.6 MB per call × 1200 calls/e100k (~68 GB DRAM traffic). Passing `mx.broadcast_to(mixed[:, :, :1].transpose(2, 0, 1, 3), (3, *xq.shape))` (sliding, `x_strides[0] == 0`) or `mixed[:, :, :3].transpose(2, 0, 1, 3)` (full) lets both `prefill_mix_head_opt` and `prefill_mix_tail_rms` read `mixed` directly through strides.
2. **Vectorized `float4` loads/stores + sliding `x` RMS deduplication (`prefill_mix_head_opt`):**
   - On sliding layers (`N = 3`, broadcast `x`), `x[0] == x[1] == x[2]`. Launching `(N + 1) * rows` threadgroups instead of `2 * N * rows` (`DEDUP_X = True`) computes `unit_rms(x)` once per token row and scatters the BF16-rounded FP32 result into output slots `0, 2, 4`, cutting `x` reads and reductions by 3×.
   - When `D % 4 == 0` and strides are 16-byte aligned (`es == 1` and `(strides[0..2] & 3) == 0`), loads and stores use `device float4*` (16B coalesced transactions) with a compile-time/runtime scalar fallback for arbitrary `D` or non-unit strides.
   - Compiled in default FP contraction mode (`header=""`), matching MLX `rms_single_row` and `_PREFILL_MIX_HEAD_SOURCE` bit-for-bit (`array_equal`).
   - Strictly gated to prefill chunks (`pf` true, `T > _COMPILED_MAX_TOKENS`, `not verify`); decode (`L = 1`) and exact MTP verify (`verify="exact"`) remain on stock `prefill_mix_head` with 0 calls to the new kernel.

## Measured Impact (Paired AB BA AB BA AB, MTP on, 0 swapouts)

- **Exactness:** 32/32 synthetic (`D=2304` vec4 and `D=2306` scalar fallback, rows 17/64/1023/2048, sliding dedup, full strided, post N=1, `es=2` fallback), 336/336 real calls (140 `mix_pre_sw`, 28 `mix_pre_fu`, 168 `mix_post`), whole-prefill logits/last-64-KV/576-conv `array_equal` on e1k/e10k/e100k, 0 decode/verify calls, 30/30 token-identical generations.
- **e100k TTFT:** `24.6725 -> 24.5690 s`, median **+0.1334 s (+0.54%)**, **5/5 positive** (matched R0 isolated pricing `+0.1307 s/e100k` within 2%). Peak memory `39.63 -> 39.61 GB` (`39.57 GB` in 4/5 pairs, -60 MB from removing the `mx.stack` buffer).
- **e10k TTFT:** `1.9465 -> 1.9357 s`, median **+0.0093 s (+0.48%)**, **5/5 positive**, peak `22.76 -> 22.71 GB`.
- **e1k TTFT:** `0.2416 -> 0.2393 s` (+0.86%), peak `20.95 -> 20.89 GB`; **e1k TPOT/256:** `8.572 -> 8.573 ms` (+0.011%).

## Transferability

Applies whenever an eager prefill stage stacks broadcast or strided slices (`mx.stack([x, x, x])` / `mx.stack([x0, x1, x2])`) immediately before a custom Metal reduction/normalization kernel that already accepts strides. Guarding `float4` loads/stores by `(D % 4 == 0)` and stride-multiple-of-4 checks avoids misaligned vector UB on non-multiple-of-4 hidden dims while keeping zero runtime overhead for aligned production dims.
