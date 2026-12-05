# RESULT: Qwen4-35B-A3B-FP8 Native Decode — Round 1 Inkling-2 Direct Transfer (M5 Ultra)

**Status:** **WIN (bit-exact, 384/384 = 100.000% top-1, 5/5 paired AB/BA blocks won)**
**Hardware:** 1x Apple M5 Ultra (Mac17,15), 80 GPU cores, 96 GB unified memory, macOS 27.2.1, Metal 4
**Model:** `Qwen/Qwen4-35B-A3B-FP8` rev `7e689cc8aa1658cac9c3186dacd502852f312385` (33 shards sha256-verified)
**Pinned Anchor:** `enginetailor/models/qwen4/qwen4-capture.json` (`oMLX 0.8.2` server `suite_tpot_ms = 13.543 ms`)

## 1. Headline Paired AB/BA Result (5 interleaved blocks: BO/OB/BO/OB/BO)

Evidence: `runs/qwen4-native-r1-inkling-transfer/paired-ab-5blocks.json` (in-process toggle of `fast_decode.ENABLED`, zero weight mutation, under `/tmp/enginetailor-metal.lock`).

| Metric | oMLX 0.8.2 Anchor | Native Baseline (`ENABLED=False`) | Native Optimized (`ENABLED=True`) | Gain vs Native | Gain vs oMLX |
|---|---:|---:|---:|---:|---:|
| **`suite_tpot_ms` (median)** | **13.543 ms** | **14.194 ms** | **10.881 ms** | **-3.316 ms (-23.36%, 1.304x)** | **-2.662 ms (-19.66%, 1.245x)** |
| `e1k` (1024 ctx) median | 13.071 ms | 12.971 ms | **10.449 ms** | -2.522 ms (-19.44%) | **-20.06%** |
| `e4k` (4096 ctx) median | 13.622 ms | 14.516 ms | **10.989 ms** | -3.527 ms (-24.30%) | **-19.33%** |
| `e16k` (16384 ctx) median | 13.858 ms | 15.087 ms | **11.199 ms** | -3.888 ms (-25.77%) | **-19.19%** |
| Paired blocks won | — | — | **5 / 5** | 100% | — |
| Min top-1 agreement (all 5 blocks) | 100.0% | 100.0% (384/384) | **100.0% (384/384)** | bit-exact | bit-exact |
| Max peak memory | — | 64.37 GB | **64.37 GB** | **+0.00 GB** | — |

Per-block paired `suite_tpot_ms`:
- Pair 1 (BO): `14.345 -> 10.876 ms` (`-3.469 ms`, `+24.18%`), all 3 cases `100.0%`
- Pair 2 (OB): `14.064 -> 10.883 ms` (`-3.181 ms`, `+22.62%`), all 3 cases `100.0%`
- Pair 3 (BO): `13.974 -> 10.892 ms` (`-3.082 ms`, `+22.06%`), all 3 cases `100.0%`
- Pair 4 (OB): `14.194 -> 10.878 ms` (`-3.316 ms`, `+23.36%`), all 3 cases `100.0%`
- Pair 5 (BO): `14.235 -> 10.881 ms` (`-3.354 ms`, `+23.56%`), all 3 cases `100.0%`

Total spread across 5 optimized blocks: `10.876 – 10.892 ms` (`0.15%`).

## 2. Acceptance Gate Verification

- `python -m enginetailor.models.qwen4.native_smoke`: **`SMOKE PASS`** (vendor resolves strictly inside repo tree)
- `ENGINETAILOR_PREFILL_GEMM=fp8 python -m enginetailor.models.qwen4.native_gate --fp8-baseline-attr=omlx_qwen4_checkpoint_native_blockwise_fp8`:
  **`GATE PASS: top1=100.000% over 384 positions, floor 98.0%, capture=VERIFIED checkpoint=VERIFIED`** (`e1k 128/128`, `e4k 128/128`, `e16k 128/128`)
- `... --negative-control`:
  **`CONTROL PASS: corrupted outputs convicted at 50.000% top-1 (ceiling 50.0%), faithful run at 100.000%`**

## 3. Direct Inkling-2 Transfers Landed (`fast_decode.py`)

| Rung | Kill-Switch (default ON) | Inkling-2 Origin / Recipe | Qwen4-Exp Mechanism | Active Calls (5-block AB) | Measured Impact |
|---|---|---|---|---:|---|
| R1 PLE FP8 | `QWEN4_OPT_PLE` | `mlx-token-lookahead-presized-kv` (`ba43d049`) | Custom Metal GPU windowed FP8 (`uint8`) shard gather in `ShardedEmbedding._windowed_lookup`; eliminates layer-2 `mx.eval(flat)` host stall | 1,940 | ~-1.41 ms alone (unlocks 1-token async lookahead) |
| R2 GDN Step | `QWEN4_OPT_GDN` | `exact-fusion-copies-the-stock-reduction-order` | Separate BF16 `in_proj_qkv/z/b/a` + oMLX 1-launch fused Metal step `qwen4_decode_step_fused` (`hk=16, hv=32, dk=128, dv=128, C=8192`) | 57,600 | ~-0.91 ms (0.0 bit diff, 0 extra RAM) |
| R3 HC Fusion | `QWEN4_OPT_HC` | `mlx-compiled-decode-exact-primitive-cuts` (`7a64f9e3`), `mlx-int-index-is-gather-use-views` | `@mx.compile` exact deferred write + `mx.fast.rms_norm` (cached FP32 `1+w`) + 2-in-1 BF16 `down+inject` GEMV + zero-cost slice views | 155,520 | ~-0.49 ms |
| R4 MoE Router/Shared | `QWEN4_OPT_MOE` | `exact-row-local-producer-consumer-fusion`, `moe-sorted-combine-one-kernel-bit-exact` | 4-in-1 BF16 `gate+shared_gate+shared_up+shared_scale` GEMV + oMLX `softmax_topk_row` + `fused_moe_combine` | 76,800 | ~-0.46 ms |
| R5 Sparse QSA + PrepQK | `QWEN4_OPT_ATTN`, `QWEN4_OPT_MASKED_SDPA`, `QWEN4_OPT_ATTN_PREP` | `mlx-compiled-decode-exact-primitive-cuts` | Enables `masked_decode_sdpa` and `attn_fused.prep_qk` (direct `position_ids`) on zero-padding `BatchQSAKVCache` + cached PLE RMSNorm scale | 12,800 / 19,200 | ~-0.22 ms on `e16k` |

### Rejected / Abandoned Candidates (Recorded for Future Workers)
- **GDN 4-in-1 concatenated `in_proj_all` (`[12352, 2048]`)**: flipped `e1k` token 56 (`45.3%` top-1), slower, and added `+1.5 GB` RAM -> **rejected**.
- **`hc_fused._kernel_write_norm` (256-thread reduction, `precise=False/True`)**: 1-ULP reduction drift vs `mx.fast.rms_norm` dropped `e1k`/`e4k` top-1 to `9.4%`/`1.6%` -> **rejected** in favor of `@mx.compile` wrapping exact `mx.fast.rms_norm`.
- **Raw `QSAKVCache` (`QWEN4_BATCH_CACHE=0`)**: passed `e1k`/`e16k` at 100%, but flipped `e4k` token 6 (`4.7%`) -> kept `BatchQSAKVCache` and enabled `masked_decode_sdpa` + `prep_qk` directly on zero-pad `BatchQSAKVCache` (`100.0%` on all 3).
- **`_EAGER_DISPATCH = False`**: regressed `suite_tpot_ms` by `+0.57 ms` -> kept `_EAGER_DISPATCH = True`.

## 4. Synchronized Per-Stage Profile (Before vs After R1–R5) & Remaining Headroom

| Stage | D0 Baseline Sync (`e1k / e16k`) | Post-R1–R5 Sync (`e1k / e16k`) | Byte Floor (1088.7 GB/s) | Next-Frontier Lever |
|---|---:|---:|---:|---|
| `hc_attn + hc_mlp + hc_final` (81 sites) | 19.10 / 18.16 ms | 18.29 / 18.03 ms | 0.63 ms | Custom bit-exact Metal HC fusion (1–2 launches/site, exact reduction order) |
| `moe_40layers` (40 layers) | 9.98 / 9.63 ms | 9.25 / 9.23 ms | 1.20 ms | Shared-expert SwiGLU+down + `fused_moe_combine` fusion, MXFP8 `gather_qmm` |
| `gdn_30layers` (30 layers) | 10.37 / 10.08 ms | 8.15 / 8.08 ms | 1.97 ms | Bit-exact grouped BF16 GEMV for `in_proj_{qkv,z,b,a}` (per-output exact reduction) |
| `qsa_attn_10layers` (10 layers) | 4.00 / 6.06 ms | 3.73 / 5.99 ms | 0.45 ms | BF16 grouped 4-proj prologue + `dense_sdpa_gate` + sparse indexer/SDPA |
| `lm_head` (1 site) | 1.02 / 1.06 ms | 1.05 / 1.07 ms | 0.93 ms | Already at ~90% of byte floor |
| `ple` (layer 2) | 0.98 / 0.94 ms | 0.71 / 0.74 ms | — | Sync stall eliminated; minor norm/conv compile left |
| **Algorithmic (Opt-In Exact)** | — | — | **Breaks BW wall** | **Exact Lightning MTP verify** (`Qwen4ExpMTPModule`, Inkling-2 `6dd82a4c`: -15.9%+) |
