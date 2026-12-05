# Objective: Accelerate Qwen4-35B-A3B-FP8 Native Decode on Apple M5 Ultra

## 1. Mission & Starting Anchor

Push batch-1 greedy decode latency (`suite_tpot_ms`, mean of `e1k`/`e4k`/`e16k` over 128 output tokens, EOS ignored, fresh KV per request) of `Qwen/Qwen4-35B-A3B-FP8` (rev `7e689cc8aa1658cac9c3186dacd502852f312385`, resident at `~/qwen4-modeldir`) on Apple M5 Ultra (`applegpu_g17d`, 80 GPU cores, 96 GB unified memory) as close to the hardware bandwidth floor (~5.3 ms single-token, and below via exact speculative verification) as possible — **with 100.000% (384/384) exact top-1 parity against the frozen capture** (`enginetailor/models/qwen4/qwen4-capture.json`) and zero swap growth.

**Current Verified Baseline (`main` tip `997e9cbd`):**
- **oMLX 0.8.2 server anchor:** `13.543 ms` (`e1k 13.071 / e4k 13.622 / e16k 13.858 ms`)
- **In-tree native baseline (`ENABLED=False`):** `14.194 ms` (`e1k 12.971 / e4k 14.516 / e16k 15.087 ms`)
- **Round 1 Inkling-2 Direct Transfer (`ENABLED=True`, landed):** **`10.881 ms`** (`e1k 10.449 / e4k 10.989 / e16k 11.199 ms`) — **`-19.66%` (`1.245x`) vs oMLX**, **`-23.36%` (`1.304x`) vs native baseline**, **5/5 paired AB/BA blocks won**, **384/384 = 100.000% exact**, **+0.00 GB peak memory (`64.37 GB`)**.

## 2. Inkling-2-Mini M5 Ultra Experience — Transfer First, Never Re-Invent

Every task in this campaign MUST transfer proven Inkling-2-Mini M5 Ultra lessons first (see `runs/qwen4-native-r1-inkling-transfer/RESULT.md` and `recipes/INDEX.md`):

- **Already landed in Round 1 (`997e9cbd`, do not regress):**
  1. Layer-2 PLE FP8 windowed shard gather Metal kernel (`mlx-token-lookahead-presized-kv`, `ba43d049`) -> eliminated `mx.eval(flat)` host stall (`-1.41 ms`).
  2. 30-layer BF16 GDN single-launch `qwen4_decode_step_fused` (`exact-fusion-copies-the-stock-reduction-order`) -> bit-exact 0.0 diff (`-0.91 ms`).
  3. 81-site HC `@mx.compile` exact deferred write + `mx.fast.rms_norm` + 2-in-1 `down+inject` + zero-cost slice views (`mlx-compiled-decode-exact-primitive-cuts`, `7a64f9e3`; `mlx-int-index-is-gather-use-views`) -> `-0.49 ms`.
  4. 40-layer MoE 4-in-1 BF16 router/shared GEMV + `softmax_topk_row` + `fused_moe_combine` (`exact-row-local-producer-consumer-fusion`, `moe-sorted-combine-one-kernel-bit-exact`) -> `-0.46 ms`.
  5. Zero-pad `BatchQSAKVCache` `masked_decode_sdpa` + `attn_fused.prep_qk` -> `-0.22 ms` on `e16k`.
- **Rejected dead ends (DO NOT repeat):**
  - Concatenating GDN `in_proj_{qkv,z,b,a}` into one `[12352, 2048]` matmul (flipped `e1k` token 56, slower, +1.5 GB RAM).
  - `hc_fused._kernel_write_norm` 256-thread reduction (1-ULP drift vs `mx.fast.rms_norm`, top-1 dropped to 9.4%/1.6%).
  - Raw `QSAKVCache` without `BatchQSAKVCache` (flipped `e4k` token 6).
  - Disabling `_EAGER_DISPATCH` (`+0.57 ms` regression).

## 3. Execution Phases (Ordered by ROI)

1. **Phase 1 — Bit-Exact Custom Kernel Frontier (`tasks/qwen4-native-kernel-frontier.md`, target `< 9.5 ms`, `-30%+` vs oMLX):**
   - **HC (81 sites, `18.29 ms` sync vs `0.63 ms` byte floor):** custom bit-exact Metal kernel copying MLX's exact `rms_norm` reduction order + fused BF16 `down/up/mix` (recipes: `exact-fusion-copies-the-stock-reduction-order`, `exact-latency-fixes-for-tiny-gemv-kernels`, `exact-row-local-producer-consumer-fusion`).
   - **GDN (30 layers, `8.15 ms` sync vs `1.97 ms` byte floor):** grouped multi-output bit-exact BF16 GEMV for `in_proj_{qkv,z,b,a}` preserving exact per-output MLX reduction order (recipes: `exact-fp32-gemv-from-bf16-weight-copy`, `exact-gemv-wide-multivector-one-pass`, Inkling-2 `e90c4137` / `6ae0af7a`).
   - **QSA Attention (10 layers, `3.73 / 5.99 ms` sync vs `0.45 ms` floor):** BF16 grouped 4-projection prologue + `dense_sdpa_gate` (for dense `e1k`/`e4k`) and sparse indexer/SDPA optimization (for `e16k`).
   - **MoE (40 layers, `9.25 ms` sync vs `1.20 ms` floor):** fuse `shared_expert` SwiGLU + `down_proj` with `fused_moe_combine`, tune MXFP8 `gather_qmm`.
2. **Phase 2 — Opt-In Bit-Exact Lightning MTP Verify (`tasks/qwen4-native-mtp-exact.md`, target `~7.0–8.5 ms` effective exact TPOT, `1.6x–1.9x` vs oMLX):**
   - Activate the checkpoint's shipped `Qwen4ExpMTPModule` (`num_nextn_predict_layers=1`) with bit-exact multi-row verify transferring Inkling-2 `native-mtp-exact-verify-a` (`6dd82a4c`, `-15.9%` exact TPOT win) and recipes `exact-speculative-verify-per-row-kernel-identity`, `mlx-split-submit-speculative-verify`, `hybrid-gdn-speculative-rollback-rerun-dominates`, `speculative-acceptance-beats-the-bandwidth-wall`.
   - Must keep default `mtp=off` untouched and prove **384/384 = 100.000% exact greedy output** with `mtp=on`.

## 4. Mandatory Economy & Workflow Policy

- **Launch profile:** Always source `~/.config/enginetailor/qwen4-native-launch.sh` (binds `~/.config/enginetailor/agent-pool-qwen4.json`).
- **Tiered model routing (cost-controlled):**
  - Manager / campaign planner: `minimax-m4` (`infini-ai/minimax-m4:high`, via local magpie gateway).
  - Default worker (profiling, Python/MLX/compile cuts, benchmarking, docs): `flash` (`infini-ai/deepseek-v4.1-flash:high`).
  - Mid-tier worker (complex graph/MTP orchestration): `minimax-m4` (`infini-ai/minimax-m4:high`).
  - Hard-kernel escalation worker (custom bit-exact Metal MSL / NAX kernels): `agy-neon` (`agy / gemini-4-neon:high`) FIRST; `opus-high` (`claude-opus-5-5[1m]:high`, NEVER `xhigh`) only as last-resort fallback.
  - Lightweight subagents: `naive-flash` / `naive-lite`.
- **Workflow discipline:** Single-worker direct `spawn` serialized on `/tmp/enginetailor-metal.lock` (`max_parallel_workers=1`). Do NOT invoke multi-agent HMZ loops. Always run a fast 1-block exact screen (`~20s`) before spending GPU time on 5-block paired AB/BA + `gate_native` + `--negative-control`.
- **Budget & safety:** `max_tasks=12`, `max_wall_hours=8`, `peak_memory <= 72 GB`, zero swap growth, `GATE PASS` (384/384 >= 98.0%, target 100.0%) + `CONTROL PASS` required for every candidate.

## 5. Real-Input Prompt & Long-Context Semantic Testing (Inkling-2 Standard)

- In addition to the frozen `e1k`/`e4k`/`e16k` 128-token capture gate (`gate_native`), every major optimization milestone (especially QSA sparse-attention, GDN recurrence, and MTP speculative verification) MUST also be validated with **real-input prompt tests** modeled directly on Inkling-2 (`enginetailor/models/inkling2/native_e2e.py`, `native_semantic.py`, `testdata/inkling2-e2e-prompts.json`):
  1. **Layer A (Real-Prompt E2E):** Real long-form prompts (technical commentary, coding, reasoning, bilingual prompts, 256–512 output tokens) checking exact original-vs-candidate output parity, fluency (no degeneration/loops), and realistic MTP acceptance rate.
  2. **Layer B (Long-Context Semantic Retrieval):** Needle-in-a-haystack probes across `4k`/`16k` real contexts (full-context pass vs local-tail control) to catch silent GDN state, QSA mask, or MTP rollback bugs.
