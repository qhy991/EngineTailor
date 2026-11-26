# Common-optimization coverage — Inkling-2-Mini / in-tree native engine / M5 Ultra

Selected runtime: `enginetailor/models/inkling2/native.py` + `vendor/` (oMLX 0.8.2 text engine, byte-identical forward), MLX 0.32.4,
mlx-lm 0.32.3.dev8, bundled interpreter. No oMLX at run time. Status values: `enabled_verified`, `pending`, `tested_rejected`,
`blocked`, `out_of_scope`. Nothing is `enabled_verified` by this campaign yet.

| Mechanism | Scope | Selected source / backend | Evidence | Disposition | Next action |
|---|---|---|---|---|---|
| Graph compilation — local subgraph | per-layer `_pre`/`_post`, inputs ≤ 16 tokens | `mx.compile`, `vendor/model_impl.py:603-604,669` | source | present; not re-verified as executed in native | T1 deliverable: compiled vs eager primitive counts per visit (`mx.export_to_dot`) |
| Graph compilation — decoder block | attention + KV update + MoE glue + loop messages per visit | Rung A: compiled `_step_pre`/`_step_post` per decode visit around eager KV publish + attention (`f07d39d9`, unintegrated) | T2c: token-identical; paired TPOT +1.0% e1k / +0.9% e100k (worker); judge trial 4 TPOT −2.3..−2.7% vs K+P, but e10k TTFT +0.8 s (compiled `attn_res_mix` on prefill shapes, inferred) | tested — small positive, kept as a component; not integrated (verifier blocker) | T5 Rung 0 fixes the TTFT regression; integrate with the next admitted candidate |
| Graph compilation — full decode step | 48 visits + head | Rung B (whole sliding visit incl. attention over a fixed 1024-key window) | T2c worker: slower (eager window read + `_pre` recompute), drifts after ~20 tokens | tested_rejected (this implementation) | reopen only with a capture/replay path that keeps the KV publish inside without an eager window read |
| Graph compilation — prefill | chunks > 16 tokens eager | eager | source | pending | after T3; chunk shapes are fixed at 2048 except the tail, so a compiled chunk body is plausible |
| Host scheduling & synchronization | per-token eval + argmax readback | `native.py:generate` with P (one-token `mx.async_eval` lookahead, `ae0be356`) | T1: P ≈ +1% TPOT; judge trials 2/3 | enabled in the candidate line, not integrated (verifier blocker) | GPU-busy vs host split unmeasured → T5 Rung 1 Metal timeline |
| State & allocation reuse | request-owned KV presized to prompt+max_tokens | `native.generate` K (`ae0be356`) | judge trial 3 (full): e100k TTFT 57 → 47.2 s, every cell TTFT below oMLX; K′ (deferred decode reservation) falsified in T1b | enabled in the candidate line, not integrated (verifier blocker) | sliding-visit KV trimming: unpriced |
| Memory residency | wired limit | none in native; mlx-lm sets the recommended wired limit | source audit | pending | **T1 mechanism W** (measured, kept only if positive and guards green) |
| Constant & weight preparation | RoPE-free model; `log_tau` per call, rel tables, expert post-scales | `vendor/model_impl.py:452-463` | — | pending | T1/T2 attribution (recipe `parity-seam-table-memoization`) |
| Fusion | per-visit glue: MoE route/gate/combine, norm+cast, conv-state concat, attn-res guards | `mx.compile` regions (tip + Rung A); no hand-fused Metal kernels | ~4280 dispatches/step, ~617 math (census); compile scope did not cut them (T2c) | pending | **T5 `native-decode-dispatch-fusion-a`**: Metal timeline prices the split, then exact fused kernels |
| Attention & GEMM/GEMV backend | `gather_qmm` NVFP4/MXFP8 experts; SDPA decode with bias mask + sinks; flash kernel for SWA prefill; NAX masked SDPA for full-attention prefill | MLX 0.32.4; `vendor/kernels.py` | predecessor: R1 (flash for full layers) falsified; R2 (mask budget) −2.4% e100k TTFT | pending | T3 `native-prefill-full-attention`; MoE expert path in phase 2 |
| Workload: prefill | 1k/10k/100k, batch 1, 2048-token chunks | `native.generate` | native faster ≤ 10k, −17% at 100k | pending | T1 (K), T3 |
| Workload: batching | — | — | OBJECTIVE fixes batch 1 / concurrency 1 | out_of_scope | phase 4 measured skip |
| Workload: prefix reuse | — | — | cold cache per request (OBJECTIVE) | out_of_scope | — |
| Workload: quantization (weights) | original NVFP4/MXFP8 experts + BF16 | checkpoint | predecessor phase 0: `oq4e` halved weight bytes, per-cycle decode cost unchanged | tested_rejected (as a decode lever) | reopen only if a bandwidth-bound consumer is attributed |
| Workload: quantization (KV / activation) | — | — | — | pending | phase 5, only if attribution shows a KV-bandwidth consumer |
| Workload: speculative decoding | DSpark MTP | not ported (stage B) | OBJECTIVE stage 2, after a verified stage-1 win | out_of_scope (stage 1) | stage 2 |
| GPU + ANE co-execution | prefill GEMMs | — | predecessor measured ceiling ~0.1% of the suite | tested_rejected (ceiling below bar) | reopen trigger in `prefill-route-ane-salvage.md` |

Updated 2026-11-23T11:00Z (manager, campaign start); 2026-11-23T22:40Z (after T2c); 2026-11-23T23:33Z (native acceptance gate registered: `enginetailor.models.inkling2.gate_native_judge`; integration of an ADMITTED candidate is now possible).

## Update 2026-11-24T04:35Z (after the first integration)

- **Integrated tip `be1dfb80`** (tree = `814984e6`; judge ledger trial 13 ADMITTED, 673.93 s, −4.24% vs oMLX MTP-off):
  - K: presized request KV;
  - P: one-token lookahead;
  - Rung A: compiled decode envelopes;
  - Rung 0: decode-only `attn_res_mix` compile;
  - Rung 1: full-attention query re-block;
  - Rung 2: an exact fused NAX full-attention prefill kernel.

  `fused_glue.RUNTIME_FUSED_VISIT` is present and off.
- Attention backend, prefill: **enabled_verified.** Full-attention visits run one NAX flash dispatch, with the band bias, sinks
  and causality in-kernel. The masked SDPA route is kept as the fallback (kill switches `ENGINETAILOR_INKLING2_FULL_NAX`,
  `ENGINETAILOR_INKLING2_FULL_REBLOCK`).
- State and allocation reuse (K) and host scheduling (P): **enabled_verified** through the integration.
- Graph compilation, decoder block (Rung A): **enabled_verified** (small gain).
- Graph compilation, full decode step: tested_rejected (Rung B, Rung 2a).
- Host scheduling, read-before-build order in the decode loop: **pending** → task `native-decode-true-lookahead-a` (dispatched
  04:30Z).
- GPU + ANE co-execution: **tested_rejected**. Measured ANE/GPU = 0.15-0.19 on real projections; split ceiling 0.17%
  (`evidence/ane-fit/RESULT.md`).
- Speculative decoding (MTP, stage 2): unlocked by the stage-1 ENABLE, but **out of window**. The DSpark port is larger than
  stage A, and about 6 h remain with one worker.
- Fusion of per-visit decode glue (dispatch count): pending and unpriced. xctrace has been broken since macOS 27.2.1.
  - **Correction 2026-11-25T03:25Z:** xctrace is not broken; it needs `DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer` (system xcode-select is CommandLineTools). Verified: `evidence/XRTRACE-VERIFICATION-manager-20261125.md`. The decode glue was since priced with one-command-buffer timing and fused exactly (unit 6, trial 32).

## Update 2026-11-24T08:20Z (final)

- Host scheduling, read-before-build: **enabled_verified**. True lookahead was integrated at `ba43d049`, trial 15.
- Fusion and dispatch reduction of decode glue: **enabled_verified** for the exact cuts integrated at `7a64f9e3` (trial 17,
  −25.6% kernel-launching primitives). A further residual cut was tested and rejected (trial 18: within noise; build cost moved
  up).
- Constant and weight preparation: **tested_rejected** as a standalone lever (the residual cut's norm-weight cache measured
  +0.10 ms encode alone).
- Graph compilation of the full decode step / capture-replay: **blocked**. MLX 0.32.4 exposes no executable capture/replay of a
  stateful decode step, and `mx.compile` scope widening was tested and rejected (T2c, T5). Reopen with a replay API, or with a
  compiled step whose KV publish stays inside without an eager window read.
- Speculative decoding (MTP stage 2): **pending**, out of the window. First item for a successor campaign.
- The campaign ends `stopped_incomplete`. Pending and blocked rows are not saturation claims.

## Update 2026-11-25T09:20Z (Stage-2 outcome, Stage-3 start; seed `0d6d3c06` == runtime of `e02a1307`)

Stage 2 integrated 8 tasks (PLAN "CLOSURE REPORT: Stage 2"); trial 40 ADMITTED 432.18 s. Rows that changed:

| Mechanism | Disposition now | Evidence | Stage-3 action |
|---|---|---|---|
| Workload: speculative decoding (DSpark MTP) | **enabled_verified** — depth 2 default, exact verify (logits/state `array_equal` to sequential decode, token-identical on all six cells) | trials 26 → 40; `native-mtp-exact-verify-a` | `native-mtp-depth-resweep` after the verify cuts |
| Attention backend (decode/verify) | enabled_verified — per-row 2-pass SDPA copy, one threadgroup per (KV head, block) for all rows | trial 36/40; `native-verify-attention-exact-*` | `native-verify-attention-e100k` (≈ 6.75 vs 3.26 ms floor) |
| GEMV backend (verify) | enabled_verified, **not at roof** — exact multirow gemv copies (≈ 37 % of byte roof in the ablation model); tile-major exact expert qmv (≈ 43 %) | trials 26, 28; mst_report e1k (successor draft) | named-kernel attribution first, then `native-verify-expert-fused`, `native-verify-dense-gemv` |
| Fusion (decode glue) | enabled_verified — exact L2 clip, RMSNorm + casts, conv window kernels; bounded at a few % (≈ 1.2 µs GPU per removed launch) | trial 32 | closed for Stage 3 (excluded by the owner's scope) |
| Fusion (prefill glue / MoE combine) | enabled_verified; prefill at 1.40× its floor | trials 30, 34 | closed for Stage 3 (prefill excluded) |
| Host scheduling (verify) | partial — true lookahead on; ≈ 2.0–2.9 ms/cycle host-late GPU idle, mostly in the build window | observer trace 07:21Z; mst_report | `native-verify-build-pipelining` |
| Profiling instruments | named shader time needs a **launch-mode** capture outside the worker seatbelt | `skills/metal-profile-report/references/shader-timeline.md`; timeline-salvage `xctrace-blocker.txt` | capture service (PLAN Stage 3, infra item 4) → `native-s3-kernel-attribution-a` |

Unchanged: compilation rows (decoder-block/full-step scope tested and rejected in Stage 1 with mechanisms on record),
batching / prefix reuse (out_of_scope), weight quantization (tested_rejected as a decode lever), ANE (ceiling below bar).

## Update 2026-11-26T01:25Z (Stage-3 outcome, Stage-4 start; seed `3b7c0bc2` == runtime of `74875921`)

Stage 3 integrated 6 units (PLAN "STAGE 3"); qualification trial 58 ADMITTED 320.91 s (2.19× vs oMLX MTP-off). Rows that
changed:

| Mechanism | Disposition now | Evidence | Stage-4 action |
|---|---|---|---|
| GEMV backend (verify) | enabled_verified — exact BF16-transport loop-mix `gemv_t` (T2), w13 qmv + swiglu in one launch (T7); bf16 multirow gemv 85–100% of the read roof, lm_head at roof; expert w2 ≈ 58% (re-tiling falsified, T7) | trials 43, 54; roofline ladder | re-anchor first (`native-s4-floor-reanchor`); then `native-verify-lmhead-screen` (bytes, exact by certificate) and `native-verify-expert-bandwidth` (per-dispatch cost) |
| Fusion (decode/verify glue) | enabled_verified — glue rounds 1–2 (−961, −192 primitives; ≈ 2.5 µs per removed launch while host-bound); on the GPU-bound cycle a removed short launch is worth ≈ 1 µs (T7) | trials 45/47/54 | closed unless T1's R5 finds a chain clearing ≥ 1.5 µs per removed dispatch (owner bar) |
| Host scheduling (verify) | enabled_verified — split submission (`async_eval` every 4 visits during the build, bit-exact); idle 2.30 → 0.85 ms per cycle | trial 50; roofline ladder | residual idle (0.85 ms) not a lever |
| Speculative decoding (draft cost) | enabled_verified — draft-only q4 lm_head + folded Markov head on the k used rows (T6); draft-layer precision tested_rejected (T8: q4 costs acceptance, BF16 loses at full length) | trials 52, 56/57 | `native-mtp-depth-resweep` (open) |
| Workload: quantization (weights, verify) | tested_rejected as a precision change on the target path; **new exact form pending**: a q4 *screen* whose argmax is certified and rechecked in BF16 is token-identical by construction | PLAN Stage 4 synthesis | `native-verify-lmhead-screen` |
| Attention backend (verify, e100k) | enabled_verified, ≈ 72% of roof at e100k (Stage-3 T1) | `runs/native-s3-kernel-attribution-a/` | `native-verify-attention-e100k` (open) |
| Workload: prefill | unchanged in Stage 3 (TTFT flat ±0.6%); sliding-window `flash_banded` ≈ 22 TFLOP/s vs NAX full-attention ≈ 125 TFLOP/s; prefill glue 3.27 s per e100k request | `planning-drafts/prefill-price-e100k-from-T1.txt` | in scope for Stage 4: `native-prefill-sliding-attention-nax`, `native-prefill-glue-r2` |
| Profiling instruments | capture service with a trusted driver (shader names intermittent, ~1 in 3 captures misses; re-request recovers); native `headroom` tool; **the e1k verify rule table predates T2/T6** (draft class still prices the BF16 lm_head and markov_w1) | PLAN Stage 3 16:35Z; inventory audit 01:15Z | corrected by T1 (`native-s4-floor-reanchor-a`, R2) |

Unchanged: compilation rows (decoder-block/full-step scope tested and rejected with mechanisms on record; a visit-level
megakernel / persistent decode kernel has never been attempted and stays the unpriced structural lever), batching / prefix
reuse (out_of_scope), ANE (ceiling below bar).

## Update 2026-11-26T02:30Z (Stage 4, after T1 and T2)

| Mechanism | Disposition now | Evidence | Next action |
|---|---|---|---|
| Memory residency (wired limit) | **tested_rejected** — `mx.set_wired_limit(recommended)` in the MTP path: −0.011 ms on a 16.6 ms e1k cycle (3 pairs, token-identical) | `runs/native-verify-inproj-stall-a/RESULT.md` (a) | none; reopen only with a residency-bound consumer |
| Host scheduling (split submission N) | enabled_verified at N = 4, now shown at its optimum: N = 3 +0.009 ms, N = 1 +0.050 ms, off +1.876 ms | same, (c) | none |
| Profiling instruments | **coverage defect found:** the Metal shader table records every gemv at its code count but only 24/48 loop-mix and 0/64 attention-norm dispatches per cycle; shader-free in-encoder time is not "idle" without a per-family reconciliation against the code | same, capture re-analysis | price glue from `mx.export_to_dot` censuses, not shader rows (`native-verify-loopmix-chain`) |
| Fusion (decode/verify glue) | glue class re-measured at ≈ 2.4 ms/cycle (was read as 1.41); removed dependent dispatch ≈ 2.7 µs (T1) vs ≈ 1.05 µs for Stage-3 T7's adjacent merges | T1 R3.4/R6d; T2 | `native-verify-loopmix-chain` queued behind the lm_head unit |

## Update 2026-11-26T04:21Z (lm_head screen integrated)

| Mechanism | Disposition now | Evidence | Next action |
|---|---|---|---|
| GEMV backend (verify lm_head) | **enabled_verified** — certified q8 g64 screen of the exact verify argmax (`RUNTIME_V_HEAD_SCREEN`): q8 pass + rigorous bound + threshold select + gathered BF16 recheck in the production reduction order, full-pass fallback; head chain 1092.5 → 510.5 µs; 0 certificate failures on 48,708 checked rows; token-identical | trial 61 (318.12 s), pre-registered R′ = trial 62, tip `a1c8e7af` | the screen supersedes "lm_head at roof" as a closed class |
| Workload: quantization (verify) | q4 as a certifying screen **tested_rejected** (bound ≈ 27 logits on real rows); q8 as a certifying screen enabled (exact) | `runs/native-verify-lmhead-screen-a/RESULT.md` R0 | — |
| Attention backend (verify, e100k) | enabled_verified, full-attention pass 1 at **69%** of the anchor (4.385 ms/cycle) | `planning-drafts/e100k-decode-attribution-3b7c0bc2.txt` | T5 `native-verify-attention-e100k-a` (exact staging) |

## Update 2026-11-26T13:16Z (tip dd4cfdf3, 304.46 s)

| Mechanism | Disposition now | Evidence | Next action |
|---|---|---|---|
| Attention backend (verify, e100k) | enabled_verified — full-attention pass 1 TK = 8 + transpose-reduce on simd_sum's own tree (bit-exact; shuffle-bound, not DRAM-bound) | trial 64 | — |
| GEMV / small kernels (decode, verify) | enabled_verified — permuted loop-mix lanes, attn_res register variant, BF16-transport router (bit-exact) | trial 66 (pre-registered R′ = trial 67) | remaining glue ≈ 730 dispatches × 1.2–2.5 µs |
| Fusion (prefill glue) | enabled_verified — vectorized MoE SwiGLU v4, fused loop-mix tail + rms, vectorized/dedup mix head (bit-exact; written by an agy/gemini-4-neon worker) | trial 69 | — |
| Attention backend (prefill, sliding window) | tested_rejected — exact re-tile ≤ 1.07×; faithful NAX band 2.4× but text-changing and blocked by MTP acceptance/garble on this suite | T6 | owner recalibration or exact tensor-unit route |
| Workload: speculative decoding (depth) | pending — re-sweep on the cheaper verify | tip capture `manager-s4-tip-dd4cfdf3-e1k-2` | T9 `native-mtp-depth-resweep-a` |
| Worker backends | agy (Antigravity CLI via the owner's magpie gateway) usable after two controller fixes (`00d6fcd6`, `e66ef1ed`); gateway capacity (503) and WAF are external risks | T8–T8c | owner-side gateway |
