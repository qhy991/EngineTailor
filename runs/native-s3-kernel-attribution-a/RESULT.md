---
slug: native-s3-kernel-attribution-a
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: suite_request_latency_s
metric_direction: lower
metric_level: L2
metric_after: 427.02
gate_module: enginetailor.models.inkling2.gate_native_judge
precision: mlx_affine_q4_mixed_bf16
recipe_outcomes: none
direction_id: native-s3-kernel-attribution
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: In the e1k verify chain the routed-expert kernels are the largest named class (5.0 ms of 18.4 ms verify GPU, at ~67 % of roof in-chain), but the class excess is dispatch structure, not kernel efficiency (~1,900 dispatches/cycle carry 4.3 ms of in-buffer non-kernel time plus 1.8 ms of glue, and the fp32 loop-message mixing adds 2.1 ms); the replay matched named kernel time while the ablation charged each class its glue and dispatch overhead.
direction_evidence: RESULT.md,runs/native-s3-kernel-attribution-a/attribution.json
summary: Read-only Stage-3 attribution of 0d6d3c06 — judge trial 41 ADMITTED 427.02 s (reference R); e100k named (293,842 shader rows), e1k/e10k by transfer + buffer position (0 shader rows in 3 captures); priced lever ranking written.
---

# native-s3-kernel-attribution-a — named-kernel attribution of the MTP verify cycle (Stage 3, item 1)

## Conclusions (numbers first)

1. **R0 / reference R = judge trial 41, ADMITTED, suite 427.02 s** (−39.32 % vs oMLX MTP-off 703.78 s; semantic PASS,
   0 garbled; TTFT within 2 % on every cell). `gate_native_judge --runtime-worktree .` → **GATE PASS**. Stage-2 trial 40 on
   the byte-identical runtime e02a1307 read 432.18 s (−1.2 %, inside the 1 % A/A + content noise of docs/CALIBRATION.md).
2. **Named coverage.** Only the **e100k** capture recorded shader names: 293,842 rows, covering **99.6 % of command buffers**
   (not the ~63 % sample the skill expected). e1k (2 attempts, with and without the untraced twin) and e10k returned
   **0 shader rows and 0 `gpu-counter-info` rows**, i.e. the shader-profiler session never started; their GPU-interval,
   submission and cycle tables are complete. e1k/e10k classes are therefore **transferred** from e100k's shape-identical
   kernels and checked against **command-buffer positions** (e1k and e10k both pack the verify into exactly 127 buffers per
   cycle, the draft into 9).
3. **Where the e1k verify cycle goes** (untraced 24.09 ms; floor 8.55 ms at the measured 1086 GB/s / 99.1 TFLOP/s):
   GPU busy 20.33 ms = draft 2.03 ms (9 build-window buffers) + verify 18.38 ms (127 buffers); idle 3.74 ms
   (host-late 3.07, submit→start 0.49, queued 0.18). The 18.38 ms verify = **14.13 ms of named(-equivalent) kernels +
   4.26 ms of in-buffer non-kernel time** (≈2.2 µs × ~1,900 dispatch boundaries + ~5 µs lead/tail per buffer;
   e100k measures it directly: 3.91 ms between dispatches + 1.31 ms lead/tail).
4. **In-chain classes, e1k** (named + dispatch-allocated non-kernel time): experts **5.32 ms (67 % of roof)**, glue
   **4.75 ms** (1,347 dispatches/cycle: 1.79 kernel + 2.96 overhead), bf16 dense gemv 3.71 ms (74 %), fp32 loop-message mixing
   2.14 ms, attn_res 0.86 ms, attention 0.82 ms, lm_head 0.84 ms by position (1.10 TB/s, at roof), draft 2.03 ms (60 %).
5. **Instrument disagreement resolved.** The **replay measured kernel time correctly** (bf16 multirow gemv: replay 1.86 ms
   vs named 1.77 ms; attention 0.84 vs 0.63; experts 6.37 on the pre-dedup path vs 5.00 today). The **ablation
   charges each class its kernels plus the glue and dispatch overhead deleted with it** (experts 9.24, dense 8.30): its
   deltas add up to in-chain GPU busy (that part was right) but each class is over-attributed by 3–5 ms. Expert and bf16 dense
   kernels are **not** inefficient at M = 3 rows: nvfp4 w13 at 84 %, mxfp8 84–93 %, w2 59 %, in_proj/q_proj ≈100 %,
   o_proj 85 % of the measured roof. The excess is in **many short dispatches (+glue)**, **fp32 loop-message mixing**
   (`gemv_t_float32` ×48/cycle at ≲12 % of roof) and the **9-row loop-pass in_proj on MLX `gemv_wide_bfloat16_nv3`**
   (69.8 µs vs 36.0 µs for `et_inkling2_multirow_gemv` on the same weight).
6. **Priced ranking (suite seconds over all six R0 cells, upper bound at 100 % / realistic at 60 % of roof; not additive):**
   dispatch overhead + glue **103 / 52 s** (discovered) · dense family 58 / 32 s, of which loop-message mixing **38 / 36 s** ·
   pipelining the idle **52 / 31 s** · expert path fused per visit **26 / 0 s** · verify attention 16 / 4.5 s (e100k 1.87 ms/cycle
   at 100 %, 0 at 60 %) · MTP depth 3 ≈ **−1 s** (forecast). Suite decode is 372.7 s of the 427.0 s.

Verdict **STOP** (read-only diagnostic, archive_only). Nothing was changed; HEAD = dispatch base 0d6d3c06.

## R0 — reference trial (judge receipt `native-s3-kernel-attribution-a-full-1`)

Trial **41**, `ADMITTED`, reason "suite -39.32%; semantic PASS (gate=ABORTED control=ABORTED, recorded)", candidate
0d6d3c061163bfa44516f7d81db36543137eabda, full tier, 3 repeats, max RSS 42.58 GB, finished 2026-11-25T10:02:35Z.
The judge reports `mtp_accept: null`; the accept rate below comes from the captures (first 256 / 192 / 128 decode tokens,
untraced twin): e1k 1.846 tokens/cycle (accept hist 60/37/39), e10k 1.731 (53/31/24), e100k 2.000 (21/20/21).

| cell | TTFT s | TPOT ms | request latency s | decode s | TTFT samples |
|---|---|---|---|---|---|
| e1k/o1024 | 0.258 | 13.44 | 14.01 | 13.75 | 0.243, 0.258, 0.260 |
| e10k/o1024 | 1.976 | 14.03 | 16.33 | 14.35 | 1.993, 1.975, 1.976 |
| e100k/o1024 | 24.891 | 16.30 | 41.60 | 16.71 | 25.012, 24.891, 24.869 |
| e1k/o8192 | 0.275 | 13.00 | 106.77 | 106.50 | 0.273, 0.275, 0.276 |
| e10k/o8192 | 1.994 | 11.88 | 99.33 | 97.33 | 1.994, 1.992, 1.997 |
| e100k/o8192 | 24.944 | 15.14 | 148.99 | 124.04 | 24.944, 24.885, 24.946 |

## R1 — captures (metal_capture_service), overhead and coverage

| request id | cells | untraced twin | status | shader rows | counter-info rows | GPU intervals | traced vs untraced cycle (mean) | memory |
|---|---|---|---|---|---|---|---|---|
| native-s3-kernel-attribution-a-e1k-1 | e1k, 256 tok, limit 240 s | on | done/ok | **0** | 0 | 32,273 | 24.72 vs 24.09 ms (+2.6 %) | min free 28.0 / 31.7 GB, swap +0 |
| native-s3-kernel-attribution-a-e1k-2 | e1k, 256 tok, limit 240 s | **off** (diagnostic: is the twin's exit the cause? → no) | done/ok | **0** | 0 | 35,428 | traced only (paired with e1k-1's twin, same tokens sha 4fc07771) | — |
| native-s3-kernel-attribution-a-e100k-1 | e100k, 128 tok, limit 420 s | on | done/ok | **293,842** | 1 | 142,963 | 31.33 vs 28.88 ms (+8.5 %) | traced **min free 0.05 GB**, swap +0.0 |
| native-s3-kernel-attribution-a-e10k-1 | e10k, 192 tok, limit 300 s | on | done/ok | **0** | 0 | 63,242 | 26.36 vs 24.58 ms (+7.3 %) | min free 22.8 / 25.3 GB, swap +0 |

- Tokens are identical between each traced phase and its untraced twin (sha 4fc07771 / 9cba51da / 4793b2c9), so the traced
  run did the same work. Keep/reject numbers in this report use untraced cycles; traced cycles are used only for
  attribution.
- e1k failed twice → per TASK §1 no third e1k capture; e1k named classes fall back to transfer (below). The pattern
  (names in the manager's 3-s probe and in the e100k run, none in e1k ×2 / e10k, `gpu-counter-info` empty exactly when the
  shader table is empty) says the profiler session did not start in those launches. The cause is unknown; for the service
  owner: the only named model run was the one whose first ~25 s were prefill.
- e100k coverage: 99.6 % of command-buffer time carries ≥1 shader row; rows fill 77.7 % of covered buffer time. Calibration on
  buffers holding exactly one kernel: the 556 µs full-attention kernel sits in a 597 µs buffer (fill 0.93); 8 µs kernels in
  ~14 µs buffers; 1.2 µs copies in 3.2 µs buffers. So the non-kernel 22 % is a per-dispatch fixed cost (≈2–6 µs) plus
  ~7 % ramp on large kernels. "Sample Duration" also under-covers single large kernels by 7–11 % (lm_head: 751 µs named vs an
  842 µs single-kernel buffer at e1k), which is why lm_head reads >100 % of roof below.
- **Reconcile factors** (verify GPU busy ÷ named kernel time): e100k ×1.280 (measured), e1k ×1.301, e10k ×1.347
  (residuals). The non-kernel time is allocated to classes **by dispatch count**; the proportional alternative (the headroom
  tool's default) would put e1k experts at 6.5 ms and glue at 2.3 ms; the ranking keeps its order under both.
- **Position mapping validated:** at e10k vs e1k, exactly 8 of 127 verify positions (12, 24, 37, 56, 74, 92, 110, 122) grow
  (+0.045 ms each = +0.363 ms; every other position −0.056 ms total) = the 8 full-attention visits; 37.6 MB more K+V per visit in
  45 µs ≈ 835 GB/s, consistent with the named e100k full-attention kernel (767 GB/s). Verify positions 40–111 form 24
  triples (0.215 / 0.175 / 0.049 ms) = the 24 loop-core pass-2/3 visits that carry the message bank
  (`bank if loop_pass else None`, vendor/model_impl.py:1755); message-free visits are pairs (≈0.21 / 0.05 ms). Position 125
  (0.842 ms) is the target lm_head; draft position 5 (0.856 ms) the draft's lm_head read.

## R2 — attribution tables per cell

Sources per column: **named** = shader timeline (e100k) or its transfer (e1k/e10k, stated per table); **dispatches** =
named rows/cycle ÷ coverage (e100k); **+ non-kernel** = in-buffer non-kernel time (e100k measured; e1k/e10k residual of
position-measured verify GPU), allocated by dispatch count; **floor** = `headroom workmodel` from the capture's
`inventory.json` and measured rates (e1k 1086.3 GB/s / 99.1 TFLOP/s; e10k 1081.7 / 101.4; e100k 1057.0 / 100.4 — vs
timeline-salvage's 1080.5 / 110.8), with the e1k rule table and derived e10k/e100k copies (`rules-e10k.json`,
`rules-e100k.json`: expert share 0.6743 from price-verify e100k / e10k interpolated 0.686, KV at mid-request context);
`dense` floor = every non-expert layer parameter, so compare it with dense + loop_mix_f32 + attn_res; **ablation** = e1k
one-command-buffer ablation at e02a1307 (`ablate1cb-e1k.json`), e100k serialized ablation pre-units-6-8 (s2u4
price-verify); **replay** = s2u4 price-verify, pre-units-6-8 (dense includes the router gemv).

### e1k verify cycle — transfer (e100k named, shape-identical; experts x0.6976/0.6743; attention = sliding named + full scaled to ctx 1152)

verify GPU 18.38 ms/cycle (position: buffers committed after encode start) = named 14.13 + in-buffer non-kernel 4.26 (residual; factor x1.301); draft GPU 2.03 ms (build-window buffers; named-equivalent 1.49 + 0.54)

| class | named ms/cyc | dispatches/cyc | + non-kernel (by dispatch) | in-chain ms | floor ms (work model) | share of roof | ablation ms | replay ms |
|---|---|---|---|---|---|---|---|---|
| experts | 5.00 | 144.5 | 0.32 | 5.32 | 3.55 | 0.67 | 9.23 | 6.37 |
| dense | 3.37 | 152.3 | 0.33 | 3.71 | 2.75 | 0.74 | 8.30 | 2.10 |
| loop_mix_f32 | 1.95 | 89.5 | 0.20 | 2.14 | — | — | — | — |
| attention | 0.63 | 85.7 | 0.19 | 0.82 | 0.19 | 0.23 | 1.86 | 0.84 |
| lm_head | 0.79 | 1.1 | 0.00 | 0.79 | 0.85 | 1.08 | 0.99 | 0.99 |
| attn_res | 0.60 | 120.2 | 0.26 | 0.86 | — | — | — | — |
| glue | 1.79 | 1346.7 | 2.96 | 4.75 | — | — | — | — |
| draft | 1.49 | 70.9 | 0.54 | 2.03 | 1.21 | 0.60 | 2.66 | 2.34 |

### e10k verify cycle — transfer as e1k; attention = e1k + measured delta of the 8 full-attention positions

verify GPU 19.52 ms/cycle (position: buffers committed after encode start) = named 14.49 + in-buffer non-kernel 5.03 (residual; factor x1.347); draft GPU 2.09 ms (build-window buffers; named-equivalent 1.49 + 0.60)

| class | named ms/cyc | dispatches/cyc | + non-kernel (by dispatch) | in-chain ms | floor ms (work model) | share of roof | ablation ms | replay ms |
|---|---|---|---|---|---|---|---|---|
| experts | 5.00 | 144.5 | 0.37 | 5.38 | 3.50 | 0.65 | — | — |
| dense | 3.37 | 152.3 | 0.39 | 3.77 | 2.76 | 0.73 | — | — |
| loop_mix_f32 | 1.95 | 89.5 | 0.23 | 2.18 | — | — | — | — |
| attention | 0.99 | 85.7 | 0.22 | 1.21 | 0.47 | 0.39 | — | — |
| lm_head | 0.79 | 1.1 | 0.00 | 0.79 | 0.86 | 1.08 | — | — |
| attn_res | 0.60 | 120.2 | 0.31 | 0.91 | — | — | — | — |
| glue | 1.79 | 1346.7 | 3.49 | 5.28 | — | — | — | — |
| draft | 1.49 | 70.9 | 0.60 | 2.09 | 1.22 | 0.58 | — | — |

### e100k verify cycle — named (shader timeline, 99.6 % of buffers)

verify GPU 23.43 ms/cycle (position: buffers committed after encode start) = named 18.30 + in-buffer non-kernel 5.22 (residual; factor x1.280); draft GPU 2.01 ms (build-window buffers; named-equivalent 1.49 + 0.52)

| class | named ms/cyc | dispatches/cyc | + non-kernel (by dispatch) | in-chain ms | floor ms (work model) | share of roof | ablation ms | replay ms |
|---|---|---|---|---|---|---|---|---|
| experts | 4.83 | 144.5 | 0.39 | 5.22 | 3.52 | 0.67 | 10.51 | 6.38 |
| dense | 3.37 | 152.3 | 0.41 | 3.78 | 2.82 | 0.75 | 19.74 | 1.92 |
| loop_mix_f32 | 1.95 | 89.5 | 0.24 | 2.19 | — | — | — | — |
| attention | 4.97 | 85.7 | 0.23 | 5.20 | 3.33 | 0.64 | 13.76 | 10.69 |
| lm_head | 0.79 | 1.1 | 0.00 | 0.79 | 0.88 | 1.11 | -3.23 | 1.00 |
| attn_res | 0.60 | 120.2 | 0.32 | 0.92 | — | — | — | — |
| glue | 1.79 | 1346.7 | 3.62 | 5.42 | — | — | — | — |
| draft | 1.49 | 70.9 | 0.52 | 2.01 | 1.24 | 0.62 | 2.35 | 2.35 |

### Top 15 kernels, e100k steady cycles (named; ms/cycle exclusive; roof = 1057 GB/s measured in that run)

| # | kernel | class | ms/cyc | dispatch/cyc | mean us | bytes/dispatch | GB/s | % roof |
|---|---|---|---|---|---|---|---|---|
| 1 | `custom_kernel_et_inkling2_xattn_pass1_rows__bfloat16_t_128_24_3_3_1024_0` | attention | 4.459 | 8.2 | 547.1 | 419.7 MB (full-attention K+V at ctx 102464) | 767 | 72 |
| 2 | `custom_kernel_et_inkling2_gather_qmv_tile__bfloat16_t_4_16_2304_2304_3_8` | experts | 2.385 | 44.2 | 54.1 | 48.3 MB (nvfp4 w13 x unique experts/visit (16.18)) | 894 | 84 |
| 3 | `gemv_t_float32_bm1_bn2_sm8_sn4_tm4_tn4_nc1_axpby0` | loop_mix_f32 | 1.761 | 48.2 | 36.5 | 4.7 MB (loop_down/loop_gain_forget f32, mean of [:3]/[3:] halves ~ inferred) | 129 | 12 |
| 4 | `custom_kernel_et_inkling2_gather_qmv_tile__bfloat16_t_4_16_1152_2304_3_8` | experts | 1.705 | 44.1 | 38.7 | 24.2 MB (nvfp4 w2 x 16.18) | 625 | 59 |
| 5 | `gemv_wide_bfloat16_nv3_kl32_nc0_axpby0` | dense | 1.402 | 20.1 | 69.8 | 39.6 MB (attn.in_proj bf16 (loop passes 2-3, 9 rows) - inferred role) | 568 | 54 |
| 6 | `gemv_wide_bfloat16_nv4_kl16_nc0_axpby0` | draft | 0.811 | 1.0 | 798.3 | 926.3 MB (draft lm_head bf16 (shared weight)) | 1160 | 110 |
| 7 | `custom_kernel_et_inkling2_multirow_gemv__bfloat16_t_3_2304_201024_8_1_1_` | lm_head | 0.789 | 1.1 | 750.7 | 926.3 MB (lm_head bf16) | 1234 | 117 |
| 8 | `custom_kernel_et_inkling2_multirow_gemv__bfloat16_t_3_3072_2304_4_1_1_32` | dense | 0.757 | 47.9 | 15.8 | 14.2 MB (attn.o_proj bf16) | 896 | 85 |
| 9 | `custom_kernel_et_inkling2_multirow_gemv__bfloat16_t_3_2304_8600_8_1_1_32` | dense | 0.723 | 20.1 | 36.0 | 39.6 MB (attn.in_proj bf16) | 1100 | 104 |
| 10 | `custom_kernel_et_inkling2_gather_qmv_tile__bfloat16_t_8_32_2304_2304_3_8` | experts | 0.363 | 4.0 | 90.4 | 88.6 MB (mxfp8 w13 x 16.18) | 979 | 93 |
| 11 | `custom_kernel_et_inkling2_xattn_pass1_rows__bfloat16_t_128_24_3_3_1024_1` | attention | 0.331 | 40.2 | 8.2 | 4.2 MB (sliding K+V, window 1024) | 509 | 48 |
| 12 | `custom_kernel_et_inkling2_multirow_gemv__bfloat16_t_3_2304_6552_8_1_1_32` | dense | 0.221 | 8.0 | 28.1 | 30.2 MB (attn.q_proj bf16 (full layers)) | 1076 | 102 |
| 13 | `custom_kernel_et_inkling2_gather_qmv_tile__bfloat16_t_8_32_1152_2304_3_8` | experts | 0.200 | 4.0 | 49.7 | 44.3 MB (mxfp8 w2 x 16.18) | 891 | 84 |
| 14 | `steel_gemm_fused_nax_nn_bfloat16_bfloat16_bm128_bn64_bk512_wm4_wn2_has_b` | dense | 0.196 | 48.2 | 4.9 | — | — | — |
| 15 | `custom_kernel_omlx_inkling2_route_topk__128_8_float_float_floatc_uint32_` | experts | 0.181 | 48.2 | 3.8 | — | — | — |

### Idle per cycle (untraced-adjusted, headroom report waterfall)

| cell | untraced cycle ms | host late | submit→start | queued stall | total idle | trace overhead |
|---|---|---|---|---|---|---|
| e1k | 24.09 | 3.07 | 0.49 | 0.18 | 3.74 | +0.63 ms (+2.6 %) |
| e10k | 24.58 | 2.13 | 0.63 | 0.78 | 3.54 | +1.78 ms (+7.3 %) |
| e100k | 28.88 | 2.08 | 0.85 | 0.54 | 3.48 | +2.46 ms (+8.5 %) |


Verdict on each disagreement (e1k unless stated):

| class | ablation | replay | trace (in-chain) | which instrument was closer, and why |
|---|---|---|---|---|
| experts | 9.24 | 6.37 | 5.00 named-eq + 0.32 = 5.32 | **replay** (and today's kernels are faster: the dedup tile kernel landed after s2u4). The ablation also deletes the swiglu/scale/combine glue and ~1/10 of the dispatch overhead that hang off the expert path. |
| dense gemv | 8.30 | 2.10 (1.86 + router) | bf16 3.37 + 0.33; + fp32 mixing 2.14 + attn_res 0.86 | **replay** for the bf16 multirow kernels (1.86 vs 1.77 named). The ablation's 8.30 ≈ the whole dense family (6.7) + glue it feeds; zeroing "dense" removes the fp32 loop-message gemvs and attn_res too. |
| attention | 1.86 | 0.84 | 0.63 + 0.19 = 0.82 | **replay**. At e100k the pre-unit replay (10.69) and serialized ablation (13.76) are stale; the named in-chain attention is 5.20 ms (full-attention kernel 767 GB/s, 72 % of roof). |
| lm_head | n/a (negative) | 0.99 | 0.842 (position) | trace; at roof. |
| draft | 2.66 | 2.34 | 2.03 (position, both cells) | trace; both prior instruments ran the draft alone and over-count by 0.3–0.6 ms. |

So in-chain time per kernel is **not** low-bandwidth kernels at M = 3 (the hypothesis behind "experts 43 % / dense 37 % of
roof"). The kernels run near bandwidth; the extra is **many short dispatches** (~1,900 per verify cycle, ~2.2 µs each),
~1,350 glue dispatches (1.3 µs median kernels), the fp32 loop-message gemvs and one slow MLX gemv path. The ablation was
closer on the **total** (its deltas sum to in-chain busy); the replay was closer on **each kernel**. Neither saw the
non-kernel time inside buffers. The 07:21Z attach-mode trace could not see it either: its "<2 µs gaps = 0.4 % of wall" are
gaps *between* buffers, while this 4.3–5.2 ms/cycle lies *inside* buffers and counts as GPU busy.

## R3 — ranking for the Stage-3 units

Suite seconds = Σ over the six R0 cells of decode_s(cell) × lever_ms(cell) ÷ untraced cycle(cell), with e1k, e10k and
e100k all measured (e10k by transfer + position). Levers overlap (the non-kernel time is inside each class's in-chain
number and also in the dispatch lever), so the rows are **not additive**; the cycle's whole excess over the floor is
15.5 ms (e1k).

### R3 ranking (recoverable ms/cycle at 100 % / 60 % of roof → suite seconds over all six R0 cells)

| lever | e1k | e10k | e100k | suite s @100 % | suite s @60 % | note |
|---|---|---|---|---|---|---|
| expert path fused per visit | 1.77 / 0.00 | 1.88 / 0.00 | 1.71 / 0.00 | 25.7 | 0.0 | in-chain expert kernels + their dispatch overhead vs the expert byte floor; already ~67 % of roof |
| dense multirow gemv family (dense + loop_mix_f32 + attn_res) | 3.96 / 2.13 | 4.09 / 2.25 | 4.07 / 2.19 | 58.2 | 31.5 | vs the work-model dense floor; includes the loop-pass items below |
|   of which: loop-message mixing (f32 gemv + 9-row in_proj on gemv_wide) | 2.61 / 2.47 | 2.65 / 2.51 | 2.65 / 2.51 | 38.0 | 36.0 | f32 gemv family (loop_down/loop_gain_forget mixing; roles inferred) at <=12 % of roof + gemv_wide 69.8 us vs multirow 36.0 us |
| pipelining the build window (all GPU idle) | 3.74 / 2.24 | 3.54 / 2.12 | 3.48 / 2.09 | 51.7 | 31.0 | untraced-adjusted idle per cycle (host late + submit->start + queued); 60 % column = hide 60 % |
| verify attention | 0.63 / 0.50 | 0.74 / 0.43 | 1.87 / 0.00 | 15.6 | 4.5 | e10k from the 8 full-attention positions (measured) |
| dispatch overhead + glue (discovered) | 6.58 / 3.29 | 7.42 / 3.71 | 7.53 / 3.77 | 103.3 | 51.6 | in-buffer non-kernel time + glue kernels; 60 % column = halve both |
| MTP depth 3 (forecast, not measured) | tpc 1.846→1.993, Δcycle +1.93 ms, rate -0.1 % | tpc 1.731→1.828, +1.98 ms, -2.3 % | tpc 2.000→2.173, +2.16 ms, +1.1 % | -1.1 (forecast) | — | p(3rd draft accepted given first two) = measured p(2nd given 1st); unique experts at 4 rows 21.05 (+4.3 over 3 rows, the 2->3 increment); dense +0.2 ms, glue +0.1 ms; e1k attention +33 %, e100k +10 % (bandwidth-bound KV read shared by rows) |


Falsifier each unit should start with:

- **Expert path fused per visit** (route→w13→act→w2→combine): at 60 % of roof there is nothing left (in-chain 5.32 ms vs
  floor/0.6 = 5.91 ms); only the ~0.3 ms of dispatch overhead and the expert-side glue are reachable. Start by measuring the
  per-visit expert chain in-chain with the shader timeline; stop if a fused replay at L = 3 is not < 0.09 ms/visit (vs
  ≈0.11 today, floor 0.074).
- **Dense multirow gemv:** the bf16 multirow kernels are at 85–100 % of roof; the reachable part is (a) the 20/cycle
  `gemv_wide_bfloat16_nv3` (loop passes 2–3, in_proj over 3 distinct mixed inputs; role inferred from count, shape and the
  `x3` code path in `_pre`): send it to `et_inkling2_multirow_gemv` (36 µs) → ≈0.68 ms/cycle; falsifier: named time per
  call must drop below 45 µs with identical outputs. (b) The fp32 family (`gemv_t_float32` ×48 + ×24, the f32 steel_gemm
  and the f32 router multirow; roles inferred): 1.95 ms named, floor ≈0.27 ms; falsifier: a fused/bf16-weight mixing kernel
  must reach ≤ 0.6 ms named. Numerics change if the f32 weights are narrowed, so acceptance needs the judge's semantic arm.
- **Pipelining the build window:** 3.5–3.7 ms/cycle idle (e1k: build window 4.25 ms traced with 2.0 ms GPU busy; the
  first verify kernel starts 1.2 ms after encode begins; 0.4 ms host phase). Falsifier: overlapping the draft build/encode
  with the previous verify must cut trace idle per cycle by ≥ 1.5 ms at identical tokens (the observer's one-buffer test
  showed bigger buffers make it worse).
- **Verify attention:** e100k only (1.87 ms/cycle at 100 %, 0 at 60 %: the full-attention pass at 767 GB/s is 72 % of roof);
  e1k/e10k ≈ 0.5–0.75 ms/cycle, mostly sliding-window dispatch overhead. Falsifier: a pass-1 variant must exceed 950 GB/s
  on the 420 MB e100k KV read.
- **MTP depth 3:** forecast −0.1 % / −2.3 % / +1.1 % decode rate (e1k / e10k / e100k), suite ≈ −1 s, under the stated
  assumptions (p(3rd accepted given first two) = measured p(2nd given 1st) = 0.51 / 0.44 / 0.51; +4.3 unique experts per visit at
  4 rows). Falsifier: one depth-3 capture's accept histogram and untraced cycle; reopen only if the measured conditional
  acceptance at position 3 is ≥ 0.65. Check `draft.depth` first (it caps `mtp_depth`).
- **Discovered — dispatch overhead + glue:** 6.6–7.5 ms/cycle upper bound (in-buffer non-kernel 4.3–5.2 + glue kernels
  1.8). Falsifier for any fusion unit: the in-buffer non-kernel time must fall in proportion to the dispatches removed
  (≈2.2 µs each); a unit that removes N dispatches/cycle and does not save ≥ 1.5 µs × N is not hitting this bucket.
  Reported as a new idea for the manager; not self-dispatched.

## Method, inputs and hashes

- Commands: judge `inkling2_judge_service.py --engine native request --id native-s3-kernel-attribution-a-full-1 --candidate
  0d6d3c06… --tier full`; captures as listed in R1; `python3 -m enginetailor headroom workmodel|report` (control checkout,
  headroom sha 4b51a599…, driver sha e67a6eda…); task scripts under `runs/native-s3-kernel-attribution-a/scripts/`
  (`attrib.py` per-name × host-phase shader time with per-phase coverage, `cbpos.py` command-buffer position/role,
  `gaps.py` in-buffer non-kernel split, `fill.py` single-kernel calibration, `assemble.py` → `attribution.json`,
  `tables.py` → `tables.md`). All analysis is CPU-only on exported tables; no model process and no xctrace of my own.
- Service results used (`/tmp/enginetailor-metal-capture-501/results/<id>/SHA256SUMS`, sha256 of that file):
  e1k-1 232347fe62af1efec1e12044d0b41bd1877e9074cf753ff952f5711def1d1b43; e1k-2
  5c006a7a0ec9adc4b3a20fdebfb81f850f3a33d4adc8e24ce46395d28e0a9c71; e100k-1
  7a32278f02a6216258c7e3c92a7eaa1f6e83fac81e0ead62b8e6dc10c362fb3d; e10k-1
  6d22aaabe7e8e0b93e22c24913a50fb0dbc16dafed8b33cf477f572b831daa21. Copies of the small files are in
  `runs/native-s3-kernel-attribution-a/cap-*/`; the `.trace` bundles stay in
  `~/Research/inkling2-native-external-evidence/captures/<id>/capture/` (not copied).
- Judge evidence: `r0/receipt.json` 3a94fda8bd187ca3d018594952c1848eeee4f6d66fec4e47b5684fd93892d20a, `r0/e2e.json`
  76ed9456ab22aac3f95b2e4e300ee17d83d2d1b1cf54e00f342ec630133ed78b (copied from the trial directory),
  `r0/gate_native_judge.txt` (GATE PASS).
- Run files: attribution.json 2f4c86549452abf43f6ab4482da68ac4c195c6ae97bee1dff80e65368aaf186e; tables.md
  c521d52d2be376776a5798ccd36273d8070ce1ede6b827219baac3b6420c8497; e1k.html a1e0b72e…, e10k.html 98c8dd05…, e100k.html
  5ff71d9c… (zh headroom reports; e1k/e10k class times are labelled ablation/position because they have no names);
  attrib-e100k.json 67f6c5dd…; cbpos-e1k-1.json 05bad0a2…; cbpos-e10k-1.json 37d078ff…; cbpos-e100k-1.json 72e6a022…;
  gaps-e100k.json 2e7c5644…; fill-e100k.json 5af5a8d0…; work-e1k.json d2ff5995…; work-e10k.json (rebuilt with the e10k rates);
  work-e100k.json 070823db…; priors.json 1b839ae0… (ablation/replay values with their sources).
- Smoke: `python -m enginetailor.smoke` under the shared Python 3.9 venv shows the base's known environment-only import
  failures (torch / tomllib / itertools.pairwise; same set prior inkling2 workers recorded); the lane smoke
  `python -m enginetailor.models.inkling2.smoke` → SMOKE PASS (`r0/smoke.txt`, `r0/lane-smoke.txt`). No source was edited.
- Skills read: enginetailor-profiling, metal-profile-report (+ references/headroom-report.md, shader-timeline.md),
  enginetailor-measurement-design (+ references/metal.md). Metal KernelWiki pages consulted (hypotheses only): `gemm-moe`,
  `msl-gemv`, `msl-quantized-gemv`, `measurement`. No recipe ids were assigned (recipe_outcomes: none); CUDA MoE recipes
  in recipes/INDEX.md are not applicable to this backend.

## What is unknown

- **No e1k/e10k shader names.** Their class times assume the e100k kernels behave the same at e1k/e10k (same shapes,
  experts scaled by distinct-expert share). Support: identical 127/9 buffer packing at e1k and e10k, identical draft GPU
  time (2.01–2.09 ms at all three cells), and only the 8 full-attention positions moving between e1k and e10k. e1k
  attention (0.63 ms) is modelled (sliding named + full scaled by KV bytes), not measured by name.
- The **dispatch-count allocation** of non-kernel time is an assumption; per-dispatch cost varies (2–6 µs).
- **Sample Duration under-coverage** of large kernels (7–11 %) inflates their % of roof; lm_head is at roof by position.
- **Role inference** for `gemv_wide_bfloat16_nv3` (loop-pass in_proj) and the fp32 gemv family (loop mixing / router)
  comes from counts, shapes, dtype and code paths, not from labels.
- e100k traced run hit **0.05 GB min free** (swap +0) and +8.5 % trace overhead; its named durations could be slightly
  inflated. Draft time is the same at e1k (no profiler) and e100k (profiler), which argues against a large effect.
- Suite projection applies the first 128–256 decode tokens' cycle composition to the 1024/8192-token cells (o8192
  contexts grow by up to 8 k tokens; attention and acceptance drift).
- Prior ablation/replay columns are from older commits (e02a1307 one-buffer ablation; pre-units-6-8 s2u4 replay/serialized).
- Why the shader profiler started in only 1 of 4 model captures.

## Self-check (TASK §5)

- [x] R0 receipt read; trial 41, ADMITTED, six cells in RESULT.
- [x] Every R2 number names its source (named / transfer / position / residual / work model / ablation / replay).
- [x] Coverage (99.6 % of buffers, 77.7 % fill; e1k/e10k 0 rows) and reconcile factors (×1.280 / ×1.301 / ×1.347) stated.
- [x] `git status --porcelain --untracked-files=no` empty; HEAD == dispatch base 0d6d3c06 (no commits).
- [x] No `.trace` and no file > 50 MiB under `runs/` (run dir 3.3 MB).
- [x] `regressions: none` (read-only).

TASK-DONE native-s3-kernel-attribution-a
