---
slug: native-verify-glue-fusion-exact-a
verdict: WIN
gate: PASS
default_on: true
win_bar_met: true
strategic_merge: false
regressions: none
metric_name: suite_request_latency_s
metric_before: 398.11
metric_after: 360.95
metric_direction: lower
sla_target:
metric_level: L2
cell:
gate_module: enginetailor.models.inkling2.gate_native_judge
precision: mlx_affine_q4_mixed_bf16
fp8_baseline_attr:
candidate_commit: 76b1accb6f5ca4c86f5dd07413b09e00fbe0de94
judge_trials: "fast 44 SCREENED 63.47 s; full 45 ADMITTED 360.95 s"
recipe_outcomes: none
direction_id: native-verify-dispatch-overhead
direction_outcome: TESTED_WIN
direction_reason_code: MEASURED_WIN
direction_reason: "In production packing each removed exact-verify dispatch is worth 2.4-2.6 us (1.77 us in one command buffer); four bit-exact rungs (views for Gather copies, fused MoE epilogue, one launch per short conv, folded loop-message head and router cast) cut the depth-2 verify from 2844 to 1883 primitives with decode and verify outputs array_equal, every paired e1k pair positive, and full judge trial 45 ADMITTED at 360.95 s vs R 398.11 s (-9.33 %)."
direction_evidence: RESULT.md,runs/native-verify-glue-fusion-exact-a/r0/price.json
direction_reopen_trigger:
summary: "Four exact glue rungs on decode + exact verify (RUNTIME_G_VIEWS/MOE/CONVF/FOLD, default on), 2844 -> 1883 primitives per verify; token-identical to base on six full-length judge cells and gate x128 (MTP on == off); full judge trial 45 ADMITTED 360.95 s vs R 398.11 s (-9.33 %, WIN bar 378.20 s met), every cell TTFT <= 1.02 R and TPOT <= R."
---

# native-verify-glue-fusion-exact-a: fewer, fused dispatches in the exact verify cycle (Stage 3, unit 3)

## Conclusions (numbers first)

1. **WIN.** The candidate is `76b1accb6f5ca4c86f5dd07413b09e00fbe0de94`. It is four rung commits on base `e90c4137`:
   R1 `4ffe1c05`, R2 `3e0b192f`, R3 `915f6ebf` and R4 `76b1accb`.
   - **Full judge trial 45: ADMITTED, 360.95 s.** That is −37.16 s (−9.33 %) against R (trial 43, 398.11 s) and below
     the 378.20 s WIN bar. It is −48.71 % against the oMLX MTP-off baseline (703.78 s).
   - Semantic PASS, 0 garbled, max RSS 42.64 GB.
   - **The integration rule holds in all six cells.** Decode time per output token (TPOT) is −9.4..−12.3 % in every
     cell. Time to first token (TTFT) is within ±0.6 % of R.
2. **Dispatch price (R0).** One extra dispatch inside a real exact verify costs **2.56 µs** of cycle time in production
   packing (median of 5 pairs, 1,152 extra dispatches per cycle) and **1.77 µs** of GPU in one command buffer. The R0
   falsifier did not fire.
3. **Dispatches removed.** The depth-2 exact verify went **2844 → 1883** kernel-launching primitives (−961, −33.8 %).
   Each rung saved 2.4–4.2 µs of paired e1k cycle time per removed dispatch. The bar was 1.5 µs.
4. **Exactness.**
   - Every rung is `array_equal` per call: R2 1344/1344, R3 and R4 2688/2688 each.
   - Logits, taps, KV rows and conv-state rows are `array_equal` over 26 verify cycles and 36 decode steps per rung.
   - The final HEAD is token-identical to base on all six judge cells at full length and on the gate prompts ×128,
     with MTP on equal to MTP off.
5. **Gate.** `gate_native_judge --runtime-worktree .` prints
   `GATE PASS: native judge trial 45 ADMITTED 76b1accb… at full tier: suite 360.95 s (-48.71% vs oMLX MTP-off),
   semantic PASS, 0 garbled (1 admitted full trial(s), none contrary)` (`runs/native-verify-glue-fusion-exact-a/judge/gate.txt`).

Kill switches: `vendor/model_impl.py`
- `RUNTIME_G_VIEWS` (R1), `RUNTIME_G_MOE` (R2), `RUNTIME_G_CONVF` (R3) and `RUNTIME_G_FOLD` (R4). All default ON.
- `set_glue_views`, `set_glue_moe`, `set_glue_convf` and `set_glue_fold` flip a switch and drop the compiled traces.
- Each switch's VERDICT docstring sits next to it.

Host: M5 Ultra (Mac17,15), 80 GPU cores, 96 GB. Engine interpreter: oMLX 0.8.2's bundled CPython 3.11 with MLX 0.32.4.
Nothing was installed. Every model process of my own ran under
`lock_run.py --lock /tmp/enginetailor-metal.lock` (wrapper `runs/native-verify-glue-fusion-exact-a/r0/run.sh`).
No judge request was wrapped in `lock_run`.

## Contract resolution

`.task-contract.json` has no warnings. I took the target, the benchmark (judge `full` tier, 3 repeats, median per
cell, `suite_request_latency_s` lower), the gate and the win bar from the contract as written. There were no
ambiguities. Time:
- dispatched 12:19:58Z;
- first rung committed 12:43Z (dispatch + 23 min; the limit was + 180);
- full trial requested 13:31:04Z (dispatch + 71 min; the limit was + 240);
- full trial finished 13:53:44Z.

Nothing was committed after the full trial.

**Smoke.**
- The lane smoke (`python -m enginetailor.models.inkling2.smoke`) prints `SMOKE PASS` before and after every edit.
- The global `python -m enginetailor.smoke` exits 1 at its import step, both before any edit
  (`runs/native-verify-glue-fusion-exact-a/smoke-t1.log`) and at the end (`final-smoke.log`).
- The failures are environment-only, the same as in unit 2: 106 × `No module named 'torch'`, plus `itertools.pairwise`
  and `tomllib` (the shared venv's Python is older than those modules need).
- The venv is immutable for workers, so I installed nothing. The manager should repair and re-freeze it.

## R0: census and price (base e90c4137)

**Census** (`r0/census.py`, `r0/census.json`).
- Method: `mx.export_to_dot` labels minus pure views, for one exact depth-2 verify (L = 3 rows) of a real e1k / e100k
  request.
- Pass 1 counts the unhooked total. Pass 2 re-runs the same verify after a full rollback, with hooks at every site; each
  site's inputs are evaluated first, so every primitive is counted once.
- Totals: verify **2843** (e1k = e100k; the hooked sum equals the total), draft proposal **203**.
- 48 visits: layer 0 ×1, outer sliding ×9, outer full ×2, loop pass 1 sliding ×10 / full ×2, loop passes 2–3 with
  messages sliding ×20 / full ×4.

| site (per verify cycle) | primitives | top labels |
|---|---|---|
| `_post` envelope (`_xstep_post_compiled`) | 1444 | CustomKernel 480, Gather 160, CompiledBroadcastMultiply 140, AsType 96, CompiledAsTypeBroadcastMultiply 92, RMSNorm 72 |
| `_pre` envelope (`_xstep_pre_compiled`) | 1020 | CustomKernel 559, Gather 108, compiled conv chain 80, Matmul 48, Concatenate 48, CompiledAsTypeAsType 48 |
| attention (`verify_attention_exact`) | 240 | Contiguous 144, CustomKernel 96 |
| KV publish | 96 | SliceUpdate 96 |
| eager attn_res mixes, lm_head tail, inter-visit norms | 43 | CustomKernel 26, AsType 6, RMSNorm 5, … |

**The ten largest chains.** The first six rows are row-local, and all six were fused.

| # | chain (site) | dispatches / cycle | row-local | plan → outcome |
|---|---|---|---|---|
| 1 | short convs: window + K taps + rounding + residual/scale (`_pre` k/v, `_post` attention/MLP convs) | ~400 (192 windows + 208 compiled chain parts) | yes | one launch per conv, residual folded → **R3, −320** |
| 2 | MoE epilogue: post-scale Gather ×2, scale multiply, swiglu, routing-weight multiply, f32 product, top-k Sum, cast | ~380 | yes (per pair / per row) | swiglu with scale, combine with scale → **R2, −316** |
| 3 | integer-index `Gather` copies (`x[0]` into multirow gemvs, `sw[lag]`, `mixed3` unpack, `[0]`) | 181 | yes (pure copies) | views → **R1, −181** |
| 4 | loop-message head: 2 Concatenate + RMSNorm + AsType pair (×2 per message visit) | 96 | yes (per row) | prefill head kernel → **R4, −96** |
| 5 | exact router: AsType bf16 → f32 before the FP32 multirow gemv | 48 | yes | widen in registers → **R4, −48** |
| 6 | loop-message tail: down/gain gemv_t → Sum → AsType pair → gemv_t → tanh mix | 48 × 5 | no (cross-row reduction inside the gemv) | not attempted |
| 7 | attention `Contiguous` copies of q / rel / sink before `verify_attention_exact` | 144 | yes | read strided in the kernel → not attempted (time) |
| 8 | KV publish SliceUpdate | 96 | yes | needs in-place output; not attempted |
| 9 | rel `Matmul` (K = 16) | 48 | per row | not attempted |
| 10 | gate·sigmoid output cast (`output`) + attn_res mixes | 48 + 120 | yes / attn_res is per-row | not attempted |

**Price** (`r0/price.py`, `r0/price.json`). The method injects N chained trivial identity kernels (13.5 KiB copies) into
every exact-verify visit output. That is 48 N extra dispatches per cycle, and tokens and cycles are identical between
arms. One process, AB BA AB BA AB, e1k, 256 tokens, MTP on, depth 2.

| mode | extra dispatches per cycle | A cycle (ms) | B cycle (ms) | µs per dispatch, 5 pairs | median |
|---|---|---|---|---|---|
| production packing | 384 | 27.63*, 22.28, 22.30, 22.32, 22.27 | 23.26, 23.20, 23.22, 23.25, 23.22 | −11.39*, 2.407, 2.392, 2.418, 2.466 | 2.407 |
| production packing | 1152 | 22.27, 22.30, 22.29, 22.30, 22.27 | 25.24, 25.23, 25.24, 25.23, 25.30 | 2.577, 2.541, 2.561, 2.548, 2.624 | **2.561** |
| one command buffer (GPU wait) | 1152 | 17.27, 17.35, 17.32, 17.34, 17.26 | 19.31, 19.35, 19.39, 19.36, 19.34 | 1.767, 1.741, 1.799, 1.755, 1.807 | **1.767** |

\* The first A sample of the first level was a warm-up outlier (first timed request of the process). It is kept and
not re-run; the median is robust to it.

- **Glue kernel time.** I did not re-measure it. T1's named e100k shader timeline on `0d6d3c06` gives 1.79 ms of glue
  kernels per e1k cycle in 1,347 dispatches (`runs/native-s3-kernel-attribution-a/RESULT.md`, R2). Unit 2 did not
  touch glue.
- **Falsifier** "< 1.0 µs per dispatch **and** glue < 1.5 ms": price 2.56 µs and glue 1.79 ms, so it did not fire.

## Rungs (each: one kill switch default ON; same change on the 1-row decode and the L-row exact verify; prefill untouched)

Every rung was checked by `r1/check.py <switch>`:
- **Per call:** the eager decode and verify envelopes compute stock (switch off) and fused (switch on) on the same real
  tensors, and stock is returned. This ran on e1k and e100k, MTP on and off, every visit type.
- **Cycles:** each verify forward runs arm A, is fully rolled back, then runs arm B. Logits, taps, the KV rows of all
  48 visits and every conv-state row must be `array_equal`.
- **Decode steps:** 36 MTP-off steps, arm A then arm B on the same cache.
- **Tokens:** MTP-off ×128.
- **Census** per arm.

Every rung passed the paired protocol (TASK §6, `r1/paired.py <switch>`):
- one process; A = the rung's switch off with earlier rungs on, B = on;
- AB BA AB BA AB;
- `mx.clear_cache()` after every request.

Thermal pressure was 0 at the start of every run. It read 1 after each e100k segment, which is the same pattern as unit
2's admitted evidence. Swap was flat (±50 MB).

| rung | what | dispatches/cycle | per-call `array_equal` | cycles / decode / tokens | e1k cycle saving (5 pairs, ms) | µs per removed (bar 1.5) | VERDICT |
|---|---|---|---|---|---|---|---|
| R1 `RUNTIME_G_VIEWS` | `x[0]`, `sw[lag]`, the `mixed3` unpack and the MLP mix `[0]` as slice/squeeze views instead of `Gather` copies | 2844 → 2663 (−181) | by construction (same values, views) | 26/26, 36/36, ×128 equal | 0.616, 0.409, 0.371, 0.431, 0.435 (median 0.431) | 2.38 | candidate, ON |
| R2 `RUNTIME_G_MOE` | NVFP4 w13 post-scale gather + bf16 scale product folded into the swiglu (`kernels.moe_swiglu_scaled`); w2 post-scale + routing-weight product + f32 top-k sum + cast as one combine (`kernels.moe_combine_rows`; MXFP8 too) | 2663 → 2347 (−316) | 1344/1344 (e1k 720, e100k 624) | 26/26, 36/36, ×128 equal | 0.798, 0.739, 0.785, 0.765, 0.754 (0.765) | 2.42 | candidate, ON |
| R3 `RUNTIME_G_CONVF` | every row-tuple short conv (sliding k/v static, full k/v dynamic, attention and MLP h-width convs) in one launch (`kernels.conv_fused`): FP32 window + taps + weight-dtype rounding + `+xf`, `*scale`, with the attention conv's residual and the MLP conv's residual output folded in | 2347 → 2027 (−320) | 2688/2688 (every `_pre` / `_post` output) | 26/26, 36/36, ×128 equal | 1.339, 1.336, 1.333, 1.341, 1.237 (1.336) | 4.17 | candidate, ON |
| R4 `RUNTIME_G_FOLD` | loop-message head (Concatenate + RMSNorm + bf16 round trip) as the prefill head kernel; exact router gemv widens bf16 rows in registers | 2027 → 1883 (−144) | 2688/2688 | 26/26, 36/36, ×128 equal | 0.468, 0.474, 0.435, 0.450, 0.432 (0.450) | 3.12 | candidate, ON |

Exactness recipe for R2–R4:
- Same per-element f32 ops in stock order, rounding at the same points.
- MLX 0.32.4's own unary bodies (`unary_ops.h`: `Tanh` = `metal::precise::tanh`; `Sigmoid` =
  `1 / (1 + precise::exp(|x|))`, reflected).
- `#pragma clang fp contract(off)` on the elementwise kernels.
- The reduction kernels (`rms_single_row` copies) keep the default contraction, as in prefill-glue-b R2.
- The conv body is the prefill conv kernels' body (`_PREFILL_*_CONV_SOURCE`, prefill-glue-a R1). The MoE combine is
  `moe_combine_sorted`'s body (prefill-moe-a R1) with the pairs in row order.

R3 saves more than R1 or R2 per removed dispatch (4.2 µs against 2.4 µs). It also deletes the compiled conv chain's own
full-tensor passes, not only boundaries.

### Paired samples (raw, run order; metric value per request)

**R1** (`r1/paired-ab.json`), **PASS**:
- e1k TPOT/256 (ms): A0 12.0881 B0 11.7596 · B1 11.7669 A1 11.9849 · A2 11.9950 B2 11.7969 · B3 11.7744 A3 12.0043 · A4 12.0085 B4 11.7765 → median gain **+1.91 %**, 5/5 positive
- e100k TPOT/128 (ms): A0 13.8260 B0 13.6712 · B1 13.7292 A1 13.8909 · A2 13.9031 B2 13.6626 · B3 13.6554 A3 13.8776 · A4 13.8628 B4 13.6870 → +1.27 % (guard: not worse than +1 %, holds)
- e1k TTFT/64 (s): A0 0.2538 B0 0.2456 · B1 0.2446 A1 0.2438 · A2 0.2452 B2 0.2440 · B3 0.2440 A3 0.2435 · A4 0.2460 B4 0.2436 → B faster by 0.48 % (median), within 2 %

**R2** (`r2/paired-ab.json`), **PASS**:
- e1k TPOT/256 (ms): A0 11.8455 B0 11.4201 · B1 11.4421 A1 11.8365 · A2 11.8448 B2 11.4261 · B3 11.4341 A3 11.8423 · A4 11.8477 B4 11.4458 → **+3.45 %**, 5/5
- e100k TPOT/128 (ms): A0 13.7573 B0 13.3692 · B1 13.3569 A1 13.7658 · A2 13.7437 B2 13.3528 · B3 13.3690 A3 13.7296 · A4 13.7881 B4 13.3816 → +2.84 %
- e1k TTFT/64 (s): A0 0.2540 B0 0.2425 · B1 0.2432 A1 0.2452 · A2 0.2428 B2 0.2437 · B3 0.2447 A3 0.2452 · A4 0.2457 B4 0.2422 → B faster by 0.81 %

**R3** (`r3/paired-ab.json`), **PASS**:
- e1k TPOT/256 (ms): A0 11.4129 B0 10.6985 · B1 10.7087 A1 11.4211 · A2 11.4342 B2 10.7231 · B3 10.7286 A3 11.4438 · A4 11.4193 B4 10.7599 → **+6.24 %**, 5/5
- e100k TPOT/128 (ms): A0 13.2668 B0 12.7173 · B1 12.7053 A1 13.2932 · A2 13.2919 B2 12.7081 · B3 12.6982 A3 13.2727 · A4 13.2790 B4 12.6819 → +4.39 %
- e1k TTFT/64 (s): A0 0.2555 B0 0.2447 · B1 0.2434 A1 0.2443 · A2 0.2440 B2 0.2461 · B3 0.2460 A3 0.2459 · A4 0.2461 B4 0.2445 → B faster by 0.37 %

**R4** (`r4/paired-ab.json`), **PASS**:
- e1k TPOT/256 (ms): A0 10.7968 B0 10.5473 · B1 10.5647 A1 10.8176 · A2 10.7878 B2 10.5555 · B3 10.5559 A3 10.7959 · A4 10.7828 B4 10.5524 → **+2.22 %**, 5/5
- e100k TPOT/128 (ms): A0 12.7150 B0 12.5368 · B1 12.5437 A1 12.7231 · A2 12.7164 B2 12.5695 · B3 12.5192 A3 12.6941 · A4 12.7336 B4 12.5141 → +1.40 %
- e1k TTFT/64 (s): A0 0.2590 B0 0.2459 · B1 0.2460 A1 0.2451 · A2 0.2456 B2 0.2452 · B3 0.2454 A3 0.2444 · A4 0.2446 B4 0.2453 → B slower by 0.27 % (median), within 2 %

The R1–R4 e1k TPOT chain compounds to 12.00 → 10.56 ms (−12.0 %). The full judge measured −12.3 % on e1k/o1024.

## Identity (TASK §2.3; HEAD 76b1accb, defaults = MTP on, depth 2, exact verify; `identity/identity-{a,b}.json`)

The identity runs used the judge's call shape and its 64-token warm-up, split into two processes under the lock. Each
decoded text is compared byte for byte with judge trial 43's text for that cell (base e90c4137,
`…/trials/native-verify-loop-mix-exact-a-full-1/e2e.json`). All three repeats there are identical.

| cell | tokens | equal to trial 43 (r0, r1, r2) | TTFT s | TPOT ms |
|---|---|---|---|---|
| e1k/o1024 | 1024 | yes, yes, yes | 0.243 | 11.45 |
| e10k/o1024 | 1024 | yes, yes, yes | 3.828 (first e10k in the process; the known first-use cost, see unit 2) | 11.32 |
| e100k/o1024 | 1024 | yes, yes, yes | 24.604 | 13.72 |
| e1k/o8192 | 8192 | yes, yes, yes | 0.274 | 10.49 |
| e10k/o8192 | 8192 | yes, yes, yes | 3.912 (first e10k in the process) | 9.77 |
| e100k/o8192 | 8192 | yes, yes, yes | 24.713 | 12.80 |

**Gate suite (p1024 / p4096 / p16384) ×128.** Four arms gave identical token lists for all three prompts:
- HEAD, MTP on;
- HEAD, MTP off;
- base path (all four switches off, traces dropped), MTP on;
- base path, MTP off.

So **MTP-on == MTP-off**, and HEAD == base path.

## Judge trials on 76b1accb6f5ca4c86f5dd07413b09e00fbe0de94

**fast** `native-verify-glue-fusion-exact-a-fast-1` = **trial 44, SCREENED**, suite 63.47 s (trial 42 on the base: 68.24 s),
0 garbled. Cells (TTFT s / TPOT ms / request s):

| cell | TTFT s | TPOT ms | request s |
|---|---|---|---|
| e1k | 0.2447 | 10.787 | 11.28 |
| e10k | 1.9580 | 11.318 | 13.54 |
| e100k | 24.6087 | 13.732 | 38.66 |

**full** `native-verify-glue-fusion-exact-a-full-1` = **trial 45, ADMITTED**:
- suite **360.95 s**, −48.71 % vs the oMLX MTP-off baseline (703.78 s);
- semantic PASS, 0 garbled, max RSS 42.64 GB;
- the in-judge teacher-forced gate and the control are `ABORTED`, as in trials 41 and 43. They are recorded only, not
  admission criteria.

Receipts: `runs/native-verify-glue-fusion-exact-a/judge/receipt-{fast,full}-1.json`.

**Host prechecks.** "Pages free" was 64.9 GB before the fast trial and 64.6 GB before the full trial. No model process of
mine was alive. My last model process exited at 13:25:25Z and the fast request went in at 13:28:33Z. Swap used was
2.75 GB.

### Integration rule vs R = trial 43 (receipt values; `judge/integration.txt`)

| cell | R TTFT | C TTFT | 1.02 R | TTFT ok | R TPOT | C TPOT | Δ TPOT | TPOT ok | R req s | C req s | Δ req |
|---|---|---|---|---|---|---|---|---|---|---|---|
| e1k/o1024 | 0.2544 | 0.2472 | 0.2595 | yes | 12.308 | 10.790 | −12.33 % | yes | 12.85 | 11.30 | −12.10 % |
| e10k/o1024 | 1.9602 | 1.9593 | 1.9994 | yes | 12.848 | 11.373 | −11.48 % | yes | 15.11 | 13.60 | −10.00 % |
| e100k/o1024 | 24.6445 | 24.6313 | 25.1374 | yes | 15.259 | 13.815 | −9.46 % | yes | 40.25 | 38.76 | −3.69 % |
| e1k/o8192 | 0.2722 | 0.2738 | 0.2776 | yes | 11.924 | 10.475 | −12.15 % | yes | 97.94 | 86.08 | −12.11 % |
| e10k/o8192 | 1.9810 | 1.9803 | 2.0206 | yes | 10.909 | 9.712 | −10.97 % | yes | 91.34 | 81.53 | −10.74 % |
| e100k/o8192 | 24.6463 | 24.6464 | 25.1392 | yes | 14.160 | 12.823 | −9.44 % | yes | 140.63 | 129.68 | −7.79 % |

The rule holds in every cell, so `regressions: none`. The suite is 360.95 s, at or below the 378.20 s bar, so the verdict
is **WIN**.

Against the forecast:

| | forecast | measured |
|---|---|---|
| dispatches per cycle | −400..−900 | −961 |
| TPOT | −4..−10 % | −9.4..−12.3 % |
| suite | −3..−8 % | −9.33 % |

All three measured values are at or past the optimistic end of the forecast.

## Self-check (TASK §5)

0. A full judge trial of the final HEAD has returned (trial 45, ADMITTED). RESULT.md exists with front matter, its last
   line is the marker, and `worker_handoff` was run after it was written.
1. `array_equal` holds per call (R2 1344/1344, R3 2688/2688, R4 2688/2688; R1 is views of identical values) and for
   logits, taps, KV and conv state (26 verify cycles + 36 decode steps per rung). Dispatch counts before and after each
   rung are in the rung table; the re-census files are `r1/census.json` (2662) and `r3/census.json` (2026); the
   end-to-end census inside `r4/check.json` gives 1883.
2. Token identity holds on the six full-length judge cells and the gate prompts ×128, and MTP-on == MTP-off.
3. **Prefill is unchanged.** `git diff e90c4137..HEAD` touches only `vendor/kernels.py` (new kernels, plus the opt-in
   `widen` argument of `multirow_gemv`) and `vendor/model_impl.py`. Every new branch requires one of:
   - `length == 1` / `rows == 1`;
   - `verify == "exact"` / `rows_cut == "exact"`;
   - a row-tuple conv state (which prefill never has);
   - the unsorted decode / exact-verify MoE route.

   The R4 edits around the existing `pf` branches keep them as they were: `pf or g_head` and `not (pf or g_head)`, with
   `g_head` false whenever `pf` is true. Measured TTFT moved −2.9..+0.6 % across the cells (receipts), inside the 2 %
   band.
4. The integration rule was checked cell by cell against trial 43 (table above).
5. No protected file was touched. The diff is limited to `vendor/kernels.py` and `vendor/model_impl.py`, both in
   `source_change_paths`. The judge measured the exact final HEAD 76b1accb, and nothing was committed after the full
   trial.
6. The front matter parses (TASK §4 command, run before the handoff).

## Skills, wiki pages and recipes used

- **Skills:**
  - `skills/enginetailor-launch-graph/SKILL.md` (§6: a kernel-count floor inside the graph; §8: prove reachability
    before you fuse, done by census per site);
  - `skills/enginetailor-profiling/SKILL.md`;
  - `skills/metal-profile-report/SKILL.md`;
  - `skills/enginetailor-measurement-design/SKILL.md` + `references/metal.md` (one eval per production unit, warm every
    compiled signature, the thermal and swap guards);
  - `skills/enginetailor-acceptance/SKILL.md` (bit-exact identity as the bar).
- **Metal KernelWiki** (`r0/kernelwiki-query{1,2}.txt`): `fusion`, `mlx-execution`, `mlx-async-evaluation`,
  `mlx-custom-rms`. These were hypotheses only; acceptance came from the judge.
- **Recipes** (hypotheses for this target):
  - `fused-expert-glue-kernel-count-floor-sm87`, `walloss-b200-layout-glue-tiny-grid`;
  - `rmsnorm-fused-kernel-substitution`, `mlx-lazy-node-construction-is-not-submission`;
  - the Stage-2 unit-6 kernels (`et_inkling2_rms_fused`, `et_inkling2_conv_window`);
  - the prefill kernels reused as bodies (`_PREFILL_*_CONV_SOURCE`, `_PREFILL_MIX_HEAD_SOURCE`, `moe_combine_sorted`).
- **New recipe drafts** (in `runs/**`, uncommitted): `runs/native-verify-glue-fusion-exact-a/r1/recipes/mlx-int-index-is-gather-use-views.md`
  and `runs/native-verify-glue-fusion-exact-a/r3/recipes/exact-row-local-chain-one-launch.md`. They rest on local
  measurements; trial 45 accepted them independently.
- **Third-party:** MLX 0.32.4 (rev `36969c094354086e15d2a327a9c50feb20b9cf11`, intake-selected). Copied semantics come
  from its `unary_ops.h` (Tanh, Sigmoid) and `rms_single_row`, through the existing in-tree copies. Kernels are
  `mx.fast.metal_kernel` sources in `vendor/kernels.py`; stock site-packages are untouched.

## Next (for the manager; not authorization)

The census for the final HEAD is `r4/check.json` (1883). The remaining row-local glue per verify cycle, from
`r3/census.json` with R4's 144 removed:
- **144 attention `Contiguous` copies.** q, rel and sink could be read strided inside `verify_attention_exact`.
- **96 KV-publish SliceUpdates.**
- **48 gate·sigmoid casts.**
- **~120 attn_res mixes.**
- **The loop-message tail:** down/gain gemv_t → Sum → AsType pair → tanh mix, 5 dispatches × 48. Fusing it would need
  the gemv_t epilogue, which is not row-local.

At the measured 2.4–2.6 µs per dispatch, the ~360 row-local dispatches left price at about 0.9 ms per e1k cycle
(about 4 % TPOT).

TASK-DONE native-verify-glue-fusion-exact-a
