---
slug: native-verify-inproj-stall-a
verdict: STOP
gate: n/a
default_on: false
win_bar_met: false
strategic_merge: false
regressions: "n/a - R0 pre-registered STOP fired before any rung; no candidate commit (HEAD == base 3b7c0bc2) and no judge trial, so the integration rule was not evaluated"
metric_name: suite_request_latency_s
metric_before: 320.42
metric_after:
metric_direction: lower
sla_target:
metric_level: L2
cell:
gate_module: enginetailor.models.inkling2.gate_native_judge
precision: mlx_affine_q4_mixed_bf16
fp8_baseline_attr:
recipe_outcomes: none
direction_id: native-verify-inproj-stall
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: "The 0.96 ms/cycle shader-free window before each attention block's first projection is not a stall. It is the run time of that projection's producer chain (loop-mix head/down/gates and the attention-side RMS norm; attn_res plus norm on pass 0), which the capture's shader table does not record: 24 of 48 loop-mix dispatches and 0 of 64 attention-side norms per cycle are recorded. Untraced, that chain costs 38.4-39.0 us vs the 30.5 us window, and neither residency nor command-buffer boundaries reduce the e1k cycle."
direction_evidence: RESULT.md,runs/native-verify-inproj-stall-a/r0/diagnosis.json
direction_reopen_trigger:
summary: "R0 STOP: wired limit (-0.011 ms) and split N=3/N=1 (+0.009/+0.050 ms) leave the 16.6 ms e1k cycle unchanged; split-off is +1.88 ms slower; the model-free copy->wide_gemv chain shows no producer-specific window; the capture's windows are unrecorded producer-chain kernels (24/48 loop-mix, 0/64 attention-side norms recorded; that chain costs 38-39 us untraced), so no exact removable cause exists; nothing committed, no judge trial."
---

# native-verify-inproj-stall-a — R0 STOP: the in_proj "stall" is unrecorded producer work, not a stall

## Conclusions

1. **No removable stall.** The untraced e1k verify cycle at base `3b7c0bc2` is **16.6 ms**, repeatable within
   ±0.03 ms. No R0 ablation reduces it:

   | ablation | median B − A, ms |
   |---|---:|
   | (a) wired limit | −0.011 |
   | (c) split every 3 visits | +0.009 |
   | (c) split every visit | +0.050 |
   | (c) split off (N = ∞) | **+1.876 (slower)** |

   Split off only removes the committed split-submission win of `native-verify-build-pipeline-a`. The pre-registered
   task-level STOP fired.
2. **What the window is.** The capture's shader table (`native-s4-floor-reanchor-a-e1k-1`) records every gemv family
   at its code count. It records only **24 of the 48** loop-mix dispatches per verify cycle, and **0 of the 64**
   attention-side RMS norms.
   - The windows sit exactly where the code runs these missing kernels: between `attn_res` / the FP32 `gg` copy and the
     first projection.
   - Their medians match the missing work: 30.5 µs (loop-mix chain + norm), 11 µs on pass 0 (attn_res + norm), and
     4.2 µs where only the norm is missing.
   - Untraced and model-free at production shapes, that producer chain costs **38.4–39.0 µs** per visit.
3. **Consequence for the floor model.** The 0.96 ms/cycle "in-buffer non-kernel" item in
   `runs/native-s4-floor-reanchor-a` R5 belongs to the **glue class** (attention-side loop-mix and norms plus their
   barriers). It is not a stall, and it is not part of the gemvs. The wide_gemv's own in-chain cost is ≈ 40.5 µs
   (978 GB/s, model-free).
4. Nothing was committed and no judge request was made. HEAD == base `3b7c0bc2`, whose judge trial 59 (ADMITTED
   320.42 s) remains the verified best.

## Base, reference, environment

- Base / HEAD `3b7c0bc22dbdf94ba7c9800aad38a46d457ac0a5`. Reference R: judge trial 59, ADMITTED 320.42 s (TASK §0).
- Dispatch 01:57:52Z. R0 was decided at about 02:19Z (dispatch + 21 min; the limit was + 75 min). Deadline 05:57:52Z.
- Engine interpreter: oMLX's bundled CPython 3.11 + MLX 0.32.4 through `PYTHONHOME` / `PYTHONPATH`
  (`runs/native-verify-inproj-stall-a/tools/run.sh`, copied from `native-verify-build-pipeline-a`). Nothing was
  installed.
- Every GPU command ran under `orchestrate/lock_run.py --lock /tmp/enginetailor-metal.lock`. Before the model load
  "Pages free" was 82.6 GB and no other model process was running. During the run free memory stayed at ≥ 39.9 GB,
  thermal 0.
- Smoke:
  - `python -m enginetailor.smoke` exits 2 at import with `No module named 'torch'` (31 lines). This is the same
    environment-only failure earlier inkling2 units recorded (`logs/smoke-global.log`).
  - The lane smoke `python -m enginetailor.models.inkling2.smoke` **PASS** (`logs/smoke-lane.log`). No source edit
    was made afterwards.

## Hypothesis under test (TASK §1)

About 0.96 ms per e1k cycle of shader-free in-encoder windows precede the first projection of each attention block.
The R5 capture shows them before three kernels:
- wide_gemv 9×2304×8600: 19.8 per cycle, 30.7 µs each;
- q_proj 3×2304×6552: 7.9 per cycle, 29.1 µs;
- pass-0 in_proj 3×2304×8600: 18.8 per cycle, 10.9 µs.

The candidate causes were residency, a producer-side wait, or start-time attribution to the gemv.

## R0 — pre-registered ablations (every pair raw, in order)

Protocol:
- One process under the lock, model and draft loaded once (load 1.9 s).
- MTP on, depth 2, exact verify.
- e1k prompt (1024 tokens), 256 decode tokens, untraced.
- Cycle = median `step_ms` of the k = 2 cycles in the engine's `cycle_log` (first 3 skipped).
- Three pairs AB BA AB per ablation. A = base runtime, B = ablation. `mx.clear_cache()` after every request, one
  untimed warm-up per arm.

Raw data: `runs/native-verify-inproj-stall-a/r0/inmodel.json`. Assembled: `r0/diagnosis.json`.

**Execution order.** (d), (a), (c), then the capture re-analysis.
- (d) ran first because it needs no model load.
- (b) was decided by code audit, not run (see below). This deviates from the listed order (a) (b) (c) (d).
- No pair was dropped or re-run.

**a** — `mx.set_wired_limit(max_recommended_working_set_size)` in the MTP path (arm A: 0). Footprint stayed well
under 84 GB.

| # | pair | arm | cycle ms | TPOT ms | TTFT s | tok/cycle | tokens identical |
|---:|---:|---|---:|---:|---:|---:|---|
| 1 | 0 | A | 16.6123 | 9.1537 | 0.2459 | 1.832 | True |
| 2 | 0 | B | 16.6017 | 9.1293 | 0.2424 | 1.832 | True |
| 3 | 1 | B | 16.5849 | 9.1275 | 0.2461 | 1.832 | True |
| 4 | 1 | A | 16.6064 | 9.1303 | 0.2462 | 1.832 | True |
| 5 | 2 | A | 16.5885 | 9.1252 | 0.2423 | 1.832 | True |
| 6 | 2 | B | 16.6164 | 9.1411 | 0.2419 | 1.832 | True |

B − A per pair (ms): −0.0106, −0.0215, +0.0279. Median −0.0106 ms. Does not reduce the cycle by ≥ 0.2 ms.

**b** — "producer made contiguous / materialized in BF16 one step earlier, so the projection's input is not produced
by the FP32 copy immediately before it". **Not applicable by code audit, not run.**
- All three projection inputs come from `kernels.rms_norm_fused`, which writes BF16, contiguous output:
  - loop-pass sliding: `x3 = norm(attn_norm, mixed3)` (`vendor/model_impl.py:1748`);
  - pass-0 sliding: `xq = norm(attn_norm, xq)` (`:1740`);
  - full layers: `xq = norm(q_input_norm, xq)` (`:1753`);
  - with `RUNTIME_G_RMS` on, `norm()` is `rms_norm_fused` (`:1735`).
- The FP32 `gg1`/`gg2` copies precede the attention-side loop-mix chain, not the projection. So there is no FP32-copy
  producer to move.

**c_off** — split submission off (N = ∞, `set_verify_split(False)`). This is also the "one command buffer per verify"
control. MLX's own per-buffer limits still apply.

| # | pair | arm | cycle ms | TPOT ms | TTFT s | tok/cycle | tokens identical |
|---:|---:|---|---:|---:|---:|---:|---|
| 1 | 0 | A | 16.5706 | 9.1249 | 0.2452 | 1.832 | True |
| 2 | 0 | B | 18.4298 | 10.1094 | 0.2438 | 1.832 | True |
| 3 | 1 | B | 18.4843 | 10.1383 | 0.2452 | 1.832 | True |
| 4 | 1 | A | 16.6079 | 9.1346 | 0.2466 | 1.832 | True |
| 5 | 2 | A | 16.5737 | 9.1281 | 0.2437 | 1.832 | True |
| 6 | 2 | B | 18.4500 | 10.1306 | 0.2434 | 1.832 | True |

B − A per pair (ms): +1.8592, +1.8764, +1.8763. Median **+1.8763 ms, slower**. This removes the committed build-pipeline
overlap (that unit measured 18.70 → 17.30 ms); it does not remove a stall.

**c_3** — split every 3 visits (base 4). The boundaries move off the N = 4 positions.

| # | pair | arm | cycle ms | TPOT ms | TTFT s | tok/cycle | tokens identical |
|---:|---:|---|---:|---:|---:|---:|---|
| 1 | 0 | A | 16.5856 | 9.1394 | 0.2441 | 1.832 | True |
| 2 | 0 | B | 16.5978 | 9.1315 | 0.2425 | 1.832 | True |
| 3 | 1 | B | 16.6193 | 9.1324 | 0.2432 | 1.832 | True |
| 4 | 1 | A | 16.6103 | 9.1468 | 0.2427 | 1.832 | True |
| 5 | 2 | A | 16.6116 | 9.1352 | 0.2430 | 1.832 | True |
| 6 | 2 | B | 16.6084 | 9.1290 | 0.2427 | 1.832 | True |

B − A per pair (ms): +0.0122, +0.0090, −0.0032. Median +0.0090 ms.

**c_1** — split after every visit, so a command-buffer boundary falls before every visit's first kernels.

| # | pair | arm | cycle ms | TPOT ms | TTFT s | tok/cycle | tokens identical |
|---:|---:|---|---:|---:|---:|---:|---|
| 1 | 0 | A | 16.6245 | 9.1304 | 0.2462 | 1.832 | True |
| 2 | 0 | B | 16.6747 | 9.1664 | 0.2428 | 1.832 | True |
| 3 | 1 | B | 16.6486 | 9.1541 | 0.2430 | 1.832 | True |
| 4 | 1 | A | 16.6280 | 9.1582 | 0.2428 | 1.832 | True |
| 5 | 2 | A | 16.5928 | 9.1307 | 0.2425 | 1.832 | True |
| 6 | 2 | B | 16.6592 | 9.1688 | 0.2428 | 1.832 | True |

B − A per pair (ms): +0.0502, +0.0206, +0.0664. Median +0.0502 ms.

### (d) Model-free reproduction under the lock

Tools: `tools/r0_modelfree.py`, `tools/r0_modelfree2.py`. Data: `r0/modelfree.json`, `r0/modelfree2.json`.

Setup:
- Production shapes and the real `kernels.wide_gemv` / `kernels.multirow_gemv`.
- 12 distinct weights (475 MB), larger than the SLC.
- Each chain is 48 dependent visits, one `mx.eval` per chain.

**Part 1** (wired off/on, blocks A B B A A B):
- Wired limit has no effect (B − A per pair, µs/visit):
  - elt_wide −14.6 (first block warm), −0.3, −0.0;
  - copy_mr3 +0.2, −0.4, +0.2;
  - copy_qproj −0.05, +0.07, −0.01.
- The copy_wide chain was noisy: block medians 82–121 µs/visit.

**Part 2** (matched controls: the same chain with a 64-row weight through the same kernel; gemv cost = big − small):

| producer | gemv | big µs/visit | small µs/visit | gemv in chain µs | GB/s |
|---|---|---:|---:|---:|---:|
| copy (f32 concat → cast) | wide9 | 66.84 | 23.63 | 43.21 | 917.1 |
| copy16 (bf16 concat) | wide9 | 62.55 | 21.79 | 40.76 | 972.2 |
| elt | wide9 | 62.17 | 21.56 | 40.60 | 976.0 |
| direct | wide9 | 59.86 | 19.34 | 40.52 | 978.0 |
| copy | mr9 | 63.48 | 24.83 | 38.65 | 1025.4 |
| copy16 | mr9 | 61.52 | 23.34 | 38.18 | 1037.8 |
| elt | mr9 | 61.01 | 22.72 | 38.29 | 1035.0 |
| direct | mr9 | 59.18 | 19.98 | 39.20 | 1011.0 |
| copy | mr3 | 58.41 | 20.03 | 38.38 | 1032.6 |
| copy16 | mr3 | 56.21 | 16.82 | 39.39 | 1006.0 |
| elt | mr3 | 55.13 | 17.38 | 37.74 | 1049.9 |
| direct | mr3 | 52.27 | 13.90 | 38.37 | 1032.8 |
| copy | q3 | 48.17 | 18.65 | 29.52 | 1022.8 |
| copy16 | q3 | 45.39 | 16.78 | 28.61 | 1055.4 |
| elt | q3 | 44.62 | 15.91 | 28.71 | 1051.8 |
| direct | q3 | 42.02 | 13.58 | 28.44 | 1061.7 |

- No producer-specific ~30 µs window: the FP32 copy producer adds 2.7 µs, which is its own launches.
- Separately, whole blocks of 7 consecutive chains sometimes ran in a slow regime (+30..60 µs per visit). This hit
  every kernel family and every producer alike (raw `wall_ms` in the file).
  - It is a host-level variance source of the model-free harness, unrelated to the producer.
  - It does not appear in the in-model cycle, which repeats within ±0.03 ms.

### Capture re-analysis (CPU only; existing capture of the base, no new GPU work)

Tools: `tools/r0_window.py`, `r0_window2.py`, `r0_window3.py`, `r0_counts.py`. Data: `r0/window*.json`,
`r0/counts.json`.

**Windows.**

| family | windows > 8 µs | median | other-process shader rows inside |
|---|---:|---:|---:|
| wide | 3157 | 30.5 µs | 0 |
| pass-0 in_proj | 2355 | 11.4 µs | 0 |
| q_proj | 748 | 30.4 µs | 0 |

WindowServer's render intervals overlap only a few windows.

**Recorded order before a wide_gemv** (median start, µs relative to the gemv):
1. The previous visit's MLP-side producer chain:
   - `prefill_mix_head` −193.5
   - `loopmix_down` −190.9
   - `loopmix_gates` −177.9
   - `rms_fused(w)` −172.4
   - router −170.5
2. Experts, then `moe_combine` −51.5 and `convf_static_2` −48.0.
3. This visit: `rms_fused(h_n)` −44.2, `attn_res_1_4` −40.8, `gg1_copy f32` −31.6.
4. **The window.**
5. `wide_gemv`.

By the code (`_pre` `:1720`, `:1748`), this visit's attention-side `prefill_mix_head → loopmix_down → loopmix_gates
→ rms_fused(attn_norm)` must run between steps 3 and 5. None of them has a row.

**Rows per verify cycle (median of 143 cycles) vs code dispatches.**

| kernel | recorded / cycle | dispatched / cycle (code) |
|---|---:|---:|
| o_proj multirow 3×3072×2304 | 48 | 48 |
| router 3×2304×128 | 48 | 48 |
| wide in_proj | 20 | 20 |
| pass-0 in_proj multirow | 20 | 20 |
| q_proj | 8 | 8 |
| `prefill_mix_head` / `loopmix_down` / `loopmix_gates` | **24 each** | 48 each (attention side + MLP side per loop-pass visit) |
| `rms_fused` f32→bf16 with weight | **48** | 112 (48 MLP + 40 sliding attn_norm + 24 full q/k/v norms) |

**Producer-chain price, untraced.** Tool `tools/r0_chain.py`, data `r0/chain.json`. Real kernels at production
shapes: x as the `RUNTIME_G_XSTACK` broadcast view, message as the transposed view, `w_down` [6,2304,64],
`w_gates` [3,64,4608].

| chain | µs/visit (median) |
|---|---:|
| mix_wide | 134.7 |
| wide | 95.7 |
| mix | 53.0 |
| tail | 14.6 |

- Producer chain in situ before the wide_gemv: **39.0 µs**. Alone: **38.4 µs**.
- Capture window: 30.5 µs. The in-model chain runs on warm caches and real data, so it may be somewhat faster than the
  model-free price; the window is fully accounted for either way.

### Identified cause: measured facts vs inference

- **Measured:**
  - Residency and command-buffer boundary ablations do not reduce the untraced cycle.
  - Model-free, there is no producer-specific window before the wide_gemv.
  - The capture records 24/48 loop-mix dispatches and 0/64 attention-side norms per cycle, while every gemv is fully
    recorded.
  - The windows sit at the missing chain's code position, and the chain costs ≥ the window untraced.
- **Inference:** the windows are the GPU run time of unrecorded producer-chain dispatches plus their dependent-dispatch
  barriers. They are glue work, not idle waits.
- **Unknown:** why the shader table drops these dispatches. They share pipeline names with the recorded MLP-side
  instances.

### Falsifier

**Task-level STOP (R0): fired.**
- No ablation in R0's list reduces the untraced e1k cycle by ≥ 0.2 ms in 3 pairs. The only ≥ 0.2 ms move is split-off
  at +1.88 ms, in the slower direction.
- The window is neither the gemv's own duration nor a removable stall. It is the projection producer chain's run time,
  so no exact R1 lever (scheduling, residency, materialization point) exists in this direction.
- Per TASK §2.2/§4: **no rung, no full trial**. R1/R2 were not attempted.

**What would reopen it.** A capture with complete dispatch coverage that still shows a window, defined as:
- recorded rows per cycle equal to the code's dispatch count for the loop-mix chain and the attention-side norms;
- and an in-encoder window > 5 µs remaining before the in_proj families after that reconciliation.

Or: any ablation that reduces the untraced e1k cycle by ≥ 0.2 ms in every pair while staying token-identical.

**Not a recommendation, a re-pricing** (for the manager; not self-dispatched):
- The reconciled 0.96 ms/cycle belongs to the attention-side glue chain. That is 24 visits × (`prefill_mix_head`,
  `loopmix_down`, `loopmix_gates`, `rms_fused`) + 64 attention norms + barriers.
- R6(d) prices that class at ≈ 2.7 µs per removed dependent dispatch, for whole-chain merges only.

## Rungs, identity, judge, integration rule

- **Rungs:** none (R0 STOP). The source tree is unchanged: `git diff 3b7c0bc2..HEAD` is empty, and the prefill path is
  untouched.
- **Identity:**
  - No candidate, so the six-cell / gate identity runs are not applicable.
  - Every R0 run (24 requests, 256 tokens each) was token-identical to the first run, MTP on, across all ablation
    arms.
- **Judge trials:** none requested. Fast/full trials are only for a committed rung; TASK done-criterion 1 is met by
  R0's pre-registered STOP.
- **Integration rule** (TTFT sums per prompt length ≤ 1.02 × R, every cell TPOT ≤ R): not evaluated, since there is no
  candidate. R remains trial 59 at 320.42 s.
- **gate_native_judge:** not run. There is no new trial or candidate to gate, and HEAD == base, whose trial 59 is
  already ADMITTED. Hence `gate: n/a`.

## Skills, knowledge library, recipes

- Skills read:
  - `skills/enginetailor-launch-graph/SKILL.md` (stalls, submission boundaries);
  - `skills/metal-profile-report/SKILL.md` ("the shader timeline samples dispatches", from its evidence table);
  - `skills/enginetailor-profiling/SKILL.md`;
  - `skills/enginetailor-measurement-design/SKILL.md` with `references/metal.md` (one eval per production unit;
    swap/thermal per block; weight-streaming bound).
- Metal KernelWiki (`r0/kernelwiki-q{1,2,3}.txt`):
  - `metal-memory-threadgroups`: unified-memory timing; occupancy "cache/MMU pressure" row;
  - `runtime-measurement`: GPU timing boundaries; "the shader timeline / counters cover what they cover, report
    coverage limits";
  - `fusion`: separating expression, kernel and submission overhead;
  - `msl-gemv`.
- Recipes: `recipe_ids` is "none", so `recipe_outcomes: none`.
- New candidate recipe (local measurement, not accepted): `runs/native-verify-inproj-stall-a/r0/recipes/metal-shader-timeline-coverage-check.md`.
- No vendor package was changed.

## Variants

No runtime variant was added to the source. The R0 switches were temporary eager calls inside the probe process:
`mx.set_wired_limit` and the existing `model_impl.set_verify_split`. The probe tools live under
`runs/native-verify-inproj-stall-a/tools/`, each with a docstring stating its purpose. VERDICT for each R0 ablation
(measurement only, not kept):
- (a) wired limit: REJECTED, no effect;
- (c) split N = ∞: REJECTED, +1.88 ms;
- (c) N = 3: REJECTED, no effect;
- (c) N = 1: REJECTED, +0.05 ms;
- (b): NOT APPLICABLE.

## Self-check (TASK §5)

0. Done criterion: R0's pre-registered STOP fired, `RESULT.md` has front matter, ends with the marker, and
   `worker_handoff` is run after writing.
1. R0 ablations: every pair is recorded in order. The order deviation, (d) first and (b) by audit, is stated above.
   The STOP was applied as written.
2. Identity: no candidate. All R0 runs were token-identical across arms.
3. Prefill unchanged: no source diff.
4. Integration rule: not applicable (no candidate). `regressions` says so.
5. No protected file was touched and nothing was committed. No judge request was made, so no trial measured
   anything after a commit.
6. Front matter parses (checked with `orchestrate.campaign.collect.parse_front_matter`).

TASK-DONE native-verify-inproj-stall-a
