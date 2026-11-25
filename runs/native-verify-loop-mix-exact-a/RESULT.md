---
slug: native-verify-loop-mix-exact-a
verdict: WIN
gate: PASS
default_on: true
win_bar_met: true
strategic_merge: false
regressions: none
metric_name: suite_request_latency_s
metric_before: 427.02
metric_after: 398.11
metric_direction: lower
metric_level: L2
cell:
gate_module: enginetailor.models.inkling2.gate_native_judge
precision: mlx_affine_q4_mixed_bf16
fp8_baseline_attr:
candidate_commit: 2726561ca22336dcd4bd497dd3ca2b7523119e53
judge_trials: "fast 42 SCREENED 68.24 s; full 43 ADMITTED 398.11 s"
recipe_outcomes: none
direction_id: native-verify-dense-gemv
direction_outcome: TESTED_WIN
direction_reason_code: MEASURED_WIN
direction_reason: "Reading the BF16-exact loop-controller weights as BF16 in one MLX-order gemv_t pass (R1), and running the looped in_proj's 3L vectors as one GemvWide pass (R2), keeps every decode and verify output bit-equal and cuts TPOT 6.4-8.4 % on all six cells; full judge trial 43 ADMITTED 398.11 s vs R 427.02 s (-6.77 %)."
direction_evidence: RESULT.md,runs/native-verify-loop-mix-exact-a/r0/price.json
summary: "Exact BF16-transport loop-mix gemv_t (R1) + one-pass looped in_proj GemvWide (R2) on decode and exact verify: token-identical to base on six full-length judge cells and gate x128 (MTP on == off); full judge trial 43 ADMITTED 398.11 s vs R 427.02 s (-6.77 %, WIN bar 405.67 s met), every cell TTFT <= 1.02 R and TPOT <= R."
---

# native-verify-loop-mix-exact-a: exact loop-message mixing and loop-pass in_proj (Stage 3, unit 2)

**Verdict: WIN.** The candidate is `2726561ca22336dcd4bd497dd3ca2b7523119e53` (R1 `564bd912` + R2 `2726561c`), based
on `0d6d3c06`. Full judge **trial 43 is ADMITTED at 398.11 s**, against reference R (trial 41, base, 427.02 s). That is
−28.91 s (−6.77 %), and it clears the pre-registered WIN bar of 405.67 s. The integration rule holds in all six cells.
Both switches default ON. Their kill switches are `vendor/model_impl.py:RUNTIME_V_MIX_BF16` and `RUNTIME_V_INPROJ_WIDE`
(`set_loop_mix_bf16` / `set_inproj_wide` flip them and drop the compiled traces).

Host: M5 Ultra (Mac17,15), 80 GPU cores, 96 GB. Engine interpreter: oMLX 0.8.2's bundled CPython 3.11 with MLX 0.32.4.
Nothing was installed. Every model process of my own ran under
`lock_run.py --lock /tmp/enginetailor-metal.lock` (wrapper `runs/native-verify-loop-mix-exact-a/r0/run.sh`).

## Gate

`PYTHONSAFEPATH=1 …/.venv/bin/python …/enginetailor/models/inkling2/gate_native_judge.py --runtime-worktree .`
(run under the lock; output in `runs/native-verify-loop-mix-exact-a/r3/gate.txt`):

> `GATE PASS: native judge trial 43 ADMITTED 2726561ca22336dcd4bd497dd3ca2b7523119e53 at full tier: suite 398.11 s (-43.43% vs oMLX MTP-off), semantic PASS, 0 garbled (1 admitted full trial(s), none contrary)`

Smoke: the lane smoke `python -m enginetailor.models.inkling2.smoke` prints `SMOKE PASS` (turns 1–3).
The global `python -m enginetailor.smoke` exits 1 at step [2/3], because the shared venv has no `torch` (`ModuleNotFoundError`).
The same failure is in turn 1's smoke log, before any edit. The venv is immutable for workers, so I did not install
anything; the manager should repair and re-freeze it. Log: `runs/native-verify-loop-mix-exact-a/r3-smoke.log`.

## Contract resolution

`.task-contract.json` warnings: none. Target, benchmark (judge `full` tier, 3 repeats, median per cell,
`suite_request_latency_s` lower), gate and win bar were taken from the contract as written. Ambiguities: none.

## R0 — confirm and price (base 0d6d3c06; `r0/price.json`)

| item | measured |
|---|---|
| BF16 representability | 96/96 controller tensors (`loop_down`, `loop_gain_forget`, layers 6–17 × 4 controllers): `array_equal(w.astype(bf16).astype(f32), w)` true; the checkpoint stores them in BF16 and the loader widens them exactly |
| `_mix_messages` kernels, decode (n = 3 and n = 1) | down `[2n,1,H]@[2n,H,64]` FP32 → `gemv_t_float32_bm1_bn2_sm8_sn4_tm4_tn4`; gain/forget `[n,1,64]@[n,64,4608]` FP32 gemv_t |
| `_mix_messages` kernels, exact verify L = 3 | n = 3: one batched gemv_t per product; n = 1: 3 per-row gemv_t + 3 Contiguous + Concatenate (21 prims → 15 with R1) |
| loop-pass in_proj | decode `[3,1,H]@W.T` (W bf16 [8600, 2304]) = `gemv_wide_bfloat16_nv3_kl32`; exact verify: 3 per-row copies + 3 Contiguous + Concatenate; 20 calls per verify and per decode step |
| price (a), one command buffer, chosen TN = 1, U = 8 | e1k verify −1.26 / −1.14 ms per cycle (two sweeps; A 19.06 ms), decode step −1.17 / −1.15 ms (A 15.30 ms) |
| price (b) | R2 measured it: verify e1k 17.86 → 17.33 ms, e10k 18.22 → 17.69 ms (`r2/gpu1cb.json`) |
| falsifier | not fired: weights exact; (a) alone ≥ 1.13 ms per e1k cycle ≥ the 1.0 ms bar |

A first try that put all rows of a matrix in one threadgroup ran the verify 1.70 ms **slower**
(`r0/gpu1cb-r1.json`), because too few loads were in flight on cold weights. The row-parallel layout with MLX's own tiling
won. VERDICT: rejected variant, kept in the sweep scripts only.

## R1 — exact BF16-read loop-mix gemv_t (commit 564bd912; `r1/check-final.json`)

`kernels.loopmix_gemv_t` copies `GEMVTKernel::run` (BM = 1, sm8 sn4 tm4 tn4) from MLX 0.32.4
`mlx/include/mlx/backend/metal/kernels/gemv.h`. It reads the BF16 copies, widens them in registers, keeps MLX's per-column
reduction order, and covers every row of a call in one dispatch. It is used only on the single-row decode and the exact
verify. The prefill (`pf`) and the generic L-row verify keep MLX's products.

- per call: e1k 720/720 and e100k 624/624 `array_equal` (shapes n1_rows1, n1_rows3_exact, n3_rows1, n3_rows3_exact);
- verify cycles: e1k 17 and e100k 9; logits, taps, 48 visits × KV rows and conv-state rows all `array_equal`;
- decode steps: 36/36 `array_equal`; MTP-off tokens ×128 identical; verify census 3108 → 2964 primitives.

## R2 — one-pass looped in_proj (commit 2726561c; `r2/check.json`, `r2/kprobe.json`, `r2/price.json`)

`kernels.wide_gemv` copies `GemvWide::run` (k_lanes 32, unroll 8) from MLX 0.32.4 `gemv.h`. It runs the per-vector
sequence over all 3L vectors in one dispatch. MLX's own folded M = 3L call is **not** equal at L ≥ 2 (kprobe), which is
why the stock exact verify issues one call per row.

- kernel probe 84/84 `array_equal` (4 seeds, L 1–3, 7 launch shapes);
- per call: e1k 300/300 and e100k 260/260 (v3_L1 and v9_L3, N 8600);
- verify cycles (e1k 17, e100k 9) and decode steps (36) `array_equal`; tokens ×128 identical; census 2964 → 2844.

## Paired protocol (TASK §6; AB BA AB BA AB; one process; MTP on, depth 2). Raw samples in run order

**R1** (A = `v_mix_bf16` off = base, B = on), `r1/paired-ab.json`, **PASS**:
- e1k TPOT/256 (ms): A0 13.2267 B0 12.4605 · B1 12.4715 A1 13.2267 · A2 13.2590 B2 12.4703 · B3 12.4528 A3 13.2652 · A4 13.2401 B4 12.4550 → median gain **+5.93 %**, 5/5 positive
- e100k TPOT/128 (ms): A0 15.0006 B0 14.1205 · B1 14.1474 A1 14.9006 · A2 14.8716 B2 14.1357 · B3 14.1430 A3 14.8663 · A4 14.8768 B4 14.1041 → +5.05 %, guard holds
- e1k TTFT/64 (s): A0 0.2528 B0 0.2488 · B1 0.2483 A1 0.2500 · A2 0.2515 B2 0.2513 · B3 0.2499 A3 0.2492 · A4 0.2500 B4 0.2490 → +0.41 %, within 2 %

**R2** (A = `v_inproj_wide` off = R1, B = on), `r2/paired-ab.json`, **PASS**:
- e1k TPOT/256 (ms): A0 12.3233 B0 11.9727 · B1 11.9832 A1 12.3201 · A2 12.3335 B2 12.0051 · B3 12.0257 A3 12.3246 · A4 12.3448 B4 12.0186 → **+2.66 %**, 5/5 positive
- e100k TPOT/128 (ms): A0 14.1159 B0 13.8218 · B1 13.8276 A1 14.1773 · A2 14.1611 B2 13.8014 · B3 13.8248 A3 14.1148 · A4 14.1346 B4 13.8061 → +2.32 %, guard holds
- e1k TTFT/64 (s): A0 0.2551 B0 0.2462 · B1 0.2448 A1 0.2464 · A2 0.2478 B2 0.2455 · B3 0.2482 A3 0.2455 · A4 0.2451 B4 0.2467 → +0.65 %, within 2 %

## Identity (TASK §2.4; HEAD 2726561c, defaults = MTP on depth 2, exact verify; `r3/identity-{a,b}.json`)

The judge's call shape and warm-up, in two processes under the lock. Each decoded text is compared byte for byte with
judge trial 41's text for that cell (base 0d6d3c06, `…/trials/native-s3-kernel-attribution-a-full-1/e2e.json`; all
three repeats there are identical).

| cell | tokens | equal to trial 41 (r0, r1, r2) | TTFT s | TPOT ms |
|---|---|---|---|---|
| e1k/o1024 | 1024 | yes, yes, yes | 0.246 | 12.94 |
| e10k/o1024 | 1024 | yes, yes, yes | 3.834 (first e10k in the process; 1.969 on the 2nd) | 12.83 |
| e100k/o1024 | 1024 | yes, yes, yes | 24.632 | 15.26 |
| e1k/o8192 | 8192 | yes, yes, yes | 0.276 | 11.95 |
| e10k/o8192 | 8192 | yes, yes, yes | 3.887 (first e10k in the process) | 10.95 |
| e100k/o8192 | 8192 | yes, yes, yes | 24.719 | 14.20 |

Gate suite (p1024 / p4096 / p16384) ×128: HEAD MTP on, HEAD MTP off, base path (both switches off) MTP on, and base path
MTP off give identical token lists for all three prompts. So **MTP-on == MTP-off**, and HEAD == base path.

**First-e10k TTFT diagnostic** (`r3/ttft-probe-{off,on}.json`; evidence only). In a fresh process, the first e10k
request takes about 3.83 s with R1/R2 **off** (3.832 s, then 1.961 s) and with them on (3.839 s, then 1.964 s). It is a
first-use cost of the e10k shapes in this harness, independent of this change. The judge does not show it: trial 43
r0 e10k is 1.96 s, and so is trial 41 on base.

## Judge trials on 2726561ca22336dcd4bd497dd3ca2b7523119e53

- **fast** `native-verify-loop-mix-exact-a-fast-1` = **trial 42, SCREENED**, suite 68.24 s, 0 garbled. Cells
  (TTFT s / TPOT ms / request s): e1k 0.2465 / 12.333 / 12.86; e10k 1.9643 / 12.840 / 15.10; e100k 24.651 / 15.279 / 40.28.
- **full** `native-verify-loop-mix-exact-a-full-1` = **trial 43, ADMITTED**, suite **398.11 s** (−43.43 % vs the oMLX
  MTP-off baseline of 703.78 s), semantic PASS, 0 garbled, max RSS 42.65 GB. Requested 11:50:06Z, finished 12:14:37Z
  (dispatch + 70 min; the latest allowed start was dispatch + 185 min). Nothing was committed after it.

### Integration rule vs R = trial 41 (receipt values; `r3/integration.txt`)

| cell | R TTFT | C TTFT | 1.02 R | TTFT ok | R TPOT | C TPOT | Δ TPOT | TPOT ok | R req s | C req s | Δ req |
|---|---|---|---|---|---|---|---|---|---|---|---|
| e1k/o1024 | 0.2578 | 0.2544 | 0.2629 | yes | 13.438 | 12.308 | −8.41 % | yes | 14.01 | 12.85 | −8.29 % |
| e10k/o1024 | 1.9761 | 1.9602 | 2.0156 | yes | 14.029 | 12.848 | −8.42 % | yes | 16.33 | 15.11 | −7.47 % |
| e100k/o1024 | 24.8908 | 24.6445 | 25.3887 | yes | 16.305 | 15.259 | −6.41 % | yes | 41.60 | 40.25 | −3.24 % |
| e1k/o8192 | 0.2754 | 0.2722 | 0.2809 | yes | 13.002 | 11.924 | −8.29 % | yes | 106.77 | 97.94 | −8.27 % |
| e10k/o8192 | 1.9943 | 1.9810 | 2.0342 | yes | 11.883 | 10.909 | −8.19 % | yes | 99.33 | 91.34 | −8.04 % |
| e100k/o8192 | 24.9444 | 24.6463 | 25.4433 | yes | 15.144 | 14.160 | −6.50 % | yes | 148.99 | 140.63 | −5.61 % |

The rule holds in every cell, so `regressions: none`. Suite 398.11 ≤ 405.67, so **WIN**. The forecast was TPOT −6..−11 %
per cell and suite −5..−9 %. Measured: TPOT −6.4..−8.4 % and suite −6.77 %, inside the forecast.

## Self-check (TASK §5)

0. A full judge trial of the final HEAD has returned (trial 43). RESULT.md exists, and its last line is the marker.
   `worker_handoff` was run after writing it.
1. Representability was checked for 96/96 tensors. `array_equal` holds per call (R1 1344/1344, R2 560/560 + kprobe 84/84),
   for verify logits and state (26 cycles per rung), and for decode steps (36 per rung).
2. Token identity holds on the six full-length judge cells and on the gate prompts ×128; MTP-on == MTP-off.
3. Prefill is unchanged. `git diff 0d6d3c06..HEAD` adds only new functions to `kernels.py` (265+/0−). In `model_impl.py`,
   the only edit on a line the `pf` branch runs splits `low = (z @ down…).reshape(…).sum(axis=1)` into two statements.
   They issue the same ops, and `use16` is False whenever `pf` is true. The R2 branch needs
   `length == 1 or exact`, which prefill never satisfies. Measured TTFT moved −0.8..−1.5 % across all cells (the receipt
   numbers above), within the 2 % band.
4. The integration rule was checked cell by cell against trial 41 (table above).
5. No protected file was touched (diff is limited to `vendor/kernels.py` and `vendor/model_impl.py`, both in
   `source_change_paths`). The judge measured the exact final HEAD 2726561c, and nothing was committed after the full trial.
6. Front matter parses (checked with the TASK §4 command).

## Skills, wiki pages and recipes used

- Skills: `skills/enginetailor-profiling/SKILL.md`, `skills/metal-profile-report/SKILL.md`,
  `skills/enginetailor-measurement-design/SKILL.md` + `references/metal.md`, `skills/enginetailor-acceptance/SKILL.md`.
- Metal KernelWiki (`mwiki query`, outputs in `r0/kernelwiki-query{1,2}.txt`): `msl-gemv`, `mlx-float32-precision`,
  `msl-optimization`, `metal-memory-threadgroups`. These were hypotheses only; acceptance came from the judge.
- Recipes: `qmm-bm64-doubles-weight-tile-reuse` (the keep-the-accumulate-order, change-only-the-traffic pattern) and the
  Stage-2 draft `campaigns/inkling2-native-m5ultra/evidence/s2u3-salvage/r1/recipes/exact-speculative-verify-by-per-row-kernel-identity.md`.
- New recipe drafts (runs/**, uncommitted; local measurements, independently accepted by trial 43):
  `runs/native-verify-loop-mix-exact-a/r1/recipes/exact-gemv-t-bf16-transport-row-parallel.md` and
  `runs/native-verify-loop-mix-exact-a/r2/recipes/exact-gemv-wide-multivector-one-pass.md`.
- Third-party: MLX 0.32.4 (rev `36969c094354086e15d2a327a9c50feb20b9cf11`, intake-selected). The kernel bodies are
  copied from its `gemv.h` into `vendor/kernels.py` as `mx.fast.metal_kernel` sources; stock site-packages are untouched.

## Next (for the manager; not authorization)

- Remaining dense headroom from the T1 attribution: the verify is still around 17.3 ms at e1k against an 8.55 ms floor.
  Experts and the bf16 multirow gemvs run at 67–117 % of roof, so a further dense-gemv unit has little left. The open
  levers are elsewhere (MoE expert streaming and the verify's host encode, ~7.9 ms per cycle in `r2/gpu1cb.json`).
- The global smoke needs `torch` in the shared venv (an environment repair, done by the manager).

TASK-DONE native-verify-loop-mix-exact-a
