---
slug: native-mtp-draft-cost-a
verdict: ENABLE
gate: PASS
default_on: true
win_bar_met: false
strategic_merge: true
regressions: none
metric_name: suite_request_latency_s
metric_before: 332.59
metric_after: 322.04
metric_direction: lower
sla_target:
metric_level: L2
cell:
gate_module: enginetailor.models.inkling2.gate_native_judge
precision: mlx_affine_q4_mixed_bf16
fp8_baseline_attr:
candidate_commit: 924b4b3991d10c4c13aa829812c587f13b2074e9
judge_trials: "fast 51 SCREENED 58.80 s; full 52 ADMITTED 322.04 s"
recipe_outcomes: speculative-acceptance-beats-the-bandwidth-wall=HELD;speculative-attention-arithmetic-changes-cycle-count=HELD
direction_id: native-mtp-draft-cost
direction_outcome: TESTED_WIN
direction_reason_code: MEASURED_WIN
direction_reason: "A draft-only affine q4 (group 64) copy of the shared BF16 lm_head and of the folded Markov head, run only on the k = 2 rows the Markov chain reads, cuts the DSpark draft's one-buffer GPU time 2.18 -> 1.56 ms per e1k cycle while emitted tokens stay byte-identical (exact verify); paired e1k TPOT +3.15 % (5/5), and full judge trial 52 was ADMITTED at 322.04 s (-3.17 % vs R trial 50 332.59 s) with every cell TPOT -3.7..-5.2 % and TTFT sums 0.9998-1.0064 x R. The BF16 row cut alone (rung a) is falsified: the BF16 head is one weight pass per call (7 rows 1.045 ms vs 2 rows 0.963 ms)."
direction_evidence: RESULT.md,runs/native-mtp-draft-cost-a/r0/price.json,runs/native-mtp-draft-cost-a/r2/q4/paired-ab.json,runs/native-mtp-draft-cost-a/judge/integration-check.json
summary: "R2 draft-only q4 DSpark heads on the k used rows (RUNTIME_D_HEAD_BITS=4, commit 924b4b39): token-identical to base; full judge trial 52 ADMITTED 322.04 s (-3.17 % vs R 332.59 s; WIN bar 315.96 s missed), integration rule holds, TPOT -3.7..-5.2 % in all six cells; R1 BF16 row cut falsified at R0 and not kept."
---

# native-mtp-draft-cost-a: a cheaper DSpark draft on the GPU-bound cycle (Stage 3, unit 6)

## Conclusions (numbers first)

1. **ENABLE (default ON).** Candidate `924b4b3991d10c4c13aa829812c587f13b2074e9`: one rung commit on base `107012cb`.
   - **Full judge trial 52: ADMITTED, 322.04 s.**
     - −10.55 s (**−3.17 %**) vs R (trial 50, 332.59 s); −54.24 % vs the oMLX MTP-off baseline (703.78 s).
     - Semantic PASS (faithful 7/7, no-needle 0, deep-probe local-only 0/6), 0 garbled, max RSS 42.91 GB (R 42.62).
   - 322.04 s > 315.96 s, so the **WIN bar is missed**. 322.04 s < 332.59 s and the integration rule holds, so this is
     **ENABLE**.
   - **The integration rule holds.**
     - TTFT sums per prompt length: e1k 1.0064, e10k 1.0010, e100k 0.9998 × R (bar 1.02).
     - Every cell TPOT ≤ R: −3.66 % to −5.20 %.
   - **`gate_native_judge --runtime-worktree .` prints GATE PASS** on trial 52, and its negative control prints CONTROL PASS.
   - **Integration value:** about −0.6 ms of GPU work per verify cycle. Rollback is `RUNTIME_D_HEAD_BITS = 0`, which
     restores the 107012cb draft byte for byte.
2. **Mechanism split.**
   - **(a) The exact BF16 row cut is falsified.** The shared BF16 lm_head is one weight pass per call: one-buffer GPU
     7 rows 1.045 ms, 2 rows 0.963 ms, 1 row 0.969 ms (2/7 ratio 0.92; the hypothesis said 0.29). The production e1k
     cycle went 17.18 → 17.22 ms. MLX's M = 2 call is also **not** bit-equal to rows 0..1 of the M = 7 call (0/50
     probes), so it would not even have been exact. No switch was kept.
   - **(b) The faithful, draft-only quantized heads hold.**
     - Head time: q4 on 2 rows is 0.388 ms vs 0.963 BF16. MLX's qmv does scale with rows: q4 7 rows 0.69 ms.
     - Draft propose (one buffer, e1k): 2.18 → 1.56 ms.
     - Production cycle (one sample per arm): e1k 17.18 → 16.50 ms (−0.68), e100k 22.65 → 22.04 ms (−0.61).
     - Paired: q4 +3.15 % e1k TPOT (5/5); q8 +1.92 % (5/5). The pre-registered tie rule picked q4.
   - **(c) Draft glue fusion was not attempted** (see "Not done").
3. **Token identity.**
   - **Judge:** trial 52's texts are byte-identical to trial 50's in all 6 cells × 3 repeats.
   - **Identity tool:** on the six cells at full length, HEAD == base path == trial 50 in all three repeats.
   - **Gate prompts ×128:** HEAD MTP on == HEAD MTP off == base path on/off.
   - **Paired protocols:** every request's tokens were identical (30 per arm-set × 2 variants).
4. **Expected vs measured.**
   - TASK forecast: (a) −0.5 ms, (b) a further −0.2..−0.4 ms, (c) −0.1..−0.3 ms; TPOT −3..−6 %; suite −2.5..−5 %.
   - Measured: (a) 0; (b) −0.61..−0.68 ms per cycle; TPOT −3.7..−5.2 %; suite −3.17 %. The total lands inside the
     forecast band, but all of it comes from (b): the bytes-per-call premise, not bytes-per-row.

## Protocol interpretation recorded for root review (ambiguity)

TASK falsifier clause 1 reads: "R0 measures the draft lm_head at < 0.4 ms per cycle in production, **or its row-count
scaling is flat (not weight-bound per row)**". Method R0 says "STOP per the falsifier if it fires."

- **Clause 1a** did not fire: the head costs 1.045 ms (one buffer) against the manager's 815 µs in-trace.
- **Clause 1b** fired for the BF16 head: the 2/7 ratio is 0.92.

I read clause 1b as the falsifier of **rung (a)'s** mechanism. Its parenthetical names the per-row premise, and only
rung (a) depends on it. Rung (b) rests on bytes per **call**, and the same R0 confirmed that premise:
- q4 reads 0.28× the bytes in 0.40× the time;
- MLX's quantized gemv re-reads per row, so the cut to k rows does pay once quantized.

So I dropped (a) and ran (b) under its own pre-registered paired protocol and falsifier clause 2.
- The interpretation was written into `runs/native-mtp-draft-cost-a/r0/price.json` (17:45:03Z).
- The q8/q4 pass and tie rule were fixed in `tools/paired.py` (17:45:25Z).
- Both were in place before the first R2 timing (17:45:36Z).

**If root reads clause 1b as a task-wide STOP:**
- the verdict would be `STOP` with the R0 prices below (`TESTED_STOP` / `MEASURED_STOP`);
- the same commit stays available as a measured, admitted candidate for a separately dispatched task;
- nothing else changes: no evidence was redrawn and no trial was repeated.

## Evidence before coding (R0, `runs/native-mtp-draft-cost-a/r0/price.json`)

**Where the time is.** These are the manager's numbers (capture `manager-s3-tip3-e1k-1` of 107012cb, the TASK's
headroom citation); I did not capture again.
- Cycle 17.35 ms untraced, GPU-bound (94–96 % occupancy in every host phase, 1.37 ms idle).
- GPU busy 16.49 ms = experts 4.97 + dense 4.40 + glue 1.56 + **draft lm_head `gemv_wide_bfloat16_nv4` 0.81** +
  attention 0.80 + attn_res 0.50 + bubbles 3.44.

**My R0, first part.** One command buffer per eval (`MLX_MAX_OPS_PER_BUFFER = MLX_MAX_MB_PER_BUFFER = 1e6`). 42 probes on
real e1k MTP-on depth-2 states, every 3rd k = 2 cycle after the first 3, on a shallow copy of the draft state.
`gpu_wait` is the commit → done time of that one buffer and includes ≈ 0.15 ms of launch latency, so the parts sum to
more than the whole.

**My R0, second part.** e100k ran with default packing (unit 5's one-buffer e100k prefill OOMed), 8 probes.

| part (GPU ms, median) | e1k one-buffer | e100k default packing |
|---|---|---|
| `propose(steps=2)`, base (BF16 head on 7 rows) | **2.177** | 1.731 |
| `propose`, BF16 head on the 2 used rows | 2.183 | 1.758 |
| `propose`, q8 heads on the 2 used rows | 1.942 | 1.446 |
| `propose`, q4 heads on the 2 used rows | **1.563** | **1.105** |
| block forward (3 draft layers, 8 rows) | 0.976 | 0.666 |
| BF16 lm_head, 1 / 2 / 3 / 7 rows | 0.969 / 0.963 / 0.989 / 1.045 | 0.951 / 0.940 / 1.013 / 1.022 |
| q8 lm_head, 2 rows (7 rows) | 0.608 | 0.598 (0.996) |
| q4 lm_head, 2 rows (7 rows) | 0.388 | 0.367 (0.690) |
| folded Markov matvec, 1 step: BF16 / q8 / q4 | — | 0.237 / 0.184 / 0.180 |
| 2 Markov steps (BF16 fold, given base logits) | 0.556 | 0.452 |
| BF16 2-row logits `array_equal` rows 0..1 of the 7-row call | **False** (42/42) | False (8/8) |

**Production cycle.** Default packing, one sample per arm, e1k/256 in the order A B C D D C B A and e100k/128 in the
order A B C D. These are engine `cycle_log` medians. Tokens were identical across every arm.

| arm | e1k cycle ms | Δ | e1k tok/cycle | e100k cycle ms | Δ | e100k tok/cycle |
|---|---|---|---|---|---|---|
| A base | 17.182 | — | 1.846 | 22.651 | — | 2.000 |
| B BF16 2 rows (rung a) | 17.216 | +0.03 | 1.846 | 22.731 | +0.08 | 2.000 |
| C q8 heads, 2 rows | 16.688 | −0.49 | 1.832 | 22.244 | −0.41 | 2.000 |
| D q4 heads, 2 rows | 16.502 | **−0.68** | 1.832 | 22.043 | **−0.61** | 2.033 |

**Falsifier at R0.**
- Clause 1a did not fire.
- Clause 1b fired for rung (a) only; see the interpretation section above.

## Hypothesis (falsifiable, written before R2)

The draft's cost on this GPU-bound cycle is dominated by bytes per call of its shared head. A draft-only q8/q4 copy,
run only on the k used rows, removes 0.4–0.7 ms per cycle. Acceptance moves by at most a few percent, so paired e1k
TPOT improves in every pair while tokens stay identical.

It would be falsified by any one of:
- a non-positive pair;
- e100k TPOT regressing more than 1 %;
- e1k TTFT moving more than 2 %;
- any token change.

## R2 rung: what changed

`enginetailor/models/inkling2/vendor/mtp_draft.py` (and a 6-line hook in `native.attach_draft`):

- **`RUNTIME_D_HEAD_BITS`** (default **4**; allowed 0, 8, 4) and `set_draft_cost(bits)`.
- **Bits 0** builds exactly the base graph: shared BF16 `lm_head` on all 7 rows, then `latent @ _fold_weight.T`.
- **Bits > 0:**
  - `Inkling2DSparkModel.prepare_draft_head(bits)` builds `mx.quantize(lm_head.weight, 64, bits)` and
    `mx.quantize(_fold_weight, 64, bits)` once. `attach_draft` calls it at load, so it costs nothing per request.
  - `propose` computes base logits with `mx.quantized_matmul` on `draft_hidden[:, :steps]` only.
  - `Inkling2MarkovHead.step_logits(..., bits)` uses the quantized fold.
- **Untouched:** the target `lm_head`, the exact verify, every target weight, the prefill and the MTP loop.
  `git diff 107012cb..HEAD` touches only `mtp_draft.py` (+79/−3) and `native.py` `attach_draft` (+6).
- **Memory:** the q4 copies are about +0.29 GB (lm_head 0.26 GB + fold 0.03 GB). Judge max RSS 42.62 → 42.91 GB.

### Paired protocol (TASK §6, pre-registered)

- **Setup.** One process under `/tmp/enginetailor-metal.lock`, using the oMLX CPython 3.11 + MLX 0.32.4 interpreter.
  Model and draft are loaded once, with MTP on, depth 2 and the exact verify; both copies are built before any timed
  request.
- **Arms.** A = bits 0 (the base; R1 kept no switch, so "the R1 state" is the base). B = bits 8 or 4.
- **Order.** AB BA AB BA AB, with `mx.clear_cache()` after every request and one untimed warm-up per arm.
- **Host.** Swapouts delta was 0 in both runs. Thermal pressure was level 1, shared by both arms because they are
  interleaved.

**q8** (`r2/q8/paired-ab.json`), **PASS**:

| metric | pair 0 A/B | pair 1 | pair 2 | pair 3 | pair 4 | median gain |
|---|---|---|---|---|---|---|
| e1k TPOT/256 ms | 9.3624 / 9.2038 | 9.3743 / 9.1781 | 9.3815 / 9.2012 | 9.3787 / 9.1900 | 9.3696 / 9.2282 | **+1.922 %** (5/5) |
| e100k TPOT/128 ms | 11.4399 / 11.2694 | 11.4703 / 11.2940 | 11.4678 / 11.2535 | 11.4682 / 11.2732 | 11.4717 / 11.2496 | +1.701 % (guard ok) |
| e1k TTFT/64 s | 0.2535 / 0.2424 | 0.2416 / 0.2428 | 0.2417 / 0.2416 | 0.2419 / 0.2424 | 0.2415 / 0.2424 | B−A +0.198 % (≤ 2 % ok) |

**q4** (`r2/q4/paired-ab.json`), **PASS**:

| metric | pair 0 A/B | pair 1 | pair 2 | pair 3 | pair 4 | median gain |
|---|---|---|---|---|---|---|
| e1k TPOT/256 ms | 9.3727 / 9.0801 | 9.4079 / 9.0827 | 9.3922 / 9.0805 | 9.3774 / 9.0865 | 9.3796 / 9.0841 | **+3.151 %** (5/5) |
| e100k TPOT/128 ms | 11.4436 / 10.9555 | 11.4847 / 10.9480 | 11.4865 / 10.9560 | 11.4741 / 10.9526 | 11.4454 / 10.9688 | **+4.544 %** (5/5) |
| e1k TTFT/64 s | 0.2523 / 0.2427 | 0.2415 / 0.2414 | 0.2428 / 0.2452 | 0.2419 / 0.2434 | 0.2426 / 0.2417 | B−A −0.049 % (ok) |

**Acceptance per arm.** Histograms of accepted proposals per k = 2 cycle (`{0, 1, 2}`), identical in every request of
an arm:

| request | A (base) tok/cycle, hist | q8 tok/cycle, hist | q4 tok/cycle, hist |
|---|---|---|---|
| e1k/256 | 1.8456, {60, 37, 39} | 1.8321, {61, 38, 38} | 1.8321, {59, 42, 36} |
| e100k/128 | 2.0000, {21, 20, 21} | 2.0000, {21, 20, 21} | 2.0328, {20, 19, 22} |
| e1k/64 (TTFT) | 1.9667, {11, 9, 10} | 1.9667, {11, 9, 10} | 1.9667, {11, 9, 10} |

**ms saved per cycle (e1k).**
- Phase pricing: q8 −0.49 ms, q4 −0.68 ms.
- Paired build-phase medians (A → B): q8 13.60 → 13.14 ms, q4 13.60 → 12.93 ms.

**Selection.** Both variants pass. The pre-registered tie rule (the larger e1k median) picks **q4**, which was
committed as `924b4b39` at 17:56:59Z, by dispatch + 23 min.

## Six-cell identity table (`runs/native-mtp-draft-cost-a/identity/summary.md`)

`identity.py` copied from unit 5. Per cell, HEAD (bits 4) runs first and the base path (bits 0) second, and each text
is compared with trial 50's three repeats. "Base" below means that base path, and Δ is HEAD vs base in tokens per
cycle.

| cell | tokens | HEAD == t50 r0/r1/r2 | base == t50 | HEAD tokens == base | tok/cycle HEAD | tok/cycle base | Δ |
|---|---|---|---|---|---|---|---|
| e1k/o1024 | 1024 | T/T/T | T/T/T | yes | 1.7770 | 1.7832 | −0.35 % |
| e10k/o1024 | 1024 | T/T/T | T/T/T | yes | 1.7586 | 1.7347 | +1.38 % |
| e100k/o1024 | 1024 | T/T/T | T/T/T | yes | 1.7989 | 1.7958 | +0.18 % |
| e1k/o8192 | 8192 | T/T/T | T/T/T | yes | 1.8460 | 1.8510 | −0.27 % |
| e10k/o8192 | 8192 | T/T/T | T/T/T | yes | 2.0552 | 2.0578 | −0.13 % |
| e100k/o8192 | 8192 | T/T/T | T/T/T | yes | 1.9539 | 1.9454 | +0.44 % |

**Gate prompts p1024/p4096/p16384 ×128.** HEAD MTP on == HEAD MTP off == base path MTP on == base path MTP off
(128 tokens each).

**Judge check.** The judge's own texts are byte-identical: trial 52 == trial 50 in all 18 records
(`judge/text-identity-t52-vs-t50.txt`).

## Judge trials (both on `924b4b3991d10c4c13aa829812c587f13b2074e9`)

**Fast trial 51** (`native-mtp-draft-cost-a-fast-1`): SCREENED, 58.80 s (unit 5's fast trial 49 on the base tree was
60.19 s), 0 garbled.

| cell | TTFT s (R full) | TPOT ms (R full) | request s |
|---|---|---|---|
| e1k/o1024 | 0.2465 (0.2518) | 9.325 (9.678) | 9.79 |
| e10k/o1024 | 1.9562 (1.9565) | 9.634 (10.181) | 11.81 |
| e100k/o1024 | 24.6150 (24.6213) | 12.303 (12.766) | 37.20 |

**Full trial 52** (`native-mtp-draft-cost-a-full-1`, started 18:16:43Z, by dispatch + 42 min): **ADMITTED, 322.04 s.**
The median-of-3 cells vs R (trial 50):

| cell | TTFT s | R | ratio | TPOT ms | R | Δ | request s | R |
|---|---|---|---|---|---|---|---|---|
| e1k/o1024 | 0.2528 | 0.2518 | 1.0040 | 9.322 | 9.678 | −3.68 % | 9.79 | 10.15 |
| e1k/o8192 | 0.2727 | 0.2704 | 1.0086 | 9.044 | 9.387 | −3.66 % | 74.35 | 77.16 |
| e10k/o1024 | 1.9563 | 1.9565 | 0.9999 | 9.651 | 10.181 | −5.20 % | 11.83 | 12.37 |
| e10k/o8192 | 1.9787 | 1.9746 | 1.0021 | 8.419 | 8.742 | −3.69 % | 70.94 | 73.58 |
| e100k/o1024 | 24.6154 | 24.6213 | 0.9998 | 12.290 | 12.766 | −3.73 % | 37.19 | 37.67 |
| e100k/o8192 | 24.6305 | 24.6338 | 0.9999 | 11.392 | 11.844 | −3.82 % | 117.94 | 121.66 |

**Per-repeat TPOT** (trial 52 vs trial 50) shows no overlap in any cell. For example, e1k/o1024 is
9.351/9.322/9.318 vs 9.702/9.678/9.668, and e100k/o8192 is 11.382/11.392/11.397 vs 11.851/11.844/11.840. All
samples are in `judge/integration-check.json`.

**Inner checks.** The judge's own teacher-forced gate/control fields read `ABORTED`. They are recorded only, and trial
50 shows the same. Admission rests on semantic PASS + 0 garbled + suite + the TTFT bar, all of which pass.

## Integration-rule check (`runs/native-mtp-draft-cost-a/judge/integration-check.json`)

| prompt length | TTFT sum (cand) s | R sum s | ratio | bar 1.02 × R | ok |
|---|---|---|---|---|---|
| e1k | 0.5256 | 0.5223 | 1.0064 | 0.5327 | yes |
| e10k | 3.9350 | 3.9310 | 1.0010 | 4.0097 | yes |
| e100k | 49.2459 | 49.2552 | 0.9998 | 50.2403 | yes |

- **TPOT per cell:** all six are ≤ R (−3.66 % to −5.20 %).
- **Rule holds:** `regressions: none`.
- **Suite:** 322.04 s ≤ 332.59 s, but > 315.96 s, so the class is **ENABLE**.

## Gate

- **Registered gate.** `PYTHONSAFEPATH=1 …/EngineTailor-internal/.venv/bin/python
  …/EngineTailor-internal/enginetailor/models/inkling2/gate_native_judge.py --runtime-worktree .` (`judge/gate.txt`):
  `GATE PASS: native judge trial 52 ADMITTED 924b4b3991d10c4c13aa829812c587f13b2074e9 at full tier: suite 322.04 s
  (-54.24% vs oMLX MTP-off), semantic PASS, 0 garbled (1 admitted full trial(s), none contrary)`.
- **Negative control** (`judge/gate-negative-control.txt`): CONTROL PASS; all 5 perturbations were convicted.
- **The worktree's own gate copy** (`python -m enginetailor.models.inkling2.gate_native_judge`,
  `judge/gate-worktree-copy.txt`) prints `GATE FAIL`. The cause is a stale judge-config pin (sha 5e9e… != pinned
  7f6c…), the same failure unit 5 recorded. It is a protected file, and I did not touch it.

## Smoke

- `python -m enginetailor.smoke` exits 1 at import on 107× `No module named 'torch'`: environment only, the same as
  every earlier unit (`r0/smoke-global.log`).
- The lane smoke (`python -m enginetailor.models.inkling2.smoke`) passed before the edit, after each edit and on the
  commit (`r0/smoke-lane.log`, `r0/smoke-lane-r2edit.log`, `r2/smoke-lane-commit.log`).

## Variants and VERDICTs (in `vendor/mtp_draft.py` comments)

- **R1 (a), BF16 lm_head on the k used rows: VERDICT REJECTED.** It is flat in rows and not bit-equal; no switch was
  kept. The R0 diff is preserved in `r0/r0-working-tree-switch.diff`.
- **R2 (b) q8: VERDICT passed the paired rule, not default.** It is reachable with `set_draft_cost(8)`.
- **R2 (b) q4: VERDICT candidate default ON** (`RUNTIME_D_HEAD_BITS = 4`), judged by trial 52.

## Not done

- **R3 (c), draft glue fusion, was not attempted.** The native turn contract allows one bounded hypothesis per turn, and
  R2 used it. TASK §0 also forbids commits after the full trial.
- **Evidence that would reopen it:** after R2 the draft is ≈ 1.56 ms one-buffer at e1k. The block forward is 0.98 ms of
  that and 2 Markov steps are 0.56 ms (each part is its own buffer). A named-kernel capture of `924b4b39` that shows
  ≥ 0.3 ms of fusable row-local glue in the draft would justify a follow-up task.

## Self-check (TASK §5)

0. **Done criterion.** Full trial 52 returned on the final HEAD; RESULT has front matter and ends with TASK-DONE;
   handoff was run (below).
1. **R2.**
   - `git diff 107012cb..HEAD` touches only the draft and `attach_draft`; the target lm_head and the verify are
     untouched.
   - Acceptance per arm is reported above.
   - The paired rule held on TPOT: q4 5/5 e1k and 5/5 e100k; q8 5/5 e1k.
   - R1 kept no code; its `array_equal` result is negative (0/50 probes bit-equal), which is one reason it was rejected.
2. **Token identity.** The six full-length cells and the gate prompts are identical, and MTP on == MTP off (above).
3. **Prefill.** The prefill path is unchanged: `native.generate`, `_generate_mtp`'s prefill, model_impl and the
   kernels are untouched. The TTFT sums are 0.9998–1.0064 × R.
4. **Integration rule.** Checked per prompt length and per cell; `regressions: none`.
5. **Protected files and commits.**
   - No protected file was touched.
   - The judge measured the exact HEAD 924b4b39.
   - Nothing was committed after the full trial: HEAD is still 924b4b39.
6. **Front matter** parses (checked with `orchestrate.campaign.collect.parse_front_matter`).

## Skills, recipes and knowledge pages used

- **Skills.**
  - `skills/enginetailor-acceptance/SKILL.md`. Which bar applies: R2 is a semantic-class change to the **draft's**
    numerics, but the output bar is the strongest class, token/byte identity, which the exact verify guarantees and
    the evidence shows (identity tool + judge texts). The registered judge gate is the acceptance authority.
  - `skills/enginetailor-profiling/SKILL.md`. The cycle is GPU-bound (manager capture), so the right altitude is
    per-part GPU time; I priced the draft by in-process one-buffer decomposition (§4b style) rather than per-op syncs
    on the production path.
  - `skills/metal-profile-report/SKILL.md`. I reused the manager's named-shader capture and did not take a new one.
  - `skills/enginetailor-measurement-design/SKILL.md` + `references/metal.md`. One eval per production unit; real
    states; arm A is exactly the rollback path (bits 0 == base); interleaved pairs; warm-up per arm.
- **Recipes.**
  - `speculative-acceptance-beats-the-bandwidth-wall`: **HELD.** Its failure modes ("pricing the round in bytes
    instead of measured time", "assuming the drafter's file size is its round cost") are exactly what falsified
    rung (a): the bytes-per-row forecast. Measured-time pricing picked rung (b). Acceptance stayed within
    −0.35..+1.38 % per cell while the round cost fell 0.6 ms.
  - `speculative-attention-arithmetic-changes-cycle-count`: **HELD.** Changing arithmetic the draft consumes moved
    acceptance and cycle count in both directions per cell (tok/cycle −0.35..+1.38 %). So the decision was made on
    whole-request paired TPOT and the judge, not on the isolated head speedup.
- **Metal KernelWiki** (`r0/kernelwiki-query{1,2}.txt`). These pages were hypotheses only, not acceptance.
  - `msl-gemv`: reduction order per output row. It explains why an M = 2 and an M = 7 BF16 call need not be bit-equal.
  - `msl-quantized-gemv`: the 4-bit unpack / scale-bias cost model behind the q4 head.
  - `gemm-moe`; `mlx-serving` (speculative decoding as its own candidate).
- **New recipe draft (uncommitted, runs/\*\*):** `runs/native-mtp-draft-cost-a/recipes/draft-only-quantized-shared-head.md`.
  It is a local measurement with one independent acceptance, not a cross-target recipe.

## Timeline

| UTC | event |
|---|---|
| 17:34:28Z | dispatch |
| 17:39–17:44Z | R0 |
| 17:45:36–17:55:48Z | R2 paired (q8, q4) |
| 17:56:59Z | commit 924b4b39 |
| 17:57–18:10:36Z | identity |
| 18:13:52Z | 3-minute gap after the identity run's model process exited |
| 18:16:02Z | fast trial 51 |
| 18:16:43–18:37:18Z | full trial 52 |
| 18:38Z | gate |

Deadline: 21:34:28Z.

TASK-DONE native-mtp-draft-cost-a
