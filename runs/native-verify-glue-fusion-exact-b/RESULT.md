---
slug: native-verify-glue-fusion-exact-b
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: "e1k/o1024 TTFT 0.2535 s = 1.0256 x R (trial 45 0.2472 s; bar 1.02 x R = 0.2521 s), on a byte-unchanged prefill path; the other five cells TTFT <= 1.0004 x R; all six cells TPOT <= R (-2.1..-3.6 %)"
metric_name: suite_request_latency_s
metric_before: 360.95
metric_after: 351.90
metric_direction: lower
sla_target:
metric_level: L2
cell:
gate_module: enginetailor.models.inkling2.gate_native_judge
precision: mlx_affine_q4_mixed_bf16
fp8_baseline_attr:
candidate_commit: f5538fb08846688eb85ec3ed68a2a79c993d9507
judge_trials: "fast 46 SCREENED 62.56 s; full 47 ADMITTED 351.90 s"
recipe_outcomes: none
direction_id: native-verify-dispatch-overhead
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: "Two bit-exact rungs on decode and exact verify, the attention output gate as a pass-2 epilogue (RUNTIME_G_XGATE) and the loop-message tail in two launches (RUNTIME_G_LTAIL), remove 192 of 1883 verify primitives at 4.0-4.6 us each. Every paired e1k pair was positive. Full judge trial 47 was ADMITTED at 351.90 s (-2.51 % vs R 360.95 s) with TPOT down 2.1-3.6 % in all six cells. The pre-registered integration rule still fails on one cell: e1k/o1024 TTFT is 1.0256 x R, on a prefill path the change does not touch."
direction_evidence: RESULT.md,runs/native-verify-glue-fusion-exact-b/r0/price.json
direction_reopen_trigger: "A same-session paired e1k TTFT comparison of f5538fb0 against a0d621d8, or an e1k TTFT tolerance pre-registered from A/A repeats 1-2 (judge/recipes/e1k-ttft-repeat-position-bimodal.md), showing the e1k/o1024 TTFT miss is within noise. Then f5538fb0 qualifies as ENABLE: suite 351.90 s < 360.95 s and every TPOT <= R."
summary: "R1a (XGATE) + R2 (LTAIL) exact rungs, 1883 -> 1691 verify primitives, token-identical to base; full judge trial 47 ADMITTED 351.90 s (-2.51 % vs R 360.95 s), all TPOT -2.1..-3.6 %, but e1k/o1024 TTFT 1.0256 x R fails the pre-registered 1.02 x R integration rule, so STOP."
---

# native-verify-glue-fusion-exact-b: fewer, fused dispatches in the exact verify cycle (Stage 3, unit 3b)

## Conclusions (numbers first)

1. **STOP.** The pre-registered integration rule fails on one cell. The candidate itself was ADMITTED.
   - Candidate `f5538fb08846688eb85ec3ed68a2a79c993d9507`: three rung commits on base `a0d621d8`.
     - R1a `97cdec70` is on by default. It also carries the R1 code, default OFF.
     - R2 `efb33a73` is on by default.
     - R3 `f5538fb0` is default OFF, so the default path is the same as at `efb33a73`.
   - **Full judge trial 47: ADMITTED, 351.90 s.** That is −9.05 s (**−2.51 %**) against R, trial 45 (360.95 s), and −50.00 %
     against the oMLX MTP-off baseline (703.78 s).
     - Semantic PASS, 0 garbled, max RSS 42.62 GB.
     - Suite < 360.95 s meets the ENABLE bar. It misses the WIN bar of 342.90 s.
   - **TPOT ≤ R in all six cells**, at −2.12 % to −3.59 %.
   - **TTFT ≤ 1.02 × R in five of six cells.**
   - The exception is **e1k/o1024: 0.2535 s = 1.0256 × R** (bar 0.2521 s, missed by 1.4 ms). TASK §4 says: "integration
     rule fails → STOP". That is the verdict, and the trial was neither re-run nor overridden.
2. **The failing cell is on a path this change does not touch.** These are measured facts; the cause is inferred.
   - `git diff a0d621d8..f5538fb0` touches only `vendor/kernels.py` and `vendor/model_impl.py`.
   - Every new branch is gated off prefill:
     - `_mix_messages`: `use16` requires `not pf`;
     - XGATE: `exact and out.ndim == 3`, the exact verify only;
     - XSTACK is off.
   - The e1k/o1024 TTFT is bimodal by repeat position in every judge trial:

     | trial | tree | e1k/o1024 TTFT samples | median |
     |---|---|---|---|
     | 41 | an earlier tree | 0.2400, 0.2555, 0.2544 s | 0.2544 s |
     | 45 | base, = R | 0.2381, 0.2472, 0.2575 s | 0.2472 s, a low draw |
     | 47 | this candidate | 0.2392, 0.2535, 0.2538 s | 0.2535 s |

     - Repeat 0 follows the warm-up. Repeats 1 and 2 follow an e100k/o8192 request.
     - Repeat 0 of the candidate is +0.46 % vs R.
   - The task's own paired e1k TTFT guard measured −0.10 % (R1a) and +0.03 % (R2), both medians of 5 same-session
     pairs.
   - Fast trial 46 vs fast trial 44 (base): e1k/o1024 TTFT 0.2452 vs 0.2447 s.
   - Evidence: `runs/native-verify-glue-fusion-exact-b/judge/integration-check.json`; measurement recipe at
     `judge/recipes/e1k-ttft-repeat-position-bimodal.md`.
3. **The mechanism held.** These are measured, paired results, MTP on, depth 2.

   | rung | primitives removed per verify cycle | µs saved per removed primitive | e1k TPOT/256 | e100k TPOT/128 |
   |---|---|---|---|---|
   | R1a | 48 | 4.63 | +1.12 % (5/5 positive) | +0.55 % |
   | R2 | 144 | 4.03 | +2.95 % (5/5 positive) | +2.38 % |

   - R1 (strided q/rel/sink, 0.57 µs per removed primitive) and R3 (`_pre` stack view, one negative pair) were REJECTED
     by the pre-registered rule and stay default OFF with VERDICTs.
4. **Exact.** Every rung is `array_equal` per call. Logits, taps, KV rows and conv-state rows are `array_equal` over 26
   verify cycles and 36 decode steps per rung. The final HEAD is token-identical to base trial 45's text:
   - on all six judge cells at full length, in 3 of 3 repeats;
   - on the gate prompts p1024, p4096 and p16384 ×128, with MTP on == MTP off and HEAD == base path.
5. **Gate.**
   - `gate_native_judge --runtime-worktree .`, run from the control checkout (the invocation the campaign specs
     prescribe), prints: `GATE PASS: native judge trial 47 ADMITTED f5538fb0… at full tier: suite 351.90 s (-50.00% vs
     oMLX MTP-off), semantic PASS, 0 garbled (1 admitted full trial(s), none contrary)` (`judge/gate.txt`).
   - The negative control prints CONTROL PASS (`judge/gate-negative-control.txt`).
   - Ambiguity recorded: the lane's own copy of `gate_native_judge.py`, as inherited unchanged from base `a0d621d8`,
     prints `GATE FAIL: judge config ... changed` (`judge/gate-worktree-copy.txt`).
     - The cause is a stale pin: main re-pinned the judge config in `a35b12ea` ("re-pin the judge config after the
       arm-settle fix (pin only)").
     - That is not a verdict on the candidate. The protected file was not edited.

## Evidence before coding (R0) and headroom

- Manager capture `manager-s3-tip2-e1k-1` on base `a0d621d8` (227,644 named shader rows, 100 % of buffers):
  - e1k cycle 19.19 ms untraced;
  - GPU busy 16.89 ms = named kernels 12.75 ms + **in-buffer non-kernel 4.15 ms over ~1,418 dispatches** (~2.9 µs
    each);
  - glue 1.40 ms in 799 dispatches; attn_res 0.50 ms in 88.
  - This is the dispatch-bound wall share this task attacks. Top named class: CustomKernel (1,301 of 1,883 labels).
- Price per dispatch is not re-measured (TASK §2.1). It is unit 3's production-packing price, a median of
  2.41 µs/dispatch (pairs 2.41/2.39/2.42/2.47 µs, plus one −11.4 µs warm-up outlier), copied into `r0/price.json`.
- R0 re-census of base (`r0/census.json`, `r0/census-table.md`): verify **1882** primitives, draft proposal **203**.
  The rung check harness counts 1883 for the same tree, one extra label.

| # | chain (site) | labels / cycle | row-local | plan | outcome |
|---|---|---|---|---|---|
| 1 | attention `Contiguous` q / rel / sink | 144 | yes (copies) | read strided in pass 1 | R1 REJECTED: concurrent siblings of KV publish, 0.57 µs each |
| 2 | gate · sigmoid output cast | 48 | yes | pass-2 epilogue | **R1a PASS** |
| 3 | loop-message tail Sum + bf16 round trip | 96 | per output element | first `gemv_t` epilogue | **R2 PASS** (with #4) |
| 4 | loop-message tanh mix after gain/forget `gemv_t` | 48 | per column pair | second `gemv_t` epilogue | **R2 PASS** |
| 5 | KV publish `SliceUpdate` | 96 | yes | needs in-place output | not attempted |
| 6 | `_post` RMSNorm | 48 | row reduction | — | not attempted |
| 7 | rel `Matmul` (K = 16) | 48 | per row | — | not attempted |
| 8 | `_pre` stack (Concatenate) | 24 | copy | mixture view | R3 REJECTED: one negative pair |

- Fusible row-local labels: 360 ≥ 250, so the R0 falsifier did not fire.
- Caveat measured in R1: the label count is not the critical-path dispatch count.
- KernelWiki (`r0/kernelwiki-query1.txt`, `-query2.txt`, `r3/kernelwiki-query.txt`):
  - `fusion` and `mlx-execution`: fuse only what the trace says is dispatch-bound.
  - `mlx-async-evaluation`: dependency-chain latency vs independent throughput. This matched R1, where removed sibling
    copies were off the critical path.
  - `mlx-custom-rms`: a strided custom read beats an explicit copy. It held in direction only, in R3.

## Per rung (raw paired samples, order AB BA AB BA AB; A = switch off, B = on)

The values listed are e1k TPOT over 256 tokens, in ms. Rule (TASK §6): every e1k pair positive, median > 0, e100k
TPOT/128 not worse than 1 %, e1k TTFT within 2 %, and median cycle saving ≥ 1.5 µs × removed.

- **R1 `RUNTIME_G_XSTRIDE`** (code in `97cdec70`, default OFF). 1883 → 1691 (−192). `array_equal`: per call 240/240 (e1k)
  and 96/96 (e100k); 17 + 9 cycles; 36 decode steps.
  - A 10.539 10.484 10.502 10.535 10.552
  - B 10.442 10.466 10.469 10.463 10.494
  - gain +0.92 +0.18 +0.32 +0.68 +0.55 %; cycle saving median 0.109 ms = **0.57 µs per removed primitive** (< 1.5)
  - e100k −0.83 % median
  - **REJECTED** (`r1/rule.json`).
- **R1a `RUNTIME_G_XGATE`** (`97cdec70`, default ON). 1883 → 1835 (−48). `array_equal`: per call 240/240 and 96/96;
  cycles 17 + 9; decode 36; e1k MTP-off tokens ×128 identical.
  - A 10.574 10.560 10.564 10.577 10.554
  - B 10.467 10.441 10.442 10.444 10.436
  - gain +1.02 +1.12 +1.15 +1.26 +1.12 %; saving 0.222 ms = **4.63 µs per removed**
  - e100k +0.55 % (5/5); e1k TTFT −0.10 %
  - **PASS** (`r1a/rule.json`).
- **R2 `RUNTIME_G_LTAIL`** (`efb33a73`, default ON). `kernels.loopmix_down_pair` + `kernels.loopmix_gates_mix`, using
  unit 2's `gemv_t` reduction text verbatim, on decode and exact verify. 1835 → 1691 (−144). `array_equal`:
  - unit tests 24/24;
  - per call `_pre`/`_post` 1440/1440 (e1k) and 1248/1248 (e100k);
  - `_mix_messages` 1440/1440 and 1248/1248;
  - cycles 17 + 9; decode 36; tokens ×128.
  - A 10.481 10.470 10.488 10.486 10.478
  - B 10.162 10.174 10.178 10.170 10.191
  - gain +3.05 +2.83 +2.95 +3.02 +2.74 %; saving 0.581 ms = **4.03 µs per removed**
  - e100k +2.38 % (5/5); TTFT +0.03 %
  - **PASS** (`r2/rule.json`).
- **R3 `RUNTIME_G_XSTACK`** (`f5538fb0`, default OFF). 1691 → 1667 (−24). Pre-registered in `r3/preregistration.md`.
  `array_equal`: per call 720/720 and 624/624; cycles 17 + 9; decode 36.
  - A 10.225 10.194 10.218 10.205 10.229
  - B 10.170 10.162 10.173 10.219 10.190
  - gain +0.53 +0.31 +0.45 **−0.14** +0.38 %; saving 3.06 µs per removed
  - e100k −0.03 %
  - **REJECTED**: not every pair is positive (`r3/rule.json`).
- Final default path: 1883 → **1691** verify primitives (−192). The draft proposal (203) is unchanged.

Kill switches and VERDICTs:
- The switches live in `vendor/model_impl.py`: `RUNTIME_G_XGATE` (True), `RUNTIME_G_LTAIL` (True), `RUNTIME_G_XSTRIDE`
  (False) and `RUNTIME_G_XSTACK` (False).
- Setters `set_glue_xgate`, `set_glue_ltail`, `set_glue_xstride` and `set_glue_xstack` flip a switch and drop the
  compiled traces.
- The kernels' VERDICT docstrings are in `vendor/kernels.py`: `loopmix_down_pair` and `loopmix_gates_mix` (R2), and the
  `verify_attention_exact` `gate` (R1a) and `strided` (R1, REJECTED) parameters.

## Identity (HEAD f5538fb0; `runs/native-verify-glue-fusion-exact-b/identity/summary.md`)

| cell | tokens | == trial 45 text, rep 0/1/2 |
|---|---|---|
| e1k/o1024 | 1024 | T/T/T |
| e10k/o1024 | 1024 | T/T/T |
| e100k/o1024 | 1024 | T/T/T |
| e1k/o8192 | 8192 | T/T/T |
| e10k/o8192 | 8192 | T/T/T |
| e100k/o8192 | 8192 | T/T/T |

On the gate prompts p1024, p4096 and p16384 ×128, four arms are all equal: HEAD MTP on, HEAD MTP off, base path MTP on,
base path MTP off. **ALL IDENTICAL.**

## Judge trials vs R (trial 45)

- Fast trial 46: SCREENED, 62.56 s. Base fast trial 44 was 63.47 s.
  - e1k/o1024: TTFT 0.2452 s, TPOT 10.456 ms.
  - e10k/o1024: TTFT 1.9544 s, TPOT 10.954 ms.
  - e100k/o1024: TTFT 24.627 s, TPOT 13.516 ms.
- Full trial 47: ADMITTED, 351.90 s.
- The judge's `e2e.json` `settings.mtp_enabled: false` is a constant label written by `native_e2e`. The engine ran with
  its default `RUNTIME_MTP = True`, as in trial 45.

| cell | R TTFT s | T47 TTFT s | ratio | ≤ 1.02 R | R TPOT ms | T47 TPOT ms | Δ | ≤ R | R latency s | T47 latency s | Δ |
|---|---|---|---|---|---|---|---|---|---|---|---|
| e1k/o1024 | 0.2472 | 0.2535 | 1.0256 | **NO** | 10.790 | 10.446 | −3.19 % | yes | 11.296 | 10.932 | −3.22 % |
| e10k/o1024 | 1.9593 | 1.9573 | 0.9990 | yes | 11.373 | 10.965 | −3.59 % | yes | 13.598 | 13.174 | −3.12 % |
| e100k/o1024 | 24.6313 | 24.6319 | 1.0000 | yes | 13.815 | 13.504 | −2.25 % | yes | 38.765 | 38.447 | −0.82 % |
| e1k/o8192 | 0.2738 | 0.2725 | 0.9954 | yes | 10.475 | 10.115 | −3.44 % | yes | 86.083 | 83.121 | −3.44 % |
| e10k/o8192 | 1.9803 | 1.9783 | 0.9990 | yes | 9.712 | 9.374 | −3.48 % | yes | 81.536 | 78.761 | −3.40 % |
| e100k/o8192 | 24.6464 | 24.6562 | 1.0004 | yes | 12.823 | 12.551 | −2.12 % | yes | 129.672 | 127.462 | −1.71 % |

**Integration rule:** fails on one cell, e1k/o1024 TTFT. The other 11 checks hold. Suite 351.90 s: below the ENABLE bar
(360.95 s), above the WIN bar (342.90 s).

Forecast check: TASK §1 expected TPOT −4..−9 % and suite −3..−7 %. The measured result is TPOT −2.1..−3.6 % and suite
−2.51 %, below the forecast. Two of four rungs passed, and the 144 attention copies (the largest site) turned out not to
be on the critical path.

## Judgment and reopening

- STOP, by the pre-registered rule. This is not a falsified mechanism: R1a and R2 are bit-exact, priced at 4.0–4.6 µs per
  removed primitive, and moved the admitted suite −2.51 %. The STOP comes from a measurement miss on one cell. The
  judge's median-of-3 e1k/o1024 TTFT moves ±2 % between trials of an unchanged prefill.
- What would reopen it: `direction_reopen_trigger` above. A same-session paired e1k TTFT A/B of `f5538fb0` vs `a0d621d8`,
  or a re-calibrated e1k TTFT tolerance from A/A repeats, would leave `f5538fb0` as an ENABLE candidate: suite < R and all
  TPOT ≤ R. That decision belongs to the manager; nothing here self-dispatches it.
- Not done, and still open:
  - KV publish into an in-place producer: 96 labels;
  - the `_post` RMSNorm: 48;
  - the draft proposal: 203 primitives, unchanged.
- Nothing was committed after the full trial. HEAD = `f5538fb0`, the exact commit the judge measured.

## Self-check (TASK §5)

0. Done criterion: full trial 47 returned; RESULT has front matter; final line; handoff run below.
1. `array_equal` holds per call and for logits, taps and state (numbers above). Dispatch counts are given per rung.
2. Token identity holds on six full-length cells and the gate prompts. MTP on == off.
3. Prefill unchanged: the diff touches only decode/verify-gated branches (`not pf`, `exact`).
4. The integration rule is checked cell by cell. `regressions` names e1k/o1024 TTFT.
5. No protected file was touched. The judge measured the exact HEAD `f5538fb0`. No commit followed the full trial.
6. Front matter parses (checked with `orchestrate.campaign.collect.parse_front_matter`).

Smoke: the lane smoke `python -m enginetailor.models.inkling2.smoke` PASSes on every rung. The global
`python -m enginetailor.smoke` fails at import on this host's venv (`No module named 'torch'`, 107×), the same as on base
and in units 2–3 (`r0/smoke-t1.log`, `r2/smoke-global.log`, `r3/smoke-global.log`). That is an environment issue, not
an edit.

Packages: MLX 0.32.4 inside the oMLX 0.8.2 app bundle (vendored text engine). No vendor package was edited or installed.

TASK-DONE native-verify-glue-fusion-exact-b
