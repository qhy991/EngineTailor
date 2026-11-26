---
slug: native-verify-attention-e100k-a
verdict: ENABLE
gate: PASS
default_on: true
win_bar_met: false
strategic_merge: true
regressions: none
metric_name: suite_request_latency_s
metric_before: 318.12
metric_after: 310.83
metric_direction: lower
sla_target:
metric_level: L2
cell:
gate_module: enginetailor.models.inkling2.gate_native_judge
precision: mlx_affine_q4_mixed_bf16
fp8_baseline_attr:
candidate_commit: 6af2659d08c767250a593397aeb70d5077f9dc39
judge_trials: "63 SCREENED fast 58.16 s (vs trial 60 58.66 s); 64 ADMITTED full 310.83 s (6af2659d); reference R = trial 61 ADMITTED 318.12 s (fa92518e, tree == base a1c8e7af)"
recipe_outcomes: none
direction_id: native-verify-attention-e100k
direction_outcome: TESTED_WIN
direction_reason_code: MEASURED_WIN
direction_reason: "On Inkling-2-Mini's exact MTP verify (M5 Ultra, MLX 0.32.4, depth 2, L = 3), the full-attention pass 1 (_XATTN_PASS1_ROWS) is bound by its per-key simd_sum shuffles, not by DRAM. Evidence: a loads-only copy is 1.40x faster, a copy without the reduction is 1.23x faster, and the TASK's cooperative threadgroup staging is exact but 0.82-0.95x. Two changes keep the output bit-equal: TK = 8 register tiles, and the 8 keys' sums as one transpose-reduce on simd_sum's own xor 1,2,4,8,16 tree (device-probed bit-identical). With them, 8 chained real e100k visits take 5.221 -> 4.406 ms (1.185x) and paired e100k TPOT drops 3.61% (5/5). Full judge trial 64 ADMITTED 310.83 s (-2.29% vs R 318.12 s) with the integration rule holding. The WIN bar (302.22 s) was missed."
direction_evidence: RESULT.md,runs/native-verify-attention-e100k-a/r0/price.json
direction_reopen_trigger:
summary: "Exact verify attention pass 1 for full-attention visits: TK = 8 plus a simd_sum-tree transpose-reduce (RUNTIME_V_XATTN_STAGE, default on) at 6af2659d. Bit-exact: 24/24 + 24/24 real visits, 12/12 verify cycles vs sequential decode, 128/128 calls, 6/6 judge cells, 3/3 gate prompts, MTP-on == MTP-off. Paired e100k TPOT +3.61% (5/5). Full judge trial 64 ADMITTED 310.83 s (-2.29% vs R 318.12 s), every TTFT sum <= 0.995 x R, every TPOT below R, 18/18 texts equal to trial 61, GATE PASS + CONTROL PASS. WIN bar 302.22 s not met."
---

# native-verify-attention-e100k-a — ENABLE

**Integration value.** The full-attention exact-verify pass 1 runs 1.185x faster at e100k with bit-identical output. That
is −0.81 ms per e100k verify cycle; the judge measured −2.29% on the suite and every cell faster than R. The kill switch is
`model_impl.RUNTIME_V_XATTN_STAGE = False`.

## Conclusions first

| item | value |
|---|---|
| final commit | `6af2659d08c767250a593397aeb70d5077f9dc39`, one commit on base `a1c8e7af`: `vendor/kernels.py` +117/−3, `vendor/model_impl.py` +11/−3 |
| judge full trial | **64 ADMITTED, 310.83 s**; semantic PASS, 0 garbled; −55.83% vs oMLX MTP-off (703.78 s) |
| vs R (trial 61, 318.12 s) | **−7.29 s (−2.29%)** |
| integration rule | **holds**. TTFT-sum ratios: e1k 0.9912, e10k 0.9942, e100k 0.9948. All six TPOTs are below R, by 0.83–5.04% |
| WIN bar (≤ 302.22 s) | not met → `ENABLE`, `default_on: true`, `strategic_merge: true`, `regressions: none` |
| gate | `GATE PASS: native judge trial 64 ADMITTED 6af2659d… at full tier: suite 310.83 s (-55.83% vs oMLX MTP-off), semantic PASS, 0 garbled` |
| negative control | `CONTROL PASS`: every perturbed copy of the judge evidence was convicted |
| R0 STOP | did not fire: the best exact variant is 1.185x at 0.815 ms/cycle at e100k (bar: ≥ 1.15x, ≥ 0.5 ms/cycle) |
| TASK hypothesis (cooperative staging, double buffering) | **falsified as a speedup.** Every staging variant was exact but slower (0.80–0.95x). The winning lever is the reduction |
| exactness | real visits 48/48 full and 240/240 sliding, all `array_equal` incl. pass 2; 12/12 verify cycles equal to sequential decode; 128/128 production calls equal to the base kernel; 6/6 judge cells and 3/3 gate prompts token-identical; MTP-on == MTP-off |

### Judge cells, trial 64 vs R = trial 61 (`runs/…/judge/integration-vs-trial61.json`)

| cell | TTFT s R → 64 | TPOT ms R → 64 | request latency s R → 64 |
|---|---|---|---|
| e1k/o1024 | 0.25738 → 0.25290 | 9.1984 → 9.0535 (−1.58%) | 9.67 → 9.52 |
| e1k/o8192 | 0.27794 → 0.27769 | 8.8520 → 8.7787 (−0.83%) | 72.79 → 72.18 |
| e10k/o1024 | 1.97268 → 1.97014 | 9.5104 → 9.3937 (−1.23%) | 11.70 → 11.58 |
| e10k/o8192 | 1.99836 → 1.97788 | 8.2649 → 8.1538 (−1.34%) | 69.70 → 68.77 |
| e100k/o1024 | 24.71788 → 24.59766 | 12.1867 → **11.6010 (−4.81%)** | 37.18 → 36.47 |
| e100k/o8192 | 24.78121 → 24.64438 | 11.2722 → **10.7039 (−5.04%)** | 117.09 → 112.32 |

TTFT sums per prompt length, R → 64 (rule ≤ 1.02 × R):
- e1k 0.53532 → 0.53059 (0.9912)
- e10k 3.97105 → 3.94802 (0.9942)
- e100k 49.49909 → 49.24204 (0.9948)

**Fast screen.** Trial 63 was SCREENED at 58.16 s, against trial 60 (same tree as R) at 58.66 s. e100k/o1024 TPOT went
12.185 → 11.795 ms.

**Text identity.** All 18 texts of trial 64 (3 repeats × 6 cells) are byte-equal to trial 61's
(`runs/…/judge/t64-vs-t61-text-identity.json`).

**Prediction vs outcome.** The TASK expected −1.2..−1.8% on the suite. The judge measured −2.29%:
- e100k TPOT fell 4.8–5.0%. The paired protocol measured 3.6%.
- e1k and e10k TPOT also fell 0.8–1.6%. The paired e1k/e10k medians moved only −0.05% and −0.36%, so part of the judge's
  e1k/e10k gain is session drift, not this change. The TASK's host note records drift of this size.
- The e100k gain is what the change explains: 4,608 e100k cycles × 0.81 ms ≈ 3.7 s. The suite moved 7.29 s; e100k cells
  account for 5.46 s of it.

## Evidence: where the time is (R0)

**Attribution.** The manager's capture of `3b7c0bc2` (decode window, 61 cycles) shows full-attention pass 1
`et_inkling2_xattn_pass1_rows<…, L 3, WINDOW 0, BLOCKS 128>` as the top kernel: 8 calls × 557 µs = 4.385 ms of a 21.78 ms
e100k cycle (20%). Next are experts (4.53 ms), glue (3.73 ms) and dense (2.28 ms).

**Method.** `runs/…/tools/r0_real.py`, one process under the lock, model and draft loaded once, MTP depth 2, production
command-buffer settings.
- **Record.** All `verify_attention_exact` arguments of verify cycles 4–6 of one e100k and one e10k request: q, the K/V
  views of the request buffer, rel, sinks, base.
- **Exactness.** Checked first, per visit and variant: partials, sums and maxs `array_equal` to production pass 1, and
  production pass 2 of those partials equal.
- **Timing.** A dependent chain of one cycle's 8 full visits (pass 1 only). 3 interleaved rounds with rotated order ×
  (3 warm + 7 timed) evals; best and median reported.
- **Production chain.** `prod_p12` is the production pass 1 + 2.
- **Read floor.** `kv_floor` reads every K/V byte of the same views once.

Shape at e100k:
- q `[1, 24, 3, 128]`;
- K/V views `[1, 8, 102 4xx, 128]` bf16;
- 419.5 MB of K+V per visit.

**e100k, 8 full visits, chained** (`r0/price.json`, `prompts.e100k.full.price`):

| variant (all exact unless noted) | best ms | × base | ms saved / cycle |
|---|---|---|---|
| base (`_XATTN_PASS1_ROWS`, TK 4) | 5.221 | 1.000 | — |
| **xr_regTK8: TK 8 + transpose-reduce (committed)** | **4.406** | **1.185** | **0.815** |
| xr1e_regTK8 (+ one `fast::exp` per key) | 4.428 | 1.179 | 0.793 |
| xr_regdb4 (TK 4 + register double buffer + xr) | 4.651 | 1.123 | 0.570 |
| xr_regdb8 | 4.731 | 1.104 | 0.490 |
| xr_regTK4 | 4.857 | 1.075 | 0.364 |
| oneexp_regdb6 | 4.845 | 1.078 | 0.376 |
| regdb6 (register double buffer, TK 6) | 4.890 | 1.068 | 0.331 |
| stage4 (cooperative threadgroup staging, TK 4) | 5.520 | 0.946 | −0.299 |
| stage16 | 5.845 | 0.893 | −0.624 |
| stage4db (staging + double buffer) | 5.914 | 0.883 | −0.693 |
| stage8 | 6.399 | 0.816 | −1.178 |
| xr_regTK16 (register spill) | 9.387 | 0.556 | −4.166 |
| *loadonly* (diagnostic, not exact: loads kept, math replaced by a sum) | 3.858 | 1.353 | — |
| *kv_floor* (diagnostic: every K/V byte once) | 3.360 | 1.554 | — |

e10k full visits: xr_regTK8 1.051x (−0.032 ms/cycle).

Sliding visits (1024-key window), xr_regTK8: e100k 0.977x, e10k 1.018x. These visits keep the base kernel; the switch only
applies when `window == 0`.

**Synthetic filter** (`r0/synth-v1..v5.json`, model-free, 8 distinct random layers per case). The register-tile sweep:
- TK 5–8: 1.02–1.05x;
- TK 10, 12, 16: 0.22–0.44x (spills).

**Reduction diagnostics** (`r0/synth-v4-diag.json`; e100k, 8 visits, each diagnostic relative to base 5.296 ms):

| diagnostic | best ms | vs base |
|---|---|---|
| `simd_sum` removed | 4.322 | 1.23x |
| K/V loads removed (compute only) | 4.557 | 1.16x |
| `fast::exp` removed | 4.996 | 1.06x |
| math removed (loads only) | 3.762 | 1.41x |

Loads alone (≈ 470 µs/visit) and compute alone (≈ 570 µs/visit) add up to more than the 662 µs the kernel takes. The
kernel is therefore latency- and issue-bound on its reduction chain, not DRAM-bound. It reads at 753 GB/s in the trace and
640 GB/s in replay, against the 1094 GB/s anchor.

**Why staging lost.** Each K/V element is reused by 9 simdgroups. Staging adds two barriers per slab and threadgroup-memory
traffic, but the loads were never the bottleneck. With 288 threads per threadgroup, the device-load path already serves the
repeated reads from cache.

**simd_sum tree probe** (`r0/simdsum-probe.json`, 3 × 2.1M lanes, wide-dynamic-range floats):
- `simd_sum(x)` ≡ `x += shuffle_xor(x, 1); …; x += shuffle_xor(x, 16)`: **0 mismatches**.
- Offsets 16..1, the `shuffle_down` tree and the swapped-operand order: ~1.29M mismatches each.

## Hypothesis and lever

**Claim (falsifiable).** Two changes, keeping every per-key arithmetic step:
- tile 8 keys per register step instead of 4;
- reduce the 8 keys' 32-lane dot-product partials together on `simd_sum`'s own tree.

Then the output is bit-identical, and the e100k full-attention pass 1 is ≥ 1.15x faster.

**How the reduction works.**
- At level `lev` (offset 2^lev) of the xor-1,2,4,8,16 tree, lane l adds v(l) + v(l ^ 2^lev).
- While a lane still holds c > 1 key partials, it keeps the half picked by bit `lev` of its lane id. It sends the other
  half to its partner, which keeps the opposite half. Every add therefore has exactly the per-key tree's two operands, in
  the same order.
- After log2(TK) levels each lane holds one value; the plain butterfly finishes the remaining levels.
- Key t's sum sits on the lanes whose low bits are t bit-reversed and is broadcast with `simd_shuffle`.
- For TK = 8 this is 4 + 2 + 1 + 2 butterfly shuffles + 8 broadcasts = 17 shuffles instead of 8 × 5 = 40.

**What stays the same.** The rel-bias add, the online max / `fast::exp` / sum and `o = o·factor + exp·v` run per key in key
order on the reduced score. The same holds for the key order i = block, block + 128, …, the tail loop (per key `simd_sum`),
the 128-block partition and pass 2.

**Guard.** `kernels.xattn_xr_supported()` re-probes the tree identity on the running device once per process (256k lanes)
and falls back to the base kernel if it fails.

**Not taken.**
- The one-`fast::exp` rewrite: exact but no extra gain on top of xr.
- Register double buffering: exact, 1.07–1.12x, but slower than xr_regTK8 and slower on e10k.
- Sliding layers: no gain.

## R1 — the rung (`RUNTIME_V_XATTN_STAGE`, default on)

**What changed.**
- `vendor/kernels.py`:
  - `_XATTN_PASS1_ROWS_XR`, derived from `_XATTN_PASS1_ROWS` by asserting string replacements: TK = 8 and the
    transpose-reduce block. The source is byte-identical to the R0-priced `xr_regTK8`, checked by script.
  - `xattn_xr_supported()`.
  - The `xr=` argument of `verify_attention_exact`. It routes only `window == 0`, `rows_in_tg`, non-strided calls.
- `vendor/model_impl.py`: the flag, and one keyword at the single call in `Inkling2Layer._verify_step`.
- Dispatch count per verify is unchanged: the same 2 kernels per full visit. The probe is one tiny kernel once per process.
- The name `RUNTIME_V_XATTN_STAGE` is kept from the TASK even though the winning lever is the reduction, not staging.

**Per-cycle exactness** (`r1/exactness.json`; `tools/exact_check.py`, adapted from native-verify-attention-exact-a).
Run at e10k and e100k, L ∈ {3, 2}, 3 cycles each, against L sequential 1-row decode steps on real state:
- **12/12 cycles all equal.** This covers logits (full vocab), every visit's input rows, the KV rows of every visit and the
  conv states.
- **Rollback.** 4/4 partial-accept cases equal in logits and state.
- **Per call.** 128/128 full-attention calls equal to the base kernel: pass-1 partials, sums and maxs, and the final output.
- **Control.** The unit-2 envelope control differs, as expected (0/L rows equal).

**Paired protocol** (`r1/paired-ab-stage.json`, `r1/PREREGISTRATION.md`; TASK §6). A = off, B = on; AB BA AB BA AB; one
process, MTP depth 2; one warm-up per arm; `mx.clear_cache()` after every request.

| metric | pairs (A → B) | median | rule |
|---|---|---|---|
| **e100k TPOT/128 ms (primary)** | 10.750→10.374, 10.802→10.397, 10.817→10.426, 10.843→10.442, 10.786→10.412 | **gain +3.614%**, 5/5 positive | pass |
| e1k TPOT/256 ms (guard ≤ +0.5%) | 8.852→8.841, 8.845→8.849, 8.829→8.824, 8.845→8.840, 8.843→8.859 | B − A = −0.050% | pass |
| e10k TPOT/128 ms (guard ≤ 0) | 10.087→10.069, 10.308→10.059, 10.121→10.085, 10.413→10.113, 10.089→10.147 | B − A = −0.356% | pass |
| e100k TTFT s (guard \|Δ\| ≤ 1%) | 26.583→24.667, 24.670→24.656, 24.681→24.664, 24.666→24.818, 24.643→24.658 | B − A = −0.059% | pass |

- The first e100k A TTFT is the session's cold first long prefill; it does not affect the median rule.
- Tokens were identical across all 10 runs of every metric, and tokens per cycle were equal across arms.
- This is the same-session prefill A/B the TASK asked for. The change does not touch prefill, and e100k TTFT moved
  −0.06%.

**Identity** (`identity/identity-all.json`; `tools/identity.py`, judge call shape, split into 3 runs under 10 min each):
- All 6 judge cells at full length on HEAD were token-identical to the base path (switch off).
- Both the HEAD and base-path texts were byte-equal to all 3 repeats of trial 61.
- The gate prompts p1024, p4096 and p16384 × 128 tokens were identical in all four arms: HEAD MTP on, HEAD MTP off, base
  path MTP on, base path MTP off.

## Self-check (TASK §5)

0. **Done criterion.** Full trial 64 returned (ADMITTED). RESULT.md has front matter and ends with the marker.
   `worker_handoff` runs after this file is written.
1. **Exactness numbers.** 48/48 full and 240/240 sliding R0 visits, 12/12 verify cycles (logits, taps, KV, conv), 4/4
   rollbacks and 128/128 calls are exact. The rung changes pass 1 of the full-attention verify visits only. Dispatch count
   is unchanged: 2 per visit, plus one probe per process.
2. **Token identity.** 6/6 judge cells and 3/3 gate prompts are identical; MTP-on == MTP-off.
3. **Prefill unchanged.** `git diff a1c8e7af..HEAD` touches only `verify_attention_exact` and the verify-step call. The
   word "prefill" appears only in a comment.
4. **Integration rule.** Checked per prompt length and per cell against trial 61; it holds, so `regressions: none`.
   (TASK §5 of the template says "trial 52"; this task's reference is trial 61.)
5. **Protected files and timing.** No protected file was touched (`gate*.py`, `reference_scorer.py`, prompts, `e2e.py`,
   `native_*`, `semantic*`, `loader.py`, baselines, judge). The judge measured the exact HEAD `6af2659d`. Nothing was
   committed after the full trial.
6. **Front matter** parses (checked by `worker_handoff`).

**Clock.** Dispatch was 04:20:48Z.

| step | time (Z) | elapsed | TASK limit |
|---|---|---|---|
| R0 decided | 04:38 | +17 min | ≤ +60 |
| rung committed | 04:47 | +27 min | ≤ +180 |
| full trial started | 05:06 | +46 min | ≤ +215 |
| full trial returned | 05:26 | +66 min | — |

**Memory hygiene.** Before each judge request, free memory was ≥ 60 GB, no model process was alive, and ≥ 3 min had passed
since my last model process exited. Trial 64's footprint was 43.38 GB.

**Environment notes.**
- Global `python -m enginetailor.smoke` exits 2 at the import step (`No module named 'torch'` in the shared MLX venv). This
  is the same as on the base and in the sibling tasks; nothing was installed.
- Lane smoke `python -m enginetailor.models.inkling2.smoke` prints `SMOKE PASS` on base and on HEAD (`runs/…/logs/`).
- `ENGINETAILOR_SEMANTIC_REVIEW_REQUIRED=0`, so the semantic-compare addendum does not apply.
- Submission preflight reports `not_configured`, so the verified best at start was the base (trial 61).

## Skills, wiki pages, recipes

**Skills read:**
- `skills/enginetailor-measurement-design/SKILL.md` + `references/metal.md`: real inputs captured at the call site, one
  eval per unit, warmed shapes, interleaved rounds.
- `skills/metal-profile-report/SKILL.md`: the manager's Metal System Trace attribution, used as the headroom source; no new
  capture was needed.
- `skills/enginetailor-profiling/SKILL.md`: kernel-level evidence → named top kernel.
- `skills/enginetailor-acceptance/SKILL.md`: bit-exact change, so the gate margin is unchanged; the gate is the only
  authority.

**KernelWiki** (`r0/kernelwiki.txt`, three queries):
- `attention`: decode needs KV-split plus parallel-reduction comparison; combine passes count.
- `mlx-execution`: custom Metal last, after profiling; correctness on tails.
- `msl-gemv` and `msl-optimization`: reduction order is part of numerics. That is why the transpose-reduce was built to
  reproduce `simd_sum`'s exact tree and probed on the device instead of assumed.
- `llamacpp-fa-paths` and `llamacpp-metal-tuning`: listed by the query; not used.

**Recipes.** The TASK declares no `recipe_ids`, so `recipe_outcomes: none`. New candidate recipe, a local measurement and
not an acceptance: `runs/native-verify-attention-e100k-a/r1/recipes/simd-sum-transpose-reduce-exact.md`.

## Variants and VERDICTs

| variant | VERDICT |
|---|---|
| `_XATTN_PASS1_ROWS_XR` / `RUNTIME_V_XATTN_STAGE` (`vendor/kernels.py`, `vendor/model_impl.py`) | **candidate, default on (R1)**: exact, 1.185x at e100k, judge-admitted |
| stage4/8/16, stage*db (cooperative threadgroup staging ± double buffer; `runs/…/tools/variants.py`) | REJECTED: exact, 0.80–0.95x |
| regdb2..8 (register double buffer) | REJECTED: exact, ≤ 1.12x at e100k and slower at e10k, below xr |
| regTK5..16 (bigger register tile only) | REJECTED: ≤ 1.05x; TK ≥ 10 spills |
| oneexp_* (one `fast::exp` per key) | REJECTED: exact, no gain beyond xr |
| hrow4/8 (one simdgroup per row over all GQA heads) | REJECTED: exact, 0.69–0.76x |
| xr_regTK16 | REJECTED: exact, spills (0.56x) |
| loadonly, nosum_diag, computeonly_diag, noexp_diag | DIAGNOSTIC only (not exact, never routed) |

None of the rejected variants are in the source tree; they live only in `runs/…/tools/variants.py`.

**New ideas (not dispatched; for the manager).**
- After this change the e100k pass 1 is ≈ 551 µs per visit in replay, against a 420 µs read floor. The remaining reduction
  chain (17 shuffles per 8 keys) and the online-softmax dependency are the next limit.
- A 2-key-per-simdgroup interleave that keeps per-key order would need its own exactness argument.
- Sliding visits (39 per cycle at 8 µs) show no gain from this lever.

TASK-DONE native-verify-attention-e100k-a
