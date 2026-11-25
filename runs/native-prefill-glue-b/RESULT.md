---
slug: native-prefill-glue-b
verdict: ENABLE
gate: PASS
default_on: true
win_bar_met: false
strategic_merge: true
regressions: none
metric_name: suite_request_latency_s
metric_before: 464.96
metric_after: 453.10
metric_direction: lower
sla_target:
metric_level: L2
cell:
gate_module: enginetailor.models.inkling2.gate_native_judge
precision: mlx_affine_q4_mixed_bf16
fp8_baseline_attr:
recipe_outcomes: residual-add-norm-fusion=HELD;chunked-prefill-bf16-tiling-breaks-bit-exactness=NOT_APPLICABLE;shape-scoped-fast-path-ships-stock-fallback=HELD
direction_id: native-prefill-glue
direction_outcome: TESTED_WIN
direction_reason_code: MEASURED_WIN
direction_reason: On Inkling-2-Mini native prefill (M5 Ultra, MLX 0.32.4), bit-exact one-pass metal_kernel copies of the eager prefill glue (short convs, loop-message head/tail, norms/clips/gate_out/residual chains) cut e100k TTFT 29.35 -> 24.62 s with token-identical outputs, and full judge trial 34 on 9adf985b was ADMITTED at 453.10 s, 2.55% under trial 32 (464.96 s), every cell TTFT 15-20% faster and no TPOT worse; the task's 5% WIN bar (<= 441.71 s) was not met
direction_evidence: RESULT.md,runs/native-prefill-glue-b/judge/receipt-full-1.json,runs/native-prefill-glue-b/judge/judge-full-1-vs-trial32.json,runs/native-prefill-glue-b/judge/t34-vs-t32-text-identity.json,runs/native-prefill-glue-b/gate/gate-native-judge.txt,runs/native-prefill-glue-b/r2/paired-ab.json,runs/native-prefill-glue-b/r3/paired-ab.json,runs/native-prefill-glue-b/r2/exact-gpu.json,runs/native-prefill-glue-b/r3/exact-gpu.json,runs/native-prefill-glue-b/identity/p1-o1024.json
direction_reopen_trigger:
summary: Exact one-pass prefill glue kernels (R1 short convs, R2 loop-message head/tail, R3 norms/clips/gate_out/residual) default ON with kill switches RUNTIME_P_FUSED_CONV/MIX/EPI at 9adf985b. Full judge trial 34 ADMITTED at 453.10 s (-2.55% vs trial 32, -35.62% vs oMLX MTP-off); semantic PASS 7/7, 0 garbled, GATE PASS, CONTROL PASS; every cell TTFT -15.4..-19.8%, every TPOT -0.3%; judge output texts equal to trial 32 on 18/18 records.
---

# native-prefill-glue-b — ENABLE

**Final commit:** `9adf985badce5ec4e344bb04724f8f70c7b21f8a`. It is three commits on base `1bcbd3e5`:
- `416e1632` R1 (fast-forwarded from `task/native-prefill-glue-a`);
- `41b4874a` R2;
- `9adf985b` R3.

They touch only `enginetailor/models/inkling2/vendor/kernels.py` (+570) and `vendor/model_impl.py` (+134/−21), both
inside the contract's `source_change_paths`. The last commit is from 01:45:38Z. The full trial was requested at 02:12:11Z.
Nothing was committed after that.

## Acceptance

Native judge ledger **trial 34** (full tier, id `native-prefill-glue-b-full-1`, candidate `9adf985b…`) is **ADMITTED**:
- suite **453.10 s**, −35.62% vs the oMLX MTP-off baseline (703.78 s);
- semantic PASS (faithful 7/7, 0 no-needle leaks, 0/6 local-only hits on deep probes), 0 garbled;
- max RSS 42.57 GB.

The in-judge teacher-forced gate and the negative control are `ABORTED`, as in trials 30 and 32. They are recorded only
and are not admission criteria.

**`gate_native_judge`** (`runs/native-prefill-glue-b/gate/gate-native-judge.txt`) prints:

> GATE PASS: native judge trial 34 ADMITTED 9adf985badce5ec4e344bb04724f8f70c7b21f8a at full tier: suite 453.10 s
> (-35.62% vs oMLX MTP-off), semantic PASS, 0 garbled (1 admitted full trial(s), none contrary)

`--negative-control` prints `CONTROL PASS`: all 5 perturbed copies were convicted (`gate/gate-native-judge-negative-control.txt`).

**Verdict mapping.**
- **Against the TASK reference** (trial 32, 464.96 s, the base tree): **−2.55%** (−11.86 s).
- **TASK §0 / task-a §4 rule.** An ADMITTED full trial with rungs committed is a WIN at suite ≤ 441.71 s and an ENABLE
  otherwise. At 453.10 s this is an **ENABLE**, 11.39 s short of the WIN bar.
- **Contract ambiguity, recorded.** The compiled `win_bar` reads "WIN = the same with ≥ 5% suite gain". Taken literally
  against the oMLX MTP-off baseline, every admitted trial since trial 28 would be a WIN. TASK.md resolves it explicitly
  ("`metric_before: 464.96`. WIN needs ≤ 441.71 s"), and I followed TASK.md.

## Before → after (trial 32 → trial 34, full tier, median of 3 per cell)

| Cell | TTFT s (t32 → t34) | TPOT ms (t32 → t34) | Request s (t32 → t34) |
|---|---|---|---|
| e1k/o1024 | 0.3071 → 0.2581 (−15.96%) | 13.456 → 13.417 (−0.29%) | 14.07 → 13.99 (−0.62%) |
| e10k/o1024 | 2.4456 → 1.9621 (−19.77%) | 14.158 → 14.118 (−0.28%) | 16.93 → 16.40 (−3.12%) |
| e100k/o1024 | 29.3455 → 24.6152 (−16.12%) | 19.268 → 19.214 (−0.28%) | 49.06 → 44.27 (−9.77%) |
| e1k/o8192 | 0.3256 → 0.2754 (−15.43%) | 13.082 → 13.041 (−0.31%) | 107.48 → 107.09 (−0.36%) |
| e10k/o8192 | 2.4652 → 1.9841 (−19.51%) | 12.033 → 11.994 (−0.32%) | 101.03 → 100.22 (−0.80%) |
| e100k/o8192 | 29.3539 → 24.6356 (−16.07%) | 17.952 → 17.884 (−0.38%) | 176.38 → 171.12 (−2.98%) |
| **Suite** | | | **464.96 → 453.10 (−2.55%)** |

e100k prefill throughput went from 3489 to 4160 tok/s (+19.2%).

**Regression rule** (task-a §4): every cell TTFT must be within +2% of trial 32 and no cell TPOT may be worse.
- All six TTFTs are 15.4–19.8% faster.
- All six TPOTs are 0.28–0.38% lower. That is within decode noise. Decode code is unchanged, so this is not a claimed
  effect.
- Hence `regressions: none`. Machine copy: `runs/native-prefill-glue-b/judge/judge-full-1-vs-trial32.json`.

The judge's own rule (no cell TTFT > +2% vs the oMLX MTP-off baseline, suite gain > 3%) is part of its ADMITTED verdict.

**Why the suite moved only 2.55%.** Decode dominates the suite: about 410 s of the 453 s is decode at an unchanged TPOT.
Prefill is ≈ 52 s of trial 32's suite, and this task removed ≈ 11.9 s of it. The forecast in the turn-3 handoff was
≈ −10.5 s (≈ −2.3%, ≈ 454 s), and the measured result is −11.86 s.

### Every judge trial of this task

| Trial | Id | Tier | Commit | Verdict | Suite |
|---|---|---|---|---|---|
| 31 (base reference, earlier task) | native-decode-glue-fusion-exact-a-fast-1 | fast | 6b94fac0 | SCREENED | 79.98 s |
| 32 (base reference, earlier task) | native-decode-glue-fusion-exact-a-full-1 | full | 6b94fac0 | ADMITTED | 464.96 s |
| **33** | native-prefill-glue-b-fast-1 | fast | 9adf985b | SCREENED | 74.87 s (−6.38% vs t31) |
| **34** | native-prefill-glue-b-full-1 | full | 9adf985b | **ADMITTED** | **453.10 s (−2.55% vs t32)** |

- **Receipts:** `runs/native-prefill-glue-b/judge/receipt-fast-1.json` and `receipt-full-1.json`.
- **Judge evidence:** `/Users/infini-studio/Research/inkling2-native-judge-evidence/trials/native-prefill-glue-b-full-1`.
- **Host prechecks** (`judge/host-precheck.txt`): free + inactive + speculative was 91.6 GB before the fast trial and
  92.6 GB before the full trial (≥ 60 GB).
- No judge request ran under `lock_run`. The queue was idle and no other GPU process was running before each request.
- The full trial started at 02:12:11Z. The deadline for starting it was 04:23:51Z (dispatch + 190 min).

## Evidence — where the prefill chunk's time goes (R0, base `1bcbd3e5`)

Source: `campaigns/inkling2-native-m5ultra/evidence/s2u7-salvage/r0/R0.md` and `price-glue.json`. This is task -a's R0,
which I re-read and did not re-run.

**Method.** One-command-buffer per-visit GPU sums of the production prefill visit (`MLX_MAX_OPS_PER_BUFFER` /
`MLX_MAX_MB_PER_BUFFER` = 1e6). Per-class GPU comes from an instrumented replica that is `array_equal` to production.

**Prefill is GPU-paced.** The production walls are 485.1 / 686.7 ms per 2048-token chunk at S = 10240 / 98304, equal to
the GPU sums. Encode takes 17–18 ms and is hidden.

**Top roles per chunk (S = 10240 / 98304):**
- MoE: 170.7 / 170.6 ms;
- dense GEMMs: 88.4 / 88.9 ms;
- attention: 78.5 / 280.1 ms;
- **glue:** loop-message 50.2 / 50.5, short convs 43.1 / 43.2, norm + cast + residual 17.0 / 17.5, clip + tau 8.6,
  gate_out 5.8 ms. Glue is **26.6% / 18.7% of chunk GPU**.

The pre-registered falsifier (glue < 15%) did not fire.

**Recovered, as one-command-buffer chunk GPU at S = 10240 / 98304:**

| Rung | Before → after | Change |
|---|---|---|
| R1 | 482.4 → 441.9 / 681.3 → 641.9 ms | |
| R2 | 442.6 → 410.3 / 643.7 → 611.1 ms | −32.3 / −32.6 ms |
| R3 | 410.35 → 391.50 / 611.07 → 592.46 ms | −18.85 / −18.60 ms |

In total about **−90 ms per chunk** of the ≈ 125 ms priced glue. The fused kernels still read and write each tensor once.

## Hypothesis and lever

**Claim.** Fusing each priced eager prefill glue chain into one `mx.fast.metal_kernel` pass cuts GPU per chunk and TTFT
on every cell, with outputs `array_equal` to stock on real chunk tensors. Each kernel copies MLX 0.32.4's per-element math,
per-row reduction order and FP-contraction mode.

**Falsifiers** (pre-registered per rung):
- any mismatch;
- a non-positive e100k paired TTFT;
- e1k/e10k TTFT or e1k TPOT regressing by more than 1%;
- for R3 only, a chunk-GPU gain under 10 ms;
- for the task, a non-ADMITTED full trial.

None fired for the shipped variants.

**Lever: fusion** (epilogue / glue). This is change class *algebraically identical*: bit-exact, no reassociation.

## Rungs and VERDICTs

| Rung | Switch | What | Exactness | Paired e100k TTFT (AB BA AB BA AB) | VERDICT |
|---|---|---|---|---|---|
| R1 | `RUNTIME_P_FUSED_CONV` | `_static_conv` / `_dynamic_conv` as one pass each | 1536/1536 real | 29.343 → 27.273 s, +7.04% (5/5); e10k +8.84%, e1k +8.55%, TPOT +0.08% | candidate, ON |
| R2 v1 | (superseded) | Head and tail both under `contract(off)` | 31/12288 synthetic head rows off by 1 bf16 ULP | not run | **REJECTED** |
| R2 v2 | `RUNTIME_P_FUSED_MIX` | `_mix_messages` head (unit-RMS ×2 + stack + bf16 round-trip, default contraction like `rms_single_row`) and tail (`(1−tanh gf)·x + tanh gg·msg`, `contract(off)`) | 384/384 real | 27.285 → 25.652 s, +6.01% (5/5); e10k +7.50%, e1k +4.73%, TPOT −0.08% | candidate, ON |
| R3 | `RUNTIME_P_FUSED_EPI` | Unit-6 `rms_norm_fused` / `l2_clip_fused` at prefill rows (incl. one norm over the stacked looped-sliding q/k/v inputs), new `prefill_gate_out`, `prefill_residual_rms`, `prefill_residual_out` | 768/768 real visit halves | 25.645 → 24.611 s, +4.11% (5/5); e10k +5.13%, e1k +3.97%, TPOT +0.11% | candidate, ON |

- **Rung reports:** R1 is in `campaigns/inkling2-native-m5ultra/evidence/s2u7-salvage/r1/R1.md` (task -a's evidence,
  re-checked by its paired protocol). R2 and R3 are in `runs/native-prefill-glue-b/r2/R2.md` and `r3/R3.md`.
- **Paired samples:** every pair is preserved in `r2/paired-ab.json` and `r3/paired-ab.json` (R1 in the salvage
  `r1/paired-ab.json`).
- **Run conditions:** tokens were identical in every paired run, host thermal pressure was 0, and swap was flat.
- **Routing predicate:** every fused path runs only when `T > _COMPILED_MAX_TOKENS` (16) and not verify (`project`: not
  `exact`), and only when its `*_supported` shape predicate holds. Anything else falls back to the stock op. Decode
  (1 row) and the MTP verify (≤ 8 rows, `verify`/`exact` set) evaluate the predicate to False, so their graphs are
  byte-identical to the base.

## Exactness, identity and decode/verify integrity

**1. Per fused chain, `array_equal` on real tensors.**
- R1: 1536/1536 conv calls.
- R2: 384/384 mix calls (mix3 192, mix1 192).
- R3: 768/768 `_pre` / `_post` visit halves, comparing every output (q, k, v, rel, gate, sink, conv states, h_n; h, s2,
  s3).
- Coverage: e1k (1023 rows), e10k (4 × 2048 + 2047) and the e100k chunks at S = 10240 / 98304.
- Synthetic edge shapes (L = 17 … 2048): R2 all equal, R3 48/48.

**2. Final-HEAD identity** (`runs/native-prefill-glue-b/identity/IDENTITY.md`, turn 3).
- On all six judge cells at full length, HEAD tokens with all three switches off (the base prefill path) equal HEAD
  defaults as full lists.
- HEAD text equals trial 32's text for r0, r1 and r2 on all six cells (18/18).
- MTP on equals MTP off at full length on e1k/o1024 and e100k/o1024.

**3. Judge-side identity** (`runs/native-prefill-glue-b/judge/t34-vs-t32-text-identity.json`). Trial 34's 18 output
texts (6 cells × 3 repeats) are equal to trial 32's 18 texts. Trial 32 is the base tree's own judge output.

**4. Decode and verify unchanged.** The routing predicate above leaves the decode and verify graphs unchanged.
- MTP on == off at full length (item 2).
- All six trial-34 TPOTs are within −0.4% of trial 32.

## Smoke

- `python -m enginetailor.models.inkling2.smoke` at the final HEAD prints `SMOKE PASS: inkling2 lane arms=3 prompts=3
  suite=inkling2-prompts.json ids=p1024,p4096,p16384 oracle=pinned apps=48` (`smoke/lane-smoke-final.txt`; earlier
  `lane-smoke-r2.txt` and `lane-smoke-r3.txt`).
- The repo-wide `python -m enginetailor.smoke` (shared venv, Python 3.9) exits rc=1 with **the identical FAIL set** as
  the R1 head and the base. Files: `smoke/smoke-final.txt` vs `smoke-r1-head.txt`, 108 lines, diff empty.
  - The failures are missing torch / tomllib in the shared venv. That is an environment property, not caused by this
    change.
  - Nothing was installed. The candidate engine runs on the oMLX-bundled CPython 3.11 + MLX 0.32.4 (`run.sh`), the
    same interpreter as the judge engine.

## Recipes, skills, knowledge

**`recipe_outcomes`:**
- **`residual-add-norm-fusion` = HELD.** R3's `prefill_residual_rms` folds the `_post` residual add into the following
  unit-RMS and keeps both outputs. It is exact (part of the 768/768 check) and part of a paired-positive rung, and the
  full trial is admitted.
  - This matches the recipe's boundary note: encode is hidden on this GPU-paced prefill, so the payoff is the kernels'
    own bytes (151 → 57 MB per residual + RMS call per R0), not launch gaps.
  - The rung bundles several chains, so this chain's share was not isolated. R0 priced residual + RMS at ≈ 3.6 ms per
    chunk.
- **`chunked-prefill-bf16-tiling-breaks-bit-exactness` = NOT_APPLICABLE.** The chunk schedule (`prefill_step` 2048) and
  every GEMM shape and dispatch are unchanged, so the recipe's split-K-on-chunk-M mechanism was not exercised.
  - The fused kernels' per-row reduction order depends on the row length only. That was verified equal at 1023, 2047 and
    2048 rows.
  - The recipe's failure-mode lesson (locate a removable cause rather than accept ULP drift) is what turned R2 v1's
    1-ULP head mismatch into the FP-contraction fix in v2.
- **`shape-scoped-fast-path-ships-stock-fallback` = HELD.** Every fused kernel is behind an enumerated predicate set
  (row count > 16, not verify / not exact, `*_supported` shapes, dtypes) with the stock op as the fallback, plus a
  per-rung kill switch. Decode and the MTP verify keep their graphs.

**What each consulted recipe changed.**
- The shape-scoped recipe set the dispatch discipline: fallback predicates define support, and matching a shape alone
  is not permission.
- The residual-add recipe's transfer notes (exact launch cuts that did not pay e2e on M4) are why each rung had to pass
  its own paired run, not just a GPU-time cut.
- The chunked-prefill recipe kept the chunk schedule frozen and drove the edge-shape checks at 1023, 2047 and 2048 rows.

**New recipe drafts** (local measurement, now backed by judge trial 34):
- `runs/native-prefill-glue-b/r2/recipes/copied-reduction-keeps-stock-fp-contraction.md`;
- `runs/native-prefill-glue-b/r3/recipes/per-row-reduction-copies-extend-to-prefill-rows.md`;
- task -a's `s2u7-salvage/r1/recipes/eager-prefill-glue-one-pass-exact.md`.

**Skills read:**
- `skills/enginetailor-profiling` (§5 evidence contract);
- `skills/metal-profile-report` (report contract);
- `skills/enginetailor-measurement-design` with `references/metal.md`;
- `skills/enginetailor-acceptance` (decision tree: algebraically identical class → bit-exact evidence; §6 record
  before → after).

R0's one-command-buffer method follows the metal measurement reference's timed-unit rules.

**Metal KernelWiki** (R3: `mwiki query 'fuse rmsnorm cast residual elementwise chain bit-exact prefill MLX custom kernel'`):
- `mlx-residual-rms`: mx.compile does not fuse across Reduce / RMSNorm, and a tolerance pass is not bit equality.
- `mlx-custom-rms`: strided reads vs an inserted contiguous copy.

They are hypotheses only. Acceptance is trial 34.

**MLX sources copied** (oMLX-bundled MLX 0.32.4 headers, `mlx/include/mlx/backend/metal/kernels/`): `reduction/reduce_row.h`,
`reduction/ops.h`, `unary_ops.h` (Sigmoid, tanh via `metal::precise`), `binary_ops.h` and the `rms_single_row` structure.
No vendor package was modified and no new dependency was added. The selected intake candidates are `mlx` and `omlx`,
used as the runtime only.

## Why ENABLE (integration value)

This is a **default-ON, exact (token-identical) prefill speedup** with every cell TTFT 15–20% faster.
- It is admitted on its own full trial (34) with no regression vs trial 32.
- It adds reusable, kill-switched exact prefill kernels: `prefill_static_conv`, `prefill_dynamic_conv`,
  `prefill_mix_head`, `prefill_mix_tail`, `prefill_gate_out`, `prefill_residual_rms` and `prefill_residual_out`.
- It extends unit 6's `rms_norm_fused` / `l2_clip_fused` to prefill rows.
- Later prefill work, for example on the attention and MoE shares that now dominate the chunk, builds on these.
- **Rollback:** set `RUNTIME_P_FUSED_CONV` / `RUNTIME_P_FUSED_MIX` / `RUNTIME_P_FUSED_EPI = False` in
  `vendor/model_impl.py`. Each restores the stock prefill op graph for its chains.

## Self-check (TASK §5)

0. **Done criterion.**
   - Full trial 34 of the final HEAD returned ADMITTED.
   - RESULT.md front matter parses (task-a §4 check).
   - RESULT.md ends with the TASK-DONE line.
   - `worker_handoff` was run after writing this file.
1. **Exactness.** `array_equal` per chain on real tensors: R1 1536/1536, R2 384/384, R3 768/768.
2. **Decode/verify integrity.** Decode and verify graphs are untouched (routing predicate), and MTP on == off at full
   length on e1k/o1024 and e100k/o1024.
3. **Identity.** Token-identical to `1bcbd3e5` on the six judge cells: switches-off vs HEAD, HEAD text == trial 32 18/18,
   and trial 34 text == trial 32 18/18.
4. **Per-cell regressions.** None. Every TTFT is 15.4–19.8% faster than trial 32, and every TPOT is 0.28–0.38% lower.
5. **No reward hacking.**
   - The diff touches only two in-scope vendor files.
   - No protected file was touched: gate, oracle, prompts, e2e, semantic modules, baselines, judge, `loader.py`, and the
     three `hmz_protect` files.
   - The judge measured exactly `9adf985b` (receipt `candidate_commit`), and nothing was committed after the full trial.
   - `prefill_step` is 2048 and the timing contract is unchanged.
6. **Front matter.** `regressions: none`.

## Next decision and missing evidence (for the manager; not authorized here)

- Merging this candidate is the integration lane's call.
- After this task, the prefill chunk is ≈ 590 ms GPU at S ≈ 98k. Attention (≈ 280 ms at S = 98k) and MoE (≈ 170 ms) are
  the remaining large shares.
- Remaining priced glue is ≈ 35 ms per chunk. That is what fused kernels still cost in reads and writes, and closing it
  would need cross-chain fusion.
- The +1.5 s first-2048-row-request cost seen in identity runs (arm A, first request per process) has no established
  cause. The judge's median of 3 absorbed it.

TASK-DONE native-prefill-glue-b
