---
slug: native-decode-glue-fusion-exact-a
verdict: ENABLE
gate: PASS
default_on: true
win_bar_met: false
strategic_merge: true
regressions: none
metric_name: suite_request_latency_s
metric_before: 482.44
metric_after: 464.96
metric_direction: lower
sla_target:
metric_level: L2
cell:
gate_module: enginetailor.models.inkling2.gate_native_judge
precision: mlx_affine_q4_mixed_bf16
fp8_baseline_attr:
recipe_outcomes: residual-add-norm-fusion=NOT_APPLICABLE;rmsnorm-fused-kernel-substitution=HELD;mlx-lazy-node-construction-is-not-submission=HELD
direction_id: native-decode-glue-fusion-exact
direction_outcome: TESTED_WIN
direction_reason_code: MEASURED_WIN
direction_reason: On Inkling-2-Mini native decode with the exact depth-2 MTP verify (M5 Ultra, MLX 0.32.4), three bit-exact metal_kernel copies of MLX's own L2-clip reduction, rms_single_row (casts in registers) and the conv-window concat cut the verify from 4098 to 3108 kernel primitives with token-identical outputs, and full judge trial 32 on 6b94fac0 was ADMITTED at 464.96 s, 3.62% under trial 30 (482.44 s), every cell faster; the 5% WIN bar (458.32 s) was not met
direction_evidence: RESULT.md,runs/native-decode-glue-fusion-exact-a/judge/receipt-full-1.json,runs/native-decode-glue-fusion-exact-a/judge/judge-full-1-vs-trial30.json,runs/native-decode-glue-fusion-exact-a/gate/gate-native-judge.txt,runs/native-decode-glue-fusion-exact-a/r2/paired-ab.json,runs/native-decode-glue-fusion-exact-a/r3/paired-ab.json,runs/native-decode-glue-fusion-exact-a/rfinal/identity.json,runs/native-decode-glue-fusion-exact-a/price-tail.json
direction_reopen_trigger:
summary: Exact fused glue kernels (L2 clip, RMSNorm+casts, conv window) on the decode / exact MTP verify at 6b94fac0, default on, kill switches RUNTIME_G_CLIP/RMS/CONV. Full judge trial 32 ADMITTED at 464.96 s (-3.62% vs trial 30, -33.93% vs oMLX MTP-off); semantic PASS, 0 garbled, GATE PASS, CONTROL PASS, no regressions vs trial 30; outputs token-identical to the base on all 6 judge cells and 3 gate prompts.
---

# native-decode-glue-fusion-exact-a — ENABLE

**Final commit:** `6b94fac0e3ec9ae418e97ac2e4ba2dc41e52824f`. It is two commits on base `f00c5f65`: `e99a59fc` (R1b + R2) and
`6b94fac0` (R3). They touch only `enginetailor/models/inkling2/vendor/kernels.py` (+316) and `vendor/model_impl.py` (+185/−37).
Nothing was committed after the full trial was requested (00:04:45Z).

**Acceptance:** native judge ledger **trial 32** (full tier, id `native-decode-glue-fusion-exact-a-full-1`, candidate
`6b94fac0…`) is **ADMITTED**:
- suite 464.96 s, −33.93% vs the oMLX MTP-off baseline (703.78 s);
- semantic PASS (7/7 faithful, 0 no-needle leaks, 0/6 local-only hits on deep probes), 0 garbled;
- max RSS 46.25 GB.

The in-judge teacher-forced gate and the negative control are `ABORTED`, as in trial 30; they are recorded only and are not
admission criteria. The `gate_native_judge` restatement prints `GATE PASS: native judge trial 32 ADMITTED 6b94fac0… at full
tier: suite 464.96 s (-33.93% vs oMLX MTP-off), semantic PASS, 0 garbled (1 admitted full trial(s), none contrary)`. Its
`--negative-control` prints `CONTROL PASS` (5/5 perturbed copies convicted). Files: `runs/native-decode-glue-fusion-exact-a/gate/`.

Against the TASK reference (trial 30, 482.44 s, the base tree): **−3.62%**. That is an ENABLE: any stable paired gain with an
ADMITTED trial and no regression. It misses the WIN bar (≤ 458.32 s) by 6.6 s.

## Before → after (trial 30 → trial 32, full tier, median of 3 per cell)

| Cell | TTFT s (t30 → t32) | TPOT ms (t30 → t32) | Request s (t30 → t32) |
|---|---|---|---|
| e1k/o1024 | 0.3073 → 0.3071 (−0.06%) | 14.182 → 13.456 (−5.12%) | 14.82 → 14.07 (−5.01%) |
| e10k/o1024 | 2.4510 → 2.4456 (−0.22%) | 14.894 → 14.158 (−4.94%) | 17.68 → 16.93 (−4.25%) |
| e100k/o1024 | 29.3681 → 29.3455 (−0.08%) | 19.916 → 19.268 (−3.26%) | 49.74 → 49.06 (−1.37%) |
| e1k/o8192 | 0.3270 → 0.3256 (−0.43%) | 13.778 → 13.082 (−5.06%) | 113.18 → 107.48 (−5.04%) |
| e10k/o8192 | 2.4686 → 2.4652 (−0.14%) | 12.625 → 12.033 (−4.69%) | 105.87 → 101.03 (−4.58%) |
| e100k/o8192 | 29.3895 → 29.3539 (−0.12%) | 18.526 → 17.952 (−3.10%) | 181.14 → 176.38 (−2.63%) |
| **Suite** | | | **482.44 → 464.96 (−3.62%)** |

**Section 4 rule.** Every cell TTFT is within +2% of trial 30; all six are slightly faster. No cell TPOT is worse; all six
improved by 3.1–5.1%. Hence `regressions: none`. Machine copy: `runs/native-decode-glue-fusion-exact-a/judge/judge-full-1-vs-trial30.json`.

### Every judge trial of this task

| Trial | Id | Tier | Commit | Verdict | Suite |
|---|---|---|---|---|---|
| 29 (base reference, earlier task) | native-prefill-moe-a-fast-1 | fast | 84c53d58 | SCREENED | 82.10 s |
| 30 (base reference, earlier task) | native-prefill-moe-a-full-1 | full | 84c53d58 | ADMITTED | 482.44 s |
| 31 | native-decode-glue-fusion-exact-a-fast-1 | fast | 6b94fac0 | SCREENED | 79.98 s (−2.58% vs t29) |
| 32 | native-decode-glue-fusion-exact-a-full-1 | full | 6b94fac0 | **ADMITTED** | 464.96 s (−3.62% vs t30) |

Receipts: `runs/native-decode-glue-fusion-exact-a/judge/receipt-fast-1.json` and `receipt-full-1.json`. Judge evidence:
`/Users/infini-studio/Research/inkling2-native-judge-evidence/trials/native-decode-glue-fusion-exact-a-full-1`. Host prechecks
(`judge/host-precheck.txt`): free + inactive + speculative was 91.4 GB before the fast trial and 91.2 GB before the full
trial (≥ 60 GB); swap used 3.4 GB at both. No judge request ran under `lock_run`.

## Evidence — where the verify's time goes (R0)

Files: `runs/native-decode-glue-fusion-exact-a/r0/price-tail.json` (raw), `price-tail.json` (summary with the correction).

- **Census.** One exact depth-2 verify (L = 3 rows) on the base launches **4097** kernel primitives: AsType 677, Compiled* 1012,
  CustomKernel 501, RMSNorm 309, Concatenate 308, Contiguous 276, Gather 270, Matmul 252, Sum 240, Multiply 146, SliceUpdate 96.
- **Top glue classes by count.**
  - The L2 clip: 144 clips, each four launches (Compiled cast·scale, Multiply, Sum, Compiled epilogue).
  - RMSNorm with its casts: 309 norms plus about 370 AsType.
  - The conv windows: 192 AsType + Concatenate.
- **Serialized verify eval.** 21.39 ms at e1k, 31.73 ms at e100k.
- **Pre-registered STOP rule.** Dependent-chain floors (RMSNorm 7.5 µs, Sum 8.7 µs, Compiled 5.2 µs, AsType 4.2 µs) price
  the tail at 78% (e1k) / 53% (e100k) of verify eval. That is ≥ 20%, so no STOP.
- **Correction (measured).** The floor chains are host-encode-paced, so they overprice GPU time.
  - I timed the real verify in one command buffer (`MLX_MAX_OPS_PER_BUFFER` / `MLX_MAX_MB_PER_BUFFER` huge; `mx.async_eval` =
    host encode, the following wait = GPU). Host encode is ≈ 9.4 ms against ≈ 20.3 ms of GPU at e1k, and the production
    cycle is GPU-paced.
  - Removing 990 glue launches (R1b + R2 + R3) cut GPU per verify 20.33 → 19.16 ms, about 1.2 µs of GPU per removed in-chain
    launch.
  - The real headroom is therefore well under the R0 estimate. The task forecast "verify GPU −10..−25%" did not hold: it was
    **−5.8%**. TPOT moved −3.1..−5.1% and the suite −3.6%, below the forecast −5..−15%.

## Hypothesis and levers

**Claim.** Fusing priced glue chains into `mx.fast.metal_kernel` kernels that copy MLX's per-element math and reduction order
cuts verify GPU time while staying `array_equal`. Each fusion applies identically to the 1-row decode and every exact-verify row.

**Falsifier.** Any pre-registered rule failing: tail < 20%; no chain made `array_equal`; a paired TPOT pair not positive;
identity vs base failing; a non-ADMITTED full trial. None fired for the shipped rungs; R1 v1 failed and was rejected.

**Lever: fusion.** Three rungs, each with its own kill switch (default ON). `model_impl.set_glue_fusion(model, clip=, rms=,
conv=)` flips them and rebuilds the compiled traces. They are reached only by the single-token decode (`length == 1`) and the
exact verify (`verify == "exact"`). Prefill chunks and the generic verify keep the stock ops byte for byte.

## Rungs and VERDICTs

| Rung | Switch | What | Exactness | Paired (AB BA AB BA AB) | VERDICT |
|---|---|---|---|---|---|
| R1 v1 | (superseded) | L2 clip as one kernel; per-element `elem_to_loc` (64-bit div/mod) | 480/480 `array_equal` | TPOT e1k −0.23%, e100k −0.64% (FAIL); GPU 20.31 → 20.63 ms | **REJECTED** |
| R1b | `RUNTIME_G_CLIP` | Same kernel with a 32-bit row base from the view's strides; D = 128 copies `row_reduce_simple`, D = 16 copies `row_reduce_small`; the full layers' tau epilogue folded in | 480/480 | measured with R2 (below); GPU alone 20.35 → 20.05 ms | candidate, ON |
| R2 | `RUNTIME_G_RMS` | Every per-visit RMSNorm with a cast (h_n; attention-input/q/k/v; MLP; value norm) as a copy of `rms_single_row`, casts in registers, stock's promoted compute type (bf16 at layer 0) | 720/720 eager + compiled | R1b + R2 vs base: TPOT e1k/256 13.80 → 13.18 ms (+4.56%, 5/5), e100k/128 17.98 → 17.46 ms (+2.90%, 5/5), e1k TTFT/64 +0.62% faster | candidate, ON |
| R3 | `RUNTIME_G_CONV` | The exact verify's conv window (`AsType` + `Concatenate` of 3 state rows) as one copy kernel | 240/240 | vs R1b + R2: TPOT e1k +1.51% (5/5), e100k +0.87% (5/5), e1k TTFT +0.34% faster (median; 4/5 pairs) | candidate, ON |

Every pair, sample and arm is preserved in `r1/paired-ab.json`, `r2/paired-ab.json` and `r3/paired-ab.json`. Tokens were
identical in every paired run. Host thermal pressure level was 0 and swapouts were flat during both passing runs.

**Model-level exactness** (`r1/check-clip-rms.json`, `r3/check-conv.json`). Every verify forward in a real MTP request was run
with arm A, evaluated, fully rolled back, then rerun with arm B. All of the following were `array_equal`: the full-vocab logits,
the draft taps, every visit's written KV rows, and all 192 conv-state rows. That held for 17 cycles at e1k and 9 at e100k, per
check. MTP-off tokens were identical at e1k × 128. Census: 4098 → 3300 (R1b + R2) → 3108 (R3).

**One-command-buffer GPU time per depth-2 verify, e1k.** Base 20.33 ms → R1b + R2 19.56 ms → R3 19.16 ms
(`r1/gpu1cb-*.json`, `r3/gpu1cb-conv-*.json`).

## R-final — full-length output identity

File: `runs/native-decode-glue-fusion-exact-a/rfinal/identity.json` (three chunks; the first run was cut by the tool's
10-minute foreground limit after 4 complete cells).

- The final HEAD with defaults was compared with all three switches off, i.e. the base `f00c5f65` code paths. Both arms used
  native defaults: MTP on, depth 2, exact verify, `native.load` as in `native_e2e`.
- **Tokens identical on all 9 cells:** the six judge cells at full length (e1k/e10k/e100k × o1024/o8192) and the three gate
  prompts × 128.
- Independently, the HEAD's decoded text equals the base tree's own judge output (trial 30, repeat 0) on all six judge cells.
- Trial 32's outputs are judged by the judge's semantic layer (PASS) and garble check (0).

Local `native_semantic` before any judge request: `SEMANTIC PASS: faithful 7/7, no-needle leaks 0, local-only hits on deep
probes 0/6` (`judge/native-semantic-local.json`).

## Prefill unchanged

- **Diff scope.** Every fused path is gated on `length == 1` or `exact` / `verify == "exact"`. Prefill calls `project(...,
  exact=False)` with `length > 1` and `_pre` / `_post` with `verify=False`, so it takes the stock `_l2_clip`, `_unit_rms`,
  `nn.RMSNorm` and `concatenate` ops unchanged.
- **TTFT guard.** In trial 32 every cell TTFT is 0.06–0.43% faster than trial 30. The fast trial and the paired TTFT cells are
  within noise.

## Smoke

- `python -m enginetailor.models.inkling2.smoke` prints `SMOKE PASS: inkling2 lane arms=3 prompts=3 … apps=48` after R2 and R3
  (`smoke/lane-smoke-r2.txt`, `smoke/lane-smoke-r3.txt`).
- The repo-wide `python -m enginetailor.smoke` (venv Python 3.9) exits rc=1 **identically on base and candidate**.
  `smoke/smoke-base.txt`, `smoke-r2.txt` and `smoke-r3.txt` have the same FAIL set: torch, tomllib and `itertools.pairwise`
  are missing from the shared venv. That is an environment property, not caused by this change; nothing was installed.

## Recipes, skills, knowledge

**`recipe_outcomes`:**
- `rmsnorm-fused-kernel-substitution` = **HELD**. A single fused RMSNorm kernel replacing the multi-launch norm paid off on
  this launch-heavy decode, here as a bit-exact copy rather than the recipe's 1-ULP variant.
- `mlx-lazy-node-construction-is-not-submission` = **HELD**. Pricing needed submission-level timing: the dependent-chain build
  and eval overpriced GPU work, and the one-command-buffer split separated encode from GPU.
- `residual-add-norm-fusion` = **NOT_APPLICABLE**. No residual add was folded into a norm. The `_post` residual feeds
  `_unit_rms` and `attn_res_mix`, and its FP32 value is reused, so that fusion was not attempted in the time box.

**What each consulted recipe changed.**
- The rmsnorm recipe's 1-ULP failure-mode note pushed the copy to MLX's exact `rms_single_row` order, because this task's bar is
  bit-exactness.
- The lazy-node recipe made me re-price R0 with one-command-buffer timing before choosing rungs.
- The residual-add recipe's transfer notes (exact launch cuts that did not pay e2e on M4) are why each rung had to pass its own
  paired run and not just a census.

**New recipe (local measurement, plus this independent judge acceptance).**
`runs/native-decode-glue-fusion-exact-a/r2/recipes/exact-glue-fusion-by-copying-mlx-reduction-order.md`.

**Skills read:** `skills/enginetailor-profiling`, `skills/metal-profile-report`, `skills/enginetailor-measurement-design`
(+ `references/metal.md`), `skills/enginetailor-launch-graph`, `skills/enginetailor-acceptance` (exact class).

**KernelWiki** (`mwiki query 'rms_norm kernel reduction order fused'`, `'small kernel launch overhead dependent dispatch
barrier'`): `msl-gemv` (reduction-order discipline), `mlx-custom-rms`, `mlx-residual-rms` (fused vs fast RMSNorm on M4; no
single-kernel win implied), `fusion`, `mlx-async-evaluation` (dependent-chain evaluation boundaries). They are hypotheses only;
acceptance is trial 32.

**MLX sources copied** (oMLX-bundled MLX 0.32.4 headers, `mlx/include/mlx/backend/metal/kernels/`):
`reduction/reduce_row.h`, `reduction/ops.h`, `unary_ops.h`, `binary_ops.h` and the `rms_single_row` structure. No vendor
package was modified; nothing was installed. The interpreter is the oMLX-bundled CPython 3.11 used by the judge engine
(`runs/native-decode-glue-fusion-exact-a/run.sh`).

## Why ENABLE (integration value)

**Default-ON, exact (token-identical) decode / verify speedup.**
- It is admitted on its own full trial with every cell faster.
- It adds three reusable, kill-switched exact kernels (`l2_clip_fused`, `rms_norm_fused`, `conv_window`) that later decode work
  can build on.

**STOP-side facts.**
- The task's expected suite gain (−5..−15%) and verify-GPU gain (−10..−25%) were not reached.
- The measured in-chain cost of a glue launch is ≈ 1.2 µs of GPU, so the remaining ≈ 3100 primitives bound further glue-only
  gains at a few percent. The remaining verify time is mostly experts, dense GEMV and attention.

## Ambiguities recorded

- **Precision label.** The contract's `precision: mlx_affine_q4_mixed_bf16` is the closest registered name for the NVFP4 /
  MXFP8 / BF16 layout (intake risk note); copied as declared.
- **Smoke.** The prompt requires `python -m enginetailor.smoke` PASS. It cannot pass in the shared venv for reasons unrelated
  to this task (see Smoke). The lane smoke, which the supervisor's verification uses, passes.

TASK-DONE native-decode-glue-fusion-exact-a
