---
slug: mlx-megakernel-variance-forensics
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: candidate_excess_log_block_ratio_variance_explained_fraction
metric_before: 0.5
metric_after: 0.0
metric_direction: higher
sla_target: 0.5
metric_level: L2
cell: 14
gate_module: omoe.gate_mlx
precision: bf16
fp8_baseline_attr:
recipe_outcomes: residual-add-norm-fusion=HELD;cross-backend-norm-rope-cast-parity=HELD;compile-fusion-of-parity-mandated-seams=HELD
stop_reason: HOST_INSTRUMENT_FLOOR
summary: The archived MegaKernel variance is bounded by the balanced protocol's arm-local sampling floor; no candidate-specific mechanism meets the frozen explanation criterion.
---

# RESULT — archived MLX MegaKernel variance forensics

## Verdict

**STOP / `HOST_INSTRUMENT_FLOOR`.** The sole balanced MegaKernel record has
more log block-ratio variance than either accepted true null, but the excess is
explained by an arm-local spread-imbalance effect that is stable under every
single-block omission and independently reproduces in both balanced true
nulls. It is not a MegaKernel field. The candidate-arm-only residual model
explains only **25.369%** of the excess and changes slope sign under
leave-one-block-out, so the strict candidate-specific primary metric is
**0.000 < 0.500**.

The archived candidate remains parked. This task claims no product WIN,
authorizes no candidate rerun, changes no model/default/oracle/gate/harness,
and tries no variant.

## Contract, target, and environment

- `.task-contract.json` is v2 with `warnings: []`; there is no legacy
  ambiguity.
- `python -m orchestrate.task_contract TASK.md --strict`:
  **task contract PASS**.
- Target: Qwen/Qwen3-0.6B revision
  `c1899de289a04d12100db370d81485cdf75e47ca`, archived B=1 greedy no-think
  product records at prompt=512, output=128, max-context=2048.
- Analysis hardware: CPU only on this Apple M1 Pro host. The analysis command
  imported no MLX module, loaded no model, made no Metal call, and performed no
  timing.
- Venv:
  `$HOME/Documents/Infinity/Agent4Kernel/SoundMind/.venv`.
- `ANE_MODEL_DIR`:
  `$HOME/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots/c1899de289a04d12100db370d81485cdf75e47ca`.
- `TMPDIR`: `/tmp/ane-qwen3-06b-m1pro-metal-limit`.
- `.gpu-lease` is exactly `1`; every Python invocation retained
  `CUDA_VISIBLE_DEVICES=1`. No CUDA vendor probe was run.
- No package was installed, removed, upgraded, or edited.

## Five-step decision protocol

### 1. MEMORY

`recipes/INDEX.md`, `EXPERIENCE.md`, and all three contract recipes were read
before the source change.

- `residual-add-norm-fusion` — **HELD**. The archived candidate's 56
  residual/norm boundaries exposed a previously measured conservative
  **0.651505 ms/token (5.355%)** dispatch opportunity. That establishes why
  the candidate existed; it does not excuse its unstable product record.
- `cross-backend-norm-rope-cast-parity` — **HELD**. The width-specialized
  TG128 repair preserved the operation/reduction-order seam and made the
  archived candidate gate-green. This analysis does not reinterpret
  correctness.
- `compile-fusion-of-parity-mandated-seams` — **HELD**. The accepted arm is the
  compiled, parity-preserving default. The recipe's order-preserving compiler
  mechanism remains present and is not a variance discriminator.

No recipe was added: this result applies the pre-registered measurement
contract and does not establish a new optimization mechanism.

### 2. EVIDENCE

The required `omoe-profiling` skill was read in full. It routes speedup work to
wall/op/timeline/kernel evidence, but this task is explicitly CPU-only archival
forensics with zero candidate runs and zero accelerator profiling. Running
`omoe.profile`, `profile_ops`, nsys, or ncu would violate the contract and
would not answer the variance question.

The relevant inherited headroom is the 56-boundary, 0.651505 ms/token figure
above. The new evidence is the exact raw request sequence: **112/112 formal
samples retained** across five records, analyzed once in log-ratio space.

### 3. HYPOTHESIS

Pre-registered falsifiable claim:

> A candidate-specific arm-B local residual signature qualifies only if it
> explains at least 50% of log block-ratio variance above the larger accepted
> null, its fitted slope keeps the same sign after every single-block
> omission, and the same candidate-side structure independently reproduces in
> at least one historical candidate record. A static candidate identity or a
> correlation driven by the sole candidate run is insufficient. Otherwise a
> transferable, leave-one-block-out-stable null/host predictor may bound the
> excess as `HOST_INSTRUMENT_FLOOR`; absent either result, the answer is
> `UNDERDETERMINED`.

The identifiable within-arm local residual was frozen as half the absolute
log range of the two raw requests for that arm in each block. This is invariant
to which of the arm's two positions ran first.

### 4. TRY

Added only:

- `scripts/analyze_mlx_product_variance.py`

The exact task command was run once and emitted:

- `evidence/mlx-megakernel-variance-forensics.json`
- SHA256
  `d249b95ca7dbac71120c167780b1104f9fcc0cd495405673703e789f55b6faa7`

The script uses only the Python standard library. It validates exact field
sets, fixed target and provenance, schedules, sample positions, token/timing
identities, arm projections, and every declared arm/block/headline median,
ratio, delta, and speedup. It emits the retained raw samples, raw-derived block
tables, formulas, robust median/MAD summaries, temporal fits, shared drift,
arm-local residuals, all leave-one-block-out results, and all exact
whole-block label permutations.

### 5. JUDGE

Decision: **STOP / `HOST_INSTRUMENT_FLOOR`**.

The candidate-specific bar is not met. The distinct host/instrument mechanism
does meet the frozen bound and transfers to both accepted balanced nulls, so
this is not `ENABLE / MECHANISM_QUALIFIED` and need not fall back to
`UNDERDETERMINED`.

## Schema and raw-sample validation

No incompatible headline is pooled.

| record | schema/schedule | samples | headline B/A | block-ratio CV | log-ratio variance |
|---|---|---:|---:|---:|---:|
| null run 1 | v2, 3×ABBA + 3×BAAB | 24 | 1.004493395448 | 4.782104% | 0.002237109192 |
| null run 2 | v2, 3×ABBA + 3×BAAB | 24 | 0.998263209295 | 6.924072% | 0.004920805121 |
| MegaKernel | v2, 3×ABBA + 3×BAAB | 24 | 0.867428025425 | 11.120% | 0.012817211629 |
| historical elementwise 1 | v1, 3×ABBA + 2×BAAB | 20 | 0.940548090193 | context only | 0.000544687070 |
| historical elementwise 2 | v1, 3×ABBA + 2×BAAB | 20 | 0.982210379608 | context only | 0.002800481102 |

All five records declare `MEASURED_PRODUCT_AB_EXACT`, the fixed model,
revision, workload, serial same-process execution, distinct runners/models,
one shared public generation callable/stream, and identical package/model/device
identity across arms. The two historical v1 records are used only to test
transfer of a signature; their position-unbalanced headlines are never treated
as schema-v2 nulls.

The raw-derived MegaKernel block ratios are:

`[0.856929285008, 0.883053306320, 0.692802218798,
0.875275137861, 1.007640633242, 0.798967760337]`.

## Variance decomposition

All variance below is population variance of
`r_i = log(median(B_i) / median(A_i))`.

| quantity | value |
|---|---:|
| null run 1 | 0.002237109192 |
| null run 2 / frozen floor | **0.004920805121** |
| MegaKernel | **0.012817211629** |
| excess above larger null | **0.007896406508** |
| candidate variance / null 1 | 5.729× |
| candidate variance / null 2 | 2.605× |

### Order, shared drift, and time

- Balanced ABBA/BAAB deconfounding estimates an outer-versus-inner position
  factor of only **1.005310**.
- ABBA/BAAB explains **0.36%** of the excess.
- Linear block time explains **2.36%** of the excess and is not
  leave-one-block-out stable.
- Shared geometric block level explains **0.53%** of the excess and is not
  leave-one-block-out stable.
- The centered shared block factor ranges from **0.915866 to 1.050451**.
- With only two arms, block-level zero-sum local residuals are necessarily
  `e_A = -e_B`; the artifact records this non-identifiability instead of
  assigning the variance to a preferred arm.

### Candidate-specific test

There is no candidate-only dynamic field in the raw sample schema. The static
module/variant identity does not vary by block and cannot explain variance.

For candidate-arm half-log range alone:

| check | result |
|---|---:|
| total-variance R² | 0.156292 |
| excess explained | **0.253688** |
| required | **≥0.500000** |
| full slope | +1.660788 |
| slope after omitting block 4 | **−4.149345** |
| every-LOO sign stable | **no** |

Historical run 1 contains a candidate-side spread signature, but the sole
MegaKernel fit itself misses the explanation threshold and stability
requirements. Historical correlation cannot rescue a failed candidate fit.
The strict qualified primary metric is therefore **0.000000**.

### Host/instrument bound

Define the arm-local spread imbalance per block as
`d_i = half_log_range(B_i) - half_log_range(A_i)`. With exactly two requests
per arm, a local request excursion changes both that arm's two-sample median
and `d_i`; this is a property of the product sampling instrument, not a
MegaKernel-only field.

| record | slope `r ~ d` | R² | all-LOO slope sign stable |
|---|---:|---:|---|
| MegaKernel | **+1.182422** | **0.629456** | yes; slopes +0.314793 to +1.337092 |
| null run 1 | +1.523718 | 0.716832 | yes |
| null run 2 | +1.080343 | 0.981015 | yes |

On the MegaKernel record this fixed predictor leaves log-ratio variance
**0.004749344791**, below the larger accepted-null floor
**0.004920805121**. It therefore explains **100% of the measured excess**
after clipping at the null floor. The same positive, every-LOO-stable
relationship in both true nulls proves that it is an instrument mechanism.

The largest raw excursion illustrates the result without deleting it: candidate
block 2 has accepted-arm samples **17.296563 / 10.752312 ms/token** versus
candidate-arm samples **10.065552 / 9.366770**, producing ratio 0.692802.
Every sample remains in the authority result.

## Sensitivity, not sample selection

Leaving out each whole candidate block only as a reported sensitivity gives:

- headline B/A range: **0.848527 to 0.882604**, always below 1;
- negative-block count: **4 to 5** of the remaining 5;
- block-ratio CV: **7.723% to 12.191%**;
- log-ratio variance: **0.005680 to 0.015349**.

No leave-one-out value replaces the headline or enters the decision as new
data.

All **64 = 2⁶** whole-block A/B label swaps were enumerated. Because the
MegaKernel arms are not exchangeable, this is sensitivity only: the headline
range is **0.867428 to 1.152833**, exactly half of assignments are below 1,
and the paired sign-flip sensitivities are 0.0625 (mean log ratio) and 0.125
(median log ratio). Exact inferential interpretation is enabled only for the
declared true-null records in the JSON.

## Correctness authority

### Positive native-default gate

Completed under `/tmp/ane-m1pro-metal.lock`:

`python -m omoe.gate_mlx`

| stage | result |
|---|---:|
| teacher-forced main | **127/128 = 99.219%, PASS** |
| sequential B4 | **64/64 = 100.000%, PASS** |
| split-prefill | **2/2 full=incremental, 2/2 oracle, PASS** |
| Paris | `"The capital of France is **Paris**."`, PASS |
| timing samples, ms/token | `[14.782426, 13.691496, 13.387176, 13.576110, 13.721707]` |
| timing median | **13.691496 ms/token** |
| peak MLX memory | 2,457,325,436 bytes |

Authority line:
`GATE PASS top1=127/128 median_ms_per_token=13.691496`.

An initial invocation lost its long-running tool handle after printing only
the optional DeepGEMM fallback, before any gate stage or authority line. No
process remained and it was not used as evidence. The completed invocation
above is the sole positive authority result.

### Negative control

The exact registered negative-control command ran under the same lock:

- deliberately rolled teacher-forced logits: **0/128**, convicted;
- deliberately rolled sequential B4 logits: **0/64**, convicted;
- authority line: `CONTROL PASS: deliberately rolled candidate logits were
  convicted by both teacher-forced stages`.

## Smoke, budget, source, and delivery

- Pre-edit `python -m omoe.smoke`: **SMOKE PASS**.
- Post-edit `python -m omoe.smoke`: **SMOKE PASS**.
- Deterministic benchmark repeats: **1**, exactly as contracted.
- Candidate/model/Metal performance runs: **0**.
- Sample deletions, retries, resampling, favorable subsets, and threshold
  changes: **0**.
- Source changes outside the named script: **0**.
- Wall time remained below the 2-hour budget.
- Worker-owned commit: `8720c36` (`analysis: bound archived MLX product
  variance`).
- `RESULT.md` and `evidence/` remain ignored/uncommitted runtime artifacts.
- No `runs/**` artifact was created, moved, edited, deleted, staged, or
  committed.
- No model variant was tried, so TASK explicitly requires no new variant
  `VERDICT` docstring.

## Reopen discriminator

Reopen only on a later owner-authorized **distinct** candidate or measurement
artifact—not a rerun of this archived MegaKernel. It must preserve the same
workload and judge, pre-register per-request candidate-path fallback/recompile
counters plus host/allocator pressure fields, calibrate those fields on a
balanced true null, and meet the unchanged ≥50% excess-variance explanation
and independent-transfer criteria.

TASK-DONE mlx-megakernel-variance-forensics
