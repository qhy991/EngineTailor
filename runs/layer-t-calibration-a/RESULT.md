---
slug: layer-t-calibration-a
verdict: STOP
gate: FAIL
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: velocity_rel_l2_video_max_over_steps
metric_before: 0.0
metric_after: 0.0999
metric_direction: lower
metric_level: L2
cell: 2
gate_module: enginetailor.models.minimax_h3.gate_judge
precision: bf16
fp8_baseline_attr:
recipe_outcomes: sdpa-relerr-acceptance-bar-vla=DID_NOT_HOLD;autoregressive-rollout-compounds-fusion-drift=HELD;teacher-forced-tokens-do-not-freeze-stage-conditioning=HELD;feedback-rollout-gate-length-must-match-production=HELD
direction_id: layer-t-gate
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: A per-step teacher-forced DiT velocity rel-L2 cannot bracket a Layer T on this target - the mandated "faithful" precision controls measure 8.2e-2..1.0e-1 (video) while a surgical 2% gain harm measures 6.3e-2, i.e. the accepted and the harmful bands overlap and the decision anchor's 3x separation fails on both cells and both modalities.
direction_evidence: RESULT.md,runs/layer-t-calibration-a/metrics-s2-conflict.json,runs/layer-t-calibration-a/metrics-s1-establish.json,runs/layer-t-calibration-a/diag-tf.patch
summary: Teacher forcing is exact and repeatable (zero floor bit-identical, reference byte-exact with the frozen capture) but the metric is not discriminant - faithful kernel/precision swaps reach 1.0e-1 velocity error, above the 6.3e-2 of a surgical 2% gain harm, so no bar separates them; only gross model shortcuts (2.5e-1..8.5e-1) sit clear.
---

# Layer T calibration study - does a teacher-forced per-step DiT error separate faithful from harmful numerics changes?

**Read-only measurement task** (`change_class: measurement`, `integration_policy: archive_only`).
Nothing was committed; every source change is a diagnostic patch kept as
`runs/layer-t-calibration-a/diag-tf.patch` and the vendored tree was restored before handoff
(`git status --porcelain -- enginetailor/` is empty). No judge trial was requested, no judge,
gate, config or reference store was touched.

## 0. Answer to the one question

**No.** On both registered cells, with a bit-exact zero floor, the mandated *positive*
(faithful arithmetic) controls produce **8.2e-2 .. 1.0e-1** per-step velocity rel-L2 (video,
max over steps) while the mandated *negative* control that is a small surgical harm
(`H3_DIAG_TF_PERTURB=20:1.02`) produces only **6.3e-2**. The positive band overlaps and even
sits above the surgical negative band, so the decision anchor ("worst positive at least 3x
below the best negative") fails: **0.00x / 0.15x measured, needs >=3x**. Only gross model
shortcuts (`--layers 40/46`, `--core-reuse 2`) sit clearly apart, at 2.5e-1 .. 8.5e-1.

Verdict **STOP**. A Layer T built on this observable would be a rubber stamp for any accepted
precision change and would convict only changes the campaign already refuses on sight.

## 1. Instrument and the two exactness proofs

Diagnostic patch (`runs/layer-t-calibration-a/diag-tf.patch`, 244 lines, `h3_dit.c` only), env
knobs read once, all off by default:

- `H3_DIAG_TF_DUMP=<dir>` - before step *k*'s `h3_dit_forward`, write the host `video_latent`
  and `audio_latent` as raw f32 to `<dir>/in-<k>.{v,a}`; after it, write `video_velocity` and
  `audio_velocity` to `<dir>/out-<k>.{v,a}`. Hooked in the CPU Euler sampler
  (`h3_dit_denoise_euler_preview`) and in the RES sampler (`h3_dit_denoise`).
- `H3_DIAG_TF_LOAD=<dir>` - before step *k*'s forward, overwrite the host latents with
  `<dir>/in-<k>.{v,a}` (teacher forcing; combined with `DUMP` to record the variant's velocity).
- `H3_DIAG_TF_PERTURB=<block>:<scale>` - multiply DiT block *block*'s attention-output
  projection output by `<scale>`. **How, exactly:** that projection has no bias, so scaling its
  output is identically "scale the projection's dequantization scales", which are f32 and
  one-per-output-channel (5376). Implemented as one `h3_gpu_add_scaled_f32` on
  `blocks[b].out_scales` at load time (`out = out*scale + out*0`). *Rejected first
  implementation:* bf16->f32->scale->bf16 on the activation tensor; it re-rounds every element
  of a 300k-element bf16 tensor each step and injected a re-quantization term ~15x larger than
  the intended 2% gain, which made 1.02 and 1.10 indistinguishable for the wrong reason. The
  weight-side version is exact and is what the tables below use.
- One stderr line per process: `h3 diag: tf <mode> <steps>` (e.g. `h3 diag: tf dump+load+perturb 20`).

Every arm ran through `runner.run_cell(record, cell, out, extra_flags=..., env_overrides=...)`
under the shared Metal lock, `H3_CPU_SAMPLER=1` for reference and variants alike. Build:
`python -m enginetailor.models.minimax_h3.build --out runs/layer-t-calibration-a/build-diag`
(0 warnings, `binary_sha256 b0afcec7…`), one prepared set
(`--enginetailor-prepare`, `h3 diag: int8 weights prepared` in every arm's stderr).

**Does the CPU sampler run the same DiT path as the GPU sampler? Yes - confirmed two ways.**

1. *Source.* `h3_dit_denoise_euler_preview` branches on `gpu_sampler_requested(dit)`
   (`h3_dit.c`), and with `H3_CPU_SAMPLER=1` it takes the host loop that calls
   `h3_dit_forward(...) -> encode_forward(...)`. The GPU branch (`denoise_euler_gpu`) calls the
   same `encode_forward` at `h3_dit.c:2881`. Only the Euler integrator (host vs GPU) differs.
2. *Measurement.* The condition (first-frame anchor) is packed once and identical in both
   arms, so the only arm-dependent quantity is the target latent. R0 (`H3_CPU_SAMPLER=1`,
   no other knob) is **byte-exact against the frozen `testdata/h3-baseline-capture.json`**, which
   was frozen with the default GPU sampler:

   | cell | R0 `frames_digest` vs capture | R0 PCM sha256 vs capture |
   |---|---|---|
   | s1-establish | `106735d5…09108` **equal** | **equal** |
   | s2-conflict | `4803b96f…72166` **equal** | **equal** |

   R1 (identical arithmetic, `H3_DIAG_TF_LOAD=ref`) is **bit-identical to R0 for all 20 steps
   and both modalities** (`rel_l2 = 0.000e+00`, dumps byte-equal). That is the zero floor, and
   it holds exactly - so every non-zero number below is arithmetic, not sampler drift.

The reference dumps are 46 MB per cell (80 files: 20 steps x in/out x video/audio;
12,042,24 B video + 9,472 B audio per step). A teacher-forced run costs ~39-46 s wall
(s1 38.8 s, s2 45.2 s), peak footprint 10.97-11.08 GB (ceiling 84 GB); the DiT Euler denoise is
22.6 s of the 45.2 s s2 run.

## 2. Calibration table

`rel_l2 = ||v_var - v_ref|| / ||v_ref||` on the teacher-forced velocity; `max`/`median` are over
the 20 steps; `@k` is the step of the maximum. Cosine is >= 0.9956 for every control in the
table except the crude ones (>= 0.8095), i.e. the errors are amplitude-dominated, not
direction-flipping.

### s2-conflict (fl2va, 896x512x22, 20 steps)

| control | kind | video max | @k | video med | audio max | @k | audio med |
|---|---|---|---|---|---|---|---|
| r1 (repeat, LOAD=ref) | floor | 0.000e+00 | - | 0.000e+00 | 0.000e+00 | - | 0.000e+00 |
| p-qkvrope `--use-slower-unfused-qkv-rope` | positive | 0.000e+00 | - | 0.000e+00 | 0.000e+00 | - | 0.000e+00 |
| p-attnroute `H3_DISABLE_HEAD_MAJOR_ATTENTION_OUTPUT=1` | positive | 0.000e+00 | - | 0.000e+00 | 0.000e+00 | - | 0.000e+00 |
| p-attnout `--use-slower-bf16-attention-output` | positive | **9.987e-02** | 0 | 3.050e-02 | 3.630e-02 | 13 | 2.226e-02 |
| p-mlp `--use-slower-bf16-mlp` | positive | 8.721e-02 | 0 | 3.453e-02 | 4.438e-02 | 13 | 2.536e-02 |
| p-nax0 `H3_NAX=0` | positive | 8.573e-02 | 0 | 3.592e-02 | **5.552e-02** | 13 | 2.531e-02 |
| p-qkv `--use-slower-bf16-qkv` | positive | 8.469e-02 | 0 | 3.738e-02 | 5.544e-02 | 13 | 2.576e-02 |
| n-perturb102 `H3_DIAG_TF_PERTURB=20:1.02` | negative | 6.254e-02 | 3 | 2.679e-02 | 3.707e-02 | 13 | 2.200e-02 |
| n-perturb110 `H3_DIAG_TF_PERTURB=20:1.10` | negative | 7.434e-02 | 1 | 3.084e-02 | 3.780e-02 | 13 | 2.430e-02 |
| n-perturb200 `H3_DIAG_TF_PERTURB=20:2.00` | negative | 1.433e-01 | 0 | 6.347e-02 | 1.153e-01 | 13 | 7.007e-02 |
| n-layers46 `--layers 46` | negative | 2.481e-01 | 0 | 1.003e-01 | 2.535e-01 | 13 | 1.764e-01 |
| n-layers40 `--layers 40` | negative | 3.929e-01 | 1 | 1.117e-01 | 2.924e-01 | 12 | 2.253e-01 |
| n-corereuse2 `--core-reuse 2` | negative | 4.379e-01 | 1 | 0.000e+00 | 1.611e-01 | 17 | 0.000e+00 |
| n-perturb100 `…PERTURB=20:1.00` | degenerate | 0.000e+00 | - | 0.000e+00 | 0.000e+00 | - | 0.000e+00 |

### s1-establish (t2v, 896x512x22, 20 steps)

| control | kind | video max | @k | video med | audio max | @k | audio med |
|---|---|---|---|---|---|---|---|
| r1 (repeat, LOAD=ref) | floor | 0.000e+00 | - | 0.000e+00 | 0.000e+00 | - | 0.000e+00 |
| p-qkvrope | positive | 0.000e+00 | - | 0.000e+00 | 0.000e+00 | - | 0.000e+00 |
| p-attnroute | positive | 0.000e+00 | - | 0.000e+00 | 0.000e+00 | - | 0.000e+00 |
| p-mlp `--use-slower-bf16-mlp` | positive | **9.405e-02** | 8 | 5.452e-02 | 7.825e-02 | 7 | 3.573e-02 |
| p-nax0 `H3_NAX=0` | positive | 9.292e-02 | 6 | 5.612e-02 | 9.830e-02 | 7 | 3.018e-02 |
| p-qkv `--use-slower-bf16-qkv` | positive | 8.180e-02 | 6 | 5.438e-02 | **1.014e-01** | 7 | 3.369e-02 |
| p-attnout `--use-slower-bf16-attention-output` | positive | 8.177e-02 | 6 | 5.161e-02 | 5.826e-02 | 8 | 3.249e-02 |
| n-perturb102 | negative | 6.655e-02 | 8 | 3.616e-02 | 7.830e-02 | 7 | 2.392e-02 |
| n-perturb110 | negative | 9.000e-02 | 8 | 4.226e-02 | 7.319e-02 | 8 | 2.916e-02 |
| n-perturb200 | negative | 1.458e-01 | 7 | 1.004e-01 | 1.654e-01 | 8 | 1.157e-01 |
| n-layers46 `--layers 46` | negative | 3.060e-01 | 4 | 1.455e-01 | 3.060e-01 | 10 | 2.079e-01 |
| n-layers40 `--layers 40` | negative | 3.832e-01 | 5 | 2.077e-01 | 3.570e-01 | 10 | 2.407e-01 |
| n-corereuse2 `--core-reuse 2` | negative | 8.493e-01 | 1 | 0.000e+00 | 1.547e-01 | 9 | 0.000e+00 |
| n-perturb100 | degenerate | 0.000e+00 | - | 0.000e+00 | 0.000e+00 | - | 0.000e+00 |

Per-step arrays for every row are in `runs/layer-t-calibration-a/metrics-<cell>.json`
(`per_step_rel_l2`), all dumps in `runs/layer-t-calibration-a/dumps/<cell>/<arm>/`.

## 3. The separation, and why the anchor fails

Two of the six mandated positive controls are **structural no-ops** and carry no information:

- `H3_MPS_GQA=1` gates only `h3_gpu_gqa_causal_bf16` (`h3_gpu.m:4355`), which is the *text
  encoder's* causal GQA kernel - it never touches the DiT denoise attention (`h3_gpu_sdpa_bf16`,
  the 23.7% of a denoise step). Per TASK I substituted another upstream attention route,
  `H3_DISABLE_HEAD_MAJOR_ATTENTION_OUTPUT=1` (plain `h3_gpu_sdpa_bf16` + `h3_gpu_linear_int8_bf16`
  instead of the head-major pair). It measured **bit-identical** to the reference on both cells -
  a genuinely useful datum (a pure layout/route change is exactly faithful) but it cannot serve
  as a positive *control* with headroom.
- `--use-slower-unfused-qkv-rope` is likewise **bit-identical** on both cells.

So the informative positive class is the four precision-path swaps (`p-mlp`, `p-qkv`,
`p-attnout`, `p-nax0`): int8 NAX / fused kernels replaced by their close-reference BF16 MPS
equivalents - exactly the class of change the campaign would *accept*.

**Decision anchor** ("worst positive's per-step rel-L2, max over steps, at least 3x below the
best negative's, min over steps"), evaluated on both cells and both modalities:

| cell | modality | worst positive (max) | best negative (min) | ratio | >=3x? |
|---|---|---|---|---|---|
| s1-establish | video | 9.405e-02 (p-mlp) | 0.000e+00 (n-corereuse2) | 0.00x | **FAIL** |
| s1-establish | audio | 1.014e-01 (p-qkv) | 0.000e+00 (n-corereuse2) | 0.00x | **FAIL** |
| s2-conflict | video | 9.987e-02 (p-attnout) | 0.000e+00 (n-corereuse2) | 0.00x | **FAIL** |
| s2-conflict | audio | 5.552e-02 (p-nax0) | 0.000e+00 (n-corereuse2) | 0.00x | **FAIL** |

The 0.000e+00 is real but degenerate: with `--core-reuse 2` the core is re-evaluated on even
steps with the reference's own input, so those steps reproduce the reference **exactly**
(`rel_l2 == 0` at k=0,2,…,18 and at k=19, whose core evaluation the sampler forces). It is a
useful instrument check - the "evaluated" steps are bit-for-bit the reference - but it is not a
meaningful negative reading. Dropping the two structurally-zero controls gives the honest
reading, and it still fails:

| reading | s1 video | s1 audio | s2 video | s2 audio |
|---|---|---|---|---|
| explicit anchor, but best-negative min over non-degenerate steps | 0.15x | 0.17x | 0.15x | 0.24x |
| most bar-favourable: worst positive max vs the *weakest* negative's own max | 0.71x | 0.72x | 0.63x | 0.67x |

Under the most favourable reading the faithful positives are still **above** the surgical
negatives by 1.4-1.6x. A >=3x separation appears only if the surgical controls are dropped from
the negative set:

| negatives kept | s1 video | s1 audio | s2 video | s2 audio |
|---|---|---|---|---|
| crude only (`--layers 46/40`, `--core-reuse 2`) | 9.03x | 3.52x | 4.38x | 5.27x |

## 4. Proposed bar, and its two-way margin

Because the mandated negative set forbids it, **no admissible bar exists**. For the record, the
best bar one could write - on max-over-steps, the aggregate the `autoregressive-rollout-…`
recipe demands - is ~0.15 (video) and ~0.12 (audio):

| bar | positive-side margin | crude-negative margin | largest surgical harm | outcome |
|---|---|---|---|---|
| video 0.15 | 1.50x (s2) / 1.59x (s1) | 1.65x (s2) / 2.04x (s1) | 1.433e-01 | **admitted** |
| audio 0.12 | 2.16x (s2) / 1.18x (s1) | 1.34x (s2) / 1.29x (s1) | 1.153e-01 | **admitted** |

It brackets "accepted precision change" against "gross shortcut" with only ~1.2-2.0x margin -
below the 3x the anchor asks for - and it passes a 2% gain error on one block as faithful. The
the bands it must separate are named by `p-attnout`/`p-qkv` (accept) and `n-layers46`/
`n-layers40`/`n-corereuse2` (reject).

## 5. What Layer T resolves that Layer N could not

Free-running (no teacher forcing), final frame (`frame-0021`) PSNR against R0's frames:

| cell | `--use-slower-bf16-mlp` (faithful) | `--layers 46` (harmful) | separation |
|---|---|---|---|
| s1-establish | 19.47 dB | 16.38 dB | 3.1 dB |
| s2-conflict | 21.67 dB | 12.65 dB | 9.0 dB |

Layer N is unusable, as the campaign already found: an *accepted* precision change lands at
19.5-21.7 dB, a level no acceptance bar could admit, and on s1 it is only 3 dB worse than a
50->46-block shortcut. Layer T resolves the *mechanism* (it shows the faithful change is an
amplitude error of 8-10%, not a trajectory divergence) but not the *decision* - which is the
finding.

## 6. Curve shape

- **Video**: peaks at the *first* steps and decays monotonically - s2 positives `@0`,
  s2 crude negatives `@0-1`, s2 perturbs `@0-3`; s1 positives peak mid-early (`@6-8`).
  Error is largest where the schedule is noisiest (sigma high) and falls towards the clean end.
- **Audio**: flat, with a broad late peak (`@7-13`), and roughly half the level of video.
- `n-corereuse2` is the exception: a hard alternation (0 on even steps, 0.44/0.85 at k=1).
  A max-over-steps bar sees it; a mean/median bar would not (`median = 0.000e+00`), which is
  the `autoregressive-rollout-…` recipe's point, restated.
- The perturb family **saturates**: video max 6.25e-2 (1.02) -> 7.43e-2 (1.10) -> 1.43e-1 (2.00)
  for (s-1) = 0.02 / 0.10 / 1.00. Response is 1 : 1.19 : 2.29 where the input is 1 : 5 : 50.
  Inferred cause (not separately measured): the fused consumer of the projection output is
  `gated = residual + branch*gate`, immediately RMS-normalized inside `h3_gate_adaln_bf16`, so a
  pure gain change on the branch is largely renormalized away. Consequence: a *tiny* gain error
  registers like a *whole-model* precision swap, so the metric is not even monotone in harm.

## 7. Open problems for a judge integration

1. **The pinned baseline binary cannot be instrumented.** The judge would have to run the
   frozen baseline to produce `in-<k>.*`, which the TASK forbids. Practical options, none free:
   freeze the reference dumps once and treat them as the oracle artifact (they are build- and
   revision-specific, 46 MB/cell, 276 MB for the six cells); or reconstruct inputs from the
   baseline's own trajectory replayed with `H3_CPU_SAMPLER=1` in a sanctioned read-only run.
   Note the recipe `teacher-forced-tokens-do-not-freeze-stage-conditioning`: injected reference
   latents are a *diagnostic* control - the registered e2e gate must still run the candidate's
   own upstream conditioning (here, the once-packed first-frame anchor).
2. **Storage.** 46 MB per teacher-forced cell (80 files); 276 MB for the six judged cells,
   more for `m4-water-107`. f16 dumps would halve it at the cost of a second rounding.
3. **Cost.** ~39-46 s per teacher-forced cell on this box (s1 38.8 s, s2 45.2 s), i.e. roughly
   one extra generation per candidate per cell - comparable to the 2-AB/BA full-tier regression
   the campaign already runs, so cost is not the blocker; discrimination is.
4. **The corpus is two cells.** The TASK fixes s1/s2 for the calibration; a continuation should
   check whether `s4-water` (1344x768, the production shape, 28% of the suite weight) shifts the
   faithful class.
5. **No bar may be set from this evidence.** Recalibration is an owner action
   (`skills/enginetailor-acceptance`: a worker never widens a bar for its own candidate).

## 8. Evidence, and what would reopen this

- Reference exactness: `runs/layer-t-calibration-a/runs/{s1-establish,s2-conflict}-r0/record.json`
  vs `enginetailor/models/minimax_h3/testdata/h3-baseline-capture.json`.
- Per-step metrics: `runs/layer-t-calibration-a/metrics-s1-establish.json`,
  `metrics-s2-conflict.json`; helper `compare.py`. PSNR: `psnr-s1-establish.json`,
  `psnr-s2-conflict.json`; helper `psnr.py`.
- Raw velocity dumps and per-run records: `runs/layer-t-calibration-a/dumps/<cell>/<arm>/`,
  `runs/layer-t-calibration-a/runs/<cell>-<arm>/{record.json,stderr.log}`.
- Instrument: `runs/layer-t-calibration-a/diag-tf.patch` (applied, built, run, reverted).
  Sweep driver: `runs/layer-t-calibration-a/sweep.py` (`--only` resumable).

Result is **falsified for this metric, not a failed measurement**: the instrument is exact
(zero floor bit-identical, reference byte-exact) and the negative answer is measured.

**What would reopen it.** (a) A metric on a quantity that is *not* RMS-renormalized downstream,
e.g. per-step error of the accumulated latent after the Euler update rather than of the
velocity, measured with the same controls - a bar there could plausibly separate, and the
perturb saturation suggests the velocity is the wrong surface. (b) A faithful class whose
biggest member is measured below the surgical-harm class on a *third*, production-shape cell.
(c) An owner decision that a 2%-gain surgical change is not a harm - then the crude-negative
separation above (3.5-5.3x) becomes admissible, and the campaign should say so explicitly.

## 9. Consulted sources

Skills: `enginetailor-acceptance` (a bar must be calibrated against the faithful class and must
still convict the negative control; continuous outputs need a worst-step bound as well as an
aggregate), `enginetailor-measurement-design` (prove the admission rule has power before spending
candidates; bound the worst row/token/step). Doc: `docs/CALIBRATION.md` (teacher-forced per-step
comparison on one reference trajectory, not free-running identity).

Recipes and how each changed a decision:
`sdpa-relerr-acceptance-bar-vla` **DID_NOT_HOLD** - its rule (calibrate the bar against the
measured faithful reordering class) is the reason this study measured the faithful class first,
but its quantitative premise did not transfer: the VLA faithful class is ~5e-3, ours is
2.0e-1-1.0e-1, ~20x larger, which is exactly why no bar exists here.
`autoregressive-rollout-compounds-fusion-drift` **HELD** - bounded the worst single step as its
own stage instead of a trajectory mean; that choice is what exposes `n-corereuse2`
(median 0.000e+00, max 8.493e-01) and the overlap. `teacher-forced-tokens-do-not-freeze-stage-conditioning`
**HELD** - kept teacher forcing as a labelled diagnostic control and blocked any reading of it as
the acceptance authority; sentence: injected reference latents cannot be the e2e gate.
`feedback-rollout-gate-length-must-match-production` **HELD** - ran the full 20-step production
schedule per cell rather than a truncated gate.

Metal KernelWiki (CPU-only `mwiki query`, cited pages):
`wiki/quantized-matmul-validation.md` (score 23, source-reported - separate quantization error
from kernel error; keep partial-failure diagnostics) - the frame for reading `p-qkv`/`p-mlp` as a
quantization-class change and the perturb as a kernel-side one; `wiki/quantization.md` (score 8 -
evaluate weight/KV/activation precision separately, never equate a smaller artifact with less
latency); `wiki/llamacpp-validation.md` (score 8 - prevent empty runs and attribute a numerical
difference by operator semantics, keeping the boundary between observed source and unknown build
explicit). Queries "分离 faithful 与 harmful 数值改动", "teacher-forced per-step error does not
predict end-to-end quality", "先验证数值不变再谈加速" (no match) were also run.

## 10. Boundaries honoured

Read-only: no commit, `change_class: measurement` diff is empty; `vendor/h3c` restored;
`enginetailor/` clean. No judge request, no judge/gate/config/reference-store change, no package
install, no remote push. All model processes through `runner.run_cell` under the shared Metal
lock, one at a time, peak footprint 11.1 GB <= 84 GB. `CUDA_VISIBLE_DEVICES=0` as leased.

Note on the generic smoke gate: `python -m enginetailor.smoke` exits 2 on this box before any
change, because many of its modules import `torch`, which is absent from the frozen shared venv
and must not be installed. Its failure count is identical before and after this task (no source
change is kept). The lane smoke `python -m enginetailor.models.minimax_h3.smoke` **PASSES**
(`SMOKE PASS: minimax_h3 lane … vendored=67 deviations=1 capture=frozen source_digest=b0be1b59d943`).

TASK-DONE layer-t-calibration-a
