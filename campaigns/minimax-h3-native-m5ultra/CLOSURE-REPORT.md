# Closure report — minimax-h3-native-m5ultra (manager, 2026-11-28)

**Outcome:** the campaign stops early as `stopped_incomplete`, with one direction parked.

- The integrated tip **`fa12c653`** runs the owner's six-shot drama suite **28.1% faster** than unmodified h3.c
  (`8974cc05` + D1).
- Every frame and the PCM are byte-identical to the frozen capture (Layer E), on every judged run of every
  integrated candidate.
- The final qualification is in § Qualification.

## Headline numbers (trusted judge, paired AB/BA vs the pinned baseline)

| milestone | judge trial | suite s (candidate / paired baseline) | change |
|---|---:|---:|---:|
| A/A calibration (baseline vs itself) | 1 | 343.64 / 344.03 | −0.11% |
| DiT core load behind the encoders | 4 | 314.57 / 340.55 | −7.63% |
| + AdaLN tables prepared offline | 7 | 284.96 / 341.11 | −16.46% |
| + int8 DiT weights prepared offline | 9 | 264.93 / 338.11 | −21.64% |
| + background pread warm-up of the prepared set | 12 | 257.84 / 335.83 | −23.22% |
| + fl2va VAE encode beside vision → text | 14 | 247.86 / 336.60 | −26.36% |
| + recycled text-encoder weight buffers (**tip `fa12c653`**) | 20 | 242.15 / 336.99 | **−28.14%** |
| **Final qualification on the exact tip** | **23** | 240.01 / 336.41 | **-28.66%** |
| milestone m4-water-107 (1344×768×107, production shape) | 24 | 538.19 / 554.35 | -2.92% |

Per-cell at the tip (trial 20): s1 −33.2%, s2 −31.8%, s3 −31.1%, s4 −19.0%, s5 −30.8%, s6 −31.9%.

## What changed (all inside `enginetailor/models/minimax_h3/vendor/h3c/`, every change byte-preserving)

1. **The text-independent DiT core runs on a background thread** behind the VAE, vision and text encoders. The core
   is int8 preparation plus the AdaLN schedule.
2. **`h3 --enginetailor-prepare`** writes the AdaLN schedule tables (1.55 GB) and the int8 DiT weights (20.8 GB, 54
   files in total) once per build. The runtime loads them when the fingerprint matches and falls back to computing
   in-process otherwise.
   - The judge runs prepare twice per trial, deleting the output in between, and requires the bytes to match.
   - Prepare takes about 24 s, recorded per receipt.
3. **A background 8 MiB `pread` walk** makes the prepared files resident before denoise.
4. **The fl2va condition VAE encode** runs on its own thread beside the dependent vision → text encoders.
5. **The Qwen text encoder recycles one weight-buffer set per prefetch slot**, instead of 47 GiB of fresh
   allocations per process.

## Judge infrastructure (owner-delegated, each reviewed by a fresh opus reviewer)

- **`dc3eb15a` + `590b25eb` + `a998894a`.** The judge now verifies each arm's build against its own vendored tree.
  - Before this, every candidate that edited the engine was refused (trial 2).
  - Also added: refusal of vendor symlinks and committed product files, a baseline-binary pin, a compiler-equality
    check, and the judge and config sha on every row.
- **`3b5dd119` … `4e28bf8f`.** A timed, twice-repeated, deterministic per-trial `prepare` step (owner note §1).
  - Tree guards on both build trees and the model directory after every run.
  - Process-group kill, a 40 GiB cap, and drift reporting.
- Re-pins of `JUDGE_CONFIG_SHA256` are **on main only**. Standing rule: never merge main into the lane or the
  integration branch, and never dispatch from main, while `gate_judge.py` differs.
- Post-deploy A/A trials: 3 (−0.39%) and 5 (+0.05%), both exact.

## Directions (final dispositions)

| direction | disposition | evidence |
|---|---|---|
| dit-load-weight-prep | tested_win | trial 4 |
| dit-adaln-schedule-offline | tested_win | trial 7 |
| dit-int8-offline-prep | tested_win | trial 9 |
| int8-residency-prefetch | tested_win (ENABLE) | trial 12 |
| fl2va-encoder-overlap | tested_win (ENABLE) | trial 14 |
| text-encoder-path | tested_win (ENABLE) | trial 20 |
| video-vae-decode | tested_stop | trials 15–16. The decoder prefix is only 1.3 s on the judge host, and a concurrent build costs denoise as much. |
| process-startup-compile | tested_stop | trials 21–22. Exact cache, but ≤ 0.2 s judged. |
| determinism-s4 | tested_stop | 28 local runs exact; tip 20/20 |
| denoise-exact-kernels | skip_ceiling_below_bar | Kernel census: exact fusion + idle = 0.005% of the suite; denoise is about 86% of the mixed NA roofline. |
| audio-vae-encoding | skip_ceiling_below_bar | 0.6% of the suite |
| ane-dit-offload | skip_contract_forbidden | ANE is FP16-only; Layer E |
| w8a8-beyond-fc2 | skip_contract_forbidden | Layer N unusable |
| layer-t-gate | tested_stop | Calibration study `layer-t-calibration-a`. The teacher-forced per-step bar is not discriminant: faithful BF16/route swaps sit at 0.08–0.10 rel-L2, above a 2% block perturbation (0.06). See § Layer T study. |
| **prepared-weight-memory-type** | **parked** | Trial 18: the mechanism worked (denoise excess gone, cells −1.1% to −3.3% vs R) but one s4 run was not exact. Candidate kept as `keep/prepared-weight-buffers-a`. |
| final-qualification | tested_stop | trial 23 ADMITTED −28.66%; milestone trial 24 −2.92%; GATE + CONTROL PASS |

**Recipes.** All 199 snapshotted recipes were classified at start. 5 new recipes and 2 transfer lines were added
(commit `c027c2ea`).

## Measured lessons

1. **The fixed cost was page-cache- and SSD-bound, not compute-bound.** One process read about 119 GiB of weights on
   a 96 GB host.
   - Every GiB removed counted for more than its compute share.
   - The cross-process order effect (trial 4: pair-0 −4.3% vs pair-1 −10.9%) disappeared once 24 GiB were no longer
     read.
2. **Local paired A/B overstated setup and host-prefix levers by 2–12 s per cell.** Two exact candidates gained 5–9%
   locally and about 0 in the judge. The causes were extra 20 GB prepared sets resident locally, and warm system
   shader caches in the judge.
3. **Two candidates that added concurrent memory/GPU activity each had one non-exact s4 run.** The tip itself was
   never non-exact. The cause is not localized. Rule: ≥ 8 exact pair-1-state runs of the largest cell before judging
   such a candidate.

## Accounting notes

- Counters: 3 WIN, 3 ENABLE, 3 STOP (consecutive 2). The STOPs are the read-only `final-qualification-a` and `layer-t-calibration-a`, plus one artifact: `fl2va-encoder-overlap-a` was archived with a
  worker-recorded gate FAIL, from the lane copy of `gate_judge.py`. Its unchanged candidate was integrated through
  `-b`.
- Measured STOPs archived as evidence only (`video-vae-decode-a`, `prepared-weight-buffers-a`, `determinism-s4-a`,
  `process-startup-compile-a`, `kernel-census-a`, `dit-load-prep-b`) were not counted, because their verification
  was red, not green.
- Advisory experiment plans were not recorded for `determinism-s4-a` (refused: metric mismatch) or `kernel-census-a`
  (omitted). Neither was backfilled.

## Owner items

1. **Promotion to main: done (owner-approved 2026-11-28).**
   - `promote-target --qualification-task final-qualification-a` landed main **`8a01611f`**, which holds exactly the 11
     vendored `h3c` source files of the qualified tip `fa12c653`. The vendor tree equals the tip's, and the lane smoke
     passes on main.
   - **The `base` refresh failed:** `make_base` reported a changed projection inventory. Campaign promotion status is
     `promoted_base_refresh_failed`. `base` was last synced at main `56c0aa03` (2026-10-29), and 57 files added since
     are unclassified:
     - 35 recipes, 5 of them from this campaign;
     - 10 files of the `enginetailor/headroom` package plus 1 inkling2 rule file;
     - 8 judge/capture scripts in `orchestrate/`, including the inkling2 and minimax judges;
     - 3 campaign tests.
   - **Recovered 2026-11-28 (owner: "之前那条照跑").** The paths were classified: 48 kept, 9 excluded, and the headroom
     `__main__` guarded (main `77ea2b67`). `recover-promotion-base` then succeeded: `base@4cc364c7` from main
     `80416f80`. Promotion status `promoted`. Evidence: `evidence/base-inventory-review-20261128.md`.
   - Target publication (`publish-target`) is blocked until then. It would also need a reviewed video delivery
     adapter: delivery contract v1 covers text inference only.
2. **Residual risk.** Candidate C code, including the prepare step, runs under the judge without an OS sandbox.
   Writes to `$HOME`, `/tmp`, the frozen checkout and the trial directory are not mechanically prevented.
3. **Repo defect** found by a worker: `python -m enginetailor.smoke` cannot pass, because
   `enginetailor/headroom/__main__.py` calls `sys.exit(main())` at import. The lane smoke passes.
4. **Raw evidence: deleted 2026-11-28 on the owner's decision.** That was 12 task folders, about 185 GiB: frames,
   MP4/PCM, build trees, prepared weights and teacher-forcing dumps. Kept:
   - `evidence/EVIDENCE-INDEX.md`, with each task's conclusion, method (dispatched contract + sha256), exact judge
     commands, receipts + sha256, and archived RESULT;
   - `evidence/external-manifests/`, with every deleted file's path, bytes and sha256;
   - the judge ledger and receipts under `~/Research/minimax-h3-judge/`, from which `gate_judge` re-derives every
     admission.
5. **Continuation candidates:**
   - An **oracle-referenced** numeric gate. A candidate's teacher-forced error against a BF16/FP32 oracle must stay
     within the stock int8 path's own oracle error plus a calibrated ε. Only such a gate can admit non-exact SDPA,
     W8A8 or VAE kernels, which are the only large levers at production length.
   - `prepared-weight-memory-type`, about −2%, once the s4 race is understood.

## Owner decision 2026-11-28 and continuation proposals

- The teacher-forced Layer T is cancelled. The continuation uses an oracle-referenced gate.
- Order: fix the ruler, then build the gate on it, then optimize. No budget opened.
- Proposals for owner review: `PROPOSAL-20261128-ruler-and-stage2.html`. Decision record:
  `OWNER-DECISION-20261128-ruler-first.md`.

## Layer T study (`layer-t-calibration-a`, read-only)

The question was whether a teacher-forced, per-step DiT velocity error can separate faithful numerics changes from
harmful ones, so that non-exact kernels could be admitted. Source: `evidence/layer-t-calibration-a/worker-RESULT.md`.

**Setup checks.**
- The instrument works. The stock tip repeats itself bit-identically under teacher forcing (floor = 0), and the
  reference runs are byte-exact against the frozen capture.

**Measured** (video velocity rel-L2, maximum over 20 steps; s1 / s2):

| control | kind | s1 | s2 |
|---|---|---:|---:|
| `--use-slower-bf16-mlp` | faithful | 0.094 | 0.087 |
| `--use-slower-bf16-qkv` | faithful | 0.082 | 0.085 |
| `--use-slower-bf16-attention-output` | faithful | 0.082 | 0.100 |
| `H3_NAX=0` (other GEMM kernels) | faithful | 0.093 | 0.086 |
| one block's attention output × 1.02 | harmful | 0.067 | 0.063 |
| one block's attention output × 1.10 | harmful | 0.090 | 0.074 |
| `--layers 46` | harmful (crude) | 0.306 | 0.248 |
| `--core-reuse 2` | harmful (crude) | 0.849 | 0.438 |

- Exactness-preserving reroutes (`--use-slower-unfused-qkv-rope`, `H3_DISABLE_HEAD_MAJOR_ATTENTION_OUTPUT`) measure
  exactly 0.

**The anchor fails on both cells.**
- The stock engine computes the DiT GEMMs in int8 W8A8, which already deviates about 0.09 from its own BF16 fallbacks.
- Measured against the stock path, a *more* precise kernel looks as far off as a small harm.
- Only crude model shortcuts separate, at ≥ 2.6×.
- Free-running PSNR does separate them, but only weakly: faithful 19.5 / 21.7 dB against harmful 16.4 / 12.7 dB.

**Consequence.**
- A Layer T measured against the stock tip cannot admit non-exact kernels on this model.
- The continuation route is an oracle-referenced metric, as in § Owner items 5.
- Until then the campaign's admission stays byte-exact, which is why the production-length lever (denoise compute)
  remained closed.

## Judge ledger

| trial | round | tier | candidate | verdict | suite vs pinned baseline | all exact |
|---:|---|---|---|---|---:|---|
| 1 | `aa-v2-full-1` | full | `b2f2e275` | NOT_SIGNIFICANT | -0.11% | True |
| 2 | `dit-load-prep-b-fast-1` | fast | `75ca31cf` | NO_RESULT | — | None |
| 3 | `aa-arm-vendor-fast-1` | fast | `507f744e` | SCREENED | -0.39% | True |
| 4 | `dit-load-prep-c-full-1` | full | `75ca31cf` | ADMITTED | -7.63% | True |
| 5 | `aa-prepare-step-fast-1` | fast | `507f744e` | SCREENED | +0.05% | True |
| 6 | `dit-adaln-offline-a-fast-1` | fast | `9b779bd1` | SCREENED | -15.70% | True |
| 7 | `dit-adaln-offline-a-full-1` | full | `9b779bd1` | ADMITTED | -16.46% | True |
| 8 | `dit-int8-offline-a-fast-1` | fast | `f0f30048` | SCREENED | -20.26% | True |
| 9 | `dit-int8-offline-a-full-1` | full | `f0f30048` | ADMITTED | -21.64% | True |
| 10 | `int8-residency-prefetch-a-fast-1` | fast | `d2c166f2` | SCREENED | -18.47% | True |
| 11 | `int8-residency-prefetch-a-fast-2` | fast | `d6e9692f` | SCREENED | -20.90% | True |
| 12 | `int8-residency-prefetch-a-full-1` | full | `d6e9692f` | ADMITTED | -23.22% | True |
| 13 | `fl2va-encoder-overlap-a-fast-1` | fast | `05349f46` | SCREENED | -23.71% | True |
| 14 | `fl2va-encoder-overlap-a-full-1` | full | `05349f46` | ADMITTED | -26.36% | True |
| 15 | `video-vae-decode-a-fast-1` | fast | `78c045ce` | REJECTED | -23.49% | False |
| 16 | `video-vae-decode-a-fast-2` | fast | `78c045ce` | SCREENED | -23.45% | True |
| 17 | `prepared-weight-buffers-a-fast-1` | fast | `0577e21c` | SCREENED | -24.40% | True |
| 18 | `prepared-weight-buffers-a-full-1` | full | `0577e21c` | REJECTED | -27.27% | False |
| 19 | `text-encoder-buffers-a-fast-1` | fast | `a5a3bf4e` | SCREENED | -25.73% | True |
| 20 | `text-encoder-buffers-a-full-1` | full | `a5a3bf4e` | ADMITTED | -28.14% | True |
| 21 | `process-startup-compile-a-fast-1` | fast | `c21e4c51` | SCREENED | -25.45% | True |
| 22 | `process-startup-compile-a-fast-2` | fast | `633c6234` | SCREENED | -25.59% | True |

## Qualification

The exact tip `fa12c6537a0f869d124ac2a5e0709b0722415596` was qualified by the task `final-qualification-a`:
read-only, archive-only, independently verified **green**, and archived.

**Full tier, judge ledger trial 23: ADMITTED.**
- Suite 240.01 s against the paired baseline's 336.41 s: **-28.66%**.
- Every run is byte-identical.
- Peak footprint 20.26 GB; swap growth 0.0 GB.
- Wall time 1236.4 s, within budget.

| cell | candidate median s | baseline median s | change | exact | candidate vs trial 20 (same tree) |
|---|---:|---:|---:|---:|---:|
| s1-establish | 27.32 | 41.83 | -34.68% | 2/2 | -1.37% |
| s2-conflict | 34.27 | 50.42 | -32.03% | 2/2 | -0.97% |
| s3-intervene | 33.93 | 50.13 | -32.32% | 2/2 | -1.77% |
| s4-water | 76.34 | 94.15 | -18.92% | 2/2 | -0.25% |
| s5-realize | 34.23 | 49.94 | -31.45% | 2/2 | -1.28% |
| s6-night | 33.91 | 49.94 | -32.11% | 2/2 | -0.54% |

**Milestone, judge ledger trial 24: `m4-water-107` (1344×768×107).**
- Candidate 538.19 s against baseline 554.35 s: **-2.92%**.
- The run is exact. Peak footprint 24.14 GB.

**Controller gate:** `GATE PASS` (trial 23 re-derived) and `CONTROL PASS`.

### Reading the milestone

- The gain is about 16 s per process, a fixed cost: weight preparation, page-cache traffic and the encoders.
- On the 22-frame judged cells that is −19% to −35%. At the production shape, where denoise takes most of the
  538–554 s, it is only −2.9%. The script-length long takes (243 and 362 frames) would see even less.
- So **for the owner's real workload the remaining lever is denoise and VAE compute**:
  - denoise is 73.7% int8 NAX GEMM and 23.7% MPSGraph SDPA;
  - the video VAE decode is 95.8% MPSGraph.
- Each of these changes arithmetic, so it can only be admitted through a calibrated Layer T. A read-only calibration
  study, `layer-t-calibration-a`, was run to give that continuation decision evidence (§ Layer T study).

### Ledger rows added after the draft

| trial | round | tier | candidate | verdict | suite vs pinned baseline | all exact |
|---:|---|---|---|---|---:|---|
| 23 | `final-qualification-a-full-1` | full | `fa12c653` | ADMITTED | -28.66% | True |
| 24 | `final-qualification-a-milestone-1` | milestone | `fa12c653` | MILESTONE | -2.92% | True |
