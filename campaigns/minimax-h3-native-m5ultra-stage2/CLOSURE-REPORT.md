# Closure report: minimax-h3-native-m5ultra-stage2 (manager, draft 2026-11-28T16:20Z)

**Outcome (draft, pending the owner's scope ruling on the video VAE decode route).**
- Phase G STOPPED under its pre-registered rule.
- No source changed in stage 2. The lane tip is the seed `4cab5503`, whose vendored `h3c` equals stage 1's qualified
  and promoted tip `fa12c653`.
- The campaign has no admissible lever above noise left and will close as `stopped_incomplete`.

## What stage 2 measured (worker numbers, manager- and review-checked)

| question | answer | evidence |
|---|---|---|
| Where does production time go? (R4) | m4 step 23.7 s: MPSGraph BF16 SDPA 72.8% (101 TF/s, 81% of BF16 peak), int8 NAX GEMM 26.2% (216 TOPS, 92%), glue 1.0%, idle 0.002%. Attention is 61.8% of an m4 run and 84.3% of p362 (fit −1.95% vs measured). SDPA falls to 72% of peak at N = 110k. | `evidence/m4-kernel-census-a/` |
| Is a BF16 oracle usable? (G1) | Yes. The oracle flags remove every int8 kernel; 2 fresh processes are byte-identical (frames, PCM, 80/80 dumps) on s2 and m4; it costs 1.26× stock. Store v1 is at `~/Research/minimax-h3-oracle/v1/`. But its attention is stock's own MPSGraph SDPA. | `evidence/oracle-gate-determinism-a/` |
| Can a NAX flash kernel beat MPSGraph? | Not as built. Faithful BF16 flash runs 30.8 TF/s (softmax machinery is 56% of it); int8-QK prototypes run 16–19 TF/s; MLX's NAX attention, the best known, runs 94.1 / 78.7 TF/s against MPSGraph's 103 / 89. | `evidence/attn-kernel-substrate-a/` |
| Does an oracle-referenced gate separate faithful from harmful? (G2a) | M2 fails on the registered negatives: the single-block gain controls are non-monotone and sit on a floor. On {n1, n2, n3}, audio separates 7.55× and video 2.56×. M4 separates precision classes (≥ 1069×), but any M4 bar rejects int8 QK, and no faster BF16 kernel exists. | `evidence/oracle-gate-calibration-a/` + `REVIEW-opus-20261128.md` |
| Pre-registered rule (G2c) | C1 holds on both modalities. C2 holds on video and fails on audio: the real K2 numerics are 2.67× over the bar. **G STOP.** int8-QK attention is recorded as measured-falsified under the rule. | `evidence/G-DECISION-RULE-20261128.md`, `evidence/G-DECISION-OUTCOME-20261128.md` |

## Directions

| direction | disposition |
|---|---|
| m4-kernel-census | tested_stop (diagnostic complete) |
| oracle-gate-determinism | tested_stop (oracle deterministic; store v1) |
| nax-flash-attention-kernel | tested_stop (instrument delivered; speed falsified as built) |
| oracle-gate-calibration | tested_stop (rule: C1 ∧ ¬C2) |
| int8-attention | tested_stop (measured falsification under the rule; reopen: an owner recalibration with out-of-sample confirmation) |
| bf16-flash-attention | skip_contract_forbidden (no gate admits it; no faster kernel exists) |
| small-levers-bundle (video VAE decode BF16 route, 10.6% of m4 / 4.0% of p362) | **In scope by owner ruling (2026-11-28).** The first step is a read-only ceiling and attribution measurement, `vae-decode-ceiling-a`, under the pre-registered rule `evidence/VAE-CEILING-RULE-20261128.md`: C_meas(m4) < 2% means close; ≥ 2% goes to an owner discussion. Outcome (`runs/vae-decode-ceiling-a/`): validity 1.0725 PASS; **C_meas(m4) 6.61%** (C_peak 7.89%), C_meas(p362) 2.70% (3.22%). That is ≥ 2%, so the owner discusses a gate. Direction blocked on that ruling. |

### Stage 1's video VAE attempt (owner-cited; it bounds a different mechanism)

Source: `campaigns/minimax-h3-native-m5ultra/evidence/video-vae-decode-a/worker-RESULT.md`. Stage 1's
`video-vae-decode` closed TESTED_STOP / MEASURED_STOP.

**What it attacked.** Not the decode math. It moved the decoder's **build prefix** off the critical path: the Metal
pipeline compile plus the 9 GiB weight load.

**Its measurements.**
- The prefix is 1.29–1.45 s of host work per cell in the judge environment.
- Building it concurrently costs the denoise 0.7–1.8 s.
- The net suite increment is +0.07% to +0.28%, against a ≤ −0.5% requirement.
- The mechanism's ceiling is about 3.2% of the 22-frame suite.
- Its diagnostic split for one 896×512 cell: total 7.756 s = prefix 3.376 (context compile 2.367, weights 1.007) +
  loop 4.379.

**Its second reopen trigger:** "any measured host share of the video VAE decoder stage above 2.5 s per 896×512 cell"
on the judge host. Stage 2's data:
- local: 7.803 − 3.820 = 3.98 s (G1 `census-stock`);
- judge: 1.29 s (stage-1 trial 14).

So the trigger is not met on the judge host.

**Why it does not bound the stage-2 lever.** The stage-2 lever is the decode **math**: FP32 MPSGraph linear and
SDPA, in a BF16 route. At production shapes the decoder is overwhelmingly GPU wait.

| shape | wall | GPU wait | host |
|---|---:|---:|---:|
| m4 | 58.21 s | 53.24 s (91%) | 4.97 s |
| p362 | 190.65 s | 186.55 s (98%) | 4.10 s |

The 896×512 prefix/loop split does not transfer to these shapes.

**Exact headroom.** Glue is 1% of the step and already fused; idle is ≈ 0; GEMMs run at 92% of peak and cannot be
re-tiled exactly; SDPA cannot be changed exactly; fixed costs are < 1% of p362. No exact lever clears noise.m4.

## Risk posture (owner, 2026-11-29; recorded whichever way this ends)

- Every change admitted in stages 1 and 2 is **bit-exact**: frames and PCM are byte-identical to the frozen capture.
  That is what makes stage 1's −28.66% shippable with zero quality risk.
- **The owner's decision.** On 2026-11-29 the owner deliberately opened a **non-byte-identical** change class, video
  VAE decoder numerics only, after the DiT.
  - The trade: a measured ceiling of 6.61% of m4 and **2.70% of p362**, for giving up bit-exactness on the video
    frames.
  - The DiT latents and the PCM stay byte-identical.
  - This is a risk-posture change, not a measurement change.
- **The gate:** `evidence/VAE-GATE-RULE-20261129.md`, fresh-reviewed and frozen before calibration.
- **Hard cap:** one candidate, one admission, no retry.

## Stop-counter accounting (owner ruling 2026-11-29: unchanged for this stage, recorded here)

- **The asymmetry.** A read-only diagnostic must declare `verdict: STOP`.
  - When its normal archive succeeds, `merge.py::_count_archived_outcome` counts it as a STOP: one toward
    `consecutive_stops`, against `max_consecutive_stops` = 3.
  - When the normal archive fails (size limits) and it is archived evidence-only, it is not counted.
  - So the same task class counts or not depending on its evidence size.
- **In stage 2:** five diagnostics were not counted, and one (`vae-decode-ceiling-a`, which found a positive lever)
  was counted. Counters: stops 1, consecutive 1.
- **Effect:** at 3 the campaign enters `replan_required`. That is not terminal: dispatch blocks until an
  evidence-backed `resume-replan`, which resets the counter.
- **Possible controller fix, for a future infra change:** treat `change_class: measurement` /
  `integration_policy: archive_only` tasks as non-outcomes, whichever archive path they take.

## Not done, and why

- **R2/R3 seed re-scores, A/A noise, and Q's stage-end anchor.** Every admission and anchor trial is refused until
  the owner's p362 freeze lands. The freeze aborted on a vendored-tree check: main holds the promoted tip
  (`evidence/freeze-abort-diagnosis-20261128.md`).
  - No candidate was ever produced, so there was nothing to admit.
  - The tip's vendored tree equals stage 1's, which was qualified there (trial 23) and is already promoted on main.
- **D6 visual review:** there was no non-exact change to review.

## Facts for a continuation (not applied)

1. **The audio k = 0 statistic has a perturbation floor.** A ×1.0001 single-block gain reaches an audio excess of
   0.0458, above the candidate's failing 0.0352.
2. **A late-step statistic (k ∈ {13, 19}) would have passed both modalities narrowly.** Choosing it now would be
   optional stopping. It is legitimate only as an owner recalibration, confirmed out of sample (s2 or p362).
3. **The power-of-two QDQ proxy over-states the audio error by about 3.3×** compared with real amax/127 K2 numerics.
4. **Free-running per-sample frame or PCM distance is not a harm metric for DiT-side changes** (a 1% gain gives
   23.7 dB; the whole int8→BF16 GEMM swap gives 28.4 dB). It *is* meaningful for a post-DiT change on identical
   latents, such as the VAE decode.

## Budget

- Tasks: 5 dispatched of 25 (all read-only diagnostics, archived as evidence only; outcome counters 0).
- GPU: ≈ 5.5 GPU h of ≈ 58. Window: ≈ 10 h of 84 used at draft time.
