---
slug: flux1-vae-b200-r3-p0-exact-tip-qualification-r17
verdict: FAIL
gate: n/a
default_on: false
win_bar_met: false
strategic_merge: false
regressions: "not assessed; the zero-retry authority stopped before correctness and metric execution"
metric_direction: lower
metric_profile_authority: false
source_authority: false
default_authority: false
sla_target: 10.000
metric_level: L2
cell: "16"
gate_module: omoe.gate_flux_vae
precision: bf16
fp8_baseline_attr:
recipe_outcomes: ceiling-estimates-expire-when-the-tip-moves=NOT_APPLICABLE;native-fragment-reachability-gates-fuse=NOT_APPLICABLE
direction_id: flux-vae-sub10-r3-p0-exact-tip-qualification-r17-gpu3-quiet-window
direction_outcome: TESTED_FAIL
direction_reason_code: VERIFIER_REJECTED
direction_reason: "The exactly-once formal-CUDA child exited 2 before sentinel release because its invocation omitted required --identity/--result arguments, so R17 has no positive CUDA control and cannot authorize later gates or metrics."
direction_evidence: RESULT.md,runs/flux1-vae-b200-r3-p0-exact-tip-qualification-r17/qualification-r17/qualification.json,runs/flux1-vae-b200-r3-p0-exact-tip-qualification-r17/qualification-r17/logs/cuda-preflight.log
summary: "R17 is verifier-rejected before CUDA compute; no source, correctness, selector, or metric authority was produced."
---

# R17 exact-tip qualification result

R17 is `FAIL / TESTED_FAIL / VERIFIER_REJECTED`. This is an execution-contract failure, not evidence that the immutable FLUX VAE tip is incorrect or slow.

## Evidence reached before the failure

- Immutable task base and `HEAD` both resolved to `1e497ab21b1f64cd4f4112d7708c5540aecccade`; tracked and staged state began clean and the lease was physical GPU 3.
- The manager quiet-window record, all seven ecosystem files, all seven copied controls, and both normalized helper diffs matched their pinned SHA-256 values.
- The exact manager-main compiled-contract authority passed under clean pre/post receipts.
- Package origins resolved all imported `omoe` modules inside this worktree. Frozen versions passed: Python 3.12.3, Torch 2.11.0+cu130, CUDA 13.0, Triton 3.6.0, Diffusers 0.39.0, pytest 9.0.2, cuDNN Frontend 1.26.0, and backend API 91900.
- The continuous GPU-3 monitor ended clean after 2,146 samples with zero violations. Its maximum observation-completion gap was 0.288363486 seconds and maximum sample-start gap was 0.209064177 seconds. The non-NVML watchdog ended clean after 3,744 polls; maximum poll gap was 0.29945786303142086 seconds and maximum heartbeat age was 0.304579015 seconds.

## Failing authority

The exactly-once formal-CUDA child was launched as PID 1841581/start-ticks 30234974, then exited with status 2 before the start sentinel was released. Its pinned log reports that `--identity` and `--result` were required; the issued invocation omitted `--identity` and supplied unsupported `--output` instead of `--result`.

R17 forbids retrying, reconstructing, or continuing after any red authority. Consequently no CUDA compute or positive descendant observation occurred, and smoke, the 101 focused tests, accepted gate, negative control, rollback gate, five-sample benchmark, selector profile, and final verification authorities were not run. There is no authorized gate result, profile, sample, median, source conclusion, or default conclusion.

## Recipe classifications

- `ceiling-estimates-expire-when-the-tip-moves=NOT_APPLICABLE`: this run produced no fresh metric with which to update or expire a ceiling estimate.
- `native-fragment-reachability-gates-fuse=NOT_APPLICABLE`: source-neutral R17 did not inspect or test a fusion direction.

No recipe was drafted. No source, test, recipe, intake, runtime, package, environment, or default-path change was made, and no commit was created.

TASK-DONE flux1-vae-b200-r3-p0-exact-tip-qualification-r17
