---
slug: flux1-vae-b200-r3-p0-exact-tip-qualification-r16
verdict: FAIL
gate: n/a
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_direction: lower
sla_target: 10.000
metric_level: L2
cell: 16
gate_module: omoe.gate_flux_vae
precision: bf16
fp8_baseline_attr:
recipe_outcomes: ceiling-estimates-expire-when-the-tip-moves=NOT_APPLICABLE;native-fragment-reachability-gates-fuse=NOT_APPLICABLE
direction_id: flux-vae-sub10-r3-p0-exact-tip-qualification-r16-clean-gpu-persistent-shell
direction_outcome: TESTED_FAIL
direction_reason_code: VERIFIER_REJECTED
direction_reason: The direct GPU3 monitor observed 65 contaminated samples from foreign Megakernels compute processes before the first registered receipt, so the zero-retry R16 qualification cannot establish correctness or metric authority.
direction_evidence: RESULT.md,runs/flux1-vae-b200-r3-p0-exact-tip-qualification-r16/qualification-r16/qualification.json,runs/flux1-vae-b200-r3-p0-exact-tip-qualification-r16/qualification-r16/monitor/summary.json,runs/flux1-vae-b200-r3-p0-exact-tip-qualification-r16/qualification-r16/receipts/compiled-contract-pre.json
direction_reopen_trigger: Dispatch a fresh qualification only after the manager proves GPU3 exclusive and no foreign compute process can enter throughout the complete monitored authority window.
summary: R16 was verifier-rejected before CUDA, correctness, selector, or metric authority because the exclusive GPU3 lease was contaminated; no retry or benchmark was run.
---

# R16 exact-tip FLUX VAE qualification

## Verdict

`FAIL / TESTED_FAIL / VERIFIER_REJECTED`.

The immutable task tip and file closure passed, both pinned helper-diff proofs passed, both literal readiness loops passed, and the exact manager-main compiled-contract command returned PASS. The first registered pre receipt was nevertheless unclean because the continuous monitor had already observed a foreign GPU3 compute process. R16 makes any unclean receipt terminal and permits no retry.

## Evidence

- Immutable HEAD and `.task-base`: `1e497ab21b1f64cd4f4112d7708c5540aecccade`.
- Physical lease: GPU 3, UUID `sha256:d52a8965cb16039f8981cf945b49554622a612cc970f45f5f5b3945109d1921b`, NVIDIA B200 SM100.
- Pinned closure: all seven ecosystem files and all seven manager controls matched their required SHA-256 values; normalized v6→v7 and v7→v8 helper hashes matched.
- Monitor identity: PID 1588221/start ticks 30058104; 533 samples; 65 violation samples; exit 2; `clean=false`.
- First contamination: sample 35 at `2026-08-10T01:34:15.364+00:00`, foreign non-descendant PID 1589139 under `$HOME/Megakernels`, running `full_model_benchmark.py` on the leased GPU.
- Monitor timing itself stayed within bounds: maximum observation-completion gap 0.309726819 s and maximum sample-start gap 0.200277294 s.
- Watchdog identity: PID 1588227/start ticks 30058119; clean exit; maximum heartbeat age 0.251111649 s and maximum poll gap 0.17115882103098556 s.
- `compiled-contract-pre.json`: `clean=false`.
- Exact manager-main compiled-contract command: PASS. It was issued after the failed pre receipt in the same queued shell block, but that cannot cure or override the already-terminal monitor rejection.
- `compiled-contract-post.json`: `clean=false`.

## Authorities not claimed

Formal CUDA, package/vendor probes, smoke, the 101 focused tests, accepted gate, negative control, rollback gate, literal median-of-five benchmark, selector profile, final checks, metric/profile authority, source authority, and default authority were not run or claimed after the monitor failure. There are no latency samples and no before/after number.

## Hypothesis and judge

This was a source-neutral Phase-0 qualification, not an optimization trial. The falsifiable qualification claim—GPU3 remains exclusive for the complete authority window—was disproved by the direct monitor. Reopen only with a fresh dispatch after continuous lease exclusivity is externally guaranteed.

## Recipe classifications

- `ceiling-estimates-expire-when-the-tip-moves=NOT_APPLICABLE`: the task never reached a valid fresh metric.
- `native-fragment-reachability-gates-fuse=NOT_APPLICABLE`: the task never reached selector or kernel-symbol authority.

No source, tests, defaults, environment packages, recipes, intake, oracle, gate, harness, or site-packages were changed. No commit was created.

TASK-DONE flux1-vae-b200-r3-p0-exact-tip-qualification-r16
