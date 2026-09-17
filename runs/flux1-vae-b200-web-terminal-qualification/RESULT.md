---
slug: flux1-vae-b200-web-terminal-qualification
verdict: FAIL
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: qualification evidence incomplete
metric_name: vae_decode_ms
metric_before: 16.167327880859375
metric_after: 16.167327880859375
metric_direction: lower
sla_target:
metric_level: L2
cell: 16
gate_module: omoe.gate_flux_vae
precision: bf16
fp8_baseline_attr:
recipe_outcomes:
direction_id: flux-vae-web-terminal-qualification
direction_outcome: TESTED_FAIL
direction_reason_code: VERIFIER_REJECTED
direction_reason: The qualification missed its hard worker wall and the no-retry profiler ledger did not expose the required physical 18-up2 and 21-up3 named-launch counts.
direction_evidence: RESULT.md,runs/flux1-vae-b200-web-terminal-qualification/qualification.json
direction_reopen_trigger: Re-run a bounded read-only qualification whose profiler emits the required selector-specific launch counters.
summary: Executed checks were green, but the qualification missed its hard wall and lacked selector-specific runtime launch-count proof.
---

# Result

The immutable tip/base/HEAD/campaign ref all remained `1e497ab21b1f64cd4f4112d7708c5540aecccade` (tree `e52d8285f92fc48c51864553a04da6f5b76f4e33`). All nine closure files matched their canonical source SHA-256 values byte-for-byte, and compiled-contract validation passed.

Initial smoke passed and the focused suite passed (`101 passed`). The default authority printed `GATE PASS` (rel-L2 `7.105430e-03`, cosine `0.999974906`), the negative lane printed `CONTROL PASS`, and combined continuation rollback printed `GATE PASS` (rel-L2 `7.111090e-03`, cosine `0.999974787`). Every lane reported untouched input and all 244 model tensors untouched.

The single literal benchmark observed samples `[16.167327880859375, 16.166912078857422, 16.13609504699707, 16.355295181274414, 16.669919967651367]` ms, median `16.167327880859375` ms, span `0.5338249206542969` ms, and `noise_ok=true`. The profile observed 14.6141 ms GPU busy, 215 launches, 7.403773 ms convolution, exactly two SM100 strided-dgrad launches, and one native SM100 SDPA launch. Because the hard wall was missed, these observations are not terminal metric/profile authority.

This is FAIL rather than a green terminal STOP because the worker hard wall was missed and the bounded profiler's emitted ledger did not expose the mandatory selector-specific proof of exactly 18 up2 and 21 up3 named launches. No retry, source change, commit, or default change was made.

TASK-DONE flux1-vae-b200-web-terminal-qualification
