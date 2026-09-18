---
slug: flux1-vae-b200-r3-p0-exact-tip-qualification-v7
verdict: FAIL
gate: n/a
default_on: false
win_bar_met: false
strategic_merge: false
regressions: "initial compiled-contract authority rejected the incomplete pinned intake closure; runtime authorities were not run"
metric_name: vae_decode_ms
metric_before:
metric_after:
metric_direction: lower
metric_profile_authority: false
sla_target: 10.000
metric_level: L2
cell: 16
gate_module: omoe.gate_flux_vae
precision: bf16
fp8_baseline_attr:
recipe_outcomes: ceiling-estimates-expire-when-the-tip-moves=NOT_APPLICABLE;native-fragment-reachability-gates-fuse=NOT_APPLICABLE
direction_id: flux-vae-sub10-r3-p0-exact-tip-qualification-v7-control-fix
direction_outcome: TESTED_FAIL
direction_reason_code: VERIFIER_REJECTED
direction_reason: "The exactly-once compiled-contract authority rejected immutable tip 1e497ab because the registered intake closure references an absent broad snapshot."
direction_evidence: RESULT.md,runs/flux1-vae-b200-r3-p0-exact-tip-qualification-v7/qualification-v7/qualification.json,runs/flux1-vae-b200-r3-p0-exact-tip-qualification-v7/qualification-v7/logs/compiled-contract.initial.log
direction_reopen_trigger: "A newly dispatched immutable tip must contain the complete registered intake closure, including broad.web-continuation-20260804.json, before a fresh zero-retry qualification."
summary: "Phase-0 qualification stopped at the first compiled-contract authority with no CUDA, gate, selector, or metric authority."
---

# Result

`FAIL / TESTED_FAIL / VERIFIER_REJECTED`. The first monitored compiled-contract check failed exactly once because the registered intake references `targets/flux1-vae-b200/ecosystem/broad.web-continuation-20260804.json`, which is absent from the immutable worker tip. The zero-retry contract therefore forbade every later authority.

## Decision protocol

- **Memory:** The two pinned ANTI recipes were consulted. Both are `NOT_APPLICABLE`: the run stopped before model-path reachability, headroom, or selector evidence existed.
- **Evidence:** The authoritative failure is preserved in `qualification-v7/logs/compiled-contract.initial.log`. Clean monitor receipts bracket the single invocation.
- **Hypothesis:** Materializing the registered intake and pinned v7 controls would make the immutable compiled contract self-contained. This was falsified by the missing referenced broad snapshot.
- **Try:** One invocation only: `$HOME/.venvs/omoe-flux-r2-runtime/bin/python -m orchestrate.task_contract TASK.md --strict --check-compiled .task-contract.json --json-out runs/flux1-vae-b200-r3-p0-exact-tip-qualification-v7/qualification-v7/compiled-contract.initial.json`.
- **Judge:** Verifier rejection. No undeclared snapshot was copied, the command was not retried, and no environment/module-origin, CUDA, smoke, test, gate, negative-control, rollback, benchmark, or selector authority was run.

## Monitor evidence

The pinned v7 direct-NVML monitor and non-NVML watchdog remained clean through shutdown:

- physical GPU 3, UUID `sha256:d52a8965cb16039f8981cf945b49554622a612cc970f45f5f5b3945109d1921b`;
- 690 contiguous monitor samples and zero violation samples;
- maximum monitor start gap `0.338220396 s` (limit `1.0 s`);
- maximum observation completion gap `0.338210058 s` (limit `1.0 s`);
- maximum watchdog poll gap `0.47958501998800784 s` (v7 limit `0.75 s`);
- maximum watchdog heartbeat age `0.296075886 s` (limit `0.75 s`);
- initial and final B200 identity exact; monitor and watchdog summaries both `clean: true`.

The complete binding is in `runs/flux1-vae-b200-r3-p0-exact-tip-qualification-v7/qualification-v7/qualification.json`.

## Authority and source disposition

There is no gate result and no `vae_decode_ms` value: `metric_profile_authority` is false. No runtime/default/source/test/recipe/intake content was edited, no source commit was created, and HEAD remains `1e497ab21b1f64cd4f4112d7708c5540aecccade` with zero tracked or staged diff. The required byte-identical registered intake remains untracked for independent contract verification; temporary worktree control copies were removed after their evidence copies were preserved.

TASK-DONE flux1-vae-b200-r3-p0-exact-tip-qualification-v7
