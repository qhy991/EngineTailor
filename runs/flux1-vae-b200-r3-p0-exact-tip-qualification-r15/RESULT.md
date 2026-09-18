---
slug: flux1-vae-b200-r3-p0-exact-tip-qualification-r15
verdict: FAIL
gate: n/a
default_on: false
win_bar_met: false
strategic_merge: false
regressions: external GPU3 contamination; no runtime authority
metric_name: vae_decode_ms
metric_before:
metric_after:
metric_direction: lower
sla_target: 10.000
metric_level: L2
cell: 16
gate_module: omoe.gate_flux_vae
precision: bf16
fp8_baseline_attr:
metric_profile_authority: false
source_authority: false
commit_authority: false
recipe_outcomes: ceiling-estimates-expire-when-the-tip-moves=NOT_APPLICABLE;native-fragment-reachability-gates-fuse=NOT_APPLICABLE
direction_id: flux-vae-sub10-r3-p0-exact-tip-qualification-r15-literal-readiness-loops
direction_outcome: TESTED_FAIL
direction_reason_code: VERIFIER_REJECTED
direction_reason: Direct NVML sample 629 observed a foreign non-descendant compute process on leased GPU3, irreversibly invalidating the zero-retry qualification.
direction_evidence: runs/flux1-vae-b200-r3-p0-exact-tip-qualification-r15/qualification-r15/qualification.json,runs/flux1-vae-b200-r3-p0-exact-tip-qualification-r15/qualification-r15/monitor/ledger.jsonl,runs/flux1-vae-b200-r3-p0-exact-tip-qualification-r15/qualification-r15/receipts/compiled-contract-post.json
direction_reopen_trigger: A newly dispatched zero-retry qualification under an uncontaminated exclusive GPU3 lease.
summary: R15 is verifier-rejected before CUDA or correctness authority because external GPU3 contamination made the compiled-contract post receipt unclean.
---

# Result

`FAIL / TESTED_FAIL / VERIFIER_REJECTED`. Immutable tip and setup proofs passed, both literal readiness loops completed, the compiled-contract pre receipt was clean, and the exact manager-main compiled-contract check passed. Its post receipt was cumulatively unclean, so the zero-retry contract terminated immediately.

The first violation is ledger sample 629 at `2026-08-10T01:15:07.341Z`: foreign PID `1436418`, start ticks `29943722`, cwd `$HOME/Megakernels-hazy-v2-ablations`, argv `$HOME/miniconda3/envs/sglang/bin/python -m examples.llama1b.benchmark_fixed_reduce_timeline --help`, on leased UUID `sha256:d52a8965cb16039f8981cf945b49554622a612cc970f45f5f5b3945109d1921b`. It was not a task descendant and was not touched.

The orphaned watchdog (`1423237`, start ticks `29933959`) and monitor (`1419337`, start ticks `29931421`) were validated from `/proc` with PPID 1 and the exact worktree cwd/argv, then stopped through the common sentinel without signals. The watchdog exited cleanly; the monitor summary is correctly red with 1291 samples and 622 violation samples. Evidence remains under `runs/flux1-vae-b200-r3-p0-exact-tip-qualification-r15/qualification-r15/`.

No CUDA preflight, vendor probe, smoke, focused tests, gate, negative control, rollback gate, benchmark, selector, final authority, metric, source change, or commit was attempted. The seven copied controls were removed only after their evidence copies were preserved; the seven pinned ecosystem closure files remain for handoff. HEAD remains `1e497ab21b1f64cd4f4112d7708c5540aecccade` with no tracked or staged change.

TASK-DONE flux1-vae-b200-r3-p0-exact-tip-qualification-r15
