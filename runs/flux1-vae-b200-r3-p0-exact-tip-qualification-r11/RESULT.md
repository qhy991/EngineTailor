---
slug: flux1-vae-b200-r3-p0-exact-tip-qualification-r11
verdict: FAIL
gate: n/a
default_on: false
win_bar_met: false
strategic_merge: false
regressions: immutable compiled-contract authority failed before runtime qualification
metric_direction: lower
sla_target: 10.000
metric_level: L2
cell: "16"
gate_module: omoe.gate_flux_vae
precision: bf16
fp8_baseline_attr:
metric_profile_authority: false
recipe_outcomes: ceiling-estimates-expire-when-the-tip-moves=NOT_APPLICABLE;native-fragment-reachability-gates-fuse=NOT_APPLICABLE
direction_id: flux-vae-sub10-r3-p0-exact-tip-qualification-r11-literal-diff-check
direction_outcome: TESTED_FAIL
direction_reason_code: VERIFIER_REJECTED
direction_reason: immutable TASK bytes matched the compiled source hash, but compiled semantic equality failed at exact tip before CUDA and R11 forbids a retry
direction_evidence: RESULT.md,runs/flux1-vae-b200-r3-p0-exact-tip-qualification-r11/qualification-r11/qualification.json
direction_reopen_trigger: redispatch an internally consistent TASK.md and .task-contract.json pair at the same immutable campaign tip
summary: R11 stopped before CUDA because the exactly-once compiled-contract authority rejected the dispatch contract as stale or changed
---

# R11 exact-tip selector qualification

## Verdict

`FAIL / TESTED_FAIL / VERIFIER_REJECTED`.

The first immutable compiled-contract authority returned exit code 1:

```text
task contract: FAIL — .task-contract.json is stale or changed; re-dispatch from the source task
```

R11 defines any red authority as an unretryable failure. The command was not
retried, and no later package, CUDA, smoke, test, gate, benchmark, or selector
authority was run. Consequently there is no gate, latency, sample, kernel,
wall-share, or selector-profile authority for this task.

## Immutable setup evidence

- Manager/control root branch: `main`.
- Worker branch: `task/flux1-vae-b200-r3-p0-exact-tip-qualification-r11`.
- `.task-base == HEAD == 1e497ab21b1f64cd4f4112d7708c5540aecccade`.
- Lease: physical GPU 3 only; `CUDA_VISIBLE_DEVICES=3`.
- All seven ecosystem-closure files and all six manager controls matched their
  pinned source and destination SHA-256 values.
- The literal normalized v6→v7 helper diff matched
  `48987bee436b76741d24eda43af3fe885f5267a34deaeb937c8044df00d04efe`.
- `TASK.md` SHA-256 is
  `cdff409e4226991ef9ff89c7eaee1d7077caacc7b0a5a1c4f6ab232378268d73`,
  which equals `.task-contract.json`'s recorded `source_sha256`; the failed
  check therefore reported semantic/stored-contract drift, not changed TASK
  bytes.

## Monitor and authority evidence

The sole direct-NVML monitor and non-NVML watchdog started from the literal R11
blocks and exited once via the common stop sentinel:

- Monitor: PID 812362/start ticks 29557390, 757 samples, zero violations,
  exact initial/final B200 identity, maximum observation-completion gap
  0.260705645 s, maximum sample-start gap 0.201517488 s, exit 0.
- Watchdog: PID 813785/start ticks 29558791, no NVML import/use, maximum poll
  gap 0.3608607939677313 s, maximum heartbeat age 0.249685022 s, no violation,
  exit 0.
- Fresh pre/post compiled-contract receipts both passed. Their hashes and all
  process/summary bindings are recorded in
  `runs/flux1-vae-b200-r3-p0-exact-tip-qualification-r11/qualification-r11/qualification.json`.
- Compiled-contract command, exactly once:
  `$HOME/.venvs/omoe-flux-r2-runtime/bin/python -m orchestrate.task_contract TASK.md --strict --check-compiled .task-contract.json`.

## Decision protocol and reopening evidence

This was a source-neutral Phase-0 qualification, so the R11 correction forbade
recipe/prior-run reading, optimization skills, profiling, hypotheses, edits,
and commits. Both declared recipes are `NOT_APPLICABLE`; no recipe was drafted.
There are no top kernels or wall-share measurements because the contract check
failed before any CUDA authority.

The precise reopening evidence is a newly dispatched, byte- and
semantically-consistent `TASK.md` / `.task-contract.json` pair at the immutable
tip. Continuing this sequence or generating performance claims from it would
violate the zero-retry authority contract.

## Delivery boundary

No tracked/staged source change and no commit were made. The six temporary
control copies were removed only after their evidence copies were hashed. The
seven registered ecosystem-closure files remain present for worker handoff.
`RESULT.md` and `runs/**` remain uncommitted orchestrator-owned artifacts.

TASK-DONE flux1-vae-b200-r3-p0-exact-tip-qualification-r11
