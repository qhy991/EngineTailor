---
slug: flux1-vae-b200-r3-p0-exact-tip-qualification-r13
verdict: FAIL
gate: n/a
default_on: false
win_bar_met: false
strategic_merge: false
regressions: "qualification monitor watchdog exceeded the heartbeat limit before scientific authorities"
metric_name: vae_decode_ms
metric_before: null
metric_after: null
metric_direction: lower
sla_target: 10.000
metric_level: L2
metric_profile_authority: false
cell: 16
gate_module: omoe.gate_flux_vae
precision: bf16
fp8_baseline_attr:
recipe_outcomes: ceiling-estimates-expire-when-the-tip-moves=HELD;native-fragment-reachability-gates-fuse=NOT_APPLICABLE
direction_id: flux-vae-sub10-r3-p0-exact-tip-qualification-r13-cleanliness-block
direction_outcome: TESTED_FAIL
direction_reason_code: VERIFIER_REJECTED
direction_reason: "The sole monitor watchdog observed a 0.852726879 s completed-observation heartbeat age, above the pinned 0.75 s limit, before the package/CUDA/gate sequence."
direction_evidence: "RESULT.md,runs/flux1-vae-b200-r3-p0-exact-tip-qualification-r13/qualification-r13/qualification.json,runs/flux1-vae-b200-r3-p0-exact-tip-qualification-r13/qualification-r13/monitor/watchdog-violation.json"
summary: "R13 exact-tip qualification was verifier-rejected by the zero-retry watchdog before any correctness or metric authority."
---

# R3 R13 exact-tip FLUX VAE selector qualification

## Outcome

`FAIL / TESTED_FAIL / VERIFIER_REJECTED`.

The source-neutral qualification remained at immutable task base
`1e497ab21b1f64cd4f4112d7708c5540aecccade`. No product source, test, recipe,
intake, runtime, package, environment default, oracle, gate, or harness was
edited, and no commit was created.

The manager-root compiled contract passed under fresh clean pre/post receipts.
The zero-retry watchdog then emitted `nvml_observation_heartbeat_stale` before
the package/module-origin probe, formal CUDA child, smoke, tests, gates,
benchmark, or selector authority could run. `TASK.md` makes that condition an
immediate failure and forbids a restart or retry, so none of the later commands
was invoked and no gate, latency, profile, selector, source, or default-path
authority is claimed.

## Immutable setup evidence

- Manager/control root branch: `main`.
- Worktree HEAD and `.task-base`:
  `1e497ab21b1f64cd4f4112d7708c5540aecccade`.
- Dispatch lease: physical GPU 3 with `CUDA_VISIBLE_DEVICES=3`.
- The literal R13 initial cleanliness block passed exactly once.
- Seven ecosystem-closure files and six controls were copied byte-for-byte and
  verified against their pinned SHA-256 values. Evidence copies remain under
  `qualification-r13/setup/`; the six temporary worktree control copies were
  removed, while the seven required ecosystem files remain present for
  handoff.
- The normalized v6/v7 helper diff matched
  `48987bee436b76741d24eda43af3fe885f5267a34deaeb937c8044df00d04efe`.

## Monitor and compiled-contract evidence

- Root binding: PID `1048341`, start ticks `29707696`.
- Direct-NVML monitor: PID `1088058`, start ticks `29729454`; `MONITOR READY`.
- Non-NVML watchdog: PID `1093693`, start ticks `29731527`; `WATCHDOG READY`;
  `pynvml_imported=false`.
- Compiled-contract pre receipt: clean sample 430, receipt SHA-256
  `47a9d2fdd43e119f68eb40080ea52fc777f6790ee3af0c245d975af1621e1f40`.
- Exact manager-main compiled-contract command: `PASS` (v2,
  `vae_decode_ms`, lower).
- Compiled-contract post receipt: clean sample 513, receipt SHA-256
  `ede431e4680563a0cb1cf01bf27a294887da2b9c76ad6a20031c77d88cf041e3`.

At `2026-08-10T00:42:01.173+00:00`, the watchdog observed heartbeat age
`0.852726879 s`, exceeding the exact `0.75 s` limit. Its maximum own poll gap
was `0.480580514005851 s`. The monitor itself retained exact initial/final B200
identity, no foreign/error/unclean samples, and maximum start/completion/query
durations of `0.433809412 / 0.433816716 / 0.171675132 s`, but correctly exited
2 after observing the watchdog violation. The watchdog and monitor were reaped
once with exit code 2 and were not restarted.

Authoritative raw details and hashes are bound in
`qualification-r13/qualification.json`; the direct cause is preserved in
`qualification-r13/monitor/watchdog-violation.json`.

## Decision protocol

- Memory: R13 explicitly prohibited prior-run inspection and optimization
  work. The two task-pinned recipes are classified below without drafting a
  new recipe.
- Evidence: this Phase-0 task prohibited optimization skills, nsys, NCU, and
  custom profiling. The first red authority was the watchdog; therefore there
  is no admissible top-kernel or wall-share result from this run.
- Hypothesis: the corrected literal cleanliness block would let the immutable
  exact tip advance into the full qualification sequence. It did pass, as did
  the first compiled-contract boundary, but the independent continuous-control
  condition failed before the scientific sequence.
- Try: setup plus monitor/watchdog startup and the first compiled-contract
  authority were executed exactly once. The failed monitor/watchdog pair was
  not restarted.
- Judge: verifier-rejected `FAIL`; the task's gate and metric remain unrun and
  unauthoritative. Reopening requires a new manager-dispatched, fresh-path,
  zero-retry qualification whose watchdog heartbeat remains at or below
  `0.75 s` for the complete registered sequence.

## Recipe classifications

- `ceiling-estimates-expire-when-the-tip-moves=HELD`: this exact-tip task
  needed a fresh literal benchmark to refresh performance authority. The
  watchdog failure prevented that refresh, so historical headroom is not
  promoted into an R13 metric claim.
- `native-fragment-reachability-gates-fuse=NOT_APPLICABLE`: R13 was a
  source-neutral qualification, and it stopped before selector reachability;
  no fusion or native-fragment hypothesis was tested.

No variant was added, so no `VERDICT` docstring is applicable.

TASK-DONE flux1-vae-b200-r3-p0-exact-tip-qualification-r13
