---
slug: flux1-vae-b200-web-up1-up2-convtranspose
verdict: FAIL
gate: n/a
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: vae_decode_ms
metric_direction: lower
metric_level: L2
cell: 16
gate_module: omoe.gate_flux_vae
precision: bf16
fp8_baseline_attr:
recipe_outcomes: none
direction_id: flux-vae-web-upsample-convtranspose-tap-fold
direction_outcome: PARKED
direction_reason_code: DEPENDENCY_UNAVAILABLE
direction_reason: The compiled task contract fails before GPU work because its exact optimization intake and all required injected ecosystem files are absent from this worktree.
direction_evidence: RESULT.md,runs/flux1-vae-b200-web-up1-up2-convtranspose/preflight.md
direction_reopen_trigger: Redispatch from the same campaign integration tip with all seven manager-injected ecosystem files at the TASK hashes and with the cited admission evidence visible in the task worktree.
summary: Immutable dispatch closure failed before GPU work; no candidate source or performance claim was produced.
---

# Result

The task terminates as `FAIL` at its immutable dispatch preflight. The exact
compiled-contract command returned exit status 1 because
`targets/flux1-vae-b200/ecosystem/intake.web-continuation-p2-20260806.json`
does not exist in this worktree. All seven manager-injected ecosystem files
required by TASK.md are absent. TASK.md explicitly makes this condition a hard
failure and forbids the worker from repairing protected infrastructure.

## Five-step decision record

1. **Memory.** `recipes/INDEX.md` and `EXPERIENCE.md` were consulted. The task
   declares no recipe ids, and the index has no direct Flux VAE upsampler or
   ConvTranspose recipe. The only directly relevant experience entry is the
   earlier Flux VAE bring-up; it does not waive this task's immutable intake
   closure.
2. **Evidence.** The task cites 1.521008 ms of conservative same-boundary
   up1+up2 headroom against a 0.898022 ms 5% bar, but both the cited admission
   markdown and the cited archived JSON are absent locally. More importantly,
   the required compiled-contract checker itself prints `task contract: FAIL`.
   The complete receipt is in
   `runs/flux1-vae-b200-web-up1-up2-convtranspose/preflight.md`.
3. **Hypothesis.** The admitted hypothesis was that offline FP32 tap folding
   into stock BF16 `conv_transpose2d` at exactly up1 and up2 would remove each
   nearest-resize producer and save at least 5% or 1 ms end to end. It was not
   legal to test after the immutable closure failed.
4. **Try.** No source, test, oracle, judge, dependency, selector, model, or
   campaign file was changed. No GPU command, smoke, test, gate, profiler,
   paired timing block, or literal benchmark was run after the preflight
   failure. In particular, NCU and nsys were not used, as TASK.md forbids them.
5. **Judge.** `FAIL`; park the direction as dependency-unavailable. Reopen only
   after a fresh dispatch makes the exact immutable inputs and cited evidence
   visible and the compiled-contract command passes.

## Authority and hygiene

- Branch: `task/flux1-vae-b200-web-up1-up2-convtranspose`.
- `HEAD == .task-base == e94efbf9de6a5d13172177f26319f4ee7703eb79`
  at preflight.
- `TASK.md` SHA-256 matches the compiled contract source hash:
  `1651d9d09fb1d27bb79e874042950ee0ee6805ac2eef1f3b8617acef8ce8de2c`.
- The leased physical device receipt is `3`; it was not accessed.
- `omoe` imports from this worktree in the requested `sglang` environment.
- No variant exists, so no `VERDICT` docstring or runtime portfolio entry was
  added.
- No before/after metric or correctness number is claimed. Gate status is
  `n/a`, not PASS.

TASK-DONE flux1-vae-b200-web-up1-up2-convtranspose
