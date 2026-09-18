---
slug: flux1-vae-b200-r2-p0-selector-qualification-runtime-v2
verdict: FAIL
gate: FAIL
default_on: false
win_bar_met: false
strategic_merge: false
regressions: accepted-gate authority missing after foreign GPU-process contamination
metric_name: vae_decode_ms
metric_before:
metric_after:
metric_direction: lower
sla_target:
metric_level: L2
cell: 16
gate_module: omoe.gate_flux_vae
precision: bf16
fp8_baseline_attr:
recipe_outcomes: ceiling-estimates-expire-when-the-tip-moves=HELD;native-fragment-reachability-gates-fuse=NOT_APPLICABLE
direction_id: flux-vae-r2-p0-selector-qualification
direction_outcome: TESTED_FAIL
direction_reason_code: VERIFIER_REJECTED
direction_reason: "The accepted-gate lane failed its one-shot pre-authority inventory when a foreign Python process occupied 34556 MiB on leased GPU 2, so no configured gate, literal metric, or selector ledger is authority."
direction_evidence: RESULT.md,runs/flux1-vae-b200-r2-p0-selector-qualification-runtime-v2/evidence/qualification.json
direction_reopen_trigger:
summary: "Runtime-v2 exact-tip closure, smoke, tests, and CUDA health were green, but selector qualification failed closed before the configured gate because the leased GPU was contaminated."
---

# Result — FLUX VAE R2 Phase-0 selector qualification runtime-v2

## Outcome

`FAIL / TESTED_FAIL`. The exact campaign tip, model and runtime pins, manager
controls, CUDA preflight, vendor probe, initial foreground smoke, and all 101
focused tests passed. The accepted-gate command itself did not start: its
mandatory immediate pre-inventory found Python PID `1447502` using `34556 MiB`
on physical GPU 2 (`sha256:d0a89d1d2fd60765346f5e7292a0e2fed591703fb9ff324ffe7c1b40df95fda7`).

The PID disappeared before it could be attributed and a later inventory was
empty. TASK.md nevertheless permits zero contamination retries and rejects any
contaminated or missing authority. I therefore did not rerun the precheck and
did not run the accepted gate, negative control, combined rollback gate,
literal benchmark, or manager selector launcher. No historical timing or
selector count is promoted into this task.

## Five-step decision record

1. **Memory.** I consulted `recipes/INDEX.md` and both task-declared recipes.
   `ceiling-estimates-expire-when-the-tip-moves` required a fresh exact-tip
   denominator instead of reusing runtime-v1's quarantined observation.
   `native-fragment-reachability-gates-fuse` required a complete dynamic
   accepted/rollback ledger rather than flags, source reachability, or top-k
   symbols.
2. **Evidence.** Commit/tree, compiled contract, direction and intake hashes,
   all 13 manager controls, model hashes, worktree-local imports, lease
   identity, pinned package versions, synchronized BF16 CUDA execution, smoke,
   and focused tests were recorded before the gate lane. No NCU or nsys was
   used; this measurement task pinned the literal and two-arm profiler
   authorities itself.
3. **Hypothesis.** A clean accepted-versus-rollback qualification would emit
   accepted Welford counts `(10,3,13,13)=39`, rollback
   `(5,2,7,7)=21`, differential `(5,1,6,6)=18`, two versus zero selected
   strided-dgrad launches, and one native SM100 SDPA in each arm while keeping
   input and all 244 model tensors unchanged.
4. **Try.** The accepted lane first queried the leased physical UUID, as the
   noise contract requires. That one-shot check observed 38% GPU utilization,
   34570 MiB total device memory in use, and Python PID `1447502` accounting
   for 34556 MiB. The wrapper exited before invoking
   `python -m omoe.gate_flux_vae`; both task-local compile caches consequently
   contain zero files.
5. **Judge.** The configured gate is missing and cannot be accepted. A later
   clean inventory cannot retroactively repair the contaminated attempt.
   `metric_profile_authority` is false, the selector hypothesis is untested,
   and the correct terminal disposition is `FAIL / TESTED_FAIL`, with no
   source, default, metric, headroom, or candidate conclusion.

## Immutable closure and environment

| Item | Recorded value |
|---|---|
| Dispatch commit / campaign ref | `1e497ab21b1f64cd4f4112d7708c5540aecccade` |
| Dispatch tree | `e52d8285f92fc48c51864553a04da6f5b76f4e33` |
| Task / contract SHA-256 | `8569638c4a8aaa285a4c565836af08308e021d7cd7f20a7f61d94539b9726729` / `af2f5dccbacc4699cc6ee73c9cdfbeceebcbb2f32fa2f5bb2ae9f96d324af4fd` |
| Direction / intake SHA-256 | `a7b443947b26d9310663de2ea21397504610a5d15894be333a8b266d98bafe93` / `af88f62f1899309fbccd4f198fb1e8411e9c07d2fe93c6517a5b2d726500b807` |
| Worker Python | `$HOME/.venvs/omoe-flux-r2-runtime/bin/python` |
| Model directory | `$HOME/models/flux1-dev-r2/vae` |
| Model config / weights SHA-256 | `ad6f0acb584ceb3d136d1e32b684dec65db24bffe9223df2bac0b45539d4e6b5` / `f5b59a26851551b67ae1fe58d32e76486e1e812def4696a4bea97f16604d40a3` |
| Lease | `CUDA_VISIBLE_DEVICES=2`, NVIDIA B200 sm_100, PCI `00000000:07:00.0` |
| Required runtime | Python 3.12.3; Torch `2.11.0+cu130`; CUDA `13.0`; Triton `3.6.0`; Diffusers `0.39.0`; pytest `9.0.2`; cuDNN Frontend `1.26.0`; backend API `91900` |
| Optional runtime | FlashInfer `0.6.14`; DeepGEMM `0.1.4.post1`; sgl-kernel `0.4.4`; SGLang absent |

`torch.accelerator.current_stream()` returned the leased CUDA stream, and a
synchronized `256x256` BF16 matmul was finite. Every inspected `omoe` import
resolved inside this worktree; `PYTHONPATH` was empty, so no predecessor
overlay was used.

## Authority ledger

| Authority | Outcome | Receipt |
|---|---|---|
| Initial compiled contract | PASS | `evidence/task-contract-initial.txt` |
| CUDA current-stream + BF16 matmul | PASS | `evidence/cuda-preflight.txt` |
| Vendor/runtime probe | PASS | `evidence/vendor-probe-command.txt`, `evidence/vendor-env.md` |
| Initial foreground smoke | PASS with exact `SMOKE PASS` | `evidence/smoke-initial.txt` |
| Initial focused suite | PASS, 101 tests | `evidence/focused-tests-initial.txt` |
| Accepted gate | **CONTAMINATED PRECONDITION; command not invoked** | `evidence/gate-accepted.txt` |
| Negative control / combined rollback | NOT RUN after terminal contamination | qualification receipt |
| Literal median-of-five / selector profile | NOT RUN after terminal contamination | qualification receipt |
| Final foreground smoke | PASS with exact `SMOKE PASS` | `evidence/smoke-final.txt` |
| Final focused suite | PASS, 101 tests | `evidence/focused-tests-final.txt` |
| Guard, exact-tip audit, final contract | PASS | `evidence/final-audit.txt` |

The follow-up observation at `2026-08-09T02:50:40Z` found PID `1447502`
gone and the GPU at zero MiB, but it is recorded only as postmortem evidence in
`evidence/contamination-followup.txt`; it is not a replacement authority.

## Metric and selector disposition

There are no fresh timing samples, median, `RESULT_JSON`, output provenance,
profile buckets, complete CUDA symbol ledgers, or accepted/rollback model-state
receipts. `metric_before` and `metric_after` are intentionally blank, and
`metric_profile_authority: false`. The runtime-v1 median and partial top-k are
not reused.

The required selector counts remain preregistered hypotheses, not observations.
In particular, this run makes no claim that the accepted path executed 18 up2
plus 21 up3 launches, two strided-dgrad launches, or one native SDPA launch.

## Recipe outcomes

- `ceiling-estimates-expire-when-the-tip-moves=HELD`: the earlier exact-tip
  observations were not reused after this new dispatch. Since the fresh metric
  lane never ran, no denominator or performance ceiling is admitted.
- `native-fragment-reachability-gates-fuse=NOT_APPLICABLE`: the recipe defined
  the required complete dynamic proof, but neither profiler arm executed.
  Flags and static source therefore remain insufficient and are not classified
  as observed reachability.

No recipe was edited because this contamination event adds no reusable
optimization mechanism.

## Mutation and handoff audit

No product source, test, recipe, index, intake, dependency, site package,
default, campaign file, or shared ledger changed. No commit was created:
`.task-base == HEAD == campaign ref`, commits after base are zero, and tracked
and staged diffs are empty. The 13 manager controls were materialized and
validated byte-for-byte before both compiled-contract checks. The two temporary
manager `.py` copies were then removed because the handoff validator forbids
untracked executable inputs outside `runs/**`; their hashes remain bound in
the immutable and final audit receipts. All retained task evidence is regular,
untracked data under `runs/**`.

The complete fail-closed receipt is
`runs/flux1-vae-b200-r2-p0-selector-qualification-runtime-v2/evidence/qualification.json`
(SHA-256 `da2f7f200bdf01f118fc743d64dd7767655f592424fa19b990d98213960150fa`).

TASK-DONE flux1-vae-b200-r2-p0-selector-qualification-runtime-v2
