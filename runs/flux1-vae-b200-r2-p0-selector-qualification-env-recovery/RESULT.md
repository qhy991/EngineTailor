---
slug: flux1-vae-b200-r2-p0-selector-qualification-env-recovery
verdict: FAIL
gate: FAIL
default_on: false
win_bar_met: false
strategic_merge: false
regressions: required focused verifier failed with cudaErrorDevicesUnavailable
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
direction_reason: The exactly-once focused verifier rejected the immutable tip when torch.accelerator.current_stream returned cudaErrorDevicesUnavailable on leased GPU 3, so no gate, metric, or selector ledger is authority.
direction_evidence: RESULT.md,runs/flux1-vae-b200-r2-p0-selector-qualification-env-recovery/evidence/qualification.json
direction_reopen_trigger:
summary: Exact-tip selector qualification failed closed at the required focused verifier; no gate, metric, profile, default change, or performance conclusion is admitted.
---

# RESULT — FLUX VAE R2 Phase-0 selector qualification environment recovery

## Outcome

`FAIL / TESTED_FAIL`. The overlay repair itself resolved the required package
pins, the vendor probe passed, and both smoke runs passed. The one authorized
initial focused-test command then returned `1 failed, 100 passed`: the exact
meta-leaf fullgraph test reached `torch.accelerator.current_stream()` and
PyTorch raised `cudaErrorDevicesUnavailable` for the leased B200.

TASK.md declares any red or missing authority a failure and permits no retry.
Accordingly I did not run the accepted gate, negative control, rollback gate,
literal benchmark, or two-arm profiler. Historical `16.1673 ms` and selector
counts are not reused. There is no current denominator, reachability proof, or
performance claim.

## Five-step decision record

### 1. Memory

I consulted `recipes/INDEX.md`, the FLUX VAE entry in `EXPERIENCE.md`, and both
machine-declared recipes before running authority.

- `ceiling-estimates-expire-when-the-tip-moves=HELD`: the campaign tip moved,
  so the prior incomplete profile could not qualify this exact tip; a fresh
  measurement was correctly required.
- `native-fragment-reachability-gates-fuse=NOT_APPLICABLE`: its execution-count
  rule determined the planned 18/21/two/one ledger, but the task failed before
  either arm could execute. Flags and source calls are therefore not reported
  as reachability.

### 2. Evidence

The repository-local `omoe-profiling` guidance routes this question to a
complete CUDA-activity ledger, not NCU or nsys. TASK.md further requires one
bounded two-arm torch-profiler process with full, untruncated kernel symbols.
The pre-profile evidence was:

| Authority | Result | Evidence |
|---|---|---|
| immutable closure + compiled contract | PASS | `evidence/00-preflight-and-contract.log` |
| vendor probe | PASS | `evidence/vendor-env.md` |
| initial smoke | PASS | `evidence/02-initial-smoke.log` |
| focused tests | **FAIL** — 100 passed, 1 failed | `evidence/03-initial-focused-tests.log` |
| final smoke | PASS | `evidence/09-final-smoke.log` |
| protected-source/git/process audit + final contract | PASS | `evidence/10-final-audit.log` |

No top kernel or wall share is named because the literal/profile authorities
did not run. Naming a historical or partial kernel ledger here would violate
the task's evidence contract.

### 3. Hypothesis

The falsifiable qualification hypothesis was unchanged: with both continuation
selectors enabled, one warmed decode must emit exactly 39 named Welford-family
launches (21 accepted up3 plus an 18-launch up2 differential), two selected
SM100 strided-dgrad launches, and one native SM100 SDPA launch; the combined
rollback must retain 21 up3 and one native SDPA while removing all up2-candidate
and strided-dgrad launches. The focused verifier failed before this hypothesis
could be tried.

### 4. Try

The exact environment closure was consumed without package, network, source,
test, recipe, default, or cache mutation. The required focused command ran once:

```text
python -m pytest -q tests/test_flux_vae_mid_attn.py \
  tests/test_flux_vae_up3.py tests/test_flux_vae_up2.py \
  tests/test_flux_vae_upsample_convtranspose.py
```

Failure:

```text
FAILED tests/test_flux_vae_upsample_convtranspose.py::test_exact_meta_leaf_is_fullgraph_traceable
torch._dynamo.exc.InternalTorchDynamoError: AcceleratorError:
CUDA error: CUDA-capable device(s) is/are busy or unavailable
1 failed, 100 passed in 10.40s
```

The before-test physical-GPU process inventory was empty. Because the shell
stopped on pytest's red exit, the immediate post-test inventory file was not
written; a later read and the final inventory were empty. This gap is recorded
as another missing authority, not repaired after the fact.

### 5. Judge

The configured acceptance gate did not run and therefore cannot be accepted.
The task is `FAIL / TESTED_FAIL`, `default_on: false`, `win_bar_met: false`, and
`strategic_merge: false`. A new task would require a manager-established change
in the leased CUDA runtime-health precondition; this worker does not retry or
self-dispatch.

## Immutable closure and actual environment

- `.task-base == HEAD == campaign/flux1-vae-b200-web-continuation-r2 ==`
  `1e497ab21b1f64cd4f4112d7708c5540aecccade`; tree
  `e52d8285f92fc48c51864553a04da6f5b76f4e33`.
- Task SHA-256 `93f723f6ff30ba278df64df491abfd36de11a6cbb83fc9a5238e7333a779d650`;
  compiled contract `0dce8cf98caeeeb696e1b74c4bee946c41349879de2c9690958d1557bae7b488`;
  direction snapshot `2e997858f7d9d824fc267ae5427a7dd2cc3cd8d305ef7b70f665414602b3ca91`;
  intake `af88f62f1899309fbccd4f198fb1e8411e9c07d2fe93c6517a5b2d726500b807`.
- Model weights SHA-256
  `f5b59a26851551b67ae1fe58d32e76486e1e812def4696a4bea97f16604d40a3`;
  config SHA-256
  `ad6f0acb584ceb3d136d1e32b684dec65db24bffe9223df2bac0b45539d4e6b5`.
- Lease `CUDA_VISIBLE_DEVICES=3`: NVIDIA B200, UUID
  `sha256:d52a8965cb16039f8981cf945b49554622a612cc970f45f5f5b3945109d1921b`, PCI
  `00000000:08:00.0`, sm_100.
- Python `3.12.3`; torch `2.11.0+cu130`; CUDA `13.0`; Triton `3.6.0`;
  Diffusers `0.39.0`; pytest `9.0.2`; cuDNN Frontend `1.26.0`; cuDNN backend
  runtime API `91900` (`9.19.0.56` distribution); FlashInfer `0.6.14`;
  DeepGEMM `0.1.4.post1`; sgl-kernel `0.4.4`; SGLang absent.
- Python, FlashInfer, DeepGEMM, and SGLang presence differ from the predecessor
  receipt as required to be reported. The static FLUX execution pins match the
  R2 contract, but the leased CUDA runtime was not healthy at the focused
  verifier and is therefore not qualified.
- Every `omoe` import resolved under this task worktree. The overlay RECORD
  hashes matched the manager freeze: cuDNN Frontend
  `48652b8c...c1112f1`, pytest `731e6d9d...5aca072`, and Diffusers
  `b4c992a0...d52fbb`.

## Mutation and handoff audit

No commit was created, as required for this `change_class: measurement` task.
`HEAD` remains at `.task-base`; tracked and staged diffs are empty; all 12
protected runtime/test hashes and the three recipe/index hashes match the
immutable tip. The nine manager-owned controls remain byte-identical,
untracked sidecars. No dependency, site-package, product source, test, recipe,
index, intake, ledger, campaign, or default was changed.

The complete fail-closed receipt is
`runs/flux1-vae-b200-r2-p0-selector-qualification-env-recovery/evidence/qualification.json`.

TASK-DONE flux1-vae-b200-r2-p0-selector-qualification-env-recovery
