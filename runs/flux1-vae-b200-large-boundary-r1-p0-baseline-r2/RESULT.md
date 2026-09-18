---
slug: flux1-vae-b200-large-boundary-r1-p0-baseline-r2
verdict: FAIL
gate: FAIL
default_on: false
win_bar_met: false
strategic_merge: false
regressions: faithful gate could not load the target because ANE_MODEL_DIR was unset by the frozen worker environment
metric_name: vae_decode_ms
metric_before:
metric_after:
metric_direction: lower
sla_target: 17.000
metric_level: L2
cell: 16
gate_module: omoe.gate_flux_vae
precision: bf16
fp8_baseline_attr:
recipe_outcomes: ceiling-estimates-expire-when-the-tip-moves=HELD;native-fragment-reachability-gates-fuse=NOT_APPLICABLE
direction_id: flux-vae-large-boundary-r1-p0-baseline
direction_outcome: BLOCKED
direction_reason_code: IMPLEMENTATION_BLOCKED
direction_reason: The frozen worker environment unset ANE_MODEL_DIR, so the first faithful gate could not load the pinned FLUX.1 VAE and the retry-free measurement sequence produced no correctness, selector, or latency authority.
direction_evidence: RESULT.md
direction_reopen_trigger: Redispatch with the pinned FLUX.1 VAE directory supplied through the task environment while preserving the same immutable source, GPU2 lease, commands, and retry-free measurement contract.
summary: Smoke passed, but the first faithful gate failed before model load because the frozen worker environment had no ANE_MODEL_DIR; no later authority was run and no source changed.
---

# FLUX.1 VAE B200 fresh-baseline result

## Verdict

**FAIL / BLOCKED / IMPLEMENTATION_BLOCKED.** The immutable worker source was not
changed. CPU smoke passed, but the first configured faithful gate failed before
loading the target because `ANE_MODEL_DIR` was unset. The task permits one clean
run and no retry after a red authority, so the negative control, UP3 rollback,
five-sample benchmark, and dynamic selector proof were not run. No correctness,
performance, noise, or reachability authority is claimed.

## Decision protocol

1. **MEMORY.** Read the two task-declared recipes and the same-tip GPU2 history.
   The prior `16.054880142211914 ms` result was treated only as an expectation,
   never reused as this campaign's denominator.
2. **EVIDENCE.** Verified the dispatch lease and immutable tree, recorded the
   current GPU/software identity, and ran the mandated smoke gate.
3. **HYPOTHESIS.** The pre-registered claim was that immutable tip `1e497ab21`
   would reproduce `vae_decode_ms <= 17.000` with faithful/control/rollback and
   selector authorities green on exclusively leased GPU2.
4. **TRY.** Smoke passed. The exact faithful gate was then invoked once and
   returned `GATE FAIL` with `FLUX.1 VAE target verification failed:
   ANE_MODEL_DIR is unset`.
5. **JUDGE.** The prerequisite model could not be loaded, so the frozen sequence
   is terminal `FAIL`; continuing or retrying would violate the one-clean-run
   contract.

## Environment and provenance

- Branch: `task/flux1-vae-b200-large-boundary-r1-p0-baseline-r2`.
- `HEAD == .task-base == 1e497ab21b1f64cd4f4112d7708c5540aecccade`.
- Tracked and staged state: clean before execution; no source commit or diff.
- Lease: `.gpu-lease=2`, `CUDA_VISIBLE_DEVICES=2`, campaign flock PID `2367252`
  held `/tmp/ane-b200-gpu-2.lock` from task start.
- GPU: physical index 2, NVIDIA B200, UUID
  `sha256:6069c548e731b045ba01a5dfdc3e2ce94e2093aa679861ff24f9cfe0afd575eb`, PCI `00000000:08:00.0`.
- Driver: `610.43.02`; GPU memory: `183359 MiB`.
- Runtime: `$HOME/.venvs/omoe-flux-r2-runtime/bin/python`, Python
  `3.12.3`, torch `2.11.0+cu130`, CUDA `13.0`, cuDNN `91900`.
- Pre-run physical-GPU2 compute-process query returned no process rows.
- Intake SHA-256 matched the compiled contract:
  `af88f62f1899309fbccd4f198fb1e8411e9c07d2fe93c6517a5b2d726500b807`.

## Commands and outcomes

Environment setup mandated by the worker directive:

```bash
unset ANE_MODEL_DIR ANE_MODEL_REPO ANE_CONDA_ENV
export TMPDIR=/tmp/ane-flux-large-boundary
source $HOME/.venvs/omoe-flux-r2-runtime/bin/activate
```

Smoke:

```bash
python -m omoe.smoke
```

Outcome: `SMOKE PASS — everything imports and the op harness runs.`

Faithful gate, invoked exactly once:

```bash
ANE_FLUX_VAE_CUDAGRAPH=0 ANE_FLUX_VAE_GN_LAUNCH_TUNE=0 ANE_FLUX_VAE_NATIVE_AFFINE_SILU=0 ANE_FLUX_VAE_UP3=1 ANE_FLUX_VAE_UP2_GN=1 ANE_FLUX_VAE_UPSAMPLE_CONVTRANSPOSE=1 ANE_FLUX_VAE_MID_ATTN=1 $HOME/.venvs/omoe-flux-r2-runtime/bin/python -m omoe.gate_flux_vae
```

Outcome:

```text
[!] FAIL  RuntimeError: FLUX.1 VAE target verification failed: ANE_MODEL_DIR is unset
GATE FAIL
```

The negative control, `ANE_FLUX_VAE_UP3=0` rollback, and exact five-sample
benchmark were not invoked after this prerequisite failure. Consequently there
are no raw samples, median, span, or selector/reachability markers to report.

## Recipe outcomes

- `ceiling-estimates-expire-when-the-tip-moves=HELD`: the prior same-tip number
  was not copied forward as authority; this run attempted a fresh denominator
  and reports that none was produced.
- `native-fragment-reachability-gates-fuse=NOT_APPLICABLE`: execution stopped
  before the candidate loaded, so no flag state was misrepresented as dynamic
  reachability and no fusion conclusion is made.

## Delivery boundary

This measurement task produced no worker-owned source, test, recipe, vendor, or
dependency change, so there is nothing to commit. `RESULT.md` remains
uncommitted and `HEAD` remains the immutable dispatch base.

TASK-DONE flux1-vae-b200-large-boundary-r1-p0-baseline-r2
