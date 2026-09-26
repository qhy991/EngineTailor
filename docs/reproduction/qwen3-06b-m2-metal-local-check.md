# Local Qwen3-0.6B Metal checks — 2026-09-25 to 2026-09-26

This is a bounded workstation check for the reproduction entry point. It is
not an EngineTailor paper cell or an optimization WIN. The autonomous local
campaign completed with justified skips after a read-only baseline task, both
before and after the model-lane refactor. The current-source result is below.

## Fixed identity

- Source runtime: `bed7c5e` plus documentation/launcher changes; no Qwen or
  MLX runtime source edit after this commit during the checks below.
- Model: `Qwen/Qwen3-0.6B` at
  `c1899de289a04d12100db370d81485cdf75e47ca`, BF16 safetensors;
  snapshot content manifest SHA-256
  `042737e1fdb552bc7cb75b743a1ec5576eaa860eed33d5a25c580ff31734d840`.
- Host: Apple M2, 10 GPU cores, 16 GiB unified memory; macOS 15.7.3,
  Metal 3; Python 3.12.14, torch 2.13.0, MLX 0.31.2, mlx-lm 0.31.3.
- Workload: batch one, greedy `/no_think`, 512 prompt tokens, 128 output
  tokens, maximum context 2048.

## Observed checks

| Check | Observation | Decision |
|---|---|---|
| `python -m omoe.smoke` | Imports and operator shapes passed after repairing three moved-module imports | Structural PASS only |
| M1-derived `metal-qk-norm-rope` candidate | Teacher-forced 123/128 (96.094%); batch 64/64; split-prefill 2/2; Paris PASS | **GATE FAIL** on M2; cannot be the trusted M2 default |
| Unmodified `public` MLX candidate | Teacher-forced 127/128 (99.219%); batch 63/64 (98.438%); split-prefill 2/2; Paris PASS | **GATE PASS** at the frozen 98% bar |
| `public` negative control | Corrupted predictions 0/128 and 0/64 | CONTROL PASS; gate convicted both stages |
| Stock `mlx_lm.generate_step` product path | Post-first median **16.951917 ms/token** (58.990 tok/s), two warmups and five repeats; TTFT median 257.5095 ms | Baseline measurement, not a candidate speedup |
| Stock profile | `NO_QUALIFYING_CONSUMER`; measured generation-stream boundary waits 12.705/12.759 ms per request, about 0.53% of untouched end-to-end wall | No optimization direction admitted from this diagnostic alone |

The exact contract spelling `--candidate-variant=public` was rerun after the
trust-plane correction. It again passed at 127/128, with batch 63/64,
split-prefill 2/2 and Paris PASS; its derived `--negative-control` convicted
0/128 and 0/64. The gate registry now admits only this reviewed selector and
rejects the M1-derived default as an M2 acceptance command.

The gate timing (24.145553 ms/token for `public`) is teacher-forced candidate
timing and has a different boundary from the stock product-path denominator.
They are not an A/B performance comparison. A future Worker must obtain a
same-session paired product-path measurement before claiming a gain.

## Historical pre-refactor rehearsal

From a fresh checkout of source `c5af336`, the single `run` command passed
environment/model/hardware preflight, created the exact `base` projection,
initialized `qwen3-06b-m2-metal-repro`, and observed a durable Codex Manager
goal before returning. The Manager registered a reviewed ecosystem intake,
classified target-relevant experience, and dispatched one read-only Worker
from the pinned campaign lane. The Worker stayed at its dispatch-base HEAD and
reported STOP after a fresh `public` gate PASS (127/128), convicted control
(0/128 and 0/64), five-sample stock median **17.829099 ms/token**, and a
bounded stock profile reporting `NO_QUALIFYING_CONSUMER`.

The Supervisor independently accepted contract integrity, oracle guard,
structural smoke, the same `public` gate and derived negative control. Compact
events recorded `task_done → verify_pass (ALL GREEN) → archived`; the read-only
source was not integrated as a performance change. After recording Phase 0 and
closing the measured frontier, CampaignState became `complete_with_skips`.
The full local run archive is preserved on the private local evidence ref
`codex/enginetailor-qwen-m2-evidence-20260926` at `2137bf1`; raw logs carry
machine-local paths and are deliberately separate from this public source
projection.

Two earlier frozen rehearsals are retained separately as negative engineering
evidence: the original gate registry could not bind the M2-green `public`
selector, and the original Worker launcher stalled on the Codex CLI update
menu. Both campaigns stopped before a trusted model result; neither is counted
as an optimization failure. Their successor fixes were tested in the historical
complete run and reconfirmed below.

## Current-source rehearsal — 2026-09-26

From a fresh checkout of `7f42ab5` based on the then-current EngineTailor
`main`, the same one-command entry point verified the pinned Qwen snapshot,
Apple M2 identity and environment lock, refreshed the exact `base` projection,
and observed a durable Manager goal. The Manager registered a reviewed broad
ecosystem intake, classified prior recipes against this target, and dispatched
one read-only Worker from its campaign lane.

The Worker passed the `public` gate at **127/128**, with batched **63/64**,
split-prefill **2/2**, and the Paris probe; the derived control convicted
**0/128** and **0/64**. The stock `mlx_lm.generate_step` product path measured
a five-repeat post-first median of **17.680650 ms/token**. Its bounded profile
reported `NO_QUALIFYING_CONSUMER`, so no candidate implementation or paired
speedup was claimed. The Worker kept HEAD at its immutable dispatch base.

The deterministic Supervisor separately accepted contract integrity, oracle
guard, structural smoke, the same positive `public` gate and the derived
negative control. The recorded sequence is `task_done → verify_pass (ALL
GREEN) → archived`; the task verdict is STOP and the merge action is
`archive_only`. The Manager marked Phase 0 complete and closed the measured
frontier as `complete_with_skips`. The current-source raw run archive is held
locally on `codex/enginetailor-qwen-m2-current-evidence-20260926` at
`adbd285`; it is kept outside this public source projection because its raw
environment records contain machine-local paths.

## Later scope correction — 2026-09-26

The [successor screen](qwen3-06b-m2-metal-successor-screen.md) tested a
pre-registered candidate against the same M2 `public` arm and found a repeated
paired product-path gain. The `NO_QUALIFYING_CONSUMER` above remains valid for
the one perturbative generation-stream-boundary diagnostic; it did not survey
all source-bound decode costs. Consequently, `complete_with_skips` records
what the Manager closed under that diagnostic, not a proven whole-target
performance ceiling. The original state and run archive are preserved.
