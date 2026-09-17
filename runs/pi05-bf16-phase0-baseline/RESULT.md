---
slug: pi05-bf16-phase0-baseline
verdict: STOP
gate: n/a
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: strict_bf16_forward_candidate_cuda_event_ms
metric_before:
metric_after:
metric_direction: lower
sla_target: 200.0
metric_level: L2
cell: 13
gate_module: omoe.gate_pi05
precision: bf16
fp8_baseline_attr:
recipe_outcomes: iterative-denoise-graph-replay=HELD;torch-compile-fusion-reopens-graph-replay-stop=HELD
summary: Phase-0 qualification stopped because the required pinned-vendor probe found tip-critical flashinfer absent.
---

# RESULT — Pi05 strict-BF16 Phase-0 baseline

## Verdict

`STOP`. The required immutable-environment probe exited 1 because
`flashinfer`, a `tip-critical` package, is absent from the dispatched
`/home/wwxq/Projects/users/caozhisen/mizar-robo/.venv-gr00t` environment.
TASK.md makes that condition an immediate escalation and forbids an in-worker
install or repair. No source, oracle, gate, harness, benchmark, fixture, recipe,
vendor package, or `site-packages` file was changed.

No fresh latency denominator exists from this run. The exact 10-warmup /
30-repeat benchmark, positive gate, and negative control were intentionally not
started after the mandatory vendor probe stopped the task.

## Decision protocol

1. **Memory:** consulted `iterative-denoise-graph-replay` and
   `torch-compile-fusion-reopens-graph-replay-stop` before considering any
   implementation.
2. **Evidence:** initial and final `python -m omoe.smoke` both printed
   `SMOKE PASS`. The required vendor probe reported torch
   `2.11.0+cu130`, Triton `3.6.0`, CUDA available on Orin `sm_87`, and
   `ModuleNotFoundError: No module named 'flashinfer'`.
3. **Hypothesis:** the dispatched shared environment must contain every
   tip-critical package before a fresh strict-BF16 denominator is legally
   comparable.
4. **Try:** ran exactly
   `python scripts/probe_vendor_env.py --require --out evidence/vendor-env.md`
   under the pinned venv and leased `CUDA_VISIBLE_DEVICES=0`.
5. **Judge:** the probe exited 1, so the environment prerequisite did not hold
   and the task is `STOP`, not `ENABLE`.

## Evidence

- Environment manifest: `evidence/00-environment-manifest.log`
  (`CUDA_VISIBLE_DEVICES=0`, Orin, capability `(8, 7)`, Python 3.12.3,
  torch 2.11.0+cu130, CUDA 13.0).
- Before smoke: `evidence/01-smoke-before.log` — `SMOKE PASS`.
- Required probe transcript: `evidence/02-vendor-probe.log` —
  `COMMAND_EXIT_CODE="1"` and `missing tip-critical: ['flashinfer']`.
- Vendor inventory: `evidence/vendor-env.md`.
- Recipe preconditions and probe footer:
  `evidence/03-recipe-preconditions.log`.
- After smoke: `evidence/04-smoke-after.log` — `SMOKE PASS`.
- Final tracked-source check: `evidence/05-final-source-status.log` —
  unstaged and staged diffs empty; status contains only dispatch-owned
  untracked control files.

## Recipe outcomes

- `iterative-denoise-graph-replay=HELD`: the current tip retains the fixed-shape
  denoise replay implementation in `omoe/graph_pi05.py`, with one
  `torch.cuda.CUDAGraph`, persistent KV/cache addresses, and the default-on
  `ANE_PI05_GRAPH` route. This read-only task did not reimplement it.
- `torch-compile-fusion-reopens-graph-replay-stop=HELD`: the inherited
  strict-BF16 path retains per-stage `torch.compile` fusion in
  `omoe/compile_pi05.py`, including the L/A stage configuration and kill
  switch. It remains relevant to this target, but this task did not exercise or
  modify it after the environment razor failed.

## Reopen trigger

The campaign manager must install and pin a compatible `flashinfer` in the
shared `.venv-gr00t` environment outside any worker session, re-freeze the
package inventory, and show that the same `probe_vendor_env.py --require`
command exits 0 before redispatching this Phase-0 task.

TASK-DONE pi05-bf16-phase0-baseline
