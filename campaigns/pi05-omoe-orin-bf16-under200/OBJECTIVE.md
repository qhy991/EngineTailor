# OBJECTIVE — Pi05 / Jetson Orin strict BF16 below 200 ms

## Fixed target

| Field | Value |
|---|---|
| Model | Pi05 / `pi05_libero_base` (PaliGemma-2B + Gemma-300M action expert) |
| Weights | `/home/wwxq/Projects/models/pi05_libero_base` |
| Hardware | One NVIDIA Jetson AGX Orin, `sm_87`, GPU 0 |
| Engine | `omoe` only |
| Workload | B=1, three cameras, one `(50, 32)` action chunk, exactly ten flow steps |
| Precision | Strict BF16 candidate outputs and BF16 weights; quantization disabled |
| Primary metric | Warm full `forward_candidate` CUDA-event latency, median, lower is better |
| Absolute SLA | **<200.0 ms** |
| Acceptance | Unchanged `python -m omoe.gate_pi05 10` at the 8e-3 bar plus negative control |

No FP16, FP8, INT8, reduced-step benchmark, prefix reuse, or cache-hit workload
may be reported as satisfying this objective. Do not change the oracle, gate,
benchmark semantics, number of cameras, or number of flow steps.

## Goal

Have the OMOE campaign manager plan and dispatch Codex workers that independently
reproduce the imported strict-BF16 checkpoint, qualify the flat L-to-ten-A CUDA
graph, and continue until the measured median is below 200 ms or the bounded
campaign records a mechanistic STOP.

Manager and workers are launched as `gpt-5.6-sol` with reasoning effort
`xhigh`. Fast/priority service tier is forbidden; use the standard/default
service tier.

## Imported checkpoint — evidence, not acceptance

The direct Codex exploration has been preserved in the standard run archive:

`runs/pi05-omoe-orin-bf16-250-integration/`

Important provenance:

- Archive base: `e53b49599321c68acdaa60126ae5d45fa77ef93e`.
- Source branch: `task/pi05-omoe-orin-bf16-250-integration`.
- Source head: `b6e6d196d7e4957fc2a9e1b5a7b7e6db2be5aa9a`.
- It contains 29 commits, the reconstructed v2 contract, `RESULT.md`, full
  diff, five nsys captures (about 49 MiB), and SHA-256 manifests.
- Exploratory strict-BF16 event time reached about 202.035 ms.
- The latest nsys evidence estimates V+L+A kernel work at about
  193.4–193.6 ms/action, leaving roughly 8–9 ms in graph boundaries,
  dispatch, and copies.
- Commit `008d879` implements a default-OFF flat compiled-L → ten direct A
  steps outer CUDA graph. It passed targeted CPU tests but was never run on the
  target GPU.

This archive did **not** originate from an OMOE manager dispatch and did not
receive independent supervisor verification. Its `verdict: STOP`, `gate: n/a`,
and L1 metric are intentional. A worker may inspect or selectively cherry-pick
its commits, but the new campaign must compile a fresh task contract, rerun
smoke, record a same-session warm paired A/B, run the gate and negative
control, and preserve raw logs before any WIN/ENABLE claim.

## First decision boundary

After satisfying the current floor phase, the manager should prioritize a
single bounded requalification task:

1. Recreate the imported strict-BF16 stack from current `main` in a fresh OMOE
   worktree, preserving quant kill switches and exact ten-step behavior.
2. Establish a fresh accepted OFF baseline and oracle value.
3. Run the flat full-outer-graph A/B with at least ten warmups and thirty timed
   repeats; record wall and CUDA-event time.
4. Run `omoe.gate_pi05 10` and its negative control on the winning arm.
5. If `<200 ms` and all gates pass, deliver a normal OMOE WIN. If capture
   fails or saves less than the measured gap, report the failure mechanism and
   profile the residual before proposing another task.

The manager owns the actual task contract and may split requalification from
the graph candidate when dependency ordering requires it.

## Settled evidence — do not blindly repeat

The imported archive records these bounded outcomes:

- Raw child-graph composition recovered only 0.337 ms; nested child graphs do
  not flatten internal scheduling.
- Fourteen M=650 down-projection tiles and focused S3/BK32/W4/BM32 controls
  failed to beat the current default.
- FlashInfer and Triton L add-RMSNorm variants were neutral or slower in the
  full product.
- A-stage split-KV `nosplit` was slower; only the L-only `nosplit` arm was
  provisionally useful.
- A larger whole-V arithmetic megakernel is constrained by L2/shared-memory
  capacity and has no demonstrated product headroom.

Reopen one of these only when a new profile or changed implementation
precondition is cited in the TASK.

## Environment

- Python/venv:
  `/home/wwxq/Projects/users/caozhisen/mizar-robo/.venv-gr00t`
- Torch: 2.11.0+cu130; Triton 3.6.0.
- FlashInfer site:
  `/home/wwxq/Projects/users/caozhisen/phyai/.venv/lib/python3.12/site-packages`
- Writable temporary root:
  `/home/wwxq/anonymous/ane-data/tmp`
- One physical GPU only. Campaign parallelism is one, candidate GPU set is
  GPU 0, and all GPU measurements must use the OMOE lease.
- The shared environment is immutable during worker execution: no `pip
  install`, no package upgrade, and no edits to stock `site-packages`.

## Budget and stop policy

| Knob | Value |
|---|---|
| `max_parallel_workers` | 1 |
| `max_tasks` | 8 |
| `max_wall_hours` | 24 |
| `max_consecutive_stops` | 3 |
| campaign WIN bar | absolute strict-BF16 SLA `<200.0 ms`; otherwise normal ≥5% e2e bar |
| per-task budget | one worker, at most four hours, at most three candidate variants |

Stop when the SLA is independently verified, or after three mechanistic
STOP/FAIL outcomes with no measured ≥1 ms remaining lever. Preserve every
default-OFF variant and raw measurement in the run archive.

## Required manager/worker boundary

- The manager alone writes PLAN/tasks, registers directions, and dispatches.
- Workers execute one compiled TASK each in isolated worktrees.
- The supervisor alone collects, independently verifies, and applies the
  deterministic merge/archive policy.
- This bootstrap session must not continue as a second manager after the
  manager and supervisor are running.
