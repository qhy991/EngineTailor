---
slug: pi05-bf16-phase0-baseline-r2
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
summary: The ordered vendor path qualified, but the exact benchmark command could not import omoe because its replacement PYTHONPATH omits the repository root.
---

# RESULT — Pi05 strict-BF16 Phase-0 baseline retry

## Verdict

`STOP`. The corrected immutable vendor path passed, including the two critical
packages, but the exact front-matter benchmark exited 1 before loading the
model:

```text
ModuleNotFoundError: No module named 'omoe'
```

The benchmark is executed as `python scratch/bench_pi05_candidate.py ...`.
Python therefore places `scratch/`, not the repository root, at `sys.path[0]`.
The contract's replacement `PYTHONPATH` contains only the mizar and PhyAI
site-packages directories. Neither contains this worktree's `omoe` package.
The benchmark source's own usage example requires `PYTHONPATH=.`, confirming
the missing import root.

TASK.md makes any benchmark failure an immediate `STOP` and forbids repair or
retry inside this task. Consequently, no fresh wall or CUDA-event denominator
exists, and the positive gate and negative control were not run after the
benchmark razor fired. No source, oracle, gate, harness, benchmark, fixture,
recipe, vendor package, or `site-packages` file was changed.

## Decision protocol

1. **Memory:** consulted `EXPERIENCE.md`,
   `iterative-denoise-graph-replay`, and
   `torch-compile-fusion-reopens-graph-replay-stop`. The inherited tip already
   contains both verified mechanisms, so this measurement-only task attempted
   no implementation candidate.
2. **Evidence:** imported advisory profiling reports an exploratory
   strict-BF16 CUDA-event time of 202.035 ms versus 193.4–193.6 ms of kernel
   work, leaving about 8–9 ms of dispatch/boundary headroom. Dominant inherited
   buckets included A dual-GeGLU at 20.198 ms, A cuBLAS GEMMs at 25.307 ms, and
   A FlashInfer main+merge at 6.624 ms. This task's pre- and post-smokes both
   passed; the ordered import manifest and required vendor probe also passed.
3. **Hypothesis:** the corrected ordered vendor path would make the unchanged
   strict-BF16 candidate importable and allow the exact fresh-process
   10-warmup/30-repeat command to establish the Phase-0 CUDA-event denominator.
4. **Try:** ran the one permitted ordered-path probe and then the exact
   benchmark command once, with ten flow steps, ten warmups, thirty timed
   repeats, quantization disabled, and the leased `CUDA_VISIBLE_DEVICES=0`.
5. **Judge:** the vendor prerequisite held, but the benchmark hypothesis failed
   at Python import time. This is `STOP`, with `gate: n/a`; it is not an
   `ENABLE` or performance `WIN`.

## Evidence

- `evidence/01-smoke-before.log`: `SMOKE PASS`,
  `COMMAND_EXIT_CODE="0"`.
- `evidence/02-import-manifest.log`: Python 3.12.3 from the activated mizar
  venv; leased Orin `(8, 7)`; torch `2.11.0+cu130` and Triton `3.6.0` resolve
  inside `.venv-gr00t`; FlashInfer `0.6.12` resolves inside the PhyAI venv.
- `evidence/03-vendor-probe.log` and `evidence/vendor-env.md`: required
  `--require` probe exited 0. Torch and FlashInfer are present; only permitted
  tip-recommended packages are absent.
- `evidence/04-benchmark.log`: the exact benchmark exited 1 at
  `from omoe.loader_pi05 import ...`; no warmup or timed iteration ran.
- `evidence/05-smoke-after.log`: `SMOKE PASS`,
  `COMMAND_EXIT_CODE="0"`.
- `evidence/06-final-source-status.log`: final provenance and clean tracked
  source status.

The configured positive gate and negative-control guardrail have no transcript
because TASK.md's no-retry rule stopped the run at the earlier benchmark
failure. No metric is reported or inferred from historical evidence.

## Recipe outcomes

- `iterative-denoise-graph-replay=HELD`: the fixed-shape ten-step workload and
  inherited candidate retain one persistent `torch.cuda.CUDAGraph`, stable
  shared-KV/cache addresses, and replay per denoise step behind the
  `ANE_PI05_GRAPH` kill switch. This task did not reimplement or benchmark it.
- `torch-compile-fusion-reopens-graph-replay-stop=HELD`: the inherited
  strict-BF16 candidate retains default-on per-stage `torch.compile` fusion
  (`LA`) and its kill switches, matching the recipe's Orin/fixed-shape
  preconditions. This task did not modify or benchmark it.

## Reopen trigger

Redispatch a new Phase-0 task whose compiled benchmark command makes the
worktree package importable without worker-side deviation—for example by
preserving the required repository-root entry in `PYTHONPATH` or using an
equivalent installed/module invocation. The immutable environment need not be
repaired: its ordered critical-package probe passed in this run.

## Variants

None. The contract allowed zero implementation candidates, so no `VERDICT`
docstring was created or changed.

TASK-DONE pi05-bf16-phase0-baseline-r2
