---
slug: mlx-smoke-optional-triton-portability
verdict: ENABLE
gate: PASS
default_on: true
win_bar_met: false
strategic_merge: true
regressions: none
metric_name: repository_cpu_smoke_pass
metric_before: 0
metric_after: 1
metric_direction: higher
sla_target: 1
metric_level: L2
cell: 14
gate_stage1: 127/128
gate_module: omoe.gate_mlx
precision: bf16
fp8_baseline_attr:
recipe_outcomes: compile-fusion-of-parity-mandated-seams=NOT_APPLICABLE;weight-only-w8-scoped-by-m-metal=NOT_APPLICABLE
summary: Optional Triton capability gating restores no-Triton smoke portability without moving MLX gate correctness.
---

# RESULT — optional-Triton Pi05 smoke portability

## Verdict

**ENABLE.** The no-Triton portability SLA is met and the repair is a durable
cross-platform import boundary: `pi05_bf16_ops` now consumes the same
optional-Triton capability pattern as the other Pi05 backends, while the
Triton-present fast path remains default-ON. No performance win is claimed.

Worker-owned commit: `ce9cb3f` (`fix(pi05): make Triton backend optional`).

## Memory

- `compile-fusion-of-parity-mandated-seams=NOT_APPLICABLE`: this recipe governs
  the shipping MLX RMSNorm/RoPE compile fusion. This task does not alter MLX
  kernels, parity seams, or primitive counts.
- `weight-only-w8-scoped-by-m-metal=NOT_APPLICABLE`: this recipe governs the
  shipping M-scoped Metal W8 path. This task does not alter bit width, GEMM
  dispatch, or weight layout.
- `EXPERIENCE.md` confirms Pi05 Triton kernels are expected to keep CPU smoke
  clean through guarded imports; the task therefore reused the established
  `pi05_fused_a`, `pi05_quant_a`, and `pi05_quant_l` pattern rather than
  creating a new fallback backend.

## Evidence

The required profiling altitude was functional import attribution, not GPU
kernel profiling. Per `.agents/skills/omoe-profiling/SKILL.md`, `nsys`/`ncu`
would answer CUDA timeline or kernel questions that this Apple/MLX ENABLE does
not claim, and the task explicitly forbids the CUDA vendor probe.

Initial command and shape:

```text
python -m omoe.smoke
repository-wide CPU smoke; no GPU and no weights
```

The initial smoke had exactly one dead import:

```text
import omoe.backends.pi05_bf16_ops FAIL
ModuleNotFoundError: No module named 'triton'
SMOKE FAIL
```

All other imports and the CPU op harness completed. The blocker therefore owned
100% of the Phase-0 smoke acceptance path; there were no relevant top Metal or
CUDA kernels to rank for this functional repair.

Pinned pre-edit inventory:

```text
Python 3.11.2
mlx 0.31.2
mlx-lm 0.31.3
Device(gpu, 0)
Triton absent
CUDA_VISIBLE_DEVICES=1
inventory count=63
inventory sha256=89ba1bd386800d0792c27980889ea02b6b187d783e67bf618f63a47e8283da83
```

The exact focused benchmark did not exist before the implementation and exited
4 with `file or directory not found`; repository smoke was 0/1 (FAIL).

## Hypothesis

Guarding the Triton import and kernel definition with `_HAVE_TRITON`, and
including that capability in both custom-op advertisement and dispatch, will
make the module import and no-op safely without Triton. Falsifiers were:

1. a fresh subprocess that blocks `triton` still fails import or reports
   `custom_ops_enabled() == True`;
2. post-edit repository smoke remains red;
3. the MLX gate changes its correctness counts;
4. the source comparison shows a changed Triton config, kernel executable body,
   registration helper, env default, or swap helper.

## Implementation and retained variant

One portability implementation changed only the two contract-declared files:

- `omoe/backends/pi05_bf16_ops.py` now uses the repository's established
  optional-Triton capability guard. No-Triton `down_linear` falls through to
  `F.linear`, `custom_ops_enabled()` is false, and `maybe_custom_ops()` is a
  no-op.
- `tests/test_pi05_bf16_ops_import.py` uses a fresh subprocess with a focused
  import blocker. It proves import succeeds, the default env mode string remains
  `down`, the executable capability is false, and the context manager does not
  touch a model.

No new operator variant was created. The existing module-level
`VERDICT: WIN` Pi05 Triton `down` variant is retained. Its fixed `_PRIMARY` and
`_FALLBACK` configs, Triton kernel executable AST, launch/fallback helpers,
`custom_ops_mode()` default, and swap helper compare identical to the dispatch
base. When Triton imports, `_HAVE_TRITON=True`, so its default-ON CUDA behavior
is unchanged.

No package, stock site-package, vendor source, oracle, gate, harness,
benchmark, `omoe/smoke.py`, `orchestrate/`, or other backend was edited. No
recipe was added because this is direct reuse of an existing repository
pattern, not a new generalizable mechanism.

## Verification

Exact contract benchmark, repeat 1:

```text
python -m pytest -q -p no:cacheprovider tests/test_pi05_bf16_ops_import.py
1 passed
```

Post-edit and final smoke:

```text
python -m omoe.smoke
import omoe.backends.pi05_bf16_ops OK
SMOKE PASS — everything imports and the op harness runs.
```

Same-session native gate before → after, serialized by
`/tmp/ane-m1pro-metal.lock`:

```text
teacher-forced top-1   127/128 -> 127/128
batch B4               64/64   -> 64/64
split-prefill          2/2     -> 2/2
Paris                  PASS    -> PASS
median ms/token        11.613081 -> 11.819421
final                  GATE PASS
```

The timing movement is noise evidence only; this task makes no latency claim.

Negative control:

```text
negative teacher-forced 0/128
negative batch          0/64
CONTROL PASS: deliberately rolled candidate logits were convicted by both
teacher-forced stages
```

Post-edit inventory is unchanged: count 63 and SHA-256
`89ba1bd386800d0792c27980889ea02b6b187d783e67bf618f63a47e8283da83`;
Triton remains absent.

## Judge

**ENABLE / strategic merge.** Every functional, scope, environment, gate, and
control requirement is green. The repair is accepted as portability substrate,
not as a performance optimization. A STOP/reopen condition is therefore not
applicable.

TASK-DONE mlx-smoke-optional-triton-portability
