# TASK: Weight-stream multi-GEMV megakernel — Qwen3.5-2B / RTX 5070

> **CLOSED / DEFER (2026-07-19).** Sibling custom-gemv already showed separate
> gate/up/down Triton cannot clear 1.03× e2e under HBM composition.
> See recipe `decode-m1-gemv-vs-e2e-hbm`. Do not spawn.
>

> Complementary to `decode-megakernel-custom-gemv`. Library single-role swaps
> failed e2e because wins on small roles (`mlp.down`) do not move the wall when
> `mlp.gate_up` stays on cuBLAS. This arm probes a **true megakernel**: one
> persistent grid that streams **multiple** body weight GEMVs per token (or
> packed gate∥up → SwiGLU → down) so the HBM weight pipeline stays hot —
> not activation-only fusion (survey NO-GO).

## 1. Target (fixed)
- Model / HW / flock / env / gate: same as
  `tasks/qwen35-2b-rtx5070-decode-megakernel-custom-gemv.md`.
- Prefer coordinating with / reading RESULT from `custom-gemv` if present; if
  that arm already ships a winning single-role kernel, build the multi-GEMV
  stream **on top** or STOP with “single-role already closed the gap.”
- Primary WIN (any):
  1. Opt-in graph path: persistent multi-GEMV (or packed MLP weight stream)
     with gate128 PASS + control and e2e ≥ **1.03×** @4k or @8k → ship
     default-OFF env.
  2. Or STOP: prove streaming N≥2 consecutive GEMVs cannot beat tip cuBLAS
     sequence under graph (occupancy / sync / bytes already saturated).
- Out of scope: full 24-layer cooperative MegaQwen; attention/GDN core rewrite;
  epilogue-only megakernels; oracle edits.

## 2. Ground rules
- Graph-only. Reuse Cutlass DSL / Triton; fixed Qwen3.5-2B dims as constexpr.
- Cheapest probe first: **packed `gate_up` weight** (one GEMV + `silu_and_mul`
  + down) if not already default — measure e2e before writing a multi-op
  persistent grid.
- Then at most one persistent “GEMV chain” kernel (e.g. gate_up→down for MLP
  layers only).
- Smoke; gate128 + control; lossy → gate256.

## 3. Loop
1. Tip control + cite survey / persistent-gemv STOP numbers.
2. Packed gate_up path A/B (library / layout only).
3. Optional persistent multi-GEMV if (2) misses and custom-gemv did not win.
4. Gate + e2e or STOP ledger.

## 4. Done
`RESULT.md`, commit, `TASK-DONE qwen35-2b-rtx5070-decode-megakernel-weight-stream`.
