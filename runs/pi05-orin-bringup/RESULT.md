# RESULT — pi05-orin-bringup

**Verdict:** ENABLE
**Date:** 2026-07-23
**Box:** Jetson Orin (sm_87), unified ~61 GiB
**Engine:** mizar-robo @ `/home/wwxq/Projects/users/caozhisen/mizar-robo`
**Weights:** `/home/wwxq/Projects/models/pi05_libero_base`

## Primary metric

| Field | Value |
|---|---|
| Config | eager: `use_compile=False` + `compile_{v,l,a}_stage=False`, `use_mizar_kernel=False`, `attn_impl=sdpa`, `enable_prefix_cache=False`, `num_flow_steps=10` (default) |
| Load time | 102.2 s |
| Timed iters | 813.9, 810.2, 810.6, 807.1, 808.8 ms |
| **median e2e** | **810.2 ms** |
| mean e2e | 810.1 ms |
| actions.shape | `(50, 32)` |
| actions range (last) | `[-0.4805, 0.2070]` (finite) |

## Anchors (same box / published)

| Anchor | ms | Notes |
|---|---|---|
| This run (eager tip) | **810.2** | Phase-0 baseline |
| Orin Config A (docs) | 956.57 | no compile |
| Orin Config E (docs) | 432.13 | recommended optimized |
| Orin theoretical | ~78 | all memory-bound |
| Prior phyai Orin smoke | ~299 | different harness (`--raw`) — not apples-to-apples |

Gap to Config E: **810 → 432 ≈ 1.88×** remaining if compile path qualifies.
Efficiency vs theoretical: 78/810 ≈ **9.6%** (docs tip ~19% at ~416 ms).

## Env manifest

- Python: `.venv-gr00t` (3.12)
- torch: 2.11.0+cu130 (warns: wheel CC list excludes 8.7; still runs)
- transformers: 4.53.2 + SigLIP patch applied from `mizar-robo/patches/transformers/`
- tokenizer: symlink `tokenizer.model` → `paligemma_tokenizer.model`
- `mizar_kernel`: **not installed** (import fails) — kernels left OFF

## Blockers / rejects encountered

1. Missing SigLIP patch → fixed by `cp patches/transformers/*` into site-packages.
2. Missing `tokenizer.model` name → symlink from `paligemma_tokenizer.model`.
3. `use_mizar_kernel=True` (default path) → `ModuleNotFoundError: mizar_kernel`.
4. `use_compile=False` alone **still compiles** because per-stage defaults are True → inductor + Engine worker thread → `AssertionError` in cudagraph TLS. **Must set `compile_v/l/a_stage=False` for eager smoke.**

## NEXT → backlog

- **P1** compile / Config-E ladder (need main-thread or cudagraph-safe serving path; WIN ≥5% or ≥20 ms vs 810.2).
- **P2** INT8 W8A8 once compile tip exists (sm_87; FP8 deferred).
- Optional: install `mizar_kernel` wheel for Orin and re-score.

TASK-DONE pi05-orin-bringup
