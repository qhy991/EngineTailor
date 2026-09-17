# RESULT — qwen35-2b-rtx5070-migrate-qk-fuse

**Date:** 2026-07-22  
**Tip:** `8cf7816`  
**Verdict:** **STOP** — B200 `FusedQKNormRopeStore` does **not** transfer to Qwen3.5-2B (partial RoPE).

## Evidence

| check | result |
|---|---|
| `can_use(neox, 64, bf16)` | True (JIT compiles) |
| `can_use(neox, 256, bf16)` | True |
| Runtime fused rope+store with `rope_dim=64` on heads `[T,H,256]` | **FAIL** — `rope.cuh` requires `rope_dim == head last-dim` (expected 64 got 256) |
| Qwen3.5 | `head_dim=256`, `partial_rotary_factor=0.25` → `rotary_dim=64` + mrope |

Selftest (`migrate-sgl-prelude`): same shape mismatch. Probe API note: `apply_qknorm_rope_store(..., eps, *, is_neox=, rope_dim=)` is keyword-only for style/dim.

## Decision
- Do **not** wire `ANE_QWEN35_SGL_QK_FUSE` as a tip default.
- Reopen only if: full-head RoPE model, or a new kernel that supports partial NeoX views (`rope_dim < head_dim`) + gemma qknorm.

## Artifacts
- `probe_numeric_micro.log`, `idle_before.txt`, `scratch/probe_qk_fuse.py`
- Cross-cite: `runs/qwen35-2b-rtx5070-migrate-sgl-prelude/selftest.log`

`TASK-DONE qwen35-2b-rtx5070-migrate-qk-fuse`
