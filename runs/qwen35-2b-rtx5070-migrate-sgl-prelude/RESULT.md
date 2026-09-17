# RESULT — qwen35-2b-rtx5070-migrate-sgl-prelude

**Date:** 2026-07-23  
**Tip base:** `8cf7816` (wiring) / post-merge tip inherits STOP  
**Verdict:** **STOP** — B200 SGL fused rope+store does **not** transfer to
Qwen3.5-2B partial RoPE; no ≥1.03× PP path proven.

## Evidence
- `can_use(neox,{64,256},bf16)=True` in `ane-anchors`.
- Fused runtime: **FAIL** `rope_dim` expected 64 got 256 (head last-dim).
- Tip `ane` lacks sglang — opt-in dead without anchors.
- Partial view `apply_rope_inplace` selftest: small numeric drift on rotary slice;
  full e2e A/B interrupted / not a WIN.
- Sibling `migrate-qk-fuse` STOP (same contract).

## Decision
No tip default. Keep any experimental wiring off (`ANE_QWEN35_SGL_QK_ROPE_STORE`
default 0). Reopen only with a partial-RoPE-capable kernel or full-head model.

`TASK-DONE qwen35-2b-rtx5070-migrate-sgl-prelude`
