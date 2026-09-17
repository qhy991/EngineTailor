# TASK: Compose decode fp8 GEMM roles (deep stack) — Qwen3.5-2B / RTX 5070

> Single-role fp8 already showed: `attn.q` **1.60×** M=1 (new); `mlp.*` fast but
> **gate-fail** when applied to all layers; `attn.o/k/v` & GDN lose. Deepen by
> **composing** safe roles, **layer masks**, and lm_head-style **local repair**
> only where needed — goal is e2e gen toward SGLang fp8 without blowing top-1.

## 1. Target (fixed)
- Model / HW / flock / env / gate: same as sibling GEMM tasks.
- Seed microbench (orchestrator, same day): see
  `runs/profile/qwen35-2b-rtx5070-postdot-main/microbench_body_fp8.log`.
- Primary WIN (any):
  1. A composed fp8 stack (e.g. `attn.q` ± selective layers; **not** blind
     all-layer `mlp_gate_up`/`mlp_down`) with gate128 ≥98% + control + gate256
     and e2e gen ≥ **1.03×** vs tip @4k or @8k → ship opt-in env
     `ANE_QWEN35_DECODE_FP8_ROLES=...` / layer mask.
  2. Or STOP with composition ledger: which subsets pass gate / which fail.
- Hard rejects to not re-default: all-layer `mlp_gate_up`, all-layer `mlp_down`,
  `REPAIR_MAX_TOP1` host-sync generate path.
- Coordinate with `decode-body-gemv` (may own first `attn.q` wire) — if that arm
  already shipped `attn.q`, build **on top**; if it STOP'd, you may own `attn.q`.

## 2. Ground rules
- Oracle untouched. Prefer extending existing `_mlp_static` / decode selectors
  from archive `decode-body-fp8` rather than rewriting.
- If numerics fail, try: fewer layers, only odd/even, or tiny bf16 repair on
  logits of that projection (not host-gated generate).
- Dual scoreboard: do not claim vs Ollama F16 as absolute.

## 3. Loop
1. Confirm tip control + read sibling RESULT if present.
2. Compose candidates cheapest→hardest; gate after each.
3. Bench winner or STOP.

## 4. Done
`RESULT.md`, commit, `TASK-DONE qwen35-2b-rtx5070-decode-gemm-compose`.
