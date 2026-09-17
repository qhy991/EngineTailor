# TASK: Decode body bytes/token — selective weight bitwidth — Qwen3.5-2B / RTX 5070

> **CLOSED-STOP (2026-07-22).** No ≥1.03× gate-safe body bitwidth; archive `runs/qwen35-2b-rtx5070-decode-body-bytes/`.
>

> **Part of** `tasks/qwen35-2b-rtx5070-b200-migrate-wave.md` (P1c) and
> `docs/B200-TO-5070-TRANSFER.md` row #4 (B28 *policy*, not DeepGEMM kernel).
>
> Recipe `decode-m1-gemv-vs-e2e-hbm` (ANTI): bf16 GEMV backends cannot clear
> ≥1.03× e2e when body gemvx already owns ~84% GPU-busy. The remaining Board B
> gap (~4–6% vs SGLang fp8) needs **fewer weight bytes/token**, not a faster
> bf16 matmul. Prior all-layer body fp8 GATE FAIL; even-layer compose was weak
> e2e. This arm probes **gate-safe** selective W8/fp8 body roles with optional
> local repair (lm_head-style), default-off.

## 1. Target (fixed)
- Model / HW / flock / env / gate: same as
  `tasks/qwen35-2b-rtx5070-decode-next-survey.md`. Prefer reading that RESULT
  if present; if survey not done, spend ≤45m confirming gemm still dominates.
- Primary WIN (any):
  1. Opt-in body bitwidth path with `gate_qwen35 128` PASS + control (+256 if
     lossy) **and** same-session e2e gen ≥ **1.03×** @4k or @8k vs tip default
     → ship default-OFF env (extend `ANE_QWEN35_DECODE_FP8_*` or new
     `ANE_QWEN35_DECODE_BODY_W8=…`).
  2. Or STOP with composition ledger: which role×mask×repair pass gate / which
     fail / e2e flat — closes the “bytes” bet for this tip.
- Hard rejects / do not re-default:
  - all-layer `mlp_gate_up` / `mlp_down` fp8 without repair (EXPERIENCE FAIL);
  - host-gated lm_head repair; bf16 Triton/FlashInfer GEMV remaps as the goal;
  - oracle `forward` / `_full_attn` / `_gdn`.
- Out of scope: whole-model int8 (B300 ANTI); Ollama F16 absolute.

## 2. Ground rules
- Graph path only. Prefer **weight-only** quant (activations bf16) before
  activation quant; measure M=1 bytes/time and gate after each mask.
- Reuse: `omoe/backends/fp8_gemm.py`, compose layer-mask selectors, lm_head
  top-k repair pattern as inspiration for **local** body repair only if needed.
- Recipes: `decode-m1-gemv-vs-e2e-hbm`, `decode-body-fp8-layer-mask`,
  `selective-lm-head-fp8-decode`; archive body-fp8 / compose / custom-gemv.
- Smoke; dual board: do not claim vs Ollama F16 as absolute.

## 3. Loop
1. Tip control + cite survey / ANTI recipe.
2. Role×mask microbench (bytes + ms) cheapest→hardest.
3. Gate each candidate; wire at most one e2e ≥1.03× winner or STOP ledger.
4. RESULT.md, commit, `TASK-DONE qwen35-2b-rtx5070-decode-body-bytes`.

## 4. Done
Draft recipe only if a new gate-safe body-bitwidth mechanism transfers.
