# TASK: Migrate B200 SGL prelude (rope_store / qknorm) → Qwen3.5 full-attn

> B200: SGL JIT `fused_inplace_qknorm` + `apply_rope_inplace_with_kvcache`
> (EXPERIENCE 2026-07-19…20). bf16 MODE=full default-on; fp8 auto `rope_store`
> after shared cos/sin cache. **Qwen3.5 has hybrid GDN + 6 full-attn layers** —
> port only onto **full_attention** prefill (and decode if graph-safe), leave
> GDN on existing FlashInfer path.
>
> Prerequisite: inventory marks this GO or GO-with-env
> (`tasks/qwen35-2b-rtx5070-b200-migrate-inventory.md`).

## 1. Target (fixed)
- Model / HW / flock / `gate_qwen35` same as inventory sibling.
- Primary WIN (any):
  1. Opt-in (then optional default-on if ≥1.03×) SGL prelude on Qwen3.5
     **full_attention** layers in prefill: env mirror of
     `ANE_BP_SGL_QK_ROPE_STORE` / `ANE_BP_SGL_MODE` / fp8 rope_store policy
     under `ANE_QWEN35_*` names — **OR**
  2. STOP with evidence: JIT unsupported on sm_120 / gate FAIL / e2e flat after
     env is available.
- Guardrail: decode gen@4k must not regress >3%; GDN layers untouched numerically
  beyond existing path.
- Out of scope: DeepGEMM; whole-model megakernel; oracle edits; GDN rope rewrite.

## 2. Ground rules
- REUSE `omoe/model.py` prelude wiring + shared cos/sin cache lesson
  (FI on-the-fly vs SGL cache ~2 ULP). Do not invent a third RoPE.
- Start bf16; fp8 only after dual/standard gate policy understood for
  `gate_qwen35` (no `--fp8-baseline-attr` unless already supported).
- Smoke → gate128 → bench PP@4k/8k and gen@4k same-session A/B.

## 3. Loop
1. Confirm SGL JIT loads on this box (else STOP → env ledger).
2. Wire full-attn-only branch in `model_qwen35` / graph prefill.
3. Ablate MODE={rope_store,qknorm,full}; keep only gate-green winners.
4. RESULT.md, commit, `TASK-DONE qwen35-2b-rtx5070-migrate-sgl-prelude`.

## 4. Done
If WIN ≥1.03× PP or clear launch/GPU-busy cut with gate PASS → propose default-on
in RESULT; orchestrator merges. Else keep opt-in + recipe note.
